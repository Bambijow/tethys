//! Embedded Draft 2020-12 JSON Schemas, duplicate-key-rejecting JSON parser, and pure-Rust
//! deterministic Draft 2020-12 schema validator with semantic error-code routing.

use core::fmt;
use std::collections::BTreeMap;

use serde::de::{DeserializeSeed, Error as DeError, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value, json};
use tethys_ecs::SimComponent;
use tethys_script::COMPONENT_SCHEMA_VERSION;
use tethys_sim::{Parent, UI_SCHEMA_VERSION};

use crate::error::{
    SceneError, SceneErrorCode, SceneResult, derived_parent_component_error, join_json_pointer,
    join_json_pointer_index,
};
use crate::model::{
    LAYER_SCHEMA_VERSION, MAX_ASSET_PATH_LEN, MAX_SEMANTIC_ID_LEN, PATCH_SCHEMA_VERSION,
    PREFAB_SCHEMA_VERSION, SCENE_SCHEMA_VERSION, validate_and_normalize_material_value,
    validate_asset_cleared_entry, validate_asset_path, validate_asset_shading,
    validate_asset_symbol_id, validate_prefab_ref, validate_relative_path, validate_semantic_id,
    validate_shader_path,
};
use crate::registry::ComponentTypeRegistry;

/// Official JSON Schema Draft 2020-12 meta-schema URI.
pub const DRAFT_2020_12_SCHEMA_URI: &str = "https://json-schema.org/draft/2020-12/schema";

/// Maximum JSON `{`/`[` bracket nesting depth permitted before rejecting input to guard against
/// stack overflow when `serde_json`'s default 128-level recursion limit is disabled.
///
/// Sized generously above a 64-level deep [`tethys_sim::UiDocument`] (`MAX_UI_DEPTH = 64`) with
/// nested styles, grid tracks, text, and focus neighbors.
pub const MAX_JSON_BRACKET_DEPTH: usize = 320;

/// Maximum total recursion depth allowed during Draft 2020-12 schema validation.
///
/// Sized to comfortably accommodate a depth-64 `UiDocument` (~3 recursion steps per nested
/// `ui_node` plus leaf style/grid/text validation, even inside `ScenePatch` `add_ui_node`) while
/// deterministically bounding runaway or adversarial recursion.
const MAX_SCHEMA_VALIDATION_DEPTH: usize = 384;

/// Maximum consecutive `$ref` resolution hops at a single JSON value without structural descent,
/// bounding cyclic `$ref` chains independently of document tree depth.
const MAX_SCHEMA_REF_CHAIN_DEPTH: usize = 32;

/// Built-in document schema kinds managed by [`SchemaRegistry`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaKind {
    /// Top-level `scene.json` document schema.
    Scene,
    /// `*.layer.json` document schema.
    Layer,
    /// `*.prefab.json` document schema.
    Prefab,
    /// `schemas/components.json` custom POD component schema file.
    Components,
    /// `ui/*.ui.json` declarative UI document schema.
    Ui,
    /// Transactional semantic `ScenePatch` operation bundle schema.
    ScenePatch,
}

impl SchemaKind {
    /// All 6 supported schema kinds in deterministic order.
    pub const ALL: [Self; 6] = [
        Self::Scene,
        Self::Layer,
        Self::Prefab,
        Self::Components,
        Self::Ui,
        Self::ScenePatch,
    ];

    /// Returns the stable `snake_case` identifier for this schema kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Layer => "layer",
            Self::Prefab => "prefab",
            Self::Components => "components",
            Self::Ui => "ui",
            Self::ScenePatch => "scene_patch",
        }
    }

    const fn expected_schema_version(self) -> u32 {
        match self {
            Self::Scene => SCENE_SCHEMA_VERSION,
            Self::Layer => LAYER_SCHEMA_VERSION,
            Self::Prefab => PREFAB_SCHEMA_VERSION,
            Self::Components => COMPONENT_SCHEMA_VERSION,
            Self::Ui => UI_SCHEMA_VERSION,
            Self::ScenePatch => PATCH_SCHEMA_VERSION,
        }
    }
}

/// Linear, string-aware JSON `{`/`[` nesting pre-scanner guarding against stack overflow.
fn check_json_bracket_depth(input: &str) -> SceneResult<()> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    for byte in input.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > MAX_JSON_BRACKET_DEPTH {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrJsonParse,
                        "",
                        format!(
                            "JSON nesting depth exceeded maximum permitted limit ({MAX_JSON_BRACKET_DEPTH})"
                        ),
                    ));
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    Ok(())
}

struct ParseContext {
    error: Option<SceneError>,
}

struct UniqueKeyValueSeed<'a> {
    ctx: &'a mut ParseContext,
    path: &'a str,
}

impl<'de> DeserializeSeed<'de> for UniqueKeyValueSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueKeyValueVisitor {
            ctx: self.ctx,
            path: self.path,
        })
    }
}

struct UniqueKeyValueVisitor<'a> {
    ctx: &'a mut ParseContext,
    path: &'a str,
}

impl<'de> Visitor<'de> for UniqueKeyValueVisitor<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Value::Number(Number::from(v)))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Value::Number(Number::from(v)))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        match Number::from_f64(v) {
            Some(num) => Ok(Value::Number(num)),
            None => {
                if self.ctx.error.is_none() {
                    self.ctx.error = Some(SceneError::new(
                        SceneErrorCode::ErrNonFiniteNumber,
                        self.path,
                        "non-finite floating-point number in JSON",
                    ));
                }
                Err(E::custom("non-finite floating-point number"))
            }
        }
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out = Vec::new();
        let mut idx = 0usize;
        loop {
            let child_path = join_json_pointer_index(self.path, idx);
            let next = seq.next_element_seed(UniqueKeyValueSeed {
                ctx: self.ctx,
                path: &child_path,
            })?;
            match next {
                Some(elem) => {
                    out.push(elem);
                    idx += 1;
                }
                None => break,
            }
        }
        Ok(Value::Array(out))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let child_path = join_json_pointer(self.path, &key);
            if out.contains_key(&key) {
                if self.ctx.error.is_none() {
                    self.ctx.error = Some(
                        SceneError::new(
                            SceneErrorCode::ErrDuplicateKey,
                            child_path,
                            format!("duplicate JSON object key '{key}'"),
                        )
                        .with_hint("remove or merge the duplicate key"),
                    );
                }
                return Err(A::Error::custom(format!("duplicate JSON key '{key}'")));
            }
            let val = map.next_value_seed(UniqueKeyValueSeed {
                ctx: self.ctx,
                path: &child_path,
            })?;
            out.insert(key, val);
        }
        Ok(Value::Object(out))
    }
}

/// Parses a JSON string into a [`serde_json::Value`], rejecting duplicate object keys at any
/// nesting depth with [`SceneErrorCode::ErrDuplicateKey`] and an exact RFC 6901 `json_path`.
///
/// Enforces [`MAX_JSON_BRACKET_DEPTH`] before invoking `serde_json` to prevent stack overflow.
pub fn parse_json_no_duplicate_keys(input: &str) -> SceneResult<Value> {
    check_json_bracket_depth(input)?;
    let mut de = serde_json::Deserializer::from_str(input);
    de.disable_recursion_limit();
    let mut ctx = ParseContext { error: None };
    let value = match (UniqueKeyValueSeed {
        ctx: &mut ctx,
        path: "",
    })
    .deserialize(&mut de)
    {
        Ok(val) => val,
        Err(err) => {
            if let Some(scene_err) = ctx.error.take() {
                return Err(scene_err);
            }
            return Err(SceneError::new(
                SceneErrorCode::ErrJsonParse,
                "",
                err.to_string(),
            ));
        }
    };
    de.end()
        .map_err(|err| SceneError::new(SceneErrorCode::ErrJsonParse, "", err.to_string()))?;
    Ok(value)
}

/// Registry holding dynamically composed Draft 2020-12 JSON Schemas for all 6 [`SchemaKind`]s
/// and providing deterministic pure-Rust validation backed by [`ComponentTypeRegistry`].
#[derive(Clone, Debug)]
pub struct SchemaRegistry {
    component_registry: ComponentTypeRegistry,
    schemas: BTreeMap<SchemaKind, Value>,
}

impl SchemaRegistry {
    /// Builds a [`SchemaRegistry`] composing all 6 embedded Draft 2020-12 JSON Schemas with
    /// the component map schemas generated from `component_registry`.
    pub fn new(component_registry: ComponentTypeRegistry) -> Self {
        let component_map_schema = component_registry.to_json_schema_component_map();
        let component_names = component_registry.component_name_enum_values();

        let mut schemas = BTreeMap::new();
        schemas.insert(SchemaKind::Scene, build_scene_schema());
        schemas.insert(
            SchemaKind::Layer,
            build_layer_schema(&component_map_schema, &component_names),
        );
        schemas.insert(
            SchemaKind::Prefab,
            build_prefab_schema(&component_map_schema, &component_names),
        );
        schemas.insert(SchemaKind::Components, build_components_schema());
        schemas.insert(SchemaKind::Ui, build_ui_schema());
        schemas.insert(
            SchemaKind::ScenePatch,
            build_scene_patch_schema(&component_map_schema, &component_names),
        );

        Self {
            component_registry,
            schemas,
        }
    }

    /// Builds a [`SchemaRegistry`] containing only the 11 native `tethys-sim` components.
    pub fn with_native_components() -> Self {
        let registry = ComponentTypeRegistry::new(None)
            .expect("native component registry construction is infallible");
        Self::new(registry)
    }

    /// Returns a reference to the backing [`ComponentTypeRegistry`].
    pub fn component_registry(&self) -> &ComponentTypeRegistry {
        &self.component_registry
    }

    /// Returns the compiled Draft 2020-12 JSON Schema [`Value`] for `kind`.
    pub fn schema(&self, kind: SchemaKind) -> &Value {
        self.schemas
            .get(&kind)
            .expect("all SchemaKind variants are populated in SchemaRegistry::new")
    }

    /// Returns the pretty-printed Draft 2020-12 JSON Schema document for `kind`.
    pub fn schema_json_pretty(&self, kind: SchemaKind) -> String {
        serde_json::to_string_pretty(self.schema(kind))
            .expect("embedded JSON schema always serializes cleanly")
    }

    /// Parses `json` (rejecting duplicate keys) and validates it against `kind`.
    pub fn validate_json_str(&self, kind: SchemaKind, json: &str) -> SceneResult<Value> {
        let value = parse_json_no_duplicate_keys(json)?;
        self.validate_value(kind, &value)?;
        Ok(value)
    }

    /// Deterministically validates `value` against the Draft 2020-12 schema for `kind`.
    ///
    /// Routes component-map, component-name, semantic-ID, relative-path, schema-version, and
    /// patch-op violations to their exact [`SceneErrorCode`] without shadowing under generic
    /// [`SceneErrorCode::ErrSchemaValidation`].
    pub fn validate_value(&self, kind: SchemaKind, value: &Value) -> SceneResult<()> {
        if let Value::Object(obj) = value {
            if let Some(ver) = obj.get("schema_version") {
                if !ver.is_null() && is_json_integer(ver) {
                    let expected = kind.expected_schema_version();
                    let expected_num = Number::from(expected);
                    let matches_expected = matches!(
                        ver,
                        Value::Number(num)
                            if compare_json_numbers(num, &expected_num)
                                == Some(core::cmp::Ordering::Equal)
                    );
                    if !matches_expected {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrUnsupportedSchemaVersion,
                            "/schema_version",
                            format!(
                                "unsupported {} schema_version {ver} (expected {expected})",
                                kind.as_str()
                            ),
                        ));
                    }
                }
            }
            if kind == SchemaKind::ScenePatch {
                if let Some(Value::Array(ops)) = obj.get("ops") {
                    if ops.is_empty() {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrEmptyPatch,
                            "/ops",
                            "ScenePatch 'ops' array must contain at least one operation",
                        ));
                    }
                }
            }
        }

        let root_schema = self.schema(kind);
        let forbid_derived_parent = kind == SchemaKind::ScenePatch;
        self.validate_node(
            root_schema,
            value,
            "",
            root_schema,
            0,
            0,
            forbid_derived_parent,
        )?;

        if kind == SchemaKind::ScenePatch {
            self.validate_scene_patch_semantics(value)?;
        }

        Ok(())
    }

    fn validate_scene_patch_semantics(&self, value: &Value) -> SceneResult<()> {
        let Some(ops) = value.get("ops").and_then(Value::as_array) else {
            return Ok(());
        };
        for (idx, op_val) in ops.iter().enumerate() {
            let op_path = join_json_pointer_index("/ops", idx);
            let Some(op_obj) = op_val.as_object() else {
                continue;
            };
            let Some(op_name) = op_obj.get("op").and_then(Value::as_str) else {
                continue;
            };
            match op_name {
                "add_component" | "update_component" => {
                    let comp_name = op_obj
                        .get("component")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let comp_path = join_json_pointer(&op_path, "component");
                    if self.component_registry.get(comp_name).is_none() {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrUnknownComponent,
                            comp_path,
                            format!("unknown component '{comp_name}'"),
                        )
                        .with_hint(self.component_registry.known_components_hint()));
                    }
                    if comp_name == Parent::NAME {
                        return Err(derived_parent_component_error(comp_path));
                    }
                    if let Some(Value::Object(fields)) = op_obj.get("fields") {
                        let fields_base = join_json_pointer(&op_path, "fields");
                        for (field_name, field_val) in fields {
                            let field_path = join_json_pointer(&fields_base, field_name);
                            let _ = self.component_registry.canonicalize_and_validate_field(
                                comp_name,
                                field_name,
                                field_val,
                                &field_path,
                            )?;
                        }
                        self.component_registry
                            .validate_component_invariants_from_lookup(
                                comp_name,
                                &fields_base,
                                op_name == "update_component",
                                |name| fields.get(name),
                            )?;
                    }
                }
                "remove_component" => {
                    let comp_name = op_obj
                        .get("component")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if comp_name == Parent::NAME {
                        return Err(derived_parent_component_error(join_json_pointer(
                            &op_path,
                            "component",
                        )));
                    }
                }
                "update_prefab" => {
                    if let (Some(Value::Object(set_comps)), Some(Value::Array(remove_comps))) = (
                        op_obj.get("set_components"),
                        op_obj.get("remove_components"),
                    ) {
                        for comp_val in remove_comps {
                            if let Some(comp_name) = comp_val.as_str() {
                                if set_comps.contains_key(comp_name) {
                                    return Err(SceneError::new(
                                        SceneErrorCode::ErrInvalidFieldValue,
                                        join_json_pointer(&op_path, "remove_components"),
                                        format!(
                                            "component '{comp_name}' cannot appear in both 'set_components' and 'remove_components'"
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn validate_component_map_value(
        &self,
        value: &Value,
        json_path: &str,
        forbid_derived_parent: bool,
    ) -> SceneResult<()> {
        let Some(obj) = value.as_object() else {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                "expected component map JSON object",
            ));
        };
        for (comp_name, comp_val) in obj {
            let comp_path = join_json_pointer(json_path, comp_name);
            if self.component_registry.get(comp_name).is_none() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrUnknownComponent,
                    comp_path,
                    format!("unknown component '{comp_name}'"),
                )
                .with_hint(self.component_registry.known_components_hint()));
            }
            if forbid_derived_parent && comp_name == Parent::NAME {
                return Err(derived_parent_component_error(comp_path));
            }
            let Some(field_obj) = comp_val.as_object() else {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    comp_path,
                    format!("component '{comp_name}' must be a JSON object of field values"),
                ));
            };
            for (field_name, field_val) in field_obj {
                let field_path = join_json_pointer(&comp_path, field_name);
                let _ = self.component_registry.canonicalize_and_validate_field(
                    comp_name,
                    field_name,
                    field_val,
                    &field_path,
                )?;
            }
            let is_override = json_path.ends_with("/overrides");
            self.component_registry
                .validate_component_invariants_from_lookup(
                    comp_name,
                    &comp_path,
                    is_override,
                    |name| field_obj.get(name),
                )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_node(
        &self,
        schema: &Value,
        value: &Value,
        json_path: &str,
        root_schema: &Value,
        depth: usize,
        ref_chain_depth: usize,
        forbid_derived_parent: bool,
    ) -> SceneResult<()> {
        enum ValidationWork<'a> {
            Node {
                schema: &'a Value,
                value: &'a Value,
                json_path: String,
                depth: usize,
                ref_chain_depth: usize,
            },
            RejectAdditionalProperty {
                json_path: String,
                key: &'a str,
            },
            Combinators {
                s_obj: &'a Map<String, Value>,
                value: &'a Value,
                json_path: String,
                depth: usize,
                ref_chain_depth: usize,
            },
        }

        let mut stack = vec![ValidationWork::Node {
            schema,
            value,
            json_path: json_path.to_owned(),
            depth,
            ref_chain_depth,
        }];

        while let Some(work) = stack.pop() {
            match work {
                ValidationWork::RejectAdditionalProperty { json_path, key } => {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrSchemaValidation,
                        json_path,
                        format!("unexpected additional property '{key}'"),
                    ));
                }
                ValidationWork::Combinators {
                    s_obj,
                    value,
                    json_path,
                    depth,
                    ref_chain_depth,
                } => {
                    // Preserve exact original combinator order: allOf, anyOf, oneOf, not, if/then/else.
                    if let Some(Value::Array(all_of)) = s_obj.get("allOf") {
                        for sub in all_of {
                            self.validate_node(
                                sub,
                                value,
                                &json_path,
                                root_schema,
                                depth + 1,
                                ref_chain_depth,
                                forbid_derived_parent,
                            )?;
                        }
                    }

                    if let Some(Value::Array(any_of)) = s_obj.get("anyOf") {
                        let mut best_err: Option<SceneError> = None;
                        let mut matched = false;
                        for sub in any_of {
                            match self.validate_node(
                                sub,
                                value,
                                &json_path,
                                root_schema,
                                depth + 1,
                                ref_chain_depth,
                                forbid_derived_parent,
                            ) {
                                Ok(()) => {
                                    matched = true;
                                    break;
                                }
                                Err(err) => {
                                    best_err = Some(pick_more_specific_error(best_err, err));
                                }
                            }
                        }
                        if !matched {
                            return Err(best_err.unwrap_or_else(|| {
                                SceneError::new(
                                    SceneErrorCode::ErrSchemaValidation,
                                    &json_path,
                                    "value did not satisfy any branch of 'anyOf'",
                                )
                            }));
                        }
                    }

                    if let Some(Value::Array(one_of)) = s_obj.get("oneOf") {
                        if is_op_discriminated_union(one_of, root_schema) {
                            let resolved = resolve_op_discriminated_branch(
                                one_of,
                                value,
                                &json_path,
                                root_schema,
                            )?;
                            stack.push(ValidationWork::Node {
                                schema: resolved,
                                value,
                                json_path: json_path.clone(),
                                depth: depth + 1,
                                ref_chain_depth,
                            });
                        } else {
                            self.validate_one_of(
                                one_of,
                                value,
                                &json_path,
                                root_schema,
                                depth,
                                ref_chain_depth,
                                forbid_derived_parent,
                            )?;
                        }
                    }

                    if let Some(not_schema) = s_obj.get("not") {
                        if self
                            .validate_node(
                                not_schema,
                                value,
                                &json_path,
                                root_schema,
                                depth + 1,
                                ref_chain_depth,
                                forbid_derived_parent,
                            )
                            .is_ok()
                        {
                            return Err(SceneError::new(
                                SceneErrorCode::ErrSchemaValidation,
                                &json_path,
                                "value matched forbidden 'not' sub-schema",
                            ));
                        }
                    }

                    if let Some(if_schema) = s_obj.get("if") {
                        if self
                            .validate_node(
                                if_schema,
                                value,
                                &json_path,
                                root_schema,
                                depth + 1,
                                ref_chain_depth,
                                forbid_derived_parent,
                            )
                            .is_ok()
                        {
                            if let Some(then_schema) = s_obj.get("then") {
                                stack.push(ValidationWork::Node {
                                    schema: then_schema,
                                    value,
                                    json_path,
                                    depth: depth + 1,
                                    ref_chain_depth,
                                });
                            }
                        } else if let Some(else_schema) = s_obj.get("else") {
                            stack.push(ValidationWork::Node {
                                schema: else_schema,
                                value,
                                json_path,
                                depth: depth + 1,
                                ref_chain_depth,
                            });
                        }
                    }
                }
                ValidationWork::Node {
                    schema,
                    value,
                    json_path,
                    depth,
                    ref_chain_depth,
                } => {
                    if depth > MAX_SCHEMA_VALIDATION_DEPTH
                        || ref_chain_depth > MAX_SCHEMA_REF_CHAIN_DEPTH
                    {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrSchemaValidation,
                            json_path,
                            "JSON Schema validation recursion depth exceeded",
                        ));
                    }

                    if let Some(b) = schema.as_bool() {
                        if b {
                            continue;
                        }
                        return Err(SceneError::new(
                            SceneErrorCode::ErrSchemaValidation,
                            json_path,
                            "value is disallowed by false schema",
                        ));
                    }

                    let Some(s_obj) = schema.as_object() else {
                        continue;
                    };

                    let mut pending: Vec<ValidationWork<'_>> = Vec::new();

                    // 1. $ref resolution with semantic error-code routing
                    if let Some(Value::String(ref_str)) = s_obj.get("$ref") {
                        match ref_str.as_str() {
                            "#/$defs/component_map" => {
                                self.validate_component_map_value(
                                    value,
                                    &json_path,
                                    forbid_derived_parent,
                                )?;
                            }
                            "#/$defs/component_name" => {
                                let Some(name) = value.as_str() else {
                                    return Err(SceneError::new(
                                        SceneErrorCode::ErrSchemaValidation,
                                        json_path,
                                        "expected component name string",
                                    ));
                                };
                                if self.component_registry.get(name).is_none() {
                                    return Err(SceneError::new(
                                        SceneErrorCode::ErrUnknownComponent,
                                        json_path,
                                        format!("unknown component '{name}'"),
                                    )
                                    .with_hint(self.component_registry.known_components_hint()));
                                }
                                if forbid_derived_parent && name == Parent::NAME {
                                    return Err(derived_parent_component_error(json_path));
                                }
                            }
                            "#/$defs/semantic_id" => {
                                let Some(id) = value.as_str() else {
                                    return Err(SceneError::new(
                                        SceneErrorCode::ErrSchemaValidation,
                                        json_path,
                                        "expected semantic identifier string",
                                    ));
                                };
                                validate_semantic_id(id, &json_path)?;
                            }
                            "#/$defs/relative_path" => {
                                let Some(p) = value.as_str() else {
                                    return Err(SceneError::new(
                                        SceneErrorCode::ErrSchemaValidation,
                                        json_path,
                                        "expected relative path string",
                                    ));
                                };
                                let _ = validate_relative_path(p, &json_path)?;
                            }
                            "#/$defs/prefab_ref" => {
                                let Some(p) = value.as_str() else {
                                    return Err(SceneError::new(
                                        SceneErrorCode::ErrSchemaValidation,
                                        json_path,
                                        "expected prefab reference string",
                                    ));
                                };
                                validate_prefab_ref(p, &json_path)?;
                            }
                            "#/$defs/entity_asset_bindings" => {
                                validate_asset_bindings_object_semantics(value, &json_path, false)?;
                                let target = resolve_internal_ref(
                                    root_schema,
                                    "#/$defs/entity_asset_bindings",
                                )
                                .ok_or_else(|| {
                                    SceneError::new(
                                        SceneErrorCode::ErrSchemaValidation,
                                        &json_path,
                                        "unresolvable schema $ref '#/$defs/entity_asset_bindings'",
                                    )
                                })?;
                                pending.push(ValidationWork::Node {
                                    schema: target,
                                    value,
                                    json_path: json_path.clone(),
                                    depth: depth + 1,
                                    ref_chain_depth: ref_chain_depth + 1,
                                });
                            }
                            "#/$defs/asset_bindings_patch" => {
                                validate_asset_bindings_object_semantics(value, &json_path, true)?;
                                let target = resolve_internal_ref(
                                    root_schema,
                                    "#/$defs/asset_bindings_patch",
                                )
                                .ok_or_else(|| {
                                    SceneError::new(
                                        SceneErrorCode::ErrSchemaValidation,
                                        &json_path,
                                        "unresolvable schema $ref '#/$defs/asset_bindings_patch'",
                                    )
                                })?;
                                pending.push(ValidationWork::Node {
                                    schema: target,
                                    value,
                                    json_path: json_path.clone(),
                                    depth: depth + 1,
                                    ref_chain_depth: ref_chain_depth + 1,
                                });
                            }
                            other => {
                                let target =
                                    resolve_internal_ref(root_schema, other).ok_or_else(|| {
                                        SceneError::new(
                                            SceneErrorCode::ErrSchemaValidation,
                                            &json_path,
                                            format!("unresolvable schema $ref '{other}'"),
                                        )
                                    })?;
                                if s_obj.len() == 1 {
                                    stack.push(ValidationWork::Node {
                                        schema: target,
                                        value,
                                        json_path,
                                        depth: depth + 1,
                                        ref_chain_depth: ref_chain_depth + 1,
                                    });
                                    continue;
                                }
                                pending.push(ValidationWork::Node {
                                    schema: target,
                                    value,
                                    json_path: json_path.clone(),
                                    depth: depth + 1,
                                    ref_chain_depth: ref_chain_depth + 1,
                                });
                            }
                        }
                    }

                    // 2. type
                    if let Some(type_val) = s_obj.get("type") {
                        if !matches_json_type(type_val, value) {
                            return Err(SceneError::new(
                                SceneErrorCode::ErrSchemaValidation,
                                json_path,
                                format!(
                                    "type mismatch: expected {}, got {}",
                                    type_val,
                                    json_value_kind(value)
                                ),
                            ));
                        }
                    }

                    // 3. const
                    if let Some(const_val) = s_obj.get("const") {
                        if !json_values_equal(const_val, value) {
                            return Err(SceneError::new(
                                SceneErrorCode::ErrSchemaValidation,
                                json_path,
                                format!("value must equal constant {const_val}"),
                            ));
                        }
                    }

                    // 4. enum
                    if let Some(Value::Array(variants)) = s_obj.get("enum") {
                        if !variants.iter().any(|v| json_values_equal(v, value)) {
                            return Err(SceneError::new(
                                SceneErrorCode::ErrSchemaValidation,
                                json_path,
                                format!("value {value} is not one of the allowed enum values"),
                            ));
                        }
                    }

                    // 5. Numeric keywords
                    if value.is_number() {
                        validate_numeric_keywords(s_obj, value, &json_path)?;
                    }

                    // 6. String keywords
                    if let Some(s) = value.as_str() {
                        validate_string_keywords(s_obj, s, &json_path)?;
                    }

                    // 7. Array keywords
                    if let Some(arr) = value.as_array() {
                        if let Some(min_items) = s_obj.get("minItems").and_then(Value::as_u64) {
                            if (arr.len() as u64) < min_items {
                                return Err(SceneError::new(
                                    SceneErrorCode::ErrSchemaValidation,
                                    json_path,
                                    format!(
                                        "array length {} is less than minItems {min_items}",
                                        arr.len()
                                    ),
                                ));
                            }
                        }
                        if let Some(max_items) = s_obj.get("maxItems").and_then(Value::as_u64) {
                            if (arr.len() as u64) > max_items {
                                return Err(SceneError::new(
                                    SceneErrorCode::ErrSchemaValidation,
                                    json_path,
                                    format!(
                                        "array length {} exceeds maxItems {max_items}",
                                        arr.len()
                                    ),
                                ));
                            }
                        }
                        if s_obj.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
                            for i in 0..arr.len() {
                                for j in (i + 1)..arr.len() {
                                    if json_values_equal(&arr[i], &arr[j]) {
                                        return Err(SceneError::new(
                                            SceneErrorCode::ErrSchemaValidation,
                                            join_json_pointer_index(&json_path, j),
                                            "array contains duplicate item where uniqueItems is required",
                                        ));
                                    }
                                }
                            }
                        }

                        let prefix_len =
                            if let Some(Value::Array(prefix_schemas)) = s_obj.get("prefixItems") {
                                for (i, (item_val, item_schema)) in
                                    arr.iter().zip(prefix_schemas.iter()).enumerate()
                                {
                                    pending.push(ValidationWork::Node {
                                        schema: item_schema,
                                        value: item_val,
                                        json_path: join_json_pointer_index(&json_path, i),
                                        depth: depth + 1,
                                        ref_chain_depth: 0,
                                    });
                                }
                                prefix_schemas.len()
                            } else {
                                0
                            };

                        if let Some(items_schema) = s_obj.get("items") {
                            for (i, item_val) in arr.iter().enumerate().skip(prefix_len) {
                                pending.push(ValidationWork::Node {
                                    schema: items_schema,
                                    value: item_val,
                                    json_path: join_json_pointer_index(&json_path, i),
                                    depth: depth + 1,
                                    ref_chain_depth: 0,
                                });
                            }
                        }
                    }

                    // 8. Object keywords
                    if let Some(obj) = value.as_object() {
                        if let Some(min_props) = s_obj.get("minProperties").and_then(Value::as_u64)
                        {
                            if (obj.len() as u64) < min_props {
                                return Err(SceneError::new(
                                    SceneErrorCode::ErrSchemaValidation,
                                    json_path,
                                    format!(
                                        "object has {} properties, fewer than minProperties {min_props}",
                                        obj.len()
                                    ),
                                ));
                            }
                        }
                        if let Some(max_props) = s_obj.get("maxProperties").and_then(Value::as_u64)
                        {
                            if (obj.len() as u64) > max_props {
                                return Err(SceneError::new(
                                    SceneErrorCode::ErrSchemaValidation,
                                    json_path,
                                    format!(
                                        "object has {} properties, exceeding maxProperties {max_props}",
                                        obj.len()
                                    ),
                                ));
                            }
                        }

                        if let Some(Value::Array(req_keys)) = s_obj.get("required") {
                            for req in req_keys {
                                if let Some(req_key) = req.as_str() {
                                    if !obj.contains_key(req_key) {
                                        return Err(SceneError::new(
                                            SceneErrorCode::ErrSchemaValidation,
                                            json_path,
                                            format!("missing required property '{req_key}'"),
                                        ));
                                    }
                                }
                            }
                        }

                        if let Some(Value::Object(dep_req)) = s_obj.get("dependentRequired") {
                            for (trigger_key, required_list) in dep_req {
                                if obj.contains_key(trigger_key) {
                                    if let Some(req_arr) = required_list.as_array() {
                                        for req in req_arr {
                                            if let Some(req_key) = req.as_str() {
                                                if !obj.contains_key(req_key) {
                                                    return Err(SceneError::new(
                                                        SceneErrorCode::ErrSchemaValidation,
                                                        json_path,
                                                        format!(
                                                            "property '{trigger_key}' requires sibling property '{req_key}'"
                                                        ),
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let props_map = s_obj.get("properties").and_then(Value::as_object);
                        let pattern_props_map =
                            s_obj.get("patternProperties").and_then(Value::as_object);
                        let additional_schema = s_obj.get("additionalProperties");

                        for (key, prop_val) in obj {
                            let prop_path = join_json_pointer(&json_path, key);
                            let mut matched = false;

                            if let Some(props) = props_map {
                                if let Some(prop_schema) = props.get(key) {
                                    matched = true;
                                    pending.push(ValidationWork::Node {
                                        schema: prop_schema,
                                        value: prop_val,
                                        json_path: prop_path.clone(),
                                        depth: depth + 1,
                                        ref_chain_depth: 0,
                                    });
                                }
                            }

                            if let Some(pat_props) = pattern_props_map {
                                for (pattern, pat_schema) in pat_props {
                                    if matches_supported_pattern(pattern, key, &prop_path)? {
                                        matched = true;
                                        pending.push(ValidationWork::Node {
                                            schema: pat_schema,
                                            value: prop_val,
                                            json_path: prop_path.clone(),
                                            depth: depth + 1,
                                            ref_chain_depth: 0,
                                        });
                                    }
                                }
                            }

                            if !matched {
                                if let Some(add_schema) = additional_schema {
                                    if add_schema == &Value::Bool(false) {
                                        pending.push(ValidationWork::RejectAdditionalProperty {
                                            json_path: prop_path,
                                            key: key.as_str(),
                                        });
                                    } else {
                                        pending.push(ValidationWork::Node {
                                            schema: add_schema,
                                            value: prop_val,
                                            json_path: prop_path,
                                            depth: depth + 1,
                                            ref_chain_depth: 0,
                                        });
                                    }
                                }
                            }
                        }
                    }

                    // 9. Combinators: defer until after child properties/items to preserve order
                    if s_obj.contains_key("allOf")
                        || s_obj.contains_key("anyOf")
                        || s_obj.contains_key("oneOf")
                        || s_obj.contains_key("not")
                        || s_obj.contains_key("if")
                    {
                        pending.push(ValidationWork::Combinators {
                            s_obj,
                            value,
                            json_path,
                            depth,
                            ref_chain_depth,
                        });
                    }

                    stack.extend(pending.into_iter().rev());
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_one_of(
        &self,
        branches: &[Value],
        value: &Value,
        json_path: &str,
        root_schema: &Value,
        depth: usize,
        ref_chain_depth: usize,
        forbid_derived_parent: bool,
    ) -> SceneResult<()> {
        let mut pass_count = 0usize;
        let mut best_err: Option<SceneError> = None;
        for branch in branches {
            match self.validate_node(
                branch,
                value,
                json_path,
                root_schema,
                depth + 1,
                ref_chain_depth,
                forbid_derived_parent,
            ) {
                Ok(()) => pass_count += 1,
                Err(err) => {
                    best_err = Some(pick_more_specific_error(best_err, err));
                }
            }
        }
        if pass_count == 1 {
            Ok(())
        } else if pass_count > 1 {
            Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("value matched {pass_count} branches of 'oneOf' (expected exactly 1)"),
            ))
        } else {
            Err(best_err.unwrap_or_else(|| {
                SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    json_path,
                    "value did not match any branch of 'oneOf'",
                )
            }))
        }
    }
}

fn resolve_op_discriminated_branch<'a>(
    branches: &'a [Value],
    value: &Value,
    json_path: &str,
    root_schema: &'a Value,
) -> SceneResult<&'a Value> {
    let Some(obj) = value.as_object() else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPatchOp,
            json_path,
            "patch operation must be a JSON object",
        ));
    };
    let op_path = join_json_pointer(json_path, "op");
    let Some(op_name) = obj.get("op").and_then(Value::as_str) else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPatchOp,
            op_path,
            "patch operation requires string field 'op'",
        ));
    };
    for branch in branches {
        let resolved = resolve_maybe_ref(branch, root_schema);
        if branch_op_const(resolved) == Some(op_name) {
            return Ok(resolved);
        }
    }
    Err(SceneError::new(
        SceneErrorCode::ErrInvalidPatchOp,
        op_path,
        format!("unknown patch operation '{op_name}'"),
    ))
}

fn error_specificity(code: SceneErrorCode) -> u8 {
    match code {
        SceneErrorCode::ErrUnknownComponent
        | SceneErrorCode::ErrUnknownField
        | SceneErrorCode::ErrInvalidFieldValue
        | SceneErrorCode::ErrNonFiniteNumber
        | SceneErrorCode::ErrInvalidSemanticId
        | SceneErrorCode::ErrInvalidPath
        | SceneErrorCode::ErrInvalidPatchOp
        | SceneErrorCode::ErrUnsupportedSchemaVersion => 2,
        SceneErrorCode::ErrSchemaValidation => 1,
        _ => 2,
    }
}

fn pick_more_specific_error(prev: Option<SceneError>, candidate: SceneError) -> SceneError {
    match prev {
        None => candidate,
        Some(existing) => {
            let p_score = error_specificity(existing.code);
            let c_score = error_specificity(candidate.code);
            if c_score > p_score
                || (c_score == p_score && candidate.json_path.len() > existing.json_path.len())
            {
                candidate
            } else {
                existing
            }
        }
    }
}

fn resolve_maybe_ref<'a>(schema: &'a Value, root_schema: &'a Value) -> &'a Value {
    if let Some(ref_str) = schema.get("$ref").and_then(Value::as_str) {
        if let Some(target) = resolve_internal_ref(root_schema, ref_str) {
            return target;
        }
    }
    schema
}

fn branch_op_const(schema: &Value) -> Option<&str> {
    schema.get("properties")?.get("op")?.get("const")?.as_str()
}

fn is_op_discriminated_union(branches: &[Value], root_schema: &Value) -> bool {
    !branches.is_empty()
        && branches
            .iter()
            .all(|b| branch_op_const(resolve_maybe_ref(b, root_schema)).is_some())
}

fn resolve_internal_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    if reference == "#" {
        return Some(root);
    }
    let pointer = reference.strip_prefix("#/")?;
    let mut current = root;
    for raw_segment in pointer.split('/') {
        let segment = unescape_json_pointer_segment(raw_segment);
        match current {
            Value::Object(map) => current = map.get(&segment)?,
            Value::Array(arr) => {
                let idx = segment.parse::<usize>().ok()?;
                current = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(current)
}

fn unescape_json_pointer_segment(segment: &str) -> String {
    segment.replace("~1", "/").replace("~0", "~")
}

fn json_value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn is_json_integer(value: &Value) -> bool {
    let Value::Number(num) = value else {
        return false;
    };
    if num.is_i64() || num.is_u64() {
        return true;
    }
    num.as_f64()
        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

fn matches_single_type(expected: &str, value: &Value) -> bool {
    match expected {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => is_json_integer(value),
        _ => false,
    }
}

fn matches_json_type(type_val: &Value, value: &Value) -> bool {
    match type_val {
        Value::String(s) => matches_single_type(s, value),
        Value::Array(arr) => arr
            .iter()
            .filter_map(Value::as_str)
            .any(|s| matches_single_type(s, value)),
        _ => false,
    }
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            compare_json_numbers(x, y) == Some(core::cmp::Ordering::Equal)
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(l, r)| json_values_equal(l, r))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|yv| json_values_equal(v, yv)))
        }
        _ => false,
    }
}

fn compare_json_numbers(a: &Number, b: &Number) -> Option<core::cmp::Ordering> {
    if let (Some(x), Some(y)) = (a.as_i64(), b.as_i64()) {
        return Some(x.cmp(&y));
    }
    if let (Some(x), Some(y)) = (a.as_u64(), b.as_u64()) {
        return Some(x.cmp(&y));
    }
    if let (Some(x), Some(y)) = (a.as_i64(), b.as_u64()) {
        return Some(if x < 0 {
            core::cmp::Ordering::Less
        } else {
            (x as u64).cmp(&y)
        });
    }
    if let (Some(x), Some(y)) = (a.as_u64(), b.as_i64()) {
        return Some(if y < 0 {
            core::cmp::Ordering::Greater
        } else {
            x.cmp(&(y as u64))
        });
    }
    let xf = a.as_f64()?;
    let yf = b.as_f64()?;
    xf.partial_cmp(&yf)
}

fn validate_numeric_keywords(
    s_obj: &Map<String, Value>,
    value: &Value,
    json_path: &str,
) -> SceneResult<()> {
    let Value::Number(val_num) = value else {
        return Ok(());
    };
    if let Some(Value::Number(min_num)) = s_obj.get("minimum") {
        if compare_json_numbers(val_num, min_num) == Some(core::cmp::Ordering::Less) {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("number {val_num} is less than minimum {min_num}"),
            ));
        }
    }
    if let Some(Value::Number(max_num)) = s_obj.get("maximum") {
        if compare_json_numbers(val_num, max_num) == Some(core::cmp::Ordering::Greater) {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("number {val_num} exceeds maximum {max_num}"),
            ));
        }
    }
    if let Some(Value::Number(ex_min)) = s_obj.get("exclusiveMinimum") {
        if matches!(
            compare_json_numbers(val_num, ex_min),
            Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
        ) {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("number {val_num} must be strictly greater than {ex_min}"),
            ));
        }
    }
    if let Some(Value::Number(ex_max)) = s_obj.get("exclusiveMaximum") {
        if matches!(
            compare_json_numbers(val_num, ex_max),
            Some(core::cmp::Ordering::Greater | core::cmp::Ordering::Equal)
        ) {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("number {val_num} must be strictly less than {ex_max}"),
            ));
        }
    }
    Ok(())
}

fn validate_string_keywords(
    s_obj: &Map<String, Value>,
    s: &str,
    json_path: &str,
) -> SceneResult<()> {
    let char_len = s.chars().count() as u64;
    if let Some(min_len) = s_obj.get("minLength").and_then(Value::as_u64) {
        if char_len < min_len {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("string length {char_len} is less than minLength {min_len}"),
            ));
        }
    }
    if let Some(max_len) = s_obj.get("maxLength").and_then(Value::as_u64) {
        if char_len > max_len {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("string length {char_len} exceeds maxLength {max_len}"),
            ));
        }
    }
    if let Some(pattern) = s_obj.get("pattern").and_then(Value::as_str) {
        if !matches_supported_pattern(pattern, s, json_path)? {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                json_path,
                format!("string '{s}' does not match required pattern '{pattern}'"),
            ));
        }
    }
    if let Some(fmt_name) = s_obj.get("format").and_then(Value::as_str) {
        match fmt_name {
            "semantic_id" => validate_semantic_id(s, json_path)?,
            "relative_path" => {
                let _ = validate_relative_path(s, json_path)?;
            }
            "prefab_ref" => validate_prefab_ref(s, json_path)?,
            _ => {}
        }
    }
    Ok(())
}

fn is_ascii_ident(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn matches_supported_pattern(pattern: &str, s: &str, json_path: &str) -> SceneResult<bool> {
    match pattern {
        "^[A-Za-z_][A-Za-z0-9_.-]{0,127}$" => Ok(crate::model::is_valid_semantic_id(s)),
        "^[A-Za-z_][A-Za-z0-9_]*$" => Ok(is_ascii_ident(s)),
        _ => Err(SceneError::new(
            SceneErrorCode::ErrSchemaValidation,
            json_path,
            format!("unsupported JSON Schema pattern '{pattern}'"),
        )),
    }
}

// -----------------------------------------------------------------------------
// Embedded Draft 2020-12 JSON Schema Builders
// -----------------------------------------------------------------------------

fn semantic_id_def() -> Value {
    json!({
        "type": "string",
        "minLength": 1,
        "maxLength": MAX_SEMANTIC_ID_LEN,
        "pattern": "^[A-Za-z_][A-Za-z0-9_.-]{0,127}$",
        "format": "semantic_id"
    })
}

fn relative_path_def() -> Value {
    json!({
        "type": "string",
        "minLength": 1,
        "format": "relative_path"
    })
}

fn prefab_ref_def() -> Value {
    json!({
        "type": "string",
        "minLength": 1,
        "format": "prefab_ref"
    })
}

fn validate_asset_bindings_object_semantics(
    value: &Value,
    json_path: &str,
    allow_null_material_slots: bool,
) -> SceneResult<()> {
    let Some(obj) = value.as_object() else {
        return Ok(());
    };

    for path_field in ["mesh", "sound", "sprite", "flipbook", "collider_mesh"] {
        if let Some(Value::String(s)) = obj.get(path_field) {
            let _ = validate_asset_path(s, &join_json_pointer(json_path, path_field))?;
        }
    }

    for sym_field in ["anim_clip", "bone_socket"] {
        if let Some(Value::String(s)) = obj.get(sym_field) {
            validate_asset_symbol_id(s, &join_json_pointer(json_path, sym_field))?;
        }
    }

    if let Some(Value::String(shading)) = obj.get("shading") {
        validate_asset_shading(shading, &join_json_pointer(json_path, "shading"))?;
    }

    if let Some(Value::String(shader)) = obj.get("shader") {
        let _ = validate_shader_path(shader, &join_json_pointer(json_path, "shader"))?;
    }

    if let Some(mat_val) = obj.get("material") {
        let mat_ptr = join_json_pointer(json_path, "material");
        if let Some(s) = mat_val.as_str() {
            let _ = validate_and_normalize_material_value(s, &mat_ptr)?;
        }
        if let Some(star_val) = obj
            .get("materials")
            .and_then(Value::as_object)
            .and_then(|m| m.get("*"))
            && !json_values_equal(mat_val, star_val)
        {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                mat_ptr,
                "conflicting singular 'material' and 'materials[\"*\"]' values",
            ));
        }
    }

    if let Some(Value::Object(mats)) = obj.get("materials") {
        let mats_base = join_json_pointer(json_path, "materials");
        for (slot, val) in mats {
            let slot_ptr = join_json_pointer(&mats_base, slot);
            validate_asset_symbol_id(slot, &slot_ptr)?;
            if let Some(s) = val.as_str() {
                let _ = validate_and_normalize_material_value(s, &slot_ptr)?;
            } else if val.is_null() && !allow_null_material_slots {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    slot_ptr,
                    "material slot value cannot be null outside patch operations",
                ));
            }
        }
    }

    if !allow_null_material_slots && let Some(Value::Array(cleared)) = obj.get("cleared") {
        let cleared_base = join_json_pointer(json_path, "cleared");
        for (idx, item) in cleared.iter().enumerate() {
            let item_ptr = join_json_pointer_index(&cleared_base, idx);
            if let Some(entry) = item.as_str() {
                validate_asset_cleared_entry(entry, &item_ptr)?;
                let conflicts = if let Some(slot) = entry.strip_prefix("materials:") {
                    obj.get("materials")
                        .and_then(Value::as_object)
                        .and_then(|m| m.get(slot))
                        .is_some_and(|v| !v.is_null())
                        || (slot == "*" && obj.get("material").is_some_and(|v| !v.is_null()))
                } else {
                    obj.get(entry).is_some_and(|v| !v.is_null())
                };
                if conflicts {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidFieldValue,
                        item_ptr,
                        format!(
                            "asset binding '{entry}' cannot be both set and listed in 'cleared'"
                        ),
                    ));
                }
            }
        }
    }

    Ok(())
}

fn entity_asset_bindings_def() -> Value {
    let nullable_asset_path = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "string", "minLength": 1, "maxLength": MAX_ASSET_PATH_LEN }
        ]
    });
    let nullable_symbol = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "string", "minLength": 1, "maxLength": MAX_SEMANTIC_ID_LEN }
        ]
    });
    let nullable_bool = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "boolean" }
        ]
    });
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "mesh": nullable_asset_path,
            "material": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "string", "minLength": 1, "maxLength": MAX_ASSET_PATH_LEN }
                ]
            },
            "materials": {
                "type": "object",
                "additionalProperties": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_ASSET_PATH_LEN
                }
            },
            "shading": {
                "type": "string",
                "enum": ["pbr", "toon"]
            },
            "shader": nullable_asset_path,
            "anim_clip": nullable_symbol,
            "bone_socket": nullable_symbol,
            "sound": nullable_asset_path,
            "sprite": nullable_asset_path,
            "flipbook": nullable_asset_path,
            "collider_mesh": nullable_asset_path,
            "use_mesh_collider": nullable_bool,
            "collider_flags": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "minimum": 0, "maximum": u8::MAX }
                ]
            },
            "collision_groups": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "minimum": 0, "maximum": u32::MAX }
                ]
            },
            "collision_mask": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "minimum": 0, "maximum": u32::MAX }
                ]
            },
            "cleared": {
                "type": "array",
                "uniqueItems": true,
                "items": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SEMANTIC_ID_LEN + 10
                }
            }
        }
    })
}

fn asset_bindings_patch_def() -> Value {
    let nullable_asset_path = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "string", "minLength": 1, "maxLength": MAX_ASSET_PATH_LEN }
        ]
    });
    let nullable_symbol = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "string", "minLength": 1, "maxLength": MAX_SEMANTIC_ID_LEN }
        ]
    });
    let nullable_bool = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "boolean" }
        ]
    });
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "mesh": nullable_asset_path,
            "material": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "string", "minLength": 1, "maxLength": MAX_ASSET_PATH_LEN }
                ]
            },
            "materials": {
                "type": "object",
                "additionalProperties": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "string", "minLength": 1, "maxLength": MAX_ASSET_PATH_LEN }
                    ]
                }
            },
            "clear_materials": { "type": "boolean" },
            "shading": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "string", "enum": ["pbr", "toon"] }
                ]
            },
            "shader": nullable_asset_path,
            "anim_clip": nullable_symbol,
            "bone_socket": nullable_symbol,
            "sound": nullable_asset_path,
            "sprite": nullable_asset_path,
            "flipbook": nullable_asset_path,
            "collider_mesh": nullable_asset_path,
            "use_mesh_collider": nullable_bool,
            "collider_flags": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "minimum": 0, "maximum": u8::MAX }
                ]
            },
            "collision_groups": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "minimum": 0, "maximum": u32::MAX }
                ]
            },
            "collision_mask": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "minimum": 0, "maximum": u32::MAX }
                ]
            }
        }
    })
}

fn camera_def() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["projection", "pos", "target"],
        "properties": {
            "projection": {
                "type": "string",
                "enum": ["orthographic", "perspective"]
            },
            "pos": { "$ref": "#/$defs/vec3" },
            "target": { "$ref": "#/$defs/vec3" },
            "up": { "$ref": "#/$defs/vec3" },
            "fov_deg": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 180 }
                ]
            },
            "ortho_height": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "number", "exclusiveMinimum": 0 }
                ]
            },
            "near": { "type": "number", "exclusiveMinimum": 0 },
            "far": { "type": "number", "exclusiveMinimum": 0 }
        }
    })
}

fn environment_def() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "ambient_color": {
                "type": "array",
                "items": { "type": "number", "minimum": 0, "maximum": 1 },
                "minItems": 3,
                "maxItems": 3
            },
            "ambient_intensity": { "type": "number", "minimum": 0 },
            "clear_color": {
                "type": "array",
                "items": { "type": "number", "minimum": 0, "maximum": 1 },
                "minItems": 4,
                "maxItems": 4
            },
            "fog_enabled": { "type": "boolean" }
        }
    })
}

fn build_scene_schema() -> Value {
    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "$id": "https://tethys.engine/schemas/v1/scene.schema.json",
        "title": "Tethys Scene Document",
        "type": "object",
        "additionalProperties": false,
        "required": ["schema_version", "id", "camera"],
        "properties": {
            "schema_version": { "type": "integer", "const": SCENE_SCHEMA_VERSION },
            "id": { "$ref": "#/$defs/semantic_id" },
            "camera": { "$ref": "#/$defs/camera" },
            "environment": { "$ref": "#/$defs/environment" },
            "layers": {
                "type": "array",
                "uniqueItems": true,
                "items": { "$ref": "#/$defs/relative_path" }
            },
            "ui": {
                "type": "array",
                "uniqueItems": true,
                "items": { "$ref": "#/$defs/relative_path" }
            }
        },
        "$defs": {
            "semantic_id": semantic_id_def(),
            "relative_path": relative_path_def(),
            "vec3": {
                "type": "array",
                "items": { "type": "number" },
                "minItems": 3,
                "maxItems": 3
            },
            "camera": camera_def(),
            "environment": environment_def()
        }
    })
}

fn build_layer_schema(component_map_schema: &Value, component_names: &[Value]) -> Value {
    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "$id": "https://tethys.engine/schemas/v1/layer.schema.json",
        "title": "Tethys Scene Layer Document",
        "type": "object",
        "additionalProperties": false,
        "required": ["schema_version", "name"],
        "properties": {
            "schema_version": { "type": "integer", "const": LAYER_SCHEMA_VERSION },
            "name": { "$ref": "#/$defs/semantic_id" },
            "entities": {
                "type": "array",
                "items": { "$ref": "#/$defs/entity" }
            }
        },
        "$defs": {
            "semantic_id": semantic_id_def(),
            "prefab_ref": prefab_ref_def(),
            "component_name": {
                "type": "string",
                "enum": component_names
            },
            "component_map": component_map_schema,
            "entity_asset_bindings": entity_asset_bindings_def(),
            "entity": {
                "type": "object",
                "additionalProperties": false,
                "required": ["id"],
                "properties": {
                    "id": { "$ref": "#/$defs/semantic_id" },
                    "parent": {
                        "oneOf": [
                            { "type": "null" },
                            { "$ref": "#/$defs/semantic_id" }
                        ]
                    },
                    "prefab": {
                        "oneOf": [
                            { "type": "null" },
                            { "$ref": "#/$defs/prefab_ref" }
                        ]
                    },
                    "components": { "$ref": "#/$defs/component_map" },
                    "overrides": { "$ref": "#/$defs/component_map" },
                    "removed_components": {
                        "type": "array",
                        "uniqueItems": true,
                        "items": { "$ref": "#/$defs/component_name" }
                    },
                    "assets": { "$ref": "#/$defs/entity_asset_bindings" }
                },
                "if": {
                    "required": ["prefab"],
                    "properties": { "prefab": { "type": "string" } }
                },
                "then": {
                    "properties": {
                        "components": { "maxProperties": 0 }
                    }
                },
                "else": {
                    "properties": {
                        "overrides": { "maxProperties": 0 },
                        "removed_components": { "maxItems": 0 }
                    }
                }
            }
        }
    })
}

fn build_prefab_schema(component_map_schema: &Value, component_names: &[Value]) -> Value {
    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "$id": "https://tethys.engine/schemas/v1/prefab.schema.json",
        "title": "Tethys Prefab Document",
        "type": "object",
        "additionalProperties": false,
        "required": ["schema_version", "id"],
        "properties": {
            "schema_version": { "type": "integer", "const": PREFAB_SCHEMA_VERSION },
            "id": { "$ref": "#/$defs/semantic_id" },
            "extends": {
                "oneOf": [
                    { "type": "null" },
                    { "$ref": "#/$defs/prefab_ref" }
                ]
            },
            "components": { "$ref": "#/$defs/component_map" },
            "removed_components": {
                "type": "array",
                "uniqueItems": true,
                "items": { "$ref": "#/$defs/component_name" }
            },
            "assets": { "$ref": "#/$defs/entity_asset_bindings" }
        },
        "if": {
            "required": ["extends"],
            "properties": { "extends": { "type": "string" } }
        },
        "else": {
            "properties": {
                "removed_components": { "maxItems": 0 }
            }
        },
        "$defs": {
            "semantic_id": semantic_id_def(),
            "prefab_ref": prefab_ref_def(),
            "component_name": {
                "type": "string",
                "enum": component_names
            },
            "component_map": component_map_schema,
            "entity_asset_bindings": entity_asset_bindings_def()
        }
    })
}

fn build_components_schema() -> Value {
    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "$id": "https://tethys.engine/schemas/v1/components.schema.json",
        "title": "Tethys Custom POD Component Schema File",
        "type": "object",
        "additionalProperties": false,
        "required": ["schema_version", "components"],
        "properties": {
            "schema_version": { "type": "integer", "const": COMPONENT_SCHEMA_VERSION },
            "components": {
                "type": "object",
                "additionalProperties": false,
                "patternProperties": {
                    "^[A-Za-z_][A-Za-z0-9_]*$": { "$ref": "#/$defs/component_def" }
                }
            }
        },
        "$defs": {
            "pod_field_type": {
                "type": "string",
                "enum": [
                    "f32", "f64",
                    "i32", "u32", "i64", "u64",
                    "i16", "u16", "i8", "u8",
                    "bool",
                    "vec2", "vec3", "vec4", "quat",
                    "entity", "handle"
                ]
            },
            "field_def": {
                "type": "object",
                "additionalProperties": false,
                "required": ["name", "type"],
                "properties": {
                    "name": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"
                    },
                    "type": { "$ref": "#/$defs/pod_field_type" },
                    "default": {}
                }
            },
            "component_def": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "fields": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/field_def" }
                    }
                }
            }
        }
    })
}

fn ui_defs() -> Map<String, Value> {
    let mut defs = Map::new();
    defs.insert(
        "ui_node".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["id"],
            "properties": {
                "id": { "type": "string", "minLength": 1 },
                "z_index": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": i32::MIN, "maximum": i32::MAX }
                    ]
                },
                "visible": { "type": "boolean" },
                "interactive": { "type": "boolean" },
                "modal": { "type": "boolean" },
                "focusable": { "type": "boolean" },
                "tab_index": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": i32::MIN, "maximum": i32::MAX }
                    ]
                },
                "focus_neighbors": { "$ref": "#/$defs/focus_neighbors" },
                "text": {
                    "oneOf": [
                        { "type": "null" },
                        { "$ref": "#/$defs/ui_text" }
                    ]
                },
                "style": { "$ref": "#/$defs/ui_style" },
                "children": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/ui_node" }
                }
            }
        }),
    );
    defs.insert(
        "focus_neighbors".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "up": { "oneOf": [{ "type": "null" }, { "type": "string", "minLength": 1 }] },
                "down": { "oneOf": [{ "type": "null" }, { "type": "string", "minLength": 1 }] },
                "left": { "oneOf": [{ "type": "null" }, { "type": "string", "minLength": 1 }] },
                "right": { "oneOf": [{ "type": "null" }, { "type": "string", "minLength": 1 }] }
            }
        }),
    );
    defs.insert(
        "ui_text".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "content": { "type": "string" },
                "font_size": { "type": "number", "minimum": 0 },
                "line_height_ratio": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "number", "exclusiveMinimum": 0 }
                    ]
                },
                "advance_ratio": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "number", "exclusiveMinimum": 0 }
                    ]
                },
                "wrap": { "type": "boolean" }
            }
        }),
    );
    defs.insert(
        "ui_dimension".to_owned(),
        json!({
            "oneOf": [
                { "const": "auto" },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["px"],
                    "properties": { "px": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["percent"],
                    "properties": { "percent": { "type": "number", "minimum": 0 } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_length_percent".to_owned(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["px"],
                    "properties": { "px": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["percent"],
                    "properties": { "percent": { "type": "number", "minimum": 0 } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_length_percent_auto".to_owned(),
        json!({
            "oneOf": [
                { "const": "auto" },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["px"],
                    "properties": { "px": { "type": "number" } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["percent"],
                    "properties": { "percent": { "type": "number" } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_edges_lp".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "left": { "$ref": "#/$defs/ui_length_percent" },
                "right": { "$ref": "#/$defs/ui_length_percent" },
                "top": { "$ref": "#/$defs/ui_length_percent" },
                "bottom": { "$ref": "#/$defs/ui_length_percent" }
            }
        }),
    );
    defs.insert(
        "ui_edges_auto".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "left": { "$ref": "#/$defs/ui_length_percent_auto" },
                "right": { "$ref": "#/$defs/ui_length_percent_auto" },
                "top": { "$ref": "#/$defs/ui_length_percent_auto" },
                "bottom": { "$ref": "#/$defs/ui_length_percent_auto" }
            }
        }),
    );
    defs.insert(
        "ui_size_lp".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "width": { "$ref": "#/$defs/ui_length_percent" },
                "height": { "$ref": "#/$defs/ui_length_percent" }
            }
        }),
    );
    defs.insert(
        "ui_min_track_size".to_owned(),
        json!({
            "oneOf": [
                { "type": "string", "enum": ["auto", "min_content", "max_content"] },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["px"],
                    "properties": { "px": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["percent"],
                    "properties": { "percent": { "type": "number", "minimum": 0 } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_max_track_size".to_owned(),
        json!({
            "oneOf": [
                { "type": "string", "enum": ["auto", "min_content", "max_content"] },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["px"],
                    "properties": { "px": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["percent"],
                    "properties": { "percent": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["fr"],
                    "properties": { "fr": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["fit_content"],
                    "properties": { "fit_content": { "$ref": "#/$defs/ui_length_percent" } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_grid_track_size".to_owned(),
        json!({
            "oneOf": [
                { "type": "string", "enum": ["auto", "min_content", "max_content"] },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["px"],
                    "properties": { "px": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["percent"],
                    "properties": { "percent": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["fr"],
                    "properties": { "fr": { "type": "number", "minimum": 0 } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["fit_content"],
                    "properties": { "fit_content": { "$ref": "#/$defs/ui_length_percent" } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["min_max"],
                    "properties": {
                        "min_max": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["min", "max"],
                            "properties": {
                                "min": { "$ref": "#/$defs/ui_min_track_size" },
                                "max": { "$ref": "#/$defs/ui_max_track_size" }
                            }
                        }
                    }
                }
            ]
        }),
    );
    defs.insert(
        "ui_grid_track_repetition".to_owned(),
        json!({
            "oneOf": [
                { "type": "string", "enum": ["auto_fill", "auto_fit"] },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["count"],
                    "properties": { "count": { "type": "integer", "minimum": 1, "maximum": u16::MAX } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_grid_track".to_owned(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["single"],
                    "properties": { "single": { "$ref": "#/$defs/ui_grid_track_size" } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["repeat"],
                    "properties": {
                        "repeat": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["repetition", "tracks"],
                            "properties": {
                                "repetition": { "$ref": "#/$defs/ui_grid_track_repetition" },
                                "tracks": {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": { "$ref": "#/$defs/ui_grid_track_size" }
                                }
                            }
                        }
                    }
                }
            ]
        }),
    );
    defs.insert(
        "ui_grid_placement".to_owned(),
        json!({
            "oneOf": [
                { "const": "auto" },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["line"],
                    "properties": { "line": { "type": "integer", "minimum": i16::MIN, "maximum": i16::MAX } }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["span"],
                    "properties": { "span": { "type": "integer", "minimum": 1, "maximum": u16::MAX } }
                }
            ]
        }),
    );
    defs.insert(
        "ui_grid_line".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "start": { "$ref": "#/$defs/ui_grid_placement" },
                "end": { "$ref": "#/$defs/ui_grid_placement" }
            }
        }),
    );
    defs.insert(
        "ui_style".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "display": { "type": "string", "enum": ["flex", "grid", "block", "none"] },
                "position": { "type": "string", "enum": ["relative", "absolute"] },
                "flex_direction": {
                    "type": "string",
                    "enum": ["row", "column", "row_reverse", "column_reverse"]
                },
                "flex_wrap": {
                    "type": "string",
                    "enum": ["no_wrap", "wrap", "wrap_reverse"]
                },
                "justify_content": {
                    "oneOf": [
                        { "type": "null" },
                        {
                            "type": "string",
                            "enum": [
                                "start", "end", "flex_start", "flex_end", "center",
                                "stretch", "space_between", "space_evenly", "space_around"
                            ]
                        }
                    ]
                },
                "align_items": {
                    "oneOf": [
                        { "type": "null" },
                        {
                            "type": "string",
                            "enum": [
                                "start", "end", "flex_start", "flex_end",
                                "center", "baseline", "stretch"
                            ]
                        }
                    ]
                },
                "align_self": {
                    "oneOf": [
                        { "type": "null" },
                        {
                            "type": "string",
                            "enum": [
                                "start", "end", "flex_start", "flex_end",
                                "center", "baseline", "stretch"
                            ]
                        }
                    ]
                },
                "align_content": {
                    "oneOf": [
                        { "type": "null" },
                        {
                            "type": "string",
                            "enum": [
                                "start", "end", "flex_start", "flex_end", "center",
                                "stretch", "space_between", "space_evenly", "space_around"
                            ]
                        }
                    ]
                },
                "width": { "$ref": "#/$defs/ui_dimension" },
                "height": { "$ref": "#/$defs/ui_dimension" },
                "min_width": { "$ref": "#/$defs/ui_dimension" },
                "min_height": { "$ref": "#/$defs/ui_dimension" },
                "max_width": { "$ref": "#/$defs/ui_dimension" },
                "max_height": { "$ref": "#/$defs/ui_dimension" },
                "margin": { "$ref": "#/$defs/ui_edges_auto" },
                "padding": { "$ref": "#/$defs/ui_edges_lp" },
                "border": { "$ref": "#/$defs/ui_edges_lp" },
                "inset": { "$ref": "#/$defs/ui_edges_auto" },
                "gap": { "$ref": "#/$defs/ui_size_lp" },
                "flex_grow": { "type": "number", "minimum": 0 },
                "flex_shrink": { "type": "number", "minimum": 0 },
                "flex_basis": { "$ref": "#/$defs/ui_dimension" },
                "aspect_ratio": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "number", "exclusiveMinimum": 0 }
                    ]
                },
                "overflow_x": { "type": "string", "enum": ["visible", "clip", "hidden", "scroll"] },
                "overflow_y": { "type": "string", "enum": ["visible", "clip", "hidden", "scroll"] },
                "grid_template_columns": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/ui_grid_track" }
                },
                "grid_template_rows": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/ui_grid_track" }
                },
                "grid_auto_columns": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/ui_grid_track_size" }
                },
                "grid_auto_rows": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/ui_grid_track_size" }
                },
                "grid_auto_flow": {
                    "type": "string",
                    "enum": ["row", "column", "row_dense", "column_dense"]
                },
                "grid_row": { "$ref": "#/$defs/ui_grid_line" },
                "grid_column": { "$ref": "#/$defs/ui_grid_line" }
            }
        }),
    );
    defs
}

fn build_ui_schema() -> Value {
    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "$id": "https://tethys.engine/schemas/v1/ui.schema.json",
        "title": "Tethys Declarative UI Document",
        "type": "object",
        "additionalProperties": false,
        "required": ["root"],
        "properties": {
            "schema_version": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "integer", "const": UI_SCHEMA_VERSION }
                ]
            },
            "root": { "$ref": "#/$defs/ui_node" }
        },
        "$defs": Value::Object(ui_defs())
    })
}

fn build_scene_patch_schema(component_map_schema: &Value, component_names: &[Value]) -> Value {
    let mut defs = ui_defs();
    defs.insert("semantic_id".to_owned(), semantic_id_def());
    defs.insert("relative_path".to_owned(), relative_path_def());
    defs.insert("prefab_ref".to_owned(), prefab_ref_def());

    let authorable_component_names: Vec<Value> = component_names
        .iter()
        .filter(|v| v.as_str() != Some(Parent::NAME))
        .cloned()
        .collect();
    let mut authorable_component_map = component_map_schema.clone();
    if let Some(props) = authorable_component_map
        .get_mut("properties")
        .and_then(Value::as_object_mut)
    {
        props.remove(Parent::NAME);
    }

    defs.insert(
        "component_name".to_owned(),
        json!({ "type": "string", "enum": authorable_component_names }),
    );
    defs.insert("component_map".to_owned(), authorable_component_map);
    defs.insert(
        "entity_asset_bindings".to_owned(),
        entity_asset_bindings_def(),
    );
    defs.insert(
        "asset_bindings_patch".to_owned(),
        asset_bindings_patch_def(),
    );

    let optional_layer = json!({
        "oneOf": [
            { "type": "null" },
            { "$ref": "#/$defs/semantic_id" }
        ]
    });

    defs.insert(
        "op_spawn_entity".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity"],
            "properties": {
                "op": { "const": "spawn_entity" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "parent": { "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/semantic_id" }] },
                "prefab": { "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/prefab_ref" }] },
                "components": { "$ref": "#/$defs/component_map" },
                "overrides": { "$ref": "#/$defs/component_map" },
                "removed_components": {
                    "type": "array",
                    "uniqueItems": true,
                    "items": { "$ref": "#/$defs/component_name" }
                },
                "assets": { "$ref": "#/$defs/entity_asset_bindings" }
            },
            "if": {
                "required": ["prefab"],
                "properties": { "prefab": { "type": "string" } }
            },
            "then": {
                "properties": { "components": { "maxProperties": 0 } }
            },
            "else": {
                "properties": {
                    "overrides": { "maxProperties": 0 },
                    "removed_components": { "maxItems": 0 }
                }
            }
        }),
    );
    defs.insert(
        "op_despawn_entity".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity"],
            "properties": {
                "op": { "const": "despawn_entity" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "cascade": { "type": "boolean" }
            }
        }),
    );
    defs.insert(
        "op_add_component".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity", "component"],
            "properties": {
                "op": { "const": "add_component" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "component": { "$ref": "#/$defs/component_name" },
                "fields": { "type": "object" }
            }
        }),
    );
    defs.insert(
        "op_remove_component".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity", "component"],
            "properties": {
                "op": { "const": "remove_component" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "component": { "$ref": "#/$defs/component_name" }
            }
        }),
    );
    defs.insert(
        "op_update_component".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity", "component", "fields"],
            "properties": {
                "op": { "const": "update_component" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "component": { "$ref": "#/$defs/component_name" },
                "fields": { "type": "object" }
            }
        }),
    );
    defs.insert(
        "op_reparent_entity".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity", "parent"],
            "properties": {
                "op": { "const": "reparent_entity" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "parent": { "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/semantic_id" }] }
            }
        }),
    );
    defs.insert(
        "op_update_prefab".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "prefab"],
            "properties": {
                "op": { "const": "update_prefab" },
                "prefab": { "$ref": "#/$defs/prefab_ref" },
                "extends": {
                    "oneOf": [
                        { "type": "null" },
                        { "$ref": "#/$defs/prefab_ref" }
                    ]
                },
                "set_components": { "$ref": "#/$defs/component_map" },
                "remove_components": {
                    "type": "array",
                    "uniqueItems": true,
                    "items": { "$ref": "#/$defs/component_name" }
                },
                "assets": {
                    "oneOf": [
                        { "type": "null" },
                        { "$ref": "#/$defs/asset_bindings_patch" }
                    ]
                }
            }
        }),
    );
    defs.insert(
        "op_update_assets".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "entity", "assets"],
            "properties": {
                "op": { "const": "update_assets" },
                "layer": optional_layer,
                "entity": { "$ref": "#/$defs/semantic_id" },
                "assets": { "$ref": "#/$defs/asset_bindings_patch" }
            }
        }),
    );
    defs.insert(
        "op_update_ui_node".to_owned(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op", "ui", "node"],
            "properties": {
                "op": { "const": "update_ui_node" },
                "ui": { "$ref": "#/$defs/relative_path" },
                "node": { "type": "string", "minLength": 1 },
                "visible": { "type": "boolean" },
                "interactive": { "type": "boolean" },
                "modal": { "type": "boolean" },
                "focusable": { "type": "boolean" },
                "z_index": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": i32::MIN, "maximum": i32::MAX }
                    ]
                },
                "tab_index": {
                    "oneOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": i32::MIN, "maximum": i32::MAX }
                    ]
                },
                "text": { "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/ui_text" }] },
                "style": { "$ref": "#/$defs/ui_style" },
                "focus_neighbors": { "$ref": "#/$defs/focus_neighbors" },
                "add_child": { "$ref": "#/$defs/ui_node" },
                "remove_child": { "type": "string", "minLength": 1 }
            }
        }),
    );

    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "$id": "https://tethys.engine/schemas/v1/scene_patch.schema.json",
        "title": "Tethys Transactional ScenePatch Document",
        "type": "object",
        "additionalProperties": false,
        "required": ["ops"],
        "properties": {
            "schema_version": { "type": "integer", "const": PATCH_SCHEMA_VERSION },
            "base_rev": {
                "oneOf": [
                    { "type": "null" },
                    { "type": "string", "minLength": 1 }
                ]
            },
            "scene": {
                "oneOf": [
                    { "type": "null" },
                    { "$ref": "#/$defs/prefab_ref" }
                ]
            },
            "ops": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "oneOf": [
                        { "$ref": "#/$defs/op_spawn_entity" },
                        { "$ref": "#/$defs/op_despawn_entity" },
                        { "$ref": "#/$defs/op_add_component" },
                        { "$ref": "#/$defs/op_remove_component" },
                        { "$ref": "#/$defs/op_update_component" },
                        { "$ref": "#/$defs/op_reparent_entity" },
                        { "$ref": "#/$defs/op_update_prefab" },
                        { "$ref": "#/$defs/op_update_assets" },
                        { "$ref": "#/$defs/op_update_ui_node" }
                    ]
                }
            }
        },
        "$defs": Value::Object(defs)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tethys_script::ComponentSchemaFile;
    use tethys_sim::{
        MAX_UI_DEPTH, UiDimension, UiDisplay, UiDocument, UiEdges, UiGridLine, UiGridPlacement,
        UiGridTrack, UiGridTrackRepetition, UiGridTrackSize, UiLengthPercent, UiLengthPercentAuto,
        UiMaxTrackSize, UiMinTrackSize, UiNodeSpec, UiTextSpec,
    };

    const CUSTOM_COMPONENTS: &str = r#"{
        "schema_version": 1,
        "components": {
            "Health": {
                "fields": [
                    { "name": "hp", "type": "f32", "default": 100.0 },
                    { "name": "armor", "type": "u16", "default": 5 }
                ]
            }
        }
    }"#;

    fn test_registry() -> SchemaRegistry {
        let custom = ComponentSchemaFile::from_json_str(CUSTOM_COMPONENTS).unwrap();
        let comp_reg = ComponentTypeRegistry::new(Some(&custom)).unwrap();
        SchemaRegistry::new(comp_reg)
    }

    #[test]
    fn parse_json_no_duplicate_keys_rejects_top_level_nested_and_escaped_duplicates() {
        let ok = parse_json_no_duplicate_keys(r#"{"a": 1, "b": {"a": 2}}"#).unwrap();
        assert_eq!(ok["a"], 1);
        assert_eq!(ok["b"]["a"], 2);

        let top_dup = parse_json_no_duplicate_keys(r#"{"a": 1, "a": 2}"#).unwrap_err();
        assert_eq!(top_dup.code, SceneErrorCode::ErrDuplicateKey);
        assert_eq!(top_dup.json_path, "/a");

        let deep_dup =
            parse_json_no_duplicate_keys(r#"{"entities": [{"id": "hero", "x": 1, "x": 2}]}"#)
                .unwrap_err();
        assert_eq!(deep_dup.code, SceneErrorCode::ErrDuplicateKey);
        assert_eq!(deep_dup.json_path, "/entities/0/x");

        let escaped_dup =
            parse_json_no_duplicate_keys(r#"{"a/b": {"c~d": 1, "c~d": 2}}"#).unwrap_err();
        assert_eq!(escaped_dup.code, SceneErrorCode::ErrDuplicateKey);
        assert_eq!(escaped_dup.json_path, "/a~1b/c~0d");

        // Adversarial deep bracket nesting rejected cleanly without stack overflow
        let deep_open = "[".repeat(MAX_JSON_BRACKET_DEPTH + 10);
        let deep_close = "]".repeat(MAX_JSON_BRACKET_DEPTH + 10);
        let err = parse_json_no_duplicate_keys(&format!("{deep_open}{deep_close}")).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrJsonParse);
    }

    #[test]
    fn all_six_embedded_schemas_are_valid_draft_2020_12() {
        let schemas = test_registry();
        for kind in SchemaKind::ALL {
            let schema = schemas.schema(kind);
            assert_eq!(schema["$schema"], DRAFT_2020_12_SCHEMA_URI);
            assert!(schema["$id"].is_string());
            let pretty = schemas.schema_json_pretty(kind);
            let reparsed = parse_json_no_duplicate_keys(&pretty).unwrap();
            assert_eq!(&reparsed, schema);
        }
    }

    #[test]
    fn validates_all_six_valid_document_kinds() {
        let schemas = test_registry();

        // 1. Scene
        let scene_json = json!({
            "schema_version": 1,
            "id": "main_scene",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "environment": {
                "ambient_color": [1.0, 1.0, 1.0],
                "ambient_intensity": 0.3,
                "clear_color": [0.1, 0.1, 0.2, 1.0],
                "fog_enabled": false
            },
            "layers": ["scenes/main/terrain.layer.json"],
            "ui": ["ui/hud.ui.json"]
        });
        schemas
            .validate_value(SchemaKind::Scene, &scene_json)
            .unwrap();

        // 2. Layer (with both direct entity and prefab instance + custom component)
        let layer_json = json!({
            "schema_version": 1,
            "name": "gameplay",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0, 1.5, 0] },
                        "Health": { "hp": 100.0, "armor": 10 }
                    }
                },
                {
                    "id": "goblin_01",
                    "parent": "hero",
                    "prefab": "prefabs/goblin.prefab.json",
                    "overrides": {
                        "Transform3D": { "pos": [5.0, 0.0, 0.0] }
                    },
                    "removed_components": ["Collider"]
                }
            ]
        });
        schemas
            .validate_value(SchemaKind::Layer, &layer_json)
            .unwrap();

        // 3. Prefab
        let prefab_json = json!({
            "schema_version": 1,
            "id": "goblin_archer",
            "extends": "goblin_base",
            "components": {
                "Health": { "hp": 45.0 }
            },
            "removed_components": ["RigidBody"]
        });
        schemas
            .validate_value(SchemaKind::Prefab, &prefab_json)
            .unwrap();

        // 4. Components
        let comps_val = parse_json_no_duplicate_keys(CUSTOM_COMPONENTS).unwrap();
        schemas
            .validate_value(SchemaKind::Components, &comps_val)
            .unwrap();

        // 5. Ui (real serialized UiDocument exercising Flexbox + Grid + Text + Focus)
        let mut root = UiNodeSpec::new("hud_root");
        root.style.display = UiDisplay::Grid;
        root.style.width = UiDimension::Px(1280.0);
        root.style.height = UiDimension::Percent(1.0);
        root.style.margin = UiEdges::all(UiLengthPercentAuto::Px(-4.0));
        root.style.padding = UiEdges::all(UiLengthPercent::Px(8.0));
        root.style.grid_template_columns = vec![
            UiGridTrack::Single(UiGridTrackSize::MinMax {
                min: UiMinTrackSize::Px(100.0),
                max: UiMaxTrackSize::Fr(1.0),
            }),
            UiGridTrack::Repeat {
                repetition: UiGridTrackRepetition::Count(2),
                tracks: vec![UiGridTrackSize::FitContent(UiLengthPercent::Px(200.0))],
            },
        ];
        root.style.grid_row = UiGridLine::new(UiGridPlacement::Line(1), UiGridPlacement::Span(2));
        let mut child = UiNodeSpec::new("start_btn");
        child.focusable = true;
        child.interactive = true;
        child.text = Some(UiTextSpec::new("Play"));
        child.focus_neighbors.down = Some("start_btn".to_owned());
        root.children.push(child);
        let ui_doc = UiDocument::new(root);
        let ui_val = serde_json::to_value(&ui_doc).unwrap();
        schemas.validate_value(SchemaKind::Ui, &ui_val).unwrap();

        // 6. ScenePatch (exact RFC-003 §2 wire format omitting schema_version + all 8 ops)
        let rfc_patch_json = json!({
            "base_rev": "rev_8f2a9c10",
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "player_spawn",
                    "component": "Transform3D",
                    "fields": { "pos": [1.5, 2.0, 0.0] }
                },
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "prefab": "prefabs/iron_door.prefab.json",
                    "overrides": { "Transform3D": { "pos": [12.0, 0.0, 0.0] } }
                },
                {
                    "op": "despawn_entity",
                    "layer": "gameplay",
                    "entity": "old_crate",
                    "cascade": true
                },
                {
                    "op": "add_component",
                    "entity": "door_14",
                    "component": "Health",
                    "fields": { "hp": 50.0, "armor": 12 }
                },
                {
                    "op": "remove_component",
                    "entity": "door_14",
                    "component": "Collider"
                },
                {
                    "op": "reparent_entity",
                    "entity": "door_14",
                    "parent": "player_spawn"
                },
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/iron_door.prefab.json",
                    "extends": null,
                    "set_components": {
                        "Health": { "hp": 120.0 }
                    },
                    "remove_components": ["RigidBody"]
                },
                {
                    "op": "update_ui_node",
                    "ui": "ui/hud.ui.json",
                    "node": "hud_root",
                    "visible": true,
                    "z_index": null,
                    "tab_index": 2,
                    "text": { "content": "Ready", "font_size": 18.0 },
                    "add_child": { "id": "badge" },
                    "remove_child": "old_badge"
                }
            ]
        });
        schemas
            .validate_value(SchemaKind::ScenePatch, &rfc_patch_json)
            .unwrap();
    }

    #[test]
    fn routes_component_field_and_value_errors_without_schema_validation_shadowing() {
        let schemas = test_registry();

        // Layer: unknown component -> ERR_UNKNOWN_COMPONENT
        let unknown_comp_layer = json!({
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "hero",
                    "components": { "NotRegistered": {} }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::Layer, &unknown_comp_layer)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
        assert_eq!(err.json_path, "/entities/0/components/NotRegistered");

        // Layer: unknown field -> ERR_UNKNOWN_FIELD
        let unknown_field_layer = json!({
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "hero",
                    "components": { "Transform3D": { "nonexistent": 1.0 } }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::Layer, &unknown_field_layer)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownField);
        assert_eq!(
            err.json_path,
            "/entities/0/components/Transform3D/nonexistent"
        );

        // Layer: out-of-range integer -> ERR_INVALID_FIELD_VALUE
        let bad_value_layer = json!({
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "hero",
                    "components": { "RigidBody": { "body_type": 999 } }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::Layer, &bad_value_layer)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/0/components/RigidBody/body_type");

        // Prefab: invalid field value in custom component -> ERR_INVALID_FIELD_VALUE
        let bad_prefab = json!({
            "schema_version": 1,
            "id": "bad_enemy",
            "components": {
                "Health": { "armor": 1.5 }
            }
        });
        let err = schemas
            .validate_value(SchemaKind::Prefab, &bad_prefab)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/components/Health/armor");

        // Prefab: unknown component in removed_components -> ERR_UNKNOWN_COMPONENT
        let bad_removed = json!({
            "schema_version": 1,
            "id": "sub_enemy",
            "extends": "base_enemy",
            "removed_components": ["FakeComp"]
        });
        let err = schemas
            .validate_value(SchemaKind::Prefab, &bad_removed)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
        assert_eq!(err.json_path, "/removed_components/0");

        // ScenePatch: unknown component across all component positions -> ERR_UNKNOWN_COMPONENT
        for (patch_doc, expected_path) in [
            (
                json!({
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "e1",
                        "components": { "Bogus": {} }
                    }]
                }),
                "/ops/0/components/Bogus",
            ),
            (
                json!({
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "e1",
                        "prefab": "prefabs/goblin.prefab.json",
                        "overrides": { "Bogus": {} }
                    }]
                }),
                "/ops/0/overrides/Bogus",
            ),
            (
                json!({
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "e1",
                        "prefab": "prefabs/goblin.prefab.json",
                        "removed_components": ["Bogus"]
                    }]
                }),
                "/ops/0/removed_components/0",
            ),
            (
                json!({
                    "ops": [{
                        "op": "add_component",
                        "entity": "e1",
                        "component": "Bogus"
                    }]
                }),
                "/ops/0/component",
            ),
            (
                json!({
                    "ops": [{
                        "op": "remove_component",
                        "entity": "e1",
                        "component": "Bogus"
                    }]
                }),
                "/ops/0/component",
            ),
            (
                json!({
                    "ops": [{
                        "op": "update_component",
                        "entity": "e1",
                        "component": "Bogus",
                        "fields": {}
                    }]
                }),
                "/ops/0/component",
            ),
            (
                json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "prefabs/goblin.prefab.json",
                        "set_components": { "Bogus": {} }
                    }]
                }),
                "/ops/0/set_components/Bogus",
            ),
            (
                json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "prefabs/goblin.prefab.json",
                        "remove_components": ["Bogus"]
                    }]
                }),
                "/ops/0/remove_components/0",
            ),
        ] {
            let err = schemas
                .validate_value(SchemaKind::ScenePatch, &patch_doc)
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
            assert_eq!(err.json_path, expected_path);
        }

        // ScenePatch: unknown field & invalid field value in update_component / add_component / set_components
        let patch_unknown_field = json!({
            "schema_version": 1,
            "base_rev": "rev1",
            "ops": [
                {
                    "op": "update_component",
                    "entity": "e1",
                    "component": "Health",
                    "fields": { "mana": 10 }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::ScenePatch, &patch_unknown_field)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownField);
        assert_eq!(err.json_path, "/ops/0/fields/mana");

        let patch_bad_field_val = json!({
            "ops": [
                {
                    "op": "add_component",
                    "entity": "e1",
                    "component": "Health",
                    "fields": { "armor": -5 }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::ScenePatch, &patch_bad_field_val)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/ops/0/fields/armor");

        let patch_bad_prefab_field = json!({
            "ops": [
                {
                    "op": "update_prefab",
                    "prefab": "goblin",
                    "set_components": {
                        "Health": { "unknown_stat": 1 }
                    }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::ScenePatch, &patch_bad_prefab_field)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownField);
        assert_eq!(err.json_path, "/ops/0/set_components/Health/unknown_stat");

        // ScenePatch: contradictory set_components / remove_components overlap -> ERR_INVALID_FIELD_VALUE
        let patch_overlapping_prefab_comps = json!({
            "ops": [
                {
                    "op": "update_prefab",
                    "prefab": "goblin",
                    "set_components": {
                        "Health": { "hp": 50.0 }
                    },
                    "remove_components": ["Health"]
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::ScenePatch, &patch_overlapping_prefab_comps)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/ops/0/remove_components");

        // ScenePatch: directly authored "Parent" component -> ERR_INVALID_FIELD_VALUE
        for (parent_doc, expected_path) in [
            (
                json!({
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "e1",
                        "components": { "Parent": { "entity": [0, 0] } }
                    }]
                }),
                "/ops/0/components/Parent",
            ),
            (
                json!({
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "e1",
                        "prefab": "goblin",
                        "overrides": { "Parent": {} }
                    }]
                }),
                "/ops/0/overrides/Parent",
            ),
            (
                json!({
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "e1",
                        "prefab": "goblin",
                        "removed_components": ["Parent"]
                    }]
                }),
                "/ops/0/removed_components/0",
            ),
            (
                json!({
                    "ops": [{
                        "op": "add_component",
                        "entity": "e1",
                        "component": "Parent"
                    }]
                }),
                "/ops/0/component",
            ),
            (
                json!({
                    "ops": [{
                        "op": "remove_component",
                        "entity": "e1",
                        "component": "Parent"
                    }]
                }),
                "/ops/0/component",
            ),
            (
                json!({
                    "ops": [{
                        "op": "update_component",
                        "entity": "e1",
                        "component": "Parent",
                        "fields": { "entity": null }
                    }]
                }),
                "/ops/0/component",
            ),
            (
                json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "goblin",
                        "set_components": { "Parent": {} }
                    }]
                }),
                "/ops/0/set_components/Parent",
            ),
            (
                json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "goblin",
                        "remove_components": ["Parent"]
                    }]
                }),
                "/ops/0/remove_components/0",
            ),
        ] {
            let err = schemas
                .validate_value(SchemaKind::ScenePatch, &parent_doc)
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
            assert_eq!(err.json_path, expected_path);
        }

        // ScenePatch: empty ops -> ERR_EMPTY_PATCH
        let empty_patch = json!({
            "schema_version": 1,
            "base_rev": "rev1",
            "ops": []
        });
        let err = schemas
            .validate_value(SchemaKind::ScenePatch, &empty_patch)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrEmptyPatch);
        assert_eq!(err.json_path, "/ops");

        // ScenePatch: unknown op (including retired ops) -> ERR_INVALID_PATCH_OP
        for retired_or_unknown in [
            "teleport_moon",
            "set_field",
            "set_component",
            "delete_entity",
        ] {
            let unknown_op = json!({
                "base_rev": null,
                "scene": null,
                "ops": [{ "op": retired_or_unknown }]
            });
            let err = schemas
                .validate_value(SchemaKind::ScenePatch, &unknown_op)
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidPatchOp);
            assert_eq!(err.json_path, "/ops/0/op");
        }

        // Semantic ID violation in Layer -> ERR_INVALID_SEMANTIC_ID
        let bad_id_layer = json!({
            "schema_version": 1,
            "name": "main",
            "entities": [{ "id": "0" }]
        });
        let err = schemas
            .validate_value(SchemaKind::Layer, &bad_id_layer)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidSemanticId);
        assert_eq!(err.json_path, "/entities/0/id");
    }

    #[test]
    fn accepts_depth_64_ui_document_and_bounds_runaway_recursion() {
        let schemas = test_registry();

        // Build a valid depth-64 UiDocument (depth 0..=MAX_UI_DEPTH) with styles, grid tracks,
        // text, and focus_neighbors at the deepest leaf to exercise full schema descent.
        let mut node = UiNodeSpec::new(format!("node_{MAX_UI_DEPTH}"));
        node.focusable = true;
        node.interactive = true;
        node.text = Some(UiTextSpec::new("Leaf"));
        node.focus_neighbors.up = Some(format!("node_{}", MAX_UI_DEPTH - 1));
        node.style.display = UiDisplay::Grid;
        node.style.width = UiDimension::Px(64.0);
        node.style.margin = UiEdges::all(UiLengthPercentAuto::Px(2.0));
        node.style.padding = UiEdges::all(UiLengthPercent::Px(4.0));
        node.style.grid_template_columns = vec![UiGridTrack::Repeat {
            repetition: UiGridTrackRepetition::Count(2),
            tracks: vec![UiGridTrackSize::MinMax {
                min: UiMinTrackSize::Px(16.0),
                max: UiMaxTrackSize::FitContent(UiLengthPercent::Px(128.0)),
            }],
        }];
        for depth in (0..MAX_UI_DEPTH).rev() {
            let mut parent = UiNodeSpec::new(format!("node_{depth}"));
            parent.style.display = UiDisplay::Flex;
            parent.style.padding = UiEdges::all(UiLengthPercent::Px(1.0));
            parent.children.push(node);
            node = parent;
        }
        let ui_doc = UiDocument::new(node);
        ui_doc.validate().unwrap();

        let json_str = serde_json::to_string(&ui_doc).unwrap();
        let parsed = parse_json_no_duplicate_keys(&json_str).unwrap();
        schemas.validate_value(SchemaKind::Ui, &parsed).unwrap();

        // Runaway UI nesting that fits within MAX_JSON_BRACKET_DEPTH still hits the deterministic
        // schema validation recursion cap without stack overflow.
        let mut runaway = json!({ "id": "leaf" });
        for depth in (0..140).rev() {
            runaway = json!({
                "id": format!("n_{depth}"),
                "children": [runaway]
            });
        }
        let runaway_doc = json!({
            "schema_version": 1,
            "root": runaway
        });
        let err = schemas
            .validate_value(SchemaKind::Ui, &runaway_doc)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert!(err.message.contains("recursion depth exceeded"));
    }

    #[test]
    fn rejects_large_u64_schema_version_with_unsupported_schema_version() {
        let schemas = test_registry();

        for bad_ver in [
            json!(u64::MAX),
            json!(i64::MAX as u64 + 1),
            json!(-1),
            json!(2),
        ] {
            let scene = json!({
                "schema_version": bad_ver,
                "id": "main_scene",
                "camera": {
                    "projection": "perspective",
                    "pos": [0.0, 5.0, 10.0],
                    "target": [0.0, 0.0, 0.0]
                }
            });
            let err = schemas
                .validate_value(SchemaKind::Scene, &scene)
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrUnsupportedSchemaVersion);
            assert_eq!(err.json_path, "/schema_version");
        }

        // Non-integer schema_version still routes to ERR_SCHEMA_VALIDATION.
        let non_int = json!({
            "schema_version": "1",
            "id": "main_scene",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 10.0],
                "target": [0.0, 0.0, 0.0]
            }
        });
        let err = schemas
            .validate_value(SchemaKind::Scene, &non_int)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert_eq!(err.json_path, "/schema_version");
    }

    #[test]
    fn matches_supported_pattern_fails_closed_on_unknown_pattern() {
        assert!(matches_supported_pattern("^[A-Za-z_][A-Za-z0-9_]*$", "Health", "/name").unwrap());
        assert!(!matches_supported_pattern("^[A-Za-z_][A-Za-z0-9_]*$", "0bad", "/name").unwrap());
        let err = matches_supported_pattern("^[0-9]+$", "123", "/code").unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert_eq!(err.json_path, "/code");
    }

    #[test]
    fn schema_validates_asset_shading_enum_and_camera3d_constraints() {
        let schemas = SchemaRegistry::with_native_components();

        // Check `shading` JSON schema definition.
        let layer_schema = schemas.schema(SchemaKind::Layer);
        assert_eq!(
            layer_schema["$defs"]["entity_asset_bindings"]["properties"]["shading"],
            json!({ "type": "string", "enum": ["pbr", "toon"] })
        );

        // Accepts `"pbr"`, `"toon"`, and omitted `shading`.
        for assets in [
            json!({ "mesh": "hero.glb", "shading": "pbr" }),
            json!({ "mesh": "hero.glb", "shading": "toon" }),
            json!({ "mesh": "hero.glb" }),
        ] {
            let doc = json!({
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "hero",
                        "assets": assets,
                        "components": {
                            "Camera3D": {
                                "target": [0.0, 1.0, 0.0],
                                "up": [0.0, 1.0, 0.0],
                                "fov_deg": 55.0,
                                "near": 0.1,
                                "far": 200.0,
                                "flags": 1
                            },
                            "SkeletalAnimState": {
                                "start_tick": 0,
                                "clip_hash": 0,
                                "flags": 1
                            },
                            "PointLight": {
                                "color": [1.0, 0.9, 0.8],
                                "intensity": 12.0,
                                "range": 15.0,
                                "flags": 1
                            }
                        }
                    }
                ]
            });
            schemas.validate_value(SchemaKind::Layer, &doc).unwrap();
        }

        // Rejects unknown shading mode.
        let bad_shading = json!({
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "hero",
                    "assets": { "mesh": "hero.glb", "shading": "cel_flat" }
                }
            ]
        });
        let err = schemas
            .validate_value(SchemaKind::Layer, &bad_shading)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/0/assets/shading");

        // Rejects invalid Camera3D constraints (`far <= near`, `fov_deg >= 180.0`, `near <= 0.0`).
        for (cam, expected_path) in [
            (
                json!({ "near": 10.0, "far": 5.0 }),
                "/entities/0/components/Camera3D/far",
            ),
            (
                json!({ "fov_deg": 180.0 }),
                "/entities/0/components/Camera3D/fov_deg",
            ),
            (
                json!({ "near": 0.0 }),
                "/entities/0/components/Camera3D/near",
            ),
        ] {
            let bad_cam = json!({
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "cam",
                        "components": { "Camera3D": cam }
                    }
                ]
            });
            let err = schemas
                .validate_value(SchemaKind::Layer, &bad_cam)
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
            assert_eq!(err.json_path, expected_path);
        }
    }
}
