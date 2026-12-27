//! Single-source [`ComponentTypeRegistry`] covering all 14 native `tethys-sim` components and
//! optional custom gameplay components from `schemas/components.json`.

use std::collections::BTreeMap;

use serde_json::{Map, Number, Value, json};
use tethys_core::math::canonicalize_zero_f32;
use tethys_ecs::SimComponent;
use tethys_script::{ComponentSchemaFile, PodFieldType};
use tethys_sim::{
    AnimPlayer, Camera3D, CharacterController2D, CharacterController3D, Collider, FlipbookState,
    GlobalTransform3D, NavAgent, Parent, PointLight, RigidBody, SkeletalAnimState, SocketAttach,
    Transform3D,
};

use crate::error::{
    SceneError, SceneErrorCode, SceneResult, escape_json_pointer_segment, join_json_pointer,
    join_json_pointer_index,
};
use crate::model::ComponentMap;

/// Total number of native `tethys-sim` components registered in [`ComponentTypeRegistry`].
pub const NATIVE_SIM_COMPONENT_COUNT: usize = 14;

/// Exact integer boundary (`2^53`) up to which IEEE 754 `f64` represents integers losslessly.
const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;

/// Metadata for a single named POD field within a registered component type.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentFieldSpec {
    /// Canonical ASCII field identifier.
    pub name: String,
    /// Plain-old-data field type shared with `tethys-script`.
    pub field_type: PodFieldType,
    /// Canonical JSON default value matching exact Rust `Default` or schema default.
    pub default_json: Value,
}

/// Complete schema metadata for a registered native or gameplay component type.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentTypeSpec {
    /// Canonical component name.
    pub name: String,
    /// `true` for the 14 native `tethys-sim` components; `false` for custom gameplay components.
    pub is_native: bool,
    /// Deterministic map of field names to their POD type and canonical JSON default.
    pub fields: BTreeMap<String, ComponentFieldSpec>,
}

/// Single-source registry of all native `tethys-sim` and custom gameplay component types.
///
/// Drives field validation, numeric canonicalization, default JSON generation, and dynamic
/// Draft 2020-12 JSON Schema generation for component maps.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentTypeRegistry {
    components: BTreeMap<String, ComponentTypeSpec>,
}

impl ComponentTypeRegistry {
    /// Constructs a [`ComponentTypeRegistry`] populated with all 14 native `tethys-sim` components
    /// and any custom gameplay components declared in `custom_schema`.
    pub fn new(custom_schema: Option<&ComponentSchemaFile>) -> SceneResult<Self> {
        let mut components = BTreeMap::new();
        for native in build_native_component_specs() {
            components.insert(native.name.clone(), native);
        }

        if let Some(schema) = custom_schema {
            schema.validate().map_err(|err| {
                SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    "",
                    format!("invalid custom component schema: {err}"),
                )
            })?;

            for (comp_name, comp_def) in &schema.components {
                if components.contains_key(comp_name) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrSchemaValidation,
                        join_json_pointer("/components", comp_name),
                        format!(
                            "gameplay component '{comp_name}' collides with reserved native component"
                        ),
                    ));
                }

                let mut fields = BTreeMap::new();
                for (field_idx, field_def) in comp_def.fields.iter().enumerate() {
                    let default_path = format!(
                        "{}/fields/{field_idx}/default",
                        join_json_pointer("/components", comp_name)
                    );
                    let default_json = match &field_def.default {
                        Some(raw) => canonicalize_and_validate_pod_value(
                            comp_name,
                            &field_def.name,
                            field_def.field_type,
                            raw,
                            &default_path,
                        )?,
                        None => default_json_for_pod_type(field_def.field_type),
                    };

                    fields.insert(
                        field_def.name.clone(),
                        ComponentFieldSpec {
                            name: field_def.name.clone(),
                            field_type: field_def.field_type,
                            default_json,
                        },
                    );
                }

                components.insert(
                    comp_name.clone(),
                    ComponentTypeSpec {
                        name: comp_name.clone(),
                        is_native: false,
                        fields,
                    },
                );
            }
        }

        Ok(Self { components })
    }

    /// Looks up a registered [`ComponentTypeSpec`] by canonical component name.
    pub fn get(&self, name: &str) -> Option<&ComponentTypeSpec> {
        self.components.get(name)
    }

    /// Iterates over all registered `(name, spec)` pairs in deterministic lexicographic order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ComponentTypeSpec)> {
        self.components
            .iter()
            .map(|(name, spec)| (name.as_str(), spec))
    }

    /// Returns the number of registered component types.
    pub fn len(&self) -> usize {
        self.components.len()
    }

    /// Returns `true` if no component types are registered.
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Returns a freshly materialized map of canonical default field values for `comp_name`.
    pub fn default_component_json(&self, comp_name: &str) -> SceneResult<BTreeMap<String, Value>> {
        let spec = self.components.get(comp_name).ok_or_else(|| {
            SceneError::new(
                SceneErrorCode::ErrUnknownComponent,
                "",
                format!("unknown component '{comp_name}'"),
            )
            .with_hint(self.known_components_hint())
        })?;
        Ok(spec
            .fields
            .iter()
            .map(|(k, v)| (k.clone(), v.default_json.clone()))
            .collect())
    }

    /// Validates and canonicalizes a single field value against the registered POD field type.
    ///
    /// Emits:
    /// - [`SceneErrorCode::ErrUnknownComponent`] if `comp_name` is not registered.
    /// - [`SceneErrorCode::ErrUnknownField`] if `field_name` does not exist on `comp_name`.
    /// - [`SceneErrorCode::ErrInvalidFieldValue`] (or [`SceneErrorCode::ErrNonFiniteNumber`]) if
    ///   `value` fails type, arity, or numeric range checks.
    pub fn canonicalize_and_validate_field(
        &self,
        comp_name: &str,
        field_name: &str,
        value: &Value,
        json_path: &str,
    ) -> SceneResult<Value> {
        let Some(comp_spec) = self.components.get(comp_name) else {
            let comp_path = strip_trailing_field_segment(json_path, field_name);
            return Err(SceneError::new(
                SceneErrorCode::ErrUnknownComponent,
                comp_path,
                format!("unknown component '{comp_name}'"),
            )
            .with_hint(self.known_components_hint()));
        };

        let Some(field_spec) = comp_spec.fields.get(field_name) else {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnknownField,
                json_path,
                format!("component '{comp_name}' has no field '{field_name}'"),
            )
            .with_hint(known_fields_hint(comp_spec)));
        };

        canonicalize_and_validate_pod_value(
            comp_name,
            field_name,
            field_spec.field_type,
            value,
            json_path,
        )
    }

    /// Validates and canonicalizes every component and field inside `components` deterministically.
    pub fn validate_and_canonicalize_component_map(
        &self,
        components: &ComponentMap,
        base_json_path: &str,
    ) -> SceneResult<ComponentMap> {
        let mut canonical = ComponentMap::new();
        for (comp_name, fields) in components {
            let comp_path = join_json_pointer(base_json_path, comp_name);
            let Some(comp_spec) = self.components.get(comp_name) else {
                return Err(SceneError::new(
                    SceneErrorCode::ErrUnknownComponent,
                    comp_path,
                    format!("unknown component '{comp_name}'"),
                )
                .with_hint(self.known_components_hint()));
            };

            let mut canonical_fields = BTreeMap::new();
            for (field_name, field_val) in fields {
                let field_path = join_json_pointer(&comp_path, field_name);
                let Some(field_spec) = comp_spec.fields.get(field_name) else {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrUnknownField,
                        field_path,
                        format!("component '{comp_name}' has no field '{field_name}'"),
                    )
                    .with_hint(known_fields_hint(comp_spec)));
                };
                let norm = canonicalize_and_validate_pod_value(
                    comp_name,
                    field_name,
                    field_spec.field_type,
                    field_val,
                    &field_path,
                )?;
                canonical_fields.insert(field_name.clone(), norm);
            }
            let is_override = base_json_path.ends_with("/overrides");
            self.validate_component_invariants_from_lookup(
                comp_name,
                &comp_path,
                is_override,
                |name| canonical_fields.get(name),
            )?;
            canonical.insert(comp_name.clone(), canonical_fields);
        }
        Ok(canonical)
    }

    /// Validates cross-field native component invariants (such as [`Camera3D`] `far > near`)
    /// over a field-lookup closure.
    ///
    /// When `is_override` is `false`, omitted `Camera3D.near` / `Camera3D.far` fields fall back
    /// to [`Camera3D::default`]; when `is_override` is `true`, cross-field `far > near` is
    /// enforced whenever both fields are present in the override map (and final resolved entities
    /// are also validated upon hydration/bootstrap).
    pub(crate) fn validate_component_invariants_from_lookup<'a, F>(
        &self,
        comp_name: &str,
        comp_path: &str,
        is_override: bool,
        get_field: F,
    ) -> SceneResult<()>
    where
        F: Fn(&str) -> Option<&'a Value>,
    {
        if comp_name == Camera3D::NAME {
            let defaults = Camera3D::default();
            let near_opt = get_field("near").and_then(Value::as_f64).map(|v| v as f32);
            let far_opt = get_field("far").and_then(Value::as_f64).map(|v| v as f32);
            let pair = if is_override {
                match (near_opt, far_opt) {
                    (Some(near), Some(far)) => Some((near, far)),
                    _ => None,
                }
            } else {
                Some((
                    near_opt.unwrap_or(defaults.near),
                    far_opt.unwrap_or(defaults.far),
                ))
            };
            if let Some((near, far)) = pair
                && far <= near
            {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    join_json_pointer(comp_path, "far"),
                    format!(
                        "component 'Camera3D' field 'far' ({far}) must be strictly greater than 'near' ({near})"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Generates a Draft 2020-12 JSON Schema object describing a [`ComponentMap`] for all
    /// currently registered native and custom gameplay components.
    pub fn to_json_schema_component_map(&self) -> Value {
        let mut comp_props = Map::new();
        for (comp_name, comp_spec) in &self.components {
            let mut field_props = Map::new();
            for (field_name, field_spec) in &comp_spec.fields {
                let mut field_schema = pod_type_to_json_schema(field_spec.field_type);
                apply_native_field_schema_metadata(comp_name, field_name, &mut field_schema);
                field_props.insert(field_name.clone(), field_schema);
            }
            let mut comp_schema = Map::new();
            comp_schema.insert("type".to_owned(), Value::String("object".to_owned()));
            comp_schema.insert("additionalProperties".to_owned(), Value::Bool(false));
            comp_schema.insert("properties".to_owned(), Value::Object(field_props));
            comp_props.insert(comp_name.clone(), Value::Object(comp_schema));
        }

        let mut root = Map::new();
        root.insert("type".to_owned(), Value::String("object".to_owned()));
        root.insert("additionalProperties".to_owned(), Value::Bool(false));
        root.insert("properties".to_owned(), Value::Object(comp_props));
        Value::Object(root)
    }

    /// Returns a sorted JSON array of all registered component names (for `enum` schemas).
    pub(crate) fn component_name_enum_values(&self) -> Vec<Value> {
        self.components
            .keys()
            .map(|name| Value::String(name.clone()))
            .collect()
    }

    /// Formats an actionable hint listing known component names.
    pub(crate) fn known_components_hint(&self) -> String {
        let names: Vec<&str> = self.components.keys().map(String::as_str).collect();
        format!("registered components: {}", names.join(", "))
    }
}

fn known_fields_hint(spec: &ComponentTypeSpec) -> String {
    if spec.fields.is_empty() {
        format!(
            "component '{}' is a marker component with no fields",
            spec.name
        )
    } else {
        let names: Vec<&str> = spec.fields.keys().map(String::as_str).collect();
        format!("valid fields on '{}': {}", spec.name, names.join(", "))
    }
}

fn strip_trailing_field_segment(json_path: &str, field_name: &str) -> String {
    let suffix = format!("/{}", escape_json_pointer_segment(field_name));
    json_path
        .strip_suffix(&suffix)
        .unwrap_or(json_path)
        .to_owned()
}

fn f32_to_canonical_json(v: f32) -> Value {
    let clean = canonicalize_zero_f32(v);
    let text = serde_json::to_string(&clean).expect("finite f32 serializes to JSON number");
    serde_json::from_str(&text).expect("serialized f32 parses back as JSON number")
}

fn f64_to_canonical_json(v: f64) -> Value {
    let clean = if v == 0.0 { 0.0 } else { v };
    Value::Number(Number::from_f64(clean).expect("finite f64 converts to JSON number"))
}

fn f32_array_to_json<const N: usize>(arr: [f32; N]) -> Value {
    Value::Array(arr.into_iter().map(f32_to_canonical_json).collect())
}

fn default_json_for_pod_type(field_type: PodFieldType) -> Value {
    match field_type {
        PodFieldType::F32 => f32_to_canonical_json(0.0),
        PodFieldType::F64 => f64_to_canonical_json(0.0),
        PodFieldType::I8
        | PodFieldType::U8
        | PodFieldType::I16
        | PodFieldType::U16
        | PodFieldType::I32
        | PodFieldType::U32
        | PodFieldType::I64
        | PodFieldType::U64
        | PodFieldType::Handle => Value::Number(Number::from(0u64)),
        PodFieldType::Bool => Value::Bool(false),
        PodFieldType::Vec2 => f32_array_to_json([0.0, 0.0]),
        PodFieldType::Vec3 => f32_array_to_json([0.0, 0.0, 0.0]),
        PodFieldType::Vec4 => f32_array_to_json([0.0, 0.0, 0.0, 0.0]),
        PodFieldType::Quat => f32_array_to_json([0.0, 0.0, 0.0, 1.0]),
        PodFieldType::Entity => Value::Null,
    }
}

fn canonicalize_f32_value(
    comp: &str,
    field: &str,
    value: &Value,
    json_path: &str,
) -> SceneResult<Value> {
    let Some(raw) = value.as_f64() else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected finite f32 number"),
        ));
    };
    if !raw.is_finite() {
        return Err(SceneError::new(
            SceneErrorCode::ErrNonFiniteNumber,
            json_path,
            format!("component '{comp}' field '{field}' value is not finite"),
        ));
    }
    let narrowed = raw as f32;
    if !narrowed.is_finite() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' value {raw} is out of finite f32 range"),
        ));
    }
    Ok(f32_to_canonical_json(narrowed))
}

fn canonicalize_f64_value(
    comp: &str,
    field: &str,
    value: &Value,
    json_path: &str,
) -> SceneResult<Value> {
    let Some(raw) = value.as_f64() else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected finite f64 number"),
        ));
    };
    if !raw.is_finite() {
        return Err(SceneError::new(
            SceneErrorCode::ErrNonFiniteNumber,
            json_path,
            format!("component '{comp}' field '{field}' value is not finite"),
        ));
    }
    Ok(f64_to_canonical_json(raw))
}

fn canonicalize_signed_int(
    comp: &str,
    field: &str,
    type_name: &str,
    min: i64,
    max: i64,
    value: &Value,
    json_path: &str,
) -> SceneResult<Value> {
    let Value::Number(num) = value else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected {type_name} integer"),
        ));
    };

    let parsed = if let Some(v) = num.as_i64() {
        v
    } else if let Some(u) = num.as_u64() {
        i64::try_from(u).map_err(|_| {
            SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                json_path,
                format!("component '{comp}' field '{field}' value {u} is out of {type_name} range [{min}..={max}]"),
            )
        })?
    } else if let Some(f) = num.as_f64() {
        if !f.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                json_path,
                format!("component '{comp}' field '{field}' value is not finite"),
            ));
        }
        if f.fract() != 0.0 || f.abs() > MAX_EXACT_F64_INT {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                json_path,
                format!(
                    "component '{comp}' field '{field}' expected exact {type_name} integer, got {f}"
                ),
            ));
        }
        let v = f as i64;
        if (v as f64) != f {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                json_path,
                format!(
                    "component '{comp}' field '{field}' value {f} cannot be represented as exact {type_name}"
                ),
            ));
        }
        v
    } else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected {type_name} integer"),
        ));
    };

    if parsed < min || parsed > max {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!(
                "component '{comp}' field '{field}' value {parsed} is out of {type_name} range [{min}..={max}]"
            ),
        ));
    }

    Ok(Value::Number(Number::from(parsed)))
}

fn canonicalize_unsigned_int(
    comp: &str,
    field: &str,
    type_name: &str,
    max: u64,
    value: &Value,
    json_path: &str,
) -> SceneResult<Value> {
    let Value::Number(num) = value else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected {type_name} unsigned integer"),
        ));
    };

    let parsed = if let Some(v) = num.as_u64() {
        v
    } else if let Some(i) = num.as_i64() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!(
                "component '{comp}' field '{field}' value {i} is out of {type_name} range [0..={max}]"
            ),
        ));
    } else if let Some(f) = num.as_f64() {
        if !f.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                json_path,
                format!("component '{comp}' field '{field}' value is not finite"),
            ));
        }
        if f < 0.0 || f.fract() != 0.0 || f > MAX_EXACT_F64_INT {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                json_path,
                format!(
                    "component '{comp}' field '{field}' expected exact {type_name} unsigned integer, got {f}"
                ),
            ));
        }
        let v = f as u64;
        if (v as f64) != f {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                json_path,
                format!(
                    "component '{comp}' field '{field}' value {f} cannot be represented as exact {type_name}"
                ),
            ));
        }
        v
    } else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected {type_name} unsigned integer"),
        ));
    };

    if parsed > max {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!(
                "component '{comp}' field '{field}' value {parsed} is out of {type_name} range [0..={max}]"
            ),
        ));
    }

    Ok(Value::Number(Number::from(parsed)))
}

fn canonicalize_f32_vec(
    comp: &str,
    field: &str,
    expected_len: usize,
    value: &Value,
    json_path: &str,
) -> SceneResult<Value> {
    let Some(arr) = value.as_array() else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("component '{comp}' field '{field}' expected array of {expected_len} numbers"),
        ));
    };
    if arr.len() != expected_len {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!(
                "component '{comp}' field '{field}' expected array of length {expected_len}, got {}",
                arr.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for (idx, elem) in arr.iter().enumerate() {
        let elem_path = join_json_pointer_index(json_path, idx);
        out.push(canonicalize_f32_value(comp, field, elem, &elem_path)?);
    }
    Ok(Value::Array(out))
}

fn canonicalize_and_validate_pod_value(
    comp: &str,
    field: &str,
    field_type: PodFieldType,
    value: &Value,
    json_path: &str,
) -> SceneResult<Value> {
    let canonical = match field_type {
        PodFieldType::F32 => canonicalize_f32_value(comp, field, value, json_path)?,
        PodFieldType::F64 => canonicalize_f64_value(comp, field, value, json_path)?,
        PodFieldType::I8 => canonicalize_signed_int(
            comp,
            field,
            "i8",
            i64::from(i8::MIN),
            i64::from(i8::MAX),
            value,
            json_path,
        )?,
        PodFieldType::U8 => {
            canonicalize_unsigned_int(comp, field, "u8", u64::from(u8::MAX), value, json_path)?
        }
        PodFieldType::I16 => canonicalize_signed_int(
            comp,
            field,
            "i16",
            i64::from(i16::MIN),
            i64::from(i16::MAX),
            value,
            json_path,
        )?,
        PodFieldType::U16 => {
            canonicalize_unsigned_int(comp, field, "u16", u64::from(u16::MAX), value, json_path)?
        }
        PodFieldType::I32 => canonicalize_signed_int(
            comp,
            field,
            "i32",
            i64::from(i32::MIN),
            i64::from(i32::MAX),
            value,
            json_path,
        )?,
        PodFieldType::U32 => {
            canonicalize_unsigned_int(comp, field, "u32", u64::from(u32::MAX), value, json_path)?
        }
        PodFieldType::I64 => {
            canonicalize_signed_int(comp, field, "i64", i64::MIN, i64::MAX, value, json_path)?
        }
        PodFieldType::U64 => {
            canonicalize_unsigned_int(comp, field, "u64", u64::MAX, value, json_path)?
        }
        PodFieldType::Bool => match value.as_bool() {
            Some(b) => Value::Bool(b),
            None => {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component '{comp}' field '{field}' expected boolean"),
                ));
            }
        },
        PodFieldType::Vec2 => canonicalize_f32_vec(comp, field, 2, value, json_path)?,
        PodFieldType::Vec3 => canonicalize_f32_vec(comp, field, 3, value, json_path)?,
        PodFieldType::Vec4 | PodFieldType::Quat => {
            canonicalize_f32_vec(comp, field, 4, value, json_path)?
        }
        PodFieldType::Entity => match value {
            Value::Null => Value::Null,
            Value::Array(arr) if arr.len() == 2 => {
                let idx = canonicalize_unsigned_int(
                    comp,
                    field,
                    "u32",
                    u64::from(u32::MAX),
                    &arr[0],
                    &join_json_pointer_index(json_path, 0),
                )?;
                let gen_val = canonicalize_unsigned_int(
                    comp,
                    field,
                    "u32",
                    u64::from(u32::MAX),
                    &arr[1],
                    &join_json_pointer_index(json_path, 1),
                )?;
                Value::Array(vec![idx, gen_val])
            }
            Value::Object(map) => {
                if map.len() != 2 || !map.contains_key("index") || !map.contains_key("generation") {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidFieldValue,
                        json_path,
                        format!(
                            "component '{comp}' field '{field}' entity object must contain exactly 'index' and 'generation'"
                        ),
                    ));
                }
                let idx = canonicalize_unsigned_int(
                    comp,
                    field,
                    "u32",
                    u64::from(u32::MAX),
                    &map["index"],
                    &join_json_pointer(json_path, "index"),
                )?;
                let gen_val = canonicalize_unsigned_int(
                    comp,
                    field,
                    "u32",
                    u64::from(u32::MAX),
                    &map["generation"],
                    &join_json_pointer(json_path, "generation"),
                )?;
                let mut out = Map::new();
                out.insert("index".to_owned(), idx);
                out.insert("generation".to_owned(), gen_val);
                Value::Object(out)
            }
            _ => {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!(
                        "component '{comp}' field '{field}' expected null, [index, generation], or {{index, generation}}"
                    ),
                ));
            }
        },
        PodFieldType::Handle => match value {
            Value::Null => json!(0u32),
            other => canonicalize_unsigned_int(
                comp,
                field,
                "u32",
                u64::from(u32::MAX),
                other,
                json_path,
            )?,
        },
    };
    validate_native_field_domain(comp, field, &canonical, json_path)?;
    Ok(canonical)
}

fn validate_native_field_domain(
    comp: &str,
    field: &str,
    canonical: &Value,
    json_path: &str,
) -> SceneResult<()> {
    match (comp, field) {
        ("Camera3D", "fov_deg") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v <= 0.0 || v >= 180.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!(
                        "component 'Camera3D' field 'fov_deg' ({v}) must be strictly between 0.0 and 180.0"
                    ),
                ));
            }
        }
        ("Camera3D", "near") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v <= 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component 'Camera3D' field 'near' ({v}) must be strictly positive"),
                ));
            }
        }
        ("Camera3D", "far") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v <= 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component 'Camera3D' field 'far' ({v}) must be strictly positive"),
                ));
            }
        }
        ("Camera3D", "up") => {
            if let Some(arr) = canonical.as_array()
                && arr.len() == 3
            {
                let x = arr[0].as_f64().unwrap_or(0.0) as f32;
                let y = arr[1].as_f64().unwrap_or(0.0) as f32;
                let z = arr[2].as_f64().unwrap_or(0.0) as f32;
                let len_sq = x * x + y * y + z * z;
                if !len_sq.is_finite() || len_sq == 0.0 {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidFieldValue,
                        json_path,
                        "component 'Camera3D' field 'up' must be a non-zero vector",
                    ));
                }
            }
        }
        ("PointLight", "color") => {
            if let Some(arr) = canonical.as_array() {
                for (idx, elem) in arr.iter().enumerate() {
                    let c = elem.as_f64().unwrap_or(0.0) as f32;
                    if c < 0.0 {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrInvalidFieldValue,
                            join_json_pointer_index(json_path, idx),
                            format!(
                                "component 'PointLight' field 'color' channel ({c}) must be non-negative"
                            ),
                        ));
                    }
                }
            }
        }
        ("PointLight", "intensity") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v < 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component 'PointLight' field 'intensity' ({v}) must be non-negative"),
                ));
            }
        }
        ("PointLight", "range") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v <= 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component 'PointLight' field 'range' ({v}) must be strictly positive"),
                ));
            }
        }
        ("AnimPlayer", "speed") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v < 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component 'AnimPlayer' field 'speed' ({v}) must be non-negative"),
                ));
            }
        }
        ("AnimPlayer", "sub_tick_q16") => {
            let v = canonical.as_u64().unwrap_or(0);
            if v >= tethys_sim::Q16_ONE {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!(
                        "component 'AnimPlayer' field 'sub_tick_q16' ({v}) must be less than {}",
                        tethys_sim::Q16_ONE
                    ),
                ));
            }
        }
        ("NavAgent", "max_speed") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v < 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!("component 'NavAgent' field 'max_speed' ({v}) must be non-negative"),
                ));
            }
        }
        ("NavAgent", "arrival_radius") => {
            let v = canonical.as_f64().unwrap_or(0.0) as f32;
            if v < 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    json_path,
                    format!(
                        "component 'NavAgent' field 'arrival_radius' ({v}) must be non-negative"
                    ),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn apply_native_field_schema_metadata(comp_name: &str, field_name: &str, field_schema: &mut Value) {
    let Some(obj) = field_schema.as_object_mut() else {
        return;
    };
    match (comp_name, field_name) {
        ("Camera3D", "fov_deg") => {
            obj.insert("exclusiveMinimum".to_owned(), json!(0));
            obj.insert("exclusiveMaximum".to_owned(), json!(180));
        }
        ("Camera3D", "near") => {
            obj.insert("exclusiveMinimum".to_owned(), json!(0));
        }
        ("Camera3D", "far") => {
            obj.insert("exclusiveMinimum".to_owned(), json!(0));
        }
        ("Camera3D", "flags") => {
            obj.insert(
                "description".to_owned(),
                Value::String("Bitflag mask for Camera3D (CAMERA3D_FLAG_ACTIVE = 1).".to_owned()),
            );
        }
        ("SkeletalAnimState", "flags") => {
            obj.insert(
                "description".to_owned(),
                Value::String(
                    "Bitflag mask for SkeletalAnimState (SKELETAL_ANIM_FLAG_LOOP = 1; cleared clamps one-shot clips at clip duration)."
                        .to_owned(),
                ),
            );
        }
        ("PointLight", "intensity") => {
            obj.insert("minimum".to_owned(), json!(0));
        }
        ("PointLight", "range") => {
            obj.insert("exclusiveMinimum".to_owned(), json!(0));
        }
        ("PointLight", "flags") => {
            obj.insert(
                "description".to_owned(),
                Value::String(
                    "Bitflag mask for PointLight (POINT_LIGHT_FLAG_ACTIVE = 1).".to_owned(),
                ),
            );
        }
        ("AnimPlayer", "speed") => {
            obj.insert("minimum".to_owned(), json!(0));
        }
        ("AnimPlayer", "sub_tick_q16") => {
            obj.insert("maximum".to_owned(), json!(tethys_sim::Q16_ONE - 1));
        }
        ("AnimPlayer", "flags") => {
            obj.insert(
                "description".to_owned(),
                Value::String(
                    "Bitflag mask for AnimPlayer (ANIM_PLAYER_FLAG_PLAYING = 1, ANIM_PLAYER_FLAG_LOOP = 2, ANIM_PLAYER_FLAG_FINISHED = 4)."
                        .to_owned(),
                ),
            );
        }
        ("SocketAttach", "flags") => {
            obj.insert(
                "description".to_owned(),
                Value::String(
                    "Bitflag mask for SocketAttach (SOCKET_ATTACH_FLAG_ACTIVE = 1).".to_owned(),
                ),
            );
        }
        ("NavAgent", "max_speed") => {
            obj.insert("minimum".to_owned(), json!(0));
        }
        ("NavAgent", "arrival_radius") => {
            obj.insert("minimum".to_owned(), json!(0));
        }
        ("NavAgent", "flags") => {
            obj.insert(
                "description".to_owned(),
                Value::String(
                    "Bitflag mask for NavAgent (ACTIVE = 1, HAS_TARGET = 2, HAS_PATH = 4, ARRIVED = 8, UNREACHABLE = 16, DIRTY_PATH = 32)."
                        .to_owned(),
                ),
            );
        }
        _ => {}
    }
}

fn pod_type_to_json_schema(field_type: PodFieldType) -> Value {
    match field_type {
        PodFieldType::F32 | PodFieldType::F64 => json!({ "type": "number" }),
        PodFieldType::I8 => json!({ "type": "integer", "minimum": i8::MIN, "maximum": i8::MAX }),
        PodFieldType::U8 => json!({ "type": "integer", "minimum": 0, "maximum": u8::MAX }),
        PodFieldType::I16 => {
            json!({ "type": "integer", "minimum": i16::MIN, "maximum": i16::MAX })
        }
        PodFieldType::U16 => json!({ "type": "integer", "minimum": 0, "maximum": u16::MAX }),
        PodFieldType::I32 => {
            json!({ "type": "integer", "minimum": i32::MIN, "maximum": i32::MAX })
        }
        PodFieldType::U32 => json!({ "type": "integer", "minimum": 0, "maximum": u32::MAX }),
        PodFieldType::I64 => {
            json!({ "type": "integer", "minimum": i64::MIN, "maximum": i64::MAX })
        }
        PodFieldType::U64 => json!({ "type": "integer", "minimum": 0, "maximum": u64::MAX }),
        PodFieldType::Bool => json!({ "type": "boolean" }),
        PodFieldType::Vec2 => json!({
            "type": "array",
            "items": { "type": "number" },
            "minItems": 2,
            "maxItems": 2
        }),
        PodFieldType::Vec3 => json!({
            "type": "array",
            "items": { "type": "number" },
            "minItems": 3,
            "maxItems": 3
        }),
        PodFieldType::Vec4 | PodFieldType::Quat => json!({
            "type": "array",
            "items": { "type": "number" },
            "minItems": 4,
            "maxItems": 4
        }),
        PodFieldType::Entity => json!({
            "oneOf": [
                { "type": "null" },
                {
                    "type": "array",
                    "items": { "type": "integer", "minimum": 0, "maximum": u32::MAX },
                    "minItems": 2,
                    "maxItems": 2
                },
                {
                    "type": "object",
                    "required": ["index", "generation"],
                    "additionalProperties": false,
                    "properties": {
                        "index": { "type": "integer", "minimum": 0, "maximum": u32::MAX },
                        "generation": { "type": "integer", "minimum": 0, "maximum": u32::MAX }
                    }
                }
            ]
        }),
        PodFieldType::Handle => json!({
            "oneOf": [
                { "type": "null" },
                { "type": "integer", "minimum": 0, "maximum": u32::MAX }
            ]
        }),
    }
}

fn field_spec(
    name: &str,
    field_type: PodFieldType,
    default_json: Value,
) -> (String, ComponentFieldSpec) {
    (
        name.to_owned(),
        ComponentFieldSpec {
            name: name.to_owned(),
            field_type,
            default_json,
        },
    )
}

fn build_native_component_specs() -> [ComponentTypeSpec; NATIVE_SIM_COMPONENT_COUNT] {
    let tf = Transform3D::default();
    let transform = ComponentTypeSpec {
        name: Transform3D::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("pos", PodFieldType::Vec3, f32_array_to_json(tf.pos)),
            field_spec("rot", PodFieldType::Quat, f32_array_to_json(tf.rot)),
            field_spec("scale", PodFieldType::Vec3, f32_array_to_json(tf.scale)),
        ]),
    };

    let gtf = GlobalTransform3D::default();
    let global_transform = ComponentTypeSpec {
        name: GlobalTransform3D::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("col0", PodFieldType::Vec4, f32_array_to_json(gtf.cols[0])),
            field_spec("col1", PodFieldType::Vec4, f32_array_to_json(gtf.cols[1])),
            field_spec("col2", PodFieldType::Vec4, f32_array_to_json(gtf.cols[2])),
            field_spec("col3", PodFieldType::Vec4, f32_array_to_json(gtf.cols[3])),
        ]),
    };

    let parent_default = Parent::default();
    let parent_entity_json = if parent_default.entity.is_valid() {
        json!([
            parent_default.entity.index,
            parent_default.entity.generation
        ])
    } else {
        Value::Null
    };
    let parent = ComponentTypeSpec {
        name: Parent::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([field_spec(
            "entity",
            PodFieldType::Entity,
            parent_entity_json,
        )]),
    };

    let rb = RigidBody::default();
    let rigid_body = ComponentTypeSpec {
        name: RigidBody::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("body_type", PodFieldType::U8, json!(rb.body_type)),
            field_spec("flags", PodFieldType::U8, json!(rb.flags)),
            field_spec(
                "linear_damping",
                PodFieldType::F32,
                f32_to_canonical_json(rb.linear_damping),
            ),
            field_spec(
                "angular_damping",
                PodFieldType::F32,
                f32_to_canonical_json(rb.angular_damping),
            ),
            field_spec(
                "gravity_scale",
                PodFieldType::F32,
                f32_to_canonical_json(rb.gravity_scale),
            ),
            field_spec(
                "linear_velocity",
                PodFieldType::Vec3,
                f32_array_to_json(rb.linear_velocity),
            ),
            field_spec(
                "angular_velocity",
                PodFieldType::Vec3,
                f32_array_to_json(rb.angular_velocity),
            ),
        ]),
    };

    let col = Collider::default();
    let collider = ComponentTypeSpec {
        name: Collider::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("shape_kind", PodFieldType::U8, json!(col.shape_kind)),
            field_spec("flags", PodFieldType::U8, json!(col.flags)),
            field_spec(
                "half_extents",
                PodFieldType::Vec3,
                f32_array_to_json(col.half_extents),
            ),
            field_spec("offset", PodFieldType::Vec3, f32_array_to_json(col.offset)),
            field_spec(
                "friction",
                PodFieldType::F32,
                f32_to_canonical_json(col.friction),
            ),
            field_spec(
                "restitution",
                PodFieldType::F32,
                f32_to_canonical_json(col.restitution),
            ),
            field_spec(
                "density",
                PodFieldType::F32,
                f32_to_canonical_json(col.density),
            ),
            field_spec(
                "collision_groups",
                PodFieldType::U32,
                json!(col.collision_groups),
            ),
            field_spec(
                "collision_mask",
                PodFieldType::U32,
                json!(col.collision_mask),
            ),
        ]),
    };

    let cc2 = CharacterController2D::default();
    let cc2d = ComponentTypeSpec {
        name: CharacterController2D::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec(
                "desired_translation",
                PodFieldType::Vec2,
                f32_array_to_json(cc2.desired_translation),
            ),
            field_spec(
                "velocity",
                PodFieldType::Vec2,
                f32_array_to_json(cc2.velocity),
            ),
            field_spec(
                "max_slope_climb_cos",
                PodFieldType::F32,
                f32_to_canonical_json(cc2.max_slope_climb_cos),
            ),
            field_spec(
                "min_slope_slide_cos",
                PodFieldType::F32,
                f32_to_canonical_json(cc2.min_slope_slide_cos),
            ),
            field_spec(
                "snap_to_ground_dist",
                PodFieldType::F32,
                f32_to_canonical_json(cc2.snap_to_ground_dist),
            ),
            field_spec(
                "autostep_max_height",
                PodFieldType::F32,
                f32_to_canonical_json(cc2.autostep_max_height),
            ),
            field_spec(
                "autostep_min_width",
                PodFieldType::F32,
                f32_to_canonical_json(cc2.autostep_min_width),
            ),
            field_spec(
                "contact_skin",
                PodFieldType::F32,
                f32_to_canonical_json(cc2.contact_skin),
            ),
            field_spec(
                "ground_normal",
                PodFieldType::Vec2,
                f32_array_to_json(cc2.ground_normal),
            ),
            field_spec(
                "coyote_max_ticks",
                PodFieldType::U16,
                json!(cc2.coyote_max_ticks),
            ),
            field_spec(
                "coyote_remaining_ticks",
                PodFieldType::U16,
                json!(cc2.coyote_remaining_ticks),
            ),
            field_spec(
                "jump_buffer_max_ticks",
                PodFieldType::U16,
                json!(cc2.jump_buffer_max_ticks),
            ),
            field_spec(
                "jump_buffer_remaining_ticks",
                PodFieldType::U16,
                json!(cc2.jump_buffer_remaining_ticks),
            ),
            field_spec("flags", PodFieldType::U32, json!(cc2.flags)),
        ]),
    };

    let cc3 = CharacterController3D::default();
    let cc3d = ComponentTypeSpec {
        name: CharacterController3D::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec(
                "desired_translation",
                PodFieldType::Vec3,
                f32_array_to_json(cc3.desired_translation),
            ),
            field_spec(
                "velocity",
                PodFieldType::Vec3,
                f32_array_to_json(cc3.velocity),
            ),
            field_spec(
                "max_slope_climb_cos",
                PodFieldType::F32,
                f32_to_canonical_json(cc3.max_slope_climb_cos),
            ),
            field_spec(
                "min_slope_slide_cos",
                PodFieldType::F32,
                f32_to_canonical_json(cc3.min_slope_slide_cos),
            ),
            field_spec(
                "step_height",
                PodFieldType::F32,
                f32_to_canonical_json(cc3.step_height),
            ),
            field_spec(
                "step_min_width",
                PodFieldType::F32,
                f32_to_canonical_json(cc3.step_min_width),
            ),
            field_spec(
                "snap_to_ground_dist",
                PodFieldType::F32,
                f32_to_canonical_json(cc3.snap_to_ground_dist),
            ),
            field_spec(
                "contact_skin",
                PodFieldType::F32,
                f32_to_canonical_json(cc3.contact_skin),
            ),
            field_spec(
                "ground_normal",
                PodFieldType::Vec3,
                f32_array_to_json(cc3.ground_normal),
            ),
            field_spec("flags", PodFieldType::U32, json!(cc3.flags)),
        ]),
    };

    let fb = FlipbookState::default();
    let flipbook_state = ComponentTypeSpec {
        name: FlipbookState::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("start_tick", PodFieldType::U64, json!(fb.start_tick)),
            field_spec("clip_hash", PodFieldType::U32, json!(fb.clip_hash)),
            field_spec("flags", PodFieldType::U32, json!(fb.flags)),
        ]),
    };

    let cam = Camera3D::default();
    let camera_3d = ComponentTypeSpec {
        name: Camera3D::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("target", PodFieldType::Vec3, f32_array_to_json(cam.target)),
            field_spec("up", PodFieldType::Vec3, f32_array_to_json(cam.up)),
            field_spec(
                "fov_deg",
                PodFieldType::F32,
                f32_to_canonical_json(cam.fov_deg),
            ),
            field_spec("near", PodFieldType::F32, f32_to_canonical_json(cam.near)),
            field_spec("far", PodFieldType::F32, f32_to_canonical_json(cam.far)),
            field_spec("flags", PodFieldType::U32, json!(cam.flags)),
        ]),
    };

    let skel = SkeletalAnimState::default();
    let skeletal_anim_state = ComponentTypeSpec {
        name: SkeletalAnimState::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("start_tick", PodFieldType::U64, json!(skel.start_tick)),
            field_spec("clip_hash", PodFieldType::U32, json!(skel.clip_hash)),
            field_spec("flags", PodFieldType::U32, json!(skel.flags)),
        ]),
    };

    let light = PointLight::default();
    let point_light = ComponentTypeSpec {
        name: PointLight::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("color", PodFieldType::Vec3, f32_array_to_json(light.color)),
            field_spec(
                "intensity",
                PodFieldType::F32,
                f32_to_canonical_json(light.intensity),
            ),
            field_spec(
                "range",
                PodFieldType::F32,
                f32_to_canonical_json(light.range),
            ),
            field_spec("flags", PodFieldType::U32, json!(light.flags)),
        ]),
    };

    let ap = AnimPlayer::default();
    let anim_player = ComponentTypeSpec {
        name: AnimPlayer::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("clip_handle", PodFieldType::U32, json!(ap.clip_handle)),
            field_spec("time_ticks", PodFieldType::U32, json!(ap.time_ticks)),
            field_spec("speed", PodFieldType::F32, f32_to_canonical_json(ap.speed)),
            field_spec("sub_tick_q16", PodFieldType::U32, json!(ap.sub_tick_q16)),
            field_spec("flags", PodFieldType::U32, json!(ap.flags)),
        ]),
    };

    let sa = SocketAttach::default();
    let socket_target_json = if sa.target_entity.is_valid() {
        json!([sa.target_entity.index, sa.target_entity.generation])
    } else {
        Value::Null
    };
    let socket_attach = ComponentTypeSpec {
        name: SocketAttach::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("target_entity", PodFieldType::Entity, socket_target_json),
            field_spec("socket_id", PodFieldType::U32, json!(sa.socket_id)),
            field_spec("flags", PodFieldType::U32, json!(sa.flags)),
        ]),
    };

    let na = NavAgent::default();
    let nav_agent = ComponentTypeSpec {
        name: NavAgent::NAME.to_owned(),
        is_native: true,
        fields: BTreeMap::from([
            field_spec("target", PodFieldType::Vec3, f32_array_to_json(na.target)),
            field_spec(
                "desired_velocity",
                PodFieldType::Vec3,
                f32_array_to_json(na.desired_velocity),
            ),
            field_spec(
                "max_speed",
                PodFieldType::F32,
                f32_to_canonical_json(na.max_speed),
            ),
            field_spec(
                "arrival_radius",
                PodFieldType::F32,
                f32_to_canonical_json(na.arrival_radius),
            ),
            field_spec(
                "repath_interval_ticks",
                PodFieldType::U16,
                json!(na.repath_interval_ticks),
            ),
            field_spec(
                "ticks_until_repath",
                PodFieldType::U16,
                json!(na.ticks_until_repath),
            ),
            field_spec("flags", PodFieldType::U32, json!(na.flags)),
        ]),
    };

    [
        transform,
        global_transform,
        parent,
        rigid_body,
        collider,
        cc2d,
        cc3d,
        flipbook_state,
        camera_3d,
        skeletal_anim_state,
        point_light,
        anim_player,
        socket_attach,
        nav_agent,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tethys_ecs::World;
    use tethys_script::ComponentCatalog;
    use tethys_sim::{SimClock, WorldProfileConfig, register_sim_defaults};

    const CUSTOM_SCHEMA_JSON: &str = r#"{
        "schema_version": 1,
        "components": {
            "Health": {
                "fields": [
                    { "name": "hp", "type": "f32", "default": 100 },
                    { "name": "max_hp", "type": "f32", "default": 100.0 },
                    { "name": "shield", "type": "u16", "default": 0 },
                    { "name": "invulnerable", "type": "bool", "default": false }
                ]
            },
            "TargetLink": {
                "fields": [
                    { "name": "target", "type": "entity" },
                    { "name": "asset", "type": "handle", "default": 42 },
                    { "name": "orient", "type": "quat" }
                ]
            }
        }
    }"#;

    #[test]
    fn native_registry_has_exact_field_and_default_byte_parity_with_script_catalog() {
        let schema = ComponentSchemaFile::from_json_str(CUSTOM_SCHEMA_JSON).unwrap();
        let registry = ComponentTypeRegistry::new(Some(&schema)).unwrap();

        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();

        assert_eq!(registry.len(), catalog.len());
        assert_eq!(registry.len(), NATIVE_SIM_COMPONENT_COUNT + 2);

        for layout in catalog.iter() {
            let spec = registry
                .get(&layout.name)
                .unwrap_or_else(|| panic!("missing component '{}'", layout.name));
            assert_eq!(spec.is_native, layout.is_native);
            assert_eq!(spec.fields.len(), layout.fields.len());

            for field in &layout.fields {
                let reg_field = spec.fields.get(&field.name).unwrap_or_else(|| {
                    panic!("missing field '{}' on '{}'", field.name, layout.name)
                });
                assert_eq!(reg_field.field_type, field.field_type);
            }

            // Encoding default_component_json onto a zeroed row must reproduce exact default_bytes!
            let defaults = registry.default_component_json(&layout.name).unwrap();
            let mut encoded = vec![0u8; layout.size];
            catalog
                .encode_field_overrides(layout.id, &mut encoded, &defaults)
                .unwrap();
            assert_eq!(
                encoded, layout.default_bytes,
                "default JSON byte mismatch for component '{}'",
                layout.name
            );
        }
    }

    #[test]
    fn canonicalizes_int_to_float_neg_zero_and_rejects_fractional_ints() {
        let schema = ComponentSchemaFile::from_json_str(CUSTOM_SCHEMA_JSON).unwrap();
        let registry = ComponentTypeRegistry::new(Some(&schema)).unwrap();

        // Integer 1 coerced to float 1.0 on F32 and Vec3
        let coerced = registry
            .canonicalize_and_validate_field("Health", "hp", &json!(1), "/Health/hp")
            .unwrap();
        assert!(coerced.is_f64());
        assert_eq!(coerced.to_string(), "1.0");

        let coerced_vec = registry
            .canonicalize_and_validate_field(
                "Transform3D",
                "pos",
                &json!([-0.0, 2, -3]),
                "/Transform3D/pos",
            )
            .unwrap();
        assert_eq!(coerced_vec.to_string(), "[0.0,2.0,-3.0]");

        // Integral float 1.0 on integer field canonicalizes to exact integer 1
        let coerced_int = registry
            .canonicalize_and_validate_field("Health", "shield", &json!(5.0), "/Health/shield")
            .unwrap();
        assert_eq!(coerced_int.as_u64(), Some(5));

        // Fractional float 1.5 rejected on integer field
        let err = registry
            .canonicalize_and_validate_field("Health", "shield", &json!(1.5), "/Health/shield")
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/Health/shield");

        // Out-of-bounds u8 on RigidBody.body_type
        let err = registry
            .canonicalize_and_validate_field(
                "RigidBody",
                "body_type",
                &json!(300),
                "/RigidBody/body_type",
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/RigidBody/body_type");

        // Wrong vector length -> ERR_INVALID_FIELD_VALUE
        let err = registry
            .canonicalize_and_validate_field(
                "Transform3D",
                "pos",
                &json!([1.0, 2.0]),
                "/Transform3D/pos",
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/Transform3D/pos");

        // Bad element inside vector -> exact index path
        let err = registry
            .canonicalize_and_validate_field(
                "Transform3D",
                "pos",
                &json!([1.0, "bad", 3.0]),
                "/Transform3D/pos",
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/Transform3D/pos/1");

        // Unknown component and unknown field
        let err = registry
            .canonicalize_and_validate_field("Ghost", "x", &json!(1), "/components/Ghost/x")
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
        assert_eq!(err.json_path, "/components/Ghost");

        let err = registry
            .canonicalize_and_validate_field(
                "Transform3D",
                "velocity",
                &json!([0, 0, 0]),
                "/components/Transform3D/velocity",
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnknownField);
        assert_eq!(err.json_path, "/components/Transform3D/velocity");
    }

    #[test]
    fn generates_draft_2020_12_component_map_schema_for_native_and_custom_types() {
        let schema = ComponentSchemaFile::from_json_str(CUSTOM_SCHEMA_JSON).unwrap();
        let registry = ComponentTypeRegistry::new(Some(&schema)).unwrap();

        let map_schema = registry.to_json_schema_component_map();
        assert_eq!(map_schema["type"], "object");
        assert_eq!(map_schema["additionalProperties"], false);
        let props = map_schema["properties"].as_object().unwrap();
        assert_eq!(props.len(), NATIVE_SIM_COMPONENT_COUNT + 2);
        assert!(props.contains_key("Transform3D"));
        assert!(props.contains_key("CharacterController3D"));
        assert!(props.contains_key("FlipbookState"));
        assert!(props.contains_key("Camera3D"));
        assert!(props.contains_key("SkeletalAnimState"));
        assert!(props.contains_key("PointLight"));
        assert!(props.contains_key("AnimPlayer"));
        assert!(props.contains_key("SocketAttach"));
        assert!(props.contains_key("NavAgent"));
        assert!(props.contains_key("Health"));
        assert!(props.contains_key("TargetLink"));
        assert!(
            props["AnimPlayer"]["properties"]["flags"]["description"]
                .as_str()
                .unwrap()
                .contains("ANIM_PLAYER_FLAG_PLAYING = 1")
        );
        assert!(
            props["SocketAttach"]["properties"]["flags"]["description"]
                .as_str()
                .unwrap()
                .contains("SOCKET_ATTACH_FLAG_ACTIVE = 1")
        );
        assert!(
            props["NavAgent"]["properties"]["flags"]["description"]
                .as_str()
                .unwrap()
                .contains("ACTIVE = 1")
        );
        assert!(
            props["Camera3D"]["properties"]["flags"]["description"]
                .as_str()
                .unwrap()
                .contains("CAMERA3D_FLAG_ACTIVE = 1")
        );
        assert!(
            props["SkeletalAnimState"]["properties"]["flags"]["description"]
                .as_str()
                .unwrap()
                .contains("SKELETAL_ANIM_FLAG_LOOP = 1")
        );
        assert!(
            props["PointLight"]["properties"]["flags"]["description"]
                .as_str()
                .unwrap()
                .contains("POINT_LIGHT_FLAG_ACTIVE = 1")
        );
        assert_eq!(props["Health"]["additionalProperties"], false);
        assert_eq!(props["Health"]["properties"]["hp"]["type"], "number");
        assert_eq!(props["Health"]["properties"]["shield"]["type"], "integer");
        assert_eq!(props["Health"]["properties"]["shield"]["maximum"], 65535);
    }

    #[test]
    fn canonicalizes_handle_null_and_zero_to_single_form() {
        let schema = ComponentSchemaFile::from_json_str(CUSTOM_SCHEMA_JSON).unwrap();
        let registry = ComponentTypeRegistry::new(Some(&schema)).unwrap();

        let from_null = registry
            .canonicalize_and_validate_field(
                "TargetLink",
                "asset",
                &Value::Null,
                "/TargetLink/asset",
            )
            .unwrap();
        let from_zero = registry
            .canonicalize_and_validate_field("TargetLink", "asset", &json!(0), "/TargetLink/asset")
            .unwrap();
        let from_float_zero = registry
            .canonicalize_and_validate_field(
                "TargetLink",
                "asset",
                &json!(0.0),
                "/TargetLink/asset",
            )
            .unwrap();

        assert_eq!(from_null, json!(0u32));
        assert_eq!(from_null, from_zero);
        assert_eq!(from_null, from_float_zero);
    }

    #[test]
    fn flipbook_state_validates_and_hydrates_from_json_into_ecs_world() {
        let registry = ComponentTypeRegistry::new(None).unwrap();
        let run_clip = tethys_sim::flipbook_clip_id("run");

        let mut comp_map = ComponentMap::new();
        comp_map.insert(
            "FlipbookState".to_owned(),
            BTreeMap::from([
                ("start_tick".to_owned(), json!(120)),
                ("clip_hash".to_owned(), json!(run_clip)),
                ("flags".to_owned(), json!(3)),
            ]),
        );

        let canonical = registry
            .validate_and_canonicalize_component_map(&comp_map, "/components")
            .unwrap();

        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, None).unwrap();

        let layout = catalog.by_name("FlipbookState").unwrap();
        let mut row = layout.default_bytes.clone();
        catalog
            .encode_field_overrides(layout.id, &mut row, &canonical["FlipbookState"])
            .unwrap();

        let ent = world.spawn();
        world.insert_raw(ent, layout.id, &row).unwrap();
        let hydrated = *world
            .get::<tethys_sim::FlipbookState>(ent)
            .unwrap()
            .unwrap();
        assert_eq!(
            hydrated,
            tethys_sim::FlipbookState {
                start_tick: 120,
                clip_hash: run_clip,
                flags: 3,
            }
        );
    }

    #[test]
    fn camera3d_skeletal_anim_and_point_light_validate_canonicalize_and_hydrate() {
        let registry = ComponentTypeRegistry::new(None).unwrap();

        // 1. Valid hydration with -0.0 canonicalization.
        let clip = tethys_sim::anim_clip_id("idle");
        let mut comp_map = ComponentMap::new();
        comp_map.insert(
            "Camera3D".to_owned(),
            BTreeMap::from([
                ("target".to_owned(), json!([-0.0, 1.5, -0.0])),
                ("up".to_owned(), json!([-0.0, 1.0, -0.0])),
                ("fov_deg".to_owned(), json!(60.0)),
                ("near".to_owned(), json!(0.2)),
                ("far".to_owned(), json!(150.0)),
                ("flags".to_owned(), json!(tethys_sim::CAMERA3D_FLAG_ACTIVE)),
            ]),
        );
        comp_map.insert(
            "SkeletalAnimState".to_owned(),
            BTreeMap::from([
                ("start_tick".to_owned(), json!(17)),
                ("clip_hash".to_owned(), json!(clip)),
                (
                    "flags".to_owned(),
                    json!(tethys_sim::SKELETAL_ANIM_FLAG_LOOP),
                ),
            ]),
        );
        comp_map.insert(
            "PointLight".to_owned(),
            BTreeMap::from([
                ("color".to_owned(), json!([-0.0, 0.8, 1.0])),
                ("intensity".to_owned(), json!(-0.0)),
                ("range".to_owned(), json!(8.5)),
                (
                    "flags".to_owned(),
                    json!(tethys_sim::POINT_LIGHT_FLAG_ACTIVE),
                ),
            ]),
        );

        let canonical = registry
            .validate_and_canonicalize_component_map(&comp_map, "/components")
            .unwrap();
        assert_eq!(canonical["Camera3D"]["target"].to_string(), "[0.0,1.5,0.0]");
        assert_eq!(canonical["Camera3D"]["up"].to_string(), "[0.0,1.0,0.0]");
        assert_eq!(
            canonical["PointLight"]["color"].to_string(),
            "[0.0,0.8,1.0]"
        );
        assert_eq!(canonical["PointLight"]["intensity"].to_string(), "0.0");

        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, None).unwrap();

        let ent = world.spawn();
        for name in ["Camera3D", "SkeletalAnimState", "PointLight"] {
            let layout = catalog.by_name(name).unwrap();
            let mut row = layout.default_bytes.clone();
            catalog
                .encode_field_overrides(layout.id, &mut row, &canonical[name])
                .unwrap();
            world.insert_raw(ent, layout.id, &row).unwrap();
        }

        let cam = *world.get::<Camera3D>(ent).unwrap().unwrap();
        assert_eq!(cam.target[0].to_bits(), 0);
        assert_eq!(cam.target[2].to_bits(), 0);
        assert_eq!(cam.up[0].to_bits(), 0);
        assert_eq!(cam.up[2].to_bits(), 0);
        assert!(cam.validate().is_ok());

        let skel = *world.get::<SkeletalAnimState>(ent).unwrap().unwrap();
        assert_eq!(skel.start_tick, 17);
        assert_eq!(skel.clip_hash, clip);
        assert!(skel.is_looping());

        let light = *world.get::<PointLight>(ent).unwrap().unwrap();
        assert_eq!(light.color[0].to_bits(), 0);
        assert_eq!(light.intensity.to_bits(), 0);
        assert!(light.validate().is_ok());

        // 2. Reject invalid Camera3D constraints during scene component validation.
        for (bad_fields, expected_path) in [
            (
                BTreeMap::from([("near".to_owned(), json!(0.0))]),
                "/components/Camera3D/near",
            ),
            (
                BTreeMap::from([("near".to_owned(), json!(-1.0))]),
                "/components/Camera3D/near",
            ),
            (
                BTreeMap::from([
                    ("near".to_owned(), json!(10.0)),
                    ("far".to_owned(), json!(10.0)),
                ]),
                "/components/Camera3D/far",
            ),
            (
                BTreeMap::from([
                    ("near".to_owned(), json!(10.0)),
                    ("far".to_owned(), json!(5.0)),
                ]),
                "/components/Camera3D/far",
            ),
            (
                BTreeMap::from([("far".to_owned(), json!(0.05))]),
                "/components/Camera3D/far",
            ),
            (
                BTreeMap::from([("fov_deg".to_owned(), json!(0.0))]),
                "/components/Camera3D/fov_deg",
            ),
            (
                BTreeMap::from([("fov_deg".to_owned(), json!(180.0))]),
                "/components/Camera3D/fov_deg",
            ),
            (
                BTreeMap::from([("up".to_owned(), json!([0.0, 0.0, 0.0]))]),
                "/components/Camera3D/up",
            ),
        ] {
            let mut bad_map = ComponentMap::new();
            bad_map.insert("Camera3D".to_owned(), bad_fields);
            let err = registry
                .validate_and_canonicalize_component_map(&bad_map, "/components")
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
            assert_eq!(err.json_path, expected_path);
        }

        // 3. Reject invalid PointLight constraints.
        for (bad_fields, expected_path) in [
            (
                BTreeMap::from([("color".to_owned(), json!([1.0, -0.1, 1.0]))]),
                "/components/PointLight/color/1",
            ),
            (
                BTreeMap::from([("intensity".to_owned(), json!(-0.5))]),
                "/components/PointLight/intensity",
            ),
            (
                BTreeMap::from([("range".to_owned(), json!(0.0))]),
                "/components/PointLight/range",
            ),
        ] {
            let mut bad_map = ComponentMap::new();
            bad_map.insert("PointLight".to_owned(), bad_fields);
            let err = registry
                .validate_and_canonicalize_component_map(&bad_map, "/components")
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
            assert_eq!(err.json_path, expected_path);
        }
    }

    #[test]
    fn anim_player_socket_attach_and_nav_agent_validate_canonicalize_and_hydrate() {
        let registry = ComponentTypeRegistry::new(None).unwrap();
        assert_eq!(registry.len(), NATIVE_SIM_COMPONENT_COUNT);

        let clip = tethys_sim::anim_clip_id("attack");
        let socket = tethys_sim::anim_socket_id("hand_r");
        let mut comp_map = ComponentMap::new();
        comp_map.insert(
            "AnimPlayer".to_owned(),
            BTreeMap::from([
                ("clip_handle".to_owned(), json!(clip)),
                ("time_ticks".to_owned(), json!(9)),
                ("speed".to_owned(), json!(-0.0)),
                ("sub_tick_q16".to_owned(), json!(16384)),
                (
                    "flags".to_owned(),
                    json!(tethys_sim::ANIM_PLAYER_FLAG_PLAYING | tethys_sim::ANIM_PLAYER_FLAG_LOOP),
                ),
            ]),
        );
        comp_map.insert(
            "SocketAttach".to_owned(),
            BTreeMap::from([
                ("target_entity".to_owned(), Value::Null),
                ("socket_id".to_owned(), json!(socket)),
                (
                    "flags".to_owned(),
                    json!(tethys_sim::SOCKET_ATTACH_FLAG_ACTIVE),
                ),
            ]),
        );
        comp_map.insert(
            "NavAgent".to_owned(),
            BTreeMap::from([
                ("target".to_owned(), json!([-0.0, 2.5, -0.0])),
                ("desired_velocity".to_owned(), json!([-0.0, -0.0, 1.25])),
                ("max_speed".to_owned(), json!(6.5)),
                ("arrival_radius".to_owned(), json!(-0.0)),
                ("repath_interval_ticks".to_owned(), json!(20)),
                ("ticks_until_repath".to_owned(), json!(5)),
                (
                    "flags".to_owned(),
                    json!(
                        tethys_sim::NavAgentFlags::ACTIVE | tethys_sim::NavAgentFlags::HAS_TARGET
                    ),
                ),
            ]),
        );

        let canonical = registry
            .validate_and_canonicalize_component_map(&comp_map, "/components")
            .unwrap();
        assert_eq!(canonical["AnimPlayer"]["speed"].to_string(), "0.0");
        assert_eq!(canonical["NavAgent"]["target"].to_string(), "[0.0,2.5,0.0]");
        assert_eq!(
            canonical["NavAgent"]["desired_velocity"].to_string(),
            "[0.0,0.0,1.25]"
        );
        assert_eq!(canonical["NavAgent"]["arrival_radius"].to_string(), "0.0");

        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, None).unwrap();

        let ent = world.spawn();
        for name in ["AnimPlayer", "SocketAttach", "NavAgent"] {
            let layout = catalog.by_name(name).unwrap();
            let mut row = layout.default_bytes.clone();
            catalog
                .encode_field_overrides(layout.id, &mut row, &canonical[name])
                .unwrap();
            world.insert_raw(ent, layout.id, &row).unwrap();
        }

        let ap = *world.get::<AnimPlayer>(ent).unwrap().unwrap();
        assert_eq!(ap.clip_handle, clip);
        assert_eq!(ap.time_ticks, 9);
        assert_eq!(ap.speed.to_bits(), 0);
        assert_eq!(ap.sub_tick_q16, 16384);
        assert!(ap.is_playing());
        assert!(ap.is_looping());

        let sa = *world.get::<SocketAttach>(ent).unwrap().unwrap();
        assert!(!sa.target_entity.is_valid());
        assert_eq!(sa.socket_id, socket);
        assert!(sa.is_active());

        let na = *world.get::<NavAgent>(ent).unwrap().unwrap();
        assert_eq!(na.target[0].to_bits(), 0);
        assert_eq!(na.target[1], 2.5);
        assert_eq!(na.target[2].to_bits(), 0);
        assert_eq!(na.desired_velocity[0].to_bits(), 0);
        assert_eq!(na.desired_velocity[1].to_bits(), 0);
        assert_eq!(na.desired_velocity[2], 1.25);
        assert_eq!(na.max_speed, 6.5);
        assert_eq!(na.arrival_radius.to_bits(), 0);
        assert_eq!(na.repath_interval_ticks, 20);
        assert_eq!(na.ticks_until_repath, 5);

        // Domain validation rejections for new native components.
        for (comp_name, bad_fields, expected_path) in [
            (
                "AnimPlayer",
                BTreeMap::from([("speed".to_owned(), json!(-1.0))]),
                "/components/AnimPlayer/speed",
            ),
            (
                "AnimPlayer",
                BTreeMap::from([("sub_tick_q16".to_owned(), json!(65536))]),
                "/components/AnimPlayer/sub_tick_q16",
            ),
            (
                "NavAgent",
                BTreeMap::from([("max_speed".to_owned(), json!(-0.1))]),
                "/components/NavAgent/max_speed",
            ),
            (
                "NavAgent",
                BTreeMap::from([("arrival_radius".to_owned(), json!(-0.05))]),
                "/components/NavAgent/arrival_radius",
            ),
        ] {
            let mut bad_map = ComponentMap::new();
            bad_map.insert(comp_name.to_owned(), bad_fields);
            let err = registry
                .validate_and_canonicalize_component_map(&bad_map, "/components")
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
            assert_eq!(err.json_path, expected_path);
        }
    }
}
