//! Structured, machine-parseable scene diagnostics with stable error codes and RFC 6901 JSON Pointers.

use core::fmt;

use serde::{Deserialize, Serialize};

/// Stable `SCREAMING_SNAKE_CASE` error codes for `tethys-scene` operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SceneErrorCode {
    /// Filesystem I/O error (`"ERR_IO"`).
    ErrIo,
    /// TOML syntax or deserialization error (`"ERR_TOML_PARSE"`).
    ErrTomlParse,
    /// JSON syntax or deserialization error (`"ERR_JSON_PARSE"`).
    ErrJsonParse,
    /// Duplicate key detected in a JSON object (`"ERR_DUPLICATE_KEY"`).
    ErrDuplicateKey,
    /// Non-finite floating-point value (`NaN`, `+Inf`, `-Inf`) encountered (`"ERR_NON_FINITE_NUMBER"`).
    ErrNonFiniteNumber,
    /// Unsafe or malformed relative path (`"ERR_INVALID_PATH"`).
    ErrInvalidPath,
    /// Malformed or numeric-only semantic identifier (`"ERR_INVALID_SEMANTIC_ID"`).
    ErrInvalidSemanticId,
    /// Unsupported document `schema_version` (`"ERR_UNSUPPORTED_SCHEMA_VERSION"`).
    ErrUnsupportedSchemaVersion,
    /// JSON Schema Draft 2020-12 or structural invariant validation failure (`"ERR_SCHEMA_VALIDATION"`).
    ErrSchemaValidation,
    /// Referenced prefab does not exist (`"ERR_PREFAB_NOT_FOUND"`).
    ErrPrefabNotFound,
    /// Cyclic prefab `extends` inheritance chain (`"ERR_PREFAB_CYCLE"`).
    ErrPrefabCycle,
    /// Prefab inheritance chain exceeded maximum depth (`"ERR_PREFAB_DEPTH_EXCEEDED"`).
    ErrPrefabDepthExceeded,
    /// Referenced component type is not registered (`"ERR_UNKNOWN_COMPONENT"`).
    ErrUnknownComponent,
    /// Referenced field does not exist on the target component (`"ERR_UNKNOWN_FIELD"`).
    ErrUnknownField,
    /// Field value failed type, range, or domain validation (`"ERR_INVALID_FIELD_VALUE"`).
    ErrInvalidFieldValue,
    /// Duplicate entity semantic identifier (`"ERR_DUPLICATE_ENTITY_ID"`).
    ErrDuplicateEntityId,
    /// Referenced entity does not exist (`"ERR_ENTITY_NOT_FOUND"`).
    ErrEntityNotFound,
    /// Entity cannot be deleted while it still has child entities (`"ERR_ENTITY_HAS_CHILDREN"`).
    ErrEntityHasChildren,
    /// Referenced scene layer does not exist (`"ERR_LAYER_NOT_FOUND"`).
    ErrLayerNotFound,
    /// Referenced scene document does not exist (`"ERR_SCENE_NOT_FOUND"`).
    ErrSceneNotFound,
    /// Referenced UI document does not exist (`"ERR_UI_NOT_FOUND"`).
    ErrUiNotFound,
    /// Referenced UI node does not exist (`"ERR_UI_NODE_NOT_FOUND"`).
    ErrUiNodeNotFound,
    /// UI document failed semantic validation (`"ERR_UI_VALIDATION"`).
    ErrUiValidation,
    /// Component already exists on target entity (`"ERR_COMPONENT_ALREADY_EXISTS"`).
    ErrComponentAlreadyExists,
    /// Component is not present on target entity (`"ERR_COMPONENT_NOT_PRESENT"`).
    ErrComponentNotPresent,
    /// Entity parent-child hierarchy contains a cycle (`"ERR_HIERARCHY_CYCLE"`).
    ErrHierarchyCycle,
    /// Entity parent-child hierarchy exceeded maximum depth (`"ERR_HIERARCHY_DEPTH_EXCEEDED"`).
    ErrHierarchyDepthExceeded,
    /// Patch `base_rev` does not match current scene revision (`"ERR_BASE_REV_MISMATCH"`).
    ErrBaseRevMismatch,
    /// Patch contains zero operations (`"ERR_EMPTY_PATCH"`).
    ErrEmptyPatch,
    /// Same physical input button/key bound to two different actions (`"ERR_INPUT_BINDING_CONFLICT"`).
    ErrInputBindingConflict,
    /// Patch operation is unknown or structurally invalid (`"ERR_INVALID_PATCH_OP"`).
    ErrInvalidPatchOp,
    /// Failed to hydrate resolved scene state into ECS [`tethys_ecs::World`] (`"ERR_ECS_HYDRATION"`).
    ErrEcsHydration,
    /// Deterministic 3-way merge conflict encountered (`"ERR_MERGE_CONFLICT"`).
    ErrMergeConflict,
}

impl SceneErrorCode {
    /// Returns the stable `SCREAMING_SNAKE_CASE` string representation of this error code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ErrIo => "ERR_IO",
            Self::ErrTomlParse => "ERR_TOML_PARSE",
            Self::ErrJsonParse => "ERR_JSON_PARSE",
            Self::ErrDuplicateKey => "ERR_DUPLICATE_KEY",
            Self::ErrNonFiniteNumber => "ERR_NON_FINITE_NUMBER",
            Self::ErrInvalidPath => "ERR_INVALID_PATH",
            Self::ErrInvalidSemanticId => "ERR_INVALID_SEMANTIC_ID",
            Self::ErrUnsupportedSchemaVersion => "ERR_UNSUPPORTED_SCHEMA_VERSION",
            Self::ErrSchemaValidation => "ERR_SCHEMA_VALIDATION",
            Self::ErrPrefabNotFound => "ERR_PREFAB_NOT_FOUND",
            Self::ErrPrefabCycle => "ERR_PREFAB_CYCLE",
            Self::ErrPrefabDepthExceeded => "ERR_PREFAB_DEPTH_EXCEEDED",
            Self::ErrUnknownComponent => "ERR_UNKNOWN_COMPONENT",
            Self::ErrUnknownField => "ERR_UNKNOWN_FIELD",
            Self::ErrInvalidFieldValue => "ERR_INVALID_FIELD_VALUE",
            Self::ErrDuplicateEntityId => "ERR_DUPLICATE_ENTITY_ID",
            Self::ErrEntityNotFound => "ERR_ENTITY_NOT_FOUND",
            Self::ErrEntityHasChildren => "ERR_ENTITY_HAS_CHILDREN",
            Self::ErrLayerNotFound => "ERR_LAYER_NOT_FOUND",
            Self::ErrSceneNotFound => "ERR_SCENE_NOT_FOUND",
            Self::ErrUiNotFound => "ERR_UI_NOT_FOUND",
            Self::ErrUiNodeNotFound => "ERR_UI_NODE_NOT_FOUND",
            Self::ErrUiValidation => "ERR_UI_VALIDATION",
            Self::ErrComponentAlreadyExists => "ERR_COMPONENT_ALREADY_EXISTS",
            Self::ErrComponentNotPresent => "ERR_COMPONENT_NOT_PRESENT",
            Self::ErrHierarchyCycle => "ERR_HIERARCHY_CYCLE",
            Self::ErrHierarchyDepthExceeded => "ERR_HIERARCHY_DEPTH_EXCEEDED",
            Self::ErrBaseRevMismatch => "ERR_BASE_REV_MISMATCH",
            Self::ErrEmptyPatch => "ERR_EMPTY_PATCH",
            Self::ErrInputBindingConflict => "ERR_INPUT_BINDING_CONFLICT",
            Self::ErrInvalidPatchOp => "ERR_INVALID_PATCH_OP",
            Self::ErrEcsHydration => "ERR_ECS_HYDRATION",
            Self::ErrMergeConflict => "ERR_MERGE_CONFLICT",
        }
    }
}

impl fmt::Display for SceneErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Escapes a single RFC 6901 JSON Pointer reference token (`~` -> `~0`, `/` -> `~1`).
pub fn escape_json_pointer_segment(segment: &str) -> String {
    if !segment.contains('~') && !segment.contains('/') {
        return segment.to_owned();
    }
    let mut out = String::with_capacity(segment.len() + 4);
    for ch in segment.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            other => out.push(other),
        }
    }
    out
}

/// Appends a single object key `segment` onto an RFC 6901 JSON Pointer `base`.
///
/// Uses `""` for the document root, emitting `"/<escaped>"` for top-level keys and
/// `"<base>/<escaped>"` for nested keys.
pub fn join_json_pointer(base: &str, segment: &str) -> String {
    let escaped = escape_json_pointer_segment(segment);
    if base.is_empty() {
        format!("/{escaped}")
    } else {
        format!("{base}/{escaped}")
    }
}

/// Appends an array `index` segment onto an RFC 6901 JSON Pointer `base`.
pub fn join_json_pointer_index(base: &str, index: usize) -> String {
    if base.is_empty() {
        format!("/{index}")
    } else {
        format!("{base}/{index}")
    }
}

/// Structured diagnostic error emitted by all `tethys-scene` loaders, validators, and patchers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneError {
    /// Stable `SCREAMING_SNAKE_CASE` error classification code.
    pub code: SceneErrorCode,
    /// Exact RFC 6901 JSON Pointer (`""` for document root, `"/foo/bar"` for nested locations).
    pub json_path: String,
    /// Optional workspace-relative or filesystem path where the error originated.
    pub file: Option<String>,
    /// Optional semantic entity identifier associated with the error.
    pub entity: Option<String>,
    /// Human-readable error explanation.
    pub message: String,
    /// Optional actionable hint for resolving the diagnostic.
    pub hint: Option<String>,
}

impl SceneError {
    /// Constructs a new [`SceneError`] with the given `code`, RFC 6901 `json_path`, and `message`.
    pub fn new(
        code: SceneErrorCode,
        json_path: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            json_path: json_path.into(),
            file: None,
            entity: None,
            message: message.into(),
            hint: None,
        }
    }

    /// Returns the stable `SCREAMING_SNAKE_CASE` string representation of [`Self::code`].
    #[inline]
    pub const fn code_str(&self) -> &'static str {
        self.code.as_str()
    }

    /// Attaches a source `file` path to this diagnostic.
    pub fn with_file(mut self, file: impl Into<String>) -> Self {
        self.file = Some(file.into());
        self
    }

    /// Attaches a semantic `entity` identifier to this diagnostic.
    pub fn with_entity(mut self, entity: impl Into<String>) -> Self {
        self.entity = Some(entity.into());
        self
    }

    /// Attaches an actionable recovery `hint` to this diagnostic.
    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub(crate) fn with_file_if_absent(mut self, file: &str) -> Self {
        if self.file.is_none() {
            self.file = Some(file.to_owned());
        }
        self
    }

    pub(crate) fn with_entity_if_absent(mut self, entity: &str) -> Self {
        if self.entity.is_none() {
            self.entity = Some(entity.to_owned());
        }
        self
    }

    /// Prepends an RFC 6901 `prefix` pointer onto [`Self::json_path`].
    pub fn prefix_json_path(mut self, prefix: &str) -> Self {
        if prefix.is_empty() {
            return self;
        }
        let normalized_prefix = if prefix.starts_with('/') {
            prefix.to_owned()
        } else {
            format!("/{}", escape_json_pointer_segment(prefix))
        };
        if self.json_path.is_empty() {
            self.json_path = normalized_prefix;
        } else if self.json_path.starts_with('/') {
            self.json_path = format!("{normalized_prefix}{}", self.json_path);
        } else {
            self.json_path = format!(
                "{normalized_prefix}/{}",
                escape_json_pointer_segment(&self.json_path)
            );
        }
        self
    }
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}]", self.code.as_str())?;
        if let Some(file) = &self.file {
            write!(f, " ({file})")?;
        }
        if let Some(entity) = &self.entity {
            write!(f, " [entity:{entity}]")?;
        }
        if !self.json_path.is_empty() {
            write!(f, " at '{}'", self.json_path)?;
        }
        write!(f, ": {}", self.message)?;
        if let Some(hint) = &self.hint {
            write!(f, " (hint: {hint})")?;
        }
        Ok(())
    }
}

impl std::error::Error for SceneError {}

/// Convenience result alias for `tethys-scene` operations.
pub type SceneResult<T> = Result<T, SceneError>;

pub(crate) fn derived_parent_component_error(json_path: impl Into<String>) -> SceneError {
    SceneError::new(
        SceneErrorCode::ErrInvalidFieldValue,
        json_path,
        "component 'Parent' is derived from the semantic 'parent' field and cannot be authored directly",
    )
    .with_hint(
        "set the entity-level 'parent' semantic ID instead of authoring a raw ECS 'Parent' component",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_CODES: [SceneErrorCode; 33] = [
        SceneErrorCode::ErrIo,
        SceneErrorCode::ErrTomlParse,
        SceneErrorCode::ErrJsonParse,
        SceneErrorCode::ErrDuplicateKey,
        SceneErrorCode::ErrNonFiniteNumber,
        SceneErrorCode::ErrInvalidPath,
        SceneErrorCode::ErrInvalidSemanticId,
        SceneErrorCode::ErrUnsupportedSchemaVersion,
        SceneErrorCode::ErrSchemaValidation,
        SceneErrorCode::ErrPrefabNotFound,
        SceneErrorCode::ErrPrefabCycle,
        SceneErrorCode::ErrPrefabDepthExceeded,
        SceneErrorCode::ErrUnknownComponent,
        SceneErrorCode::ErrUnknownField,
        SceneErrorCode::ErrInvalidFieldValue,
        SceneErrorCode::ErrDuplicateEntityId,
        SceneErrorCode::ErrEntityNotFound,
        SceneErrorCode::ErrEntityHasChildren,
        SceneErrorCode::ErrLayerNotFound,
        SceneErrorCode::ErrSceneNotFound,
        SceneErrorCode::ErrUiNotFound,
        SceneErrorCode::ErrUiNodeNotFound,
        SceneErrorCode::ErrUiValidation,
        SceneErrorCode::ErrComponentAlreadyExists,
        SceneErrorCode::ErrComponentNotPresent,
        SceneErrorCode::ErrHierarchyCycle,
        SceneErrorCode::ErrHierarchyDepthExceeded,
        SceneErrorCode::ErrBaseRevMismatch,
        SceneErrorCode::ErrEmptyPatch,
        SceneErrorCode::ErrInputBindingConflict,
        SceneErrorCode::ErrInvalidPatchOp,
        SceneErrorCode::ErrEcsHydration,
        SceneErrorCode::ErrMergeConflict,
    ];

    #[test]
    fn error_codes_serde_round_trip_matches_as_str() {
        for code in ALL_CODES {
            let serialized = serde_json::to_string(&code).unwrap();
            assert_eq!(serialized, format!("\"{}\"", code.as_str()));
            let deserialized: SceneErrorCode = serde_json::from_str(&serialized).unwrap();
            assert_eq!(deserialized, code);
            assert_eq!(code.to_string(), code.as_str());
        }
    }

    #[test]
    fn rfc6901_json_pointer_escaping_and_joining() {
        assert_eq!(escape_json_pointer_segment("plain"), "plain");
        assert_eq!(escape_json_pointer_segment("a/b"), "a~1b");
        assert_eq!(escape_json_pointer_segment("m~n"), "m~0n");
        assert_eq!(escape_json_pointer_segment("a~b/c~1d"), "a~0b~1c~01d");

        assert_eq!(join_json_pointer("", "foo"), "/foo");
        assert_eq!(join_json_pointer("", ""), "/");
        assert_eq!(join_json_pointer("/foo", "bar/baz~0"), "/foo/bar~1baz~00");
        assert_eq!(join_json_pointer_index("", 0), "/0");
        assert_eq!(join_json_pointer_index("/entities", 3), "/entities/3");
    }

    #[test]
    fn scene_error_builders_prefix_and_display() {
        let err = SceneError::new(
            SceneErrorCode::ErrUnknownField,
            "/Transform3D/bogus",
            "field 'bogus' does not exist",
        )
        .prefix_json_path("/entities/0/components")
        .with_file("scenes/main/layer.json")
        .with_entity("hero")
        .with_hint("valid fields: pos, rot, scale");

        assert_eq!(err.code, SceneErrorCode::ErrUnknownField);
        assert_eq!(err.code_str(), "ERR_UNKNOWN_FIELD");
        assert_eq!(err.json_path, "/entities/0/components/Transform3D/bogus");
        assert_eq!(err.file.as_deref(), Some("scenes/main/layer.json"));
        assert_eq!(err.entity.as_deref(), Some("hero"));
        assert_eq!(err.hint.as_deref(), Some("valid fields: pos, rot, scale"));

        let rendered = err.to_string();
        assert!(rendered.contains("[ERR_UNKNOWN_FIELD]"));
        assert!(rendered.contains("scenes/main/layer.json"));
        assert!(rendered.contains("[entity:hero]"));
        assert!(rendered.contains("/entities/0/components/Transform3D/bogus"));
        assert!(rendered.contains("hint:"));

        let root_prefixed =
            SceneError::new(SceneErrorCode::ErrInvalidFieldValue, "", "bad").prefix_json_path("/a");
        assert_eq!(root_prefixed.json_path, "/a");
    }
}
