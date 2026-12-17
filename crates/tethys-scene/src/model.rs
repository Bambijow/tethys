//! Declarative scene, layer, entity, and prefab document models plus semantic ID and safe
//! relative-path validators.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{
    SceneError, SceneErrorCode, SceneResult, join_json_pointer, join_json_pointer_index,
};

/// Supported `scene.json` format version.
pub const SCENE_SCHEMA_VERSION: u32 = 1;

/// Supported `*.layer.json` format version.
pub const LAYER_SCHEMA_VERSION: u32 = 1;

/// Supported `*.prefab.json` format version.
pub const PREFAB_SCHEMA_VERSION: u32 = 1;

/// Supported `ScenePatch` format version.
pub const PATCH_SCHEMA_VERSION: u32 = 1;

/// Maximum permitted prefab `extends` inheritance chain depth.
pub const MAX_PREFAB_DEPTH: usize = 32;

/// Maximum permitted entity parent-child hierarchy nesting depth.
pub const MAX_HIERARCHY_DEPTH: usize = 128;

/// Maximum permitted byte length of a semantic identifier.
pub const MAX_SEMANTIC_ID_LEN: usize = 128;

/// Deterministic component-name -> field-name -> JSON-value map used by entities and prefabs.
pub type ComponentMap = BTreeMap<String, BTreeMap<String, serde_json::Value>>;

/// Returns `true` if `id` is a valid semantic identifier.
///
/// Rules:
/// - Non-empty and at most [`MAX_SEMANTIC_ID_LEN`] bytes.
/// - First byte must be ASCII alphabetic (`A-Z`, `a-z`) or `_` (rejects numeric-only IDs like `"0"`).
/// - Remaining bytes must be ASCII alphanumeric (`A-Z`, `a-z`, `0-9`), `_`, `.`, or `-`.
pub fn is_valid_semantic_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_SEMANTIC_ID_LEN {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// Validates a semantic identifier, returning [`SceneErrorCode::ErrInvalidSemanticId`] at
/// `json_path` if invalid.
pub fn validate_semantic_id(id: &str, json_path: &str) -> SceneResult<()> {
    if is_valid_semantic_id(id) {
        Ok(())
    } else {
        Err(SceneError::new(
            SceneErrorCode::ErrInvalidSemanticId,
            json_path,
            format!(
                "invalid semantic identifier '{id}': must be 1..={MAX_SEMANTIC_ID_LEN} ASCII chars starting with a letter or '_', followed by letters, digits, '_', '.', or '-'"
            ),
        )
        .with_hint("use a descriptive semantic ID such as 'player_01' or 'level.spawn_point'"))
    }
}

/// Validates a workspace-safe relative path using forward slashes (`/`), returning
/// [`SceneErrorCode::ErrInvalidPath`] at `json_path` if unsafe or malformed.
///
/// Rejects empty strings, leading/trailing `/`, backslashes (`\`), `..` or `.` segments, empty
/// `//` segments, colons (`:`), and NUL or ASCII control characters.
pub fn validate_relative_path(path: &str, json_path: &str) -> SceneResult<String> {
    if path.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            "relative path must not be empty",
        ));
    }
    if path.starts_with('/') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("path '{path}' must be relative (leading '/' is forbidden)"),
        ));
    }
    if path.contains('\\') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("path '{path}' must use forward slashes '/' (backslash '\\' is forbidden)"),
        ));
    }
    if path.contains(':') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("path '{path}' must not contain ':'"),
        ));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("path '{path}' contains forbidden NUL or control characters"),
        ));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidPath,
                json_path,
                format!("path '{path}' contains forbidden segment '{segment}'"),
            ));
        }
    }
    Ok(path.to_owned())
}

/// Validates a prefab reference (`EntitySpec::prefab` or `PrefabDocument::extends`), accepting
/// either a semantic ID (e.g. `"enemy.goblin"`) or a safe workspace-relative path containing `/`
/// (e.g. `"prefabs/goblin.prefab.json"`).
pub fn validate_prefab_ref(reference: &str, json_path: &str) -> SceneResult<()> {
    if reference.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidSemanticId,
            json_path,
            "prefab reference must not be empty",
        ));
    }
    if reference.contains('/')
        || reference.contains('\\')
        || reference.contains(':')
        || reference == "."
        || reference == ".."
    {
        let _ = validate_relative_path(reference, json_path)?;
        Ok(())
    } else {
        validate_semantic_id(reference, json_path)
    }
}

/// Camera projection mode for a [`SceneDocument`].
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CameraProjection {
    /// Parallel orthographic projection (common for 2D / isometric views).
    Orthographic,
    /// Perspective projection with vertical field of view (default).
    #[default]
    Perspective,
}

const fn default_camera_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

const fn default_camera_near() -> f32 {
    0.1
}

const fn default_camera_far() -> f32 {
    1000.0
}

/// Declarative scene camera specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraSpec {
    /// Projection type (`"orthographic"` or `"perspective"`).
    pub projection: CameraProjection,
    /// Camera world position `[x, y, z]` in meters.
    pub pos: [f32; 3],
    /// Look-at target world position `[x, y, z]` in meters.
    pub target: [f32; 3],
    /// Up direction vector `[x, y, z]` (default `[0.0, 1.0, 0.0]`).
    #[serde(default = "default_camera_up")]
    pub up: [f32; 3],
    /// Vertical field of view in degrees for perspective cameras (`(0.0, 180.0)` when `Some`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov_deg: Option<f32>,
    /// Visible vertical world height in meters for orthographic cameras (`> 0.0` when `Some`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ortho_height: Option<f32>,
    /// Near clip plane distance in meters (`> 0.0`, default `0.1`).
    #[serde(default = "default_camera_near")]
    pub near: f32,
    /// Far clip plane distance in meters (`> near`, default `1000.0`).
    #[serde(default = "default_camera_far")]
    pub far: f32,
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self {
            projection: CameraProjection::Perspective,
            pos: [0.0, 5.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: default_camera_up(),
            fov_deg: Some(60.0),
            ortho_height: None,
            near: default_camera_near(),
            far: default_camera_far(),
        }
    }
}

impl CameraSpec {
    /// Normalizes all `-0.0` floating-point fields to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        canonicalize_f32_array(&mut self.pos);
        canonicalize_f32_array(&mut self.target);
        canonicalize_f32_array(&mut self.up);
        if let Some(fov) = &mut self.fov_deg {
            *fov = canonicalize_zero_f32(*fov);
        }
        if let Some(ortho) = &mut self.ortho_height {
            *ortho = canonicalize_zero_f32(*ortho);
        }
        self.near = canonicalize_zero_f32(self.near);
        self.far = canonicalize_zero_f32(self.far);
    }

    /// Validates all numeric bounds and finiteness invariants on this camera specification.
    pub fn validate(&self, base_path: &str) -> SceneResult<()> {
        validate_finite_f32_array(&self.pos, &join_json_pointer(base_path, "pos"))?;
        validate_finite_f32_array(&self.target, &join_json_pointer(base_path, "target"))?;
        let up_path = join_json_pointer(base_path, "up");
        validate_finite_f32_array(&self.up, &up_path)?;
        let up_len_sq = self.up[0] * self.up[0] + self.up[1] * self.up[1] + self.up[2] * self.up[2];
        if !up_len_sq.is_finite() || up_len_sq == 0.0 {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                up_path,
                "camera up vector must be non-zero",
            ));
        }

        if let Some(fov) = self.fov_deg {
            let fov_path = join_json_pointer(base_path, "fov_deg");
            if !fov.is_finite() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrNonFiniteNumber,
                    fov_path,
                    "camera fov_deg must be finite",
                ));
            }
            if fov <= 0.0 || fov >= 180.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    fov_path,
                    format!("camera fov_deg ({fov}) must be strictly between 0.0 and 180.0"),
                ));
            }
        }

        if let Some(ortho) = self.ortho_height {
            let ortho_path = join_json_pointer(base_path, "ortho_height");
            if !ortho.is_finite() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrNonFiniteNumber,
                    ortho_path,
                    "camera ortho_height must be finite",
                ));
            }
            if ortho <= 0.0 {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    ortho_path,
                    format!("camera ortho_height ({ortho}) must be strictly positive"),
                ));
            }
        }

        let near_path = join_json_pointer(base_path, "near");
        if !self.near.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                near_path,
                "camera near clip plane must be finite",
            ));
        }
        if self.near <= 0.0 {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                near_path,
                format!("camera near ({}) must be strictly positive", self.near),
            ));
        }

        let far_path = join_json_pointer(base_path, "far");
        if !self.far.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                far_path,
                "camera far clip plane must be finite",
            ));
        }
        if self.far <= self.near {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                far_path,
                format!(
                    "camera far ({}) must be strictly greater than near ({})",
                    self.far, self.near
                ),
            ));
        }

        Ok(())
    }
}

/// Declarative scene lighting and backdrop environment specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvironmentSpec {
    /// Ambient light linear RGB color `[r, g, b]` in `[0.0, 1.0]`.
    pub ambient_color: [f32; 3],
    /// Ambient light intensity multiplier (`>= 0.0`).
    pub ambient_intensity: f32,
    /// Clear/backdrop RGBA color `[r, g, b, a]` in `[0.0, 1.0]`.
    pub clear_color: [f32; 4],
    /// Whether atmospheric distance fog is enabled.
    pub fog_enabled: bool,
}

impl Default for EnvironmentSpec {
    fn default() -> Self {
        Self {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.25,
            clear_color: [0.05, 0.05, 0.08, 1.0],
            fog_enabled: false,
        }
    }
}

impl EnvironmentSpec {
    /// Normalizes all `-0.0` floating-point fields to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        canonicalize_f32_array(&mut self.ambient_color);
        self.ambient_intensity = canonicalize_zero_f32(self.ambient_intensity);
        canonicalize_f32_array(&mut self.clear_color);
    }

    /// Validates all numeric bounds and finiteness invariants on this environment specification.
    pub fn validate(&self, base_path: &str) -> SceneResult<()> {
        let ambient_path = join_json_pointer(base_path, "ambient_color");
        validate_unit_color_array(&self.ambient_color, &ambient_path)?;

        let intensity_path = join_json_pointer(base_path, "ambient_intensity");
        if !self.ambient_intensity.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                intensity_path,
                "environment ambient_intensity must be finite",
            ));
        }
        if self.ambient_intensity < 0.0 {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                intensity_path,
                format!(
                    "environment ambient_intensity ({}) must be non-negative",
                    self.ambient_intensity
                ),
            ));
        }

        let clear_path = join_json_pointer(base_path, "clear_color");
        validate_unit_color_array(&self.clear_color, &clear_path)?;

        Ok(())
    }
}

/// Top-level `scene.json` document describing camera, environment, layer list, and UI overlays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneDocument {
    /// Format version (must equal [`SCENE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Scene semantic identifier.
    pub id: String,
    /// Active camera specification.
    pub camera: CameraSpec,
    /// Lighting and clear-color environment settings.
    #[serde(default)]
    pub environment: EnvironmentSpec,
    /// Ordered list of workspace-relative `*.layer.json` paths belonging to this scene.
    #[serde(default)]
    pub layers: Vec<String>,
    /// Ordered list of workspace-relative `*.ui.json` paths loaded with this scene.
    #[serde(default)]
    pub ui: Vec<String>,
}

impl SceneDocument {
    /// Validates structural, version, semantic ID, camera, environment, and path invariants.
    pub fn validate(&self) -> SceneResult<()> {
        if self.schema_version != SCENE_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported scene schema_version {} (expected {SCENE_SCHEMA_VERSION})",
                    self.schema_version
                ),
            ));
        }
        validate_semantic_id(&self.id, "/id")?;
        self.camera.validate("/camera")?;
        self.environment.validate("/environment")?;

        let mut seen_layers = BTreeSet::new();
        for (i, path) in self.layers.iter().enumerate() {
            let p = join_json_pointer_index("/layers", i);
            validate_relative_path(path, &p)?;
            if !seen_layers.insert(path.as_str()) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    p,
                    format!("duplicate layer path '{path}' in scene '{}'", self.id),
                ));
            }
        }

        let mut seen_ui = BTreeSet::new();
        for (i, path) in self.ui.iter().enumerate() {
            let p = join_json_pointer_index("/ui", i);
            validate_relative_path(path, &p)?;
            if !seen_ui.insert(path.as_str()) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    p,
                    format!("duplicate UI document path '{path}' in scene '{}'", self.id),
                ));
            }
        }

        Ok(())
    }

    /// Normalizes `-0.0` floats to `+0.0` in camera and environment fields.
    pub fn canonicalize(&mut self) {
        self.camera.canonicalize();
        self.environment.canonicalize();
    }
}

/// Declarative specification of a single entity inside a [`LayerDocument`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntitySpec {
    /// Scene-unique semantic entity identifier.
    pub id: String,
    /// Optional semantic identifier of this entity's parent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// Optional prefab identifier or relative path instantiated by this entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefab: Option<String>,
    /// Direct component definitions (must be empty when `prefab` is `Some`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: ComponentMap,
    /// Field-level overrides applied on top of `prefab` (must be empty when `prefab` is `None`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub overrides: ComponentMap,
    /// Prefab components removed on this instance (must be empty when `prefab` is `None`).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_components: BTreeSet<String>,
}

impl EntitySpec {
    /// Validates semantic IDs, prefab reference, and mutual-exclusion invariants between
    /// `prefab`, `components`, `overrides`, and `removed_components`.
    pub fn validate_invariants(&self, base_path: &str) -> SceneResult<()> {
        validate_semantic_id(&self.id, &join_json_pointer(base_path, "id"))?;

        if let Some(parent) = &self.parent {
            let parent_path = join_json_pointer(base_path, "parent");
            validate_semantic_id(parent, &parent_path)?;
            if parent == &self.id {
                return Err(SceneError::new(
                    SceneErrorCode::ErrHierarchyCycle,
                    parent_path,
                    format!("entity '{}' cannot be its own parent", self.id),
                )
                .with_entity(self.id.clone()));
            }
        }

        if let Some(prefab) = &self.prefab {
            let prefab_path = join_json_pointer(base_path, "prefab");
            validate_prefab_ref(prefab, &prefab_path)?;
            if !self.components.is_empty() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    join_json_pointer(base_path, "components"),
                    format!(
                        "entity '{}' instantiates prefab '{prefab}' and must use 'overrides' instead of 'components'",
                        self.id
                    ),
                )
                .with_entity(self.id.clone())
                .with_hint("move component customizations into 'overrides' or remove 'prefab'"));
            }
        } else {
            if !self.overrides.is_empty() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    join_json_pointer(base_path, "overrides"),
                    format!(
                        "entity '{}' has no 'prefab' and must use 'components' instead of 'overrides'",
                        self.id
                    ),
                )
                .with_entity(self.id.clone())
                .with_hint("move component definitions into 'components' or specify a 'prefab'"));
            }
            if !self.removed_components.is_empty() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    join_json_pointer(base_path, "removed_components"),
                    format!(
                        "entity '{}' cannot specify 'removed_components' without a 'prefab'",
                        self.id
                    ),
                )
                .with_entity(self.id.clone()));
            }
        }

        Ok(())
    }
}

/// Declarative `*.layer.json` document grouping entities within a scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerDocument {
    /// Format version (must equal [`LAYER_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Layer semantic identifier.
    pub name: String,
    /// Ordered list of entity specifications in this layer.
    #[serde(default)]
    pub entities: Vec<EntitySpec>,
}

impl LayerDocument {
    /// Validates version, layer name, entity invariants, and per-layer entity ID uniqueness.
    pub fn validate(&self) -> SceneResult<()> {
        if self.schema_version != LAYER_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported layer schema_version {} (expected {LAYER_SCHEMA_VERSION})",
                    self.schema_version
                ),
            ));
        }
        validate_semantic_id(&self.name, "/name")?;

        let mut seen_ids = BTreeSet::new();
        for (i, entity) in self.entities.iter().enumerate() {
            let entity_path = join_json_pointer_index("/entities", i);
            entity.validate_invariants(&entity_path)?;
            if !seen_ids.insert(entity.id.as_str()) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrDuplicateEntityId,
                    join_json_pointer(&entity_path, "id"),
                    format!(
                        "duplicate entity id '{}' in layer '{}'",
                        entity.id, self.name
                    ),
                )
                .with_entity(entity.id.clone()));
            }
        }
        Ok(())
    }
}

/// Declarative `*.prefab.json` reusable entity blueprint supporting single inheritance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefabDocument {
    /// Format version (must equal [`PREFAB_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Prefab semantic identifier.
    pub id: String,
    /// Optional parent prefab identifier or relative path this prefab extends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extends: Option<String>,
    /// Component definitions or overrides introduced by this prefab.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: ComponentMap,
    /// Parent prefab components removed by this prefab (must be empty when `extends` is `None`).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_components: BTreeSet<String>,
}

impl PrefabDocument {
    /// Validates version, semantic ID, `extends` reference, and `removed_components` invariant.
    pub fn validate_invariants(&self) -> SceneResult<()> {
        if self.schema_version != PREFAB_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported prefab schema_version {} (expected {PREFAB_SCHEMA_VERSION})",
                    self.schema_version
                ),
            ));
        }
        validate_semantic_id(&self.id, "/id")?;

        if let Some(extends) = &self.extends {
            validate_prefab_ref(extends, "/extends")?;
            if extends == &self.id {
                return Err(SceneError::new(
                    SceneErrorCode::ErrPrefabCycle,
                    "/extends",
                    format!("prefab '{}' cannot extend itself", self.id),
                ));
            }
        } else if !self.removed_components.is_empty() {
            return Err(SceneError::new(
                SceneErrorCode::ErrSchemaValidation,
                "/removed_components",
                format!(
                    "prefab '{}' cannot specify 'removed_components' without 'extends'",
                    self.id
                ),
            ));
        }
        Ok(())
    }
}

fn canonicalize_f32_array<const N: usize>(arr: &mut [f32; N]) {
    for v in arr {
        *v = canonicalize_zero_f32(*v);
    }
}

fn validate_finite_f32_array<const N: usize>(arr: &[f32; N], base_path: &str) -> SceneResult<()> {
    for (i, &v) in arr.iter().enumerate() {
        if !v.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                join_json_pointer_index(base_path, i),
                "floating-point value must be finite",
            ));
        }
    }
    Ok(())
}

fn validate_unit_color_array<const N: usize>(arr: &[f32; N], base_path: &str) -> SceneResult<()> {
    for (i, &v) in arr.iter().enumerate() {
        let p = join_json_pointer_index(base_path, i);
        if !v.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                p,
                "color channel must be finite",
            ));
        }
        if !(0.0..=1.0).contains(&v) {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                p,
                format!("color channel value {v} must be in [0.0, 1.0]"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_id_validation_accepts_valid_and_rejects_numeric_and_malformed() {
        for valid in ["player", "_root", "enemy.goblin-01", "A", "hud_bar.v2"] {
            assert!(
                validate_semantic_id(valid, "/id").is_ok(),
                "expected '{valid}' to be valid"
            );
        }

        let max_len = "a".repeat(MAX_SEMANTIC_ID_LEN);
        assert!(validate_semantic_id(&max_len, "/id").is_ok());

        let too_long = "a".repeat(MAX_SEMANTIC_ID_LEN + 1);
        for invalid in [
            "", "0", "123", "1abc", "-abc", ".abc", "bad/id", "bad id", "bad:id", &too_long,
        ] {
            let err = validate_semantic_id(invalid, "/id").unwrap_err();
            assert_eq!(
                err.code,
                SceneErrorCode::ErrInvalidSemanticId,
                "expected '{invalid}' to fail with ERR_INVALID_SEMANTIC_ID"
            );
            assert_eq!(err.json_path, "/id");
        }
    }

    #[test]
    fn relative_path_validation_blocks_traversal_and_unsafe_paths() {
        for valid in [
            "scenes/main/scene.json",
            "ui/hud.ui.json",
            "project.toml",
            "a/b/c-1_2.json",
        ] {
            assert_eq!(validate_relative_path(valid, "/path").unwrap(), valid);
        }

        for invalid in [
            "",
            "../escape",
            "a/../b",
            "./local",
            "a/./b",
            "/abs",
            "/etc/passwd",
            "a\\b",
            "a//b",
            "trailing/",
            "C:foo",
            "file:foo",
            "bad\0null",
            "bad\nnewline",
        ] {
            let err = validate_relative_path(invalid, "/path").unwrap_err();
            assert_eq!(
                err.code,
                SceneErrorCode::ErrInvalidPath,
                "expected '{invalid}' to fail with ERR_INVALID_PATH"
            );
            assert_eq!(err.json_path, "/path");
        }
    }

    #[test]
    fn entity_spec_enforces_prefab_vs_components_invariants() {
        let mut comp_map = ComponentMap::new();
        comp_map.insert("Transform3D".to_owned(), BTreeMap::new());

        let direct_ok = EntitySpec {
            id: "hero".to_owned(),
            parent: None,
            prefab: None,
            components: comp_map.clone(),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::new(),
        };
        assert!(direct_ok.validate_invariants("/entities/0").is_ok());

        let prefab_ok = EntitySpec {
            id: "goblin_01".to_owned(),
            parent: Some("hero".to_owned()),
            prefab: Some("prefabs/goblin.prefab.json".to_owned()),
            components: ComponentMap::new(),
            overrides: comp_map.clone(),
            removed_components: BTreeSet::from(["Collider".to_owned()]),
        };
        assert!(prefab_ok.validate_invariants("/entities/1").is_ok());

        // Prefab + non-empty components -> error
        let bad_prefab_with_comps = EntitySpec {
            id: "bad_1".to_owned(),
            parent: None,
            prefab: Some("goblin".to_owned()),
            components: comp_map.clone(),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::new(),
        };
        let err = bad_prefab_with_comps
            .validate_invariants("/entities/0")
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert_eq!(err.json_path, "/entities/0/components");

        // No prefab + non-empty overrides -> error
        let bad_direct_with_overrides = EntitySpec {
            id: "bad_2".to_owned(),
            parent: None,
            prefab: None,
            components: ComponentMap::new(),
            overrides: comp_map,
            removed_components: BTreeSet::new(),
        };
        let err = bad_direct_with_overrides
            .validate_invariants("/entities/0")
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert_eq!(err.json_path, "/entities/0/overrides");

        // No prefab + non-empty removed_components -> error
        let bad_direct_with_removed = EntitySpec {
            id: "bad_3".to_owned(),
            parent: None,
            prefab: None,
            components: ComponentMap::new(),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::from(["RigidBody".to_owned()]),
        };
        let err = bad_direct_with_removed
            .validate_invariants("/entities/0")
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert_eq!(err.json_path, "/entities/0/removed_components");
    }

    #[test]
    fn prefab_document_enforces_extends_and_removed_components_invariant() {
        let base_ok = PrefabDocument {
            schema_version: PREFAB_SCHEMA_VERSION,
            id: "enemy_base".to_owned(),
            extends: None,
            components: ComponentMap::new(),
            removed_components: BTreeSet::new(),
        };
        assert!(base_ok.validate_invariants().is_ok());

        let child_ok = PrefabDocument {
            schema_version: PREFAB_SCHEMA_VERSION,
            id: "enemy_archer".to_owned(),
            extends: Some("enemy_base".to_owned()),
            components: ComponentMap::new(),
            removed_components: BTreeSet::from(["RigidBody".to_owned()]),
        };
        assert!(child_ok.validate_invariants().is_ok());

        let bad_removed_without_extends = PrefabDocument {
            schema_version: PREFAB_SCHEMA_VERSION,
            id: "bad_prefab".to_owned(),
            extends: None,
            components: ComponentMap::new(),
            removed_components: BTreeSet::from(["RigidBody".to_owned()]),
        };
        let err = bad_removed_without_extends
            .validate_invariants()
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSchemaValidation);
        assert_eq!(err.json_path, "/removed_components");

        let self_cycle = PrefabDocument {
            schema_version: PREFAB_SCHEMA_VERSION,
            id: "loop_prefab".to_owned(),
            extends: Some("loop_prefab".to_owned()),
            components: ComponentMap::new(),
            removed_components: BTreeSet::new(),
        };
        let err = self_cycle.validate_invariants().unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
        assert_eq!(err.json_path, "/extends");
    }

    #[test]
    fn scene_and_layer_document_validation() {
        let mut scene = SceneDocument {
            schema_version: SCENE_SCHEMA_VERSION,
            id: "main_level".to_owned(),
            camera: CameraSpec::default(),
            environment: EnvironmentSpec::default(),
            layers: vec!["scenes/main/terrain.layer.json".to_owned()],
            ui: vec!["ui/hud.ui.json".to_owned()],
        };
        assert!(scene.validate().is_ok());

        scene.camera.pos = [-0.0, 5.0, -0.0];
        scene.canonicalize();
        assert_eq!(scene.camera.pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(scene.camera.pos[2].to_bits(), 0.0_f32.to_bits());

        let layer = LayerDocument {
            schema_version: LAYER_SCHEMA_VERSION,
            name: "terrain".to_owned(),
            entities: vec![
                EntitySpec {
                    id: "floor".to_owned(),
                    parent: None,
                    prefab: None,
                    components: ComponentMap::new(),
                    overrides: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                },
                EntitySpec {
                    id: "floor".to_owned(),
                    parent: None,
                    prefab: None,
                    components: ComponentMap::new(),
                    overrides: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                },
            ],
        };
        let err = layer.validate().unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrDuplicateEntityId);
        assert_eq!(err.json_path, "/entities/1/id");
    }
}
