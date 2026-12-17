//! Hardened `project.toml` loader, eager validator, and canonical TOML serializer.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tethys_core::FixedTick;
use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::{
    GamepadButton, InputActionMap, KeyCode, PhysicsPlane, PointerButton, WorldProfile,
    WorldProfileConfig,
};

use crate::error::{
    SceneError, SceneErrorCode, SceneResult, join_json_pointer, join_json_pointer_index,
};
use crate::model::validate_relative_path;

/// Supported `project.toml` schema format version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

const fn default_project_schema_version() -> u32 {
    PROJECT_SCHEMA_VERSION
}

const fn default_gravity() -> [f32; 3] {
    WorldProfileConfig::DEFAULT_GRAVITY
}

const fn default_true() -> bool {
    true
}

/// High-level project simulation dimensionality profile mapping 1:1 to [`WorldProfile`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum ProjectProfile {
    /// Pure 2D game backed by `rapier2d`.
    Pure2D,
    /// 2.5D side-scroller backed by `rapier2d` on XY with preserved Z visual depth.
    Side25D,
    /// HD-2D diorama backed by `rapier2d` on XY or XZ with unified 3D transforms.
    Hd2D,
    /// Full 3D game backed by `rapier3d`.
    Full3D,
}

impl ProjectProfile {
    /// Converts this project profile into its runtime [`WorldProfile`] equivalent.
    #[inline]
    pub const fn to_world_profile(self) -> WorldProfile {
        match self {
            Self::Pure2D => WorldProfile::Pure2D,
            Self::Side25D => WorldProfile::Side25D,
            Self::Hd2D => WorldProfile::Hd2D,
            Self::Full3D => WorldProfile::Full3D,
        }
    }
}

impl From<ProjectProfile> for WorldProfile {
    #[inline]
    fn from(value: ProjectProfile) -> Self {
        value.to_world_profile()
    }
}

impl From<WorldProfile> for ProjectProfile {
    #[inline]
    fn from(value: WorldProfile) -> Self {
        match value {
            WorldProfile::Pure2D => Self::Pure2D,
            WorldProfile::Side25D => Self::Side25D,
            WorldProfile::Hd2D => Self::Hd2D,
            WorldProfile::Full3D => Self::Full3D,
        }
    }
}

/// 2D physics projection plane mapping 1:1 to [`PhysicsPlane`].
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum PhysicsPlaneConfig {
    /// Side-view / platformer plane (`X` right, `Y` up; default).
    #[default]
    #[serde(rename = "XY")]
    XY,
    /// Top-down diorama plane (`X` right, `Z` depth).
    #[serde(rename = "XZ")]
    XZ,
}

impl PhysicsPlaneConfig {
    /// Converts this configuration into its runtime [`PhysicsPlane`] equivalent.
    #[inline]
    pub const fn to_physics_plane(self) -> PhysicsPlane {
        match self {
            Self::XY => PhysicsPlane::XY,
            Self::XZ => PhysicsPlane::XZ,
        }
    }
}

impl From<PhysicsPlaneConfig> for PhysicsPlane {
    #[inline]
    fn from(value: PhysicsPlaneConfig) -> Self {
        value.to_physics_plane()
    }
}

impl From<PhysicsPlane> for PhysicsPlaneConfig {
    #[inline]
    fn from(value: PhysicsPlane) -> Self {
        match value {
            PhysicsPlane::XY => Self::XY,
            PhysicsPlane::XZ => Self::XZ,
        }
    }
}

/// Rational fixed-timestep configuration (`num / den` seconds per simulation tick).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedDtConfig {
    /// Numerator in seconds (must be `> 0`, default `1`).
    pub num: u32,
    /// Denominator in ticks (must be `> 0`, default `60`).
    pub den: u32,
}

impl Default for FixedDtConfig {
    fn default() -> Self {
        Self { num: 1, den: 60 }
    }
}

/// Physical keyboard, gamepad, and pointer bindings for a single logical input action.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ActionBindingSpec {
    /// Keyboard keys bound to this action.
    pub keys: Vec<KeyCode>,
    /// Gamepad buttons bound to this action.
    pub gamepad: Vec<GamepadButton>,
    /// Pointer buttons bound to this action.
    pub pointer: Vec<PointerButton>,
}

/// Input action map configuration section of `project.toml`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProjectInputConfig {
    /// Whether standard UI focus/confirm/cancel/pointer bindings are pre-populated (default `true`).
    #[serde(default = "default_true")]
    pub include_default_ui_bindings: bool,
    /// Deterministic map of logical action names to physical input bindings.
    pub actions: BTreeMap<String, ActionBindingSpec>,
}

impl Default for ProjectInputConfig {
    fn default() -> Self {
        Self {
            include_default_ui_bindings: true,
            actions: BTreeMap::new(),
        }
    }
}

/// Ordered Luau script registration lists for pre- and post-physics simulation phases.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProjectScriptsConfig {
    /// Workspace-relative script paths executing in `ScriptPrePhysics` (Phase 2).
    pub pre_physics: Vec<String>,
    /// Workspace-relative script paths executing in `ScriptPostPhysics` (Phase 6).
    pub post_physics: Vec<String>,
}

/// Top-level `project.toml` workspace manifest configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectConfig {
    /// Schema format version (defaults to `1`, must equal [`PROJECT_SCHEMA_VERSION`]).
    #[serde(default = "default_project_schema_version")]
    pub schema_version: u32,
    /// Non-empty project name.
    pub name: String,
    /// Simulation dimensionality profile.
    pub profile: ProjectProfile,
    /// 2D physics projection plane (defaults to [`PhysicsPlaneConfig::XY`]).
    #[serde(default)]
    pub physics_plane: PhysicsPlaneConfig,
    /// World gravity acceleration `[gx, gy, gz]` in meters/second^2.
    #[serde(default = "default_gravity")]
    pub gravity: [f32; 3],
    /// Rational fixed simulation timestep (`num / den` seconds, defaults to `1 / 60`).
    #[serde(default)]
    pub fixed_dt: FixedDtConfig,
    /// Optional workspace-relative path to the entry `scene.json`.
    #[serde(default)]
    pub entry_scene: Option<String>,
    /// Input action binding configuration.
    #[serde(default)]
    pub input: ProjectInputConfig,
    /// Ordered Luau script module registration lists.
    #[serde(default)]
    pub scripts: ProjectScriptsConfig,
}

impl ProjectConfig {
    /// Parses, eagerly validates, and normalizes a `project.toml` document from a UTF-8 string.
    ///
    /// Rejects non-finite numbers (`NaN`, `+Inf`, `-Inf`) anywhere in the TOML document with
    /// [`SceneErrorCode::ErrNonFiniteNumber`], normalizes `-0.0 -> +0.0` in memory, and eagerly
    /// validates `fixed_dt`, [`WorldProfileConfig`], [`InputActionMap`], and all relative paths.
    pub fn from_toml_str(input: &str) -> SceneResult<Self> {
        let raw_value: toml::Value = toml::from_str(input)
            .map_err(|err| SceneError::new(SceneErrorCode::ErrTomlParse, "", err.to_string()))?;

        reject_non_finite_toml(&raw_value, "")?;

        let mut config: Self = raw_value.try_into().map_err(|err: toml::de::Error| {
            SceneError::new(SceneErrorCode::ErrTomlParse, "", err.to_string())
        })?;

        config.validate_and_normalize()?;
        Ok(config)
    }

    /// Reads, parses, eagerly validates, and normalizes a `project.toml` file from disk.
    pub fn from_file(path: &Path) -> SceneResult<Self> {
        let file_label = path.display().to_string();
        let content = std::fs::read_to_string(path).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to read project manifest: {err}"),
            )
            .with_file(file_label.clone())
        })?;
        Self::from_toml_str(&content).map_err(|err| err.with_file(file_label))
    }

    /// Validates all invariants on `self` and normalizes `-0.0` floats to `+0.0` in place.
    pub fn validate_and_normalize(&mut self) -> SceneResult<()> {
        if self.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported project.toml schema_version {} (expected {PROJECT_SCHEMA_VERSION})",
                    self.schema_version
                ),
            ));
        }

        if self.name.trim().is_empty() {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/name",
                "project name must not be empty or whitespace-only",
            ));
        }

        for (i, g) in self.gravity.iter_mut().enumerate() {
            if !g.is_finite() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrNonFiniteNumber,
                    join_json_pointer_index("/gravity", i),
                    "gravity component must be a finite number",
                ));
            }
            *g = canonicalize_zero_f32(*g);
        }

        let _ = self.to_fixed_tick()?;

        if let Some(entry_scene) = &self.entry_scene {
            let _ = validate_relative_path(entry_scene, "/entry_scene")?;
        }

        let mut seen_scripts = BTreeSet::new();
        for (i, script_path) in self.scripts.pre_physics.iter().enumerate() {
            let ptr = join_json_pointer_index("/scripts/pre_physics", i);
            let _ = validate_relative_path(script_path, &ptr)?;
            if !seen_scripts.insert(script_path.as_str()) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    ptr,
                    format!("duplicate script path '{script_path}' in project.toml"),
                ));
            }
        }
        for (i, script_path) in self.scripts.post_physics.iter().enumerate() {
            let ptr = join_json_pointer_index("/scripts/post_physics", i);
            let _ = validate_relative_path(script_path, &ptr)?;
            if !seen_scripts.insert(script_path.as_str()) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    ptr,
                    format!("duplicate script path '{script_path}' in project.toml"),
                ));
            }
        }

        let _ = self.to_world_profile_config()?;
        let _ = self.to_input_action_map()?;

        Ok(())
    }

    /// Converts [`Self::fixed_dt`] into a validated [`FixedTick`].
    pub fn to_fixed_tick(&self) -> SceneResult<FixedTick> {
        if self.fixed_dt.num == 0 {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/fixed_dt/num",
                "fixed_dt.num must be greater than 0",
            ));
        }
        if self.fixed_dt.den == 0 {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/fixed_dt/den",
                "fixed_dt.den must be greater than 0",
            ));
        }
        FixedTick::new(self.fixed_dt.num, self.fixed_dt.den).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/fixed_dt",
                err.to_string(),
            )
        })
    }

    /// Converts profile, physics plane, and gravity into a validated [`WorldProfileConfig`].
    pub fn to_world_profile_config(&self) -> SceneResult<WorldProfileConfig> {
        for (i, &g) in self.gravity.iter().enumerate() {
            if !g.is_finite() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrNonFiniteNumber,
                    join_json_pointer_index("/gravity", i),
                    "gravity component must be a finite number",
                ));
            }
        }
        let plane = self.physics_plane.to_physics_plane();
        let mut config = match self.profile {
            ProjectProfile::Pure2D => WorldProfileConfig::pure_2d(plane),
            ProjectProfile::Side25D => {
                if self.physics_plane != PhysicsPlaneConfig::XY {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidFieldValue,
                        "/physics_plane",
                        "Side25D only supports physics_plane = \"XY\" (got \"XZ\")",
                    )
                    .with_hint(
                        "Side25D only supports physics_plane = \"XY\"; use Pure2D or Hd2D for XZ",
                    ));
                }
                WorldProfileConfig::side_25d()
            }
            ProjectProfile::Hd2D => WorldProfileConfig::hd_2d(plane),
            ProjectProfile::Full3D => WorldProfileConfig {
                physics_plane: plane as u8,
                ..WorldProfileConfig::full_3d()
            },
        }
        .with_gravity(self.gravity);
        config.canonicalize();
        config.validate().map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/profile",
                err.to_string(),
            )
        })?;
        Ok(config)
    }

    /// Builds a deterministic [`InputActionMap`] from [`Self::input`], rejecting empty action
    /// names and physical key/button conflicts between distinct actions (including collisions
    /// against default UI bindings when `include_default_ui_bindings = true`).
    pub fn to_input_action_map(&self) -> SceneResult<InputActionMap> {
        let mut map = if self.input.include_default_ui_bindings {
            InputActionMap::default()
        } else {
            InputActionMap::new_empty()
        };

        let mut user_keys: BTreeSet<KeyCode> = BTreeSet::new();
        let mut user_gamepad: BTreeSet<GamepadButton> = BTreeSet::new();
        let mut user_pointer: BTreeSet<PointerButton> = BTreeSet::new();

        for (action_name, spec) in &self.input.actions {
            let action_ptr = join_json_pointer("/input/actions", action_name);
            if action_name.trim().is_empty() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    action_ptr,
                    "input action name must not be empty or whitespace-only",
                ));
            }

            let keys_ptr = join_json_pointer(&action_ptr, "keys");
            for (idx, &key) in spec.keys.iter().enumerate() {
                if let Some(prev) = map.key_action(key) {
                    if prev != action_name.as_str() {
                        let is_default_conflict = !user_keys.contains(&key);
                        let hint = if is_default_conflict {
                            "assign a different key or set include_default_ui_bindings = false to disable default UI bindings"
                        } else {
                            "assign each physical key to at most one action"
                        };
                        return Err(SceneError::new(
                            SceneErrorCode::ErrInputBindingConflict,
                            join_json_pointer_index(&keys_ptr, idx),
                            format!("key {key:?} is bound to both '{prev}' and '{action_name}'"),
                        )
                        .with_hint(hint));
                    }
                }
                user_keys.insert(key);
                map.bind_key(key, action_name.as_str());
            }

            let gamepad_ptr = join_json_pointer(&action_ptr, "gamepad");
            for (idx, &button) in spec.gamepad.iter().enumerate() {
                if let Some(prev) = map.gamepad_action(button) {
                    if prev != action_name.as_str() {
                        let is_default_conflict = !user_gamepad.contains(&button);
                        let hint = if is_default_conflict {
                            "assign a different gamepad button or set include_default_ui_bindings = false to disable default UI bindings"
                        } else {
                            "assign each physical gamepad button to at most one action"
                        };
                        return Err(SceneError::new(
                            SceneErrorCode::ErrInputBindingConflict,
                            join_json_pointer_index(&gamepad_ptr, idx),
                            format!(
                                "gamepad button {button:?} is bound to both '{prev}' and '{action_name}'"
                            ),
                        )
                        .with_hint(hint));
                    }
                }
                user_gamepad.insert(button);
                map.bind_gamepad(button, action_name.as_str());
            }

            let pointer_ptr = join_json_pointer(&action_ptr, "pointer");
            for (idx, &button) in spec.pointer.iter().enumerate() {
                if let Some(prev) = map.pointer_action(button) {
                    if prev != action_name.as_str() {
                        let is_default_conflict = !user_pointer.contains(&button);
                        let hint = if is_default_conflict {
                            "assign a different pointer button or set include_default_ui_bindings = false to disable default UI bindings"
                        } else {
                            "assign each physical pointer button to at most one action"
                        };
                        return Err(SceneError::new(
                            SceneErrorCode::ErrInputBindingConflict,
                            join_json_pointer_index(&pointer_ptr, idx),
                            format!(
                                "pointer button {button:?} is bound to both '{prev}' and '{action_name}'"
                            ),
                        )
                        .with_hint(hint));
                    }
                }
                user_pointer.insert(button);
                map.bind_pointer(button, action_name.as_str());
            }
        }

        Ok(map)
    }

    /// Serializes `self` into deterministic canonical TOML with `-0.0` normalized to `+0.0` and
    /// canonically ordered keys and input bindings.
    pub fn to_canonical_toml(&self) -> SceneResult<String> {
        let mut canonical = self.clone();
        canonical.validate_and_normalize()?;

        for spec in canonical.input.actions.values_mut() {
            spec.keys.sort();
            spec.keys.dedup();
            spec.gamepad.sort();
            spec.gamepad.dedup();
            spec.pointer.sort();
            spec.pointer.dedup();
        }

        toml::to_string_pretty(&canonical)
            .map_err(|err| SceneError::new(SceneErrorCode::ErrTomlParse, "", err.to_string()))
    }
}

fn reject_non_finite_toml(value: &toml::Value, path: &str) -> SceneResult<()> {
    match value {
        toml::Value::Float(f) => {
            if !f.is_finite() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrNonFiniteNumber,
                    path,
                    format!("non-finite float '{f}' is forbidden in project.toml"),
                ));
            }
        }
        toml::Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                let item_path = join_json_pointer_index(path, i);
                reject_non_finite_toml(item, &item_path)?;
            }
        }
        toml::Value::Table(table) => {
            for (key, val) in table {
                let key_path = join_json_pointer(path, key);
                reject_non_finite_toml(val, &key_path)?;
            }
        }
        toml::Value::String(_)
        | toml::Value::Integer(_)
        | toml::Value::Boolean(_)
        | toml::Value::Datetime(_) => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_all_four_profiles_and_converts_runtime_configs() {
        let cases = [
            ("Pure2D", "XY", WorldProfile::Pure2D, PhysicsPlane::XY),
            ("Side25D", "XY", WorldProfile::Side25D, PhysicsPlane::XY),
            ("Hd2D", "XZ", WorldProfile::Hd2D, PhysicsPlane::XZ),
            ("Full3D", "XY", WorldProfile::Full3D, PhysicsPlane::XY),
        ];

        for (profile_str, plane_str, expected_profile, expected_plane) in cases {
            let toml = format!(
                r#"
schema_version = 1
name = "demo_{profile_str}"
profile = "{profile_str}"
physics_plane = "{plane_str}"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/main/scene.json"

[fixed_dt]
num = 1
den = 120

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space", "key_w"]
gamepad = ["west"]

[input.actions.fire]
pointer = [{{ aux = 1 }}]

[scripts]
pre_physics = ["scripts/movement.luau"]
post_physics = ["scripts/scoring.luau"]
"#
            );

            let cfg = ProjectConfig::from_toml_str(&toml).unwrap();
            assert_eq!(cfg.to_fixed_tick().unwrap(), FixedTick::HZ_120);

            let world_cfg = cfg.to_world_profile_config().unwrap();
            assert_eq!(world_cfg.world_profile().unwrap(), expected_profile);
            assert_eq!(world_cfg.plane().unwrap(), expected_plane);
            assert_eq!(world_cfg.gravity, [0.0, -9.81, 0.0]);

            let input_map = cfg.to_input_action_map().unwrap();
            assert_eq!(input_map.key_action(KeyCode::Space), Some("jump"));
            assert_eq!(input_map.key_action(KeyCode::KeyW), Some("jump"));
            assert_eq!(input_map.gamepad_action(GamepadButton::West), Some("jump"));
            assert_eq!(
                input_map.pointer_action(PointerButton::Aux(1)),
                Some("fire")
            );
            // Default UI bindings remain active alongside custom user bindings.
            assert_eq!(
                input_map.key_action(KeyCode::Enter),
                Some(tethys_sim::ACTION_UI_CONFIRM)
            );
            assert_eq!(
                input_map.gamepad_action(GamepadButton::South),
                Some(tethys_sim::ACTION_UI_CONFIRM)
            );
            assert_eq!(
                input_map.pointer_action(PointerButton::Primary),
                Some(tethys_sim::ACTION_POINTER_PRIMARY)
            );
        }
    }

    #[test]
    fn canonical_toml_normalizes_negative_zero_and_sorts_bindings() {
        let toml = r#"
name = "neg_zero_test"
profile = "Pure2D"
gravity = [-0.0, -9.81, -0.0]

[input.actions.move]
keys = ["key_d", "key_a", "key_d"]
"#;
        let cfg = ProjectConfig::from_toml_str(toml).unwrap();
        // Normalized in memory immediately on load.
        assert_eq!(cfg.gravity[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(cfg.gravity[2].to_bits(), 0.0_f32.to_bits());

        let canonical = cfg.to_canonical_toml().unwrap();
        assert!(
            !canonical.contains("-0.0"),
            "canonical TOML must never emit -0.0:\n{canonical}"
        );

        let reparsed = ProjectConfig::from_toml_str(&canonical).unwrap();
        assert_eq!(
            reparsed.input.actions["move"].keys,
            vec![KeyCode::KeyA, KeyCode::KeyD]
        );
        assert_eq!(reparsed.to_canonical_toml().unwrap(), canonical);
    }

    #[test]
    fn rejects_non_finite_gravity_values_with_exact_json_path() {
        for (bad_lit, expected_path) in [
            ("[nan, -9.81, 0.0]", "/gravity/0"),
            ("[0.0, inf, 0.0]", "/gravity/1"),
            ("[0.0, +inf, 0.0]", "/gravity/1"),
            ("[0.0, -9.81, -inf]", "/gravity/2"),
        ] {
            let toml = format!(
                r#"
name = "bad_float"
profile = "Full3D"
gravity = {bad_lit}
"#
            );
            let err = ProjectConfig::from_toml_str(&toml).unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrNonFiniteNumber);
            assert_eq!(err.json_path, expected_path);
        }
    }

    #[test]
    fn rejects_zero_fixed_dt_numerator_or_denominator() {
        let bad_num = r#"
name = "bad_dt"
profile = "Full3D"
[fixed_dt]
num = 0
den = 60
"#;
        let err = ProjectConfig::from_toml_str(bad_num).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/fixed_dt/num");

        let bad_den = r#"
name = "bad_dt"
profile = "Full3D"
[fixed_dt]
num = 1
den = 0
"#;
        let err = ProjectConfig::from_toml_str(bad_den).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/fixed_dt/den");
    }

    #[test]
    fn rejects_conflicting_physical_input_bindings() {
        let key_conflict = r#"
name = "conflict"
profile = "Pure2D"

[input.actions.alpha]
keys = ["space"]

[input.actions.beta]
keys = ["key_a", "space"]
"#;
        let err = ProjectConfig::from_toml_str(key_conflict).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
        assert_eq!(err.json_path, "/input/actions/beta/keys/1");

        let gamepad_conflict = r#"
name = "conflict_gp"
profile = "Pure2D"

[input]
include_default_ui_bindings = false

[input.actions.attack]
gamepad = ["south"]

[input.actions.jump]
gamepad = ["south"]
"#;
        let err = ProjectConfig::from_toml_str(gamepad_conflict).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
        assert_eq!(err.json_path, "/input/actions/jump/gamepad/0");

        let pointer_conflict = r#"
name = "conflict_ptr"
profile = "Pure2D"

[input]
include_default_ui_bindings = false

[input.actions.aim]
pointer = ["secondary"]

[input.actions.cancel]
pointer = ["secondary"]
"#;
        let err = ProjectConfig::from_toml_str(pointer_conflict).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
        assert_eq!(err.json_path, "/input/actions/cancel/pointer/0");
    }

    #[test]
    fn rejects_side25d_with_xz_physics_plane() {
        let bad = r#"
name = "side_scroller_xz"
profile = "Side25D"
physics_plane = "XZ"
"#;
        let err = ProjectConfig::from_toml_str(bad).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/physics_plane");
        assert!(
            err.message.contains("XY"),
            "unexpected error message: {}",
            err.message
        );

        // Pure2D and Hd2D continue supporting XZ.
        for profile in ["Pure2D", "Hd2D"] {
            let ok = format!(
                r#"
name = "ok_{profile}"
profile = "{profile}"
physics_plane = "XZ"
"#
            );
            let cfg = ProjectConfig::from_toml_str(&ok).unwrap();
            assert_eq!(
                cfg.to_world_profile_config().unwrap().plane().unwrap(),
                PhysicsPlane::XZ
            );
        }
    }

    #[test]
    fn rejects_conflicts_against_default_ui_input_bindings() {
        let key_default_conflict = r#"
name = "default_key_conflict"
profile = "Pure2D"

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["enter"]
"#;
        let err = ProjectConfig::from_toml_str(key_default_conflict).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
        assert_eq!(err.json_path, "/input/actions/jump/keys/0");
        assert!(
            err.hint
                .as_deref()
                .is_some_and(|h| h.contains("include_default_ui_bindings = false")),
            "expected hint mentioning include_default_ui_bindings = false, got {:?}",
            err.hint
        );

        let key_disabled_defaults = r#"
name = "default_key_disabled"
profile = "Pure2D"

[input]
include_default_ui_bindings = false

[input.actions.jump]
keys = ["enter"]
"#;
        let cfg = ProjectConfig::from_toml_str(key_disabled_defaults).unwrap();
        let map = cfg.to_input_action_map().unwrap();
        assert_eq!(map.key_action(KeyCode::Enter), Some("jump"));

        // Gamepad and pointer defaults also reject conflicting user bindings.
        let gp_default_conflict = r#"
name = "default_gp_conflict"
profile = "Pure2D"

[input.actions.jump]
gamepad = ["south"]
"#;
        let err = ProjectConfig::from_toml_str(gp_default_conflict).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
        assert_eq!(err.json_path, "/input/actions/jump/gamepad/0");
        assert!(
            err.hint
                .as_deref()
                .is_some_and(|h| h.contains("include_default_ui_bindings = false"))
        );

        let ptr_default_conflict = r#"
name = "default_ptr_conflict"
profile = "Pure2D"

[input.actions.fire]
pointer = ["primary"]
"#;
        let err = ProjectConfig::from_toml_str(ptr_default_conflict).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
        assert_eq!(err.json_path, "/input/actions/fire/pointer/0");
        assert!(
            err.hint
                .as_deref()
                .is_some_and(|h| h.contains("include_default_ui_bindings = false"))
        );

        // Re-binding the exact same default action name is idempotent and allowed.
        let idempotent = r#"
name = "idempotent_default"
profile = "Pure2D"

[input]
include_default_ui_bindings = true

[input.actions.ui_confirm]
keys = ["enter"]
"#;
        let cfg = ProjectConfig::from_toml_str(idempotent).unwrap();
        let map = cfg.to_input_action_map().unwrap();
        assert_eq!(
            map.key_action(KeyCode::Enter),
            Some(tethys_sim::ACTION_UI_CONFIRM)
        );
    }

    #[test]
    fn rejects_unsupported_schema_version_empty_name_and_unsafe_paths() {
        let bad_ver = r#"
schema_version = 2
name = "v2"
profile = "Full3D"
"#;
        let err = ProjectConfig::from_toml_str(bad_ver).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnsupportedSchemaVersion);
        assert_eq!(err.json_path, "/schema_version");

        let empty_name = r#"
name = "   "
profile = "Full3D"
"#;
        let err = ProjectConfig::from_toml_str(empty_name).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/name");

        let bad_entry = r#"
name = "ok"
profile = "Full3D"
entry_scene = "../outside/scene.json"
"#;
        let err = ProjectConfig::from_toml_str(bad_entry).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidPath);
        assert_eq!(err.json_path, "/entry_scene");

        let dup_script = r#"
name = "ok"
profile = "Full3D"
[scripts]
pre_physics = ["scripts/a.luau"]
post_physics = ["scripts/a.luau"]
"#;
        let err = ProjectConfig::from_toml_str(dup_script).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/scripts/post_physics/0");
    }
}
