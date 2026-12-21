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

/// Maximum permitted byte length of a workspace-relative asset path.
pub const MAX_ASSET_PATH_LEN: usize = 512;

/// Deterministic component-name -> field-name -> JSON-value map used by entities and prefabs.
pub type ComponentMap = BTreeMap<String, BTreeMap<String, serde_json::Value>>;

/// Normalizes (`\` -> `/`, strips repeated leading `./`) and validates a file-backed relative
/// asset path (`mesh`, `collider_mesh`, `sound`, `sprite`, `flipbook`, and path-like material
/// values).
///
/// Rejects empty strings, leading/trailing `/`, `:`, `.` or `..` segments, `//` empty segments,
/// and NUL or ASCII control characters with [`SceneErrorCode::ErrInvalidPath`] at `json_path`.
pub fn validate_asset_path(raw: &str, json_path: &str) -> SceneResult<String> {
    if raw.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            "asset path must not be empty",
        ));
    }
    if raw.len() > MAX_ASSET_PATH_LEN {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!(
                "asset path length ({}) exceeds maximum ({MAX_ASSET_PATH_LEN})",
                raw.len()
            ),
        ));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("asset path '{raw}' contains forbidden NUL or control characters"),
        ));
    }
    if raw.contains(':') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("asset path '{raw}' must not contain ':'"),
        ));
    }

    let slash_norm = if raw.contains('\\') {
        raw.replace('\\', "/")
    } else {
        raw.to_owned()
    };

    if slash_norm.starts_with('/') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("asset path '{raw}' must be relative (leading '/' is forbidden)"),
        ));
    }
    if slash_norm.ends_with('/') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("asset path '{raw}' must not end with '/'"),
        ));
    }
    if slash_norm.contains("//") {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("asset path '{raw}' contains empty '//' segment"),
        ));
    }

    let mut stripped = slash_norm.as_str();
    while let Some(rest) = stripped.strip_prefix("./") {
        stripped = rest;
    }

    if stripped.is_empty() || stripped.starts_with('/') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("asset path '{raw}' resolves to empty relative path"),
        ));
    }

    for segment in stripped.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidPath,
                json_path,
                format!("asset path '{raw}' contains forbidden segment '{segment}'"),
            ));
        }
    }

    Ok(stripped.to_owned())
}

/// Validates a non-file asset symbol/slot identifier (`bone_socket`, `anim_clip`, material slot
/// keys, and plain material slot names).
///
/// Enforces bounded non-empty UTF-8 (`1..=128` bytes) free of NUL and control characters while
/// explicitly **allowing** `:` and `|` for glTF rig/bone/socket/clip names (e.g.
/// `mixamorig:RightHand` or `arm|wrist`).
pub fn validate_asset_symbol_id(raw: &str, json_path: &str) -> SceneResult<()> {
    if raw.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            "asset symbol identifier must not be empty",
        ));
    }
    if raw.len() > MAX_SEMANTIC_ID_LEN {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!(
                "asset symbol identifier length ({} bytes) exceeds maximum ({MAX_SEMANTIC_ID_LEN} bytes)",
                raw.len()
            ),
        ));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) || raw.chars().any(char::is_control) {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            "asset symbol identifier contains forbidden NUL or control characters",
        ));
    }
    Ok(())
}

/// Returns `true` if a material binding value looks like a file path (contains `/`, `\`, or
/// starts with `./` or `../`) and must therefore undergo [`validate_asset_path`] rather than
/// [`validate_asset_symbol_id`].
///
/// Material symbol names containing `.` and `:` (e.g. Blender/glTF names like `"Body:Skin.001"` or
/// `"Material.001"`) are NOT treated as file paths.
#[inline]
pub fn looks_like_material_path(value: &str) -> bool {
    value.contains('/')
        || value.contains('\\')
        || value.starts_with("./")
        || value.starts_with("../")
}

/// Validates and normalizes a material value according to Rev 1 scoped validation rules:
/// path-like values (containing `/`, `\`, or starting with `./` / `../`) run [`validate_asset_path`];
/// plain slot/material names (including Blender/glTF names like `"Body:Skin.001"`) run
/// [`validate_asset_symbol_id`].
pub fn validate_and_normalize_material_value(raw: &str, json_path: &str) -> SceneResult<String> {
    if looks_like_material_path(raw) {
        validate_asset_path(raw, json_path)
    } else {
        validate_asset_symbol_id(raw, json_path)?;
        Ok(raw.to_owned())
    }
}

/// Validates an optional [`EntityAssetBindings::shading`] mode (`"pbr"` or `"toon"`).
pub fn validate_asset_shading(raw: &str, json_path: &str) -> SceneResult<()> {
    match raw {
        "pbr" | "toon" => Ok(()),
        _ => Err(SceneError::new(
            SceneErrorCode::ErrInvalidFieldValue,
            json_path,
            format!("invalid asset shading mode '{raw}': expected 'pbr' or 'toon'"),
        )),
    }
}

/// Validates a workspace-relative Slang shader asset path (e.g. `"shaders/toon_water.slang"`).
///
/// Enforces [`validate_relative_path`] safety rules (rejecting `..`, `.`, leading `/`, `\`, `:`,
/// NUL/control bytes) plus [`MAX_ASSET_PATH_LEN`], a required `"shaders/"` prefix, a required
/// `".slang"` suffix, and a non-empty filename stem before `".slang"`.
pub fn validate_shader_path(raw: &str, json_path: &str) -> SceneResult<String> {
    if raw.len() > MAX_ASSET_PATH_LEN {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!(
                "shader path length ({}) exceeds maximum ({MAX_ASSET_PATH_LEN})",
                raw.len()
            ),
        ));
    }
    let normalized = validate_relative_path(raw, json_path)?;
    if !normalized.starts_with("shaders/") {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("shader path '{raw}' must start with 'shaders/'"),
        )
        .with_hint("place Slang shader modules under 'shaders/<name>.slang'"));
    }
    if !normalized.ends_with(".slang") {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("shader path '{raw}' must end with '.slang'"),
        )
        .with_hint("use a Slang shader file ending in '.slang'"));
    }
    let file_name = normalized.rsplit('/').next().unwrap_or("");
    let stem = file_name.strip_suffix(".slang").unwrap_or("");
    if stem.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("shader path '{raw}' must have a non-empty filename stem before '.slang'"),
        )
        .with_hint("use a non-empty shader module name such as 'shaders/toon_water.slang'"));
    }
    Ok(normalized)
}

/// Valid scalar field names permitted in [`EntityAssetBindings::cleared`] tombstones.
const CLEARABLE_ASSET_FIELDS: &[&str] = &[
    "mesh",
    "shading",
    "shader",
    "anim_clip",
    "bone_socket",
    "sound",
    "sprite",
    "flipbook",
    "collider_mesh",
    "use_mesh_collider",
    "collider_flags",
    "collision_groups",
    "collision_mask",
];

/// Validates a single tombstone entry inside [`EntityAssetBindings::cleared`].
///
/// Accepts either one of the clearable scalar asset binding field names (e.g. `"mesh"`, `"sound"`,
/// `"use_mesh_collider"`) or a material-slot tombstone `"materials:<slot>"` where `<slot>` passes
/// [`validate_asset_symbol_id`].
pub fn validate_asset_cleared_entry(entry: &str, json_path: &str) -> SceneResult<()> {
    if CLEARABLE_ASSET_FIELDS.contains(&entry) {
        return Ok(());
    }
    if let Some(slot) = entry.strip_prefix("materials:") {
        return validate_asset_symbol_id(slot, json_path);
    }
    Err(SceneError::new(
        SceneErrorCode::ErrInvalidFieldValue,
        json_path,
        format!(
            "invalid asset binding tombstone '{entry}': expected a clearable field name or 'materials:<slot>'"
        ),
    ))
}

/// Declarative visual, skeletal, audio, sprite, and mesh-collider asset bindings attached to an
/// [`EntitySpec`], [`PrefabDocument`], or [`ResolvedEntity`].
///
/// Serializes **only** the canonical `materials` map (`BTreeMap<String, String>`), while accepting
/// singular `"material": "<val>"` on JSON input (normalizing into `materials["*"] = val` and
/// rejecting conflicting simultaneous `"material"` + `"materials[\"*\"]"`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EntityAssetBindings {
    /// Optional 3D mesh asset path (e.g. `"characters/knight.glb"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<String>,
    /// Canonical material slot overrides (`slot_name` or `"*"` -> material name or asset path).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub materials: BTreeMap<String, String>,
    /// Optional surface shading model override (`"pbr"` or `"toon"`; `None` defaults to `"pbr"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shading: Option<String>,
    /// Optional workspace-relative Slang shader path (e.g. `"shaders/toon_water.slang"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader: Option<String>,
    /// Optional initial or active 3D animation clip identifier (allows `:` / `|`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_clip: Option<String>,
    /// Optional parent bone or socket attachment identifier on this entity's parent rig (allows `:` / `|`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bone_socket: Option<String>,
    /// Optional spatial or event sound asset path (e.g. `"audio/torch_loop.ogg"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound: Option<String>,
    /// Optional 2D / HD-2D sprite or texture asset path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite: Option<String>,
    /// Optional 2D / HD-2D Aseprite flipbook asset path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flipbook: Option<String>,
    /// Optional explicit mesh asset path supplying a cooked `.tcol` collider (defaults to `mesh`
    /// when `use_mesh_collider` is `true` and `collider_mesh` is `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider_mesh: Option<String>,
    /// Optional tri-state flag enabling or disabling cooked `.tcol` mesh collider hydration
    /// (`Some(true)` enables, `Some(false)` explicitly disables even when a parent prefab set
    /// `Some(true)`, `None` inherits from parent or defaults to `false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_mesh_collider: Option<bool>,
    /// Optional cooked collider flags bitmask (`STATIC`, `SENSOR`, `ONE_WAY`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider_flags: Option<u8>,
    /// Optional Rapier collision membership bitmask for cooked mesh colliders.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collision_groups: Option<u32>,
    /// Optional Rapier collision interaction filter mask for cooked mesh colliders.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collision_mask: Option<u32>,
    /// Explicit inheritance tombstones suppressing inherited prefab fields (e.g. `"mesh"`,
    /// `"sound"`, `"use_mesh_collider"`) or material slots (e.g. `"materials:*"`,
    /// `"materials:armor_steel"`). Always empty on fully resolved bindings.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub cleared: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEntityAssetBindingsWire {
    #[serde(default)]
    mesh: Option<String>,
    #[serde(default)]
    material: Option<String>,
    #[serde(default)]
    materials: BTreeMap<String, String>,
    #[serde(default)]
    shading: Option<String>,
    #[serde(default)]
    shader: Option<String>,
    #[serde(default)]
    anim_clip: Option<String>,
    #[serde(default)]
    bone_socket: Option<String>,
    #[serde(default)]
    sound: Option<String>,
    #[serde(default)]
    sprite: Option<String>,
    #[serde(default)]
    flipbook: Option<String>,
    #[serde(default)]
    collider_mesh: Option<String>,
    #[serde(default)]
    use_mesh_collider: Option<bool>,
    #[serde(default)]
    collider_flags: Option<u8>,
    #[serde(default)]
    collision_groups: Option<u32>,
    #[serde(default)]
    collision_mask: Option<u32>,
    #[serde(default)]
    cleared: BTreeSet<String>,
}

impl<'de> Deserialize<'de> for EntityAssetBindings {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let mut raw = RawEntityAssetBindingsWire::deserialize(deserializer)?;
        if let Some(singular) = raw.material {
            if let Some(existing_star) = raw.materials.get("*")
                && existing_star != &singular
            {
                return Err(serde::de::Error::custom(format!(
                    "conflicting singular 'material' ('{singular}') and 'materials[\"*\"]' ('{existing_star}')"
                )));
            }
            raw.materials.insert("*".to_owned(), singular);
        }
        Ok(Self {
            mesh: raw.mesh,
            materials: raw.materials,
            shading: raw.shading,
            shader: raw.shader,
            anim_clip: raw.anim_clip,
            bone_socket: raw.bone_socket,
            sound: raw.sound,
            sprite: raw.sprite,
            flipbook: raw.flipbook,
            collider_mesh: raw.collider_mesh,
            use_mesh_collider: raw.use_mesh_collider,
            collider_flags: raw.collider_flags,
            collision_groups: raw.collision_groups,
            collision_mask: raw.collision_mask,
            cleared: raw.cleared,
        })
    }
}

impl EntityAssetBindings {
    /// Returns `true` if cooked mesh collider hydration is explicitly enabled (`Some(true)`).
    #[inline]
    pub const fn uses_mesh_collider(&self) -> bool {
        matches!(self.use_mesh_collider, Some(true))
    }

    /// Returns `true` if no asset bindings, collider overrides, or inheritance tombstones are set.
    pub fn is_empty(&self) -> bool {
        self.mesh.is_none()
            && self.materials.is_empty()
            && self.shading.is_none()
            && self.shader.is_none()
            && self.anim_clip.is_none()
            && self.bone_socket.is_none()
            && self.sound.is_none()
            && self.sprite.is_none()
            && self.flipbook.is_none()
            && self.collider_mesh.is_none()
            && self.use_mesh_collider.is_none()
            && self.collider_flags.is_none()
            && self.collision_groups.is_none()
            && self.collision_mask.is_none()
            && self.cleared.is_empty()
    }

    fn has_field_or_slot_set(&self, entry: &str) -> bool {
        match entry {
            "mesh" => self.mesh.is_some(),
            "shading" => self.shading.is_some(),
            "shader" => self.shader.is_some(),
            "anim_clip" => self.anim_clip.is_some(),
            "bone_socket" => self.bone_socket.is_some(),
            "sound" => self.sound.is_some(),
            "sprite" => self.sprite.is_some(),
            "flipbook" => self.flipbook.is_some(),
            "collider_mesh" => self.collider_mesh.is_some(),
            "use_mesh_collider" => self.use_mesh_collider.is_some(),
            "collider_flags" => self.collider_flags.is_some(),
            "collision_groups" => self.collision_groups.is_some(),
            "collision_mask" => self.collision_mask.is_some(),
            other => other
                .strip_prefix("materials:")
                .is_some_and(|slot| self.materials.contains_key(slot)),
        }
    }

    /// Validates all fields using Rev 1 scoped path vs. symbol rules without mutating `self`.
    pub fn validate(&self, base_path: &str) -> SceneResult<()> {
        let _ = self.validate_and_canonicalize(base_path)?;
        Ok(())
    }

    /// Validates all fields using Rev 1 scoped rules and returns a path-normalized copy (`\` -> `/`,
    /// leading `./` stripped on file-backed fields).
    pub fn validate_and_canonicalize(&self, base_path: &str) -> SceneResult<Self> {
        let mesh = match &self.mesh {
            Some(p) => Some(validate_asset_path(
                p,
                &join_json_pointer(base_path, "mesh"),
            )?),
            None => None,
        };

        let mats_base = join_json_pointer(base_path, "materials");
        let mut materials = BTreeMap::new();
        for (slot, val) in &self.materials {
            let slot_ptr = join_json_pointer(&mats_base, slot);
            validate_asset_symbol_id(slot, &slot_ptr)?;
            let norm_val = validate_and_normalize_material_value(val, &slot_ptr)?;
            materials.insert(slot.clone(), norm_val);
        }

        if let Some(shading) = &self.shading {
            validate_asset_shading(shading, &join_json_pointer(base_path, "shading"))?;
        }
        let shader = match &self.shader {
            Some(p) => Some(validate_shader_path(
                p,
                &join_json_pointer(base_path, "shader"),
            )?),
            None => None,
        };
        if let Some(clip) = &self.anim_clip {
            validate_asset_symbol_id(clip, &join_json_pointer(base_path, "anim_clip"))?;
        }
        if let Some(sock) = &self.bone_socket {
            validate_asset_symbol_id(sock, &join_json_pointer(base_path, "bone_socket"))?;
        }

        let sound = match &self.sound {
            Some(p) => Some(validate_asset_path(
                p,
                &join_json_pointer(base_path, "sound"),
            )?),
            None => None,
        };
        let sprite = match &self.sprite {
            Some(p) => Some(validate_asset_path(
                p,
                &join_json_pointer(base_path, "sprite"),
            )?),
            None => None,
        };
        let flipbook = match &self.flipbook {
            Some(p) => Some(validate_asset_path(
                p,
                &join_json_pointer(base_path, "flipbook"),
            )?),
            None => None,
        };
        let collider_mesh = match &self.collider_mesh {
            Some(p) => Some(validate_asset_path(
                p,
                &join_json_pointer(base_path, "collider_mesh"),
            )?),
            None => None,
        };

        let cleared_base = join_json_pointer(base_path, "cleared");
        for (idx, entry) in self.cleared.iter().enumerate() {
            let entry_ptr = join_json_pointer_index(&cleared_base, idx);
            validate_asset_cleared_entry(entry, &entry_ptr)?;
            if self.has_field_or_slot_set(entry) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    entry_ptr,
                    format!("asset binding '{entry}' cannot be both set and listed in 'cleared'"),
                ));
            }
        }

        Ok(Self {
            mesh,
            materials,
            shading: self.shading.clone(),
            shader,
            anim_clip: self.anim_clip.clone(),
            bone_socket: self.bone_socket.clone(),
            sound,
            sprite,
            flipbook,
            collider_mesh,
            use_mesh_collider: self.use_mesh_collider,
            collider_flags: self.collider_flags,
            collision_groups: self.collision_groups,
            collision_mask: self.collision_mask,
            cleared: self.cleared.clone(),
        })
    }

    /// Resolves inherited asset bindings by layering `child` overrides and `cleared` tombstones on
    /// top of resolved `parent` bindings.
    ///
    /// - Explicit values in `child` override `parent` (including `use_mesh_collider: Some(false)`
    ///   overriding parent's `Some(true)`).
    /// - Field names or `"materials:<slot>"` entries in `child.cleared` suppress inheritance of
    ///   that field or material slot from `parent`.
    /// - The returned resolved bindings always have an empty `cleared` set.
    pub fn inherit_from(parent: &Self, child: &Self) -> Self {
        let mut materials = parent.materials.clone();
        for entry in &child.cleared {
            if let Some(slot) = entry.strip_prefix("materials:") {
                materials.remove(slot);
            }
        }
        for (k, v) in &child.materials {
            materials.insert(k.clone(), v.clone());
        }

        let resolve_opt = |field: &str, c: &Option<String>, p: &Option<String>| -> Option<String> {
            if c.is_some() {
                c.clone()
            } else if child.cleared.contains(field) {
                None
            } else {
                p.clone()
            }
        };
        let resolve_copy = |field: &str, c: Option<u8>, p: Option<u8>| -> Option<u8> {
            if c.is_some() {
                c
            } else if child.cleared.contains(field) {
                None
            } else {
                p
            }
        };
        let resolve_u32 = |field: &str, c: Option<u32>, p: Option<u32>| -> Option<u32> {
            if c.is_some() {
                c
            } else if child.cleared.contains(field) {
                None
            } else {
                p
            }
        };
        let use_mesh_collider = if child.use_mesh_collider.is_some() {
            child.use_mesh_collider
        } else if child.cleared.contains("use_mesh_collider") {
            None
        } else {
            parent.use_mesh_collider
        };

        Self {
            mesh: resolve_opt("mesh", &child.mesh, &parent.mesh),
            materials,
            shading: resolve_opt("shading", &child.shading, &parent.shading),
            shader: resolve_opt("shader", &child.shader, &parent.shader),
            anim_clip: resolve_opt("anim_clip", &child.anim_clip, &parent.anim_clip),
            bone_socket: resolve_opt("bone_socket", &child.bone_socket, &parent.bone_socket),
            sound: resolve_opt("sound", &child.sound, &parent.sound),
            sprite: resolve_opt("sprite", &child.sprite, &parent.sprite),
            flipbook: resolve_opt("flipbook", &child.flipbook, &parent.flipbook),
            collider_mesh: resolve_opt(
                "collider_mesh",
                &child.collider_mesh,
                &parent.collider_mesh,
            ),
            use_mesh_collider,
            collider_flags: resolve_copy(
                "collider_flags",
                child.collider_flags,
                parent.collider_flags,
            ),
            collision_groups: resolve_u32(
                "collision_groups",
                child.collision_groups,
                parent.collision_groups,
            ),
            collision_mask: resolve_u32(
                "collision_mask",
                child.collision_mask,
                parent.collision_mask,
            ),
            cleared: BTreeSet::new(),
        }
    }

    /// Computes the minimal differential override representation of resolved `self` relative to an
    /// optional `parent` prefab's resolved [`EntityAssetBindings`], emitting `cleared` tombstones
    /// for any inherited field or material slot absent from `self`.
    pub fn minimize_against_parent(&self, parent: Option<&Self>) -> Self {
        let Some(p) = parent else {
            let mut standalone = self.clone();
            standalone.cleared.clear();
            return standalone;
        };
        let mut cleared = BTreeSet::new();
        let mut materials = BTreeMap::new();
        for (k, v) in &self.materials {
            if p.materials.get(k) != Some(v) {
                materials.insert(k.clone(), v.clone());
            }
        }
        for k in p.materials.keys() {
            if !self.materials.contains_key(k) {
                cleared.insert(format!("materials:{k}"));
            }
        }

        let mut min_opt_str =
            |field: &str, cur: &Option<String>, par: &Option<String>| -> Option<String> {
                if cur == par {
                    None
                } else if cur.is_some() {
                    cur.clone()
                } else {
                    cleared.insert(field.to_owned());
                    None
                }
            };

        let mesh = min_opt_str("mesh", &self.mesh, &p.mesh);
        let shading = min_opt_str("shading", &self.shading, &p.shading);
        let shader = min_opt_str("shader", &self.shader, &p.shader);
        let anim_clip = min_opt_str("anim_clip", &self.anim_clip, &p.anim_clip);
        let bone_socket = min_opt_str("bone_socket", &self.bone_socket, &p.bone_socket);
        let sound = min_opt_str("sound", &self.sound, &p.sound);
        let sprite = min_opt_str("sprite", &self.sprite, &p.sprite);
        let flipbook = min_opt_str("flipbook", &self.flipbook, &p.flipbook);
        let collider_mesh = min_opt_str("collider_mesh", &self.collider_mesh, &p.collider_mesh);

        let use_mesh_collider = if self.use_mesh_collider == p.use_mesh_collider {
            None
        } else if self.use_mesh_collider.is_some() {
            self.use_mesh_collider
        } else {
            cleared.insert("use_mesh_collider".to_owned());
            None
        };
        let collider_flags = if self.collider_flags == p.collider_flags {
            None
        } else if self.collider_flags.is_some() {
            self.collider_flags
        } else {
            cleared.insert("collider_flags".to_owned());
            None
        };
        let collision_groups = if self.collision_groups == p.collision_groups {
            None
        } else if self.collision_groups.is_some() {
            self.collision_groups
        } else {
            cleared.insert("collision_groups".to_owned());
            None
        };
        let collision_mask = if self.collision_mask == p.collision_mask {
            None
        } else if self.collision_mask.is_some() {
            self.collision_mask
        } else {
            cleared.insert("collision_mask".to_owned());
            None
        };

        Self {
            mesh,
            materials,
            shading,
            shader,
            anim_clip,
            bone_socket,
            sound,
            sprite,
            flipbook,
            collider_mesh,
            use_mesh_collider,
            collider_flags,
            collision_groups,
            collision_mask,
            cleared,
        }
    }
}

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
    /// Optional visual, skeletal, audio, sprite, and cooked collider asset bindings.
    #[serde(default, skip_serializing_if = "EntityAssetBindings::is_empty")]
    pub assets: EntityAssetBindings,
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

        if !self.assets.is_empty() {
            self.assets
                .validate(&join_json_pointer(base_path, "assets"))
                .map_err(|e| e.with_entity(self.id.clone()))?;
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
    /// Optional visual, skeletal, audio, sprite, and cooked collider asset bindings.
    #[serde(default, skip_serializing_if = "EntityAssetBindings::is_empty")]
    pub assets: EntityAssetBindings,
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
        if !self.assets.is_empty() {
            self.assets.validate("/assets")?;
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
            assets: EntityAssetBindings::default(),
        };
        assert!(direct_ok.validate_invariants("/entities/0").is_ok());

        let prefab_ok = EntitySpec {
            id: "goblin_01".to_owned(),
            parent: Some("hero".to_owned()),
            prefab: Some("prefabs/goblin.prefab.json".to_owned()),
            components: ComponentMap::new(),
            overrides: comp_map.clone(),
            removed_components: BTreeSet::from(["Collider".to_owned()]),
            assets: EntityAssetBindings::default(),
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
            assets: EntityAssetBindings::default(),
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
            assets: EntityAssetBindings::default(),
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
            assets: EntityAssetBindings::default(),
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
            assets: EntityAssetBindings::default(),
        };
        assert!(base_ok.validate_invariants().is_ok());

        let child_ok = PrefabDocument {
            schema_version: PREFAB_SCHEMA_VERSION,
            id: "enemy_archer".to_owned(),
            extends: Some("enemy_base".to_owned()),
            components: ComponentMap::new(),
            removed_components: BTreeSet::from(["RigidBody".to_owned()]),
            assets: EntityAssetBindings::default(),
        };
        assert!(child_ok.validate_invariants().is_ok());

        let bad_removed_without_extends = PrefabDocument {
            schema_version: PREFAB_SCHEMA_VERSION,
            id: "bad_prefab".to_owned(),
            extends: None,
            components: ComponentMap::new(),
            removed_components: BTreeSet::from(["RigidBody".to_owned()]),
            assets: EntityAssetBindings::default(),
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
            assets: EntityAssetBindings::default(),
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
                    assets: EntityAssetBindings::default(),
                },
                EntitySpec {
                    id: "floor".to_owned(),
                    parent: None,
                    prefab: None,
                    components: ComponentMap::new(),
                    overrides: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ],
        };
        let err = layer.validate().unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrDuplicateEntityId);
        assert_eq!(err.json_path, "/entities/1/id");
    }

    #[test]
    fn entity_asset_bindings_singular_material_normalization_and_scoped_validation() {
        // 1. Singular `"material"` normalizes into `materials["*"]` and serializes ONLY `materials`.
        let parsed: EntityAssetBindings = serde_json::from_str(
            r#"{
                "mesh": "./characters\\knight.glb",
                "material": "toon:gold_armor",
                "materials": {
                    "char:cape": "./textures\\cape_albedo.ktx2",
                    "weapon|blade": "steel_shiny"
                },
                "anim_clip": "Armature|Slash:01",
                "bone_socket": "mixamorig:RightHand",
                "use_mesh_collider": true,
                "collider_flags": 1,
                "collision_groups": 3,
                "collision_mask": 255
            }"#,
        )
        .unwrap();

        assert_eq!(
            parsed.materials.get("*").map(String::as_str),
            Some("toon:gold_armor")
        );
        let canonical = parsed
            .validate_and_canonicalize("/entities/0/assets")
            .unwrap();
        assert_eq!(canonical.mesh.as_deref(), Some("characters/knight.glb"));
        assert_eq!(
            canonical.materials.get("char:cape").map(String::as_str),
            Some("textures/cape_albedo.ktx2")
        );
        assert_eq!(
            canonical.materials.get("weapon|blade").map(String::as_str),
            Some("steel_shiny")
        );
        assert_eq!(
            canonical.bone_socket.as_deref(),
            Some("mixamorig:RightHand")
        );
        assert_eq!(canonical.anim_clip.as_deref(), Some("Armature|Slash:01"));

        let canonical_json = crate::canonical::format_canonical_serializable(&canonical).unwrap();
        assert!(
            !canonical_json.contains("\"material\":"),
            "canonical JSON must serialize ONLY 'materials', got:\n{canonical_json}"
        );
        assert!(canonical_json.contains("\"materials\":"));
        let round_trip: EntityAssetBindings = serde_json::from_str(&canonical_json).unwrap();
        assert_eq!(round_trip, canonical);

        // 2. Conflicting singular `"material"` + `"materials[\"*\"]"` is rejected.
        let conflict = serde_json::from_str::<EntityAssetBindings>(
            r#"{ "material": "mat_a", "materials": { "*": "mat_b" } }"#,
        );
        assert!(conflict.is_err());

        // 3. Traversal `..` / leading `/` / `:` rejected in file-backed fields (`mesh`, `collider_mesh`, path-like material).
        for (bad_field_bindings, expected_ptr) in [
            (
                EntityAssetBindings {
                    mesh: Some("../escape.glb".to_owned()),
                    ..EntityAssetBindings::default()
                },
                "/assets/mesh",
            ),
            (
                EntityAssetBindings {
                    collider_mesh: Some("props/../../wall.glb".to_owned()),
                    ..EntityAssetBindings::default()
                },
                "/assets/collider_mesh",
            ),
            (
                EntityAssetBindings {
                    sound: Some("/etc/passwd".to_owned()),
                    ..EntityAssetBindings::default()
                },
                "/assets/sound",
            ),
            (
                EntityAssetBindings {
                    materials: BTreeMap::from([("albedo".to_owned(), "../leak.ktx2".to_owned())]),
                    ..EntityAssetBindings::default()
                },
                "/assets/materials/albedo",
            ),
        ] {
            let err = bad_field_bindings
                .validate_and_canonicalize("/assets")
                .unwrap_err();
            assert_eq!(err.code, SceneErrorCode::ErrInvalidPath);
            assert_eq!(err.json_path, expected_ptr);
        }

        // 4. Empty or control-char rejected in symbol fields (`bone_socket`, `anim_clip`).
        let bad_sym = EntityAssetBindings {
            bone_socket: Some("hand\0bad".to_owned()),
            ..EntityAssetBindings::default()
        };
        let err = bad_sym.validate_and_canonicalize("/assets").unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/assets/bone_socket");

        // 5. Blender/glTF material symbol names containing `.` and `:` (e.g. `"Body:Skin.001"`,
        //    `"Material.001"`) MUST NOT be routed to file-path validation!
        assert!(!looks_like_material_path("Body:Skin.001"));
        assert!(!looks_like_material_path("Material.001"));
        assert!(looks_like_material_path("textures/skin.ktx2"));
        assert!(looks_like_material_path("./skin.ktx2"));
        assert!(looks_like_material_path("../leak.ktx2"));
        assert!(looks_like_material_path("textures\\skin.ktx2"));

        let blender_mats = EntityAssetBindings {
            materials: BTreeMap::from([
                ("*".to_owned(), "Body:Skin.001".to_owned()),
                ("Trim.002".to_owned(), "Material.001".to_owned()),
            ]),
            ..EntityAssetBindings::default()
        };
        let clean_blender = blender_mats.validate_and_canonicalize("/assets").unwrap();
        assert_eq!(
            clean_blender.materials.get("*").map(String::as_str),
            Some("Body:Skin.001")
        );
        assert_eq!(
            clean_blender.materials.get("Trim.002").map(String::as_str),
            Some("Material.001")
        );
    }

    #[test]
    fn entity_asset_bindings_shading_accepts_pbr_toon_omits_none_and_rejects_unknown() {
        // Default `None` is omitted cleanly on serialization.
        let none_bindings = EntityAssetBindings {
            mesh: Some("props/crate.glb".to_owned()),
            ..EntityAssetBindings::default()
        };
        let none_json = crate::canonical::format_canonical_serializable(&none_bindings).unwrap();
        assert!(!none_json.contains("\"shading\""));

        // `"pbr"` and `"toon"` validate and round-trip cleanly.
        for mode in ["pbr", "toon"] {
            let parsed: EntityAssetBindings = serde_json::from_str(&format!(
                r#"{{ "mesh": "props/crate.glb", "shading": "{mode}" }}"#
            ))
            .unwrap();
            let clean = parsed.validate_and_canonicalize("/assets").unwrap();
            assert_eq!(clean.shading.as_deref(), Some(mode));
            let serialized = crate::canonical::format_canonical_serializable(&clean).unwrap();
            assert!(serialized.contains(&format!("\"shading\": \"{mode}\"")));
            let rt: EntityAssetBindings = serde_json::from_str(&serialized).unwrap();
            assert_eq!(rt, clean);
        }

        // Unknown shading mode is rejected with ErrInvalidFieldValue at `/assets/shading`.
        let bad = EntityAssetBindings {
            shading: Some("lambert".to_owned()),
            ..EntityAssetBindings::default()
        };
        let err = bad.validate_and_canonicalize("/assets").unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/assets/shading");

        // Inheritance and tombstone minimization preserve shading semantics.
        let parent = EntityAssetBindings {
            mesh: Some("props/crate.glb".to_owned()),
            shading: Some("toon".to_owned()),
            ..EntityAssetBindings::default()
        };
        let child_override = EntityAssetBindings {
            shading: Some("pbr".to_owned()),
            ..EntityAssetBindings::default()
        };
        let inherited = EntityAssetBindings::inherit_from(&parent, &child_override);
        assert_eq!(inherited.shading.as_deref(), Some("pbr"));

        let cleared_child = EntityAssetBindings {
            mesh: Some("props/crate.glb".to_owned()),
            shading: None,
            ..EntityAssetBindings::default()
        };
        let diff = cleared_child.minimize_against_parent(Some(&parent));
        assert!(diff.cleared.contains("shading"));
        let rebuilt = EntityAssetBindings::inherit_from(&parent, &diff);
        assert_eq!(rebuilt.shading, None);
    }

    #[test]
    fn validate_shader_path_enforces_prefix_extension_stem_and_safety() {
        assert_eq!(
            validate_shader_path("shaders/toon_water.slang", "/assets/shader").unwrap(),
            "shaders/toon_water.slang"
        );
        assert_eq!(
            validate_shader_path("shaders/fx/ripple.slang", "/assets/shader").unwrap(),
            "shaders/fx/ripple.slang"
        );

        let too_long = format!("shaders/{}.slang", "a".repeat(MAX_ASSET_PATH_LEN));
        for bad in [
            "../a.slang",
            "scripts/a.slang",
            "shaders/a.wgsl",
            "shaders/.slang",
            "shaders/sub/.slang",
            "/shaders/a.slang",
            "shaders\\a.slang",
            "shaders/./a.slang",
            "shaders/../a.slang",
            "shaders/bad\0.slang",
            "",
            too_long.as_str(),
        ] {
            let err = validate_shader_path(bad, "/assets/shader").unwrap_err();
            assert_eq!(
                err.code,
                SceneErrorCode::ErrInvalidPath,
                "expected ErrInvalidPath for '{bad}'"
            );
            assert_eq!(err.json_path, "/assets/shader");
        }
    }
}
