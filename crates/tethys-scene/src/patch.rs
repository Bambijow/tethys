//! Transactional semantic `scene.patch` engine (`ScenePatch`, `PatchOp`, `PatchReceipt`) with
//! Rev 1 multi-layer/multi-UI disambiguation, prefab-instance component state machine, cross-scene
//! prefab blast-radius validation, and atomic rollback on [`ProjectWorkspace`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_ecs::SimComponent;
use tethys_sim::{FocusNeighborsSpec, Parent, UiDocument, UiNodeSpec, UiStyleSpec, UiTextSpec};

use crate::canonical::{format_canonical_serializable, to_canonical_value};
use crate::error::{
    SceneError, SceneErrorCode, SceneResult, derived_parent_component_error, join_json_pointer,
    join_json_pointer_index,
};
use crate::model::{
    ComponentMap, EntityAssetBindings, EntitySpec, MAX_HIERARCHY_DEPTH, PATCH_SCHEMA_VERSION,
    PrefabDocument, validate_and_normalize_material_value, validate_asset_path,
    validate_asset_symbol_id, validate_prefab_ref, validate_relative_path, validate_semantic_id,
    validate_shader_path,
};
use crate::prefab::{
    ResolvedPrefab, lookup_resolved_prefab, minimize_entity_at_path, minimize_prefab,
    resolve_entity_at_path,
};
use crate::registry::ComponentTypeRegistry;
use crate::schema::{SchemaKind, SchemaRegistry, parse_json_no_duplicate_keys};
use crate::workspace::{LoadedScene, ProjectWorkspace};

const fn default_patch_schema_version() -> u32 {
    PATCH_SCHEMA_VERSION
}

/// Serde helper distinguishing omitted JSON keys (`None` = leave field unchanged), explicit JSON
/// `null` (`Some(None)` = clear nullable field), and present values (`Some(Some(v))` = set field).
mod double_option {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<T, S>(value: &Option<Option<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: Serialize,
        S: Serializer,
    {
        match value {
            Some(inner) => inner.serialize(serializer),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
    where
        T: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Option::<T>::deserialize(deserializer).map(Some)
    }
}

#[inline]
const fn is_false(v: &bool) -> bool {
    !*v
}

/// Differential asset-binding mutation payload used by [`PatchOp::UpdateAssets`] and
/// [`PatchOp::UpdatePrefab`].
///
/// Omitted fields (`None`) leave the target binding unchanged; explicit JSON `null` (`Some(None)`)
/// clears a field or material slot; present values (`Some(Some(v))`) set or override it. Also
/// accepts singular `"material"` (`"<val>"` or `null`) as sugar for `"materials": { "*": ... }`,
/// while serializing only canonical `materials`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AssetBindingsPatch {
    /// Tri-state `mesh` update (`None` = unchanged, `Some(None)` = clear, `Some(Some(p))` = set).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub mesh: Option<Option<String>>,
    /// Material slot updates (`slot -> Some(val)` sets slot; `slot -> None` clears slot).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub materials: BTreeMap<String, Option<String>>,
    /// When `true`, clears all existing entries in `materials` before applying `self.materials`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub clear_materials: bool,
    /// Tri-state `shader` update (`None` = unchanged, `Some(None)` = clear, `Some(Some(p))` = set).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub shader: Option<Option<String>>,
    /// Tri-state `anim_clip` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub anim_clip: Option<Option<String>>,
    /// Tri-state `bone_socket` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub bone_socket: Option<Option<String>>,
    /// Tri-state `sound` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub sound: Option<Option<String>>,
    /// Tri-state `sprite` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub sprite: Option<Option<String>>,
    /// Tri-state `flipbook` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub flipbook: Option<Option<String>>,
    /// Tri-state `collider_mesh` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub collider_mesh: Option<Option<String>>,
    /// Tri-state `use_mesh_collider` update (`None` = unchanged, `Some(None)` = clear,
    /// `Some(Some(b))` = set `true` or `false`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub use_mesh_collider: Option<Option<bool>>,
    /// Tri-state `collider_flags` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub collider_flags: Option<Option<u8>>,
    /// Tri-state `collision_groups` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub collision_groups: Option<Option<u32>>,
    /// Tri-state `collision_mask` update.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "double_option"
    )]
    pub collision_mask: Option<Option<u32>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAssetBindingsPatchWire {
    #[serde(default, with = "double_option")]
    mesh: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    material: Option<Option<String>>,
    #[serde(default)]
    materials: BTreeMap<String, Option<String>>,
    #[serde(default)]
    clear_materials: bool,
    #[serde(default, with = "double_option")]
    shader: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    anim_clip: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    bone_socket: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    sound: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    sprite: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    flipbook: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    collider_mesh: Option<Option<String>>,
    #[serde(default, with = "double_option")]
    use_mesh_collider: Option<Option<bool>>,
    #[serde(default, with = "double_option")]
    collider_flags: Option<Option<u8>>,
    #[serde(default, with = "double_option")]
    collision_groups: Option<Option<u32>>,
    #[serde(default, with = "double_option")]
    collision_mask: Option<Option<u32>>,
}

impl<'de> Deserialize<'de> for AssetBindingsPatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let mut raw = RawAssetBindingsPatchWire::deserialize(deserializer)?;
        if let Some(singular) = raw.material {
            if let Some(existing_star) = raw.materials.get("*")
                && existing_star != &singular
            {
                return Err(serde::de::Error::custom(
                    "conflicting singular 'material' and 'materials[\"*\"]' in AssetBindingsPatch",
                ));
            }
            raw.materials.insert("*".to_owned(), singular);
        }
        Ok(Self {
            mesh: raw.mesh,
            materials: raw.materials,
            clear_materials: raw.clear_materials,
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
        })
    }
}

impl AssetBindingsPatch {
    /// Validates all non-null fields using Rev 1 scoped path vs. symbol rules and applies the
    /// updates atomically onto `target`.
    pub fn validate_and_apply(
        &self,
        target: &mut EntityAssetBindings,
        base_path: &str,
    ) -> SceneResult<()> {
        let mut staged = target.clone();

        if let Some(ref opt_mesh) = self.mesh {
            staged.mesh = match opt_mesh {
                Some(p) => {
                    staged.cleared.remove("mesh");
                    Some(validate_asset_path(
                        p,
                        &join_json_pointer(base_path, "mesh"),
                    )?)
                }
                None => {
                    staged.cleared.insert("mesh".to_owned());
                    None
                }
            };
        }

        if self.clear_materials {
            staged.materials.clear();
        }
        let mats_base = join_json_pointer(base_path, "materials");
        for (slot, opt_val) in &self.materials {
            let slot_ptr = join_json_pointer(&mats_base, slot);
            validate_asset_symbol_id(slot, &slot_ptr)?;
            let tombstone_key = format!("materials:{slot}");
            match opt_val {
                Some(val) => {
                    let norm_val = validate_and_normalize_material_value(val, &slot_ptr)?;
                    staged.cleared.remove(&tombstone_key);
                    staged.materials.insert(slot.clone(), norm_val);
                }
                None => {
                    staged.materials.remove(slot);
                    staged.cleared.insert(tombstone_key);
                }
            }
        }

        if let Some(ref opt_shader) = self.shader {
            staged.shader = match opt_shader {
                Some(p) => {
                    staged.cleared.remove("shader");
                    Some(validate_shader_path(
                        p,
                        &join_json_pointer(base_path, "shader"),
                    )?)
                }
                None => {
                    staged.cleared.insert("shader".to_owned());
                    None
                }
            };
        }

        if let Some(ref opt_clip) = self.anim_clip {
            staged.anim_clip = match opt_clip {
                Some(c) => {
                    validate_asset_symbol_id(c, &join_json_pointer(base_path, "anim_clip"))?;
                    staged.cleared.remove("anim_clip");
                    Some(c.clone())
                }
                None => {
                    staged.cleared.insert("anim_clip".to_owned());
                    None
                }
            };
        }

        if let Some(ref opt_sock) = self.bone_socket {
            staged.bone_socket = match opt_sock {
                Some(s) => {
                    validate_asset_symbol_id(s, &join_json_pointer(base_path, "bone_socket"))?;
                    staged.cleared.remove("bone_socket");
                    Some(s.clone())
                }
                None => {
                    staged.cleared.insert("bone_socket".to_owned());
                    None
                }
            };
        }

        if let Some(ref opt_sound) = self.sound {
            staged.sound = match opt_sound {
                Some(p) => {
                    staged.cleared.remove("sound");
                    Some(validate_asset_path(
                        p,
                        &join_json_pointer(base_path, "sound"),
                    )?)
                }
                None => {
                    staged.cleared.insert("sound".to_owned());
                    None
                }
            };
        }

        if let Some(ref opt_sprite) = self.sprite {
            staged.sprite = match opt_sprite {
                Some(p) => {
                    staged.cleared.remove("sprite");
                    Some(validate_asset_path(
                        p,
                        &join_json_pointer(base_path, "sprite"),
                    )?)
                }
                None => {
                    staged.cleared.insert("sprite".to_owned());
                    None
                }
            };
        }

        if let Some(ref opt_fb) = self.flipbook {
            staged.flipbook = match opt_fb {
                Some(p) => {
                    staged.cleared.remove("flipbook");
                    Some(validate_asset_path(
                        p,
                        &join_json_pointer(base_path, "flipbook"),
                    )?)
                }
                None => {
                    staged.cleared.insert("flipbook".to_owned());
                    None
                }
            };
        }

        if let Some(ref opt_cm) = self.collider_mesh {
            staged.collider_mesh = match opt_cm {
                Some(p) => {
                    staged.cleared.remove("collider_mesh");
                    Some(validate_asset_path(
                        p,
                        &join_json_pointer(base_path, "collider_mesh"),
                    )?)
                }
                None => {
                    staged.cleared.insert("collider_mesh".to_owned());
                    None
                }
            };
        }

        if let Some(use_col) = self.use_mesh_collider {
            staged.use_mesh_collider = use_col;
            if use_col.is_some() {
                staged.cleared.remove("use_mesh_collider");
            } else {
                staged.cleared.insert("use_mesh_collider".to_owned());
            }
        }
        if let Some(flags) = self.collider_flags {
            staged.collider_flags = flags;
            if flags.is_some() {
                staged.cleared.remove("collider_flags");
            } else {
                staged.cleared.insert("collider_flags".to_owned());
            }
        }
        if let Some(groups) = self.collision_groups {
            staged.collision_groups = groups;
            if groups.is_some() {
                staged.cleared.remove("collision_groups");
            } else {
                staged.cleared.insert("collision_groups".to_owned());
            }
        }
        if let Some(mask) = self.collision_mask {
            staged.collision_mask = mask;
            if mask.is_some() {
                staged.cleared.remove("collision_mask");
            } else {
                staged.cleared.insert("collision_mask".to_owned());
            }
        }

        *target = staged;
        Ok(())
    }
}

/// Atomic semantic transaction bundle mutating scenes, layers, prefabs, and UI documents inside a
/// [`ProjectWorkspace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenePatch {
    /// Wire-format version (defaults to [`PATCH_SCHEMA_VERSION`] = `1` when omitted).
    #[serde(default = "default_patch_schema_version")]
    pub schema_version: u32,
    /// Optional optimistic-concurrency workspace [`ProjectWorkspace::revision_hash`] precondition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_rev: Option<String>,
    /// Optional target scene directory path (e.g. `"scenes/level_01"`) or unique semantic scene ID
    /// (e.g. `"level_01"`). May be omitted when the workspace has exactly one scene or when the
    /// patch contains only workspace-global operations (`update_prefab`, `update_ui_node`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    /// Non-empty ordered list of semantic patch operations executed atomically.
    pub ops: Vec<PatchOp>,
}

impl ScenePatch {
    /// Parses `json` (rejecting duplicate keys), validates against [`SchemaKind::ScenePatch`],
    /// and deserializes into a [`ScenePatch`].
    pub fn from_json_str(json: &str, schemas: &SchemaRegistry) -> SceneResult<Self> {
        let val = parse_json_no_duplicate_keys(json)?;
        schemas.validate_value(SchemaKind::ScenePatch, &val)?;
        let patch: Self = serde_json::from_value(val).map_err(|err| {
            SceneError::new(SceneErrorCode::ErrSchemaValidation, "", err.to_string())
        })?;
        if patch.schema_version != PATCH_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported scene_patch schema_version {} (expected {PATCH_SCHEMA_VERSION})",
                    patch.schema_version
                ),
            ));
        }
        if patch.ops.is_empty() {
            return Err(SceneError::new(
                SceneErrorCode::ErrEmptyPatch,
                "/ops",
                "ScenePatch 'ops' array must contain at least one operation",
            ));
        }
        Ok(patch)
    }

    /// Serializes this [`ScenePatch`] into deterministic canonical JSON text.
    pub fn to_canonical_json(&self) -> SceneResult<String> {
        format_canonical_serializable(self)
    }
}

/// Canonical semantic mutation operation within a [`ScenePatch`] transaction.
// `UpdateUiNode` carries unboxed `UiStyleSpec` and `UiNodeSpec` payloads matching the exact public
// AST contract; `PatchOp` is allocated only on cold authoring/MCP patching paths, never in ticks.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PatchOp {
    /// Spawns a new standalone or prefab-backed entity into a target scene layer.
    SpawnEntity {
        /// Target semantic layer name (required when the target scene has more than 1 layer).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Scene-unique semantic identifier for the new entity.
        entity: String,
        /// Optional semantic identifier of the parent entity in any layer of the target scene.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent: Option<String>,
        /// Optional prefab relative path or semantic ID instantiated by this entity.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefab: Option<String>,
        /// Direct component map for standalone entities (must be empty when `prefab` is `Some`).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        components: ComponentMap,
        /// Differential field overrides for prefab instances (must be empty when `prefab` is `None`).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        overrides: ComponentMap,
        /// Inherited prefab components suppressed on this instance (must be empty when `prefab` is `None`).
        #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
        removed_components: BTreeSet<String>,
        /// Optional entity asset bindings (`mesh`, `materials`, `anim_clip`, `bone_socket`, etc.).
        #[serde(default, skip_serializing_if = "EntityAssetBindings::is_empty")]
        assets: EntityAssetBindings,
    },
    /// Despawns an entity (and optionally its cross-layer descendant subtree when `cascade` is `true`).
    DespawnEntity {
        /// Optional layer filter verifying the entity resides in a specific layer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Semantic identifier of the entity to despawn.
        entity: String,
        /// When `true`, recursively despawns all transitive descendants across all scene layers;
        /// when `false` (default), fails with [`SceneErrorCode::ErrEntityHasChildren`] if any child exists.
        #[serde(default)]
        cascade: bool,
    },
    /// Adds a currently inactive component to a standalone or prefab-instance entity.
    AddComponent {
        /// Optional layer filter verifying the entity resides in a specific layer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Semantic identifier of the target entity.
        entity: String,
        /// Registered component name to add (cannot be `"Parent"`).
        component: String,
        /// Initial field overrides layered onto the component's schema defaults.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        fields: BTreeMap<String, Value>,
    },
    /// Removes an active component from a standalone or prefab-instance entity.
    RemoveComponent {
        /// Optional layer filter verifying the entity resides in a specific layer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Semantic identifier of the target entity.
        entity: String,
        /// Registered component name to remove (cannot be `"Parent"`).
        component: String,
    },
    /// Updates fields on an active component of a standalone or prefab-instance entity.
    UpdateComponent {
        /// Optional layer filter verifying the entity resides in a specific layer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Semantic identifier of the target entity.
        entity: String,
        /// Registered component name to update (cannot be `"Parent"`).
        component: String,
        /// Field name -> value updates merged onto the component's current resolved fields.
        fields: BTreeMap<String, Value>,
    },
    /// Changes or clears (`parent: None`) an entity's semantic parent within the target scene.
    ReparentEntity {
        /// Optional layer filter verifying the entity resides in a specific layer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Semantic identifier of the entity to reparent.
        entity: String,
        /// New semantic parent entity ID in any layer of the target scene, or `None` for root.
        #[serde(default)]
        parent: Option<String>,
    },
    /// Mutates an existing [`PrefabDocument`], refreshes pre-baked [`ResolvedPrefab`] templates,
    /// and validates/re-minimizes all dependent prefabs and entities across every scene.
    UpdatePrefab {
        /// Target prefab relative path (e.g. `"prefabs/goblin.prefab.json"`) or unique semantic ID.
        prefab: String,
        /// Tri-state `extends` update: `None` leaves `extends` unchanged, `Some(None)` (`null`)
        /// clears `extends`, and `Some(Some(parent_ref))` sets a new parent prefab reference.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "double_option"
        )]
        extends: Option<Option<String>>,
        /// Component definitions or field overrides to set/merge on the prefab.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        set_components: ComponentMap,
        /// Active components to remove from the prefab (locally deleted or added to `removed_components` if inherited).
        #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
        remove_components: BTreeSet<String>,
        /// Optional differential asset-binding updates applied to the prefab.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assets: Option<AssetBindingsPatch>,
    },
    /// Merges or clears [`EntityAssetBindings`] fields on an existing scene entity.
    UpdateAssets {
        /// Optional layer filter verifying the entity resides in a specific layer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<String>,
        /// Semantic identifier of the target entity.
        entity: String,
        /// Differential asset-binding updates (`null` clears fields/slots; omitted fields remain unchanged).
        assets: AssetBindingsPatch,
    },
    /// Mutates a semantic UI node inside an explicitly targeted `ui/*.ui.json` document.
    UpdateUiNode {
        /// Required workspace-relative UI document path (e.g. `"ui/hud.ui.json"`).
        ui: String,
        /// Semantic identifier of the target node inside `ui`.
        node: String,
        /// Optional new `visible` state.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        visible: Option<bool>,
        /// Optional new `interactive` state.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        interactive: Option<bool>,
        /// Optional new `modal` barrier state.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        modal: Option<bool>,
        /// Optional new `focusable` state.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focusable: Option<bool>,
        /// Tri-state `z_index` update (`None` = unchanged, `Some(None)` = clear, `Some(Some(z))` = set).
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "double_option"
        )]
        z_index: Option<Option<i32>>,
        /// Tri-state `tab_index` update (`None` = unchanged, `Some(None)` = clear, `Some(Some(t))` = set).
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "double_option"
        )]
        tab_index: Option<Option<i32>>,
        /// Tri-state `text` update (`None` = unchanged, `Some(None)` = clear, `Some(Some(spec))` = set).
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "double_option"
        )]
        text: Option<Option<UiTextSpec>>,
        /// Optional replacement layout [`UiStyleSpec`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        style: Option<UiStyleSpec>,
        /// Optional replacement directional [`FocusNeighborsSpec`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focus_neighbors: Option<FocusNeighborsSpec>,
        /// Optional child [`UiNodeSpec`] appended to the target node's `children`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        add_child: Option<UiNodeSpec>,
        /// Optional semantic ID of a direct child node to remove from the target node's `children`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        remove_child: Option<String>,
    },
}

/// Summary receipt returned after a [`ScenePatch`] commits atomically to a [`ProjectWorkspace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchReceipt {
    /// Workspace [`ProjectWorkspace::revision_hash`] prior to applying the transaction.
    pub prev_rev: String,
    /// Workspace [`ProjectWorkspace::revision_hash`] after applying and canonicalizing the transaction.
    pub new_rev: String,
    /// Total number of operations executed (`patch.ops.len()`).
    pub applied_ops: usize,
    /// Deterministic sorted set of workspace-relative file paths touched by the transaction.
    pub touched_files: BTreeSet<String>,
}

impl ProjectWorkspace {
    /// Parses `patch_json` against [`Self::schemas`] ([`SchemaKind::ScenePatch`]) and applies the
    /// resulting [`ScenePatch`] transaction atomically via [`Self::apply_patch`].
    pub fn apply_patch_json(&mut self, patch_json: &str) -> SceneResult<PatchReceipt> {
        let patch = ScenePatch::from_json_str(patch_json, &self.schemas)?;
        self.apply_patch(&patch)
    }

    /// Executes a semantic [`ScenePatch`] transaction atomically in memory.
    ///
    /// Guarantees full all-or-nothing transactional rollback: all mutations run on an isolated
    /// staged clone and undergo full workspace invariant validation and canonicalization before
    /// committing to `*self`. If any pre-check, operation, or post-transaction invariant fails,
    /// `*self` remains bit-for-bit untouched.
    pub fn apply_patch(&mut self, patch: &ScenePatch) -> SceneResult<PatchReceipt> {
        // 1. Pre-checks (zero mutation).
        if patch.schema_version != PATCH_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported scene_patch schema_version {} (expected {PATCH_SCHEMA_VERSION})",
                    patch.schema_version
                ),
            ));
        }
        if patch.ops.is_empty() {
            return Err(SceneError::new(
                SceneErrorCode::ErrEmptyPatch,
                "/ops",
                "ScenePatch 'ops' array must contain at least one operation",
            ));
        }

        let prev_rev = self.revision_hash()?;
        if let Some(ref expected_rev) = patch.base_rev {
            if expected_rev != &prev_rev {
                return Err(SceneError::new(
                    SceneErrorCode::ErrBaseRevMismatch,
                    "/base_rev",
                    format!(
                        "base_rev mismatch: patch expected '{expected_rev}', current workspace revision is '{prev_rev}'"
                    ),
                )
                .with_hint("re-fetch the current workspace revision and rebase the patch"));
            }
        }

        if let Some(ref explicit_scene) = patch.scene {
            let _ = resolve_target_scene_dir(self, Some(explicit_scene))?;
        }

        let mut staged = self.clone();
        let mut touched_files = BTreeSet::new();

        // 2 & 3. Sequential operation execution with exact `/ops/<op_idx>/...` JSON Pointers.
        for (op_idx, op) in patch.ops.iter().enumerate() {
            let op_path = join_json_pointer_index("/ops", op_idx);
            match op {
                PatchOp::SpawnEntity {
                    layer,
                    entity,
                    parent,
                    prefab,
                    components,
                    overrides,
                    removed_components,
                    assets,
                } => {
                    exec_spawn_entity(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        parent.as_deref(),
                        prefab.as_deref(),
                        components,
                        overrides,
                        removed_components,
                        assets,
                        &mut touched_files,
                    )?;
                }
                PatchOp::DespawnEntity {
                    layer,
                    entity,
                    cascade,
                } => {
                    exec_despawn_entity(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        *cascade,
                        &mut touched_files,
                    )?;
                }
                PatchOp::AddComponent {
                    layer,
                    entity,
                    component,
                    fields,
                } => {
                    exec_add_component(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        component,
                        fields,
                        &mut touched_files,
                    )?;
                }
                PatchOp::RemoveComponent {
                    layer,
                    entity,
                    component,
                } => {
                    exec_remove_component(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        component,
                        &mut touched_files,
                    )?;
                }
                PatchOp::UpdateComponent {
                    layer,
                    entity,
                    component,
                    fields,
                } => {
                    exec_update_component(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        component,
                        fields,
                        &mut touched_files,
                    )?;
                }
                PatchOp::ReparentEntity {
                    layer,
                    entity,
                    parent,
                } => {
                    exec_reparent_entity(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        parent.as_deref(),
                        &mut touched_files,
                    )?;
                }
                PatchOp::UpdatePrefab {
                    prefab,
                    extends,
                    set_components,
                    remove_components,
                    assets,
                } => {
                    exec_update_prefab(
                        &mut staged,
                        &op_path,
                        prefab,
                        extends,
                        set_components,
                        remove_components,
                        assets.as_ref(),
                        &mut touched_files,
                    )?;
                }
                PatchOp::UpdateAssets {
                    layer,
                    entity,
                    assets,
                } => {
                    exec_update_assets(
                        &mut staged,
                        patch.scene.as_deref(),
                        &op_path,
                        layer.as_deref(),
                        entity,
                        assets,
                        &mut touched_files,
                    )?;
                }
                PatchOp::UpdateUiNode {
                    ui,
                    node,
                    visible,
                    interactive,
                    modal,
                    focusable,
                    z_index,
                    tab_index,
                    text,
                    style,
                    focus_neighbors,
                    add_child,
                    remove_child,
                } => {
                    exec_update_ui_node(
                        &mut staged,
                        &op_path,
                        ui,
                        node,
                        UiNodeMutation {
                            visible: *visible,
                            interactive: *interactive,
                            modal: *modal,
                            focusable: *focusable,
                            z_index,
                            tab_index,
                            text,
                            style: style.as_ref(),
                            focus_neighbors: focus_neighbors.as_ref(),
                            add_child: add_child.as_ref(),
                            remove_child: remove_child.as_deref(),
                        },
                        &mut touched_files,
                    )?;
                }
            }
        }

        // 4. Post-transaction full workspace invariant validation, canonicalization & atomic commit.
        staged.validate_and_canonicalize()?;
        let new_rev = staged.revision_hash()?;
        let applied_ops = patch.ops.len();
        *self = staged;

        Ok(PatchReceipt {
            prev_rev,
            new_rev,
            applied_ops,
            touched_files,
        })
    }
}

// -----------------------------------------------------------------------------
// Internal execution helpers
// -----------------------------------------------------------------------------

fn canonical_layer_file_path(scene_dir: &str, layer_name: &str) -> String {
    format!("{scene_dir}/layers/{layer_name}.layer.json")
}

fn is_prefab_component_active(
    entity: &EntitySpec,
    parent_prefab: &ResolvedPrefab,
    component: &str,
) -> (bool, bool) {
    let in_parent = parent_prefab.components.contains_key(component);
    let is_removed = entity.removed_components.contains(component);
    let is_active =
        (in_parent && !is_removed) || (!in_parent && entity.overrides.contains_key(component));
    (in_parent, is_active)
}

fn resolve_target_scene_dir(
    workspace: &ProjectWorkspace,
    patch_scene: Option<&str>,
) -> SceneResult<String> {
    if let Some(scene_ref) = patch_scene {
        validate_prefab_ref(scene_ref, "/scene")?;
        let Some((scene_dir, _)) = workspace.lookup_scene(scene_ref) else {
            return Err(SceneError::new(
                SceneErrorCode::ErrSceneNotFound,
                "/scene",
                format!("target scene '{scene_ref}' not found in workspace"),
            ));
        };
        Ok(scene_dir.to_owned())
    } else if workspace.scenes.len() == 1 {
        Ok(workspace
            .scenes
            .keys()
            .next()
            .expect("checked scenes.len() == 1")
            .clone())
    } else if workspace.scenes.is_empty() {
        Err(SceneError::new(
            SceneErrorCode::ErrSceneNotFound,
            "/scene",
            "workspace contains no scenes; cannot execute scene entity operation",
        ))
    } else {
        let names: Vec<&str> = workspace.scenes.keys().map(String::as_str).collect();
        Err(SceneError::new(
            SceneErrorCode::ErrSceneNotFound,
            "/scene",
            format!(
                "patch omits 'scene', which is required when workspace has multiple scenes ({})",
                names.join(", ")
            ),
        )
        .with_hint("specify 'scene' explicitly as a scene directory path or unique scene ID"))
    }
}

/// Locates an existing `entity` across all layers of `loaded_scene` (or inside `layer_filter` if
/// explicitly specified), returning `(layer_name, entity_vec_index)`.
fn locate_entity_in_scene(
    loaded_scene: &LoadedScene,
    layer_filter: Option<&str>,
    entity_id: &str,
    op_path: &str,
) -> SceneResult<(String, usize)> {
    let entity_ptr = join_json_pointer(op_path, "entity");
    validate_semantic_id(entity_id, &entity_ptr)?;

    if let Some(layer_name) = layer_filter {
        let layer_ptr = join_json_pointer(op_path, "layer");
        validate_semantic_id(layer_name, &layer_ptr)?;
        let Some(layer_doc) = loaded_scene.layers.get(layer_name) else {
            return Err(SceneError::new(
                SceneErrorCode::ErrLayerNotFound,
                layer_ptr,
                format!(
                    "layer '{layer_name}' not found in scene '{}'",
                    loaded_scene.scene.id
                ),
            ));
        };
        if let Some(idx) = layer_doc.entities.iter().position(|e| e.id == entity_id) {
            return Ok((layer_name.to_owned(), idx));
        }

        let mut err = SceneError::new(
            SceneErrorCode::ErrEntityNotFound,
            entity_ptr,
            format!(
                "entity '{entity_id}' not found in layer '{layer_name}' of scene '{}'",
                loaded_scene.scene.id
            ),
        )
        .with_entity(entity_id.to_owned());

        for (other_layer, other_doc) in &loaded_scene.layers {
            if other_layer != layer_name && other_doc.entities.iter().any(|e| e.id == entity_id) {
                err = err.with_hint(format!(
                    "entity '{entity_id}' exists in layer '{other_layer}'"
                ));
                break;
            }
        }
        return Err(err);
    }

    for (layer_name, layer_doc) in &loaded_scene.layers {
        if let Some(idx) = layer_doc.entities.iter().position(|e| e.id == entity_id) {
            return Ok((layer_name.clone(), idx));
        }
    }

    Err(SceneError::new(
        SceneErrorCode::ErrEntityNotFound,
        entity_ptr,
        format!(
            "entity '{entity_id}' not found in scene '{}'",
            loaded_scene.scene.id
        ),
    )
    .with_entity(entity_id.to_owned()))
}

struct SceneHierarchyIndex {
    entity_to_layer: BTreeMap<String, String>,
    parent_of: BTreeMap<String, Option<String>>,
    children_of: BTreeMap<String, BTreeSet<String>>,
}

impl SceneHierarchyIndex {
    fn build(loaded_scene: &LoadedScene) -> Self {
        let mut entity_to_layer = BTreeMap::new();
        let mut parent_of = BTreeMap::new();
        let mut children_of: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for (layer_name, layer_doc) in &loaded_scene.layers {
            for entity in &layer_doc.entities {
                entity_to_layer.insert(entity.id.clone(), layer_name.clone());
                parent_of.insert(entity.id.clone(), entity.parent.clone());
                if let Some(ref p) = entity.parent {
                    children_of
                        .entry(p.clone())
                        .or_default()
                        .insert(entity.id.clone());
                }
            }
        }

        Self {
            entity_to_layer,
            parent_of,
            children_of,
        }
    }

    /// Computes the depth of `entity_id` (`0` for root entities) while checking for cycles against
    /// an optional `forbidden_ancestor`.
    fn ancestor_depth(
        &self,
        entity_id: &str,
        forbidden_ancestor: Option<&str>,
        error_ptr: &str,
        subject_entity: &str,
    ) -> SceneResult<usize> {
        let mut depth = 0usize;
        let mut cur = entity_id;
        let mut visited = BTreeSet::from([cur]);

        while let Some(parent_id) = self.parent_of.get(cur).and_then(|p| p.as_deref()) {
            if Some(parent_id) == forbidden_ancestor || !visited.insert(parent_id) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrHierarchyCycle,
                    error_ptr,
                    format!(
                        "reparenting '{subject_entity}' under '{entity_id}' would create a hierarchy cycle"
                    ),
                )
                .with_entity(subject_entity.to_owned()));
            }
            depth += 1;
            cur = parent_id;
        }
        Ok(depth)
    }

    /// Computes the maximum relative descendant depth below `root_id` (`0` if leaf).
    fn max_relative_subtree_depth(&self, root_id: &str) -> usize {
        let mut max_rel = 0usize;
        let mut stack: Vec<(&str, usize)> = vec![(root_id, 0)];
        let mut visited = BTreeSet::from([root_id]);

        while let Some((node, rel_depth)) = stack.pop() {
            if rel_depth > max_rel {
                max_rel = rel_depth;
            }
            if let Some(children) = self.children_of.get(node) {
                for child in children {
                    if visited.insert(child.as_str()) {
                        stack.push((child.as_str(), rel_depth + 1));
                    }
                }
            }
        }
        max_rel
    }
}

fn validate_authorable_component_name(
    registry: &ComponentTypeRegistry,
    component: &str,
    comp_ptr: &str,
) -> SceneResult<()> {
    if registry.get(component).is_none() {
        return Err(SceneError::new(
            SceneErrorCode::ErrUnknownComponent,
            comp_ptr,
            format!("unknown component '{component}'"),
        )
        .with_hint(registry.known_components_hint()));
    }
    if component == Parent::NAME {
        return Err(derived_parent_component_error(comp_ptr));
    }
    Ok(())
}

fn validate_and_canonicalize_patch_fields(
    registry: &ComponentTypeRegistry,
    component: &str,
    fields: &BTreeMap<String, Value>,
    op_path: &str,
) -> SceneResult<BTreeMap<String, Value>> {
    let fields_base = join_json_pointer(op_path, "fields");
    let mut clean = BTreeMap::new();
    for (field_name, field_val) in fields {
        let field_path = join_json_pointer(&fields_base, field_name);
        let norm = registry.canonicalize_and_validate_field(
            component,
            field_name,
            field_val,
            &field_path,
        )?;
        clean.insert(field_name.clone(), norm);
    }
    Ok(clean)
}

#[allow(clippy::too_many_arguments)]
fn exec_spawn_entity(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    parent: Option<&str>,
    prefab: Option<&str>,
    components: &ComponentMap,
    overrides: &ComponentMap,
    removed_components: &BTreeSet<String>,
    assets: &EntityAssetBindings,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let entity_ptr = join_json_pointer(op_path, "entity");
    validate_semantic_id(entity, &entity_ptr)?;

    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let layer_ptr = join_json_pointer(op_path, "layer");

    // Rev 1 Multi-Layer Disambiguation Rule:
    // Omitting `layer` is ONLY permitted when the target scene has exactly 1 layer.
    let target_layer_name = {
        let loaded_scene = &staged.scenes[&scene_dir];
        if let Some(explicit_layer) = layer {
            validate_semantic_id(explicit_layer, &layer_ptr)?;
            if !loaded_scene.layers.contains_key(explicit_layer) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrLayerNotFound,
                    layer_ptr,
                    format!(
                        "layer '{explicit_layer}' not found in scene '{}'",
                        loaded_scene.scene.id
                    ),
                ));
            }
            explicit_layer.to_owned()
        } else if loaded_scene.layers.len() == 1 {
            loaded_scene
                .layers
                .keys()
                .next()
                .expect("checked layers.len() == 1")
                .clone()
        } else {
            return Err(SceneError::new(
                SceneErrorCode::ErrLayerNotFound,
                layer_ptr,
                format!(
                    "'layer' is required for spawn_entity when scene '{}' has {} layers",
                    loaded_scene.scene.id,
                    loaded_scene.layers.len()
                ),
            )
            .with_hint("specify the target 'layer' name explicitly"));
        }
    };

    // Scene-wide entity ID uniqueness across ALL layers of the target scene.
    {
        let loaded_scene = &staged.scenes[&scene_dir];
        for (existing_layer, layer_doc) in &loaded_scene.layers {
            if layer_doc.entities.iter().any(|e| e.id == entity) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrDuplicateEntityId,
                    entity_ptr,
                    format!(
                        "entity '{entity}' already exists in layer '{existing_layer}' of scene '{}'",
                        loaded_scene.scene.id
                    ),
                )
                .with_entity(entity.to_owned()));
            }
        }

        if let Some(parent_id) = parent {
            let parent_ptr = join_json_pointer(op_path, "parent");
            validate_semantic_id(parent_id, &parent_ptr)?;
            if parent_id == entity {
                return Err(SceneError::new(
                    SceneErrorCode::ErrHierarchyCycle,
                    parent_ptr,
                    format!("entity '{entity}' cannot be its own parent"),
                )
                .with_entity(entity.to_owned()));
            }

            let hier = SceneHierarchyIndex::build(loaded_scene);
            if !hier.parent_of.contains_key(parent_id) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrEntityNotFound,
                    parent_ptr,
                    format!(
                        "parent entity '{parent_id}' not found in scene '{}'",
                        loaded_scene.scene.id
                    ),
                )
                .with_entity(entity.to_owned()));
            }

            let parent_depth = hier.ancestor_depth(parent_id, None, &parent_ptr, entity)?;
            let new_depth = parent_depth + 1;
            if new_depth > MAX_HIERARCHY_DEPTH {
                return Err(SceneError::new(
                    SceneErrorCode::ErrHierarchyDepthExceeded,
                    parent_ptr,
                    format!(
                        "spawning entity '{entity}' under '{parent_id}' results in hierarchy depth {new_depth} exceeding maximum limit ({MAX_HIERARCHY_DEPTH})"
                    ),
                )
                .with_entity(entity.to_owned()));
            }
        }
    }

    let raw_entity = EntitySpec {
        id: entity.to_owned(),
        parent: parent.map(str::to_owned),
        prefab: prefab.map(str::to_owned),
        components: components.clone(),
        overrides: overrides.clone(),
        removed_components: removed_components.clone(),
        assets: assets.clone(),
    };

    let minimized = minimize_entity_at_path(
        &raw_entity,
        op_path,
        &staged.resolved_prefabs,
        &staged.registry,
    )?;

    let layer_file = canonical_layer_file_path(&scene_dir, &target_layer_name);
    let layer_doc = staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists")
        .layers
        .get_mut(&target_layer_name)
        .expect("verified target layer exists");
    layer_doc.entities.push(minimized);
    layer_doc.entities.sort_by(|a, b| a.id.cmp(&b.id));
    touched_files.insert(layer_file);

    Ok(())
}

fn exec_despawn_entity(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    cascade: bool,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let entity_ptr = join_json_pointer(op_path, "entity");

    let (target_layer_name, _) =
        locate_entity_in_scene(&staged.scenes[&scene_dir], layer, entity, op_path)?;
    let hier = SceneHierarchyIndex::build(&staged.scenes[&scene_dir]);

    if !cascade {
        if let Some(children) = hier.children_of.get(entity).filter(|s| !s.is_empty()) {
            let child_list: Vec<&str> = children.iter().map(String::as_str).collect();
            return Err(SceneError::new(
                SceneErrorCode::ErrEntityHasChildren,
                entity_ptr,
                format!(
                    "cannot despawn entity '{entity}' with cascade=false while child entities exist: [{}]",
                    child_list.join(", ")
                ),
            )
            .with_entity(entity.to_owned())
            .with_hint(
                "set 'cascade': true to despawn the entire descendant subtree or reparent/despawn children first",
            ));
        }

        let loaded_scene = staged
            .scenes
            .get_mut(&scene_dir)
            .expect("verified target scene exists");
        let layer_doc = loaded_scene
            .layers
            .get_mut(&target_layer_name)
            .expect("verified target layer exists");
        layer_doc.entities.retain(|e| e.id != entity);
        touched_files.insert(canonical_layer_file_path(&scene_dir, &target_layer_name));
        return Ok(());
    }

    // `cascade == true`: collect `entity` and all transitive descendants across ALL scene layers.
    let mut to_remove = BTreeSet::new();
    let mut stack = vec![entity.to_owned()];
    while let Some(cur) = stack.pop() {
        if !to_remove.insert(cur.clone()) {
            continue;
        }
        if let Some(children) = hier.children_of.get(&cur) {
            for child in children {
                if !to_remove.contains(child) {
                    stack.push(child.clone());
                }
            }
        }
    }

    for rem_id in &to_remove {
        if let Some(rem_layer) = hier.entity_to_layer.get(rem_id) {
            touched_files.insert(canonical_layer_file_path(&scene_dir, rem_layer));
        }
    }

    let loaded_scene = staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists");
    for layer_doc in loaded_scene.layers.values_mut() {
        layer_doc.entities.retain(|e| !to_remove.contains(&e.id));
    }

    Ok(())
}

fn exec_reparent_entity(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    parent: Option<&str>,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let (entity_layer_name, entity_idx) =
        locate_entity_in_scene(&staged.scenes[&scene_dir], layer, entity, op_path)?;

    if let Some(new_parent_id) = parent {
        let parent_ptr = join_json_pointer(op_path, "parent");
        validate_semantic_id(new_parent_id, &parent_ptr)?;
        if new_parent_id == entity {
            return Err(SceneError::new(
                SceneErrorCode::ErrHierarchyCycle,
                parent_ptr,
                format!("entity '{entity}' cannot be reparented to itself"),
            )
            .with_entity(entity.to_owned()));
        }

        let hier = SceneHierarchyIndex::build(&staged.scenes[&scene_dir]);
        if !hier.parent_of.contains_key(new_parent_id) {
            return Err(SceneError::new(
                SceneErrorCode::ErrEntityNotFound,
                parent_ptr,
                format!(
                    "parent entity '{new_parent_id}' not found in scene '{}'",
                    staged.scenes[&scene_dir].scene.id
                ),
            )
            .with_entity(entity.to_owned()));
        }

        // Walk ancestors of `new_parent_id` across ALL layers to detect cross-layer cycles and
        // compute `new_parent_id`'s depth.
        let new_parent_depth =
            hier.ancestor_depth(new_parent_id, Some(entity), &parent_ptr, entity)?;
        let subtree_rel_depth = hier.max_relative_subtree_depth(entity);
        let resulting_max_depth = new_parent_depth + 1 + subtree_rel_depth;

        if resulting_max_depth > MAX_HIERARCHY_DEPTH {
            return Err(SceneError::new(
                SceneErrorCode::ErrHierarchyDepthExceeded,
                parent_ptr,
                format!(
                    "reparenting '{entity}' under '{new_parent_id}' results in hierarchy depth {resulting_max_depth} exceeding maximum limit ({MAX_HIERARCHY_DEPTH})"
                ),
            )
            .with_entity(entity.to_owned()));
        }
    }

    let layer_file = canonical_layer_file_path(&scene_dir, &entity_layer_name);
    let entity_spec = &mut staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists")
        .layers
        .get_mut(&entity_layer_name)
        .expect("verified target layer exists")
        .entities[entity_idx];
    entity_spec.parent = parent.map(str::to_owned);
    touched_files.insert(layer_file);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exec_add_component(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    component: &str,
    fields: &BTreeMap<String, Value>,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let (entity_layer_name, entity_idx) =
        locate_entity_in_scene(&staged.scenes[&scene_dir], layer, entity, op_path)?;

    let comp_ptr = join_json_pointer(op_path, "component");
    validate_authorable_component_name(&staged.registry, component, &comp_ptr)?;

    let mut updated_entity =
        staged.scenes[&scene_dir].layers[&entity_layer_name].entities[entity_idx].clone();

    if let Some(ref prefab_ref) = updated_entity.prefab {
        let parent_prefab =
            lookup_resolved_prefab_or_err(prefab_ref, &staged.resolved_prefabs, op_path, entity)?;
        let (_, is_active) = is_prefab_component_active(&updated_entity, parent_prefab, component);

        if is_active {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentAlreadyExists,
                comp_ptr,
                format!("component '{component}' is already active on entity '{entity}'"),
            )
            .with_entity(entity.to_owned()));
        }

        let clean_fields =
            validate_and_canonicalize_patch_fields(&staged.registry, component, fields, op_path)?;
        let mut effective_fields = staged.registry.default_component_json(component)?;
        for (k, v) in clean_fields {
            effective_fields.insert(k, v);
        }

        updated_entity.removed_components.remove(component);
        updated_entity
            .overrides
            .insert(component.to_owned(), effective_fields);
    } else {
        if updated_entity.components.contains_key(component) {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentAlreadyExists,
                comp_ptr,
                format!("component '{component}' already exists on entity '{entity}'"),
            )
            .with_entity(entity.to_owned()));
        }

        let clean_fields =
            validate_and_canonicalize_patch_fields(&staged.registry, component, fields, op_path)?;
        let mut effective_fields = staged.registry.default_component_json(component)?;
        for (k, v) in clean_fields {
            effective_fields.insert(k, v);
        }
        updated_entity
            .components
            .insert(component.to_owned(), effective_fields);
    }

    let minimized = minimize_entity_at_path(
        &updated_entity,
        op_path,
        &staged.resolved_prefabs,
        &staged.registry,
    )?;

    staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists")
        .layers
        .get_mut(&entity_layer_name)
        .expect("verified target layer exists")
        .entities[entity_idx] = minimized;
    touched_files.insert(canonical_layer_file_path(&scene_dir, &entity_layer_name));

    Ok(())
}

fn exec_remove_component(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    component: &str,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let (entity_layer_name, entity_idx) =
        locate_entity_in_scene(&staged.scenes[&scene_dir], layer, entity, op_path)?;

    let comp_ptr = join_json_pointer(op_path, "component");
    validate_authorable_component_name(&staged.registry, component, &comp_ptr)?;

    let mut updated_entity =
        staged.scenes[&scene_dir].layers[&entity_layer_name].entities[entity_idx].clone();

    if let Some(ref prefab_ref) = updated_entity.prefab {
        let parent_prefab =
            lookup_resolved_prefab_or_err(prefab_ref, &staged.resolved_prefabs, op_path, entity)?;
        let (in_parent, is_active) =
            is_prefab_component_active(&updated_entity, parent_prefab, component);

        if !is_active {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentNotPresent,
                comp_ptr,
                format!("component '{component}' is not present on entity '{entity}'"),
            )
            .with_entity(entity.to_owned()));
        }

        if in_parent {
            updated_entity
                .removed_components
                .insert(component.to_owned());
        }
        updated_entity.overrides.remove(component);
    } else {
        if !updated_entity.components.contains_key(component) {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentNotPresent,
                comp_ptr,
                format!("component '{component}' is not present on entity '{entity}'"),
            )
            .with_entity(entity.to_owned()));
        }
        updated_entity.components.remove(component);
    }

    let minimized = minimize_entity_at_path(
        &updated_entity,
        op_path,
        &staged.resolved_prefabs,
        &staged.registry,
    )?;

    staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists")
        .layers
        .get_mut(&entity_layer_name)
        .expect("verified target layer exists")
        .entities[entity_idx] = minimized;
    touched_files.insert(canonical_layer_file_path(&scene_dir, &entity_layer_name));

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exec_update_component(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    component: &str,
    fields: &BTreeMap<String, Value>,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let (entity_layer_name, entity_idx) =
        locate_entity_in_scene(&staged.scenes[&scene_dir], layer, entity, op_path)?;

    let comp_ptr = join_json_pointer(op_path, "component");
    validate_authorable_component_name(&staged.registry, component, &comp_ptr)?;

    let mut updated_entity =
        staged.scenes[&scene_dir].layers[&entity_layer_name].entities[entity_idx].clone();

    if let Some(ref prefab_ref) = updated_entity.prefab {
        let parent_prefab =
            lookup_resolved_prefab_or_err(prefab_ref, &staged.resolved_prefabs, op_path, entity)?;
        let (_, is_active) = is_prefab_component_active(&updated_entity, parent_prefab, component);

        if !is_active {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentNotPresent,
                comp_ptr,
                format!("component '{component}' is not active on entity '{entity}'"),
            )
            .with_entity(entity.to_owned()));
        }

        let clean_fields =
            validate_and_canonicalize_patch_fields(&staged.registry, component, fields, op_path)?;
        let resolved = resolve_entity_at_path(
            &updated_entity,
            &entity_layer_name,
            op_path,
            &staged.resolved_prefabs,
            &staged.registry,
        )?;
        let mut cur_fields = resolved
            .components
            .get(component)
            .expect("verified component is active")
            .clone();
        for (k, v) in clean_fields {
            cur_fields.insert(k, v);
        }
        updated_entity
            .overrides
            .insert(component.to_owned(), cur_fields);
    } else {
        if !updated_entity.components.contains_key(component) {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentNotPresent,
                comp_ptr,
                format!("component '{component}' is not present on entity '{entity}'"),
            )
            .with_entity(entity.to_owned()));
        }

        let clean_fields =
            validate_and_canonicalize_patch_fields(&staged.registry, component, fields, op_path)?;
        let mut resolved = resolve_entity_at_path(
            &updated_entity,
            &entity_layer_name,
            op_path,
            &staged.resolved_prefabs,
            &staged.registry,
        )?;
        let cur_fields = resolved
            .components
            .get_mut(component)
            .expect("verified component exists");
        for (k, v) in clean_fields {
            cur_fields.insert(k, v);
        }
        updated_entity.components = resolved.components;
    }

    let minimized = minimize_entity_at_path(
        &updated_entity,
        op_path,
        &staged.resolved_prefabs,
        &staged.registry,
    )?;

    staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists")
        .layers
        .get_mut(&entity_layer_name)
        .expect("verified target layer exists")
        .entities[entity_idx] = minimized;
    touched_files.insert(canonical_layer_file_path(&scene_dir, &entity_layer_name));

    Ok(())
}

fn lookup_resolved_prefab_or_err<'a>(
    prefab_ref: &str,
    resolved_prefabs: &'a BTreeMap<String, ResolvedPrefab>,
    op_path: &str,
    entity_id: &str,
) -> SceneResult<&'a ResolvedPrefab> {
    lookup_resolved_prefab(prefab_ref, resolved_prefabs).ok_or_else(|| {
        SceneError::new(
            SceneErrorCode::ErrPrefabNotFound,
            join_json_pointer(op_path, "entity"),
            format!("prefab '{prefab_ref}' referenced by entity '{entity_id}' not found"),
        )
        .with_entity(entity_id.to_owned())
    })
}

fn locate_prefab_path(
    prefabs: &BTreeMap<String, PrefabDocument>,
    prefab_ref: &str,
    json_path: &str,
) -> SceneResult<String> {
    validate_prefab_ref(prefab_ref, json_path)?;
    if prefabs.contains_key(prefab_ref) {
        return Ok(prefab_ref.to_owned());
    }
    let matches: Vec<&str> = prefabs
        .iter()
        .filter_map(|(path, doc)| (doc.id == prefab_ref).then_some(path.as_str()))
        .collect();
    match matches.as_slice() {
        [single] => Ok((*single).to_owned()),
        [] => Err(SceneError::new(
            SceneErrorCode::ErrPrefabNotFound,
            json_path,
            format!("prefab '{prefab_ref}' not found in workspace"),
        )),
        many => Err(SceneError::new(
            SceneErrorCode::ErrPrefabNotFound,
            json_path,
            format!("prefab id '{prefab_ref}' is ambiguous"),
        )
        .with_hint(format!(
            "prefab id '{prefab_ref}' matches multiple files ({}); reference by explicit relative path",
            many.join(", ")
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_update_prefab(
    staged: &mut ProjectWorkspace,
    op_path: &str,
    prefab_ref: &str,
    extends: &Option<Option<String>>,
    set_components: &ComponentMap,
    remove_components: &BTreeSet<String>,
    assets_patch: Option<&AssetBindingsPatch>,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let prefab_ptr = join_json_pointer(op_path, "prefab");
    let target_prefab_path = locate_prefab_path(&staged.prefabs, prefab_ref, &prefab_ptr)?;

    // Validate `set_components` and `remove_components` before mutating the prefab document.
    let set_comps_ptr = join_json_pointer(op_path, "set_components");
    if set_components.contains_key(Parent::NAME) {
        return Err(derived_parent_component_error(join_json_pointer(
            &set_comps_ptr,
            Parent::NAME,
        )));
    }
    let canonical_set = staged
        .registry
        .validate_and_canonicalize_component_map(set_components, &set_comps_ptr)?;

    let remove_comps_ptr = join_json_pointer(op_path, "remove_components");
    if remove_components.contains(Parent::NAME) {
        return Err(derived_parent_component_error(remove_comps_ptr));
    }
    for comp_name in remove_components {
        if staged.registry.get(comp_name).is_none() {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnknownComponent,
                &remove_comps_ptr,
                format!("unknown component '{comp_name}' in remove_components"),
            )
            .with_hint(staged.registry.known_components_hint()));
        }
    }
    for comp_name in remove_components {
        if set_components.contains_key(comp_name) {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                &remove_comps_ptr,
                format!(
                    "component '{comp_name}' cannot appear in both 'set_components' and 'remove_components'"
                ),
            ));
        }
    }

    // Resolve `extends` update and verify parent prefab existence / cycle-freedom up front so
    // `extends`-specific failures carry the exact `/ops/<idx>/extends` pointer.
    let extends_ptr = join_json_pointer(op_path, "extends");
    let target_id = staged.prefabs[&target_prefab_path].id.clone();

    let effective_extends: Option<String> = match extends {
        None => staged.prefabs[&target_prefab_path].extends.clone(),
        Some(None) => None,
        Some(Some(new_parent_ref)) => {
            validate_prefab_ref(new_parent_ref, &extends_ptr)?;
            if new_parent_ref == &target_id || new_parent_ref == &target_prefab_path {
                return Err(SceneError::new(
                    SceneErrorCode::ErrPrefabCycle,
                    extends_ptr,
                    format!("prefab '{target_id}' cannot extend itself"),
                )
                .with_file(target_prefab_path));
            }
            let parent_path = locate_prefab_path(&staged.prefabs, new_parent_ref, &extends_ptr)?;
            let parent_resolved = &staged.resolved_prefabs[&parent_path];
            if parent_resolved
                .inheritance_chain
                .iter()
                .any(|anc| anc == &target_prefab_path)
            {
                return Err(SceneError::new(
                    SceneErrorCode::ErrPrefabCycle,
                    extends_ptr,
                    format!(
                        "setting prefab '{target_id}' extends to '{new_parent_ref}' creates a prefab inheritance cycle"
                    ),
                )
                .with_file(target_prefab_path));
            }
            Some(new_parent_ref.clone())
        }
    };

    let (parent_comps, parent_assets): (Option<ComponentMap>, Option<EntityAssetBindings>) =
        match effective_extends {
            Some(ref parent_ref) => {
                let err_ptr = if extends.is_some() {
                    &extends_ptr
                } else {
                    &prefab_ptr
                };
                let parent_path = locate_prefab_path(&staged.prefabs, parent_ref, err_ptr)?;
                let resolved_parent = &staged.resolved_prefabs[&parent_path];
                (
                    Some(resolved_parent.components.clone()),
                    Some(resolved_parent.assets.clone()),
                )
            }
            None => (None, None),
        };

    // Snapshot pre-op resolved parent components for all dependent prefabs and cross-scene
    // prefab-instance entities so removing an ancestor component cannot silently convert
    // orphaned field overrides into locally added components filled with schema defaults.
    let mut before_prefab_parent_comps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (p_path, p_doc) in &staged.prefabs {
        if let Some(ref parent_ref) = p_doc.extends {
            if let Some(parent_resolved) =
                lookup_resolved_prefab(parent_ref, &staged.resolved_prefabs)
            {
                before_prefab_parent_comps.insert(
                    p_path.clone(),
                    parent_resolved.components.keys().cloned().collect(),
                );
            }
        }
    }

    let mut before_entity_parent_comps: BTreeMap<(String, String, String), BTreeSet<String>> =
        BTreeMap::new();
    for (s_dir, loaded_scene) in &staged.scenes {
        for (layer_name, layer_doc) in &loaded_scene.layers {
            for entity_spec in &layer_doc.entities {
                if let Some(ref prefab_ref) = entity_spec.prefab {
                    if let Some(parent_resolved) =
                        lookup_resolved_prefab(prefab_ref, &staged.resolved_prefabs)
                    {
                        before_entity_parent_comps.insert(
                            (s_dir.clone(), layer_name.clone(), entity_spec.id.clone()),
                            parent_resolved.components.keys().cloned().collect(),
                        );
                    }
                }
            }
        }
    }

    // Mutate `staged.prefabs[&target_prefab_path]`.
    {
        let prefab_doc = staged
            .prefabs
            .get_mut(&target_prefab_path)
            .expect("verified target prefab exists");
        prefab_doc.extends = effective_extends;
        if prefab_doc.extends.is_none() {
            prefab_doc.removed_components.clear();
            prefab_doc.assets.cleared.clear();
        }

        for (comp_name, field_map) in canonical_set {
            if prefab_doc.removed_components.remove(&comp_name) {
                let mut full_fields = staged.registry.default_component_json(&comp_name)?;
                for (k, v) in field_map {
                    full_fields.insert(k, v);
                }
                prefab_doc.components.insert(comp_name, full_fields);
            } else {
                let entry = prefab_doc.components.entry(comp_name).or_default();
                for (k, v) in field_map {
                    entry.insert(k, v);
                }
            }
        }

        for comp_name in remove_components {
            let in_parent = parent_comps
                .as_ref()
                .is_some_and(|p| p.contains_key(comp_name));
            let is_removed = prefab_doc.removed_components.contains(comp_name);
            let in_local = prefab_doc.components.contains_key(comp_name);
            let is_active = (in_parent && !is_removed) || (!in_parent && in_local);

            if !is_active {
                return Err(SceneError::new(
                    SceneErrorCode::ErrComponentNotPresent,
                    &remove_comps_ptr,
                    format!(
                        "cannot remove component '{comp_name}' from prefab '{}': component is not active",
                        prefab_doc.id
                    ),
                )
                .with_file(target_prefab_path.clone()));
            }

            prefab_doc.components.remove(comp_name);
            if in_parent {
                prefab_doc.removed_components.insert(comp_name.clone());
            }
        }

        if let Some(patch_assets) = assets_patch {
            let assets_ptr = join_json_pointer(op_path, "assets");
            let mut effective_assets = match &parent_assets {
                Some(p) => EntityAssetBindings::inherit_from(p, &prefab_doc.assets),
                None => prefab_doc.assets.clone(),
            };
            patch_assets
                .validate_and_apply(&mut effective_assets, &assets_ptr)
                .map_err(|e| e.with_file_if_absent(&target_prefab_path))?;
            prefab_doc.assets = effective_assets.minimize_against_parent(parent_assets.as_ref());
        }
    }

    // Rebuild all pre-baked `ResolvedPrefab` templates immediately (catching depth overflow or
    // stale `removed_components` on any child/descendant prefab!).
    staged.rebuild_resolved_prefabs().map_err(|mut err| {
        if extends.is_some()
            && matches!(
                err.code,
                SceneErrorCode::ErrPrefabCycle
                    | SceneErrorCode::ErrPrefabDepthExceeded
                    | SceneErrorCode::ErrPrefabNotFound
            )
        {
            err.json_path.clone_from(&extends_ptr);
        } else {
            err.json_path.clone_from(&prefab_ptr);
        }
        err.with_file_if_absent(&target_prefab_path)
    })?;

    touched_files.insert(target_prefab_path.clone());

    // Reject orphaned field overrides in dependent prefabs when an ancestor prefab removes a
    // component (via `remove_components` or changing/clearing `extends`).
    for (p_path, p_doc) in &staged.prefabs {
        if p_path == &target_prefab_path {
            continue;
        }
        let Some(ref parent_ref) = p_doc.extends else {
            continue;
        };
        let Some(before_comps) = before_prefab_parent_comps.get(p_path) else {
            continue;
        };
        let after_comps: BTreeSet<&str> =
            lookup_resolved_prefab(parent_ref, &staged.resolved_prefabs)
                .map(|r| r.components.keys().map(String::as_str).collect())
                .unwrap_or_default();
        for comp_name in before_comps {
            if !after_comps.contains(comp_name.as_str()) && p_doc.components.contains_key(comp_name)
            {
                return Err(SceneError::new(
                    SceneErrorCode::ErrComponentNotPresent,
                    join_json_pointer(op_path, "prefab"),
                    format!(
                        "update_prefab removed ancestor component '{comp_name}', leaving orphaned field override in dependent prefab '{p_path}'"
                    ),
                )
                .with_file(p_path.clone()));
            }
        }
    }

    // Re-minimize all prefabs so differential overrides stay canonical across the prefab hierarchy.
    let prefab_paths: Vec<String> = staged.prefabs.keys().cloned().collect();
    for p_path in prefab_paths {
        let min_doc = minimize_prefab(
            &staged.prefabs[&p_path],
            &staged.resolved_prefabs,
            &staged.registry,
        )
        .map_err(|mut err| {
            err.json_path.clone_from(&prefab_ptr);
            err.with_file_if_absent(&p_path)
        })?;
        let cur_doc = staged
            .prefabs
            .get_mut(&p_path)
            .expect("prefab key collected from staged.prefabs");
        if *cur_doc != min_doc {
            *cur_doc = min_doc;
            touched_files.insert(p_path);
        }
    }

    // Rev 1 Cross-Scene Blast Radius: reject orphaned field overrides and validate/re-minimize
    // ALL prefab-instance entities across EVERY scene in `staged.scenes` (not just the patched or
    // entry scene!).
    for (s_dir, loaded_scene) in &mut staged.scenes {
        for (layer_name, layer_doc) in &mut loaded_scene.layers {
            let layer_file = canonical_layer_file_path(s_dir, layer_name);
            for entity_spec in &mut layer_doc.entities {
                let Some(ref prefab_ref) = entity_spec.prefab else {
                    continue;
                };
                if let Some(before_comps) = before_entity_parent_comps.get(&(
                    s_dir.clone(),
                    layer_name.clone(),
                    entity_spec.id.clone(),
                )) {
                    let after_comps: BTreeSet<&str> =
                        lookup_resolved_prefab(prefab_ref, &staged.resolved_prefabs)
                            .map(|r| r.components.keys().map(String::as_str).collect())
                            .unwrap_or_default();
                    for comp_name in before_comps {
                        if !after_comps.contains(comp_name.as_str())
                            && entity_spec.overrides.contains_key(comp_name)
                        {
                            return Err(SceneError::new(
                                SceneErrorCode::ErrComponentNotPresent,
                                join_json_pointer(op_path, "prefab"),
                                format!(
                                    "update_prefab removed ancestor component '{comp_name}', leaving orphaned field override on entity '{}' in '{layer_file}'",
                                    entity_spec.id
                                ),
                            )
                            .with_file(layer_file)
                            .with_entity(entity_spec.id.clone()));
                        }
                    }
                }
                let min_entity = minimize_entity_at_path(
                    entity_spec,
                    op_path,
                    &staged.resolved_prefabs,
                    &staged.registry,
                )
                .map_err(|mut err| {
                    err.json_path.clone_from(&prefab_ptr);
                    err.file = Some(layer_file.clone());
                    err.entity = Some(entity_spec.id.clone());
                    err
                })?;
                if *entity_spec != min_entity {
                    *entity_spec = min_entity;
                    touched_files.insert(layer_file.clone());
                }
            }
        }
    }

    Ok(())
}

fn exec_update_assets(
    staged: &mut ProjectWorkspace,
    patch_scene: Option<&str>,
    op_path: &str,
    layer: Option<&str>,
    entity: &str,
    assets_patch: &AssetBindingsPatch,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let scene_dir = resolve_target_scene_dir(staged, patch_scene)?;
    let (entity_layer_name, entity_idx) =
        locate_entity_in_scene(&staged.scenes[&scene_dir], layer, entity, op_path)?;

    let mut updated_entity =
        staged.scenes[&scene_dir].layers[&entity_layer_name].entities[entity_idx].clone();

    let parent_assets: Option<&EntityAssetBindings> = updated_entity
        .prefab
        .as_deref()
        .and_then(|prefab_ref| lookup_resolved_prefab(prefab_ref, &staged.resolved_prefabs))
        .map(|resolved_prefab| &resolved_prefab.assets);

    let mut effective_assets = match parent_assets {
        Some(p) => EntityAssetBindings::inherit_from(p, &updated_entity.assets),
        None => updated_entity.assets.clone(),
    };

    let assets_ptr = join_json_pointer(op_path, "assets");
    assets_patch
        .validate_and_apply(&mut effective_assets, &assets_ptr)
        .map_err(|e| e.with_entity_if_absent(entity))?;

    updated_entity.assets = effective_assets.minimize_against_parent(parent_assets);

    let minimized = minimize_entity_at_path(
        &updated_entity,
        op_path,
        &staged.resolved_prefabs,
        &staged.registry,
    )?;

    staged
        .scenes
        .get_mut(&scene_dir)
        .expect("verified target scene exists")
        .layers
        .get_mut(&entity_layer_name)
        .expect("verified target layer exists")
        .entities[entity_idx] = minimized;
    touched_files.insert(canonical_layer_file_path(&scene_dir, &entity_layer_name));

    Ok(())
}

struct UiNodeMutation<'a> {
    visible: Option<bool>,
    interactive: Option<bool>,
    modal: Option<bool>,
    focusable: Option<bool>,
    z_index: &'a Option<Option<i32>>,
    tab_index: &'a Option<Option<i32>>,
    text: &'a Option<Option<UiTextSpec>>,
    style: Option<&'a UiStyleSpec>,
    focus_neighbors: Option<&'a FocusNeighborsSpec>,
    add_child: Option<&'a UiNodeSpec>,
    remove_child: Option<&'a str>,
}

fn find_ui_node_mut<'a>(root: &'a mut UiNodeSpec, target_id: &str) -> Option<&'a mut UiNodeSpec> {
    let mut stack = vec![root];
    while let Some(current) = stack.pop() {
        if current.id == target_id {
            return Some(current);
        }
        for child in current.children.iter_mut().rev() {
            stack.push(child);
        }
    }
    None
}

fn exec_update_ui_node(
    staged: &mut ProjectWorkspace,
    op_path: &str,
    ui_path: &str,
    node_id: &str,
    mutation: UiNodeMutation<'_>,
    touched_files: &mut BTreeSet<String>,
) -> SceneResult<()> {
    let ui_ptr = join_json_pointer(op_path, "ui");
    let _ = validate_relative_path(ui_path, &ui_ptr)?;

    let node_ptr = join_json_pointer(op_path, "node");
    if node_id.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrSchemaValidation,
            node_ptr,
            "target UI node identifier must not be empty",
        ));
    }

    let Some(mut updated_doc) = staged.ui_docs.get(ui_path).cloned() else {
        return Err(SceneError::new(
            SceneErrorCode::ErrUiNotFound,
            ui_ptr,
            format!("UI document '{ui_path}' not found in workspace"),
        )
        .with_file(ui_path.to_owned()));
    };

    {
        let Some(target_node) = find_ui_node_mut(&mut updated_doc.root, node_id) else {
            return Err(SceneError::new(
                SceneErrorCode::ErrUiNodeNotFound,
                node_ptr,
                format!("UI node '{node_id}' not found in '{ui_path}'"),
            )
            .with_file(ui_path.to_owned()));
        };

        if let Some(v) = mutation.visible {
            target_node.visible = v;
        }
        if let Some(v) = mutation.interactive {
            target_node.interactive = v;
        }
        if let Some(v) = mutation.modal {
            target_node.modal = v;
        }
        if let Some(v) = mutation.focusable {
            target_node.focusable = v;
        }
        if let Some(ref z) = *mutation.z_index {
            target_node.z_index = *z;
        }
        if let Some(ref t) = *mutation.tab_index {
            target_node.tab_index = *t;
        }
        if let Some(ref txt) = *mutation.text {
            target_node.text.clone_from(txt);
        }
        if let Some(st) = mutation.style {
            target_node.style = st.clone();
        }
        if let Some(fn_spec) = mutation.focus_neighbors {
            target_node.focus_neighbors = fn_spec.clone();
        }
        if let Some(child_id) = mutation.remove_child {
            let Some(pos) = target_node.children.iter().position(|c| c.id == child_id) else {
                return Err(SceneError::new(
                    SceneErrorCode::ErrUiNodeNotFound,
                    join_json_pointer(op_path, "remove_child"),
                    format!(
                        "direct child UI node '{child_id}' not found under node '{node_id}' in '{ui_path}'"
                    ),
                )
                .with_file(ui_path.to_owned()));
            };
            target_node.children.remove(pos);
        }
        if let Some(new_child) = mutation.add_child {
            target_node.children.push(new_child.clone());
        }
    }

    // Semantic UI tree validation (unique non-empty IDs, MAX_UI_DEPTH, styles, text, focus_neighbors).
    updated_doc.validate().map_err(|sim_err| {
        SceneError::new(
            SceneErrorCode::ErrUiValidation,
            op_path,
            format!("UI document '{ui_path}' failed validation: {sim_err}"),
        )
        .with_file(ui_path.to_owned())
    })?;

    // Canonicalize `-0.0 -> +0.0` and validate against `SchemaKind::Ui`.
    let clean_json = updated_doc.to_canonical_json().map_err(|sim_err| {
        SceneError::new(
            SceneErrorCode::ErrUiValidation,
            op_path,
            format!("UI document '{ui_path}' failed canonicalization: {sim_err}"),
        )
        .with_file(ui_path.to_owned())
    })?;
    let clean_doc = UiDocument::from_json_str(&clean_json).map_err(|sim_err| {
        SceneError::new(
            SceneErrorCode::ErrUiValidation,
            op_path,
            format!("UI document '{ui_path}' failed re-parse: {sim_err}"),
        )
        .with_file(ui_path.to_owned())
    })?;
    let canonical_val = to_canonical_value(&clean_doc)
        .map_err(|err| err.prefix_json_path(op_path).with_file(ui_path.to_owned()))?;
    staged
        .schemas
        .validate_value(SchemaKind::Ui, &canonical_val)
        .map_err(|err| err.prefix_json_path(op_path).with_file(ui_path.to_owned()))?;

    staged.ui_docs.insert(ui_path.to_owned(), clean_doc);
    touched_files.insert(ui_path.to_owned());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tethys_sim::UiDimension;

    fn build_multi_scene_workspace_files() -> BTreeMap<String, String> {
        BTreeMap::from([
            (
                "project.toml".to_owned(),
                r#"
schema_version = 1
name = "patch_test_project"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true
"#
                .to_owned(),
            ),
            (
                "schemas/components.json".to_owned(),
                r#"{
  "schema_version": 1,
  "components": {
    "Health": {
      "fields": [
        { "name": "hp", "type": "f32", "default": 100.0 },
        { "name": "armor", "type": "u16", "default": 5 }
      ]
    },
    "QuestTag": {
      "fields": [
        { "name": "stage", "type": "u32", "default": 1 }
      ]
    }
  }
}"#
                .to_owned(),
            ),
            (
                "prefabs/actor_base.prefab.json".to_owned(),
                r#"{
  "schema_version": 1,
  "id": "actor_base",
  "components": {
    "Collider": {},
    "Health": { "hp": 50.0, "armor": 10 },
    "RigidBody": {},
    "Transform3D": { "scale": [2.0, 2.0, 2.0] }
  }
}"#
                .to_owned(),
            ),
            (
                "prefabs/goblin.prefab.json".to_owned(),
                r#"{
  "schema_version": 1,
  "id": "goblin",
  "extends": "prefabs/actor_base.prefab.json",
  "components": {
    "Health": { "hp": 35.0 }
  }
}"#
                .to_owned(),
            ),
            (
                "ui/hud.ui.json".to_owned(),
                r#"{
  "schema_version": 1,
  "root": {
    "id": "root",
    "children": [
      {
        "id": "hp_label",
        "text": { "content": "HP: 100", "font_size": 16.0 }
      }
    ]
  }
}"#
                .to_owned(),
            ),
            (
                "ui/pause.ui.json".to_owned(),
                r#"{
  "schema_version": 1,
  "root": {
    "id": "root",
    "visible": false,
    "children": [
      {
        "id": "btn_resume",
        "focusable": true,
        "interactive": true,
        "focus_neighbors": { "down": "btn_quit" }
      },
      {
        "id": "btn_quit",
        "focusable": true,
        "interactive": true,
        "focus_neighbors": { "up": "btn_resume" }
      }
    ]
  }
}"#
                .to_owned(),
            ),
            (
                "scenes/level_01/scene.json".to_owned(),
                r#"{
  "schema_version": 1,
  "id": "level_01",
  "camera": {
    "projection": "perspective",
    "pos": [0.0, 5.0, 10.0],
    "target": [0.0, 0.0, 0.0]
  },
  "layers": [
    "scenes/level_01/layers/geometry.layer.json",
    "scenes/level_01/layers/gameplay.layer.json"
  ],
  "ui": ["ui/hud.ui.json", "ui/pause.ui.json"]
}"#
                .to_owned(),
            ),
            (
                "scenes/level_01/layers/geometry.layer.json".to_owned(),
                r#"{
  "schema_version": 1,
  "name": "geometry",
  "entities": [
    {
      "id": "platform_01",
      "components": {
        "Collider": {},
        "Transform3D": {}
      }
    },
    {
      "id": "pillar_old",
      "components": {
        "Transform3D": { "pos": [9.0, 0.0, 0.0] }
      }
    }
  ]
}"#
                .to_owned(),
            ),
            (
                "scenes/level_01/layers/gameplay.layer.json".to_owned(),
                r#"{
  "schema_version": 1,
  "name": "gameplay",
  "entities": [
    {
      "id": "hero",
      "components": {
        "Health": { "hp": 100.0, "armor": 8 },
        "Transform3D": { "pos": [0.0, 1.0, 0.0] }
      }
    },
    {
      "id": "goblin_01",
      "prefab": "prefabs/goblin.prefab.json",
      "overrides": {
        "Transform3D": { "pos": [4.0, 0.0, 0.0] }
      }
    }
  ]
}"#
                .to_owned(),
            ),
            (
                "scenes/level_02/scene.json".to_owned(),
                r#"{
  "schema_version": 1,
  "id": "level_02",
  "camera": {
    "projection": "perspective",
    "pos": [0.0, 10.0, 20.0],
    "target": [0.0, 0.0, 0.0]
  },
  "layers": [
    "scenes/level_02/layers/main.layer.json"
  ],
  "ui": ["ui/hud.ui.json"]
}"#
                .to_owned(),
            ),
            (
                "scenes/level_02/layers/main.layer.json".to_owned(),
                r#"{
  "schema_version": 1,
  "name": "main",
  "entities": [
    {
      "id": "guard_02",
      "prefab": "prefabs/goblin.prefab.json",
      "removed_components": ["RigidBody"]
    }
  ]
}"#
                .to_owned(),
            ),
        ])
    }

    #[test]
    fn all_eight_ops_succeed_in_multi_op_transaction_and_advance_revision_hash() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();
        let initial_rev = ws.revision_hash().unwrap();

        // Exercise RFC-003 §2 wire format (omitting `schema_version`) with all 8 canonical ops.
        let patch_val = json!({
            "base_rev": initial_rev,
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "prefab": "prefabs/actor_base.prefab.json",
                    "overrides": {
                        "Transform3D": { "pos": [12.0, 0.0, -0.0] }
                    }
                },
                {
                    "op": "despawn_entity",
                    "layer": "geometry",
                    "entity": "pillar_old"
                },
                {
                    "op": "add_component",
                    "entity": "hero",
                    "component": "QuestTag",
                    "fields": { "stage": 3 }
                },
                {
                    "op": "remove_component",
                    "entity": "platform_01",
                    "component": "Collider"
                },
                {
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "hero",
                    "component": "Transform3D",
                    "fields": { "pos": [1.5, 2.0, 0.0] }
                },
                {
                    "op": "reparent_entity",
                    "entity": "door_14",
                    "parent": "platform_01"
                },
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/goblin.prefab.json",
                    "set_components": {
                        "Health": { "hp": 42.0 }
                    }
                },
                {
                    "op": "update_ui_node",
                    "ui": "ui/hud.ui.json",
                    "node": "hp_label",
                    "z_index": 5,
                    "text": { "content": "HP: 120", "font_size": 18.0 },
                    "add_child": { "id": "hp_icon" }
                }
            ]
        });
        let patch_str = serde_json::to_string(&patch_val).unwrap();

        // Verify ScenePatch parser + canonical JSON round-trip.
        let parsed = ScenePatch::from_json_str(&patch_str, &ws.schemas).unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.ops.len(), 8);
        let canonical_patch_json = parsed.to_canonical_json().unwrap();
        let reparsed = ScenePatch::from_json_str(&canonical_patch_json, &ws.schemas).unwrap();
        assert_eq!(reparsed, parsed);

        let receipt = ws.apply_patch_json(&patch_str).unwrap();
        assert_eq!(receipt.prev_rev, initial_rev);
        assert_ne!(receipt.new_rev, initial_rev);
        assert_eq!(receipt.new_rev, ws.revision_hash().unwrap());
        assert_eq!(receipt.applied_ops, 8);
        assert_eq!(
            receipt.touched_files,
            BTreeSet::from([
                "prefabs/goblin.prefab.json".to_owned(),
                "scenes/level_01/layers/gameplay.layer.json".to_owned(),
                "scenes/level_01/layers/geometry.layer.json".to_owned(),
                "ui/hud.ui.json".to_owned(),
            ])
        );

        // Verify resulting workspace state.
        let lvl1 = &ws.scenes["scenes/level_01"];
        assert!(
            !lvl1.layers["geometry"]
                .entities
                .iter()
                .any(|e| e.id == "pillar_old")
        );
        let platform = lvl1.layers["geometry"]
            .entities
            .iter()
            .find(|e| e.id == "platform_01")
            .unwrap();
        assert!(!platform.components.contains_key("Collider"));

        let door = lvl1.layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "door_14")
            .unwrap();
        assert_eq!(door.parent.as_deref(), Some("platform_01"));
        assert_eq!(
            door.overrides["Transform3D"]["pos"],
            json!([12.0, 0.0, 0.0])
        );

        let hero = lvl1.layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "hero")
            .unwrap();
        assert_eq!(hero.components["QuestTag"]["stage"], json!(3));
        assert_eq!(
            hero.components["Transform3D"]["pos"],
            json!([1.5, 2.0, 0.0])
        );

        assert_eq!(
            ws.resolved_prefabs["prefabs/goblin.prefab.json"].components["Health"]["hp"],
            json!(42.0)
        );
        let hud_label = &ws.ui_docs["ui/hud.ui.json"].root.children[0];
        assert_eq!(hud_label.z_index, Some(5));
        assert_eq!(hud_label.text.as_ref().unwrap().content, "HP: 120");
        assert_eq!(hud_label.children.len(), 1);
        assert_eq!(hud_label.children[0].id, "hp_icon");
    }

    #[test]
    fn atomic_rollback_when_op_3_fails_preserves_workspace_bit_for_bit() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();
        let snapshot_files = ws.serialize_canonical_files().unwrap();
        let snapshot_resolved_prefabs = ws.resolved_prefabs.clone();
        let snapshot_rev = ws.revision_hash().unwrap();

        // Op 0 spawns an entity, Op 1 updates a prefab, Op 2 fails (missing target entity).
        let failing_patch = json!({
            "base_rev": snapshot_rev,
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "temp_chest",
                    "components": {
                        "Transform3D": { "pos": [3.0, 0.0, 0.0] }
                    }
                },
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/goblin.prefab.json",
                    "set_components": {
                        "Health": { "hp": 999.0 }
                    }
                },
                {
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "does_not_exist",
                    "component": "Transform3D",
                    "fields": { "pos": [0.0, 0.0, 0.0] }
                }
            ]
        });

        let err = ws
            .apply_patch_json(&serde_json::to_string(&failing_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrEntityNotFound);
        assert_eq!(err.json_path, "/ops/2/entity");

        // Workspace files, resolved_prefabs, and revision_hash must be 100% bit-for-bit identical!
        assert_eq!(ws.serialize_canonical_files().unwrap(), snapshot_files);
        assert_eq!(ws.resolved_prefabs, snapshot_resolved_prefabs);
        assert_eq!(ws.revision_hash().unwrap(), snapshot_rev);
    }

    #[test]
    fn single_layer_vs_multi_layer_spawn_entity_layer_requirement() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();

        // 1. Multi-layer scene (`scenes/level_01` has 2 layers): omitting `layer` MUST fail with
        //    `ERR_LAYER_NOT_FOUND` at `/ops/0/layer`.
        let missing_layer_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "entity": "ambiguous_spawn",
                    "components": { "Transform3D": {} }
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&missing_layer_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrLayerNotFound);
        assert_eq!(err.json_path, "/ops/0/layer");

        // Unknown explicit layer also fails with `ERR_LAYER_NOT_FOUND` at `/ops/0/layer`.
        let bad_layer_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "nonexistent_layer",
                    "entity": "ambiguous_spawn",
                    "components": { "Transform3D": {} }
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&bad_layer_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrLayerNotFound);
        assert_eq!(err.json_path, "/ops/0/layer");

        // Duplicate entity ID across a DIFFERENT layer of the same scene fails with
        // `ERR_DUPLICATE_ENTITY_ID` at `/ops/0/entity`.
        let cross_layer_dup = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "platform_01",
                    "components": { "Transform3D": {} }
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&cross_layer_dup).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrDuplicateEntityId);
        assert_eq!(err.json_path, "/ops/0/entity");

        // 2. Single-layer scene (`level_02` has 1 layer `"main"`): omitting `layer` defaults cleanly
        //    to `"main"` and keeps `entities` sorted lexicographically by `id`.
        let single_layer_ok = json!({
            "scene": "level_02",
            "ops": [
                {
                    "op": "spawn_entity",
                    "entity": "altar_01",
                    "components": { "Transform3D": {} }
                }
            ]
        });
        let receipt = ws
            .apply_patch_json(&serde_json::to_string(&single_layer_ok).unwrap())
            .unwrap();
        assert_eq!(
            receipt.touched_files,
            BTreeSet::from(["scenes/level_02/layers/main.layer.json".to_owned()])
        );
        let ids: Vec<&str> = ws.scenes["scenes/level_02"].layers["main"]
            .entities
            .iter()
            .map(|e| e.id.as_str())
            .collect();
        assert_eq!(ids, vec!["altar_01", "guard_02"]);
    }

    #[test]
    fn cross_layer_reparent_cycle_rejection_and_despawn_cascade_semantics() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();

        // Build cross-layer chain: `platform_01` (geometry) -> `hero` (gameplay) -> `pillar_old` (geometry).
        let setup_chain = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "reparent_entity",
                    "entity": "hero",
                    "parent": "platform_01"
                },
                {
                    "op": "reparent_entity",
                    "entity": "pillar_old",
                    "parent": "hero"
                }
            ]
        });
        ws.apply_patch_json(&serde_json::to_string(&setup_chain).unwrap())
            .unwrap();

        // 1. Cross-layer cycle attempt (`platform_01` -> `pillar_old`) MUST fail with
        //    `ERR_HIERARCHY_CYCLE` at `/ops/0/parent`.
        let before_cycle = ws.serialize_canonical_files().unwrap();
        let cycle_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "reparent_entity",
                    "entity": "platform_01",
                    "parent": "pillar_old"
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&cycle_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrHierarchyCycle);
        assert_eq!(err.json_path, "/ops/0/parent");
        assert_eq!(ws.serialize_canonical_files().unwrap(), before_cycle);

        // Self-parent also fails with `ERR_HIERARCHY_CYCLE`.
        let self_parent = json!({
            "scene": "scenes/level_01",
            "ops": [{ "op": "reparent_entity", "entity": "hero", "parent": "hero" }]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&self_parent).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrHierarchyCycle);
        assert_eq!(err.json_path, "/ops/0/parent");

        // 2. `despawn_entity` with `cascade: false` (omitted) on `platform_01` MUST detect
        //    cross-layer child `hero` in `gameplay` layer and fail with `ERR_ENTITY_HAS_CHILDREN`!
        let non_cascade = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "despawn_entity",
                    "entity": "platform_01"
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&non_cascade).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrEntityHasChildren);
        assert_eq!(err.json_path, "/ops/0/entity");
        assert!(err.message.contains("hero"));
        assert_eq!(ws.serialize_canonical_files().unwrap(), before_cycle);

        // 3. `despawn_entity` with `cascade: true` on `platform_01` deletes `platform_01` (geometry),
        //    `hero` (gameplay), and `pillar_old` (geometry), marking BOTH layer files touched!
        let cascade_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "despawn_entity",
                    "entity": "platform_01",
                    "cascade": true
                }
            ]
        });
        let receipt = ws
            .apply_patch_json(&serde_json::to_string(&cascade_patch).unwrap())
            .unwrap();
        assert_eq!(
            receipt.touched_files,
            BTreeSet::from([
                "scenes/level_01/layers/gameplay.layer.json".to_owned(),
                "scenes/level_01/layers/geometry.layer.json".to_owned(),
            ])
        );
        let lvl1 = &ws.scenes["scenes/level_01"];
        assert!(lvl1.layers["geometry"].entities.is_empty());
        assert_eq!(lvl1.layers["gameplay"].entities.len(), 1);
        assert_eq!(lvl1.layers["gameplay"].entities[0].id, "goblin_01");
    }

    #[test]
    fn prefab_instance_component_state_machine_enforces_exact_rev1_transitions() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();

        // `goblin_01` instantiates `goblin` -> `actor_base`:
        // Resolved parent `goblin` has:
        // - Collider: {}
        // - Health: { hp: 35.0, armor: 10 } (global defaults: hp=100.0, armor=5)
        // - RigidBody: {}
        // - Transform3D: { pos: [0,0,0], rot: [0,0,0,1], scale: [2,2,2] }

        // 1. `add_component` on an already-active inherited component (`Health`) MUST fail with
        //    `ERR_COMPONENT_ALREADY_EXISTS` at `/ops/0/component`.
        let add_active = json!({
            "scene": "scenes/level_01",
            "ops": [{
                "op": "add_component",
                "entity": "goblin_01",
                "component": "Health",
                "fields": { "hp": 80.0 }
            }]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&add_active).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentAlreadyExists);
        assert_eq!(err.json_path, "/ops/0/component");

        // 2. First set an override on `Health`, then `remove_component` on inherited `Health`:
        //    MUST add `"Health"` to `removed_components` AND purge `"Health"` from `overrides`.
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "scenes/level_01",
                "ops": [
                    {
                        "op": "update_component",
                        "entity": "goblin_01",
                        "component": "Health",
                        "fields": { "hp": 99.0 }
                    },
                    {
                        "op": "remove_component",
                        "entity": "goblin_01",
                        "component": "Health"
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let goblin = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert!(goblin.removed_components.contains("Health"));
        assert!(!goblin.overrides.contains_key("Health"));

        // 3. `update_component` on removed `Health` MUST fail with `ERR_COMPONENT_NOT_PRESENT`
        //    (never silently resurrecting a removed component!).
        let update_removed = json!({
            "scene": "scenes/level_01",
            "ops": [{
                "op": "update_component",
                "entity": "goblin_01",
                "component": "Health",
                "fields": { "hp": 50.0 }
            }]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&update_removed).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/component");

        // `update_component` on missing non-inherited `QuestTag` also fails with `ERR_COMPONENT_NOT_PRESENT`.
        let update_missing = json!({
            "scene": "scenes/level_01",
            "ops": [{
                "op": "update_component",
                "entity": "goblin_01",
                "component": "QuestTag",
                "fields": { "stage": 2 }
            }]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&update_missing).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/component");

        // 4. `add_component` resurrecting removed `Health` with `{ "hp": 35.0 }`:
        //    Starts from global defaults (`hp: 100.0, armor: 5`) + `{ "hp": 35.0 }` ->
        //    `hp: 35.0` matches parent `goblin` (omitted), while `armor: 5` differs from parent
        //    `armor: 10` (retained as explicit override!), and `"Health"` leaves `removed_components`!
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "scenes/level_01",
                "ops": [{
                    "op": "add_component",
                    "entity": "goblin_01",
                    "component": "Health",
                    "fields": { "hp": 35.0 }
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let goblin = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert!(!goblin.removed_components.contains("Health"));
        assert_eq!(
            goblin.overrides["Health"],
            BTreeMap::from([("armor".to_owned(), json!(5))])
        );

        // 5. Locally added non-inherited component (`QuestTag`):
        //    `add_component` adds to `overrides`, `add_component` again fails, and `remove_component`
        //    removes from `overrides` WITHOUT adding `"QuestTag"` to `removed_components`!
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "scenes/level_01",
                "ops": [{
                    "op": "add_component",
                    "entity": "goblin_01",
                    "component": "QuestTag",
                    "fields": { "stage": 1 }
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let goblin = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert_eq!(goblin.overrides["QuestTag"], BTreeMap::new());

        let dup_local = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "scene": "scenes/level_01",
                    "ops": [{
                        "op": "add_component",
                        "entity": "goblin_01",
                        "component": "QuestTag"
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(dup_local.code, SceneErrorCode::ErrComponentAlreadyExists);

        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "scenes/level_01",
                "ops": [{
                    "op": "remove_component",
                    "entity": "goblin_01",
                    "component": "QuestTag"
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let goblin = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert!(!goblin.overrides.contains_key("QuestTag"));
        assert!(!goblin.removed_components.contains("QuestTag"));

        // 6. `update_component` resetting `Transform3D.scale` back to global default `[1, 1, 1]`
        //    preserves the explicit override because parent prefab `scale` is `[2, 2, 2]`.
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "scenes/level_01",
                "ops": [{
                    "op": "update_component",
                    "entity": "goblin_01",
                    "component": "Transform3D",
                    "fields": { "scale": [1.0, 1.0, 1.0] }
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let goblin = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert_eq!(
            goblin.overrides["Transform3D"]["scale"],
            json!([1.0, 1.0, 1.0])
        );
    }

    #[test]
    fn update_prefab_checks_cross_scene_blast_radius_cycles_and_refreshes_spawner() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();
        let snapshot_files = ws.serialize_canonical_files().unwrap();
        let snapshot_rev = ws.revision_hash().unwrap();

        // 1. In `scenes/level_02/layers/main.layer.json` (non-entry scene!), `guard_02` instantiates
        //    `goblin` (which extends `actor_base`) with `removed_components: ["RigidBody"]`.
        //    Removing `RigidBody` from `actor_base` MUST fail with `ERR_COMPONENT_NOT_PRESENT` at
        //    `/ops/0/prefab`, citing `scenes/level_02/layers/main.layer.json` and `guard_02`, and roll back!
        let break_non_entry_scene = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/actor_base.prefab.json",
                    "remove_components": ["RigidBody"]
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&break_non_entry_scene).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/prefab");
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_02/layers/main.layer.json")
        );
        assert_eq!(err.entity.as_deref(), Some("guard_02"));
        assert_eq!(ws.serialize_canonical_files().unwrap(), snapshot_files);
        assert_eq!(ws.revision_hash().unwrap(), snapshot_rev);

        // 2. Setting `actor_base.extends = "goblin"` creates a 2-prefab cycle and MUST fail with
        //    `ERR_PREFAB_CYCLE` at `/ops/0/extends` and roll back!
        let cycle_prefab = json!({
            "ops": [
                {
                    "op": "update_prefab",
                    "prefab": "actor_base",
                    "extends": "goblin"
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&cycle_prefab).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
        assert_eq!(err.json_path, "/ops/0/extends");
        assert_eq!(ws.serialize_canonical_files().unwrap(), snapshot_files);

        // 3. Valid `update_prefab`: update `actor_base` Health.armor to 25 and add `QuestTag`, plus
        //    test `extends: null` clearing inheritance on a detached copy when valid.
        let valid_prefab_update = json!({
            "ops": [
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/actor_base.prefab.json",
                    "set_components": {
                        "Health": { "armor": 25 },
                        "QuestTag": { "stage": 7 }
                    }
                }
            ]
        });
        let receipt = ws
            .apply_patch_json(&serde_json::to_string(&valid_prefab_update).unwrap())
            .unwrap();
        assert!(
            receipt
                .touched_files
                .contains("prefabs/actor_base.prefab.json")
        );

        // Both `resolved_prefabs` and `prefab_spawner()` reflect the new inherited values immediately!
        let spawner = ws.prefab_spawner();
        let baked_goblin = spawner.get("goblin").unwrap();
        assert_eq!(baked_goblin.components["Health"]["hp"], json!(35.0));
        assert_eq!(baked_goblin.components["Health"]["armor"], json!(25));
        assert_eq!(baked_goblin.components["QuestTag"]["stage"], json!(7));

        // 4. Test `"extends": null` (`Some(None)`) clearing `goblin.extends` vs omitting `"extends"`:
        //    First clear `guard_02`'s `removed_components` by adding `RigidBody` back so detaching
        //    `goblin` from `actor_base` doesn't leave `guard_02` with a stale removal.
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "level_02",
                "ops": [
                    {
                        "op": "add_component",
                        "entity": "guard_02",
                        "component": "RigidBody"
                    },
                    {
                        "op": "update_prefab",
                        "prefab": "goblin",
                        "extends": null,
                        "set_components": {
                            "Transform3D": {}
                        }
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ws.prefabs["prefabs/goblin.prefab.json"].extends, None);
        assert!(
            !ws.resolved_prefabs["prefabs/goblin.prefab.json"]
                .components
                .contains_key("Collider")
        );
    }

    #[test]
    fn multi_file_ui_targeting_with_shared_root_id_and_validation_rollback() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();

        // Both `ui/hud.ui.json` and `ui/pause.ui.json` have root node `id: "root"`.
        // Mutating `ui/pause.ui.json` `"root"` must NEVER touch `ui/hud.ui.json`!
        let hud_before = ws.ui_docs["ui/hud.ui.json"].clone();

        let ui_patch = json!({
            "ops": [
                {
                    "op": "update_ui_node",
                    "ui": "ui/pause.ui.json",
                    "node": "root",
                    "visible": true,
                    "modal": true,
                    "z_index": 20,
                    "add_child": {
                        "id": "pause_title",
                        "text": { "content": "PAUSED", "font_size": 24.0 }
                    }
                },
                {
                    "op": "update_ui_node",
                    "ui": "ui/pause.ui.json",
                    "node": "pause_title",
                    "z_index": null,
                    "text": null
                }
            ]
        });
        let receipt = ws
            .apply_patch_json(&serde_json::to_string(&ui_patch).unwrap())
            .unwrap();
        assert_eq!(
            receipt.touched_files,
            BTreeSet::from(["ui/pause.ui.json".to_owned()])
        );
        assert_eq!(ws.ui_docs["ui/hud.ui.json"], hud_before);

        let pause_root = &ws.ui_docs["ui/pause.ui.json"].root;
        assert!(pause_root.visible);
        assert!(pause_root.modal);
        assert_eq!(pause_root.z_index, Some(20));
        let pause_title = pause_root
            .children
            .iter()
            .find(|c| c.id == "pause_title")
            .unwrap();
        assert_eq!(pause_title.z_index, None);
        assert_eq!(pause_title.text, None);

        // Removing `btn_quit` while `btn_resume.focus_neighbors.down` still targets `"btn_quit"`
        // MUST fail `UiDocument::validate()` with `ERR_UI_VALIDATION` at `/ops/0` and roll back!
        let before_bad_ui = ws.serialize_canonical_files().unwrap();
        let broken_focus = json!({
            "ops": [
                {
                    "op": "update_ui_node",
                    "ui": "ui/pause.ui.json",
                    "node": "root",
                    "remove_child": "btn_quit"
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&broken_focus).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUiValidation);
        assert_eq!(err.json_path, "/ops/0");
        assert_eq!(ws.serialize_canonical_files().unwrap(), before_bad_ui);

        // Invalid negative width constructed directly in Rust `ScenePatch` also fails with
        // `ERR_UI_VALIDATION` at `/ops/0` and rolls back cleanly!
        let bad_style = UiStyleSpec {
            width: UiDimension::Px(-10.0),
            ..Default::default()
        };
        let rust_bad_ui_patch = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: None,
            ops: vec![PatchOp::UpdateUiNode {
                ui: "ui/hud.ui.json".to_owned(),
                node: "root".to_owned(),
                visible: None,
                interactive: None,
                modal: None,
                focusable: None,
                z_index: None,
                tab_index: None,
                text: None,
                style: Some(bad_style),
                focus_neighbors: None,
                add_child: None,
                remove_child: None,
            }],
        };
        let err = ws.apply_patch(&rust_bad_ui_patch).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUiValidation);
        assert_eq!(err.json_path, "/ops/0");
        assert_eq!(ws.serialize_canonical_files().unwrap(), before_bad_ui);

        // Missing UI file -> `ERR_UI_NOT_FOUND` at `/ops/0/ui`; missing node -> `ERR_UI_NODE_NOT_FOUND` at `/ops/0/node`.
        let missing_ui = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{ "op": "update_ui_node", "ui": "ui/missing.ui.json", "node": "root" }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(missing_ui.code, SceneErrorCode::ErrUiNotFound);
        assert_eq!(missing_ui.json_path, "/ops/0/ui");

        let missing_node = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{ "op": "update_ui_node", "ui": "ui/hud.ui.json", "node": "no_such_node" }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(missing_node.code, SceneErrorCode::ErrUiNodeNotFound);
        assert_eq!(missing_node.json_path, "/ops/0/node");
    }

    #[test]
    fn base_rev_mismatch_and_ambiguous_omitted_scene_rejected_without_mutation() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();
        let before_files = ws.serialize_canonical_files().unwrap();
        let current_rev = ws.revision_hash().unwrap();

        // 1. Stale `base_rev` -> `ERR_BASE_REV_MISMATCH` at `/base_rev`.
        let stale_patch = json!({
            "base_rev": "rev_0000000000000000",
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "despawn_entity",
                    "entity": "pillar_old"
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&stale_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrBaseRevMismatch);
        assert_eq!(err.json_path, "/base_rev");
        assert_eq!(ws.serialize_canonical_files().unwrap(), before_files);

        // 2. Omitted `scene` when workspace has 2 scenes -> `ERR_SCENE_NOT_FOUND` at `/scene`.
        let omitted_scene_multi = json!({
            "base_rev": current_rev,
            "ops": [
                {
                    "op": "despawn_entity",
                    "entity": "pillar_old"
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&omitted_scene_multi).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrSceneNotFound);
        assert_eq!(err.json_path, "/scene");
        assert_eq!(ws.serialize_canonical_files().unwrap(), before_files);

        // 3. Single-scene workspace allows omitting `scene` on entity ops!
        ws.scenes.remove("scenes/level_02");
        let single_rev = ws.revision_hash().unwrap();
        let omitted_scene_single = json!({
            "base_rev": single_rev,
            "ops": [
                {
                    "op": "despawn_entity",
                    "entity": "pillar_old"
                }
            ]
        });
        let receipt = ws
            .apply_patch_json(&serde_json::to_string(&omitted_scene_single).unwrap())
            .unwrap();
        assert_eq!(receipt.prev_rev, single_rev);
        assert_ne!(receipt.new_rev, single_rev);
    }

    #[test]
    fn hierarchy_depth_128_child_prefab_stale_removal_and_direct_rust_patch_guards() {
        let mut files = build_multi_scene_workspace_files();
        files.insert(
            "prefabs/ghost_goblin.prefab.json".to_owned(),
            r#"{
  "schema_version": 1,
  "id": "ghost_goblin",
  "extends": "prefabs/goblin.prefab.json",
  "removed_components": ["Collider"]
}"#
            .to_owned(),
        );
        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let baseline_files = ws.serialize_canonical_files().unwrap();

        // 1. `update_prefab` deleting `"Collider"` from `actor_base` breaks child prefab
        //    `ghost_goblin`'s `removed_components: ["Collider"]` with `ERR_COMPONENT_NOT_PRESENT`
        //    at `/ops/0/prefab` and `file == Some("prefabs/ghost_goblin.prefab.json")`.
        let err = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "actor_base",
                        "remove_components": ["Collider"]
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/prefab");
        assert_eq!(
            err.file.as_deref(),
            Some("prefabs/ghost_goblin.prefab.json")
        );
        assert_eq!(ws.serialize_canonical_files().unwrap(), baseline_files);

        // 2. Direct Rust `apply_patch` pre-check guards (`schema_version`, empty `ops`, `"Parent"`,
        //    missing `remove_child`).
        let bad_ver = ScenePatch {
            schema_version: 99,
            base_rev: None,
            scene: None,
            ops: vec![PatchOp::DespawnEntity {
                layer: None,
                entity: "hero".to_owned(),
                cascade: false,
            }],
        };
        let err = ws.apply_patch(&bad_ver).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrUnsupportedSchemaVersion);
        assert_eq!(err.json_path, "/schema_version");

        let empty_ops = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: None,
            ops: Vec::new(),
        };
        let err = ws.apply_patch(&empty_ops).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrEmptyPatch);
        assert_eq!(err.json_path, "/ops");

        let parent_comp_patch = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("level_01".to_owned()),
            ops: vec![PatchOp::AddComponent {
                layer: None,
                entity: "hero".to_owned(),
                component: "Parent".to_owned(),
                fields: BTreeMap::new(),
            }],
        };
        let err = ws.apply_patch(&parent_comp_patch).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/ops/0/component");

        let missing_child_ui = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{
                        "op": "update_ui_node",
                        "ui": "ui/hud.ui.json",
                        "node": "root",
                        "remove_child": "nonexistent_child"
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(missing_child_ui.code, SceneErrorCode::ErrUiNodeNotFound);
        assert_eq!(missing_child_ui.json_path, "/ops/0/remove_child");

        // 3. Build a depth-128 chain in `level_02` (root `n_0` .. `n_128`), then verify spawning or
        //    reparenting to depth 129 fails with `ERR_HIERARCHY_DEPTH_EXCEEDED` at `/ops/0/parent`.
        let mut chain_ops = Vec::with_capacity(MAX_HIERARCHY_DEPTH + 1);
        for d in 0..=MAX_HIERARCHY_DEPTH {
            let parent = if d == 0 {
                Value::Null
            } else {
                Value::String(format!("n_{}", d - 1))
            };
            chain_ops.push(json!({
                "op": "spawn_entity",
                "entity": format!("n_{d}"),
                "parent": parent,
                "components": { "Transform3D": {} }
            }));
        }
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "level_02",
                "ops": chain_ops
            }))
            .unwrap(),
        )
        .unwrap();

        let overflow_spawn = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "scene": "level_02",
                    "ops": [{
                        "op": "spawn_entity",
                        "entity": "n_overflow",
                        "parent": format!("n_{MAX_HIERARCHY_DEPTH}"),
                        "components": { "Transform3D": {} }
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(
            overflow_spawn.code,
            SceneErrorCode::ErrHierarchyDepthExceeded
        );
        assert_eq!(overflow_spawn.json_path, "/ops/0/parent");

        let overflow_reparent = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "scene": "level_02",
                    "ops": [{
                        "op": "reparent_entity",
                        "entity": "guard_02",
                        "parent": format!("n_{MAX_HIERARCHY_DEPTH}")
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(
            overflow_reparent.code,
            SceneErrorCode::ErrHierarchyDepthExceeded
        );
        assert_eq!(overflow_reparent.json_path, "/ops/0/parent");
    }

    #[test]
    fn update_prefab_rejects_orphaned_field_overrides_in_dependent_prefabs_and_non_entry_scenes() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();
        let snapshot_files = ws.serialize_canonical_files().unwrap();
        let snapshot_resolved_prefabs = ws.resolved_prefabs.clone();
        let snapshot_rev = ws.revision_hash().unwrap();

        // 1. Removing `Health` from `actor_base` while child prefab `goblin` overrides `Health.hp`
        //    MUST fail with `ERR_COMPONENT_NOT_PRESENT` citing `prefabs/goblin.prefab.json` and
        //    roll back bit-for-bit!
        let err = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "prefabs/actor_base.prefab.json",
                        "remove_components": ["Health"]
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/prefab");
        assert_eq!(err.file.as_deref(), Some("prefabs/goblin.prefab.json"));
        assert_eq!(ws.serialize_canonical_files().unwrap(), snapshot_files);
        assert_eq!(ws.resolved_prefabs, snapshot_resolved_prefabs);
        assert_eq!(ws.revision_hash().unwrap(), snapshot_rev);

        // 2. Give `guard_02` in non-entry scene `scenes/level_02/layers/main.layer.json` field
        //    overrides on `Health` (inherited through `goblin`) and `Collider` (inherited directly
        //    from `actor_base`, NOT overridden on `goblin`).
        ws.apply_patch_json(
            &serde_json::to_string(&json!({
                "scene": "scenes/level_02",
                "ops": [
                    {
                        "op": "update_component",
                        "entity": "guard_02",
                        "component": "Health",
                        "fields": { "hp": 80.0 }
                    },
                    {
                        "op": "update_component",
                        "entity": "guard_02",
                        "component": "Collider",
                        "fields": { "friction": 0.9 }
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();

        let post_override_files = ws.serialize_canonical_files().unwrap();
        let post_override_resolved = ws.resolved_prefabs.clone();
        let post_override_rev = ws.revision_hash().unwrap();

        // 2a. Removing `Health` directly from `goblin` (even while patch targets entry scene
        //     `scenes/level_01`) MUST reject `guard_02`'s orphaned override in non-entry scene
        //     `scenes/level_02/layers/main.layer.json` and roll back bit-for-bit!
        let err = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "scene": "scenes/level_01",
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "prefabs/goblin.prefab.json",
                        "remove_components": ["Health"]
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/prefab");
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_02/layers/main.layer.json")
        );
        assert_eq!(err.entity.as_deref(), Some("guard_02"));
        assert_eq!(ws.serialize_canonical_files().unwrap(), post_override_files);
        assert_eq!(ws.resolved_prefabs, post_override_resolved);
        assert_eq!(ws.revision_hash().unwrap(), post_override_rev);

        // 2b. Removing `Collider` from ancestor `actor_base` MUST reject `guard_02`'s orphaned
        //     override in non-entry scene `scenes/level_02/layers/main.layer.json` and roll back!
        let err = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "prefabs/actor_base.prefab.json",
                        "remove_components": ["Collider"]
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/prefab");
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_02/layers/main.layer.json")
        );
        assert_eq!(err.entity.as_deref(), Some("guard_02"));
        assert_eq!(ws.serialize_canonical_files().unwrap(), post_override_files);
        assert_eq!(ws.resolved_prefabs, post_override_resolved);
        assert_eq!(ws.revision_hash().unwrap(), post_override_rev);

        // 2c. Clearing `goblin.extends = null` without preserving `Transform3D` MUST reject
        //     `goblin_01`'s orphaned `Transform3D` override in `level_01` and roll back!
        let err = ws
            .apply_patch_json(
                &serde_json::to_string(&json!({
                    "ops": [{
                        "op": "update_prefab",
                        "prefab": "goblin",
                        "extends": null
                    }]
                }))
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/ops/0/prefab");
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_01/layers/gameplay.layer.json")
        );
        assert_eq!(err.entity.as_deref(), Some("goblin_01"));
        assert_eq!(ws.serialize_canonical_files().unwrap(), post_override_files);
        assert_eq!(ws.resolved_prefabs, post_override_resolved);
        assert_eq!(ws.revision_hash().unwrap(), post_override_rev);
    }

    #[test]
    fn update_prefab_rejects_overlapping_set_and_remove_components_with_rollback() {
        let mut ws =
            ProjectWorkspace::load_from_files(&build_multi_scene_workspace_files()).unwrap();
        let snapshot_files = ws.serialize_canonical_files().unwrap();
        let snapshot_resolved_prefabs = ws.resolved_prefabs.clone();
        let snapshot_rev = ws.revision_hash().unwrap();

        // 1. JSON path (exercises `SchemaRegistry::validate_scene_patch_semantics`):
        //    op 0 spawns a valid entity; op 1 puts `"Health"` in both `set_components` and
        //    `remove_components` -> MUST fail with `ERR_INVALID_FIELD_VALUE` at
        //    `/ops/1/remove_components` and leave workspace untouched.
        let json_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "temp_marker",
                    "components": { "Transform3D": {} }
                },
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/goblin.prefab.json",
                    "set_components": {
                        "Health": { "hp": 40.0 }
                    },
                    "remove_components": ["Health"]
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&json_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/ops/1/remove_components");
        assert_eq!(ws.serialize_canonical_files().unwrap(), snapshot_files);
        assert_eq!(ws.resolved_prefabs, snapshot_resolved_prefabs);
        assert_eq!(ws.revision_hash().unwrap(), snapshot_rev);

        // 2. Direct Rust `apply_patch` path (exercises `exec_update_prefab` directly even for an
        //    inactive component like `"QuestTag"` that would otherwise mask `ERR_COMPONENT_NOT_PRESENT`).
        let rust_patch = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/level_01".to_owned()),
            ops: vec![
                PatchOp::SpawnEntity {
                    layer: Some("gameplay".to_owned()),
                    entity: "temp_marker".to_owned(),
                    parent: None,
                    prefab: None,
                    components: BTreeMap::from([("Transform3D".to_owned(), BTreeMap::new())]),
                    overrides: BTreeMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
                PatchOp::UpdatePrefab {
                    prefab: "prefabs/goblin.prefab.json".to_owned(),
                    extends: None,
                    set_components: BTreeMap::from([(
                        "QuestTag".to_owned(),
                        BTreeMap::from([("stage".to_owned(), json!(2))]),
                    )]),
                    remove_components: BTreeSet::from(["QuestTag".to_owned()]),
                    assets: None,
                },
            ],
        };
        let err = ws.apply_patch(&rust_patch).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/ops/1/remove_components");
        assert_eq!(ws.serialize_canonical_files().unwrap(), snapshot_files);
        assert_eq!(ws.resolved_prefabs, snapshot_resolved_prefabs);
        assert_eq!(ws.revision_hash().unwrap(), snapshot_rev);
    }

    #[test]
    fn entity_asset_bindings_prefab_inheritance_update_assets_and_atomic_rollback() {
        let mut files = build_multi_scene_workspace_files();
        // Inject `assets` into existing `actor_base` and `goblin` prefabs to test multi-level
        // inheritance + singular `material` normalization while keeping all existing components!
        let mut base_json: Value =
            serde_json::from_str(&files["prefabs/actor_base.prefab.json"]).unwrap();
        base_json["assets"] = json!({
            "mesh": "./characters\\actor_base.glb",
            "material": "base_skin",
            "materials": {
                "armor": "iron_plate",
                "cape": "cloth_blue"
            },
            "anim_clip": "Armature|Idle",
            "use_mesh_collider": true
        });
        files.insert(
            "prefabs/actor_base.prefab.json".to_owned(),
            serde_json::to_string_pretty(&base_json).unwrap(),
        );

        let mut goblin_json: Value =
            serde_json::from_str(&files["prefabs/goblin.prefab.json"]).unwrap();
        goblin_json["assets"] = json!({
            "materials": {
                "armor": "iron_plate",
                "cape": "cloth_green"
            },
            "sound": "audio/goblin_idle.ogg"
        });
        files.insert(
            "prefabs/goblin.prefab.json".to_owned(),
            serde_json::to_string_pretty(&goblin_json).unwrap(),
        );

        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();

        // 1. Derived prefab minimization omitted redundant `"armor": "iron_plate"` while keeping `"cape": "cloth_green"`.
        let goblin_min = &ws.prefabs["prefabs/goblin.prefab.json"];
        assert!(!goblin_min.assets.materials.contains_key("armor"));
        assert_eq!(
            goblin_min.assets.materials.get("cape").map(String::as_str),
            Some("cloth_green")
        );
        // Root prefab normalized path & singular `material` -> `materials["*"]`.
        let base_min = &ws.prefabs["prefabs/actor_base.prefab.json"];
        assert_eq!(
            base_min.assets.mesh.as_deref(),
            Some("characters/actor_base.glb")
        );
        assert_eq!(
            base_min.assets.materials.get("*").map(String::as_str),
            Some("base_skin")
        );

        // 2. Resolved entities inherit merged prefab `assets`.
        let resolved_l1 = ws.resolve_scene_entities("scenes/level_01").unwrap();
        let goblin_01 = resolved_l1.iter().find(|e| e.id == "goblin_01").unwrap();
        assert_eq!(
            goblin_01.assets.mesh.as_deref(),
            Some("characters/actor_base.glb")
        );
        assert_eq!(goblin_01.assets.anim_clip.as_deref(), Some("Armature|Idle"));
        assert_eq!(
            goblin_01.assets.sound.as_deref(),
            Some("audio/goblin_idle.ogg")
        );
        assert!(goblin_01.assets.uses_mesh_collider());
        assert_eq!(
            goblin_01.assets.materials,
            BTreeMap::from([
                ("*".to_owned(), "base_skin".to_owned()),
                ("armor".to_owned(), "iron_plate".to_owned()),
                ("cape".to_owned(), "cloth_green".to_owned()),
            ])
        );

        // 3. Positive `scene.patch` exercising `spawn_entity` (with `assets`), `update_assets`
        //    (merging/clearing fields + glTF `:`/`|` rig sockets), and `update_prefab` (with `assets`).
        let patch_ok = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "sword_prop",
                    "parent": "goblin_01",
                    "components": { "Transform3D": {} },
                    "assets": {
                        "mesh": "./weapons\\iron_sword.glb",
                        "material": "steel:polished",
                        "bone_socket": "mixamorig:RightHand",
                        "anim_clip": "weapon|gleam"
                    }
                },
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "sword_prop",
                    "assets": {
                        "anim_clip": null,
                        "materials": {
                            "hilt|wrap": "leather_brown",
                            "*": null
                        },
                        "collider_mesh": "weapons/iron_sword_col.glb",
                        "use_mesh_collider": true,
                        "collider_flags": 2
                    }
                },
                {
                    "op": "update_prefab",
                    "prefab": "prefabs/goblin.prefab.json",
                    "assets": {
                        "anim_clip": "Armature|Patrol"
                    }
                }
            ]
        });
        let receipt = ws
            .apply_patch_json(&serde_json::to_string(&patch_ok).unwrap())
            .unwrap();
        assert_eq!(receipt.applied_ops, 3);

        let post_entities = ws.resolve_scene_entities("scenes/level_01").unwrap();
        let sword = post_entities.iter().find(|e| e.id == "sword_prop").unwrap();
        assert_eq!(sword.assets.mesh.as_deref(), Some("weapons/iron_sword.glb"));
        assert_eq!(
            sword.assets.bone_socket.as_deref(),
            Some("mixamorig:RightHand")
        );
        assert_eq!(sword.assets.anim_clip, None);
        assert_eq!(
            sword.assets.collider_mesh.as_deref(),
            Some("weapons/iron_sword_col.glb")
        );
        assert!(sword.assets.uses_mesh_collider());
        assert_eq!(sword.assets.collider_flags, Some(2));
        assert_eq!(
            sword.assets.materials,
            BTreeMap::from([("hilt|wrap".to_owned(), "leather_brown".to_owned())])
        );

        let goblin_after = post_entities.iter().find(|e| e.id == "goblin_01").unwrap();
        assert_eq!(
            goblin_after.assets.anim_clip.as_deref(),
            Some("Armature|Patrol")
        );

        // 4. Atomic rollback when op #2 (`update_assets`) has an invalid `..` path traversal in `collider_mesh`!
        let snap_rev = ws.revision_hash().unwrap();
        let snap_files = ws.serialize_canonical_files().unwrap();
        let snap_prefabs = ws.resolved_prefabs.clone();

        let bad_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "sword_prop",
                    "assets": {
                        "sound": "audio/swing.wav"
                    }
                },
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "sword_prop",
                    "assets": {
                        "collider_mesh": "weapons/../../secret.glb"
                    }
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&bad_patch).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidPath);
        assert_eq!(err.json_path, "/ops/1/assets/collider_mesh");
        assert_eq!(ws.revision_hash().unwrap(), snap_rev);
        assert_eq!(ws.serialize_canonical_files().unwrap(), snap_files);
        assert_eq!(ws.resolved_prefabs, snap_prefabs);
    }

    #[test]
    fn fix3_prefab_asset_tristate_tombstone_and_blender_material_roundtrip() {
        let mut files = build_multi_scene_workspace_files();
        let mut base_json: Value =
            serde_json::from_str(&files["prefabs/actor_base.prefab.json"]).unwrap();
        base_json["assets"] = json!({
            "mesh": "characters/actor_base.glb",
            "material": "base_skin",
            "materials": {
                "armor": "iron_plate",
                "cape": "cloth_blue"
            },
            "sound": "audio/base_step.ogg",
            "use_mesh_collider": true
        });
        files.insert(
            "prefabs/actor_base.prefab.json".to_owned(),
            serde_json::to_string_pretty(&base_json).unwrap(),
        );

        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();

        // Confirm `goblin_01` inherits `use_mesh_collider: Some(true)`, `mesh`, and `materials["*"]`.
        let before = ws.resolve_scene_entities("scenes/level_01").unwrap();
        let g_before = before.iter().find(|e| e.id == "goblin_01").unwrap();
        assert_eq!(g_before.assets.use_mesh_collider, Some(true));
        assert!(g_before.assets.uses_mesh_collider());
        assert_eq!(
            g_before.assets.mesh.as_deref(),
            Some("characters/actor_base.glb")
        );
        assert_eq!(
            g_before.assets.materials.get("*").map(String::as_str),
            Some("base_skin")
        );

        // Patch `goblin_01`:
        // - Explicitly disable inherited `use_mesh_collider: true` via `false`
        // - Clear inherited `mesh` via `null`
        // - Clear inherited `materials["*"]` via `null`
        // - Override `materials["armor"]` with Blender/glTF material symbol `"Body:Skin.001"`
        let patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "goblin_01",
                    "assets": {
                        "use_mesh_collider": false,
                        "mesh": null,
                        "materials": {
                            "*": null,
                            "armor": "Body:Skin.001"
                        }
                    }
                }
            ]
        });
        ws.apply_patch_json(&serde_json::to_string(&patch).unwrap())
            .unwrap();

        // 1. Check minimized on-disk representation retains tri-state `Some(false)` and `cleared` tombstones.
        let goblin_spec = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert_eq!(goblin_spec.assets.use_mesh_collider, Some(false));
        assert_eq!(goblin_spec.assets.mesh, None);
        assert_eq!(
            goblin_spec.assets.materials,
            BTreeMap::from([("armor".to_owned(), "Body:Skin.001".to_owned())])
        );
        assert_eq!(
            goblin_spec.assets.cleared,
            BTreeSet::from(["materials:*".to_owned(), "mesh".to_owned()])
        );

        // 2. Check resolved representation applies `Some(false)` and tombstones cleanly.
        let after = ws.resolve_scene_entities("scenes/level_01").unwrap();
        let g_after = after.iter().find(|e| e.id == "goblin_01").unwrap();
        assert_eq!(g_after.assets.use_mesh_collider, Some(false));
        assert!(!g_after.assets.uses_mesh_collider());
        assert_eq!(g_after.assets.mesh, None);
        assert_eq!(g_after.assets.sound.as_deref(), Some("audio/base_step.ogg"));
        assert_eq!(
            g_after.assets.materials,
            BTreeMap::from([
                ("armor".to_owned(), "Body:Skin.001".to_owned()),
                ("cape".to_owned(), "cloth_blue".to_owned()),
            ])
        );
        assert!(g_after.assets.cleared.is_empty());

        // 3. Exact round-trip: `serialize_canonical_files` -> `load_from_files` (Draft 2020-12 schema
        //    validation!) -> `resolve_scene_entities` must match bit-for-bit!
        let canonical_files = ws.serialize_canonical_files().unwrap();
        let reloaded = ProjectWorkspace::load_from_files(&canonical_files).unwrap();
        let reloaded_entities = reloaded.resolve_scene_entities("scenes/level_01").unwrap();
        let g_reloaded = reloaded_entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert_eq!(g_reloaded.assets, g_after.assets);

        // 4. `clear_materials: true` on a prefab instance clears ALL inherited material slots via tombstones.
        let clear_all_mats = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "goblin_01",
                    "assets": {
                        "clear_materials": true
                    }
                }
            ]
        });
        ws.apply_patch_json(&serde_json::to_string(&clear_all_mats).unwrap())
            .unwrap();
        let cleared_entities = ws.resolve_scene_entities("scenes/level_01").unwrap();
        let g_cleared = cleared_entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert!(g_cleared.assets.materials.is_empty());

        // 5. Restoring `mesh` back to the parent's value drops the `"mesh"` tombstone automatically.
        let restore_mesh = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "goblin_01",
                    "assets": {
                        "mesh": "characters/actor_base.glb"
                    }
                }
            ]
        });
        ws.apply_patch_json(&serde_json::to_string(&restore_mesh).unwrap())
            .unwrap();
        let goblin_restored = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap();
        assert_eq!(goblin_restored.assets.mesh, None);
        assert!(!goblin_restored.assets.cleared.contains("mesh"));

        // 6. Schema rejects contradictory simultaneous field + `cleared` tombstone on `spawn_entity`.
        let bad_tombstone = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "bad_tombstone_ent",
                    "prefab": "prefabs/goblin.prefab.json",
                    "assets": {
                        "mesh": "characters/other.glb",
                        "cleared": ["mesh"]
                    }
                }
            ]
        });
        let err = ws
            .apply_patch_json(&serde_json::to_string(&bad_tombstone).unwrap())
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    }

    #[test]
    fn asset_bindings_patch_shader_round_trip_clear_symmetry_and_schema_validation() {
        let mut files = build_multi_scene_workspace_files();
        files.insert(
            "prefabs/shader_base.prefab.json".to_owned(),
            r#"{
                "schema_version": 1,
                "id": "shader_base",
                "components": {
                    "Transform3D": {}
                },
                "assets": {
                    "mesh": "props/water_plane.glb",
                    "shader": "shaders/base_water.slang"
                }
            }"#
            .to_owned(),
        );
        files.insert(
            "scenes/level_01/layers/gameplay.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "gameplay",
                "entities": [
                    {
                        "id": "standalone_pool",
                        "components": {
                            "Transform3D": {}
                        }
                    },
                    {
                        "id": "prefab_pool",
                        "prefab": "prefabs/shader_base.prefab.json"
                    }
                ]
            }"#
            .to_owned(),
        );

        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let schemas = ws.schemas.clone();

        // 1. Apply patch setting `shader: "shaders/foo.slang"` on both standalone and prefab instance.
        let set_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "standalone_pool",
                    "assets": {
                        "shader": "shaders/foo.slang"
                    }
                },
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "prefab_pool",
                    "assets": {
                        "shader": "shaders/foo.slang"
                    }
                }
            ]
        });
        schemas
            .validate_value(SchemaKind::ScenePatch, &set_patch)
            .unwrap();
        ws.apply_patch_json(&serde_json::to_string(&set_patch).unwrap())
            .unwrap();

        let resolved_after_set = ws.resolve_scene_entities("scenes/level_01").unwrap();
        for id in ["standalone_pool", "prefab_pool"] {
            let ent = resolved_after_set.iter().find(|e| e.id == id).unwrap();
            assert_eq!(ent.assets.shader.as_deref(), Some("shaders/foo.slang"));
        }

        // Serialized docs must pass Draft 2020-12 SchemaRegistry validation on reload.
        let set_canonical_files = ws.serialize_canonical_files().unwrap();
        let reloaded_after_set = ProjectWorkspace::load_from_files(&set_canonical_files).unwrap();
        let reloaded_set_entities = reloaded_after_set
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        assert_eq!(reloaded_set_entities, resolved_after_set);

        // 2. Apply patch clearing `shader: null` (`Some(None)`) on both standalone and prefab instance.
        let clear_patch = json!({
            "scene": "scenes/level_01",
            "ops": [
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "standalone_pool",
                    "assets": {
                        "shader": null
                    }
                },
                {
                    "op": "update_assets",
                    "layer": "gameplay",
                    "entity": "prefab_pool",
                    "assets": {
                        "shader": null
                    }
                }
            ]
        });
        schemas
            .validate_value(SchemaKind::ScenePatch, &clear_patch)
            .unwrap();
        ws.apply_patch_json(&serde_json::to_string(&clear_patch).unwrap())
            .unwrap();

        // Check minimized on-disk representations: standalone has no tombstone, prefab instance records `"shader"`.
        let standalone_spec = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "standalone_pool")
            .unwrap();
        assert_eq!(standalone_spec.assets.shader, None);
        assert!(standalone_spec.assets.cleared.is_empty());

        let prefab_pool_spec = ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "prefab_pool")
            .unwrap();
        assert_eq!(prefab_pool_spec.assets.shader, None);
        assert!(prefab_pool_spec.assets.cleared.contains("shader"));

        // Resolved entities must both have `shader == None`.
        let resolved_after_clear = ws.resolve_scene_entities("scenes/level_01").unwrap();
        for id in ["standalone_pool", "prefab_pool"] {
            let ent = resolved_after_clear.iter().find(|e| e.id == id).unwrap();
            assert_eq!(ent.assets.shader, None);
            assert!(ent.assets.cleared.is_empty());
        }

        // Serialized docs after clearing must pass Draft 2020-12 SchemaRegistry validation on reload.
        let clear_canonical_files = ws.serialize_canonical_files().unwrap();
        let reloaded_after_clear =
            ProjectWorkspace::load_from_files(&clear_canonical_files).unwrap();
        let reloaded_clear_entities = reloaded_after_clear
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        assert_eq!(reloaded_clear_entities, resolved_after_clear);
    }
}
