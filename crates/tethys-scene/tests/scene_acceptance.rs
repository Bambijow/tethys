//! Acceptance and Rev 1 regression test suite for `tethys-scene` (Issue #7 / `T-07`).
//!
//! Covers:
//! - AC-1: Multi-layer canonical round-trip empty diff, parent-baseline differential override
//!   minimization (including int/float coercion and override-back-to-engine-default), and seeded
//!   deterministic `SimRng` property idempotence.
//! - AC-2: Atomic `scene.patch` rollback matrix (3rd op invalid cancels ops 1 & 2) and positive
//!   execution of all 8 canonical ops, single-vs-multi-layer targeting, cross-layer hierarchy &
//!   cascade despawn, prefab-instance component state machine, and multi-file UI targeting.
//! - AC-3: Prefab inheritance cycles (1/2/3-cycles), unknown component/field diagnostics (never
//!   shadowed by `ERR_SCHEMA_VALIDATION`), duplicate JSON keys, numeric-only semantic IDs, and
//!   rejection of directly authored raw ECS `Parent` components.
//! - AC-4: Embedded Draft 2020-12 JSON Schemas for all 6 `SchemaKind`s and hardened `project.toml`
//!   boundary validation across all 4 simulation profiles.
//! - AC-5: Pre-baked `ScenePrefabSpawner`, deterministic `(topological_depth, layer_index, id)`
//!   Frame-0 ECS hydration with synchronized `GlobalTransform3D`, and atomic `save_to_dir` pruning
//!   that preserves unmanaged files.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value, json};
use tethys_core::{FixedTick, SimRng};
use tethys_ecs::World;
use tethys_scene::{
    DRAFT_2020_12_SCHEMA_URI, EntitySpec, PatchOp, PrefabDocument, ProjectConfig, ProjectWorkspace,
    SceneErrorCode, ScenePatch, SchemaKind, SchemaRegistry, parse_json_no_duplicate_keys,
    resolve_all_prefabs, resolve_entity,
};
use tethys_script::{ComponentCatalog, ComponentOverrideMap, PrefabSpawner};
use tethys_sim::{
    Collider, FocusNeighborsSpec, GlobalTransform3D, KeyCode, Parent, PhysicsPlane, RigidBody,
    SimClock, Transform3D, UiNodeSpec, UiTextSpec, WorldProfile, register_sim_defaults,
};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII temporary workspace directory under `std::env::temp_dir()`, cleaned up on drop.
struct TempWorkspaceDir {
    path: PathBuf,
}

impl TempWorkspaceDir {
    fn new(label: &str) -> Self {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tethys_scene_ac_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("failed to create temp workspace dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkspaceDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Constructs a realistic multi-scene, multi-layer, 3-level nested prefab, multi-UI Tethys project.
fn build_full_project_files() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();

    files.insert(
        "project.toml".to_owned(),
        r#"schema_version = 1
name = "tethys_acceptance"
profile = "Hd2D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]
gamepad = ["west"]

[scripts]
pre_physics = ["scripts/movement.luau"]
post_physics = ["scripts/scoring.luau"]
"#
        .to_owned(),
    );

    files.insert(
        "schemas/components.json".to_owned(),
        r#"{
  "components": {
    "Health": {
      "fields": [
        { "name": "hp", "type": "f32", "default": 100.0 },
        { "name": "regen", "type": "f32", "default": 1.0 },
        { "name": "armor", "type": "u16", "default": 0 }
      ]
    },
    "LightEmitter": {
      "fields": [
        { "name": "color", "type": "vec4", "default": [1.0, 1.0, 1.0, 1.0] },
        { "name": "intensity", "type": "f32", "default": 1.0 }
      ]
    },
    "LootDrop": {
      "fields": [
        { "name": "table_id", "type": "u32", "default": 1 },
        { "name": "gold", "type": "i32", "default": 10 },
        { "name": "guaranteed", "type": "bool", "default": false }
      ]
    }
  },
  "schema_version": 1
}"#
        .to_owned(),
    );

    // 3-level nested prefabs: base_actor -> enemy_base -> slime_boss
    files.insert(
        "prefabs/base_actor.prefab.json".to_owned(),
        r#"{
  "components": {
    "Collider": {},
    "Health": {
      "armor": 5,
      "hp": 50.0,
      "regen": 0.0
    },
    "RigidBody": {},
    "Transform3D": {
      "scale": [0.0, 0.0, 0.0]
    }
  },
  "id": "base_actor",
  "schema_version": 1
}"#
        .to_owned(),
    );

    files.insert(
        "prefabs/enemy_base.prefab.json".to_owned(),
        r#"{
  "components": {
    "Health": {
      "hp": 80.0
    },
    "LootDrop": {
      "gold": 25,
      "table_id": 3
    }
  },
  "extends": "base_actor",
  "id": "enemy_base",
  "removed_components": [
    "RigidBody"
  ],
  "schema_version": 1
}"#
        .to_owned(),
    );

    files.insert(
        "prefabs/slime_boss.prefab.json".to_owned(),
        r#"{
  "components": {
    "Health": {
      "armor": 25,
      "hp": 500.0
    },
    "LootDrop": {
      "guaranteed": true
    },
    "Transform3D": {
      "scale": [2.0, 2.0, 2.0]
    }
  },
  "extends": "enemy_base",
  "id": "slime_boss",
  "schema_version": 1
}"#
        .to_owned(),
    );

    // Entry scene: scenes/level_01 with 3 layers (geometry, gameplay, lighting) and 2 UI docs
    files.insert(
        "scenes/level_01/scene.json".to_owned(),
        r#"{
  "camera": {
    "far": 500.0,
    "fov_deg": 55.0,
    "near": 0.1,
    "pos": [0.0, 12.0, 18.0],
    "projection": "perspective",
    "target": [0.0, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0]
  },
  "environment": {
    "ambient_color": [0.9, 0.95, 1.0],
    "ambient_intensity": 0.35,
    "clear_color": [0.04, 0.06, 0.1, 1.0],
    "fog_enabled": false
  },
  "id": "level_01",
  "layers": [
    "geometry",
    "gameplay",
    "lighting"
  ],
  "schema_version": 1,
  "ui": [
    "ui/hud.ui.json",
    "ui/pause.ui.json"
  ]
}"#
        .to_owned(),
    );

    files.insert(
        "scenes/level_01/layers/geometry.layer.json".to_owned(),
        r#"{
  "entities": [
    {
      "components": {
        "Collider": {},
        "Transform3D": {
          "pos": [10.0, 0.0, -5.0]
        }
      },
      "id": "arena_floor"
    },
    {
      "components": {
        "Transform3D": {
          "pos": [0.0, 2.0, 0.0]
        }
      },
      "id": "z_pillar"
    }
  ],
  "name": "geometry",
  "schema_version": 1
}"#
        .to_owned(),
    );

    files.insert(
        "scenes/level_01/layers/gameplay.layer.json".to_owned(),
        r#"{
  "entities": [
    {
      "components": {
        "Health": {
          "hp": 120.0
        },
        "LootDrop": {},
        "Transform3D": {
          "pos": [1.0, 2.0, 3.0]
        }
      },
      "id": "a_hero"
    },
    {
      "id": "boss_slime",
      "overrides": {
        "Health": {
          "regen": 1.0
        },
        "Transform3D": {
          "pos": [2.0, 1.0, 4.0]
        }
      },
      "parent": "arena_floor",
      "prefab": "slime_boss"
    },
    {
      "id": "scout_enemy",
      "overrides": {
        "Transform3D": {
          "pos": [-3.0, 1.0, 2.0],
          "scale": [1.0, 1.0, 1.0]
        }
      },
      "parent": "arena_floor",
      "prefab": "enemy_base"
    }
  ],
  "name": "gameplay",
  "schema_version": 1
}"#
        .to_owned(),
    );

    files.insert(
        "scenes/level_01/layers/lighting.layer.json".to_owned(),
        r#"{
  "entities": [
    {
      "components": {
        "LightEmitter": {
          "color": [0.2, 0.8, 0.4, 1.0],
          "intensity": 2.5
        },
        "Transform3D": {
          "pos": [0.0, 3.0, 0.0]
        }
      },
      "id": "boss_aura",
      "parent": "boss_slime"
    },
    {
      "components": {
        "LightEmitter": {},
        "Transform3D": {
          "pos": [0.0, 20.0, 0.0]
        }
      },
      "id": "sun_anchor"
    }
  ],
  "name": "lighting",
  "schema_version": 1
}"#
        .to_owned(),
    );

    // Second non-entry scene: scenes/boss_room (single layer `main`)
    files.insert(
        "scenes/boss_room/scene.json".to_owned(),
        r#"{
  "camera": {
    "far": 400.0,
    "fov_deg": 60.0,
    "near": 0.1,
    "pos": [0.0, 8.0, 12.0],
    "projection": "perspective",
    "target": [0.0, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0]
  },
  "environment": {
    "ambient_color": [1.0, 1.0, 1.0],
    "ambient_intensity": 0.25,
    "clear_color": [0.05, 0.05, 0.08, 1.0],
    "fog_enabled": false
  },
  "id": "boss_room",
  "layers": [
    "main"
  ],
  "schema_version": 1,
  "ui": [
    "ui/hud.ui.json"
  ]
}"#
        .to_owned(),
    );

    files.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
  "entities": [
    {
      "id": "room_slime",
      "overrides": {
        "Health": {
          "hp": 200.0
        },
        "LootDrop": {
          "gold": 99
        }
      },
      "prefab": "enemy_base",
      "removed_components": [
        "Collider"
      ]
    }
  ],
  "name": "main",
  "schema_version": 1
}"#
        .to_owned(),
    );

    // Two UI files both containing local node id "root"
    files.insert(
        "ui/hud.ui.json".to_owned(),
        r#"{
  "schema_version": 1,
  "root": {
    "id": "root",
    "visible": true,
    "interactive": false,
    "modal": false,
    "focusable": false,
    "children": [
      {
        "id": "hp_bar",
        "visible": true,
        "interactive": false,
        "modal": false,
        "focusable": false,
        "text": {
          "content": "HP 100",
          "font_size": 16.0
        }
      },
      {
        "id": "score_label",
        "visible": true,
        "interactive": false,
        "modal": false,
        "focusable": false,
        "text": {
          "content": "SCORE 0",
          "font_size": 16.0
        }
      }
    ]
  }
}"#
        .to_owned(),
    );

    files.insert(
        "ui/pause.ui.json".to_owned(),
        r#"{
  "schema_version": 1,
  "root": {
    "id": "root",
    "visible": false,
    "interactive": true,
    "modal": true,
    "focusable": false,
    "children": [
      {
        "id": "resume_btn",
        "visible": true,
        "interactive": true,
        "modal": false,
        "focusable": true,
        "focus_neighbors": {
          "down": "quit_btn"
        },
        "text": {
          "content": "Resume",
          "font_size": 18.0
        }
      },
      {
        "id": "quit_btn",
        "visible": true,
        "interactive": true,
        "modal": false,
        "focusable": true,
        "focus_neighbors": {
          "up": "resume_btn"
        },
        "text": {
          "content": "Quit",
          "font_size": 18.0
        }
      }
    ]
  }
}"#
        .to_owned(),
    );

    files
}

/// Checks that every JSON object in `raw` has strictly alphabetically sorted keys at every depth.
fn assert_json_keys_alphabetically_sorted(raw: &str, file_label: &str) {
    use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
    use std::fmt;

    struct SortedKeyChecker<'a> {
        file_label: &'a str,
    }

    impl<'de> DeserializeSeed<'de> for SortedKeyChecker<'_> {
        type Value = ();

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for SortedKeyChecker<'_> {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("any valid JSON value")
        }

        fn visit_bool<E>(self, _v: bool) -> Result<(), E> {
            Ok(())
        }

        fn visit_i64<E>(self, _v: i64) -> Result<(), E> {
            Ok(())
        }

        fn visit_u64<E>(self, _v: u64) -> Result<(), E> {
            Ok(())
        }

        fn visit_f64<E>(self, _v: f64) -> Result<(), E> {
            Ok(())
        }

        fn visit_str<E>(self, _v: &str) -> Result<(), E> {
            Ok(())
        }

        fn visit_unit<E>(self) -> Result<(), E> {
            Ok(())
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<(), A::Error>
        where
            A: SeqAccess<'de>,
        {
            while seq
                .next_element_seed(SortedKeyChecker {
                    file_label: self.file_label,
                })?
                .is_some()
            {}
            Ok(())
        }

        fn visit_map<A>(self, mut map: A) -> Result<(), A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut prev_key: Option<String> = None;
            while let Some(key) = map.next_key::<String>()? {
                if let Some(ref prev) = prev_key {
                    assert!(
                        prev < &key,
                        "keys out of order in '{}': '{}' came before '{}'",
                        self.file_label,
                        prev,
                        key
                    );
                }
                prev_key = Some(key);
                map.next_value_seed(SortedKeyChecker {
                    file_label: self.file_label,
                })?;
            }
            Ok(())
        }
    }

    // Independently verify every JSON object's keys appear in strictly ascending UTF-8 order
    // by traversing raw token order via `serde_json::Deserializer`.
    let mut de = serde_json::Deserializer::from_str(raw);
    SortedKeyChecker { file_label }
        .deserialize(&mut de)
        .unwrap_or_else(|e| panic!("failed to parse JSON '{file_label}': {e}"));
    de.end()
        .unwrap_or_else(|e| panic!("trailing tokens in JSON '{file_label}': {e}"));

    // Also verify canonical re-serialization is byte-identical.
    let val = parse_json_no_duplicate_keys(raw)
        .unwrap_or_else(|e| panic!("failed to parse canonical JSON '{file_label}': {e}"));
    let reformatted = tethys_scene::format_canonical_json(&val)
        .unwrap_or_else(|e| panic!("failed to format canonical JSON '{file_label}': {e}"));
    assert_eq!(
        raw, reformatted,
        "file '{file_label}' is not in canonical sorted-key / inline-vector format"
    );
}

/// Deterministic Fisher-Yates shuffle using `SimRng`.
fn shuffle_with_rng<T>(items: &mut [T], rng: &mut SimRng) {
    for i in (1..items.len()).rev() {
        let j = rng.range_u32(0, (i + 1) as u32).unwrap() as usize;
        items.swap(i, j);
    }
}

/// Emits a non-canonical JSON string with shuffled object keys, random whitespace/indentation,
/// expanded multi-line numeric vectors, `-0.0` injections, and int-vs-float numeric toggling.
fn write_perturbed_json(
    value: &Value,
    rng: &mut SimRng,
    indent: usize,
    compact: bool,
    out: &mut String,
) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap());
        }
        Value::Number(num) => {
            if let Some(f) = num.as_f64() {
                if f == 0.0 && num.is_f64() {
                    if rng.next_bool() {
                        out.push_str("-0.0");
                    } else if rng.next_bool() {
                        out.push('0');
                    } else {
                        out.push_str("0.0");
                    }
                } else if num.is_f64() && f.fract() == 0.0 && f.abs() < 1e9 && rng.next_bool() {
                    out.push_str(&(f as i64).to_string());
                } else {
                    out.push_str(&num.to_string());
                }
            } else {
                out.push_str(&num.to_string());
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            let expand_multiline = !compact && rng.next_bool();
            if expand_multiline {
                out.push_str("[\n");
                let child_indent = indent + 4;
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child_indent {
                        out.push(' ');
                    }
                    write_perturbed_json(item, rng, child_indent, compact, out);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            } else {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(if compact { "," } else { ",  " });
                    }
                    write_perturbed_json(item, rng, indent, compact, out);
                }
                out.push(']');
            }
        }
        Value::Object(obj) => {
            if obj.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut entries: Vec<(&String, &Value)> = obj.iter().collect();
            shuffle_with_rng(&mut entries, rng);

            if compact {
                out.push('{');
                for (idx, (k, v)) in entries.into_iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push(':');
                    write_perturbed_json(v, rng, indent, true, out);
                }
                out.push('}');
            } else {
                out.push_str("{\n");
                let child_indent = indent + 3;
                for (idx, (k, v)) in entries.into_iter().enumerate() {
                    if idx > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child_indent {
                        out.push(' ');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push_str(":  ");
                    write_perturbed_json(v, rng, child_indent, false, out);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
        }
    }
}

/// Builds a sealed `World` and `ComponentCatalog` matching `workspace.config` and `workspace.component_schema`.
fn build_world_and_catalog(workspace: &ProjectWorkspace) -> (World, ComponentCatalog) {
    let mut world = World::new();
    register_sim_defaults(
        &mut world,
        SimClock::new(workspace.config.fixed_dt.num, workspace.config.fixed_dt.den).unwrap(),
        workspace.config.to_world_profile_config().unwrap(),
    )
    .unwrap();
    if let Some(ref schema) = workspace.component_schema {
        schema.stage_into_world(&mut world).unwrap();
    }
    world.seal().unwrap();
    let catalog =
        ComponentCatalog::from_sealed_world(&world, workspace.component_schema.as_ref()).unwrap();
    (world, catalog)
}

// =============================================================================
// AC-1: Canonical Round-Trip Empty Git Diff & Parent-Baseline Minimization
// =============================================================================

#[test]
fn ac1_multi_layer_project_roundtrip_empty_diff() {
    let initial_files = build_full_project_files();
    let ws = ProjectWorkspace::load_from_files(&initial_files).unwrap();

    // Verify fixture structure: 2 scenes, 3 layers in entry scene, 3 nested prefabs, 2 UI docs.
    assert_eq!(ws.scenes.len(), 2);
    assert_eq!(ws.scenes["scenes/level_01"].layers.len(), 3);
    assert_eq!(ws.prefabs.len(), 3);
    assert_eq!(ws.ui_docs.len(), 2);
    assert_eq!(
        ws.resolved_prefabs["prefabs/slime_boss.prefab.json"].inheritance_chain,
        vec![
            "prefabs/base_actor.prefab.json",
            "prefabs/enemy_base.prefab.json",
            "prefabs/slime_boss.prefab.json",
        ]
    );

    let tmp = TempWorkspaceDir::new("ac1_roundtrip");
    ws.save_to_dir(tmp.path()).unwrap();

    // Read raw disk bytes for every canonical file.
    let canonical_before = ws.serialize_canonical_files().unwrap();
    let mut raw_disk_files = BTreeMap::new();
    for rel_path in canonical_before.keys() {
        let disk_bytes = std::fs::read_to_string(tmp.path().join(rel_path))
            .unwrap_or_else(|e| panic!("failed to read '{rel_path}' from disk: {e}"));
        raw_disk_files.insert(rel_path.clone(), disk_bytes);
    }

    // Load back from disk and re-serialize: MUST be strictly byte-for-byte identical (empty diff).
    let reloaded = ProjectWorkspace::load_from_dir(tmp.path()).unwrap();
    let canonical_after = reloaded.serialize_canonical_files().unwrap();
    assert_eq!(
        raw_disk_files, canonical_after,
        "disk round-trip must produce an empty byte-for-byte diff"
    );
    assert_eq!(
        reloaded.revision_hash().unwrap(),
        ws.revision_hash().unwrap()
    );

    // Verify canonical formatting invariants across every JSON file.
    for (rel_path, content) in &canonical_after {
        if rel_path.ends_with(".json") {
            assert_json_keys_alphabetically_sorted(content, rel_path);
            assert!(content.ends_with('\n'));
            assert!(!content.contains("-0.0"));
        }
    }

    // Verify [x, y, z] and [r, g, b, a] numeric vectors are formatted inline on single lines.
    let level1_scene = &canonical_after["scenes/level_01/scene.json"];
    assert!(level1_scene.contains("\"pos\": [0.0, 12.0, 18.0]"));
    assert!(level1_scene.contains("\"clear_color\": [0.04, 0.06, 0.1, 1.0]"));
    let lighting_layer = &canonical_after["scenes/level_01/layers/lighting.layer.json"];
    assert!(lighting_layer.contains("\"color\": [0.2, 0.8, 0.4, 1.0]"));

    // Verify entities in every layer of every scene are sorted lexicographically by `id`.
    for loaded_scene in reloaded.scenes.values() {
        for (layer_name, layer_doc) in &loaded_scene.layers {
            let ids: Vec<&str> = layer_doc.entities.iter().map(|e| e.id.as_str()).collect();
            let mut sorted = ids.clone();
            sorted.sort();
            assert_eq!(
                ids, sorted,
                "entities in layer '{layer_name}' must be sorted lexicographically"
            );
        }
    }

    // Verify non-canonical input normalizes on first round-trip and is 100% byte-identical on second.
    let mut noisy_files = initial_files;
    noisy_files.insert(
        "scenes/level_01/layers/gameplay.layer.json".to_owned(),
        r#"{
            "name": "gameplay",
            "schema_version": 1,
            "entities": [
                {
                    "prefab": "enemy_base",
                    "parent": "arena_floor",
                    "id": "scout_enemy",
                    "overrides": {
                        "Health": { "hp": 80, "armor": 5, "regen": -0.0 },
                        "Transform3D": {
                            "scale": [
                                1,
                                1.0,
                                1
                            ],
                            "rot": [-0.0, 0, -0.0, 1],
                            "pos": [
                                -3,
                                1,
                                2.0
                            ]
                        }
                    }
                },
                {
                    "id": "boss_slime",
                    "parent": "arena_floor",
                    "prefab": "slime_boss",
                    "overrides": {
                        "Health": {
                            "hp": 500,
                            "regen": 1
                        },
                        "Transform3D": {
                            "pos": [2, 1.0, 4],
                            "scale": [2, 2, 2]
                        }
                    }
                },
                {
                    "id": "a_hero",
                    "components": {
                        "Transform3D": {
                            "pos": [1, 2.0, 3],
                            "rot": [-0.0, 0.0, -0.0, 1.0],
                            "scale": [1, 1, 1]
                        },
                        "LootDrop": {
                            "table_id": 1,
                            "gold": 10,
                            "guaranteed": false
                        },
                        "Health": {
                            "hp": 120,
                            "regen": 1,
                            "armor": 0
                        }
                    }
                }
            ]
        }"#
        .to_owned(),
    );

    let ws_norm1 = ProjectWorkspace::load_from_files(&noisy_files).unwrap();
    let norm1_files = ws_norm1.serialize_canonical_files().unwrap();
    assert_eq!(norm1_files, canonical_after);
    assert_eq!(
        ws_norm1.revision_hash().unwrap(),
        ws.revision_hash().unwrap()
    );

    let ws_norm2 = ProjectWorkspace::load_from_files(&norm1_files).unwrap();
    let norm2_files = ws_norm2.serialize_canonical_files().unwrap();
    assert_eq!(norm1_files, norm2_files);
}

#[test]
fn ac1_parent_baseline_override_back_to_engine_default_and_int_float_coercion() {
    // Base prefab sets `Transform3D.scale = [0.0, 0.0, 0.0]` and `Health.regen = 0.0`
    // (engine/schema defaults are `[1.0, 1.0, 1.0]` and `1.0`).
    // Compare entity overriding back to engine default with float `1.0` vs integer `1`.
    let float_files = build_full_project_files();
    let mut int_files = float_files.clone();
    int_files.insert(
        "scenes/level_01/layers/gameplay.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "gameplay",
          "entities": [
            {
              "id": "a_hero",
              "components": {
                "Health": { "hp": 120 },
                "LootDrop": {},
                "Transform3D": { "pos": [1, 2, 3] }
              }
            },
            {
              "id": "boss_slime",
              "parent": "arena_floor",
              "prefab": "slime_boss",
              "overrides": {
                "Health": { "regen": 1 },
                "Transform3D": { "pos": [2, 1, 4] }
              }
            },
            {
              "id": "scout_enemy",
              "parent": "arena_floor",
              "prefab": "enemy_base",
              "overrides": {
                "Transform3D": {
                  "pos": [-3, 1, 2],
                  "scale": [1, 1, 1]
                }
              }
            }
          ]
        }"#
        .to_owned(),
    );

    let ws_float = ProjectWorkspace::load_from_files(&float_files).unwrap();
    let ws_int = ProjectWorkspace::load_from_files(&int_files).unwrap();

    // `json!(1)` and `json!(1.0)` on float fields MUST produce identical canonical JSON & revision hash.
    let canon_float = ws_float.serialize_canonical_files().unwrap();
    let canon_int = ws_int.serialize_canonical_files().unwrap();
    assert_eq!(canon_float, canon_int);
    assert_eq!(
        ws_float.revision_hash().unwrap(),
        ws_int.revision_hash().unwrap()
    );

    // Reload canonical output and resolve entities: overrides back to engine defaults (`1.0`, `[1.0, 1.0, 1.0]`)
    // MUST survive minimization and NOT revert to the parent prefab's `0.0`!
    let ws_reloaded = ProjectWorkspace::load_from_files(&canon_int).unwrap();
    let gameplay = &ws_reloaded.scenes["scenes/level_01"].layers["gameplay"];

    let boss = gameplay
        .entities
        .iter()
        .find(|e| e.id == "boss_slime")
        .unwrap();
    assert_eq!(
        boss.overrides["Health"]["regen"],
        json!(1.0),
        "minimized boss_slime must retain Health.regen = 1.0 override against parent's 0.0"
    );
    let resolved_boss = resolve_entity(
        boss,
        "gameplay",
        &ws_reloaded.resolved_prefabs,
        &ws_reloaded.registry,
    )
    .unwrap();
    assert_eq!(resolved_boss.components["Health"]["regen"], json!(1.0));

    let scout = gameplay
        .entities
        .iter()
        .find(|e| e.id == "scout_enemy")
        .unwrap();
    assert_eq!(
        scout.overrides["Transform3D"]["scale"],
        json!([1.0, 1.0, 1.0]),
        "minimized scout_enemy must retain Transform3D.scale = [1.0, 1.0, 1.0] against parent's [0.0, 0.0, 0.0]"
    );
    let resolved_scout = resolve_entity(
        scout,
        "gameplay",
        &ws_reloaded.resolved_prefabs,
        &ws_reloaded.registry,
    )
    .unwrap();
    assert_eq!(
        resolved_scout.components["Transform3D"]["scale"],
        json!([1.0, 1.0, 1.0])
    );

    // Fractional float (`1.5`) on an integer field (`LootDrop.gold` i32 and `Health.armor` u16)
    // MUST be rejected with `ERR_INVALID_FIELD_VALUE`.
    let mut bad_int_files = float_files.clone();
    bad_int_files.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            {
              "id": "room_slime",
              "prefab": "enemy_base",
              "overrides": {
                "LootDrop": { "gold": 1.5 }
              }
            }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&bad_int_files).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    assert_eq!(err.json_path, "/entities/0/overrides/LootDrop/gold");

    let mut bad_u16_files = float_files;
    bad_u16_files.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            {
              "id": "room_slime",
              "prefab": "enemy_base",
              "overrides": {
                "Health": { "armor": 1.5 }
              }
            }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&bad_u16_files).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    assert_eq!(err.json_path, "/entities/0/overrides/Health/armor");
}

#[test]
fn ac1_seeded_property_idempotence_suite() {
    let base_files = build_full_project_files();
    let baseline_ws = ProjectWorkspace::load_from_files(&base_files).unwrap();
    let baseline_canon = baseline_ws.serialize_canonical_files().unwrap();
    let baseline_rev = baseline_ws.revision_hash().unwrap();

    // Pre-parse canonical JSON files into `Value` trees for deterministic randomized perturbation.
    let parsed_json_files: BTreeMap<String, Value> = baseline_canon
        .iter()
        .filter(|(k, _)| k.ends_with(".json"))
        .map(|(k, v)| (k.clone(), parse_json_no_duplicate_keys(v).unwrap()))
        .collect();

    let mut rng = SimRng::from_seed_u64(0x5EED_C0DE_2026_0007);

    for trial in 0..60u32 {
        let mut perturbed_files = BTreeMap::new();
        // Perturb `project.toml` with `-0.0` on gravity zero components on alternating trials.
        let toml_src = if rng.next_bool() {
            baseline_canon["project.toml"].replace("gravity = [0.0,", "gravity = [-0.0,")
        } else {
            baseline_canon["project.toml"].clone()
        };
        perturbed_files.insert("project.toml".to_owned(), toml_src);

        for (rel_path, base_val) in &parsed_json_files {
            let mut val = base_val.clone();

            // For layer documents: shuffle entity order and optionally inject redundant default/parent fields.
            if rel_path.ends_with(".layer.json") {
                if let Some(entities) = val.get_mut("entities").and_then(Value::as_array_mut) {
                    shuffle_with_rng(entities, &mut rng);

                    for ent in entities.iter_mut() {
                        let ent_id = ent
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();

                        // Randomly inject redundant engine defaults on standalone `a_hero`.
                        if ent_id == "a_hero" && rng.next_bool() {
                            if let Some(comps) =
                                ent.get_mut("components").and_then(Value::as_object_mut)
                            {
                                if let Some(tf) =
                                    comps.get_mut("Transform3D").and_then(Value::as_object_mut)
                                {
                                    tf.insert("rot".to_owned(), json!([0.0, 0.0, 0.0, 1.0]));
                                    tf.insert("scale".to_owned(), json!([1.0, 1.0, 1.0]));
                                }
                                if let Some(health) =
                                    comps.get_mut("Health").and_then(Value::as_object_mut)
                                {
                                    health.insert("regen".to_owned(), json!(1.0));
                                    health.insert("armor".to_owned(), json!(0));
                                }
                            }
                        }

                        // Randomly inject redundant parent-matching overrides on `boss_slime`.
                        if ent_id == "boss_slime" && rng.next_bool() {
                            if let Some(ov) =
                                ent.get_mut("overrides").and_then(Value::as_object_mut)
                            {
                                if let Some(health) =
                                    ov.get_mut("Health").and_then(Value::as_object_mut)
                                {
                                    health.insert("hp".to_owned(), json!(500.0));
                                    health.insert("armor".to_owned(), json!(25));
                                }
                                let mut redundant_loot = Map::new();
                                redundant_loot.insert("table_id".to_owned(), json!(3));
                                redundant_loot.insert("gold".to_owned(), json!(25));
                                redundant_loot.insert("guaranteed".to_owned(), json!(true));
                                ov.insert("LootDrop".to_owned(), Value::Object(redundant_loot));
                            }
                        }
                    }
                }
            }

            let compact = rng.next_bool();
            let mut raw = String::new();
            write_perturbed_json(&val, &mut rng, 0, compact, &mut raw);
            perturbed_files.insert(rel_path.clone(), raw);
        }

        let ws_trial = ProjectWorkspace::load_from_files(&perturbed_files)
            .unwrap_or_else(|e| panic!("trial {trial} failed to load: {e}"));
        let canon_trial = ws_trial.serialize_canonical_files().unwrap();
        let rev_trial = ws_trial.revision_hash().unwrap();

        assert_eq!(
            rev_trial, baseline_rev,
            "trial {trial} produced divergent revision_hash"
        );
        assert_eq!(
            canon_trial, baseline_canon,
            "trial {trial} produced divergent canonical files"
        );

        // Verify strict idempotence: canonical(load(canonical(x))) == canonical(x).
        let ws_second = ProjectWorkspace::load_from_files(&canon_trial).unwrap();
        assert_eq!(ws_second.serialize_canonical_files().unwrap(), canon_trial);
        assert_eq!(ws_second.revision_hash().unwrap(), rev_trial);
    }
}

// =============================================================================
// AC-2: Atomic `scene.patch` Rollback & Multi-Layer / Multi-UI / Prefab State Machine
// =============================================================================

#[test]
fn ac2_third_op_invalid_cancels_first_two_ops_atomic_rollback_matrix() {
    let mut ws = ProjectWorkspace::load_from_files(&build_full_project_files()).unwrap();
    let orig_rev = ws.revision_hash().unwrap();
    let orig_files = ws.serialize_canonical_files().unwrap();
    let orig_resolved_prefabs = ws.resolved_prefabs.clone();

    let op1_valid_spawn = PatchOp::SpawnEntity {
        layer: Some("gameplay".to_owned()),
        entity: "temp_staged_entity".to_owned(),
        parent: None,
        prefab: None,
        components: BTreeMap::from([(
            "Transform3D".to_owned(),
            BTreeMap::from([("pos".to_owned(), json!([9.0, 8.0, 7.0]))]),
        )]),
        overrides: BTreeMap::new(),
        removed_components: BTreeSet::new(),
        assets: Default::default(),
    };
    let op2_valid_update = PatchOp::UpdateComponent {
        layer: Some("gameplay".to_owned()),
        entity: "a_hero".to_owned(),
        component: "Health".to_owned(),
        fields: BTreeMap::from([("hp".to_owned(), json!(999.0))]),
    };

    struct RollbackCase {
        name: &'static str,
        base_rev: Option<String>,
        op3: PatchOp,
        expected_code: SceneErrorCode,
        expected_path_prefix: &'static str,
        expected_file: Option<&'static str>,
    }

    let cases = vec![
        RollbackCase {
            name: "unknown_component",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::AddComponent {
                layer: Some("gameplay".to_owned()),
                entity: "temp_staged_entity".to_owned(),
                component: "NonExistentComp".to_owned(),
                fields: BTreeMap::new(),
            },
            expected_code: SceneErrorCode::ErrUnknownComponent,
            expected_path_prefix: "/ops/2/",
            expected_file: None,
        },
        RollbackCase {
            name: "unknown_field",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "a_hero".to_owned(),
                component: "Health".to_owned(),
                fields: BTreeMap::from([("mana".to_owned(), json!(10.0))]),
            },
            expected_code: SceneErrorCode::ErrUnknownField,
            expected_path_prefix: "/ops/2/",
            expected_file: None,
        },
        RollbackCase {
            name: "invalid_field_value_fractional_on_int",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "a_hero".to_owned(),
                component: "LootDrop".to_owned(),
                fields: BTreeMap::from([("gold".to_owned(), json!(3.5))]),
            },
            expected_code: SceneErrorCode::ErrInvalidFieldValue,
            expected_path_prefix: "/ops/2/",
            expected_file: None,
        },
        RollbackCase {
            name: "duplicate_entity_id",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::SpawnEntity {
                layer: Some("lighting".to_owned()),
                entity: "temp_staged_entity".to_owned(),
                parent: None,
                prefab: None,
                components: BTreeMap::new(),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: Default::default(),
            },
            expected_code: SceneErrorCode::ErrDuplicateEntityId,
            expected_path_prefix: "/ops/2/entity",
            expected_file: None,
        },
        RollbackCase {
            name: "cross_layer_hierarchy_cycle",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::ReparentEntity {
                layer: Some("geometry".to_owned()),
                entity: "arena_floor".to_owned(),
                parent: Some("boss_aura".to_owned()),
            },
            expected_code: SceneErrorCode::ErrHierarchyCycle,
            expected_path_prefix: "/ops/2/parent",
            expected_file: None,
        },
        RollbackCase {
            name: "prefab_inheritance_cycle",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::UpdatePrefab {
                prefab: "base_actor".to_owned(),
                extends: Some(Some("slime_boss".to_owned())),
                set_components: BTreeMap::new(),
                remove_components: BTreeSet::new(),
                assets: Default::default(),
            },
            expected_code: SceneErrorCode::ErrPrefabCycle,
            expected_path_prefix: "/ops/2/",
            expected_file: None,
        },
        RollbackCase {
            name: "invalid_ui_dangling_focus_neighbor",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::UpdateUiNode {
                ui: "ui/pause.ui.json".to_owned(),
                node: "resume_btn".to_owned(),
                visible: None,
                interactive: None,
                modal: None,
                focusable: None,
                z_index: None,
                tab_index: None,
                text: None,
                style: None,
                focus_neighbors: Some(FocusNeighborsSpec {
                    up: None,
                    down: Some("nonexistent_button".to_owned()),
                    left: None,
                    right: None,
                }),
                add_child: None,
                remove_child: None,
            },
            expected_code: SceneErrorCode::ErrUiValidation,
            expected_path_prefix: "/ops/2",
            expected_file: None,
        },
        RollbackCase {
            name: "non_cascade_despawn_with_cross_layer_child",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::DespawnEntity {
                layer: Some("gameplay".to_owned()),
                entity: "boss_slime".to_owned(),
                cascade: false,
            },
            expected_code: SceneErrorCode::ErrEntityHasChildren,
            expected_path_prefix: "/ops/2/entity",
            expected_file: None,
        },
        RollbackCase {
            name: "update_prefab_breaks_non_entry_scene_removed_components",
            base_rev: Some(orig_rev.clone()),
            op3: PatchOp::UpdatePrefab {
                prefab: "enemy_base".to_owned(),
                extends: None,
                set_components: BTreeMap::new(),
                remove_components: BTreeSet::from(["Collider".to_owned()]),
                assets: Default::default(),
            },
            expected_code: SceneErrorCode::ErrComponentNotPresent,
            expected_path_prefix: "/ops/2/prefab",
            expected_file: Some("scenes/boss_room/layers/main.layer.json"),
        },
        RollbackCase {
            name: "stale_base_rev",
            base_rev: Some("rev_0000000000000000".to_owned()),
            op3: PatchOp::ReparentEntity {
                layer: Some("lighting".to_owned()),
                entity: "sun_anchor".to_owned(),
                parent: Some("a_hero".to_owned()),
            },
            expected_code: SceneErrorCode::ErrBaseRevMismatch,
            expected_path_prefix: "/base_rev",
            expected_file: None,
        },
    ];

    for case in cases {
        let patch = ScenePatch {
            schema_version: 1,
            base_rev: case.base_rev,
            scene: Some("scenes/level_01".to_owned()),
            ops: vec![op1_valid_spawn.clone(), op2_valid_update.clone(), case.op3],
        };

        let err = ws.apply_patch(&patch).unwrap_err();
        assert_eq!(
            err.code, case.expected_code,
            "case '{}' returned wrong error code: {err}",
            case.name
        );
        assert!(
            err.json_path.starts_with(case.expected_path_prefix),
            "case '{}' expected json_path starting with '{}', got '{}'",
            case.name,
            case.expected_path_prefix,
            err.json_path
        );
        if let Some(expected_file) = case.expected_file {
            assert_eq!(
                err.file.as_deref(),
                Some(expected_file),
                "case '{}' expected file '{expected_file}', got {:?}",
                case.name,
                err.file
            );
        }

        // Strict atomic rollback verification: workspace state is 100% bit-for-bit untouched.
        assert_eq!(
            ws.revision_hash().unwrap(),
            orig_rev,
            "case '{}' mutated revision_hash on failed patch",
            case.name
        );
        assert_eq!(
            ws.serialize_canonical_files().unwrap(),
            orig_files,
            "case '{}' mutated canonical files on failed patch",
            case.name
        );
        assert_eq!(
            ws.resolved_prefabs, orig_resolved_prefabs,
            "case '{}' mutated resolved_prefabs on failed patch",
            case.name
        );
    }
}

#[test]
fn ac2_all_eight_ops_cross_layer_hierarchy_prefab_state_machine_and_multi_ui() {
    let mut ws = ProjectWorkspace::load_from_files(&build_full_project_files()).unwrap();
    let initial_hud_canonical = ws.serialize_canonical_files().unwrap()["ui/hud.ui.json"].clone();

    // 1. Single-layer vs multi-layer `spawn_entity` (`layer: None`).
    let ambiguous_spawn = ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![PatchOp::SpawnEntity {
            layer: None,
            entity: "ambiguous_ent".to_owned(),
            parent: None,
            prefab: None,
            components: BTreeMap::new(),
            overrides: BTreeMap::new(),
            removed_components: BTreeSet::new(),
            assets: Default::default(),
        }],
    };
    let err = ws.apply_patch(&ambiguous_spawn).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrLayerNotFound);
    assert_eq!(err.json_path, "/ops/0/layer");

    let single_layer_spawn = ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/boss_room".to_owned()),
        ops: vec![PatchOp::SpawnEntity {
            layer: None,
            entity: "room_torch".to_owned(),
            parent: None,
            prefab: None,
            components: BTreeMap::from([("LightEmitter".to_owned(), BTreeMap::new())]),
            overrides: BTreeMap::new(),
            removed_components: BTreeSet::new(),
            assets: Default::default(),
        }],
    };
    let receipt = ws.apply_patch(&single_layer_spawn).unwrap();
    assert_eq!(receipt.applied_ops, 1);
    assert!(
        ws.scenes["scenes/boss_room"].layers["main"]
            .entities
            .iter()
            .any(|e| e.id == "room_torch")
    );

    // 2. Positive multi-op transaction exercising ALL 8 canonical ops in one atomic bundle,
    //    including multi-file UI targeting (`ui/pause.ui.json` root vs `ui/hud.ui.json` root).
    let prev_rev = ws.revision_hash().unwrap();
    let all_eight_patch = ScenePatch {
        schema_version: 1,
        base_rev: Some(prev_rev.clone()),
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![
            // 1) spawn_entity
            PatchOp::SpawnEntity {
                layer: Some("gameplay".to_owned()),
                entity: "temp_crate".to_owned(),
                parent: None,
                prefab: None,
                components: BTreeMap::from([(
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), json!([4.0, 0.0, 0.0]))]),
                )]),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: Default::default(),
            },
            // 2) add_component
            PatchOp::AddComponent {
                layer: Some("gameplay".to_owned()),
                entity: "temp_crate".to_owned(),
                component: "Collider".to_owned(),
                fields: BTreeMap::new(),
            },
            // 3) update_component
            PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "a_hero".to_owned(),
                component: "Health".to_owned(),
                fields: BTreeMap::from([("hp".to_owned(), json!(150.0))]),
            },
            // 4) remove_component
            PatchOp::RemoveComponent {
                layer: Some("gameplay".to_owned()),
                entity: "temp_crate".to_owned(),
                component: "Collider".to_owned(),
            },
            // 5) reparent_entity (cross-layer: `sun_anchor` in `lighting` parented to `a_hero` in `gameplay`)
            PatchOp::ReparentEntity {
                layer: Some("lighting".to_owned()),
                entity: "sun_anchor".to_owned(),
                parent: Some("a_hero".to_owned()),
            },
            // 6) despawn_entity
            PatchOp::DespawnEntity {
                layer: Some("gameplay".to_owned()),
                entity: "temp_crate".to_owned(),
                cascade: false,
            },
            // 7) update_prefab
            PatchOp::UpdatePrefab {
                prefab: "slime_boss".to_owned(),
                extends: None,
                set_components: BTreeMap::from([(
                    "Health".to_owned(),
                    BTreeMap::from([("hp".to_owned(), json!(600.0))]),
                )]),
                remove_components: BTreeSet::new(),
                assets: Default::default(),
            },
            // 8) update_ui_node targeting ONLY `ui/pause.ui.json`'s `"root"`
            PatchOp::UpdateUiNode {
                ui: "ui/pause.ui.json".to_owned(),
                node: "root".to_owned(),
                visible: Some(true),
                interactive: None,
                modal: None,
                focusable: None,
                z_index: Some(Some(10)),
                tab_index: None,
                text: None,
                style: None,
                focus_neighbors: None,
                add_child: Some(UiNodeSpec {
                    id: "settings_btn".to_owned(),
                    visible: true,
                    interactive: true,
                    modal: false,
                    focusable: true,
                    z_index: None,
                    tab_index: Some(2),
                    style: Default::default(),
                    text: Some(UiTextSpec {
                        content: "Settings".to_owned(),
                        font_size: 18.0,
                        ..Default::default()
                    }),
                    focus_neighbors: Default::default(),
                    children: Vec::new(),
                }),
                remove_child: None,
            },
        ],
    };

    let receipt = ws.apply_patch(&all_eight_patch).unwrap();
    assert_eq!(receipt.prev_rev, prev_rev);
    assert_eq!(receipt.new_rev, ws.revision_hash().unwrap());
    assert_eq!(receipt.applied_ops, 8);
    assert_ne!(receipt.prev_rev, receipt.new_rev);

    // Verify `ui/pause.ui.json` mutated while `ui/hud.ui.json` remained byte-for-byte untouched!
    let files_after = ws.serialize_canonical_files().unwrap();
    assert_eq!(files_after["ui/hud.ui.json"], initial_hud_canonical);
    assert!(ws.ui_docs["ui/pause.ui.json"].root.visible);
    assert_eq!(ws.ui_docs["ui/pause.ui.json"].root.z_index, Some(10));
    assert!(
        ws.ui_docs["ui/pause.ui.json"]
            .root
            .children
            .iter()
            .any(|c| c.id == "settings_btn")
    );
    assert_eq!(
        ws.resolved_prefabs["prefabs/slime_boss.prefab.json"].components["Health"]["hp"],
        json!(600.0)
    );

    // 3. Cross-layer cascade despawn: `sun_anchor` (in `lighting`) is parented to `a_hero` (in `gameplay`).
    let non_cascade = ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![PatchOp::DespawnEntity {
            layer: Some("gameplay".to_owned()),
            entity: "a_hero".to_owned(),
            cascade: false,
        }],
    };
    let err = ws.apply_patch(&non_cascade).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrEntityHasChildren);
    assert_eq!(err.json_path, "/ops/0/entity");

    let cascade_despawn = ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![PatchOp::DespawnEntity {
            layer: Some("gameplay".to_owned()),
            entity: "a_hero".to_owned(),
            cascade: true,
        }],
    };
    ws.apply_patch(&cascade_despawn).unwrap();
    assert!(
        !ws.scenes["scenes/level_01"].layers["gameplay"]
            .entities
            .iter()
            .any(|e| e.id == "a_hero")
    );
    assert!(
        !ws.scenes["scenes/level_01"].layers["lighting"]
            .entities
            .iter()
            .any(|e| e.id == "sun_anchor")
    );

    // 4. Prefab-instance component state machine on `scout_enemy` (instantiates `enemy_base`).
    //    a) `remove_component` on inherited component (`Collider`) -> recorded in `removed_components`.
    ws.apply_patch(&ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![PatchOp::RemoveComponent {
            layer: Some("gameplay".to_owned()),
            entity: "scout_enemy".to_owned(),
            component: "Collider".to_owned(),
        }],
    })
    .unwrap();
    let scout = ws.scenes["scenes/level_01"].layers["gameplay"]
        .entities
        .iter()
        .find(|e| e.id == "scout_enemy")
        .unwrap();
    assert!(scout.removed_components.contains("Collider"));
    assert!(!scout.overrides.contains_key("Collider"));

    //    b) `update_component` on that removed component -> ERR_COMPONENT_NOT_PRESENT.
    let err = ws
        .apply_patch(&ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/level_01".to_owned()),
            ops: vec![PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "scout_enemy".to_owned(),
                component: "Collider".to_owned(),
                fields: BTreeMap::from([("friction".to_owned(), json!(0.25))]),
            }],
        })
        .unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);

    //    c) `add_component` on an active component (`Health`) -> ERR_COMPONENT_ALREADY_EXISTS.
    let err = ws
        .apply_patch(&ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/level_01".to_owned()),
            ops: vec![PatchOp::AddComponent {
                layer: Some("gameplay".to_owned()),
                entity: "scout_enemy".to_owned(),
                component: "Health".to_owned(),
                fields: BTreeMap::new(),
            }],
        })
        .unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrComponentAlreadyExists);

    //    d) `add_component` on removed `Collider` -> resurrects cleanly (removed from `removed_components`),
    //       followed by `update_component` succeeding.
    ws.apply_patch(&ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![
            PatchOp::AddComponent {
                layer: Some("gameplay".to_owned()),
                entity: "scout_enemy".to_owned(),
                component: "Collider".to_owned(),
                fields: BTreeMap::new(),
            },
            PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "scout_enemy".to_owned(),
                component: "Collider".to_owned(),
                fields: BTreeMap::from([("friction".to_owned(), json!(0.25))]),
            },
        ],
    })
    .unwrap();
    let scout = ws.scenes["scenes/level_01"].layers["gameplay"]
        .entities
        .iter()
        .find(|e| e.id == "scout_enemy")
        .unwrap();
    assert!(!scout.removed_components.contains("Collider"));
    assert_eq!(scout.overrides["Collider"]["friction"], json!(0.25));

    //    e) `add_component` + `remove_component` on a locally added component (`LightEmitter`, not
    //       in `enemy_base`) -> deleted from `overrides` WITHOUT polluting `removed_components`.
    ws.apply_patch(&ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/level_01".to_owned()),
        ops: vec![
            PatchOp::AddComponent {
                layer: Some("gameplay".to_owned()),
                entity: "scout_enemy".to_owned(),
                component: "LightEmitter".to_owned(),
                fields: BTreeMap::from([("intensity".to_owned(), json!(4.0))]),
            },
            PatchOp::RemoveComponent {
                layer: Some("gameplay".to_owned()),
                entity: "scout_enemy".to_owned(),
                component: "LightEmitter".to_owned(),
            },
        ],
    })
    .unwrap();
    let scout = ws.scenes["scenes/level_01"].layers["gameplay"]
        .entities
        .iter()
        .find(|e| e.id == "scout_enemy")
        .unwrap();
    assert!(!scout.overrides.contains_key("LightEmitter"));
    assert!(!scout.removed_components.contains("LightEmitter"));
}

// =============================================================================
// AC-3: Prefab Cycles, Unknown Component/Field & Duplicate Key Exact Diagnostics
// =============================================================================

#[test]
fn ac3_prefab_cycles_unknown_keys_raw_parent_and_duplicate_keys_diagnostics() {
    let base_files = build_full_project_files();
    let ws = ProjectWorkspace::load_from_files(&base_files).unwrap();

    // 1. Self-cycle (A -> A), 2-cycle (A -> B -> A), 3-cycle (A -> B -> C -> A) -> ERR_PREFAB_CYCLE at "/extends".
    let mk_prefab = |id: &str, extends: &str| PrefabDocument {
        schema_version: 1,
        id: id.to_owned(),
        extends: Some(extends.to_owned()),
        components: BTreeMap::new(),
        removed_components: BTreeSet::new(),
        assets: Default::default(),
    };

    let self_cycle = BTreeMap::from([("prefabs/a.prefab.json".to_owned(), mk_prefab("a", "a"))]);
    let err = resolve_all_prefabs(&self_cycle, &ws.registry).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
    assert_eq!(err.json_path, "/extends");

    let two_cycle = BTreeMap::from([
        ("prefabs/a.prefab.json".to_owned(), mk_prefab("a", "b")),
        ("prefabs/b.prefab.json".to_owned(), mk_prefab("b", "a")),
    ]);
    let err = resolve_all_prefabs(&two_cycle, &ws.registry).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
    assert_eq!(err.json_path, "/extends");

    let three_cycle = BTreeMap::from([
        ("prefabs/a.prefab.json".to_owned(), mk_prefab("a", "b")),
        ("prefabs/b.prefab.json".to_owned(), mk_prefab("b", "c")),
        ("prefabs/c.prefab.json".to_owned(), mk_prefab("c", "a")),
    ]);
    let err = resolve_all_prefabs(&three_cycle, &ws.registry).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
    assert_eq!(err.json_path, "/extends");

    // 2. Unknown component key on prefab, entity, and patch -> ERR_UNKNOWN_COMPONENT (NEVER shadowed).
    let mut bad_prefab = base_files.clone();
    bad_prefab.insert(
        "prefabs/base_actor.prefab.json".to_owned(),
        r#"{ "schema_version": 1, "id": "base_actor", "components": { "MagicAura": {} } }"#
            .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&bad_prefab).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
    assert_eq!(err.json_path, "/components/MagicAura");

    let mut bad_entity = base_files.clone();
    bad_entity.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            { "id": "mystery", "components": { "GhostComp": {} } }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&bad_entity).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
    assert_eq!(err.json_path, "/entities/0/components/GhostComp");

    let patch_unknown_comp = r#"{
      "schema_version": 1,
      "scene": "scenes/level_01",
      "ops": [
        { "op": "add_component", "layer": "gameplay", "entity": "a_hero", "component": "GhostComp", "fields": {} }
      ]
    }"#;
    let err = ScenePatch::from_json_str(patch_unknown_comp, &ws.schemas).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrUnknownComponent);
    assert_eq!(err.json_path, "/ops/0/component");

    // 3. Unknown field key -> ERR_UNKNOWN_FIELD with exact json_path.
    let mut bad_field = base_files.clone();
    bad_field.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            { "id": "bad_f", "components": { "Health": { "stamina": 10.0 } } }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&bad_field).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrUnknownField);
    assert_eq!(err.json_path, "/entities/0/components/Health/stamina");

    // 4. Duplicate JSON keys -> ERR_DUPLICATE_KEY with exact json_path.
    let mut dup_key_files = base_files.clone();
    dup_key_files.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            { "id": "dup_ent", "components": { "Health": { "hp": 10.0, "hp": 20.0 } } }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&dup_key_files).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrDuplicateKey);
    assert_eq!(err.json_path, "/entities/0/components/Health/hp");

    // 5. Numeric-only entity ID "0" -> ERR_INVALID_SEMANTIC_ID (zero array-index addressing).
    let mut numeric_id_files = base_files.clone();
    numeric_id_files.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            { "id": "0" }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&numeric_id_files).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidSemanticId);
    assert_eq!(err.json_path, "/entities/0/id");

    // 6. Directly authored raw ECS `"Parent": {"entity": [0, 0]}` -> ERR_INVALID_FIELD_VALUE with exact json_path.
    let mut raw_parent_files = base_files;
    raw_parent_files.insert(
        "scenes/boss_room/layers/main.layer.json".to_owned(),
        r#"{
          "schema_version": 1,
          "name": "main",
          "entities": [
            { "id": "bad_parent", "components": { "Parent": { "entity": [0, 0] } } }
          ]
        }"#
        .to_owned(),
    );
    let err = ProjectWorkspace::load_from_files(&raw_parent_files).unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    assert_eq!(err.json_path, "/entities/0/components/Parent");
}

// =============================================================================
// AC-4: Embedded Draft 2020-12 Schemas & Hardened `project.toml`
// =============================================================================

#[test]
fn ac4_embedded_draft_2020_12_schemas_and_toml_boundaries() {
    let base_files = build_full_project_files();
    let ws = ProjectWorkspace::load_from_files(&base_files).unwrap();
    let schemas: &SchemaRegistry = &ws.schemas;

    // 1. All 6 embedded schemas carry Draft 2020-12 `$schema` URI.
    for kind in SchemaKind::ALL {
        let schema_doc = schemas.schema(kind);
        assert_eq!(
            schema_doc.get("$schema").and_then(Value::as_str),
            Some(DRAFT_2020_12_SCHEMA_URI),
            "schema {kind:?} must declare Draft 2020-12 $schema URI"
        );
    }

    // Validate valid fixtures and reject violations for every single SchemaKind.
    assert!(
        schemas
            .validate_json_str(SchemaKind::Scene, &base_files["scenes/level_01/scene.json"])
            .is_ok()
    );
    assert!(
        schemas
            .validate_json_str(
                SchemaKind::Scene,
                r#"{ "schema_version": 1, "id": "s", "camera": {} }"#
            )
            .is_err()
    );

    assert!(
        schemas
            .validate_json_str(
                SchemaKind::Layer,
                &base_files["scenes/level_01/layers/gameplay.layer.json"]
            )
            .is_ok()
    );
    assert!(
        schemas
            .validate_json_str(
                SchemaKind::Layer,
                r#"{ "schema_version": 1, "name": "main", "unexpected": true }"#
            )
            .is_err()
    );

    assert!(
        schemas
            .validate_json_str(
                SchemaKind::Prefab,
                &base_files["prefabs/slime_boss.prefab.json"]
            )
            .is_ok()
    );
    assert!(
        schemas
            .validate_json_str(SchemaKind::Prefab, r#"{ "schema_version": 1 }"#)
            .is_err()
    );

    assert!(
        schemas
            .validate_json_str(
                SchemaKind::Components,
                &base_files["schemas/components.json"]
            )
            .is_ok()
    );
    assert!(
        schemas
            .validate_json_str(
                SchemaKind::Components,
                r#"{ "schema_version": 99, "components": {} }"#
            )
            .unwrap_err()
            .code
            == SceneErrorCode::ErrUnsupportedSchemaVersion
    );

    assert!(
        schemas
            .validate_json_str(SchemaKind::Ui, &base_files["ui/hud.ui.json"])
            .is_ok()
    );
    assert!(
        schemas
            .validate_json_str(SchemaKind::Ui, r#"{ "schema_version": 1 }"#)
            .is_err()
    );

    let valid_patch = r#"{
      "schema_version": 1,
      "ops": [
        { "op": "reparent_entity", "entity": "boss_slime", "parent": null }
      ]
    }"#;
    assert!(
        schemas
            .validate_json_str(SchemaKind::ScenePatch, valid_patch)
            .is_ok()
    );
    assert_eq!(
        schemas
            .validate_json_str(
                SchemaKind::ScenePatch,
                r#"{ "schema_version": 1, "ops": [] }"#
            )
            .unwrap_err()
            .code,
        SceneErrorCode::ErrEmptyPatch
    );

    // 2. `project.toml` loads all 4 profiles (`Pure2D`, `Side25D`, `Hd2D`, `Full3D`) into
    //    `WorldProfileConfig`, `FixedTick`, and `InputActionMap`.
    for (profile, plane, expected_profile, expected_plane) in [
        ("Pure2D", "XY", WorldProfile::Pure2D, PhysicsPlane::XY),
        ("Side25D", "XY", WorldProfile::Side25D, PhysicsPlane::XY),
        ("Hd2D", "XZ", WorldProfile::Hd2D, PhysicsPlane::XZ),
        ("Full3D", "XY", WorldProfile::Full3D, PhysicsPlane::XY),
    ] {
        let toml = format!(
            r#"
schema_version = 1
name = "profile_{profile}"
profile = "{profile}"
physics_plane = "{plane}"
gravity = [0.0, -9.81, 0.0]

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.dodge]
keys = ["key_k"]
"#
        );
        let cfg = ProjectConfig::from_toml_str(&toml).unwrap();
        assert_eq!(cfg.to_fixed_tick().unwrap(), FixedTick::HZ_60);
        let wp = cfg.to_world_profile_config().unwrap();
        assert_eq!(wp.world_profile().unwrap(), expected_profile);
        assert_eq!(wp.plane().unwrap(), expected_plane);
        let input = cfg.to_input_action_map().unwrap();
        assert_eq!(input.key_action(KeyCode::KeyK), Some("dodge"));
        assert_eq!(
            input.key_action(KeyCode::Enter),
            Some(tethys_sim::ACTION_UI_CONFIRM)
        );
    }

    // 3. Rejects `Side25D` + `XZ`.
    let err = ProjectConfig::from_toml_str(
        r#"
name = "bad_side"
profile = "Side25D"
physics_plane = "XZ"
"#,
    )
    .unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    assert_eq!(err.json_path, "/physics_plane");

    // 4. Rejects default UI binding collision when `include_default_ui_bindings = true`, accepts when `false`.
    let err = ProjectConfig::from_toml_str(
        r#"
name = "ui_collision"
profile = "Pure2D"

[input]
include_default_ui_bindings = true

[input.actions.fire]
keys = ["enter"]
"#,
    )
    .unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInputBindingConflict);
    assert_eq!(err.json_path, "/input/actions/fire/keys/0");

    let cfg_no_defaults = ProjectConfig::from_toml_str(
        r#"
name = "ui_no_defaults"
profile = "Pure2D"

[input]
include_default_ui_bindings = false

[input.actions.fire]
keys = ["enter"]
"#,
    )
    .unwrap();
    assert_eq!(
        cfg_no_defaults
            .to_input_action_map()
            .unwrap()
            .key_action(KeyCode::Enter),
        Some("fire")
    );

    // 5. Rejects `NaN`, `+Inf`, `-Inf` in `gravity` with `ERR_NON_FINITE_NUMBER` + exact `/gravity/<i>`.
    for (gravity_lit, expected_path) in [
        ("[nan, -9.81, 0.0]", "/gravity/0"),
        ("[0.0, +inf, 0.0]", "/gravity/1"),
        ("[0.0, -9.81, -inf]", "/gravity/2"),
    ] {
        let toml = format!("name = \"nf\"\nprofile = \"Full3D\"\ngravity = {gravity_lit}\n");
        let err = ProjectConfig::from_toml_str(&toml).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrNonFiniteNumber);
        assert_eq!(err.json_path, expected_path);
    }

    // 6. Rejects `fixed_dt.den = 0` and `fixed_dt.num = 0`.
    let err = ProjectConfig::from_toml_str(
        "name = \"zden\"\nprofile = \"Full3D\"\n[fixed_dt]\nnum = 1\nden = 0\n",
    )
    .unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    assert_eq!(err.json_path, "/fixed_dt/den");

    let err = ProjectConfig::from_toml_str(
        "name = \"znum\"\nprofile = \"Full3D\"\n[fixed_dt]\nnum = 0\nden = 60\n",
    )
    .unwrap_err();
    assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
    assert_eq!(err.json_path, "/fixed_dt/num");

    // 7. Normalizes `-0.0` to `+0.0` in memory and in `to_canonical_toml()`.
    let mut cfg_neg_zero = ProjectConfig::from_toml_str(
        "name = \"negz\"\nprofile = \"Pure2D\"\ngravity = [-0.0, -9.81, -0.0]\n",
    )
    .unwrap();
    assert_eq!(cfg_neg_zero.gravity[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(cfg_neg_zero.gravity[2].to_bits(), 0.0_f32.to_bits());
    let canon_toml = cfg_neg_zero.to_canonical_toml().unwrap();
    assert!(!canon_toml.contains("-0.0"));

    // Directly mutate in-memory `gravity` to `-0.0` and verify `to_canonical_toml()` normalizes it.
    cfg_neg_zero.gravity = [-0.0, -9.81, -0.0];
    assert_eq!(cfg_neg_zero.gravity[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(cfg_neg_zero.gravity[2].to_bits(), (-0.0_f32).to_bits());
    let canon_toml_from_mem = cfg_neg_zero.to_canonical_toml().unwrap();
    assert!(!canon_toml_from_mem.contains("-0.0"));
}

// =============================================================================
// AC-5: Pre-Baked `ScenePrefabSpawner`, Frame-0 ECS Hydration & Atomic `save_to_dir`
// =============================================================================

#[test]
fn ac5_prebaked_spawner_frame0_hydration_and_atomic_save_pruning() {
    let mut ws = ProjectWorkspace::load_from_files(&build_full_project_files()).unwrap();
    let (mut world, catalog) = build_world_and_catalog(&ws);

    // 1. Hydrate multi-layer `scenes/level_01` into ECS `World`.
    let hydrated = ws
        .hydrate_scene_into_world("scenes/level_01", &mut world, &catalog)
        .unwrap();

    // Exact `(topological_depth, layer_index, entity_id)` spawn order:
    // - depth 0, layer 0 (`geometry`): `arena_floor`, `z_pillar`
    // - depth 0, layer 1 (`gameplay`): `a_hero`
    // - depth 0, layer 2 (`lighting`): `sun_anchor`
    // - depth 1, layer 1 (`gameplay`): `boss_slime`, `scout_enemy`
    // - depth 2, layer 2 (`lighting`): `boss_aura`
    assert_eq!(
        hydrated.spawn_order,
        vec![
            "arena_floor",
            "z_pillar",
            "a_hero",
            "sun_anchor",
            "boss_slime",
            "scout_enemy",
            "boss_aura",
        ]
    );
    for (idx, semantic_id) in hydrated.spawn_order.iter().enumerate() {
        assert_eq!(hydrated.entity_ids[semantic_id].index, idx as u32);
    }

    let floor_id = hydrated.entity_ids["arena_floor"];
    let hero_id = hydrated.entity_ids["a_hero"];
    let sun_id = hydrated.entity_ids["sun_anchor"];
    let boss_id = hydrated.entity_ids["boss_slime"];
    let aura_id = hydrated.entity_ids["boss_aura"];

    // Verify `Parent(EntityId)` cross-layer wiring.
    assert!(world.get::<Parent>(floor_id).unwrap().is_none());
    assert_eq!(
        world.get::<Parent>(boss_id).unwrap().copied(),
        Some(Parent::new(floor_id))
    );
    assert_eq!(
        world.get::<Parent>(aura_id).unwrap().copied(),
        Some(Parent::new(boss_id))
    );

    let read_f32 =
        |bytes: &[u8], off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let read_u16 =
        |bytes: &[u8], off: usize| u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
    let read_u32 =
        |bytes: &[u8], off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let read_i32 =
        |bytes: &[u8], off: usize| i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let read_vec4 = |bytes: &[u8], off: usize| {
        [
            read_f32(bytes, off),
            read_f32(bytes, off + 4),
            read_f32(bytes, off + 8),
            read_f32(bytes, off + 12),
        ]
    };

    let health_layout = catalog.by_name("Health").unwrap();
    let loot_layout = catalog.by_name("LootDrop").unwrap();
    let light_layout = catalog.by_name("LightEmitter").unwrap();

    // Verify omitted non-zero default-expanded POD fields on `a_hero`:
    let hero_tf = world.get::<Transform3D>(hero_id).unwrap().unwrap();
    assert_eq!(hero_tf.pos, [1.0, 2.0, 3.0]);
    assert_eq!(hero_tf.rot, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(hero_tf.scale, [1.0, 1.0, 1.0]);

    let hero_health = world.get_raw(hero_id, health_layout.id).unwrap().unwrap();
    assert_eq!(
        read_f32(hero_health, health_layout.field("hp").unwrap().offset),
        120.0
    );
    assert_eq!(
        read_f32(hero_health, health_layout.field("regen").unwrap().offset),
        1.0
    );
    assert_eq!(
        read_u16(hero_health, health_layout.field("armor").unwrap().offset),
        0
    );

    let hero_loot = world.get_raw(hero_id, loot_layout.id).unwrap().unwrap();
    assert_eq!(
        read_u32(hero_loot, loot_layout.field("table_id").unwrap().offset),
        1
    );
    assert_eq!(
        read_i32(hero_loot, loot_layout.field("gold").unwrap().offset),
        10
    );
    assert_eq!(
        hero_loot[loot_layout.field("guaranteed").unwrap().offset],
        0
    );

    // Verify omitted non-zero default-expanded POD fields on `sun_anchor`:
    let sun_light = world.get_raw(sun_id, light_layout.id).unwrap().unwrap();
    assert_eq!(
        read_vec4(sun_light, light_layout.field("color").unwrap().offset),
        [1.0, 1.0, 1.0, 1.0]
    );
    assert_eq!(
        read_f32(sun_light, light_layout.field("intensity").unwrap().offset),
        1.0
    );

    // Verify native + custom default-expanded POD payloads on `boss_slime`:
    // `enemy_base` removed `RigidBody`; `slime_boss` kept `Collider`, set `Health.{hp: 500, armor: 25}`,
    // `LootDrop.{table_id: 3, gold: 25, guaranteed: true}`, `Transform3D.scale = [2, 2, 2]`;
    // `boss_slime` overrode `Health.regen = 1.0` and `Transform3D.pos = [2, 1, 4]`.
    assert!(world.get::<RigidBody>(boss_id).unwrap().is_none());
    let boss_collider = world.get::<Collider>(boss_id).unwrap().unwrap();
    assert_eq!(boss_collider.half_extents, [0.5, 0.5, 0.5]);
    assert_eq!(boss_collider.friction, 0.5);
    assert_eq!(boss_collider.density, 1.0);
    assert_eq!(boss_collider.collision_groups, u32::MAX);
    assert_eq!(boss_collider.collision_mask, u32::MAX);
    let boss_tf = world.get::<Transform3D>(boss_id).unwrap().unwrap();
    assert_eq!(boss_tf.pos, [2.0, 1.0, 4.0]);
    assert_eq!(boss_tf.rot, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(boss_tf.scale, [2.0, 2.0, 2.0]);

    let boss_health = world.get_raw(boss_id, health_layout.id).unwrap().unwrap();
    assert_eq!(
        read_f32(boss_health, health_layout.field("hp").unwrap().offset),
        500.0
    );
    assert_eq!(
        read_f32(boss_health, health_layout.field("regen").unwrap().offset),
        1.0
    );
    assert_eq!(
        read_u16(boss_health, health_layout.field("armor").unwrap().offset),
        25
    );

    let boss_loot = world.get_raw(boss_id, loot_layout.id).unwrap().unwrap();
    assert_eq!(
        read_u32(boss_loot, loot_layout.field("table_id").unwrap().offset),
        3
    );
    assert_eq!(
        read_i32(boss_loot, loot_layout.field("gold").unwrap().offset),
        25
    );
    assert_eq!(
        boss_loot[loot_layout.field("guaranteed").unwrap().offset],
        1
    );

    // Verify synchronized Frame-0 `GlobalTransform3D` across all 3 layers:
    // - `arena_floor`: local pos [10, 0, -5], scale [1, 1, 1] -> world [10, 0, -5]
    // - `boss_slime`:  local pos [ 2, 1,  4], scale [2, 2, 2] -> world [12, 1, -1]
    // - `boss_aura`:   local pos [ 0, 3,  0] (under boss_slime scale 2 -> offset [0, 6, 0]) -> world [12, 7, -1]
    assert_eq!(
        world
            .get::<GlobalTransform3D>(floor_id)
            .unwrap()
            .unwrap()
            .translation()
            .to_array(),
        [10.0, 0.0, -5.0]
    );
    assert_eq!(
        world
            .get::<GlobalTransform3D>(boss_id)
            .unwrap()
            .unwrap()
            .translation()
            .to_array(),
        [12.0, 1.0, -1.0]
    );
    assert_eq!(
        world
            .get::<GlobalTransform3D>(aura_id)
            .unwrap()
            .unwrap()
            .translation()
            .to_array(),
        [12.0, 7.0, -1.0]
    );

    // 2. Spawn via pre-baked `workspace.prefab_spawner()` with call-site overrides.
    let spawner = ws.prefab_spawner();
    let mut overrides: ComponentOverrideMap = BTreeMap::new();
    overrides.insert(
        "Health".to_owned(),
        BTreeMap::from([("hp".to_owned(), json!(777.0))]),
    );
    overrides.insert(
        "Transform3D".to_owned(),
        BTreeMap::from([("pos".to_owned(), json!([5.0, 6.0, 7.0]))]),
    );
    let spawned_id = spawner
        .spawn_prefab(&mut world, &catalog, "slime_boss", &overrides)
        .unwrap();

    let spawned_tf = world.get::<Transform3D>(spawned_id).unwrap().unwrap();
    assert_eq!(spawned_tf.pos, [5.0, 6.0, 7.0]);
    assert_eq!(spawned_tf.rot, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(spawned_tf.scale, [2.0, 2.0, 2.0]);
    let spawned_health = world
        .get_raw(spawned_id, health_layout.id)
        .unwrap()
        .unwrap();
    assert_eq!(
        read_f32(spawned_health, health_layout.field("hp").unwrap().offset),
        777.0
    );
    assert_eq!(
        read_f32(spawned_health, health_layout.field("regen").unwrap().offset),
        0.0
    );
    assert_eq!(
        read_u16(spawned_health, health_layout.field("armor").unwrap().offset),
        25
    );
    let spawned_loot = world.get_raw(spawned_id, loot_layout.id).unwrap().unwrap();
    assert_eq!(
        read_u32(spawned_loot, loot_layout.field("table_id").unwrap().offset),
        3
    );
    assert_eq!(
        read_i32(spawned_loot, loot_layout.field("gold").unwrap().offset),
        25
    );
    assert_eq!(
        spawned_loot[loot_layout.field("guaranteed").unwrap().offset],
        1
    );
    assert!(world.get::<RigidBody>(spawned_id).unwrap().is_none());
    let spawned_collider = world.get::<Collider>(spawned_id).unwrap().unwrap();
    assert_eq!(spawned_collider.half_extents, [0.5, 0.5, 0.5]);
    assert_eq!(spawned_collider.friction, 0.5);
    assert_eq!(spawned_collider.density, 1.0);
    assert_eq!(spawned_collider.collision_groups, u32::MAX);
    assert_eq!(spawned_collider.collision_mask, u32::MAX);

    // 3. Atomic `save_to_dir` pruning while preserving unmanaged files (`scripts/demo.luau`).
    let tmp = TempWorkspaceDir::new("ac5_save_prune");
    ws.save_to_dir(tmp.path()).unwrap();

    let demo_script_path = tmp.path().join("scripts/demo.luau");
    std::fs::create_dir_all(demo_script_path.parent().unwrap()).unwrap();
    std::fs::write(&demo_script_path, "return function(dt) return dt end\n").unwrap();

    // Remove `lighting` layer, `prefabs/slime_boss.prefab.json` (and its instance `boss_slime`), and `ui/pause.ui.json`.
    {
        let level1 = ws.scenes.get_mut("scenes/level_01").unwrap();
        level1.scene.layers.retain(|l| l != "lighting");
        level1.layers.remove("lighting");
        level1
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .retain(|e: &EntitySpec| e.id != "boss_slime");
        level1.scene.ui.retain(|u| u != "ui/pause.ui.json");
    }
    ws.prefabs.remove("prefabs/slime_boss.prefab.json");
    ws.ui_docs.remove("ui/pause.ui.json");
    ws.validate_and_canonicalize().unwrap();

    let expected_rev = ws.revision_hash().unwrap();
    ws.save_to_dir(tmp.path()).unwrap();

    assert!(
        !tmp.path()
            .join("scenes/level_01/layers/lighting.layer.json")
            .exists()
    );
    assert!(!tmp.path().join("prefabs/slime_boss.prefab.json").exists());
    assert!(!tmp.path().join("ui/pause.ui.json").exists());

    let reloaded = ProjectWorkspace::load_from_dir(tmp.path()).unwrap();
    assert_eq!(reloaded.revision_hash().unwrap(), expected_rev);
    assert_eq!(
        std::fs::read_to_string(&demo_script_path).unwrap(),
        "return function(dt) return dt end\n"
    );
}
