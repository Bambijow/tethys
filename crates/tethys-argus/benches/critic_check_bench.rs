//! Criterion benchmark for `tethys_argus::critic_check` on a realistic 500-entity + 10 `--!strict`
//! Luau script scene (Exit Gate M1 / AC-2 `<= 15 ms` target).

use std::collections::BTreeMap;

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use tethys_argus::{CheckOptions, critic_check};
use tethys_scene::ProjectWorkspace;
use tethys_sim::ColliderFlags;

fn build_500_entity_10_script_workspace() -> (ProjectWorkspace, BTreeMap<String, String>) {
    let pre_scripts: Vec<String> = (0..5)
        .map(|i| format!("\"scripts/pre_{i:02}.luau\""))
        .collect();
    let post_scripts: Vec<String> = (5..10)
        .map(|i| format!("\"scripts/post_{i:02}.luau\""))
        .collect();

    let project_toml = format!(
        r#"
schema_version = 1
name = "critic_check_bench_500"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = [{}]
post_physics = [{}]
"#,
        pre_scripts.join(", "),
        post_scripts.join(", ")
    );

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "ActorStats": {
                "fields": [
                    { "name": "health", "type": "f32", "default": 100.0 },
                    { "name": "stamina", "type": "f32", "default": 50.0 },
                    { "name": "score", "type": "u32", "default": 0 },
                    { "name": "active", "type": "bool", "default": true }
                ]
            }
        }
    }"#;

    let crate_prefab = r#"{
        "schema_version": 1,
        "id": "CratePrefab",
        "components": {
            "Transform3D": { "pos": [0.0, 2.0, 0.0] },
            "RigidBody": { "body_type": 0 },
            "Collider": {
                "shape_kind": 0,
                "half_extents": [0.4, 0.4, 0.4]
            },
            "ActorStats": {
                "health": 100.0,
                "stamina": 50.0,
                "score": 1,
                "active": true
            }
        }
    }"#;

    let hud_ui = r#"{
        "schema_version": 1,
        "root": {
            "id": "Root",
            "style": {
                "width": { "px": 1280.0 },
                "height": { "px": 720.0 }
            },
            "children": []
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 10.0, 20.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 20.0
        },
        "layers": ["terrain", "actors"],
        "ui": ["ui/hud.ui.json"]
    }"#;

    // 50 static terrain tiles spaced cleanly along X (no overlaps).
    let mut terrain_entities = Vec::with_capacity(50);
    for i in 0..50usize {
        let x = (i as f32) * 4.0;
        terrain_entities.push(format!(
            r#"{{
                "id": "tile_{i:03}",
                "components": {{
                    "Transform3D": {{ "pos": [{x:.2}, -0.5, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {},
                        "half_extents": [1.8, 0.5, 1.0]
                    }}
                }}
            }}"#,
            ColliderFlags::STATIC
        ));
    }
    let terrain_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "terrain",
            "entities": [{}]
        }}"#,
        terrain_entities.join(",")
    );

    // 50 dynamic prefab-backed entities + 400 gameplay/prop entities with custom components
    // (total = 500 entities: 50 static terrain + 50 dynamic prefab bodies + 400 props/actors).
    let mut actor_entities = Vec::with_capacity(450);
    for i in 0..50usize {
        let x = (i as f32) * 4.0;
        actor_entities.push(format!(
            r#"{{
                "id": "actor_{i:03}",
                "prefab": "prefabs/crate.prefab.json",
                "overrides": {{
                    "Transform3D": {{ "pos": [{x:.2}, 1.5, 0.0] }},
                    "ActorStats": {{ "score": {i} }}
                }}
            }}"#
        ));
    }
    for i in 50..450usize {
        let col = i % 50;
        let row = i / 50;
        let x = (col as f32) * 4.0;
        let y = 3.5 + (row as f32) * 2.0;
        actor_entities.push(format!(
            r#"{{
                "id": "prop_{i:03}",
                "components": {{
                    "Transform3D": {{ "pos": [{x:.2}, {y:.2}, 0.0] }},
                    "ActorStats": {{ "health": 100.0, "stamina": 50.0, "score": {i}, "active": true }}
                }}
            }}"#
        ));
    }
    let actors_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "actors",
            "entities": [{}]
        }}"#,
        actor_entities.join(",")
    );

    let mut files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml),
        (
            "schemas/components.json".to_owned(),
            components_json.to_owned(),
        ),
        (
            "prefabs/crate.prefab.json".to_owned(),
            crate_prefab.to_owned(),
        ),
        ("ui/hud.ui.json".to_owned(), hud_ui.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/terrain.layer.json".to_owned(),
            terrain_layer,
        ),
        (
            "scenes/arena/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
    ]);

    let mut scripts = BTreeMap::new();
    for i in 0..5usize {
        let path = format!("scripts/pre_{i:02}.luau");
        let src = format!(
            r#"--!strict
local M = {{}}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({{ "Transform3D", "ActorStats" }}, function(batch)
        if batch.count > 0 then
            local sbuf = batch.ActorStats.buffer
            local h_off: number = batch.ActorStats.offsets.health
            local cur: number = buffer.readf32(sbuf, h_off)
            buffer.writef32(sbuf, h_off, cur + ({i}.0 * 0.0))
        end
    end)
end

return M
"#
        );
        files.insert(path.clone(), src.clone());
        scripts.insert(path, src);
    }
    for i in 5..10usize {
        let path = format!("scripts/post_{i:02}.luau");
        let src = format!(
            r#"--!strict
local M = {{}}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    world:query({{ "ActorStats" }}, function(batch)
        if batch.count > 0 then
            local sbuf = batch.ActorStats.buffer
            local st_off: number = batch.ActorStats.offsets.stamina
            local cur: number = buffer.readf32(sbuf, st_off)
            buffer.writef32(sbuf, st_off, cur + ({i}.0 * 0.0))
        end
    end)
end

return M
"#
        );
        files.insert(path.clone(), src.clone());
        scripts.insert(path, src);
    }

    let workspace = ProjectWorkspace::load_from_files(&files)
        .expect("500-entity + 10-script benchmark workspace must load cleanly");
    (workspace, scripts)
}

fn bench_critic_check_500_entities_10_scripts(c: &mut Criterion) {
    let (workspace, scripts) = build_500_entity_10_script_workspace();
    let options = CheckOptions::default();

    // Sanity check once outside the timed loop.
    let report = critic_check(&workspace, &scripts, &options);
    assert!(
        report.ok,
        "expected benchmark scene to pass critic_check, diagnostics: {:?}",
        report.diagnostics
    );
    assert_eq!(report.checked_entities, 500);
    assert_eq!(report.checked_scripts, 10);

    c.bench_function("critic_check_500_entities_10_scripts", |b| {
        b.iter(|| {
            let out = critic_check(
                black_box(&workspace),
                black_box(&scripts),
                black_box(&options),
            );
            assert!(out.ok);
            black_box(out)
        });
    });
}

criterion_group!(benches, bench_critic_check_500_entities_10_scripts);
criterion_main!(benches);
