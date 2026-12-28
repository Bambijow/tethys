//! Open-Argus (`tethys-argus`) Asset Integration & Acceptance Suite (Issue #9 / T-09: AC-3 & AC-4).
//!
//! Covers:
//! 1. AC-3: Real `.glb` asymmetric open-doorway wall (`X in [-4.0, +4.0]`, doorway at
//!    `X in [+0.5, +2.5]` centered at `X = +1.5`, solid wall at `X = -1.5`) cooked as
//!    `ColliderMode::TrimeshStatic` traversed in `Full3D` (`rapier3d`) via `critic_play_with_assets`:
//!    - Unit scale `[1.0, 1.0, 1.0]` (`X = +1.5` passes through doorway, `X = -1.5` blocked),
//!    - Non-unit scale `[2.0, 1.0, 1.0]` (doorway shifts/widens to `X in [+1.0, +5.0]`: `X = +3.5` passes, `X = -3.0` blocked),
//!    - Negative mirrored scale `[-1.0, 1.0, 1.0]` (doorway genuinely mirrors to `X in [-2.5, -0.5]`:
//!      `X = -1.5` now passes through while `X = +1.5` is now blocked — proving both vertex mirroring
//!      and triangle winding inversion!),
//!    - Negative control (`ColliderMode::ConvexHull`): seals the doorway so `X = +1.5` is blocked!
//! 2. AC-4: `critic_check_with_assets` validates valid rigged knight bindings (including
//!    `mixamorig:RightHand` and `|`-delimited `arm|wrist`) and rejects nonexistent `mesh`
//!    (`ERR_ASSET_NOT_FOUND`), `sound` (`ERR_SOUND_NOT_FOUND`), `bone_socket` (including `arm|missing`),
//!    `anim_clip`, `material`, and `use_mesh_collider: true` on `collider: none`
//!    (`ERR_COLLIDER_NOT_FOUND`) with structured error codes + explicit valid-name hints in `< 1 ms`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::Mat4;
use serde_json::{Value, json};
use tethys_argus::{
    Aabb3, CheckOptions, FlightRecorderConfig, PlayBudgets, PlayInvariant, PlayLimits, PlayRequest,
    PlayScenario, critic_check_with_assets, critic_play_with_assets,
};
use tethys_assets::{AssetCatalog, AssetPipeline, ColliderMode, IngestOptions, atomic_write_bytes};
use tethys_scene::ProjectWorkspace;
use tethys_sim::ColliderFlags;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tethys_argus_assets_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write_file(&self, rel: &str, bytes: &[u8]) {
        atomic_write_bytes(&self.root.join(rel), bytes).expect("write fixture file");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ============================================================================
// Minimal Deterministic GLB Builders
// ============================================================================

struct GlbBinBuilder {
    buf: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl GlbBinBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn align4(&mut self) {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let offset = self.buf.len();
        self.buf.extend_from_slice(bytes);
        let idx = self.views.len();
        let mut obj = json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            obj["target"] = json!(t);
        }
        self.views.push(obj);
        idx
    }

    fn push_positions(&mut self, positions: &[[f32; 3]]) -> usize {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut bytes = Vec::with_capacity(positions.len() * 12);
        for p in positions {
            for i in 0..3 {
                min[i] = min[i].min(p[i]);
                max[i] = max[i].max(p[i]);
                bytes.extend_from_slice(&p[i].to_le_bytes());
            }
        }
        let view = self.push_view(&bytes, Some(34962));
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": positions.len(),
            "type": "VEC3",
            "min": min,
            "max": max,
        }));
        acc
    }

    fn push_vec3(&mut self, values: &[[f32; 3]]) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 12);
        for v in values {
            for c in v {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let view = self.push_view(&bytes, Some(34962));
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": values.len(),
            "type": "VEC3",
        }));
        acc
    }

    fn push_vec4(&mut self, values: &[[f32; 4]]) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 16);
        for v in values {
            for c in v {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let view = self.push_view(&bytes, None);
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": values.len(),
            "type": "VEC4",
        }));
        acc
    }

    fn push_uvs(&mut self, uvs: &[[f32; 2]]) -> usize {
        let mut bytes = Vec::with_capacity(uvs.len() * 8);
        for uv in uvs {
            bytes.extend_from_slice(&uv[0].to_le_bytes());
            bytes.extend_from_slice(&uv[1].to_le_bytes());
        }
        let view = self.push_view(&bytes, Some(34962));
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": uvs.len(),
            "type": "VEC2",
        }));
        acc
    }

    fn push_joints_u16(&mut self, joints: &[[u16; 4]]) -> usize {
        let mut bytes = Vec::with_capacity(joints.len() * 8);
        for j in joints {
            for c in j {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let view = self.push_view(&bytes, Some(34962));
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5123,
            "count": joints.len(),
            "type": "VEC4",
        }));
        acc
    }

    fn push_scalars(&mut self, values: &[f32]) -> usize {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            min = min.min(v);
            max = max.max(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let view = self.push_view(&bytes, None);
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": values.len(),
            "type": "SCALAR",
            "min": [min],
            "max": [max],
        }));
        acc
    }

    fn push_mat4s(&mut self, mats: &[[f32; 16]]) -> usize {
        let mut bytes = Vec::with_capacity(mats.len() * 64);
        for m in mats {
            for c in m {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let view = self.push_view(&bytes, None);
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": mats.len(),
            "type": "MAT4",
        }));
        acc
    }

    fn push_indices_u32(&mut self, indices: &[u32]) -> usize {
        let mut bytes = Vec::with_capacity(indices.len() * 4);
        for &i in indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
        let view = self.push_view(&bytes, Some(34963));
        let acc = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5125,
            "count": indices.len(),
            "type": "SCALAR",
        }));
        acc
    }

    fn finish_glb(mut self, mut root_doc: Value) -> Vec<u8> {
        self.align4();
        root_doc["asset"] = json!({ "version": "2.0" });
        root_doc["buffers"] = json!([{ "byteLength": self.buf.len() }]);
        root_doc["bufferViews"] = Value::Array(self.views);
        root_doc["accessors"] = Value::Array(self.accessors);

        let mut json_bytes = serde_json::to_vec(&root_doc).expect("serialize glTF JSON");
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + self.buf.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(self.buf.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&self.buf);
        glb
    }
}

/// Builds a watertight 2-manifold wall along Z = 0 with an ASYMMETRIC X-offset doorway:
/// - Outer wall: `X in [-4.0, +4.0]`, `Y in [0.0, 3.0]`, `Z in [-0.2, +0.2]` (0.4 m thick)
/// - Open doorway cutout: `X in [+0.5, +2.5]` (centered at `X = +1.5`), `Y in [0.0, 2.2]`
/// - Solid wall at `X = -1.5` (`X in [-4.0, +0.5]`)
fn build_doorway_wall_glb() -> Vec<u8> {
    let xs = [-4.0_f32, 0.5, 2.5, 4.0];
    let ys = [0.0_f32, 2.2, 3.0];
    let zs = [-0.2_f32, 0.2];

    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut vid = [[[0_u32; 2]; 3]; 4];
    for (ix, &x) in xs.iter().enumerate() {
        for (iy, &y) in ys.iter().enumerate() {
            for (iz, &z) in zs.iter().enumerate() {
                vid[ix][iy][iz] = positions.len() as u32;
                positions.push([x, y, z]);
                uvs.push([(x + 4.0) / 8.0, y / 3.0]);
            }
        }
    }

    let mut indices = Vec::new();
    let mut push_quad = |a: u32, b: u32, c: u32, d: u32| {
        indices.extend_from_slice(&[a, b, c, a, c, d]);
    };

    // Front (+Z = 1) and Back (-Z = 0) faces for the 5 solid arch cells (skipping doorway cell (1, 0)).
    for (cx, cy) in [(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)] {
        push_quad(
            vid[cx][cy][1],
            vid[cx + 1][cy][1],
            vid[cx + 1][cy + 1][1],
            vid[cx][cy + 1][1],
        );
        push_quad(
            vid[cx + 1][cy][0],
            vid[cx][cy][0],
            vid[cx][cy + 1][0],
            vid[cx + 1][cy + 1][0],
        );
    }

    let rim_segments = [
        ((0, 0), (0, 1)),
        ((0, 1), (0, 2)),
        ((0, 2), (1, 2)),
        ((1, 2), (2, 2)),
        ((2, 2), (3, 2)),
        ((3, 2), (3, 1)),
        ((3, 1), (3, 0)),
        ((3, 0), (2, 0)),
        ((2, 0), (2, 1)),
        ((2, 1), (1, 1)),
        ((1, 1), (1, 0)),
        ((1, 0), (0, 0)),
    ];
    for ((xa, ya), (xb, yb)) in rim_segments {
        push_quad(
            vid[xa][ya][0],
            vid[xa][ya][1],
            vid[xb][yb][1],
            vid[xb][yb][0],
        );
    }

    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "DoorwayWall", "mesh": 0 }],
        "materials": [{ "name": "stone_arch" }],
        "meshes": [{
            "name": "DoorwayWallMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a rigged knight `.glb` with `mixamorig:RightHand` and `arm|wrist` sockets,
/// `idle` & `slash_01` clips, and `armor_steel` & `cape_cloth` materials.
fn build_rigged_knight_glb() -> Vec<u8> {
    let mut b = GlbBinBuilder::new();
    let id_mat = Mat4::IDENTITY.to_cols_array();
    let ibm_acc = b.push_mat4s(&[id_mat; 3]);

    let positions = [
        [-0.3, 0.0, -0.3],
        [0.3, 0.0, -0.3],
        [0.0, 1.8, 0.0],
        [0.0, 0.0, 0.3],
    ];
    let normals = [
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [0.5, 0.5]];
    let joints = [[0_u16, 1, 2, 0]; 4];
    let weights = [[0.5_f32, 0.3, 0.2, 0.0]; 4];

    let pos_acc = b.push_positions(&positions);
    let norm_acc = b.push_vec3(&normals);
    let uv_acc = b.push_uvs(&uvs);
    let j_acc = b.push_joints_u16(&joints);
    let w_acc = b.push_vec4(&weights);
    let idx_acc = b.push_indices_u32(&[0, 1, 2, 1, 3, 2, 3, 0, 2, 0, 3, 1]);

    let times_idle = b.push_scalars(&[0.0, 1.0]);
    let trans_idle = b.push_vec3(&[[0.0, 0.9, 0.0], [0.0, 0.92, 0.0]]);
    let times_slash = b.push_scalars(&[0.0, 0.45]);
    let rot_slash = b.push_vec4(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.707_106_77, 0.0, 0.707_106_77]]);

    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 5] }],
        "nodes": [
            { "name": "root", "children": [1] },
            { "name": "hips", "children": [2] },
            { "name": "hand_r", "children": [3, 4] },
            { "name": "mixamorig:RightHand", "extras": { "sim_socket": true } },
            { "name": "arm|wrist", "extras": { "sim_socket": true } },
            { "name": "KnightMesh", "mesh": 0, "skin": 0 }
        ],
        "skins": [{
            "name": "KnightRig",
            "skeleton": 0,
            "joints": [0, 1, 2],
            "inverseBindMatrices": ibm_acc
        }],
        "materials": [
            { "name": "armor_steel" },
            { "name": "cape_cloth" }
        ],
        "meshes": [{
            "name": "KnightBody",
            "primitives": [
                {
                    "attributes": {
                        "POSITION": pos_acc,
                        "NORMAL": norm_acc,
                        "TEXCOORD_0": uv_acc,
                        "JOINTS_0": j_acc,
                        "WEIGHTS_0": w_acc
                    },
                    "indices": idx_acc,
                    "material": 0
                },
                {
                    "attributes": {
                        "POSITION": pos_acc,
                        "NORMAL": norm_acc,
                        "TEXCOORD_0": uv_acc,
                        "JOINTS_0": j_acc,
                        "WEIGHTS_0": w_acc
                    },
                    "indices": idx_acc,
                    "material": 1
                }
            ]
        }],
        "animations": [
            {
                "name": "idle",
                "samplers": [{ "input": times_idle, "output": trans_idle, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 1, "path": "translation" } }]
            },
            {
                "name": "slash_01",
                "extras": { "loop": false },
                "samplers": [{ "input": times_slash, "output": rot_slash, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 2, "path": "rotation" } }]
            }
        ]
    }))
}

fn build_tiny_wav_48k_mono(frames: usize) -> Vec<u8> {
    let data_bytes = (frames * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
    wav.extend_from_slice(&48_000_u32.to_le_bytes()); // sample rate
    wav.extend_from_slice(&(48_000_u32 * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2_u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let s = (((i as f32) * 0.05).sin() * 8_000.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

fn build_visual_banner_glb() -> Vec<u8> {
    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 1.0, 0.0]]);
    let uv_acc = b.push_uvs(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]);
    let idx_acc = b.push_indices_u32(&[0, 1, 2]);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "Banner", "mesh": 0 }],
        "materials": [{ "name": "cloth_banner" }],
        "meshes": [{
            "name": "BannerMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a `Full3D` workspace where `player` starts at `(player_x, 0.8, -2.0)` and drives along
/// `+Z` toward the static doorway wall at `(0.0, 0.0, 0.0)` with `wall_scale`.
fn build_doorway_test_workspace(
    wall_asset_id: &str,
    wall_scale: [f32; 3],
    player_x: f32,
) -> (ProjectWorkspace, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "argus_doorway_3d_test"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/walk_forward.luau"]
"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "perspective",
            "pos": [0.0, 4.0, -8.0],
            "target": [0.0, 1.0, 0.0],
            "fov_deg": 60.0
        },
        "layers": ["terrain", "actors"],
        "ui": []
    }"#;

    let terrain_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "terrain",
            "entities": [
                {{
                    "id": "floor",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [16.0, 0.5, 16.0]
                        }}
                    }}
                }},
                {{
                    "id": "doorway_wall",
                    "components": {{
                        "Transform3D": {{
                            "pos": [0.0, 0.0, 0.0],
                            "scale": [{:.4}, {:.4}, {:.4}]
                        }}
                    }},
                    "assets": {{
                        "mesh": "{wall_asset_id}",
                        "use_mesh_collider": true
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC,
        wall_scale[0],
        wall_scale[1],
        wall_scale[2],
    );

    let actors_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {{
                    "id": "player",
                    "components": {{
                        "Transform3D": {{ "pos": [{player_x:.4}, 0.6, -2.0] }},
                        "RigidBody": {{
                            "body_type": 0,
                            "linear_damping": 0.0,
                            "gravity_scale": 1.0
                        }},
                        "Collider": {{
                            "shape_kind": 0,
                            "half_extents": [0.3, 0.5, 0.3]
                        }}
                    }}
                }}
            ]
        }}"#
    );

    let walk_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "RigidBody" }, function(batch)
        if batch.count > 0 then
            local rbuf = batch.RigidBody.buffer
            local stride = batch.RigidBody.stride
            for i = 0, batch.count - 1 do
                local base = i * stride
                buffer.writef32(rbuf, base + batch.RigidBody.offsets.linear_velocity_x, 0.0)
                buffer.writef32(rbuf, base + batch.RigidBody.offsets.linear_velocity_z, 3.5)
            end
        end
    end)
end

return M
"#;

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/terrain.layer.json".to_owned(),
            terrain_layer,
        ),
        (
            "scenes/arena/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
        (
            "scripts/walk_forward.luau".to_owned(),
            walk_script.to_owned(),
        ),
    ]);
    let scripts = BTreeMap::from([(
        "scripts/walk_forward.luau".to_owned(),
        walk_script.to_owned(),
    )]);
    let ws = ProjectWorkspace::load_from_files(&files).expect("load doorway test workspace");
    (ws, scripts)
}

fn run_doorway_walk_test(
    catalog: &AssetCatalog,
    wall_asset_id: &str,
    wall_scale: [f32; 3],
    player_x: f32,
    expect_pass_through: bool,
    label: &str,
) {
    let (ws, scripts) = build_doorway_test_workspace(wall_asset_id, wall_scale, player_x);
    let invariant = if expect_pass_through {
        PlayInvariant::ReachEntityOrZone {
            id: format!("{label}_reach_beyond_doorway"),
            entity: "player".to_owned(),
            target_entity: None,
            target_zone: Some(Aabb3 {
                min: [player_x - 0.6, 0.0, 1.5],
                max: [player_x + 0.6, 2.0, 4.0],
            }),
            before_tick: 120,
        }
    } else {
        PlayInvariant::StayWithinBounds {
            id: format!("{label}_blocked_before_wall"),
            entity: "player".to_owned(),
            aabb: Aabb3 {
                min: [player_x - 1.0, -0.5, -3.0],
                max: [player_x + 1.0, 2.5, 0.0],
            },
        }
    };

    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: PlayScenario::Timeline {
            entries: Vec::new(),
        },
        seeds: vec![7],
        max_ticks: 120,
        invariants: vec![invariant],
        budgets: PlayBudgets::default(),
        limits: Some(PlayLimits::default()),
        recorder_config: Some(FlightRecorderConfig::default()),
        network_sim: None,
    };

    let outcome = critic_play_with_assets(&ws, &scripts, &req, None, Some(catalog), None)
        .expect("critic_play_with_assets succeeds");
    assert!(
        outcome.report.passed,
        "doorway traversal check '{label}' failed (expect_pass_through={expect_pass_through}): {:#?}",
        outcome.report
    );
}

// ============================================================================
// AC-3: Open Doorway GLB (`TrimeshStatic` Unit, Scaled, Mirrored) + ConvexHull Negative Control
// ============================================================================

#[test]
fn open_doorway_glb_trimesh_static_traversable_unit_scaled_and_mirrored_in_critic_play() {
    let dir = TempDir::new("ac3_doorway");
    let doorway_glb = build_doorway_wall_glb();
    dir.write_file("env/doorway_trimesh.glb", &doorway_glb);
    dir.write_file("env/doorway_hull.glb", &doorway_glb);

    let pipeline = AssetPipeline::open(dir.path()).expect("open pipeline");
    let trimesh_manifest = pipeline
        .ingest_asset(
            "env/doorway_trimesh.glb",
            &IngestOptions {
                collider_mode: Some(ColliderMode::TrimeshStatic),
                ..IngestOptions::default()
            },
        )
        .expect("ingest doorway as trimesh_static");
    assert_eq!(
        trimesh_manifest.collider.as_ref().unwrap().mode,
        ColliderMode::TrimeshStatic
    );

    let hull_manifest = pipeline
        .ingest_asset(
            "env/doorway_hull.glb",
            &IngestOptions {
                collider_mode: Some(ColliderMode::ConvexHull),
                ..IngestOptions::default()
            },
        )
        .expect("ingest doorway as convex_hull");
    assert_eq!(
        hull_manifest.collider.as_ref().unwrap().mode,
        ColliderMode::ConvexHull
    );

    let mut catalog = AssetCatalog::new(Some(dir.path().to_path_buf()));
    catalog.upsert(trimesh_manifest).unwrap();
    catalog.upsert(hull_manifest).unwrap();

    // 1. Unit scale [1.0, 1.0, 1.0]:
    //    - Asymmetric doorway is at X in [+0.5, +2.5] (centered at X = +1.5); solid wall at X = -1.5.
    //    - X = +1.5 walks cleanly through doorway to Z > +1.5
    //    - X = -1.5 is blocked by solid wall before Z = 0.0
    run_doorway_walk_test(
        &catalog,
        "env/doorway_trimesh.glb",
        [1.0, 1.0, 1.0],
        1.5,
        true,
        "unit_asymmetric_doorway_pass",
    );
    run_doorway_walk_test(
        &catalog,
        "env/doorway_trimesh.glb",
        [1.0, 1.0, 1.0],
        -1.5,
        false,
        "unit_solid_wall_block",
    );

    // 2. Non-unit scale [2.0, 1.0, 1.0]:
    //    - Doorway shifts & widens to X in [+1.0, +5.0], so X = +3.5 passes cleanly to Z > +1.5
    //    - X = -3.0 hits the scaled solid wall (X in [-8.0, +1.0]) and is blocked before Z = 0.0
    run_doorway_walk_test(
        &catalog,
        "env/doorway_trimesh.glb",
        [2.0, 1.0, 1.0],
        3.5,
        true,
        "scaled_asymmetric_doorway_pass",
    );
    run_doorway_walk_test(
        &catalog,
        "env/doorway_trimesh.glb",
        [2.0, 1.0, 1.0],
        -3.0,
        false,
        "scaled_solid_wall_block",
    );

    // 3. Negative mirrored scale [-1.0, 1.0, 1.0]:
    //    - Doorway genuinely mirrors from X in [+0.5, +2.5] to X in [-2.5, -0.5], and triangle
    //      winding is inverted cleanly in `to_rapier_shared_shape`.
    //    - X = -1.5 NOW PASSES THROUGH the mirrored doorway to Z > +1.5!
    //    - X = +1.5 IS NOW BLOCKED BY SOLID WALL before Z = 0.0!
    run_doorway_walk_test(
        &catalog,
        "env/doorway_trimesh.glb",
        [-1.0, 1.0, 1.0],
        -1.5,
        true,
        "mirrored_doorway_pass",
    );
    run_doorway_walk_test(
        &catalog,
        "env/doorway_trimesh.glb",
        [-1.0, 1.0, 1.0],
        1.5,
        false,
        "mirrored_solid_wall_block",
    );

    // 4. Negative control (`ColliderMode::ConvexHull`):
    //    - Exact same asymmetric doorway `.glb` sealed by convex hull -> X = +1.5 is blocked!
    run_doorway_walk_test(
        &catalog,
        "env/doorway_hull.glb",
        [1.0, 1.0, 1.0],
        1.5,
        false,
        "convex_hull_seals_doorway",
    );
}

// ============================================================================
// AC-4: `critic_check_with_assets` Rejects Missing Bone / Clip / Material / None-Collider < 1 ms
// ============================================================================

fn build_asset_binding_workspace(entities_json: &str) -> ProjectWorkspace {
    let project_toml = r#"
schema_version = 1
name = "argus_ac4_bindings"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "perspective",
            "pos": [0.0, 4.0, 10.0],
            "target": [0.0, 0.0, 0.0],
            "fov_deg": 60.0
        },
        "layers": ["world"],
        "ui": []
    }"#;
    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [{entities_json}]
        }}"#
    );
    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/world.layer.json".to_owned(),
            world_layer,
        ),
    ]);
    ProjectWorkspace::load_from_files(&files).expect("load asset binding workspace")
}

#[test]
#[allow(clippy::disallowed_types)]
fn critic_check_rejects_missing_bone_clip_material_and_collider_none_under_1ms() {
    use std::time::Instant;

    let dir = TempDir::new("ac4_bindings");
    dir.write_file("characters/knight.glb", &build_rigged_knight_glb());
    dir.write_file("props/banner.glb", &build_visual_banner_glb());
    dir.write_file("audio/sword_hit.wav", &build_tiny_wav_48k_mono(4_800));

    let pipeline = AssetPipeline::open(dir.path()).expect("open pipeline");
    let knight_manifest = pipeline
        .ingest_asset("characters/knight.glb", &IngestOptions::default())
        .expect("ingest knight");
    let banner_manifest = pipeline
        .ingest_asset(
            "props/banner.glb",
            &IngestOptions {
                collider_mode: Some(ColliderMode::None),
                ..IngestOptions::default()
            },
        )
        .expect("ingest visual-only banner");
    assert_eq!(
        banner_manifest.collider.as_ref().unwrap().mode,
        ColliderMode::None
    );
    let sound_manifest = pipeline
        .ingest_asset("audio/sword_hit.wav", &IngestOptions::default())
        .expect("ingest sound");

    let mut catalog = AssetCatalog::new(Some(dir.path().to_path_buf()));
    catalog.upsert(knight_manifest).unwrap();
    catalog.upsert(banner_manifest).unwrap();
    catalog.upsert(sound_manifest).unwrap();

    // 1. Valid bindings pass cleanly (including `mixamorig:RightHand`, `|`-delimited `arm|wrist`,
    //    `slash_01`, `armor_steel`, and `audio/sword_hit.wav`).
    let valid_ws = build_asset_binding_workspace(
        r#"
        {
            "id": "knight_ok",
            "components": { "Transform3D": { "pos": [0.0, 0.0, 0.0] } },
            "assets": {
                "mesh": "characters/knight.glb",
                "bone_socket": "mixamorig:RightHand",
                "anim_clip": "slash_01",
                "materials": {
                    "armor_steel": "armor_steel"
                },
                "sound": "audio/sword_hit.wav",
                "use_mesh_collider": true
            }
        },
        {
            "id": "knight_pipe_socket_ok",
            "components": { "Transform3D": { "pos": [1.0, 0.0, 0.0] } },
            "assets": {
                "mesh": "characters/knight.glb",
                "bone_socket": "arm|wrist"
            }
        }
        "#,
    );
    let empty_scripts = BTreeMap::new();
    let opts = CheckOptions::default();
    let valid_rep = critic_check_with_assets(&valid_ws, &empty_scripts, &opts, Some(&catalog));
    assert!(
        valid_rep.ok,
        "valid knight asset bindings must pass critic_check_with_assets: {:?}",
        valid_rep.diagnostics
    );

    // 2. Invalid bindings (bad bone, bad `|`-delimited rig socket, bad clip, bad material,
    //    use_mesh_collider on collider: none, nonexistent mesh, nonexistent sound) must ALL fail
    //    with structured error codes + explicit valid-name hints in < 1 ms over warm lookup!
    let invalid_ws = build_asset_binding_workspace(
        r#"
        {
            "id": "bad_bone",
            "assets": {
                "mesh": "characters/knight.glb",
                "bone_socket": "mixamorig:DoesNotExist"
            }
        },
        {
            "id": "bad_pipe_socket",
            "assets": {
                "mesh": "characters/knight.glb",
                "bone_socket": "arm|missing"
            }
        },
        {
            "id": "bad_clip",
            "assets": {
                "mesh": "characters/knight.glb",
                "anim_clip": "nonexistent_combo_99"
            }
        },
        {
            "id": "bad_material",
            "assets": {
                "mesh": "characters/knight.glb",
                "materials": {
                    "nonexistent_slot": "nonexistent_slot"
                }
            }
        },
        {
            "id": "bad_collider_none",
            "assets": {
                "mesh": "props/banner.glb",
                "use_mesh_collider": true
            }
        },
        {
            "id": "bad_missing_mesh",
            "assets": {
                "mesh": "characters/knigt_typo.glb"
            }
        },
        {
            "id": "bad_missing_sound",
            "assets": {
                "sound": "audio/sword_miss.wav"
            }
        }
        "#,
    );

    // Warm one call before timing to exclude one-time static initialization
    let warm_rep = critic_check_with_assets(&invalid_ws, &empty_scripts, &opts, Some(&catalog));
    assert!(!warm_rep.ok);

    let mut best_ms = f64::INFINITY;
    let mut last_rep = warm_rep;
    for _ in 0..5 {
        let t0 = Instant::now();
        last_rep = critic_check_with_assets(&invalid_ws, &empty_scripts, &opts, Some(&catalog));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        best_ms = best_ms.min(elapsed_ms);
    }

    assert!(
        best_ms < 1.0,
        "expected warm in-memory critic_check_with_assets < 1.0 ms, best was {best_ms:.3} ms"
    );

    let find_diag = |entity: &str, code: &str| {
        last_rep
            .diagnostics
            .iter()
            .find(|d| d.entity.as_deref() == Some(entity) && d.code == code)
            .unwrap_or_else(|| {
                panic!(
                    "expected diagnostic ({entity}, {code}), got: {:?}",
                    last_rep.diagnostics
                )
            })
    };

    let d_bone = find_diag("bad_bone", "ERR_BONE_NOT_FOUND");
    let bone_hint = d_bone
        .hint
        .as_deref()
        .expect("ERR_BONE_NOT_FOUND must include valid bone hint");
    assert!(
        bone_hint.contains("mixamorig:RightHand"),
        "expected ERR_BONE_NOT_FOUND hint to contain 'mixamorig:RightHand', got: {bone_hint}"
    );

    let d_pipe = find_diag("bad_pipe_socket", "ERR_BONE_NOT_FOUND");
    let pipe_hint = d_pipe
        .hint
        .as_deref()
        .expect("ERR_BONE_NOT_FOUND for '|' socket must include valid bone hint");
    assert!(
        pipe_hint.contains("arm|wrist") || pipe_hint.contains("mixamorig:RightHand"),
        "expected ERR_BONE_NOT_FOUND hint to list valid sockets, got: {pipe_hint}"
    );

    let d_clip = find_diag("bad_clip", "ERR_ANIM_CLIP_NOT_FOUND");
    let clip_hint = d_clip
        .hint
        .as_deref()
        .expect("ERR_ANIM_CLIP_NOT_FOUND must include valid clip hint");
    assert!(
        clip_hint.contains("slash_01"),
        "expected ERR_ANIM_CLIP_NOT_FOUND hint to contain 'slash_01', got: {clip_hint}"
    );

    let d_mat = find_diag("bad_material", "ERR_MATERIAL_NOT_FOUND");
    let mat_hint = d_mat
        .hint
        .as_deref()
        .expect("ERR_MATERIAL_NOT_FOUND must include valid material hint");
    assert!(
        mat_hint.contains("armor_steel"),
        "expected ERR_MATERIAL_NOT_FOUND hint to contain 'armor_steel', got: {mat_hint}"
    );

    let d_col = find_diag("bad_collider_none", "ERR_COLLIDER_NOT_FOUND");
    let col_hint = d_col
        .hint
        .as_deref()
        .expect("ERR_COLLIDER_NOT_FOUND must include actionable hint");
    assert!(
        col_hint.contains("collider_mode") || col_hint.contains("use_mesh_collider"),
        "expected ERR_COLLIDER_NOT_FOUND hint to be actionable, got: {col_hint}"
    );

    let d_mesh = find_diag("bad_missing_mesh", "ERR_ASSET_NOT_FOUND");
    let mesh_hint = d_mesh
        .hint
        .as_deref()
        .expect("ERR_ASSET_NOT_FOUND must include valid mesh hint");
    assert!(
        mesh_hint.contains("characters/knight.glb"),
        "expected ERR_ASSET_NOT_FOUND hint to contain 'characters/knight.glb', got: {mesh_hint}"
    );

    let d_sound = find_diag("bad_missing_sound", "ERR_SOUND_NOT_FOUND");
    let sound_hint = d_sound
        .hint
        .as_deref()
        .expect("ERR_SOUND_NOT_FOUND must include valid audio hint");
    assert!(
        sound_hint.contains("audio/sword_hit.wav"),
        "expected ERR_SOUND_NOT_FOUND hint to contain 'audio/sword_hit.wav', got: {sound_hint}"
    );
}
