//! Comprehensive Acceptance, Cache/Concurrency, & Security Regression Suite for `tethys-assets`
//! (Issue #9 / T-09: AC-1, AC-2, AC-4 Security, AC-6 Feature Isolation, and Rev 1 Amendments).
//!
//! All binary fixtures (`.glb`, `.gltf`+`.bin`, `.aseprite`, `.png`, `.ktx2`, `.wav`, malformed `.ogg`)
//! are generated deterministically in-memory with zero external downloads or checked-in blobs.

#![cfg(feature = "ingest")]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use glam::Mat4;
use serde_json::{Value, json};
use tethys_assets::ingest::aseprite::{ASEPRITE_FRAME_MAGIC, ASEPRITE_HEADER_SIZE, ASEPRITE_MAGIC};
use tethys_assets::ingest::audio::{QOA_FRAME_SAMPLES, decode_qoa_frame_at, qoa_seek_frame_offset};
use tethys_assets::ingest::texture::{MAX_DECOMPRESSED_BYTES, encode_rgba_to_ktx2};
use tethys_assets::{
    AssetCache, AssetKind, AssetManifest, AssetPipeline, AssetWarningCode, AudioEncoding,
    CANONICAL_AUDIO_SAMPLE_RATE, ColliderMode, CookQuality, CookedAnimSet, CookedAtlas,
    CookedAudio, CookedCollider, CookedColliderShape, CookedFlipbook, CookedMesh, CookedMeshLod,
    CookedSkeleton, IngestOptions, Ktx2HeaderSummary, MANIFEST_TARGET_MAX_TOKENS,
    TextureColorSpace, TextureFilter, atomic_write_bytes, blake3_bytes_tag,
    estimate_manifest_tokens, sidecar_import_path, validate_manifest_json,
};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temp workspace directory cleaned up automatically on pass or panic.
struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tethys_assets_acc_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).expect("create temp workspace");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write_file(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let abs = self.root.join(rel);
        atomic_write_bytes(&abs, bytes).expect("write fixture file");
        abs
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ============================================================================
// Deterministic Programmatic Binary Fixture Builders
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

    fn finish_gltf_with_external_bin(
        mut self,
        mut root_doc: Value,
        uri: &str,
    ) -> (Vec<u8>, Vec<u8>) {
        self.align4();
        root_doc["asset"] = json!({ "version": "2.0" });
        root_doc["buffers"] = json!([{ "uri": uri, "byteLength": self.buf.len() }]);
        root_doc["bufferViews"] = Value::Array(self.views);
        root_doc["accessors"] = Value::Array(self.accessors);
        let json_bytes = serde_json::to_vec_pretty(&root_doc).expect("serialize glTF JSON");
        (json_bytes, self.buf)
    }
}

/// Builds a rigged knight `.glb` with hierarchy
/// `root>hips>(spine>chest>(head,shoulder_l>hand_l,shoulder_r>hand_r))` + `mixamorig:RightHand`
/// socket, 2 materials (`armor_steel`, `cape_cloth`), 2 animation clips (`idle`, `slash_01` with
/// markers), and unnormalized raw skin weights to test normalization across `LOD0..=LOD3`.
fn build_rigged_knight_glb() -> Vec<u8> {
    let mut b = GlbBinBuilder::new();
    let id_mat = Mat4::IDENTITY.to_cols_array();
    // 9 skin joints:
    // 0: root -> [1: hips]
    // 1: hips -> [2: spine]
    // 2: spine -> [3: chest]
    // 3: chest -> [4: head, 5: shoulder_l, 7: shoulder_r]
    // 5: shoulder_l -> [6: hand_l]
    // 7: shoulder_r -> [8: hand_r]
    // 8: hand_r -> [9: mixamorig:RightHand (sim_socket)]
    // 10: KnightMeshNode
    let ibm_acc = b.push_mat4s(&[id_mat; 9]);

    const RINGS: usize = 10;
    const SEGS: usize = 10;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();

    for r in 0..=RINGS {
        let v = (r as f32) / (RINGS as f32);
        let y = 1.8 * v;
        for s in 0..SEGS {
            let angle = (s as f32) * core::f32::consts::TAU / (SEGS as f32);
            let (sin_a, cos_a) = angle.sin_cos();
            positions.push([0.35 * cos_a, y, 0.35 * sin_a]);
            normals.push([cos_a, 0.0, sin_a]);
            uvs.push([(s as f32) / (SEGS as f32), v]);
            joints.push([1_u16, 2, 3, 4]);
            // Intentionally unnormalized raw weights (sum != 1.0)
            weights.push([(1.0 - v) * 1.9 + 0.2, 0.7, v * 1.4, 0.3]);
        }
    }

    let mut armor_indices = Vec::new();
    let mut cape_indices = Vec::new();
    for r in 0..RINGS {
        for s in 0..SEGS {
            let next_s = (s + 1) % SEGS;
            let i00 = (r * SEGS + s) as u32;
            let i10 = (r * SEGS + next_s) as u32;
            let i01 = ((r + 1) * SEGS + s) as u32;
            let i11 = ((r + 1) * SEGS + next_s) as u32;
            let target = if r < RINGS / 2 {
                &mut armor_indices
            } else {
                &mut cape_indices
            };
            target.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }

    let pos_acc = b.push_positions(&positions);
    let norm_acc = b.push_vec3(&normals);
    let uv_acc = b.push_uvs(&uvs);
    let j_acc = b.push_joints_u16(&joints);
    let w_acc = b.push_vec4(&weights);
    let armor_idx_acc = b.push_indices_u32(&armor_indices);
    let cape_idx_acc = b.push_indices_u32(&cape_indices);

    let idle_times_acc = b.push_scalars(&[0.0, 0.8, 1.6]);
    let idle_trans_acc = b.push_vec3(&[[0.0, 0.9, 0.0], [0.0, 0.92, 0.0], [0.0, 0.9, 0.0]]);

    let slash_times_acc = b.push_scalars(&[0.0, 0.2, 0.45]);
    let slash_rot_acc = b.push_vec4(&[
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.707_106_77, 0.0, 0.707_106_77],
        [0.0, 0.0, 0.0, 1.0],
    ]);

    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 10] }],
        "nodes": [
            { "name": "root", "children": [1] },
            { "name": "hips", "translation": [0.0, 0.9, 0.0], "children": [2] },
            { "name": "spine", "translation": [0.0, 0.2, 0.0], "children": [3] },
            { "name": "chest", "translation": [0.0, 0.25, 0.0], "children": [4, 5, 7] },
            { "name": "head", "translation": [0.0, 0.3, 0.0] },
            { "name": "shoulder_l", "translation": [-0.25, 0.0, 0.0], "children": [6] },
            { "name": "hand_l", "translation": [-0.3, 0.0, 0.0] },
            { "name": "shoulder_r", "translation": [0.25, 0.0, 0.0], "children": [8] },
            { "name": "hand_r", "translation": [0.3, 0.0, 0.0], "children": [9] },
            { "name": "mixamorig:RightHand", "translation": [0.05, 0.0, 0.0], "extras": { "sim_socket": true } },
            { "name": "KnightMeshNode", "mesh": 0, "skin": 0 }
        ],
        "skins": [{
            "name": "KnightArmature",
            "skeleton": 0,
            "joints": [0, 1, 2, 3, 4, 5, 6, 7, 8],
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
                    "indices": armor_idx_acc,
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
                    "indices": cape_idx_acc,
                    "material": 1
                }
            ]
        }],
        "animations": [
            {
                "name": "idle",
                "samplers": [{
                    "input": idle_times_acc,
                    "output": idle_trans_acc,
                    "interpolation": "LINEAR"
                }],
                "channels": [{
                    "sampler": 0,
                    "target": { "node": 1, "path": "translation" }
                }]
            },
            {
                "name": "slash_01",
                "extras": {
                    "loop": false,
                    "markers": [
                        { "name": "hitbox_open", "tick": 9 },
                        { "name": "hitbox_close", "tick": 16 }
                    ]
                },
                "samplers": [{
                    "input": slash_times_acc,
                    "output": slash_rot_acc,
                    "interpolation": "LINEAR"
                }],
                "channels": [{
                    "sampler": 0,
                    "target": { "node": 8, "path": "rotation" }
                }]
            }
        ]
    }))
}

/// Builds a subdivided open single-sided doorway wall grid (with interior vertices for QEM LOD
/// decimation while locking open doorway & outer perimeter boundary edges across `LOD0..=LOD3`).
fn build_open_subdivided_doorway_wall_glb(scale: f32) -> Vec<u8> {
    const NX: usize = 8;
    const NY: usize = 6;
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut vid = vec![vec![0_u32; NY + 1]; NX + 1];
    for (ix, row) in vid.iter_mut().enumerate() {
        for (iy, cell) in row.iter_mut().enumerate() {
            let u = (ix as f32) / (NX as f32);
            let v = (iy as f32) / (NY as f32);
            *cell = positions.len() as u32;
            positions.push([(-2.0 + 4.0 * u) * scale, 3.0 * v * scale, 0.0]);
            uvs.push([u, v]);
        }
    }

    let mut indices = Vec::new();
    for ix in 0..NX {
        for iy in 0..NY {
            // Leave central doorway open: ix in 3..5, iy in 0..4
            if (3..5).contains(&ix) && iy < 4 {
                continue;
            }
            let a = vid[ix][iy];
            let b = vid[ix + 1][iy];
            let c = vid[ix + 1][iy + 1];
            let d = vid[ix][iy + 1];
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "OpenDoorwayWall", "mesh": 0 }],
        "materials": [{ "name": "stone_brick" }],
        "meshes": [{
            "name": "OpenDoorwayMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a closed watertight box mesh spanning `[min_x..max_x] x [min_y..max_y] x [min_z..max_z]`.
fn append_closed_box(
    positions: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
) {
    let base = positions.len() as u32;
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let corners = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    for c in corners {
        positions.push(c);
        uvs.push([c[0] - x0, c[1] - y0]);
    }
    let faces = [
        [4, 5, 6, 7], // +Z
        [1, 0, 3, 2], // -Z
        [5, 1, 2, 6], // +X
        [0, 4, 7, 3], // -X
        [7, 6, 2, 3], // +Y
        [0, 1, 5, 4], // -Y
    ];
    for [a, b, c, d] in faces {
        indices.extend_from_slice(&[base + a, base + b, base + c, base + a, base + c, base + d]);
    }
}

/// Builds a concave L-bracket `.glb` (suitable for `ColliderMode::CompoundVhacd`).
fn build_concave_l_bracket_glb() -> Vec<u8> {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    // Vertical leg + horizontal foot (two disjoint boxes forming an L shape)
    append_closed_box(
        &mut positions,
        &mut uvs,
        &mut indices,
        [0.0, 0.0, 0.0],
        [0.4, 1.8, 0.4],
    );
    append_closed_box(
        &mut positions,
        &mut uvs,
        &mut indices,
        [0.4, 0.0, 0.0],
        [1.8, 0.4, 0.4],
    );
    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "LBracket", "mesh": 0 }],
        "materials": [{ "name": "iron_dark" }],
        "meshes": [{
            "name": "LBracketMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a heavier subdivided concave L-mesh (~768 tris) so `Final` QEM `LOD0..=LOD3` + V-HACD
/// takes > 15 ms, ensuring V1's background upgrade is genuinely in-flight when V2 commits.
fn build_heavy_concave_v1_glb(material: &str) -> Vec<u8> {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    let append_subdivided_box = |positions: &mut Vec<[f32; 3]>,
                                 uvs: &mut Vec<[f32; 2]>,
                                 indices: &mut Vec<u32>,
                                 min: [f32; 3],
                                 max: [f32; 3],
                                 divs: usize| {
        let cx = 0.5 * (min[0] + max[0]);
        let cy = 0.5 * (min[1] + max[1]);
        let cz = 0.5 * (min[2] + max[2]);
        let hx = 0.5 * (max[0] - min[0]);
        let hy = 0.5 * (max[1] - min[1]);
        let hz = 0.5 * (max[2] - min[2]);
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([cx, cy, cz + hz], [hx, 0.0, 0.0], [0.0, hy, 0.0]),
            ([cx, cy, cz - hz], [-hx, 0.0, 0.0], [0.0, hy, 0.0]),
            ([cx + hx, cy, cz], [0.0, 0.0, -hz], [0.0, hy, 0.0]),
            ([cx - hx, cy, cz], [0.0, 0.0, hz], [0.0, hy, 0.0]),
            ([cx, cy + hy, cz], [hx, 0.0, 0.0], [0.0, 0.0, -hz]),
            ([cx, cy - hy, cz], [hx, 0.0, 0.0], [0.0, 0.0, hz]),
        ];
        for (center, u_axis, v_axis) in faces {
            let base = positions.len() as u32;
            for iy in 0..=divs {
                for ix in 0..=divs {
                    let su = -1.0 + 2.0 * (ix as f32) / (divs as f32);
                    let sv = -1.0 + 2.0 * (iy as f32) / (divs as f32);
                    positions.push([
                        center[0] + su * u_axis[0] + sv * v_axis[0],
                        center[1] + su * u_axis[1] + sv * v_axis[1],
                        center[2] + su * u_axis[2] + sv * v_axis[2],
                    ]);
                    uvs.push([(ix as f32) / (divs as f32), (iy as f32) / (divs as f32)]);
                }
            }
            let stride = (divs + 1) as u32;
            for iy in 0..divs as u32 {
                for ix in 0..divs as u32 {
                    let a = base + iy * stride + ix;
                    let b = a + 1;
                    let c = a + stride + 1;
                    let d = a + stride;
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
        }
    };

    // Two disjoint subdivided legs (6 * 6 * 6 * 2 = 432 tris each -> 864 tris total)
    append_subdivided_box(
        &mut positions,
        &mut uvs,
        &mut indices,
        [0.0, 0.0, 0.0],
        [0.5, 2.0, 0.5],
        6,
    );
    append_subdivided_box(
        &mut positions,
        &mut uvs,
        &mut indices,
        [0.5, 0.0, 0.0],
        [2.0, 0.5, 0.5],
        6,
    );

    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "HeavyConcaveV1", "mesh": 0 }],
        "materials": [{ "name": material }],
        "meshes": [{
            "name": "HeavyConcaveV1Mesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a small watertight crate `.glb` (`0.8 m` cube -> default `ColliderMode::ConvexHull`).
fn build_small_crate_glb(half_ext: f32, material: &str) -> Vec<u8> {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    append_closed_box(
        &mut positions,
        &mut uvs,
        &mut indices,
        [-half_ext, 0.0, -half_ext],
        [half_ext, 2.0 * half_ext, half_ext],
    );
    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "CrateNode", "mesh": 0 }],
        "materials": [{ "name": material }],
        "meshes": [{
            "name": "CrateMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a small high-density watertight cube (`0.1 m` extent, 96 tris -> `> 90,000 tris/m^3`)
/// triggering `HIGH_TRIANGLE_DENSITY` cleanly without `OPEN_NON_MANIFOLD_WALL`.
fn build_high_density_small_prop_glb() -> Vec<u8> {
    const N: usize = 2; // 2x2 quads per face * 6 faces * 2 tris = 48? Let's use 3x3 = 108 tris!
    let divs = N + 1;
    let half = 0.05_f32;
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // Build a watertight subdivided cube via 6 face grids sharing exact corner/edge coordinates
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, half], [half, 0.0, 0.0], [0.0, half, 0.0]), // +Z
        ([0.0, 0.0, -half], [-half, 0.0, 0.0], [0.0, half, 0.0]), // -Z
        ([half, 0.0, 0.0], [0.0, 0.0, -half], [0.0, half, 0.0]), // +X
        ([-half, 0.0, 0.0], [0.0, 0.0, half], [0.0, half, 0.0]), // -X
        ([0.0, half, 0.0], [half, 0.0, 0.0], [0.0, 0.0, -half]), // +Y
        ([0.0, -half, 0.0], [half, 0.0, 0.0], [0.0, 0.0, half]), // -Y
    ];

    for (center, u_axis, v_axis) in faces {
        let base = positions.len() as u32;
        for iy in 0..=divs {
            for ix in 0..=divs {
                let su = -1.0 + 2.0 * (ix as f32) / (divs as f32);
                let sv = -1.0 + 2.0 * (iy as f32) / (divs as f32);
                positions.push([
                    center[0] + su * u_axis[0] + sv * v_axis[0],
                    center[1] + su * u_axis[1] + sv * v_axis[1] + half,
                    center[2] + su * u_axis[2] + sv * v_axis[2],
                ]);
                uvs.push([(ix as f32) / (divs as f32), (iy as f32) / (divs as f32)]);
            }
        }
        let stride = (divs + 1) as u32;
        for iy in 0..divs as u32 {
            for ix in 0..divs as u32 {
                let a = base + iy * stride + ix;
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    }

    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "DenseGem", "mesh": 0 }],
        "materials": [{ "name": "ruby_crystal" }],
        "meshes": [{
            "name": "DenseGemMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a `.gltf` + external `.bin` pair referencing `uri` (e.g. `"sub%20dir/mesh%20data.bin"`).
fn build_gltf_with_external_bin(uri: &str) -> (Vec<u8>, Vec<u8>) {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    append_closed_box(
        &mut positions,
        &mut uvs,
        &mut indices,
        [-0.4, 0.0, -0.3],
        [0.4, 0.6, 0.3],
    );
    let mut b = GlbBinBuilder::new();
    let pos_acc = b.push_positions(&positions);
    let uv_acc = b.push_uvs(&uvs);
    let idx_acc = b.push_indices_u32(&indices);
    b.finish_gltf_with_external_bin(
        json!({
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "ExternalChest", "mesh": 0 }],
            "materials": [{ "name": "chest_brass" }],
            "meshes": [{
                "name": "ExternalChestMesh",
                "primitives": [{
                    "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                    "indices": idx_acc,
                    "material": 0
                }]
            }]
        }),
        uri,
    )
}

// --- Aseprite binary fixture builders ---

const CHUNK_LAYER: u16 = 0x2004;
const CHUNK_CEL: u16 = 0x2005;
const CHUNK_TAGS: u16 = 0x2018;
const CHUNK_SLICE: u16 = 0x2022;

fn wrap_ase_chunk(chunk_type: u16, body: &[u8]) -> Vec<u8> {
    let size = (6 + body.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&chunk_type.to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn push_ase_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn make_ase_layer_chunk(name: &str) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1_u16.to_le_bytes()); // visible flag
    body.extend_from_slice(&0_u16.to_le_bytes()); // image layer
    body.extend_from_slice(&0_u16.to_le_bytes()); // child level
    body.extend_from_slice(&0_u16.to_le_bytes()); // default w
    body.extend_from_slice(&0_u16.to_le_bytes()); // default h
    body.extend_from_slice(&0_u16.to_le_bytes()); // blend normal
    body.push(255); // opacity
    body.extend_from_slice(&[0u8; 3]); // reserved
    push_ase_str(&mut body, name);
    wrap_ase_chunk(CHUNK_LAYER, &body)
}

fn make_ase_tags_chunk(tags: &[(&str, u16, u16, u8, u16)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    body.extend_from_slice(&[0u8; 8]);
    for &(name, from, to, dir, repeat) in tags {
        body.extend_from_slice(&from.to_le_bytes());
        body.extend_from_slice(&to.to_le_bytes());
        body.push(dir);
        body.extend_from_slice(&repeat.to_le_bytes());
        body.extend_from_slice(&[0u8; 6]);
        body.extend_from_slice(&[0u8; 3]); // rgb
        body.push(0);
        push_ase_str(&mut body, name);
    }
    wrap_ase_chunk(CHUNK_TAGS, &body)
}

fn make_ase_slice_pivot_chunk(name: &str, px: i32, py: i32) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1_u32.to_le_bytes()); // 1 key
    body.extend_from_slice(&2_u32.to_le_bytes()); // flags = has pivot
    body.extend_from_slice(&0_u32.to_le_bytes()); // reserved
    push_ase_str(&mut body, name);
    body.extend_from_slice(&0_u32.to_le_bytes()); // frame 0
    body.extend_from_slice(&0_i32.to_le_bytes()); // origin x
    body.extend_from_slice(&0_i32.to_le_bytes()); // origin y
    body.extend_from_slice(&16_u32.to_le_bytes()); // w
    body.extend_from_slice(&16_u32.to_le_bytes()); // h
    body.extend_from_slice(&px.to_le_bytes());
    body.extend_from_slice(&py.to_le_bytes());
    wrap_ase_chunk(CHUNK_SLICE, &body)
}

fn make_ase_zlib_cel_chunk(layer_idx: u16, w: u16, h: u16, rgba: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(rgba).expect("zlib compress cel");
    let compressed = enc.finish().expect("finish zlib");

    let mut body = Vec::new();
    body.extend_from_slice(&layer_idx.to_le_bytes());
    body.extend_from_slice(&0_i16.to_le_bytes()); // x
    body.extend_from_slice(&0_i16.to_le_bytes()); // y
    body.push(255); // opacity
    body.extend_from_slice(&2_u16.to_le_bytes()); // compressed image cel
    body.extend_from_slice(&0_i16.to_le_bytes()); // z-index
    body.extend_from_slice(&[0u8; 5]);
    body.extend_from_slice(&w.to_le_bytes());
    body.extend_from_slice(&h.to_le_bytes());
    body.extend_from_slice(&compressed);
    wrap_ase_chunk(CHUNK_CEL, &body)
}

fn build_aseprite_fixture(
    width: u16,
    height: u16,
    frame_durations: &[u16],
    layer_names: &[&str],
    tags: &[(&str, u16, u16, u8, u16)],
    pivot: Option<(i32, i32)>,
) -> Vec<u8> {
    let mut frames_bytes = Vec::new();
    let pixel_count = usize::from(width) * usize::from(height);

    for (fi, &dur_ms) in frame_durations.iter().enumerate() {
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        if fi == 0 {
            for &lname in layer_names {
                chunks.push(make_ase_layer_chunk(lname));
            }
            if !tags.is_empty() {
                chunks.push(make_ase_tags_chunk(tags));
            }
            if let Some((px, py)) = pivot {
                chunks.push(make_ase_slice_pivot_chunk("pivot", px, py));
            }
        }
        for (li, _) in layer_names.iter().enumerate() {
            let mut rgba = vec![0u8; pixel_count * 4];
            for p in rgba.chunks_exact_mut(4) {
                p[0] = ((fi * 40 + li * 55 + 20) % 255) as u8;
                p[1] = 128;
                p[2] = 240;
                p[3] = 255;
            }
            chunks.push(make_ase_zlib_cel_chunk(li as u16, width, height, &rgba));
        }

        let chunk_data: Vec<u8> = chunks.iter().flatten().copied().collect();
        let frame_size = (16 + chunk_data.len()) as u32;
        frames_bytes.extend_from_slice(&frame_size.to_le_bytes());
        frames_bytes.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
        frames_bytes.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
        frames_bytes.extend_from_slice(&dur_ms.to_le_bytes());
        frames_bytes.extend_from_slice(&[0u8; 2]);
        frames_bytes.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        frames_bytes.extend_from_slice(&chunk_data);
    }

    let mut header = vec![0u8; ASEPRITE_HEADER_SIZE];
    let total_size = (ASEPRITE_HEADER_SIZE + frames_bytes.len()) as u32;
    header[0..4].copy_from_slice(&total_size.to_le_bytes());
    header[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
    header[6..8].copy_from_slice(&(frame_durations.len() as u16).to_le_bytes());
    header[8..10].copy_from_slice(&width.to_le_bytes());
    header[10..12].copy_from_slice(&height.to_le_bytes());
    header[12..14].copy_from_slice(&32_u16.to_le_bytes()); // RGBA32
    header[14..18].copy_from_slice(&1_u32.to_le_bytes());
    header.extend_from_slice(&frames_bytes);
    header
}

// --- PNG / KTX2 / WAV fixture builders ---

fn build_png_rgba(width: u32, height: u32, seed: u8) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("write png header");
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
            px[0] = ((i as u8).wrapping_add(seed)) | 1;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        writer.write_image_data(&rgba).expect("write png data");
    }
    buf
}

fn build_wav_sine(
    sample_rate: u32,
    channels: u16,
    frames: usize,
    freq_hz: f32,
    smpl_loop: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("wav writer");
        for f in 0..frames {
            let t = (f as f32) / (sample_rate as f32);
            let s = ((core::f32::consts::TAU * freq_hz * t).sin() * 16_000.0) as i16;
            for c in 0..channels {
                writer
                    .write_sample(if c == 0 { s } else { s / 2 })
                    .expect("write wav sample");
            }
        }
        writer.finalize().expect("finalize wav");
    }
    let mut wav = cursor.into_inner();
    if let Some((loop_start, loop_end)) = smpl_loop {
        let mut smpl = vec![0u8; 60];
        smpl[28..32].copy_from_slice(&1_u32.to_le_bytes()); // num_sample_loops = 1
        smpl[44..48].copy_from_slice(&loop_start.to_le_bytes());
        smpl[48..52].copy_from_slice(&loop_end.to_le_bytes());
        wav.extend_from_slice(b"smpl");
        wav.extend_from_slice(&(smpl.len() as u32).to_le_bytes());
        wav.extend_from_slice(&smpl);
        let riff_size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    }
    wav
}

/// Extracts welded open boundary edges (`incident_triangles == 1`) from a cooked mesh LOD.
fn extract_open_boundary_edges(lod: &CookedMeshLod) -> BTreeSet<([i64; 3], [i64; 3])> {
    let qpos = |p: [f32; 3]| -> [i64; 3] {
        [
            (p[0] * 10_000.0).round() as i64,
            (p[1] * 10_000.0).round() as i64,
            (p[2] * 10_000.0).round() as i64,
        ]
    };
    let mut edge_counts: BTreeMap<([i64; 3], [i64; 3]), u32> = BTreeMap::new();
    for tri in lod.indices.chunks_exact(3) {
        let p0 = qpos(lod.vertices[tri[0] as usize].pos);
        let p1 = qpos(lod.vertices[tri[1] as usize].pos);
        let p2 = qpos(lod.vertices[tri[2] as usize].pos);
        for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    edge_counts
        .into_iter()
        .filter_map(|(edge, count)| (count == 1).then_some(edge))
        .collect()
}

/// Populates a workspace with 20 varied real binary assets across all 4 families and returns their
/// canonical relative asset paths in deterministic order.
fn populate_twenty_varied_assets(ws: &TempWorkspace) -> Vec<String> {
    let mut paths = Vec::with_capacity(20);

    // --- Family 1: 6 glTF / GLB 3D meshes ---
    // 1. Rigged knight (primitive_fit, skeleton + mixamorig:RightHand socket, 2 mats, 2 clips + markers)
    ws.write_file("characters/knight.glb", &build_rigged_knight_glb());
    paths.push("characters/knight.glb".to_owned());

    // 2. Open subdivided doorway wall (trimesh_static, preserves open boundary across LOD0..=LOD3)
    ws.write_file(
        "env/doorway_wall.glb",
        &build_open_subdivided_doorway_wall_glb(1.0),
    );
    ws.write_file(
        "env/doorway_wall.glb.import.json",
        br#"{ "collider_mode": "trimesh_static" }"#,
    );
    paths.push("env/doorway_wall.glb".to_owned());

    // 3. Concave L-bracket (compound_vhacd)
    ws.write_file("props/l_bracket.glb", &build_concave_l_bracket_glb());
    ws.write_file(
        "props/l_bracket.glb.import.json",
        br#"{ "collider_mode": "compound_vhacd", "vhacd_max_hulls": 4 }"#,
    );
    paths.push("props/l_bracket.glb".to_owned());

    // 4. Small prop crate (convex_hull)
    ws.write_file("props/crate.glb", &build_small_crate_glb(0.4, "wood_oak"));
    ws.write_file(
        "props/crate.glb.import.json",
        br#"{ "collider_mode": "convex_hull" }"#,
    );
    paths.push("props/crate.glb".to_owned());

    // 5. `.gltf` + external `.bin` with percent-encoded space URI (`sub%20dir/mesh%20data.bin`)
    let (gltf_json, gltf_bin) = build_gltf_with_external_bin("sub%20dir/mesh%20data.bin");
    ws.write_file("models/chest.gltf", &gltf_json);
    ws.write_file("models/sub dir/mesh data.bin", &gltf_bin);
    paths.push("models/chest.gltf".to_owned());

    // 6. Extreme-scale (> 100 m) + open non-manifold wall (triggers EXTREME_SCALE + OPEN_NON_MANIFOLD_WALL)
    ws.write_file(
        "env/giant_open_wall.glb",
        &build_open_subdivided_doorway_wall_glb(40.0),
    );
    paths.push("env/giant_open_wall.glb".to_owned());

    // --- Family 2: 4 Aseprite 2D / HD-2D sprites ---
    // 7. HD-2D hero sprite with albedo + normal + emissive, slice pivot, and 3 tags (idle, walk, attack)
    ws.write_file(
        "sprites/hero_hd2d.aseprite",
        &build_aseprite_fixture(
            16,
            16,
            &[100, 100, 80, 60],
            &["albedo", "Normal", "Emissive"],
            &[
                ("idle", 0, 1, 0, 0),
                ("walk", 2, 2, 0, 0),
                ("attack", 3, 3, 0, 1),
            ],
            Some((8, 15)),
        ),
    );
    ws.write_file(
        "sprites/hero_hd2d.aseprite.import.json",
        br#"{ "project_profile": "Hd2D" }"#,
    );
    paths.push("sprites/hero_hd2d.aseprite".to_owned());

    // 8. Albedo-only HD-2D sprite -> triggers MISSING_NORMAL_MAP_ON_HD2D_SPRITE
    ws.write_file(
        "sprites/slime_no_normal.aseprite",
        &build_aseprite_fixture(
            16,
            16,
            &[120, 120],
            &["albedo"],
            &[("bounce", 0, 1, 0, 0)],
            None,
        ),
    );
    ws.write_file(
        "sprites/slime_no_normal.aseprite.import.json",
        br#"{ "project_profile": "Hd2D" }"#,
    );
    paths.push("sprites/slime_no_normal.aseprite".to_owned());

    // 9. Animated torch sprite (albedo + emissive)
    ws.write_file(
        "sprites/torch.aseprite",
        &build_aseprite_fixture(
            16,
            16,
            &[90, 90],
            &["albedo", "emissive"],
            &[("burn", 0, 1, 0, 0)],
            Some((8, 16)),
        ),
    );
    paths.push("sprites/torch.aseprite".to_owned());

    // 10. Spinning coin sprite (albedo + normal)
    ws.write_file(
        "sprites/coin.aseprite",
        &build_aseprite_fixture(
            16,
            16,
            &[75, 75, 75, 75],
            &["albedo", "normal"],
            &[("spin", 0, 3, 0, 0)],
            Some((8, 8)),
        ),
    );
    paths.push("sprites/coin.aseprite".to_owned());

    // --- Family 3: 5 PNG / KTX2 textures ---
    // 11. sRGB albedo with mipmaps
    ws.write_file("textures/brick_albedo.png", &build_png_rgba(16, 16, 11));
    paths.push("textures/brick_albedo.png".to_owned());

    // 12. Linear normal map
    ws.write_file("textures/brick_normal.png", &build_png_rgba(16, 16, 22));
    paths.push("textures/brick_normal.png".to_owned());

    // 13. Pixel-art sprite texture (`filter: Nearest`, 1 mip level)
    ws.write_file("textures/pixel_sword.png", &build_png_rgba(16, 16, 33));
    ws.write_file(
        "textures/pixel_sword.png.import.json",
        br#"{ "filter": "nearest", "color_space": "srgb" }"#,
    );
    paths.push("textures/pixel_sword.png".to_owned());

    // 14. Pre-cooked KTX2 pass-through
    let (ktx2_bytes, _mip_count) = encode_rgba_to_ktx2(
        8,
        8,
        &vec![200u8; 8 * 8 * 4],
        TextureColorSpace::Srgb,
        true,
        true,
    )
    .expect("encode pre-cooked ktx2");
    ws.write_file("textures/prebaked.ktx2", &ktx2_bytes);
    paths.push("textures/prebaked.ktx2".to_owned());

    // 15. Emissive texture
    ws.write_file("textures/crystal_emissive.png", &build_png_rgba(16, 16, 44));
    paths.push("textures/crystal_emissive.png".to_owned());

    // --- Family 4: 5 WAV audio clips ---
    // 16. Short < 1 s SFX (48 kHz Pcm16)
    ws.write_file(
        "audio/hit_sfx.wav",
        &build_wav_sine(48_000, 1, 9_600, 440.0, None),
    );
    paths.push("audio/hit_sfx.wav".to_owned());

    // 17. 22050 Hz WAV resampled to 48 kHz Pcm16
    ws.write_file(
        "audio/retro_22k.wav",
        &build_wav_sine(22_050, 1, 4_410, 330.0, None),
    );
    paths.push("audio/retro_22k.wav".to_owned());

    // 18. >= 1 s WAV music track encoded as pure-Rust fixed-frame QOA with loop points
    ws.write_file(
        "audio/theme_loop.wav",
        &build_wav_sine(48_000, 1, 52_000, 220.0, Some((2_560, 48_640))),
    );
    paths.push("audio/theme_loop.wav".to_owned());

    // 19. Stereo short SFX (48 kHz Pcm16)
    ws.write_file(
        "audio/stereo_whoosh.wav",
        &build_wav_sine(48_000, 2, 12_000, 660.0, None),
    );
    paths.push("audio/stereo_whoosh.wav".to_owned());

    // 20. >= 1 s stereo ambient WAV encoded as QOA
    ws.write_file(
        "audio/ambient_pad.wav",
        &build_wav_sine(48_000, 2, 48_512, 110.0, None),
    );
    paths.push("audio/ambient_pad.wav".to_owned());

    assert_eq!(paths.len(), 20);
    paths
}

/// Asserts that `mesh` contains all 4 LOD levels (`LOD0..=LOD3`) with strictly decreasing
/// triangle counts.
fn assert_strictly_decreasing_four_lods(mesh: &CookedMesh, label: &str) {
    assert_eq!(
        mesh.lods.len(),
        4,
        "expected 4 LOD levels (LOD0..=LOD3) for {label}, got {}",
        mesh.lods.len()
    );
    let tri_counts: Vec<usize> = mesh
        .lods
        .iter()
        .enumerate()
        .map(|(i, lod)| {
            assert_eq!(
                lod.level, i as u8,
                "expected LOD{i} for {label}, got LOD{}",
                lod.level
            );
            lod.indices.len() / 3
        })
        .collect();
    assert!(
        tri_counts[0] > tri_counts[1]
            && tri_counts[1] > tri_counts[2]
            && tri_counts[2] > tri_counts[3]
            && tri_counts[3] > 0,
        "expected strictly decreasing non-zero triangle counts across LOD0..=LOD3 for {label}, got {tri_counts:?}"
    );
}

/// Verifies 100% parity between a persisted `AssetManifest` on disk and its cooked binary artifacts.
fn assert_manifest_cooked_parity(root: &Path, pipeline: &AssetPipeline, manifest: &AssetManifest) {
    // 1. Reload persisted `.tethys/manifests/<asset>.manifest.json` from disk and validate against
    //    Draft 2020-12 JSON Schema.
    let disk_manifest_path = pipeline
        .manifest_path(&manifest.asset_id)
        .expect("resolve persisted manifest path");
    let disk_raw = fs::read_to_string(&disk_manifest_path).unwrap_or_else(|err| {
        panic!(
            "failed to read persisted manifest at {}: {err}",
            disk_manifest_path.display()
        )
    });
    let disk_val: Value =
        serde_json::from_str(&disk_raw).expect("parse persisted disk manifest JSON");
    validate_manifest_json(&disk_val).expect("persisted disk manifest passes Draft 2020-12 schema");
    let expected_canonical = manifest
        .to_canonical_json_value()
        .expect("canonical manifest JSON");
    assert_eq!(
        disk_val, expected_canonical,
        "persisted disk manifest diverged from canonical manifest for {}",
        manifest.asset_id
    );

    // 2. LLM-facing pruned manifest stays < 250 tokens and passes Draft 2020-12 schema
    let pruned = manifest.pruned_for_token_budget(MANIFEST_TARGET_MAX_TOKENS - 1);
    let pruned_val = pruned
        .to_canonical_json_value()
        .expect("canonical pruned JSON");
    validate_manifest_json(&pruned_val).expect("pruned manifest passes Draft 2020-12 schema");
    let tokens = estimate_manifest_tokens(&pruned);
    assert!(
        tokens < MANIFEST_TARGET_MAX_TOKENS,
        "pruned manifest for '{}' exceeded 250 tokens: {tokens}",
        manifest.asset_id
    );

    // 3. 100% parity with decoded cooked binary artifacts on disk
    match manifest.kind {
        AssetKind::MeshStatic | AssetKind::MeshRigged => {
            let mesh_rel = manifest
                .cooked_artifacts
                .get("mesh")
                .expect("mesh cooked artifact");
            let cooked_mesh =
                CookedMesh::read_from_file(&root.join(mesh_rel)).expect("decode .tmesh from disk");
            assert_eq!(
                manifest.materials, cooked_mesh.materials,
                "material parity mismatch for {}",
                manifest.asset_id
            );

            if let Some(col_m) = &manifest.collider {
                if let Some(col_rel) = manifest.cooked_artifacts.get("collider") {
                    let cooked_col = CookedCollider::read_from_file(&root.join(col_rel))
                        .expect("decode .tcol from disk");
                    match (col_m.mode, &cooked_col.shape) {
                        (ColliderMode::None, CookedColliderShape::None) => {}
                        (
                            ColliderMode::TrimeshStatic,
                            CookedColliderShape::TriMeshStatic { vertices, indices },
                        ) => {
                            assert!(!vertices.is_empty());
                            assert_eq!(col_m.triangles, Some(indices.len() as u32));
                        }
                        (ColliderMode::ConvexHull, CookedColliderShape::ConvexHull { points }) => {
                            assert!(!points.is_empty());
                            assert_eq!(col_m.vertices, Some(points.len() as u32));
                        }
                        (
                            ColliderMode::CompoundVhacd,
                            CookedColliderShape::CompoundVhacd {
                                hulls,
                                volumetric_error_ratio,
                            },
                        ) => {
                            assert!(
                                !hulls.is_empty(),
                                "V-HACD .tcol for {} must contain >= 1 hull",
                                manifest.asset_id
                            );
                            assert_eq!(
                                col_m.hull_count,
                                Some(hulls.len() as u32),
                                "V-HACD hull count mismatch for {}",
                                manifest.asset_id
                            );
                            let m_err = col_m
                                .volumetric_error_ratio
                                .expect("V-HACD manifest must record volumetric_error_ratio");
                            assert!(
                                (m_err - volumetric_error_ratio).abs() <= 1e-5,
                                "V-HACD volumetric_error_ratio mismatch for {}: manifest={m_err}, .tcol={volumetric_error_ratio}",
                                manifest.asset_id
                            );
                        }
                        (ColliderMode::PrimitiveFit, CookedColliderShape::PrimitiveFit(_)) => {}
                        (mode, shape) => {
                            panic!(
                                "decoded .tcol mode mismatch for {}: manifest={mode:?}, .tcol={shape:?}",
                                manifest.asset_id
                            );
                        }
                    }
                } else {
                    assert_eq!(
                        col_m.mode,
                        ColliderMode::None,
                        "non-None collider manifest must reference a .tcol artifact"
                    );
                }
            }

            if let Some(skel_m) = &manifest.skeleton {
                let skel_rel = manifest
                    .cooked_artifacts
                    .get("skeleton")
                    .expect("skeleton cooked artifact");
                let cooked_skel = CookedSkeleton::read_from_file(&root.join(skel_rel))
                    .expect("decode .tskel from disk");
                assert_eq!(skel_m.bone_count as usize, cooked_skel.joints.len());
                assert_eq!(skel_m.sockets, cooked_skel.sockets);
                assert_eq!(
                    skel_m.hierarchy_compact, cooked_skel.hierarchy_compact,
                    "skeleton hierarchy_compact parity mismatch for {}",
                    manifest.asset_id
                );
                let manifest_bones = skel_m.all_bones_and_sockets();
                for joint in &cooked_skel.joints {
                    assert!(
                        manifest_bones.contains(&joint.name),
                        "manifest missing joint '{}'",
                        joint.name
                    );
                }
            }

            if !manifest.animations.is_empty() {
                let anim_rel = manifest
                    .cooked_artifacts
                    .get("animations")
                    .expect("animations cooked artifact");
                let cooked_anim = CookedAnimSet::read_from_file(&root.join(anim_rel))
                    .expect("decode .tanim from disk");
                assert_eq!(
                    manifest.animations.len(),
                    cooked_anim.clips.len(),
                    "animation clip count mismatch for {}",
                    manifest.asset_id
                );
                for (m_clip, c_clip) in manifest.animations.iter().zip(cooked_anim.clips.iter()) {
                    assert_eq!(m_clip.name, c_clip.name, "animation clip name mismatch");
                    assert_eq!(
                        m_clip.ticks_60hz, c_clip.ticks_60hz,
                        "animation ticks_60hz mismatch for '{}'",
                        m_clip.name
                    );
                    assert_eq!(
                        m_clip.looping, c_clip.looping,
                        "animation looping mismatch for '{}'",
                        m_clip.name
                    );
                    assert_eq!(
                        m_clip.markers.len(),
                        c_clip.markers.len(),
                        "animation marker count mismatch for '{}'",
                        m_clip.name
                    );
                    for (mm, cm) in m_clip.markers.iter().zip(c_clip.markers.iter()) {
                        assert_eq!(mm.name, cm.name, "animation marker name mismatch");
                        assert_eq!(mm.tick, cm.tick, "animation marker tick mismatch");
                    }
                }
            }
        }
        AssetKind::SpriteAtlas => {
            let sp = manifest.sprite.as_ref().expect("sprite manifest");
            let atlas_rel = manifest
                .cooked_artifacts
                .get("atlas")
                .expect("atlas cooked artifact");
            let cooked_atlas = CookedAtlas::read_from_file(&root.join(atlas_rel))
                .expect("decode .tatlas from disk");
            assert_eq!(sp.layers, cooked_atlas.channels);
            assert_eq!(sp.frames as usize, cooked_atlas.sprites.len());

            let fb_rel = manifest
                .cooked_artifacts
                .get("flipbook")
                .expect("flipbook cooked artifact");
            let cooked_fb = CookedFlipbook::read_from_file(&root.join(fb_rel))
                .expect("decode .tflipbook from disk");
            let m_tags: Vec<&str> = sp.tags.iter().map(|t| t.name.as_str()).collect();
            let c_tags: Vec<&str> = cooked_fb.tags.iter().map(|t| t.name.as_str()).collect();
            assert_eq!(m_tags, c_tags, "sprite tag parity mismatch");

            for layer in &sp.layers {
                let tex_rel = manifest
                    .cooked_artifacts
                    .get(layer)
                    .unwrap_or_else(|| panic!("missing cooked layer texture '{layer}'"));
                let ktx_bytes = fs::read(root.join(tex_rel)).expect("read layer ktx2");
                let hdr = Ktx2HeaderSummary::parse_bytes(&ktx_bytes).expect("parse layer ktx2");
                assert_eq!(hdr.pixel_width, cooked_atlas.width);
                assert_eq!(hdr.pixel_height, cooked_atlas.height);
            }
        }
        AssetKind::Texture => {
            let tex = manifest.texture.as_ref().expect("texture manifest");
            let tex_rel = manifest
                .cooked_artifacts
                .get("texture")
                .expect("texture cooked artifact");
            let ktx_bytes = fs::read(root.join(tex_rel)).expect("read .ktx2");
            let hdr = Ktx2HeaderSummary::parse_bytes(&ktx_bytes).expect("parse .ktx2 header");
            assert_eq!(hdr.pixel_width, tex.width);
            assert_eq!(hdr.pixel_height, tex.height);
            assert_eq!(hdr.level_count, tex.mip_levels);
        }
        AssetKind::Audio => {
            let aud = manifest.audio.as_ref().expect("audio manifest");
            let aud_rel = manifest
                .cooked_artifacts
                .get("audio")
                .expect("audio cooked artifact");
            let cooked_aud =
                CookedAudio::read_from_file(&root.join(aud_rel)).expect("decode .taudio from disk");
            assert_eq!(cooked_aud.sample_rate, CANONICAL_AUDIO_SAMPLE_RATE);
            assert_eq!(cooked_aud.sample_rate, aud.sample_rate);
            assert_eq!(cooked_aud.channels, aud.channels);
            assert_eq!(cooked_aud.encoding, aud.encoding);
        }
    }
}

// ============================================================================
// AC-1: 20 Varied Assets, Schema + Cooked Parity, Skin Weights, Boundary LODs, Warnings
// ============================================================================

#[test]
fn twenty_varied_assets_schema_cooked_parity_skin_lods_and_warnings() {
    let ws = TempWorkspace::new("ac1_twenty_assets");
    let asset_paths = populate_twenty_varied_assets(&ws);
    let pipeline = AssetPipeline::open(ws.path()).expect("open pipeline");

    let batch = pipeline
        .ingest_batch_detailed(&asset_paths, &IngestOptions::default())
        .expect("ingest 20 varied assets");
    assert_eq!(batch.outcomes.len(), 20);
    assert_eq!(batch.cooked_count, 20);
    assert_eq!(batch.cache_hits, 0);

    let mut by_id: BTreeMap<String, AssetManifest> = BTreeMap::new();
    for outcome in &batch.outcomes {
        assert_manifest_cooked_parity(ws.path(), &pipeline, &outcome.manifest);
        by_id.insert(outcome.manifest.asset_id.clone(), outcome.manifest.clone());
    }

    // --- 1. Rigged knight checks: skeleton, socket, materials, clips+markers, primitive_fit, LOD0..=LOD3 strictly decreasing & normalized skin weights ---
    let knight = &by_id["characters/knight.glb"];
    assert_eq!(knight.kind, AssetKind::MeshRigged);
    assert_eq!(
        knight.collider.as_ref().unwrap().mode,
        ColliderMode::PrimitiveFit
    );
    assert_eq!(knight.materials, vec!["armor_steel", "cape_cloth"]);
    let skel = knight.skeleton.as_ref().unwrap();
    assert!(
        skel.all_bones_and_sockets().contains("mixamorig:RightHand"),
        "expected mixamorig:RightHand socket in {:?}",
        skel
    );
    assert_eq!(knight.animations.len(), 2);
    assert_eq!(knight.animations[0].name, "idle");
    assert_eq!(knight.animations[1].name, "slash_01");
    assert_eq!(knight.animations[1].markers.len(), 2);
    assert_eq!(knight.animations[1].markers[0].name, "hitbox_open");
    assert_eq!(knight.animations[1].markers[0].tick, 9);
    assert_eq!(knight.animations[1].markers[1].name, "hitbox_close");
    assert_eq!(knight.animations[1].markers[1].tick, 16);

    let knight_mesh =
        CookedMesh::read_from_file(&ws.path().join(&knight.cooked_artifacts["mesh"])).unwrap();
    assert_strictly_decreasing_four_lods(&knight_mesh, "characters/knight.glb");
    for lod in &knight_mesh.lods {
        for (vi, v) in lod.vertices.iter().enumerate() {
            let w = v.weights.expect("skinned vertex must keep weights in LOD");
            let sum: f32 = w.iter().sum();
            assert!(
                (sum - 1.0).abs() <= 1e-4,
                "knight LOD{} vertex {vi} unnormalized skin weight sum: {sum}",
                lod.level
            );
        }
    }

    // --- 2. Open doorway wall checks: trimesh_static & open boundary edges intact across LOD1..LOD3 ---
    let doorway = &by_id["env/doorway_wall.glb"];
    assert_eq!(
        doorway.collider.as_ref().unwrap().mode,
        ColliderMode::TrimeshStatic
    );
    let doorway_mesh =
        CookedMesh::read_from_file(&ws.path().join(&doorway.cooked_artifacts["mesh"])).unwrap();
    assert!(doorway_mesh.lods.len() >= 2);
    let lod0_boundary = extract_open_boundary_edges(&doorway_mesh.lods[0]);
    assert!(!lod0_boundary.is_empty());
    for lod in &doorway_mesh.lods[1..] {
        assert_eq!(
            extract_open_boundary_edges(lod),
            lod0_boundary,
            "open doorway boundary edges distorted at LOD{}",
            lod.level
        );
    }

    // --- 3. Collider modes for concave L-bracket, crate, and external .gltf+.bin ---
    assert_eq!(
        by_id["props/l_bracket.glb"].collider.as_ref().unwrap().mode,
        ColliderMode::CompoundVhacd
    );
    assert_eq!(
        by_id["props/crate.glb"].collider.as_ref().unwrap().mode,
        ColliderMode::ConvexHull
    );
    assert_eq!(by_id["models/chest.gltf"].materials, vec!["chest_brass"]);

    // --- 4. Textures: sRGB mipmaps, Linear normal, Nearest pixel art (1 mip), KTX2 pass-through ---
    let brick_albedo = by_id["textures/brick_albedo.png"].texture.as_ref().unwrap();
    assert_eq!(brick_albedo.color_space, TextureColorSpace::Srgb);
    assert!(brick_albedo.mip_levels > 1);
    let brick_normal = by_id["textures/brick_normal.png"].texture.as_ref().unwrap();
    assert_eq!(brick_normal.color_space, TextureColorSpace::Linear);
    let pixel_sword = by_id["textures/pixel_sword.png"].texture.as_ref().unwrap();
    assert_eq!(pixel_sword.filter, TextureFilter::Nearest);
    assert_eq!(pixel_sword.mip_levels, 1);

    // --- 5. Audio: Pcm16 SFX, 22050 Hz -> 48 kHz resample, QOA music with loop points & O(1) seek ---
    assert_eq!(
        by_id["audio/hit_sfx.wav"].audio.as_ref().unwrap().encoding,
        AudioEncoding::Pcm16
    );
    assert_eq!(
        by_id["audio/retro_22k.wav"]
            .audio
            .as_ref()
            .unwrap()
            .sample_rate,
        CANONICAL_AUDIO_SAMPLE_RATE
    );
    let theme_m = &by_id["audio/theme_loop.wav"];
    let theme_aud = theme_m.audio.as_ref().unwrap();
    assert_eq!(theme_aud.encoding, AudioEncoding::Qoa);
    assert_eq!(theme_aud.loop_points, Some([2_560, 48_640]));

    let cooked_theme =
        CookedAudio::read_from_file(&ws.path().join(&theme_m.cooked_artifacts["audio"])).unwrap();
    let (byte_off, sample_in_frame) =
        qoa_seek_frame_offset(&cooked_theme.payload, 2_560).expect("O(1) QOA seek to loop start");
    assert_eq!(sample_in_frame, 2_560 % QOA_FRAME_SAMPLES);
    let (_ch, _sr, decoded_samples) =
        decode_qoa_frame_at(&cooked_theme.payload, byte_off).expect("decode seeked QOA frame");
    assert!(!decoded_samples.is_empty());

    // Malformed .ogg must fail cleanly without panicking.
    ws.write_file("audio/corrupt.ogg", b"NOT_AN_OGG_VORBIS_STREAM_0123456");
    let ogg_err = pipeline
        .ingest_asset("audio/corrupt.ogg", &IngestOptions::default())
        .unwrap_err();
    assert_eq!(ogg_err.code(), "ERR_ASSET_PARSE");

    // --- 6. All 4 automatic warnings verified accurately ---
    let giant_warnings: BTreeSet<AssetWarningCode> = by_id["env/giant_open_wall.glb"]
        .warnings
        .iter()
        .map(|w| w.code)
        .collect();
    assert!(
        giant_warnings.contains(&AssetWarningCode::ExtremeScale),
        "expected EXTREME_SCALE on giant_open_wall.glb: {:?}",
        giant_warnings
    );
    assert!(
        giant_warnings.contains(&AssetWarningCode::OpenNonManifoldWall),
        "expected OPEN_NON_MANIFOLD_WALL on giant_open_wall.glb: {:?}",
        giant_warnings
    );

    let hd2d_hero = &by_id["sprites/hero_hd2d.aseprite"];
    assert!(
        hd2d_hero.warnings.is_empty(),
        "HD-2D hero with normal map should emit 0 warnings: {:?}",
        hd2d_hero.warnings
    );
    // Explicit HD-2D `.tatlas` & `.tflipbook` cooked parity checks:
    let hero_atlas =
        CookedAtlas::read_from_file(&ws.path().join(&hd2d_hero.cooked_artifacts["atlas"]))
            .expect("decode hero_hd2d .tatlas");
    assert!(
        hero_atlas.padding >= 1,
        "expected anti-bleeding padding >= 1 on hero_hd2d .tatlas, got {}",
        hero_atlas.padding
    );
    for expected_ch in ["albedo", "normal", "emissive"] {
        assert!(
            hero_atlas.channels.iter().any(|ch| ch == expected_ch),
            "expected channel '{expected_ch}' in hero_hd2d .tatlas channels: {:?}",
            hero_atlas.channels
        );
    }
    assert_eq!(hero_atlas.sprites.len(), 4);
    for sp in &hero_atlas.sprites {
        assert_eq!(
            sp.pivot_px,
            [8.0, 15.0],
            "expected preserved Aseprite slice pivot [8, 15] on sprite '{}'",
            sp.name
        );
    }
    let hero_fb =
        CookedFlipbook::read_from_file(&ws.path().join(&hd2d_hero.cooked_artifacts["flipbook"]))
            .expect("decode hero_hd2d .tflipbook");
    assert_eq!(hero_fb.tags.len(), 3);
    let expected_tags: [(&str, &[(u32, u32)]); 3] = [
        ("idle", &[(100, 6), (100, 6)]),
        ("walk", &[(80, 5)]),
        ("attack", &[(60, 4)]),
    ];
    for (tag, &(exp_name, exp_frames)) in hero_fb.tags.iter().zip(expected_tags.iter()) {
        assert_eq!(tag.name, exp_name);
        let actual_frames: Vec<(u32, u32)> = tag
            .frames
            .iter()
            .map(|f| (f.duration_ms, f.duration_ticks_60hz))
            .collect();
        assert_eq!(
            actual_frames, exp_frames,
            "flipbook frame timing mismatch for tag '{exp_name}'"
        );
    }

    let slime_warnings: BTreeSet<AssetWarningCode> = by_id["sprites/slime_no_normal.aseprite"]
        .warnings
        .iter()
        .map(|w| w.code)
        .collect();
    assert!(
        slime_warnings.contains(&AssetWarningCode::MissingNormalMapOnHd2dSprite),
        "expected MISSING_NORMAL_MAP_ON_HD2D_SPRITE: {:?}",
        slime_warnings
    );

    // High-density small watertight prop triggers HIGH_TRIANGLE_DENSITY cleanly.
    ws.write_file("props/dense_gem.glb", &build_high_density_small_prop_glb());
    let gem_manifest = pipeline
        .ingest_asset("props/dense_gem.glb", &IngestOptions::default())
        .expect("ingest high density small prop");
    assert_manifest_cooked_parity(ws.path(), &pipeline, &gem_manifest);
    assert!(
        gem_manifest
            .warnings
            .iter()
            .any(|w| w.code == AssetWarningCode::HighTriangleDensity),
        "expected HIGH_TRIANGLE_DENSITY on dense_gem.glb: {:?}",
        gem_manifest.warnings
    );
}

// ============================================================================
// AC-2: < 5 ms BLAKE3 Cache Hit, Two-Tier Preview->Final, Sidecar Invalidation,
//       Racy-Clean Guard, & Generation Fence
// ============================================================================

#[test]
#[allow(clippy::disallowed_types)]
fn blake3_cache_under_5ms_two_tier_import_invalidation_racy_clean_and_generation_fence() {
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    let ws = TempWorkspace::new("ac2_cache_and_fencing");
    let asset_paths = populate_twenty_varied_assets(&ws);

    // Backdate all source files & sidecars by 10 s BEFORE first ingest so `stat-index.json`
    // flushes with 100% clean (non-racy) entries and activates the O(1) stat fast path!
    let clean_past = SystemTime::now() - Duration::from_secs(10);
    for rel in &asset_paths {
        let abs = ws.path().join(rel);
        OpenOptions::new()
            .write(true)
            .open(&abs)
            .expect("open source for backdate")
            .set_modified(clean_past)
            .expect("set_modified");
        let sidecar = sidecar_import_path(&abs);
        if sidecar.exists() {
            OpenOptions::new()
                .write(true)
                .open(&sidecar)
                .expect("open sidecar for backdate")
                .set_modified(clean_past)
                .expect("set_modified sidecar");
        }
    }
    let ext_bin = ws.path().join("models/sub dir/mesh data.bin");
    OpenOptions::new()
        .write(true)
        .open(&ext_bin)
        .expect("open external bin")
        .set_modified(clean_past)
        .expect("set_modified external bin");

    let pipeline = AssetPipeline::open(ws.path()).expect("open pipeline");
    let first = pipeline
        .ingest_batch_detailed(&asset_paths, &IngestOptions::default())
        .expect("initial 20-asset ingest");
    assert_eq!(first.cooked_count, 20);
    assert_eq!(first.cache_hits, 0);

    // Verify every single asset activates the racy-clean O(1) stat-index fast path (zero byte re-hashing)
    for rel in &asset_paths {
        let res = pipeline
            .cache()
            .resolve_source_hash_detailed(rel)
            .expect("resolve source hash");
        assert!(
            res.used_stat_fast_path,
            "expected stat-index fast path for backdated asset '{rel}'"
        );
    }

    // (a) Second batch on all 20 unchanged assets -> 20/20 (100%) BLAKE3 cache hits in < 5 ms!
    // Run 3 warm iterations and take the best elapsed time to eliminate cold OS/rayon scheduling jitter.
    let mut best_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        let hit_batch = pipeline
            .ingest_batch_detailed(&asset_paths, &IngestOptions::default())
            .expect("cached 20-asset batch");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(hit_batch.cache_hits, 20, "expected 20/20 cache hits");
        assert_eq!(hit_batch.cooked_count, 0);
        best_ms = best_ms.min(elapsed_ms);
    }
    #[cfg(not(debug_assertions))]
    assert!(
        best_ms < 5.0,
        "expected 20-asset BLAKE3 cache-hit batch < 5 ms in release, best was {best_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(
        best_ms < 20.0,
        "expected 20-asset BLAKE3 cache-hit batch < 20 ms in debug, best was {best_ms:.3} ms"
    );

    // (b) `fast_preview: true` emits manifest + LOD0 + collider synchronously in < 100 ms with
    //     `CookQuality::Preview` (LOD0-only `.tmesh` + `supercompressionScheme = 0` `.ktx2`).
    //     Removing `.final.json` + `.tethys/cooked/.../final/` and reopening `AssetPipeline` leaves
    //     ONLY the Preview cache record; a subsequent `fast_preview: false` MUST miss the Preview
    //     cache (`!cache_hit`) and upgrade to `CookQuality::Final` (`LOD0..=LOD3` strictly
    //     decreasing + Zstd `.ktx2`).
    let preview_ws = TempWorkspace::new("ac2_fast_preview");
    preview_ws.write_file("characters/knight.glb", &build_rigged_knight_glb());
    preview_ws.write_file("textures/preview_albedo.png", &build_png_rgba(16, 16, 77));
    let preview_pipe = AssetPipeline::open(preview_ws.path()).expect("open preview pipeline");

    let preview_opts = IngestOptions {
        fast_preview: true,
        ..IngestOptions::default()
    };
    let t_prev = Instant::now();
    let prev_out = preview_pipe
        .ingest_asset_detailed("characters/knight.glb", &preview_opts)
        .expect("fast_preview mesh ingest");
    let prev_ms = t_prev.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(prev_out.manifest.cook_quality, CookQuality::Preview);
    assert_eq!(prev_out.manifest.lods.len(), 1);
    assert_eq!(prev_out.manifest.lods[0].level, 0);
    assert!(prev_out.manifest.collider.is_some());
    assert!(
        prev_ms < 100.0,
        "fast_preview must complete synchronously in < 100 ms, took {prev_ms:.2} ms"
    );
    let prev_mesh_rel = prev_out.manifest.cooked_artifacts["mesh"].clone();
    let prev_mesh = CookedMesh::read_from_file(&preview_ws.path().join(&prev_mesh_rel))
        .expect("decode preview .tmesh");
    assert_eq!(
        prev_mesh.lods.len(),
        1,
        "Preview .tmesh must contain LOD0 only"
    );

    let tex_prev_out = preview_pipe
        .ingest_asset_detailed("textures/preview_albedo.png", &preview_opts)
        .expect("fast_preview texture ingest");
    assert_eq!(tex_prev_out.manifest.cook_quality, CookQuality::Preview);
    let tex_prev_rel = tex_prev_out.manifest.cooked_artifacts["texture"].clone();
    let tex_prev_hdr = Ktx2HeaderSummary::parse_bytes(
        &fs::read(preview_ws.path().join(&tex_prev_rel)).expect("read preview .ktx2"),
    )
    .expect("parse preview .ktx2 header");
    assert_eq!(
        tex_prev_hdr.supercompression_scheme, 0,
        "Preview .ktx2 must use supercompressionScheme = 0 (uncompressed)"
    );

    // Wait for background refinement, then strip `.final.json` & `.tethys/cooked/<short>/final/`
    // and reopen `AssetPipeline::open(root)` so the cache contains ONLY Preview records.
    preview_pipe.wait_background_jobs();
    for (hash, preview_artifact_rel) in [
        (&prev_out.manifest.content_hash, &prev_mesh_rel),
        (&tex_prev_out.manifest.content_hash, &tex_prev_rel),
    ] {
        let final_record = preview_ws
            .path()
            .join(".tethys/cache")
            .join(format!("{hash}.final.json"));
        if final_record.exists() {
            fs::remove_file(&final_record).expect("remove .final.json cache record");
        }
        let final_cooked_dir = preview_ws
            .path()
            .join(preview_artifact_rel)
            .parent()
            .expect("preview tier dir")
            .parent()
            .expect("short hash cooked dir")
            .join("final");
        if final_cooked_dir.exists() {
            fs::remove_dir_all(&final_cooked_dir).expect("remove .tethys/cooked/.../final dir");
        }
    }

    let reopened = AssetPipeline::open(preview_ws.path()).expect("reopen preview-only pipeline");
    let final_opts = IngestOptions {
        fast_preview: false,
        ..IngestOptions::default()
    };
    let final_out = reopened
        .ingest_asset_detailed("characters/knight.glb", &final_opts)
        .expect("final mesh ingest on preview-only cache");
    assert!(
        !final_out.cache_hit,
        "AssetPipeline with fast_preview: false MUST reject Preview-only cache (require_final = true)"
    );
    assert_eq!(final_out.manifest.cook_quality, CookQuality::Final);
    let final_mesh = CookedMesh::read_from_file(
        &preview_ws
            .path()
            .join(&final_out.manifest.cooked_artifacts["mesh"]),
    )
    .expect("decode final .tmesh");
    assert_strictly_decreasing_four_lods(&final_mesh, "characters/knight.glb (reopened Final)");

    let tex_final_out = reopened
        .ingest_asset_detailed("textures/preview_albedo.png", &final_opts)
        .expect("final texture ingest on preview-only cache");
    assert!(
        !tex_final_out.cache_hit,
        "AssetPipeline with fast_preview: false MUST reject Preview-only texture cache"
    );
    assert_eq!(tex_final_out.manifest.cook_quality, CookQuality::Final);
    let tex_final_hdr = Ktx2HeaderSummary::parse_bytes(
        &fs::read(
            preview_ws
                .path()
                .join(&tex_final_out.manifest.cooked_artifacts["texture"]),
        )
        .expect("read final .ktx2"),
    )
    .expect("parse final .ktx2 header");
    assert_eq!(
        tex_final_hdr.supercompression_scheme, 2,
        "Final .ktx2 must upgrade to Zstd supercompressionScheme = 2"
    );

    // Also prove directly on AssetCache that a Preview-only cache record NEVER satisfies `require_final = true`.
    let tier_ws = TempWorkspace::new("ac2_tier_isolation");
    tier_ws.write_file("props/crate.glb", &build_small_crate_glb(0.4, "wood"));
    let tier_pipe = AssetPipeline::open(tier_ws.path()).unwrap();
    let p_res = tier_pipe
        .ingest_asset_detailed("props/crate.glb", &preview_opts)
        .unwrap();
    assert_eq!(p_res.manifest.cook_quality, CookQuality::Preview);
    // Explicitly test cache tier isolation using a fresh cache record with only Preview stored:
    let cache_only = AssetCache::open(tier_ws.path()).unwrap();
    let mut only_preview_manifest = p_res.manifest.clone();
    only_preview_manifest.cook_quality = CookQuality::Preview;
    let isolated_opts = IngestOptions {
        scale_override: Some(1.25),
        ..IngestOptions::default()
    };
    let (_, _, iso_key) = cache_only
        .compute_lookup_key_for_asset("props/crate.glb", &isolated_opts)
        .unwrap();
    only_preview_manifest.content_hash = iso_key;
    cache_only
        .store("props/crate.glb", &isolated_opts, &only_preview_manifest)
        .unwrap();
    assert!(
        cache_only
            .lookup_fast("props/crate.glb", &isolated_opts, true)
            .unwrap()
            .is_none(),
        "Preview cache record must NEVER satisfy require_final=true"
    );
    assert!(
        cache_only
            .lookup_fast("props/crate.glb", &isolated_opts, false)
            .unwrap()
            .is_some(),
        "Preview cache record must satisfy require_final=false"
    );

    // (c) Mutating sidecar `.import.json` WITHOUT touching source `.glb`'s mtime invalidates cache!
    let crate_abs = ws.path().join("props/crate.glb");
    let crate_mtime_before = fs::symlink_metadata(&crate_abs)
        .unwrap()
        .modified()
        .unwrap();
    let crate_sidecar = sidecar_import_path(&crate_abs);
    atomic_write_bytes(
        &crate_sidecar,
        br#"{ "collider_mode": "primitive_fit", "scale_override": 2.0 }"#,
    )
    .unwrap();
    let crate_mtime_after = fs::symlink_metadata(&crate_abs)
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(crate_mtime_before, crate_mtime_after);

    let recooked = pipeline
        .ingest_asset_detailed("props/crate.glb", &IngestOptions::default())
        .expect("sidecar mutation re-cook");
    assert!(
        !recooked.cache_hit,
        "mutating .import.json sidecar must invalidate BLAKE3 cache"
    );
    assert_eq!(
        recooked.manifest.collider.as_ref().unwrap().mode,
        ColliderMode::PrimitiveFit
    );

    // (d) Same-byte-length, same-timestamp rewrite triggers racy-clean re-hash and detects V2 bytes
    //     even after another asset flushes `stat-index.json` in a later second!
    let racy_ws = TempWorkspace::new("ac2_racy_clean");
    let a_rel = "props/a.glb";
    let b_rel = "props/b.glb";
    let a_abs = racy_ws.path().join(a_rel);
    let b_abs = racy_ws.path().join(b_rel);
    let dummy_tmesh = ".tethys/cooked/racy/m.tmesh";
    racy_ws.write_file(dummy_tmesh, b"cooked_mesh");

    let v1_bytes = b"GLB_RACY_V1_0001";
    let v2_bytes = b"GLB_RACY_V2_0001";
    assert_eq!(v1_bytes.len(), v2_bytes.len());

    let racy_cache = AssetCache::open(racy_ws.path()).unwrap();
    let default_opts = IngestOptions::default();

    let mut orig_mtime = UNIX_EPOCH;
    for _ in 0..4 {
        atomic_write_bytes(&a_abs, v1_bytes).unwrap();
        let (_, _, k1) = racy_cache
            .compute_lookup_key_for_asset(a_rel, &default_opts)
            .unwrap();
        let mut m = first.outcomes[3].manifest.clone();
        m.asset_id = a_rel.to_owned();
        m.content_hash = k1;
        m.cooked_artifacts = BTreeMap::from([("mesh".to_owned(), dummy_tmesh.to_owned())]);
        racy_cache.store(a_rel, &default_opts, &m).unwrap();

        orig_mtime = fs::symlink_metadata(&a_abs).unwrap().modified().unwrap();
        let idx_mtime = fs::symlink_metadata(racy_cache.stat_index_path())
            .unwrap()
            .modified()
            .unwrap();
        if orig_mtime.duration_since(UNIX_EPOCH).unwrap().as_secs()
            == idx_mtime.duration_since(UNIX_EPOCH).unwrap().as_secs()
        {
            break;
        }
    }

    // Rewrite A in-place with same length & identical mtime
    {
        let mut f = File::create(&a_abs).unwrap();
        f.write_all(v2_bytes).unwrap();
        f.flush().unwrap();
        f.set_modified(orig_mtime).unwrap();
    }

    // Wait across a 1-second boundary and store B so stat-index flushes in a later second
    std::thread::sleep(Duration::from_millis(1100));
    atomic_write_bytes(&b_abs, b"GLB_OTHER_B_0001").unwrap();
    let (_, _, kb) = racy_cache
        .compute_lookup_key_for_asset(b_rel, &default_opts)
        .unwrap();
    let mut mb = first.outcomes[3].manifest.clone();
    mb.asset_id = b_rel.to_owned();
    mb.content_hash = kb;
    mb.cooked_artifacts = BTreeMap::from([("mesh".to_owned(), dummy_tmesh.to_owned())]);
    racy_cache.store(b_rel, &default_opts, &mb).unwrap();

    // Racy-clean smudging MUST detect V2 bytes (never falsely trusting stale stat-index)!
    let res_a = racy_cache.resolve_source_hash_detailed(a_rel).unwrap();
    assert!(!res_a.used_stat_fast_path);
    assert_eq!(res_a.source_bytes_hash, blake3_bytes_tag(v2_bytes));
    assert!(
        racy_cache
            .lookup_fast(a_rel, &default_opts, true)
            .unwrap()
            .is_none()
    );

    // (e) Generation fence: re-ingesting V2 while V1's heavier `fast_preview` background
    //     refinement (subdivided 864-tri concave mesh + V-HACD) is genuinely in-flight NEVER
    //     publishes a stale V1 Final event after V2 commits and NEVER overwrites V2 on disk!
    let fence_ws = TempWorkspace::new("ac2_gen_fence");
    let fence_rel = "props/fenced.glb";
    fence_ws.write_file(fence_rel, &build_heavy_concave_v1_glb("mat_v1"));

    type PublishedEvent = (String, CookQuality, Vec<String>);
    let published: Arc<Mutex<Vec<PublishedEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let published_cb = Arc::clone(&published);
    let fence_pipe = AssetPipeline::open(fence_ws.path())
        .unwrap()
        .with_publish_hook(Arc::new(move |m: &AssetManifest| {
            published_cb.lock().unwrap().push((
                m.content_hash.clone(),
                m.cook_quality,
                m.materials.clone(),
            ));
        }));

    // Ingest heavier V1 with fast_preview: true + CompoundVhacd (spawns background V1 Final job)
    let v1_preview_opts = IngestOptions {
        fast_preview: true,
        collider_mode: Some(ColliderMode::CompoundVhacd),
        vhacd_max_hulls: Some(8),
        ..IngestOptions::default()
    };
    let v1_out = fence_pipe
        .ingest_asset_detailed(fence_rel, &v1_preview_opts)
        .unwrap();
    assert_eq!(v1_out.manifest.materials, vec!["mat_v1"]);
    assert_eq!(v1_out.manifest.cook_quality, CookQuality::Preview);
    assert!(
        v1_out.background_upgrade_scheduled,
        "V1 fast_preview must schedule background Final upgrade"
    );

    // Immediately overwrite with V2 and ingest Final synchronously while V1 background is in-flight!
    fence_ws.write_file(fence_rel, &build_small_crate_glb(0.9, "mat_v2"));
    let v2_out = fence_pipe
        .ingest_asset_detailed(fence_rel, &IngestOptions::default())
        .unwrap();
    assert_eq!(v2_out.manifest.materials, vec!["mat_v2"]);
    assert_eq!(v2_out.manifest.cook_quality, CookQuality::Final);
    assert!(v2_out.generation > v1_out.generation);

    // Wait for background V1 job to observe the generation fence and exit cleanly
    fence_pipe.wait_background_jobs();

    // Verify persisted `.manifest.json` on disk is STILL V2 Final (never clobbered by V1)
    let disk_manifest_path = fence_pipe.manifest_path(fence_rel).unwrap();
    let disk_manifest: AssetManifest =
        serde_json::from_str(&fs::read_to_string(&disk_manifest_path).unwrap()).unwrap();
    assert_eq!(disk_manifest.content_hash, v2_out.manifest.content_hash);
    assert_eq!(disk_manifest.materials, vec!["mat_v2"]);
    assert_eq!(disk_manifest.cook_quality, CookQuality::Final);

    // Verify NO V1 Final event was ever published AFTER V2 committed, and the last event is V2 Final
    let events = published.lock().unwrap();
    let v2_pos = events
        .iter()
        .position(|e| e.0 == v2_out.manifest.content_hash && e.1 == CookQuality::Final)
        .expect("V2 Final publish hook event must be recorded");
    assert!(
        !events[v2_pos + 1..]
            .iter()
            .any(|e| e.0 == v1_out.manifest.content_hash && e.1 == CookQuality::Final),
        "stale V1 Final event was published AFTER V2 committed: {:?}",
        *events
    );
    let last_event = events.last().expect("at least one publish hook event");
    assert_eq!(last_event.0, v2_out.manifest.content_hash);
    assert_eq!(last_event.1, CookQuality::Final);
    assert_eq!(last_event.2, vec!["mat_v2"]);
}

// ============================================================================
// AC-4 Security: glTF Path Traversal / Remote URI & Aseprite Zlib Bomb Rejection
// ============================================================================

#[test]
fn gltf_traversal_uri_and_aseprite_zlib_bomb_rejected_gracefully() {
    let ws = TempWorkspace::new("ac4_security");
    let pipeline = AssetPipeline::open(ws.path()).expect("open pipeline");

    // 1. glTF JSON with path traversal URI `"../../etc/passwd"` -> ERR_ASSET_INVALID_PATH
    let traversal_gltf = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "../../etc/passwd", "byteLength": 16 }]
    });
    ws.write_file(
        "evil/traversal.gltf",
        serde_json::to_string(&traversal_gltf).unwrap().as_bytes(),
    );
    let err_trav = pipeline
        .ingest_asset("evil/traversal.gltf", &IngestOptions::default())
        .unwrap_err();
    assert_eq!(err_trav.code(), "ERR_ASSET_INVALID_PATH");

    // 2. glTF JSON with remote HTTP/HTTPS URI -> ERR_ASSET_INVALID_PATH
    let remote_gltf = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "https://evil.invalid/mesh.bin", "byteLength": 16 }]
    });
    ws.write_file(
        "evil/remote.gltf",
        serde_json::to_string(&remote_gltf).unwrap().as_bytes(),
    );
    let err_remote = pipeline
        .ingest_asset("evil/remote.gltf", &IngestOptions::default())
        .unwrap_err();
    assert_eq!(err_remote.code(), "ERR_ASSET_INVALID_PATH");

    // 3. Aseprite zlib bomb inside a small 4x4 cel inflating > 64 MiB -> ERR_ASSET_MEMORY_LIMIT
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
    let zeros = [0u8; 65_536];
    for _ in 0..((MAX_DECOMPRESSED_BYTES / zeros.len()) + 2) {
        enc.write_all(&zeros).unwrap();
    }
    let bomb_zlib = enc.finish().unwrap();

    let mut cel_body = Vec::new();
    cel_body.extend_from_slice(&0_u16.to_le_bytes()); // layer 0
    cel_body.extend_from_slice(&0_i16.to_le_bytes()); // x
    cel_body.extend_from_slice(&0_i16.to_le_bytes()); // y
    cel_body.push(255); // opacity
    cel_body.extend_from_slice(&2_u16.to_le_bytes()); // compressed cel
    cel_body.extend_from_slice(&0_i16.to_le_bytes()); // z-index
    cel_body.extend_from_slice(&[0u8; 5]);
    cel_body.extend_from_slice(&4_u16.to_le_bytes()); // claims 4x4
    cel_body.extend_from_slice(&4_u16.to_le_bytes());
    cel_body.extend_from_slice(&bomb_zlib);

    let chunk_data = [
        make_ase_layer_chunk("albedo"),
        wrap_ase_chunk(CHUNK_CEL, &cel_body),
    ]
    .concat();
    let mut frame = Vec::new();
    frame.extend_from_slice(&((16 + chunk_data.len()) as u32).to_le_bytes());
    frame.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
    frame.extend_from_slice(&2_u16.to_le_bytes());
    frame.extend_from_slice(&100_u16.to_le_bytes());
    frame.extend_from_slice(&[0u8; 2]);
    frame.extend_from_slice(&2_u32.to_le_bytes());
    frame.extend_from_slice(&chunk_data);

    let mut bomb_file = vec![0u8; ASEPRITE_HEADER_SIZE];
    let total = (ASEPRITE_HEADER_SIZE + frame.len()) as u32;
    bomb_file[0..4].copy_from_slice(&total.to_le_bytes());
    bomb_file[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
    bomb_file[6..8].copy_from_slice(&1_u16.to_le_bytes());
    bomb_file[8..10].copy_from_slice(&16_u16.to_le_bytes());
    bomb_file[10..12].copy_from_slice(&16_u16.to_le_bytes());
    bomb_file[12..14].copy_from_slice(&32_u16.to_le_bytes());
    bomb_file.extend_from_slice(&frame);

    ws.write_file("evil/zlib_bomb.aseprite", &bomb_file);
    let err_bomb = pipeline
        .ingest_asset("evil/zlib_bomb.aseprite", &IngestOptions::default())
        .unwrap_err();
    assert_eq!(err_bomb.code(), "ERR_ASSET_MEMORY_LIMIT");
}

// ============================================================================
// AC-6: Standalone Feature Isolation (`--no-default-features`)
// ============================================================================

#[test]
fn standalone_no_default_features_excludes_heavy_ingest_deps() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new(env!("CARGO"))
        .current_dir(manifest_dir)
        .args([
            "tree",
            "--no-default-features",
            "--edges",
            "normal",
            "--prefix",
            "none",
            "-p",
            "tethys-assets",
            "--locked",
        ])
        .output()
        .expect("run cargo tree --no-default-features -p tethys-assets");

    assert!(
        output.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let tree_stdout = String::from_utf8(output.stdout).expect("utf8 cargo tree output");
    let dep_names: BTreeSet<&str> = tree_stdout
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .collect();

    for forbidden in [
        "gltf", "png", "flate2", "hound", "lewton", "rayon", "base64", "zstd",
    ] {
        assert!(
            !dep_names.contains(forbidden),
            "standalone `tethys-assets --no-default-features` must NOT depend on `{forbidden}`!\nResolved tree:\n{tree_stdout}"
        );
    }
}
