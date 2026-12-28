//! End-to-End JSON-RPC MCP Asset Pipeline Integration Suite (Issue #9 / T-09: AC-5).
//!
//! Exercises the complete MCP asset workflow over `SessionPool` + `dispatch_json_rpc_value`:
//! 1. `tools/list` returns 17 tools including `argus.screenshot`, `asset.ingest`, `asset.manifest`, `asset.search`, `shader.put`.
//! 2. Concurrent non-blocking execution: `session.fork` + `critic.play` on one thread while
//!    another thread runs `asset.ingest` -> zero deadlock, zero corruption, active session intact.
//! 3. `asset.manifest` returns `< 250`-token Draft 2020-12 valid JSON for every ingested asset.
//! 4. `asset.search` filters cleanly by `kind`, `tag`, and `query`.
//! 5. `scene.patch` (`update_assets`) binds a bogus bone -> `critic.check` fails with
//!    `ERR_BONE_NOT_FOUND`; patch fixes to `mixamorig:RightHand` -> `critic.check` passes;
//!    `critic.play` traverses the ingested `trimesh_static` open doorway!
//! 6. `asset.ingest` with `fast_preview: true` -> background upgrade completes -> subsequent
//!    `asset.manifest` reports `cook_quality == "final"` with bumped `catalog_rev`!

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use serde_json::{Value, json};
use tethys_argus::estimate_json_tokens;
use tethys_assets::{MANIFEST_TARGET_MAX_TOKENS, atomic_write_bytes, validate_manifest_json};
use tethys_mcp::{DispatchOutcome, SessionPool, SharedProjectBase, dispatch_json_rpc_value};
use tethys_sim::ColliderFlags;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempProject {
    root: PathBuf,
}

impl TempProject {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tethys_mcp_assets_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).expect("create temp project");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write_bytes(&self, rel: &str, bytes: &[u8]) {
        atomic_write_bytes(&self.root.join(rel), bytes).expect("write project file");
    }

    fn write_str(&self, rel: &str, content: &str) {
        self.write_bytes(rel, content.as_bytes());
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ============================================================================
// Zero-Extra-Dependency Deterministic Binary Fixture Builders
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

fn build_rigged_knight_glb() -> Vec<u8> {
    let mut b = GlbBinBuilder::new();
    let id_mat = [
        1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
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
        "scenes": [{ "nodes": [0, 4] }],
        "nodes": [
            { "name": "root", "children": [1] },
            { "name": "hips", "children": [2] },
            { "name": "hand_r", "children": [3] },
            { "name": "mixamorig:RightHand", "extras": { "sim_socket": true } },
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

/// Watertight 2-manifold wall along Z = 0 (`X in [-4, 4], Y in [0, 3], Z in [-0.2, 0.2]`) with
/// open central doorway (`X in [-1, 1], Y in [0, 2.2]`).
fn build_doorway_wall_glb() -> Vec<u8> {
    let xs = [-4.0_f32, -1.0, 1.0, 4.0];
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
        "materials": [{ "name": "wall_stone" }],
        "meshes": [{
            "name": "DoorwayMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": 0
            }]
        }]
    }))
}

/// Builds a valid `.aseprite` HD-2D sprite with `albedo` + `normal` layers and 3 tags
/// (`idle`, `walk`, `attack`) using uncompressed raw RGBA cels (cel_type = 0).
fn build_hd2d_aseprite() -> Vec<u8> {
    let wrap_chunk = |chunk_type: u16, body: &[u8]| -> Vec<u8> {
        let size = (6 + body.len()) as u32;
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&chunk_type.to_le_bytes());
        out.extend_from_slice(body);
        out
    };
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u16).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let make_layer = |name: &str| -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&1_u16.to_le_bytes());
        body.extend_from_slice(&0_u16.to_le_bytes());
        body.extend_from_slice(&0_u16.to_le_bytes());
        body.extend_from_slice(&0_u16.to_le_bytes());
        body.extend_from_slice(&0_u16.to_le_bytes());
        body.extend_from_slice(&0_u16.to_le_bytes());
        body.push(255);
        body.extend_from_slice(&[0u8; 3]);
        push_str(&mut body, name);
        wrap_chunk(0x2004, &body)
    };
    let make_tags = |tags: &[(&str, u16, u16, u8, u16)]| -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        body.extend_from_slice(&[0u8; 8]);
        for &(name, from, to, dir, repeat) in tags {
            body.extend_from_slice(&from.to_le_bytes());
            body.extend_from_slice(&to.to_le_bytes());
            body.push(dir);
            body.extend_from_slice(&repeat.to_le_bytes());
            body.extend_from_slice(&[0u8; 6]);
            body.extend_from_slice(&[0u8; 3]);
            body.push(0);
            push_str(&mut body, name);
        }
        wrap_chunk(0x2018, &body)
    };
    let make_raw_cel = |layer_idx: u16, w: u16, h: u16, rgba: &[u8]| -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&layer_idx.to_le_bytes());
        body.extend_from_slice(&0_i16.to_le_bytes());
        body.extend_from_slice(&0_i16.to_le_bytes());
        body.push(255);
        body.extend_from_slice(&0_u16.to_le_bytes()); // cel_type = 0 (Raw Image Data)
        body.extend_from_slice(&0_i16.to_le_bytes());
        body.extend_from_slice(&[0u8; 5]);
        body.extend_from_slice(&w.to_le_bytes());
        body.extend_from_slice(&h.to_le_bytes());
        body.extend_from_slice(rgba);
        wrap_chunk(0x2005, &body)
    };

    let width: u16 = 8;
    let height: u16 = 8;
    let durations: [u16; 4] = [100, 100, 80, 60];
    let layers = ["albedo", "normal"];
    let mut frames_bytes = Vec::new();

    for (fi, &dur_ms) in durations.iter().enumerate() {
        let mut chunks = Vec::new();
        if fi == 0 {
            for l in layers {
                chunks.push(make_layer(l));
            }
            chunks.push(make_tags(&[
                ("idle", 0, 1, 0, 0),
                ("walk", 2, 2, 0, 0),
                ("attack", 3, 3, 0, 1),
            ]));
        }
        for (li, _) in layers.iter().enumerate() {
            let mut rgba = vec![0u8; usize::from(width) * usize::from(height) * 4];
            for px in rgba.chunks_exact_mut(4) {
                px[0] = ((fi * 40 + li * 80) % 255) as u8;
                px[1] = 128;
                px[2] = 255;
                px[3] = 255;
            }
            chunks.push(make_raw_cel(li as u16, width, height, &rgba));
        }
        let chunk_data: Vec<u8> = chunks.iter().flatten().copied().collect();
        let frame_size = (16 + chunk_data.len()) as u32;
        frames_bytes.extend_from_slice(&frame_size.to_le_bytes());
        frames_bytes.extend_from_slice(&0xF1FA_u16.to_le_bytes());
        frames_bytes.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
        frames_bytes.extend_from_slice(&dur_ms.to_le_bytes());
        frames_bytes.extend_from_slice(&[0u8; 2]);
        frames_bytes.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        frames_bytes.extend_from_slice(&chunk_data);
    }

    let mut header = vec![0u8; 128];
    let total = (128 + frames_bytes.len()) as u32;
    header[0..4].copy_from_slice(&total.to_le_bytes());
    header[4..6].copy_from_slice(&0xA5E0_u16.to_le_bytes());
    header[6..8].copy_from_slice(&(durations.len() as u16).to_le_bytes());
    header[8..10].copy_from_slice(&width.to_le_bytes());
    header[10..12].copy_from_slice(&height.to_le_bytes());
    header[12..14].copy_from_slice(&32_u16.to_le_bytes());
    header[14..18].copy_from_slice(&1_u32.to_le_bytes());
    header.extend_from_slice(&frames_bytes);
    header
}

/// Builds a valid uncompressed RGBA8 PNG image in pure Rust (zero external PNG encoder dep).
fn build_minimal_png_rgba(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let mut s1 = 1_u32;
        let mut s2 = 0_u32;
        for &b in data {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        (s2 << 16) | s1
    }

    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc_buf = Vec::with_capacity(4 + data.len());
        crc_buf.extend_from_slice(tag);
        crc_buf.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
    }

    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_chunk(&mut out, b"IHDR", &ihdr);

    let mut row = Vec::with_capacity((1 + width * 4) as usize);
    row.push(0); // filter type None
    for _ in 0..width {
        row.extend_from_slice(&color);
    }
    let mut raw_scanlines = Vec::with_capacity((height as usize) * row.len());
    for _ in 0..height {
        raw_scanlines.extend_from_slice(&row);
    }
    assert!(raw_scanlines.len() <= u16::MAX as usize);
    let len16 = raw_scanlines.len() as u16;
    let mut zlib = Vec::with_capacity(2 + 5 + raw_scanlines.len() + 4);
    zlib.push(0x78);
    zlib.push(0x01);
    zlib.push(0x01); // final stored block
    zlib.extend_from_slice(&len16.to_le_bytes());
    zlib.extend_from_slice(&(!len16).to_le_bytes());
    zlib.extend_from_slice(&raw_scanlines);
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());
    push_chunk(&mut out, b"IDAT", &zlib);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

/// Builds a valid 48 kHz mono PCM16 RIFF/WAVE file in pure Rust.
fn build_minimal_wav_pcm16(sample_rate: u32, frames: usize) -> Vec<u8> {
    let data_len = (frames * 2) as u32;
    let riff_len = 36 + data_len;
    let mut out = Vec::with_capacity((44 + data_len) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..frames {
        let t = (i as f32) / (sample_rate as f32);
        let sample = ((core::f32::consts::TAU * 440.0 * t).sin() * 14_000.0) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Helper invoking a JSON-RPC 2.0 `tools/call` through `dispatch_json_rpc_value`.
fn rpc_call_tool(pool: &Arc<SessionPool>, id: u64, name: &str, arguments: Value) -> (bool, Value) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments
        }
    });
    let DispatchOutcome::Response(resp) = dispatch_json_rpc_value(pool, None, req) else {
        panic!("expected JSON-RPC response for tool '{name}'");
    };
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC protocol error on '{name}': {resp}"
    );
    let result = resp.get("result").expect("JSON-RPC result");
    let is_error = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let structured = result
        .get("structuredContent")
        .cloned()
        .unwrap_or(Value::Null);
    (is_error, structured)
}

// ============================================================================
// AC-5: Full MCP JSON-RPC Asset Ingest, Manifest, Search, Non-Blocking Sessions,
//       Doorway Traversal, & Fast-Preview Upgrade
// ============================================================================

#[test]
fn mcp_asset_ingest_manifest_search_non_blocking_sessions_and_fast_preview_upgrade() {
    let proj = TempProject::new("ac5_e2e");

    // Populate a Full3D Tethys project with floor, doorway wall placeholder, and walking knight.
    proj.write_str(
        "project.toml",
        r#"
schema_version = 1
name = "mcp_assets_ac5_project"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/walk.luau"]
"#,
    );

    proj.write_str(
        "scenes/arena/scene.json",
        r#"{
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
        }"#,
    );

    proj.write_str(
        "scenes/arena/layers/terrain.layer.json",
        &format!(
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
                        "id": "doorway",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC
        ),
    );

    proj.write_str(
        "scenes/arena/layers/actors.layer.json",
        r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "knight",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.6, -2.0] },
                        "RigidBody": {
                            "body_type": 0,
                            "linear_damping": 0.0,
                            "gravity_scale": 1.0
                        },
                        "Collider": {
                            "shape_kind": 0,
                            "half_extents": [0.3, 0.5, 0.3]
                        }
                    }
                }
            ]
        }"#,
    );

    proj.write_str(
        "scripts/walk.luau",
        r#"--!strict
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
"#,
    );

    // Write all 5 real binary assets into the project workspace
    proj.write_bytes("characters/knight.glb", &build_rigged_knight_glb());
    proj.write_bytes("env/doorway_wall.glb", &build_doorway_wall_glb());
    proj.write_str(
        "env/doorway_wall.glb.import.json",
        r#"{ "collider_mode": "trimesh_static" }"#,
    );
    proj.write_bytes("sprites/hero_hd2d.aseprite", &build_hd2d_aseprite());
    proj.write_bytes(
        "textures/stone_albedo.png",
        &build_minimal_png_rgba(8, 8, [160, 160, 170, 255]),
    );
    proj.write_bytes(
        "textures/preview_tex.png",
        &build_minimal_png_rgba(8, 8, [220, 180, 60, 255]),
    );
    proj.write_bytes("audio/hit_sfx.wav", &build_minimal_wav_pcm16(48_000, 6_000));

    let base = SharedProjectBase::load_from_dir(proj.path()).expect("load project base");
    let pool = SessionPool::new(base);

    // 1. `tools/list` returns 17 tools including `argus.screenshot`, `asset.ingest`, `asset.manifest`, `asset.search`, `shader.put`.
    let DispatchOutcome::Response(list_resp) = dispatch_json_rpc_value(
        &pool,
        None,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }),
    ) else {
        panic!("expected tools/list response");
    };
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(
        tools.len(),
        20,
        "expected 20 MCP tools (12 base + argus.screenshot + argus.lighting_audit + 3 asset tools + shader.put + changeset.propose + workspace.commit_changeset), got {}",
        tools.len()
    );
    let tool_names: BTreeSet<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    for expected in [
        "asset.ingest",
        "asset.manifest",
        "asset.search",
        "shader.put",
    ] {
        assert!(
            tool_names.contains(expected),
            "missing expected tool '{expected}' in tools/list"
        );
    }

    // 2. Concurrent non-blocking execution: fork an active `SimSession` and run `critic.play` on
    //    one thread while concurrently calling `asset.ingest` on another thread -> zero deadlock,
    //    zero corruption, active session unaffected!
    let (fork_err, fork_out) = rpc_call_tool(&pool, 2, "session.fork", json!({}));
    assert!(!fork_err, "session.fork failed: {fork_out}");
    let sid = fork_out["session_id"].as_str().unwrap().to_owned();

    let barrier = Arc::new(Barrier::new(2));
    let pool_play = Arc::clone(&pool);
    let sid_play = sid.clone();
    let b_play = Arc::clone(&barrier);
    let play_thread = thread::spawn(move || {
        b_play.wait();
        rpc_call_tool(
            &pool_play,
            10,
            "critic.play",
            json!({
                "session_id": sid_play,
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [1, 2],
                "max_ticks": 60,
                "invariants": [
                    {
                        "kind": "reach_entity_or_zone",
                        "id": "open_arena_walk",
                        "entity": "knight",
                        "target_zone": { "min": [-1.0, 0.0, 0.5], "max": [1.0, 2.0, 4.0] },
                        "before_tick": 60
                    }
                ]
            }),
        )
    });

    let pool_ing = Arc::clone(&pool);
    let b_ing = Arc::clone(&barrier);
    let ingest_thread = thread::spawn(move || {
        b_ing.wait();
        rpc_call_tool(
            &pool_ing,
            11,
            "asset.ingest",
            json!({
                "paths": [
                    "characters/knight.glb",
                    "env/doorway_wall.glb",
                    "sprites/hero_hd2d.aseprite",
                    "textures/stone_albedo.png",
                    "audio/hit_sfx.wav"
                ]
            }),
        )
    });

    let (play_err, play_out) = play_thread.join().expect("play thread joined cleanly");
    let (ing_err, ing_out) = ingest_thread.join().expect("ingest thread joined cleanly");
    assert!(!play_err, "concurrent critic.play failed: {play_out}");
    assert_eq!(play_out["passed"], true);
    assert!(!ing_err, "concurrent asset.ingest failed: {ing_out}");
    assert_eq!(ing_out["ingested"].as_array().unwrap().len(), 5);

    // 3. `asset.manifest` returns `< 250`-token Draft 2020-12 valid JSON for every ingested asset!
    let ingested_paths = [
        "characters/knight.glb",
        "env/doorway_wall.glb",
        "sprites/hero_hd2d.aseprite",
        "textures/stone_albedo.png",
        "audio/hit_sfx.wav",
    ];
    for (idx, path) in ingested_paths.iter().enumerate() {
        let (m_err, manifest_val) = rpc_call_tool(
            &pool,
            20 + idx as u64,
            "asset.manifest",
            json!({ "handle_or_path": path }),
        );
        assert!(!m_err, "asset.manifest failed for {path}: {manifest_val}");
        validate_manifest_json(&manifest_val)
            .unwrap_or_else(|e| panic!("manifest for {path} failed Draft 2020-12 schema: {e}"));
        let tokens = estimate_json_tokens(&serde_json::to_string(&manifest_val).unwrap());
        assert!(
            tokens < MANIFEST_TARGET_MAX_TOKENS,
            "manifest for {path} exceeded 250 tokens: {tokens}"
        );
    }

    // 4. `asset.search` filters cleanly by `kind`, `tag`, and `query`.
    let (s1_err, s1) = rpc_call_tool(
        &pool,
        30,
        "asset.search",
        json!({ "kind": "mesh_rigged", "query": "RightHand" }),
    );
    assert!(!s1_err);
    assert_eq!(s1["total"], 1);
    assert_eq!(s1["results"][0]["asset_id"], "characters/knight.glb");

    let (s2_err, s2) = rpc_call_tool(
        &pool,
        31,
        "asset.search",
        json!({ "kind": "sprite_atlas", "tag": "attack" }),
    );
    assert!(!s2_err);
    assert_eq!(s2["total"], 1);
    assert_eq!(s2["results"][0]["asset_id"], "sprites/hero_hd2d.aseprite");

    let (s3_err, s3) = rpc_call_tool(&pool, 32, "asset.search", json!({ "kind": "audio" }));
    assert!(!s3_err);
    assert_eq!(s3["total"], 1);
    assert_eq!(s3["results"][0]["asset_id"], "audio/hit_sfx.wav");

    // 5. `scene.patch` (`update_assets`) binds a bogus bone -> `critic.check` fails with
    //    `ERR_BONE_NOT_FOUND`; patch fixes to `mixamorig:RightHand` + attaches `trimesh_static`
    //    doorway wall -> `critic.check` passes AND `critic.play` traverses the open doorway!
    let (p1_err, p1_out) = rpc_call_tool(
        &pool,
        40,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [
                {
                    "op": "update_assets",
                    "entity": "knight",
                    "assets": {
                        "mesh": "characters/knight.glb",
                        "bone_socket": "mixamorig:BogusBone",
                        "anim_clip": "slash_01"
                    }
                }
            ]
        }),
    );
    assert!(!p1_err, "scene.patch bogus bone failed: {p1_out}");

    let (c1_err, c1_out) = rpc_call_tool(&pool, 41, "critic.check", json!({ "session_id": sid }));
    assert!(!c1_err);
    assert_eq!(c1_out["ok"], false);
    let bad_codes: Vec<&str> = c1_out["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["code"].as_str().unwrap())
        .collect();
    assert!(
        bad_codes.contains(&"ERR_BONE_NOT_FOUND"),
        "expected ERR_BONE_NOT_FOUND, got: {bad_codes:?}"
    );

    // Fix bone to `mixamorig:RightHand` and bind `env/doorway_wall.glb` with `use_mesh_collider: true`
    let (p2_err, p2_out) = rpc_call_tool(
        &pool,
        42,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [
                {
                    "op": "update_assets",
                    "entity": "knight",
                    "assets": {
                        "bone_socket": "mixamorig:RightHand",
                        "sound": "audio/hit_sfx.wav"
                    }
                },
                {
                    "op": "update_assets",
                    "entity": "doorway",
                    "assets": {
                        "mesh": "env/doorway_wall.glb",
                        "use_mesh_collider": true
                    }
                }
            ]
        }),
    );
    assert!(!p2_err, "scene.patch fix failed: {p2_out}");

    let (c2_err, c2_out) = rpc_call_tool(&pool, 43, "critic.check", json!({ "session_id": sid }));
    assert!(!c2_err);
    assert_eq!(
        c2_out["ok"], true,
        "expected clean critic.check after fixing bone: {c2_out}"
    );

    let (p_door_err, p_door_out) = rpc_call_tool(
        &pool,
        44,
        "critic.play",
        json!({
            "session_id": sid,
            "scenario": { "kind": "timeline", "entries": [] },
            "seeds": [42],
            "max_ticks": 120,
            "invariants": [
                {
                    "kind": "reach_entity_or_zone",
                    "id": "traverse_trimesh_doorway",
                    "entity": "knight",
                    "target_zone": { "min": [-0.8, 0.0, 1.5], "max": [0.8, 2.0, 4.0] },
                    "before_tick": 120
                }
            ]
        }),
    );
    assert!(!p_door_err, "doorway critic.play failed: {p_door_out}");
    assert_eq!(
        p_door_out["passed"], true,
        "knight must traverse ingested trimesh_static doorway: {p_door_out}"
    );

    // 6. `asset.ingest` with `fast_preview: true` -> wait background upgrade -> subsequent
    //    `asset.manifest` shows `cook_quality == "final"` with bumped `catalog_rev`!
    let (fp_err, fp_out) = rpc_call_tool(
        &pool,
        50,
        "asset.ingest",
        json!({
            "paths": ["textures/preview_tex.png"],
            "options": { "fast_preview": true }
        }),
    );
    assert!(!fp_err, "fast_preview asset.ingest failed: {fp_out}");
    assert_eq!(fp_out["ingested"][0]["cook_quality"], "preview");
    assert_eq!(fp_out["ingested"][0]["background_upgrade_scheduled"], true);
    let rev_before = fp_out["catalog_rev"].as_u64().unwrap();

    pool.asset_store().wait_background_jobs();

    let rev_after = pool.asset_store().catalog_rev();
    assert!(
        rev_after > rev_before,
        "background fast_preview upgrade must bump catalog_rev ({rev_before} -> {rev_after})"
    );
    let (up_err, up_manifest) = rpc_call_tool(
        &pool,
        51,
        "asset.manifest",
        json!({ "handle_or_path": "textures/preview_tex.png" }),
    );
    assert!(!up_err);
    assert_eq!(up_manifest["cook_quality"], "final");
}
