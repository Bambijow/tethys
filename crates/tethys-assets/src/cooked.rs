//! Versioned, bounds-checked, deterministic little-endian cooked binary codecs (`.tmesh`, `.tskel`,
//! `.tanim`, `.tcol`, `.tatlas`, `.tflipbook`, `.taudio`, `.tsdf`), scale/winding-aware
//! [`CookedCollider::to_rapier_shared_shape`], and [`Ktx2HeaderSummary`] validation.
//!
//! All types in this module are available in standalone runtime builds (`--no-default-features`).

use std::io::Read as _;
use std::path::{Path, PathBuf};

use bincode as _;
use bytemuck as _;
use glam::Vec3;
use rapier3d::geometry::SharedShape;
use rapier3d::math::Isometry;
use rapier3d::na::Point3;
use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;

use crate::cache::atomic_write_bytes;
use crate::error::{AssetError, AssetResult};
use crate::options::validate_symbol_identifier;

/// 4-byte binary magic for [`CookedMesh`] (`*.tmesh`).
pub const TMESH_MAGIC: [u8; 4] = *b"TMSH";
/// 4-byte binary magic for [`CookedSkeleton`] (`*.tskel`).
pub const TSKEL_MAGIC: [u8; 4] = *b"TSKL";
/// 4-byte binary magic for [`CookedAnimSet`] (`*.tanim`).
pub const TANIM_MAGIC: [u8; 4] = *b"TANM";
/// 4-byte binary magic for [`CookedCollider`] (`*.tcol`).
pub const TCOL_MAGIC: [u8; 4] = *b"TCOL";
/// 4-byte binary magic for [`CookedAtlas`] (`*.tatlas`).
pub const TATLAS_MAGIC: [u8; 4] = *b"TATL";
/// 4-byte binary magic for [`CookedFlipbook`] (`*.tflipbook`).
pub const TFLIPBOOK_MAGIC: [u8; 4] = *b"TFLB";
/// 4-byte binary magic for [`CookedAudio`] (`*.taudio`).
pub const TAUDIO_MAGIC: [u8; 4] = *b"TAUD";
/// 4-byte binary magic for [`CookedMeshSdf`] (`*.tsdf`).
pub const TSDF_MAGIC: [u8; 4] = *b"TSDF";

/// Minimum adaptive per-axis resolution (`8`) targeted by local mesh SDF baking.
pub const MIN_SDF_AXIS_DIM: u32 = 8;
/// Maximum per-axis resolution (`32`) permitted for [`CookedMeshSdf`].
pub const MAX_SDF_AXIS_DIM: u32 = 32;
/// Hard upper bound (`32_768` = `32^3`) on total voxels in a [`CookedMeshSdf`].
pub const MAX_SDF_VOXELS: usize = 32_768;

/// Cooked binary container format version (`1`).
pub const COOKED_FORMAT_VERSION: u32 = 1;

/// Fixed 16-byte cooked container header size (`magic[4] + version_u32 + payload_len_u64`).
pub const COOKED_HEADER_BYTES: usize = 16;

/// Hard upper bound (`128 MiB`) on cooked binary payload size to reject OOM header bombs.
pub const MAX_COOKED_BYTES: usize = 128 * 1024 * 1024;

/// Maximum LOD count per [`CookedMesh`] (`LOD0..=LOD3`).
pub const MAX_MESH_LODS: usize = 4;

/// Hard upper bound (`256`) on convex hulls decoded in a [`CookedColliderShape::CompoundVhacd`].
pub const MAX_HULLS: usize = 256;

/// Hard upper bound (`65_536`) on string items decoded by `read_vec_str` in cooked binaries.
pub const MAX_STR_VEC_ITEMS: usize = 65_536;

/// Canonical output sample rate (`48_000 Hz`) for [`CookedAudio`].
pub const CANONICAL_AUDIO_SAMPLE_RATE: u32 = 48_000;

/// Hard upper bound (`16M` interleaved `i16` samples = `32 MiB` PCM16, ~174 s stereo at 48 kHz)
/// on runtime preload decoding via [`CookedAudio::decode_pcm_i16`].
///
/// Realistic SFX and moderate clips decode cleanly within this cap, while corrupted headers or
/// huge music tracks fail deterministically with [`crate::error::AssetErrorCode::ErrAssetMemoryLimit`]
/// instead of triggering OOM.
pub const MAX_RUNTIME_DECODED_AUDIO_SAMPLES: usize = 16 * 1024 * 1024;

/// Hard upper bound (`8M` frames per channel, -> max `64 MiB` stereo `[f32; 2]` buffer) on
/// runtime preload decoding via [`CookedAudio::decode_pcm_i16`] and
/// [`CookedAudio::decode_stereo_f32`].
pub const MAX_RUNTIME_DECODED_AUDIO_FRAMES: u64 = 8 * 1024 * 1024;

/// Hard upper bound (`64 MiB`) on the output stereo `[f32; 2]` buffer produced by
/// [`CookedAudio::decode_stereo_f32`].
pub const MAX_RUNTIME_DECODED_STEREO_BYTES: usize = 64 * 1024 * 1024;

/// Minimum absolute scale magnitude (`1e-6`) allowed per axis on [`CookedCollider`].
pub const MIN_COLLIDER_AXIS_SCALE: f32 = 1e-6;

/// Maximum allowed axis-to-axis absolute scale difference (`1e-4`) for uniform-only shapes
/// (`Sphere` and `CapsuleY`).
pub const UNIFORM_COLLIDER_SCALE_TOLERANCE: f32 = 1e-4;

/// Official 12-byte Khronos KTX 2.0 file identifier (`\xABKTX 20\xBB\r\n\x1A\n`).
pub const KTX2_IDENTIFIER: [u8; 12] = *b"\xABKTX 20\xBB\r\n\x1A\n";
/// KTX2 `supercompressionScheme = 0` (uncompressed fast preview).
pub const KTX2_SUPERCOMPRESSION_NONE: u32 = 0;
/// KTX2 `supercompressionScheme = 1` (BasisLZ / ETC1S).
pub const KTX2_SUPERCOMPRESSION_BASIS_LZ: u32 = 1;
/// KTX2 `supercompressionScheme = 2` (Zstandard final cook).
pub const KTX2_SUPERCOMPRESSION_ZSTD: u32 = 2;

// =============================================================================
// 1. CookedMesh (`.tmesh`, `b"TMSH"`)
// =============================================================================

/// Single normalized 3D vertex inside a [`CookedMeshLod`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedVertex {
    /// Metric Y-up position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// MikkTSpace tangent `[tx, ty, tz, sign_w]`.
    pub tangent: [f32; 4],
    /// Primary texture coordinates `[u, v]`.
    pub uv0: [f32; 2],
    /// Optional 4-joint skinning indices (must match `weights.is_some()`).
    pub joints: Option<[u16; 4]>,
    /// Optional normalized 4-joint skinning weights (must match `joints.is_some()`).
    pub weights: Option<[f32; 4]>,
}

/// Submesh material range inside a [`CookedMeshLod`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookedSubmesh {
    /// Material slot identifier.
    pub material: String,
    /// Starting index offset into [`CookedMeshLod::indices`] (multiple of 3).
    pub first_index: u32,
    /// Number of indices in this submesh (multiple of 3).
    pub index_count: u32,
}

/// Single level-of-detail geometry buffer (`level` in `0..=3`) inside [`CookedMesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedMeshLod {
    /// LOD index (`0..=3`).
    pub level: u8,
    /// Interleaved vertices for this LOD.
    pub vertices: Vec<CookedVertex>,
    /// Triangle index buffer (`len % 3 == 0`).
    pub indices: Vec<u32>,
    /// Submesh material draw ranges partitioning `indices`.
    pub submeshes: Vec<CookedSubmesh>,
}

impl CookedMeshLod {
    /// Returns the number of triangles (`indices.len() / 3`) in this LOD.
    #[inline]
    pub fn triangle_count(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }
}

/// Cooked, vertex-cache-optimized 3D mesh artifact (`*.tmesh`, magic `b"TMSH"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedMesh {
    /// Ordered LOD levels (`0..=3`, non-empty, strictly ascending `level`).
    pub lods: Vec<CookedMeshLod>,
    /// Canonical list of material slot names referenced by submeshes.
    pub materials: Vec<String>,
    /// Local-space AABB minimum corner `[x, y, z]` in meters.
    pub bounds_min: [f32; 3],
    /// Local-space AABB maximum corner `[x, y, z]` in meters.
    pub bounds_max: [f32; 3],
}

impl CookedMesh {
    /// Validates LOD indices, submesh ranges, skinning parity, bounds, and float finiteness.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tmesh";
        if self.lods.is_empty() || self.lods.len() > MAX_MESH_LODS {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "CookedMesh must have 1..={MAX_MESH_LODS} LODs, got {}",
                    self.lods.len()
                ),
            ));
        }
        check_finite_arr(&self.bounds_min, ART, "bounds_min")?;
        check_finite_arr(&self.bounds_max, ART, "bounds_max")?;
        for axis in 0..3 {
            if self.bounds_min[axis] > self.bounds_max[axis] {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    "bounds_min exceeds bounds_max",
                ));
            }
        }
        for mat in &self.materials {
            validate_symbol_identifier(mat)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
        }
        let mut prev_level: Option<u8> = None;
        for lod in &self.lods {
            if lod.level > 3 {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!("LOD level {} exceeds maximum 3", lod.level),
                ));
            }
            if let Some(prev) = prev_level
                && lod.level <= prev
            {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    "LOD levels must be strictly ascending",
                ));
            }
            prev_level = Some(lod.level);

            if lod.indices.len() % 3 != 0 {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    "LOD indices length must be a multiple of 3",
                ));
            }
            let vcount = lod.vertices.len();
            for v in &lod.vertices {
                check_finite_arr(&v.pos, ART, "vertex.pos")?;
                check_finite_arr(&v.normal, ART, "vertex.normal")?;
                check_finite_arr(&v.tangent, ART, "vertex.tangent")?;
                check_finite_arr(&v.uv0, ART, "vertex.uv0")?;
                if v.joints.is_some() != v.weights.is_some() {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        "vertex joints and weights must be both present or both absent",
                    ));
                }
                if let Some(w) = &v.weights {
                    check_finite_arr(w, ART, "vertex.weights")?;
                }
            }
            for &idx in &lod.indices {
                if (idx as usize) >= vcount {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        format!("triangle index {idx} out of bounds for {vcount} vertices"),
                    ));
                }
            }
            for sub in &lod.submeshes {
                validate_symbol_identifier(&sub.material)
                    .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
                if sub.first_index % 3 != 0 || sub.index_count % 3 != 0 {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        "submesh first_index and index_count must be multiples of 3",
                    ));
                }
                let end = (sub.first_index as usize).saturating_add(sub.index_count as usize);
                if end > lod.indices.len() {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        "submesh range exceeds LOD index buffer",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Encodes this mesh into deterministic little-endian `.tmesh` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tmesh");
        w.write_vec_str(&self.materials)?;
        w.write_f32_arr(&self.bounds_min)?;
        w.write_f32_arr(&self.bounds_max)?;
        w.write_u32(self.lods.len() as u32);
        for lod in &self.lods {
            w.write_u8(lod.level);
            let skinned = lod.vertices.first().is_some_and(|v| v.joints.is_some());
            if lod.vertices.iter().any(|v| v.joints.is_some() != skinned) {
                return Err(AssetError::corrupt_cooked(
                    ".tmesh",
                    "all vertices in a LOD must uniformly carry or omit skinning attributes",
                ));
            }
            w.write_bool(skinned);
            w.write_u32(lod.vertices.len() as u32);
            for v in &lod.vertices {
                w.write_f32_arr(&v.pos)?;
                w.write_f32_arr(&v.normal)?;
                w.write_f32_arr(&v.tangent)?;
                w.write_f32_arr(&v.uv0)?;
                if skinned {
                    let joints = v.joints.expect("checked uniform skinning");
                    let weights = v.weights.expect("checked uniform skinning");
                    for j in joints {
                        w.write_u16(j);
                    }
                    w.write_f32_arr(&weights)?;
                }
            }
            w.write_u32(lod.indices.len() as u32);
            for &idx in &lod.indices {
                w.write_u32(idx);
            }
            w.write_u32(lod.submeshes.len() as u32);
            for sub in &lod.submeshes {
                w.write_str(&sub.material)?;
                w.write_u32(sub.first_index);
                w.write_u32(sub.index_count);
            }
        }
        w.finish(TMESH_MAGIC)
    }

    /// Decodes a [`CookedMesh`] from `.tmesh` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TMESH_MAGIC, ".tmesh")?;
        let materials = r.read_vec_str()?;
        let bounds_min = r.read_f32_arr::<3>()?;
        let bounds_max = r.read_f32_arr::<3>()?;
        let lod_count = r.read_len(20)?;
        if lod_count == 0 || lod_count > MAX_MESH_LODS {
            return Err(AssetError::corrupt_cooked(
                ".tmesh",
                format!("invalid LOD count {lod_count}"),
            ));
        }
        let mut lods = Vec::with_capacity(lod_count);
        for _ in 0..lod_count {
            let level = r.read_u8()?;
            let skinned = r.read_bool()?;
            let min_v_bytes = if skinned { 48 + 8 + 16 } else { 48 };
            let vcount = r.read_len(min_v_bytes)?;
            let mut vertices = Vec::with_capacity(vcount);
            for _ in 0..vcount {
                let pos = r.read_f32_arr::<3>()?;
                let normal = r.read_f32_arr::<3>()?;
                let tangent = r.read_f32_arr::<4>()?;
                let uv0 = r.read_f32_arr::<2>()?;
                let (joints, weights) = if skinned {
                    let j = [r.read_u16()?, r.read_u16()?, r.read_u16()?, r.read_u16()?];
                    let w = r.read_f32_arr::<4>()?;
                    (Some(j), Some(w))
                } else {
                    (None, None)
                };
                vertices.push(CookedVertex {
                    pos,
                    normal,
                    tangent,
                    uv0,
                    joints,
                    weights,
                });
            }
            let icount = r.read_len(4)?;
            let mut indices = Vec::with_capacity(icount);
            for _ in 0..icount {
                indices.push(r.read_u32()?);
            }
            let scount = r.read_len(13)?;
            let mut submeshes = Vec::with_capacity(scount);
            for _ in 0..scount {
                let material = r.read_str()?;
                let first_index = r.read_u32()?;
                let index_count = r.read_u32()?;
                submeshes.push(CookedSubmesh {
                    material,
                    first_index,
                    index_count,
                });
            }
            lods.push(CookedMeshLod {
                level,
                vertices,
                indices,
                submeshes,
            });
        }
        r.ensure_exhausted()?;
        let mesh = Self {
            lods,
            materials,
            bounds_min,
            bounds_max,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Atomically writes this cooked mesh to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        let bytes = self.encode_bytes()?;
        atomic_write_bytes(path, &bytes)
    }

    /// Reads and decodes a [`CookedMesh`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        let bytes = read_cooked_file_bounded(path, ".tmesh")?;
        Self::decode_bytes(&bytes)
    }
}

// =============================================================================
// 2. CookedSkeleton (`.tskel`, `b"TSKL"`)
// =============================================================================

/// Single skeletal joint record inside [`CookedSkeleton`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedJoint {
    /// Joint / bone name (e.g. `"mixamorig:RightHand"`).
    pub name: String,
    /// Optional parent joint index (`< self_index` in topologically ordered skeletons, or `< joints.len()`).
    pub parent: Option<u32>,
    /// Column-major 4x4 inverse bind matrix.
    pub inverse_bind_matrix: [f32; 16],
    /// Whether this joint is flagged as an attachment socket (`sim_socket` / socket node).
    pub is_socket: bool,
}

/// Cooked skeletal rig artifact (`*.tskel`, magic `b"TSKL"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedSkeleton {
    /// Ordered joints in the skeleton.
    pub joints: Vec<CookedJoint>,
    /// Named socket identifiers.
    pub sockets: Vec<String>,
    /// Compact hierarchy representation (`"root>hips>(...)"`).
    pub hierarchy_compact: String,
}

impl CookedSkeleton {
    /// Validates joint names, parent indices, inverse bind matrices, and sockets.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tskel";
        if self.joints.is_empty() {
            return Err(AssetError::corrupt_cooked(
                ART,
                "CookedSkeleton must contain at least 1 joint",
            ));
        }
        let jcount = self.joints.len() as u32;
        for (idx, j) in self.joints.iter().enumerate() {
            validate_symbol_identifier(&j.name)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
            if let Some(p) = j.parent {
                if p >= jcount || p == idx as u32 {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        format!("invalid parent joint index {p} for joint {idx}"),
                    ));
                }
            }
            check_finite_arr(&j.inverse_bind_matrix, ART, "inverse_bind_matrix")?;
        }
        for s in &self.sockets {
            validate_symbol_identifier(s)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
        }
        if self.hierarchy_compact.is_empty() {
            return Err(AssetError::corrupt_cooked(
                ART,
                "hierarchy_compact must not be empty",
            ));
        }
        Ok(())
    }

    /// Encodes this skeleton into deterministic little-endian `.tskel` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tskel");
        w.write_u32(self.joints.len() as u32);
        for j in &self.joints {
            w.write_str(&j.name)?;
            w.write_opt_u32(j.parent);
            w.write_f32_arr(&j.inverse_bind_matrix)?;
            w.write_bool(j.is_socket);
        }
        w.write_vec_str(&self.sockets)?;
        w.write_str(&self.hierarchy_compact)?;
        w.finish(TSKEL_MAGIC)
    }

    /// Decodes a [`CookedSkeleton`] from `.tskel` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TSKEL_MAGIC, ".tskel")?;
        let jcount = r.read_len(4 + 1 + 1 + 64 + 1)?;
        let mut joints = Vec::with_capacity(jcount);
        for _ in 0..jcount {
            let name = r.read_str()?;
            let parent = r.read_opt_u32()?;
            let inverse_bind_matrix = r.read_f32_arr::<16>()?;
            let is_socket = r.read_bool()?;
            joints.push(CookedJoint {
                name,
                parent,
                inverse_bind_matrix,
                is_socket,
            });
        }
        let sockets = r.read_vec_str()?;
        let hierarchy_compact = r.read_str()?;
        r.ensure_exhausted()?;
        let skel = Self {
            joints,
            sockets,
            hierarchy_compact,
        };
        skel.validate()?;
        Ok(skel)
    }

    /// Atomically writes this cooked skeleton to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedSkeleton`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".tskel")?)
    }
}

// =============================================================================
// 3. CookedAnimSet (`.tanim`, `b"TANM"`)
// =============================================================================

/// Tick-accurate event marker inside a [`CookedAnimClip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimMarker {
    /// Semantic marker identifier (e.g. `"hitbox_open"`).
    pub name: String,
    /// 0-based 60 Hz simulation tick within the clip.
    pub tick: u32,
}

/// Animated transform property targeted by an [`AnimChannelTrack`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimTargetProperty {
    /// 3D local translation `[x, y, z]`.
    Translation,
    /// Unit quaternion rotation `[x, y, z, w]`.
    Rotation,
    /// 3D local scale `[sx, sy, sz]`.
    Scale,
}

impl AnimTargetProperty {
    const fn to_tag(self) -> u8 {
        match self {
            Self::Translation => 0,
            Self::Rotation => 1,
            Self::Scale => 2,
        }
    }

    fn from_tag(tag: u8) -> AssetResult<Self> {
        match tag {
            0 => Ok(Self::Translation),
            1 => Ok(Self::Rotation),
            2 => Ok(Self::Scale),
            other => Err(AssetError::corrupt_cooked(
                ".tanim",
                format!("unknown AnimTargetProperty tag {other}"),
            )),
        }
    }

    const fn components_per_value(self) -> usize {
        match self {
            Self::Translation | Self::Scale => 3,
            Self::Rotation => 4,
        }
    }
}

/// Keyframe interpolation mode for an [`AnimChannelTrack`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimInterpolation {
    /// Linear / slerp interpolation.
    Linear,
    /// Constant step hold.
    Step,
    /// glTF cubic spline (`in_tangent`, `value`, `out_tangent` triplets).
    CubicSpline,
}

impl AnimInterpolation {
    const fn to_tag(self) -> u8 {
        match self {
            Self::Linear => 0,
            Self::Step => 1,
            Self::CubicSpline => 2,
        }
    }

    fn from_tag(tag: u8) -> AssetResult<Self> {
        match tag {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Step),
            2 => Ok(Self::CubicSpline),
            other => Err(AssetError::corrupt_cooked(
                ".tanim",
                format!("unknown AnimInterpolation tag {other}"),
            )),
        }
    }

    const fn values_per_keyframe_multiplier(self) -> usize {
        match self {
            Self::Linear | Self::Step => 1,
            Self::CubicSpline => 3,
        }
    }
}

/// Compact keyframe channel track inside a [`CookedAnimClip`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimChannelTrack {
    /// Target joint index in [`CookedSkeleton::joints`].
    pub joint_index: u32,
    /// Targeted TRS property.
    pub property: AnimTargetProperty,
    /// Keyframe interpolation mode.
    pub interpolation: AnimInterpolation,
    /// Monotonically non-decreasing keyframe timestamps in seconds.
    pub times_s: Vec<f32>,
    /// Flattened keyframe scalar components (`times_s.len() * components * multiplier`).
    pub values: Vec<f32>,
}

/// Single cooked animation clip inside [`CookedAnimSet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedAnimClip {
    /// Clip name (e.g. `"idle"`, `"Armature|Slash"`).
    pub name: String,
    /// Total clip duration in seconds (`>= 0.0`).
    pub duration_s: f32,
    /// Duration quantized to 60 Hz fixed ticks.
    pub ticks_60hz: u32,
    /// Whether playback loops by default.
    pub looping: bool,
    /// Frame markers attached to this clip.
    pub markers: Vec<AnimMarker>,
    /// Animated joint channel tracks.
    pub channels: Vec<AnimChannelTrack>,
}

/// Cooked animation clip collection (`*.tanim`, magic `b"TANM"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedAnimSet {
    /// Ordered animation clips.
    pub clips: Vec<CookedAnimClip>,
}

impl CookedAnimSet {
    /// Validates clip identifiers, durations, marker names, and channel track buffer lengths.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tanim";
        for clip in &self.clips {
            validate_symbol_identifier(&clip.name)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
            if !clip.duration_s.is_finite() || clip.duration_s < 0.0 {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    "clip duration_s must be finite and >= 0",
                ));
            }
            for m in &clip.markers {
                validate_symbol_identifier(&m.name)
                    .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
            }
            for ch in &clip.channels {
                check_finite_slice(&ch.times_s, ART, "channel.times_s")?;
                check_finite_slice(&ch.values, ART, "channel.values")?;
                let stride = ch.property.components_per_value()
                    * ch.interpolation.values_per_keyframe_multiplier();
                let expected_vals = ch.times_s.len().checked_mul(stride).ok_or_else(|| {
                    AssetError::corrupt_cooked(ART, "channel value count overflow")
                })?;
                if ch.values.len() != expected_vals {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        format!(
                            "channel values length ({}) does not match keyframes * stride ({expected_vals})",
                            ch.values.len()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Encodes this animation set into deterministic little-endian `.tanim` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tanim");
        w.write_u32(self.clips.len() as u32);
        for clip in &self.clips {
            w.write_str(&clip.name)?;
            w.write_f32(clip.duration_s)?;
            w.write_u32(clip.ticks_60hz);
            w.write_bool(clip.looping);
            w.write_u32(clip.markers.len() as u32);
            for m in &clip.markers {
                w.write_str(&m.name)?;
                w.write_u32(m.tick);
            }
            w.write_u32(clip.channels.len() as u32);
            for ch in &clip.channels {
                w.write_u32(ch.joint_index);
                w.write_u8(ch.property.to_tag());
                w.write_u8(ch.interpolation.to_tag());
                w.write_f32_slice(&ch.times_s)?;
                w.write_f32_slice(&ch.values)?;
            }
        }
        w.finish(TANIM_MAGIC)
    }

    /// Decodes a [`CookedAnimSet`] from `.tanim` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TANIM_MAGIC, ".tanim")?;
        let ccount = r.read_len(22)?;
        let mut clips = Vec::with_capacity(ccount);
        for _ in 0..ccount {
            let name = r.read_str()?;
            let duration_s = r.read_f32()?;
            let ticks_60hz = r.read_u32()?;
            let looping = r.read_bool()?;
            let mcount = r.read_len(9)?;
            let mut markers = Vec::with_capacity(mcount);
            for _ in 0..mcount {
                let mname = r.read_str()?;
                let tick = r.read_u32()?;
                markers.push(AnimMarker { name: mname, tick });
            }
            let ch_count = r.read_len(14)?;
            let mut channels = Vec::with_capacity(ch_count);
            for _ in 0..ch_count {
                let joint_index = r.read_u32()?;
                let property = AnimTargetProperty::from_tag(r.read_u8()?)?;
                let interpolation = AnimInterpolation::from_tag(r.read_u8()?)?;
                let times_s = r.read_f32_vec()?;
                let values = r.read_f32_vec()?;
                channels.push(AnimChannelTrack {
                    joint_index,
                    property,
                    interpolation,
                    times_s,
                    values,
                });
            }
            clips.push(CookedAnimClip {
                name,
                duration_s,
                ticks_60hz,
                looping,
                markers,
                channels,
            });
        }
        r.ensure_exhausted()?;
        let set = Self { clips };
        set.validate()?;
        Ok(set)
    }

    /// Atomically writes this cooked animation set to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedAnimSet`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".tanim")?)
    }
}

// =============================================================================
// 4. CookedCollider (`.tcol`, `b"TCOL"`) & Scale/Winding-Aware Rapier Hydration
// =============================================================================

/// Analytical primitive shape fitted during `ColliderMode::PrimitiveFit`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PrimitiveColliderShape {
    /// Axis-aligned cuboid with `half_extents` (`> 0`) and local `center`.
    Box {
        /// Half-extents `[hx, hy, hz]` in meters.
        half_extents: [f32; 3],
        /// Local center offset `[cx, cy, cz]` in meters.
        center: [f32; 3],
    },
    /// Sphere with `radius` (`> 0`) and local `center` (requires uniform world scale).
    Sphere {
        /// Sphere radius in meters.
        radius: f32,
        /// Local center offset `[cx, cy, cz]` in meters.
        center: [f32; 3],
    },
    /// Y-axis-aligned capsule with `radius` (`> 0`), cylinder `half_height` (`>= 0`), and local
    /// `center` (requires uniform world scale).
    CapsuleY {
        /// Hemisphere/cylinder radius in meters.
        radius: f32,
        /// Half-height of the cylindrical segment in meters.
        half_height: f32,
        /// Local center offset `[cx, cy, cz]` in meters.
        center: [f32; 3],
    },
}

/// Cooked physics geometry representation (`RFC-005 §3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CookedColliderShape {
    /// Visual-only asset with no physics collision geometry.
    None,
    /// Exact static triangle mesh preserving doorways, stairs, and concave rooms.
    TriMeshStatic {
        /// Local-space vertices `[x, y, z]`.
        vertices: Vec<[f32; 3]>,
        /// Counter-clockwise outward-facing triangle indices `[i0, i1, i2]`.
        indices: Vec<[u32; 3]>,
    },
    /// Single convex polyhedron point cloud.
    ConvexHull {
        /// Local-space hull vertices `[x, y, z]`.
        points: Vec<[f32; 3]>,
    },
    /// Compound V-HACD convex decomposition with volumetric error telemetry.
    CompoundVhacd {
        /// Convex hull point sets (`1..=64`).
        hulls: Vec<Vec<[f32; 3]>>,
        /// Relative volumetric approximation error (`>= 0.0`).
        volumetric_error_ratio: f32,
    },
    /// Fitted analytical primitive (`Box`, `Sphere`, or `CapsuleY`).
    PrimitiveFit(PrimitiveColliderShape),
}

/// Cooked collider artifact (`*.tcol`, magic `b"TCOL"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedCollider {
    /// Cooked unscaled local-space collider shape.
    pub shape: CookedColliderShape,
}

impl CookedCollider {
    /// Validates internal vertex/index/dimension invariants on this cooked collider.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tcol";
        match &self.shape {
            CookedColliderShape::None => Ok(()),
            CookedColliderShape::TriMeshStatic { vertices, indices } => {
                if vertices.is_empty() || indices.is_empty() {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        "TriMeshStatic must have non-empty vertices and indices",
                    ));
                }
                for v in vertices {
                    check_finite_arr(v, ART, "trimesh.vertex")?;
                }
                let vlen = vertices.len() as u32;
                for tri in indices {
                    if tri[0] >= vlen || tri[1] >= vlen || tri[2] >= vlen {
                        return Err(AssetError::corrupt_cooked(
                            ART,
                            "TriMeshStatic triangle index out of bounds",
                        ));
                    }
                }
                Ok(())
            }
            CookedColliderShape::ConvexHull { points } => {
                if points.len() < 4 {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        "ConvexHull requires at least 4 points",
                    ));
                }
                for p in points {
                    check_finite_arr(p, ART, "convex_hull.point")?;
                }
                Ok(())
            }
            CookedColliderShape::CompoundVhacd {
                hulls,
                volumetric_error_ratio,
            } => {
                if hulls.is_empty() || hulls.len() > MAX_HULLS {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        format!(
                            "CompoundVhacd must contain 1..={MAX_HULLS} hulls, got {}",
                            hulls.len()
                        ),
                    ));
                }
                if !volumetric_error_ratio.is_finite() || *volumetric_error_ratio < 0.0 {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        "volumetric_error_ratio must be finite and >= 0",
                    ));
                }
                for hull in hulls {
                    if hull.len() < 4 {
                        return Err(AssetError::corrupt_cooked(
                            ART,
                            "each V-HACD hull requires at least 4 points",
                        ));
                    }
                    for p in hull {
                        check_finite_arr(p, ART, "vhacd.point")?;
                    }
                }
                Ok(())
            }
            CookedColliderShape::PrimitiveFit(prim) => match prim {
                PrimitiveColliderShape::Box {
                    half_extents,
                    center,
                } => {
                    check_finite_arr(half_extents, ART, "box.half_extents")?;
                    check_finite_arr(center, ART, "box.center")?;
                    if half_extents.iter().any(|&e| e <= 0.0) {
                        return Err(AssetError::corrupt_cooked(
                            ART,
                            "Box half_extents must be strictly positive",
                        ));
                    }
                    Ok(())
                }
                PrimitiveColliderShape::Sphere { radius, center } => {
                    if !radius.is_finite() || *radius <= 0.0 {
                        return Err(AssetError::corrupt_cooked(
                            ART,
                            "Sphere radius must be finite and > 0",
                        ));
                    }
                    check_finite_arr(center, ART, "sphere.center")?;
                    Ok(())
                }
                PrimitiveColliderShape::CapsuleY {
                    radius,
                    half_height,
                    center,
                } => {
                    if !radius.is_finite() || *radius <= 0.0 {
                        return Err(AssetError::corrupt_cooked(
                            ART,
                            "CapsuleY radius must be finite and > 0",
                        ));
                    }
                    if !half_height.is_finite() || *half_height < 0.0 {
                        return Err(AssetError::corrupt_cooked(
                            ART,
                            "CapsuleY half_height must be finite and >= 0",
                        ));
                    }
                    check_finite_arr(center, ART, "capsule.center")?;
                    Ok(())
                }
            },
        }
    }

    /// Returns `true` if this collider shape (`Sphere` or `CapsuleY`) requires uniform absolute
    /// world scale across all three axes within [`UNIFORM_COLLIDER_SCALE_TOLERANCE`].
    #[inline]
    pub const fn requires_uniform_scale(&self) -> bool {
        matches!(
            self.shape,
            CookedColliderShape::PrimitiveFit(
                PrimitiveColliderShape::Sphere { .. } | PrimitiveColliderShape::CapsuleY { .. }
            )
        )
    }

    /// Pre-flight check verifying `world_scale` is finite, non-zero (`|s| >= 1e-6` on all axes),
    /// and compatible with this collider's shape (`Sphere` and `CapsuleY` require uniform absolute
    /// scale within `1e-4`).
    ///
    /// Exposed for static validation in `critic.check` without building a full Rapier BVH.
    pub fn check_scale_compatibility(&self, world_scale: Vec3) -> AssetResult<()> {
        if !world_scale.x.is_finite() || !world_scale.y.is_finite() || !world_scale.z.is_finite() {
            return Err(AssetError::invalid_scale(format!(
                "world_scale [{}, {}, {}] contains non-finite component(s)",
                world_scale.x, world_scale.y, world_scale.z
            )));
        }
        let ax = world_scale.x.abs();
        let ay = world_scale.y.abs();
        let az = world_scale.z.abs();
        if ax < MIN_COLLIDER_AXIS_SCALE
            || ay < MIN_COLLIDER_AXIS_SCALE
            || az < MIN_COLLIDER_AXIS_SCALE
        {
            return Err(AssetError::invalid_scale(format!(
                "world_scale [{}, {}, {}] has near-zero axis (< {MIN_COLLIDER_AXIS_SCALE})",
                world_scale.x, world_scale.y, world_scale.z
            )));
        }

        if self.requires_uniform_scale()
            && ((ax - ay).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE
                || (ax - az).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE
                || (ay - az).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE)
        {
            return Err(AssetError::invalid_scale(format!(
                "Sphere/CapsuleY collider requires uniform |world_scale| within {UNIFORM_COLLIDER_SCALE_TOLERANCE}, got [{}, {}, {}]",
                world_scale.x, world_scale.y, world_scale.z
            )));
        }

        Ok(())
    }

    /// Builds a scale-baked, winding-corrected Rapier 3D [`SharedShape`] for `world_scale`.
    ///
    /// # Rev 1 Guarantees
    /// - Rejects zero (`|s| < 1e-6`), non-finite, or shape-incompatible non-uniform scales with
    ///   `ERR_ASSET_INVALID_SCALE`.
    /// - Rejects [`CookedColliderShape::None`] (and degenerate hulls/meshes) with
    ///   `ERR_ASSET_INVALID_COLLIDER`.
    /// - Bakes `world_scale` directly into vertex/point positions and primitive extents/centers.
    /// - **Mirrored winding inversion**: whenever `world_scale.x * world_scale.y * world_scale.z < 0.0`
    ///   (an odd number of negative scale axes), inverts every `TriMeshStatic` triangle's index
    ///   winding `[i0, i1, i2] -> [i0, i2, i1]` so outward surface normals remain consistent!
    pub fn to_rapier_shared_shape(&self, world_scale: Vec3) -> AssetResult<SharedShape> {
        self.check_scale_compatibility(world_scale)?;

        match &self.shape {
            CookedColliderShape::None => Err(AssetError::invalid_collider(
                "CookedColliderShape::None has no physical collision shape",
            )),
            CookedColliderShape::TriMeshStatic { vertices, indices } => {
                if vertices.is_empty() || indices.is_empty() {
                    return Err(AssetError::invalid_collider(
                        "TriMeshStatic has empty vertices or indices",
                    ));
                }
                let scaled_verts = scale_points(vertices, world_scale)?;
                let vlen = scaled_verts.len() as u32;
                let is_mirrored =
                    (world_scale.x < 0.0) ^ (world_scale.y < 0.0) ^ (world_scale.z < 0.0);

                let mut final_indices = Vec::with_capacity(indices.len());
                for &[i0, i1, i2] in indices {
                    if i0 >= vlen || i1 >= vlen || i2 >= vlen {
                        return Err(AssetError::invalid_collider(
                            "TriMeshStatic triangle index out of bounds",
                        ));
                    }
                    if is_mirrored {
                        final_indices.push([i0, i2, i1]);
                    } else {
                        final_indices.push([i0, i1, i2]);
                    }
                }

                SharedShape::trimesh(scaled_verts, final_indices).map_err(|err| {
                    AssetError::invalid_collider(format!("Rapier TriMesh build failed: {err}"))
                })
            }
            CookedColliderShape::ConvexHull { points } => {
                let scaled_pts = scale_points(points, world_scale)?;
                SharedShape::convex_hull(&scaled_pts).ok_or_else(|| {
                    AssetError::invalid_collider(
                        "failed to compute 3D ConvexHull (coplanar or degenerate points)",
                    )
                })
            }
            CookedColliderShape::CompoundVhacd { hulls, .. } => {
                if hulls.is_empty() {
                    return Err(AssetError::invalid_collider(
                        "CompoundVhacd contains zero convex hulls",
                    ));
                }
                let mut parts = Vec::with_capacity(hulls.len());
                for (idx, hull_pts) in hulls.iter().enumerate() {
                    let scaled_pts = scale_points(hull_pts, world_scale)?;
                    let hull_shape = SharedShape::convex_hull(&scaled_pts).ok_or_else(|| {
                        AssetError::invalid_collider(format!(
                            "failed to compute V-HACD convex hull #{idx}"
                        ))
                    })?;
                    parts.push((Isometry::identity(), hull_shape));
                }
                Ok(SharedShape::compound(parts))
            }
            CookedColliderShape::PrimitiveFit(prim) => {
                let ax = world_scale.x.abs();
                let ay = world_scale.y.abs();
                let az = world_scale.z.abs();
                let uniform_s = (ax + ay + az) / 3.0;

                let (base_shape, center) = match prim {
                    PrimitiveColliderShape::Box {
                        half_extents,
                        center,
                    } => {
                        let hx = ensure_positive_scaled(half_extents[0] * ax, "box.hx")?;
                        let hy = ensure_positive_scaled(half_extents[1] * ay, "box.hy")?;
                        let hz = ensure_positive_scaled(half_extents[2] * az, "box.hz")?;
                        (SharedShape::cuboid(hx, hy, hz), *center)
                    }
                    PrimitiveColliderShape::Sphere { radius, center } => {
                        let r = ensure_positive_scaled(*radius * uniform_s, "sphere.radius")?;
                        (SharedShape::ball(r), *center)
                    }
                    PrimitiveColliderShape::CapsuleY {
                        radius,
                        half_height,
                        center,
                    } => {
                        let r = ensure_positive_scaled(*radius * uniform_s, "capsule.radius")?;
                        let hh = canonicalize_zero_f32(*half_height * uniform_s);
                        if !hh.is_finite() || hh < 0.0 {
                            return Err(AssetError::invalid_scale(
                                "scaled CapsuleY half_height is non-finite or negative",
                            ));
                        }
                        (SharedShape::capsule_y(hh, r), *center)
                    }
                };

                let cx = canonicalize_zero_f32(center[0] * world_scale.x);
                let cy = canonicalize_zero_f32(center[1] * world_scale.y);
                let cz = canonicalize_zero_f32(center[2] * world_scale.z);
                if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() {
                    return Err(AssetError::invalid_scale(
                        "scaled primitive center overflowed to non-finite float",
                    ));
                }
                if cx.abs() <= 1e-7 && cy.abs() <= 1e-7 && cz.abs() <= 1e-7 {
                    Ok(base_shape)
                } else {
                    Ok(SharedShape::compound(vec![(
                        Isometry::translation(cx, cy, cz),
                        base_shape,
                    )]))
                }
            }
        }
    }

    /// Encodes this collider into deterministic little-endian `.tcol` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tcol");
        match &self.shape {
            CookedColliderShape::None => {
                w.write_u8(0);
            }
            CookedColliderShape::TriMeshStatic { vertices, indices } => {
                w.write_u8(1);
                w.write_u32(vertices.len() as u32);
                for v in vertices {
                    w.write_f32_arr(v)?;
                }
                w.write_u32(indices.len() as u32);
                for tri in indices {
                    w.write_u32(tri[0]);
                    w.write_u32(tri[1]);
                    w.write_u32(tri[2]);
                }
            }
            CookedColliderShape::ConvexHull { points } => {
                w.write_u8(2);
                w.write_u32(points.len() as u32);
                for p in points {
                    w.write_f32_arr(p)?;
                }
            }
            CookedColliderShape::CompoundVhacd {
                hulls,
                volumetric_error_ratio,
            } => {
                w.write_u8(3);
                w.write_f32(*volumetric_error_ratio)?;
                w.write_u32(hulls.len() as u32);
                for hull in hulls {
                    w.write_u32(hull.len() as u32);
                    for p in hull {
                        w.write_f32_arr(p)?;
                    }
                }
            }
            CookedColliderShape::PrimitiveFit(prim) => {
                w.write_u8(4);
                match prim {
                    PrimitiveColliderShape::Box {
                        half_extents,
                        center,
                    } => {
                        w.write_u8(0);
                        w.write_f32_arr(half_extents)?;
                        w.write_f32_arr(center)?;
                    }
                    PrimitiveColliderShape::Sphere { radius, center } => {
                        w.write_u8(1);
                        w.write_f32(*radius)?;
                        w.write_f32_arr(center)?;
                    }
                    PrimitiveColliderShape::CapsuleY {
                        radius,
                        half_height,
                        center,
                    } => {
                        w.write_u8(2);
                        w.write_f32(*radius)?;
                        w.write_f32(*half_height)?;
                        w.write_f32_arr(center)?;
                    }
                }
            }
        }
        w.finish(TCOL_MAGIC)
    }

    /// Decodes a [`CookedCollider`] from `.tcol` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TCOL_MAGIC, ".tcol")?;
        let tag = r.read_u8()?;
        let shape = match tag {
            0 => CookedColliderShape::None,
            1 => {
                let vcount = r.read_len(12)?;
                let mut vertices = Vec::with_capacity(vcount);
                for _ in 0..vcount {
                    vertices.push(r.read_f32_arr::<3>()?);
                }
                let icount = r.read_len(12)?;
                let mut indices = Vec::with_capacity(icount);
                for _ in 0..icount {
                    indices.push([r.read_u32()?, r.read_u32()?, r.read_u32()?]);
                }
                CookedColliderShape::TriMeshStatic { vertices, indices }
            }
            2 => {
                let pcount = r.read_len(12)?;
                let mut points = Vec::with_capacity(pcount);
                for _ in 0..pcount {
                    points.push(r.read_f32_arr::<3>()?);
                }
                CookedColliderShape::ConvexHull { points }
            }
            3 => {
                let volumetric_error_ratio = r.read_f32()?;
                // Each valid V-HACD hull encodes a u32 point count (4 B) plus at least 4 points
                // (4 * 12 B = 48 B) = 52 B minimum, hard-capped at `MAX_HULLS`.
                let hcount = r.read_len_capped(4 + 4 * 12, MAX_HULLS)?;
                let mut hulls = Vec::with_capacity(hcount);
                for _ in 0..hcount {
                    let pcount = r.read_len(12)?;
                    let mut pts = Vec::with_capacity(pcount);
                    for _ in 0..pcount {
                        pts.push(r.read_f32_arr::<3>()?);
                    }
                    hulls.push(pts);
                }
                CookedColliderShape::CompoundVhacd {
                    hulls,
                    volumetric_error_ratio,
                }
            }
            4 => {
                let ptag = r.read_u8()?;
                let prim = match ptag {
                    0 => PrimitiveColliderShape::Box {
                        half_extents: r.read_f32_arr::<3>()?,
                        center: r.read_f32_arr::<3>()?,
                    },
                    1 => PrimitiveColliderShape::Sphere {
                        radius: r.read_f32()?,
                        center: r.read_f32_arr::<3>()?,
                    },
                    2 => PrimitiveColliderShape::CapsuleY {
                        radius: r.read_f32()?,
                        half_height: r.read_f32()?,
                        center: r.read_f32_arr::<3>()?,
                    },
                    other => {
                        return Err(AssetError::corrupt_cooked(
                            ".tcol",
                            format!("unknown PrimitiveColliderShape tag {other}"),
                        ));
                    }
                };
                CookedColliderShape::PrimitiveFit(prim)
            }
            other => {
                return Err(AssetError::corrupt_cooked(
                    ".tcol",
                    format!("unknown CookedColliderShape tag {other}"),
                ));
            }
        };
        r.ensure_exhausted()?;
        let col = Self { shape };
        col.validate()?;
        Ok(col)
    }

    /// Atomically writes this cooked collider to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedCollider`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".tcol")?)
    }
}

fn scale_points(raw: &[[f32; 3]], scale: Vec3) -> AssetResult<Vec<Point3<f32>>> {
    let mut out = Vec::with_capacity(raw.len());
    for &[vx, vy, vz] in raw {
        let sx = canonicalize_zero_f32(vx * scale.x);
        let sy = canonicalize_zero_f32(vy * scale.y);
        let sz = canonicalize_zero_f32(vz * scale.z);
        if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() {
            return Err(AssetError::invalid_scale(
                "scaled collider vertex overflowed to non-finite float",
            ));
        }
        out.push(Point3::new(sx, sy, sz));
    }
    Ok(out)
}

fn ensure_positive_scaled(v: f32, label: &'static str) -> AssetResult<f32> {
    let clean = canonicalize_zero_f32(v);
    if !clean.is_finite() || clean <= 0.0 {
        return Err(AssetError::invalid_scale(format!(
            "scaled {label} ({v}) must be finite and > 0"
        )));
    }
    Ok(clean)
}

// =============================================================================
// 5. CookedAtlas (`.tatlas`, `b"TATL"`)
// =============================================================================

/// Single packed sprite region entry inside [`CookedAtlas`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtlasSpriteEntry {
    /// Frame/sprite identifier.
    pub name: String,
    /// Pixel X origin in the atlas (`0..width`).
    pub x: u32,
    /// Pixel Y origin in the atlas (`0..height`).
    pub y: u32,
    /// Sprite pixel width (`> 0`).
    pub w: u32,
    /// Sprite pixel height (`> 0`).
    pub h: u32,
    /// Pivot offset in sprite-local pixels `[px, py]`.
    pub pivot_px: [f32; 2],
    /// Normalized UV minimum `[u0, v0]`.
    pub uv_min: [f32; 2],
    /// Normalized UV maximum `[u1, v1]`.
    pub uv_max: [f32; 2],
}

/// Cooked 2D / HD-2D sprite atlas layout artifact (`*.tatlas`, magic `b"TATL"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedAtlas {
    /// Atlas texture pixel width (`> 0`).
    pub width: u32,
    /// Atlas texture pixel height (`> 0`).
    pub height: u32,
    /// Anti-bleeding pixel padding applied around sprites.
    pub padding: u32,
    /// Extracted channel layer names (e.g. `["albedo", "normal", "emissive"]`).
    pub channels: Vec<String>,
    /// Packed sprite entries.
    pub sprites: Vec<AtlasSpriteEntry>,
}

impl CookedAtlas {
    /// Validates atlas dimensions, channel names, and sprite bounds/floats.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tatlas";
        if self.width == 0 || self.height == 0 {
            return Err(AssetError::corrupt_cooked(
                ART,
                "atlas width and height must be > 0",
            ));
        }
        if self.channels.is_empty() {
            return Err(AssetError::corrupt_cooked(
                ART,
                "atlas must declare at least 1 channel",
            ));
        }
        for ch in &self.channels {
            validate_symbol_identifier(ch)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
        }
        for sp in &self.sprites {
            validate_symbol_identifier(&sp.name)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
            if sp.w == 0
                || sp.h == 0
                || sp.x.saturating_add(sp.w) > self.width
                || sp.y.saturating_add(sp.h) > self.height
            {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!("sprite '{}' rect exceeds atlas bounds", sp.name),
                ));
            }
            check_finite_arr(&sp.pivot_px, ART, "sprite.pivot_px")?;
            check_finite_arr(&sp.uv_min, ART, "sprite.uv_min")?;
            check_finite_arr(&sp.uv_max, ART, "sprite.uv_max")?;
        }
        Ok(())
    }

    /// Encodes this atlas into deterministic little-endian `.tatlas` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tatlas");
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_u32(self.padding);
        w.write_vec_str(&self.channels)?;
        w.write_u32(self.sprites.len() as u32);
        for sp in &self.sprites {
            w.write_str(&sp.name)?;
            w.write_u32(sp.x);
            w.write_u32(sp.y);
            w.write_u32(sp.w);
            w.write_u32(sp.h);
            w.write_f32_arr(&sp.pivot_px)?;
            w.write_f32_arr(&sp.uv_min)?;
            w.write_f32_arr(&sp.uv_max)?;
        }
        w.finish(TATLAS_MAGIC)
    }

    /// Decodes a [`CookedAtlas`] from `.tatlas` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TATLAS_MAGIC, ".tatlas")?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let padding = r.read_u32()?;
        let channels = r.read_vec_str()?;
        let scount = r.read_len(4 + 16 + 24)?;
        let mut sprites = Vec::with_capacity(scount);
        for _ in 0..scount {
            sprites.push(AtlasSpriteEntry {
                name: r.read_str()?,
                x: r.read_u32()?,
                y: r.read_u32()?,
                w: r.read_u32()?,
                h: r.read_u32()?,
                pivot_px: r.read_f32_arr::<2>()?,
                uv_min: r.read_f32_arr::<2>()?,
                uv_max: r.read_f32_arr::<2>()?,
            });
        }
        r.ensure_exhausted()?;
        let atlas = Self {
            width,
            height,
            padding,
            channels,
            sprites,
        };
        atlas.validate()?;
        Ok(atlas)
    }

    /// Atomically writes this cooked atlas to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedAtlas`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".tatlas")?)
    }
}

// =============================================================================
// 6. CookedFlipbook (`.tflipbook`, `b"TFLB"`)
// =============================================================================

/// Single frame timing entry inside a [`FlipbookTag`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FlipbookFrame {
    /// Index into [`CookedAtlas::sprites`].
    pub sprite_index: u32,
    /// Original Aseprite frame duration in milliseconds.
    pub duration_ms: u32,
    /// Quantized 60 Hz deterministic simulation ticks (`>= 1` when `duration_ms > 0`).
    pub duration_ticks_60hz: u32,
}

/// Named animation sequence inside [`CookedFlipbook`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlipbookTag {
    /// Animation tag name (e.g. `"idle"`, `"walk_down"`).
    pub name: String,
    /// Playback direction (`"forward"`, `"reverse"`, `"pingpong"`, `"pingpong_reverse"`).
    pub direction: String,
    /// Whether playback repeats continuously.
    pub looping: bool,
    /// Ordered playback frames.
    pub frames: Vec<FlipbookFrame>,
}

/// Cooked 2D / HD-2D sprite animation flipbook (`*.tflipbook`, magic `b"TFLB"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookedFlipbook {
    /// Relative cooked `.tatlas` path or canonical asset reference.
    pub atlas_ref: String,
    /// Animation tags extracted from the sprite sheet.
    pub tags: Vec<FlipbookTag>,
}

impl CookedFlipbook {
    /// Validates `atlas_ref`, tag identifiers, and non-empty tag frame sequences.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tflipbook";
        let norm_ref = crate::options::normalize_and_validate_asset_path(&self.atlas_ref)
            .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
        if norm_ref != self.atlas_ref {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "atlas_ref '{}' must be canonical ('{norm_ref}')",
                    self.atlas_ref
                ),
            ));
        }
        for tag in &self.tags {
            validate_symbol_identifier(&tag.name)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
            validate_symbol_identifier(&tag.direction)
                .map_err(|e| AssetError::corrupt_cooked(ART, e.to_string()))?;
            if tag.frames.is_empty() {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!("flipbook tag '{}' must have at least 1 frame", tag.name),
                ));
            }
        }
        Ok(())
    }

    /// Encodes this flipbook into deterministic little-endian `.tflipbook` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tflipbook");
        w.write_str(&self.atlas_ref)?;
        w.write_u32(self.tags.len() as u32);
        for tag in &self.tags {
            w.write_str(&tag.name)?;
            w.write_str(&tag.direction)?;
            w.write_bool(tag.looping);
            w.write_u32(tag.frames.len() as u32);
            for fr in &tag.frames {
                w.write_u32(fr.sprite_index);
                w.write_u32(fr.duration_ms);
                w.write_u32(fr.duration_ticks_60hz);
            }
        }
        w.finish(TFLIPBOOK_MAGIC)
    }

    /// Decodes a [`CookedFlipbook`] from `.tflipbook` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TFLIPBOOK_MAGIC, ".tflipbook")?;
        let atlas_ref = r.read_str()?;
        let tcount = r.read_len(13)?;
        let mut tags = Vec::with_capacity(tcount);
        for _ in 0..tcount {
            let name = r.read_str()?;
            let direction = r.read_str()?;
            let looping = r.read_bool()?;
            let fcount = r.read_len(12)?;
            let mut frames = Vec::with_capacity(fcount);
            for _ in 0..fcount {
                frames.push(FlipbookFrame {
                    sprite_index: r.read_u32()?,
                    duration_ms: r.read_u32()?,
                    duration_ticks_60hz: r.read_u32()?,
                });
            }
            tags.push(FlipbookTag {
                name,
                direction,
                looping,
                frames,
            });
        }
        r.ensure_exhausted()?;
        let fb = Self { atlas_ref, tags };
        fb.validate()?;
        Ok(fb)
    }

    /// Atomically writes this cooked flipbook to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedFlipbook`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".tflipbook")?)
    }
}

// =============================================================================
// 7. CookedAudio (`.taudio`, `b"TAUD"`)
// =============================================================================

/// Cooked audio payload encoding policy (`RFC-005 §2`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioEncoding {
    /// Interleaved little-endian 16-bit PCM (`< 1 s` low-latency SFX).
    Pcm16,
    /// Fixed-frame Quite OK Audio stream with `O(1)` frame seeking (`>= 1 s` SFX / music).
    Qoa,
}

impl AudioEncoding {
    const fn to_tag(self) -> u8 {
        match self {
            Self::Pcm16 => 0,
            Self::Qoa => 1,
        }
    }

    fn from_tag(tag: u8) -> AssetResult<Self> {
        match tag {
            0 => Ok(Self::Pcm16),
            1 => Ok(Self::Qoa),
            other => Err(AssetError::corrupt_cooked(
                ".taudio",
                format!("unknown AudioEncoding tag {other}"),
            )),
        }
    }
}

/// Cooked 48 kHz audio artifact (`*.taudio`, magic `b"TAUD"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedAudio {
    /// Normalized sample rate in Hz (`48_000`).
    pub sample_rate: u32,
    /// Channel count (`1..=8`).
    pub channels: u16,
    /// Total decoded sample frames per channel.
    pub total_frames: u64,
    /// Exact playback duration in seconds.
    pub duration_s: f32,
    /// Optional loop start sample frame (`< loop_end_frame`).
    pub loop_start_frame: Option<u64>,
    /// Optional loop end sample frame (`<= total_frames`).
    pub loop_end_frame: Option<u64>,
    /// Payload codec (`Pcm16` vs `Qoa`).
    pub encoding: AudioEncoding,
    /// Encoded audio sample payload bytes.
    pub payload: Vec<u8>,
}

impl CookedAudio {
    /// Validates audio metadata, loop points, and payload bounds.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".taudio";
        if self.sample_rate == 0 {
            return Err(AssetError::corrupt_cooked(ART, "sample_rate must be > 0"));
        }
        if self.channels == 0 || self.channels > 8 {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!("channels ({}) must be in 1..=8", self.channels),
            ));
        }
        if !self.duration_s.is_finite() || self.duration_s < 0.0 {
            return Err(AssetError::corrupt_cooked(
                ART,
                "duration_s must be finite and >= 0",
            ));
        }
        match (self.loop_start_frame, self.loop_end_frame) {
            (Some(start), Some(end)) => {
                if end <= start || end > self.total_frames {
                    return Err(AssetError::corrupt_cooked(
                        ART,
                        format!(
                            "invalid loop range [{start}, {end}) for total_frames={}",
                            self.total_frames
                        ),
                    ));
                }
            }
            (None, None) => {}
            _ => {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    "loop_start_frame and loop_end_frame must be both Some or both None",
                ));
            }
        }
        if self.encoding == AudioEncoding::Pcm16 {
            let expected = self
                .total_frames
                .checked_mul(u64::from(self.channels))
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| AssetError::corrupt_cooked(ART, "PCM16 byte size overflow"))?;
            if self.payload.len() as u64 != expected {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!(
                        "PCM16 payload length ({}) does not match frames * channels * 2 ({expected})",
                        self.payload.len()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Encodes this audio artifact into deterministic little-endian `.taudio` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".taudio");
        w.write_u32(self.sample_rate);
        w.write_u16(self.channels);
        w.write_u64(self.total_frames);
        w.write_f32(self.duration_s)?;
        w.write_opt_u64(self.loop_start_frame);
        w.write_opt_u64(self.loop_end_frame);
        w.write_u8(self.encoding.to_tag());
        w.write_bytes(&self.payload)?;
        w.finish(TAUDIO_MAGIC)
    }

    /// Decodes a [`CookedAudio`] from `.taudio` bytes.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        let mut r = ByteReader::open(bytes, TAUDIO_MAGIC, ".taudio")?;
        let sample_rate = r.read_u32()?;
        let channels = r.read_u16()?;
        let total_frames = r.read_u64()?;
        let duration_s = r.read_f32()?;
        let loop_start_frame = r.read_opt_u64()?;
        let loop_end_frame = r.read_opt_u64()?;
        let encoding = AudioEncoding::from_tag(r.read_u8()?)?;
        let payload = r.read_byte_vec()?;
        r.ensure_exhausted()?;
        let audio = Self {
            sample_rate,
            channels,
            total_frames,
            duration_s,
            loop_start_frame,
            loop_end_frame,
            encoding,
            payload,
        };
        audio.validate()?;
        Ok(audio)
    }

    /// Atomically writes this cooked audio artifact to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedAudio`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".taudio")?)
    }

    /// Decodes this audio artifact into interleaved 16-bit PCM samples (`[ch0, ch1, ...]`),
    /// enforcing [`MAX_RUNTIME_DECODED_AUDIO_FRAMES`] and [`MAX_RUNTIME_DECODED_AUDIO_SAMPLES`]
    /// before allocating.
    ///
    /// Intended strictly for **preload / off-tick `SoundBank` ingestion**. Never call on
    /// simulation ticks or use to expand long streaming `Music` assets; use
    /// [`crate::qoa::qoa_seek_frame_offset`] and [`crate::qoa::decode_qoa_frame_at`] to stream
    /// QOA frames on demand instead.
    pub fn decode_pcm_i16(&self) -> AssetResult<Vec<i16>> {
        self.validate()?;
        if self.total_frames > MAX_RUNTIME_DECODED_AUDIO_FRAMES {
            return Err(AssetError::memory_limit(
                "decoded audio frames",
                self.total_frames,
                MAX_RUNTIME_DECODED_AUDIO_FRAMES,
            ));
        }
        self.decode_pcm_i16_with_max_samples(MAX_RUNTIME_DECODED_AUDIO_SAMPLES)
    }

    /// Decodes this audio artifact into interleaved 16-bit PCM samples, enforcing an explicit
    /// `max_samples` cap (in interleaved `i16` samples across all channels) before allocating.
    pub fn decode_pcm_i16_with_max_samples(&self, max_samples: usize) -> AssetResult<Vec<i16>> {
        self.validate()?;
        let channels_u64 = u64::from(self.channels);
        let max_samples_u64 = max_samples as u64;
        let expected_samples_u64 =
            self.total_frames.checked_mul(channels_u64).ok_or_else(|| {
                AssetError::memory_limit("decoded audio samples", u64::MAX, max_samples_u64)
            })?;
        if expected_samples_u64 > max_samples_u64 {
            return Err(AssetError::memory_limit(
                "decoded audio samples",
                expected_samples_u64,
                max_samples_u64,
            ));
        }
        let expected_samples = usize::try_from(expected_samples_u64).map_err(|_| {
            AssetError::memory_limit(
                "decoded audio samples",
                expected_samples_u64,
                max_samples_u64,
            )
        })?;

        match self.encoding {
            AudioEncoding::Pcm16 => {
                let mut out = Vec::with_capacity(expected_samples);
                for chunk in self.payload.chunks_exact(2) {
                    out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
                Ok(out)
            }
            AudioEncoding::Qoa => {
                let decoded = crate::qoa::decode_qoa_samples_with_max(&self.payload, max_samples)?;
                if decoded.len() != expected_samples {
                    return Err(AssetError::corrupt_cooked(
                        ".taudio",
                        format!(
                            "QOA decoded sample count ({}) does not match metadata total_frames * channels ({expected_samples})",
                            decoded.len()
                        ),
                    ));
                }
                if expected_samples > 0 {
                    let stream_channels = u16::from(self.payload[crate::qoa::QOA_HEADER_BYTES]);
                    if stream_channels != self.channels {
                        return Err(AssetError::corrupt_cooked(
                            ".taudio",
                            format!(
                                "QOA stream channel count ({stream_channels}) does not match metadata channels ({})",
                                self.channels
                            ),
                        ));
                    }
                }
                Ok(decoded)
            }
        }
    }

    /// Decodes this audio artifact into canonicalized stereo `f32` frames (`[[left, right], ...]`)
    /// in `[-1.0, 1.0]`, enforcing [`MAX_RUNTIME_DECODED_AUDIO_FRAMES`],
    /// [`MAX_RUNTIME_DECODED_STEREO_BYTES`], and [`MAX_RUNTIME_DECODED_AUDIO_SAMPLES`] before
    /// allocating.
    ///
    /// # Usage Contract
    /// This method is strictly for **preload / off-tick `SoundBank` ingestion**. Never call it on
    /// simulation ticks, and never use it to duplicate full decoded buffers of long streaming
    /// `Music` assets—use the public `O(1)` QOA seeker ([`crate::qoa::qoa_seek_frame_offset`] and
    /// [`crate::qoa::decode_qoa_frame_at`]) for streaming long music tracks frame-by-frame.
    pub fn decode_stereo_f32(&self) -> AssetResult<Vec<[f32; 2]>> {
        self.decode_stereo_f32_with_max_frames(MAX_RUNTIME_DECODED_AUDIO_FRAMES)
    }

    /// Decodes this audio artifact into canonicalized stereo `f32` frames (`[[left, right], ...]`),
    /// enforcing an explicit `max_frames` cap (as well as [`MAX_RUNTIME_DECODED_STEREO_BYTES`] and
    /// [`MAX_RUNTIME_DECODED_AUDIO_SAMPLES`]) before allocating.
    ///
    /// Strictly for **preload / off-tick `SoundBank` ingestion**; see [`Self::decode_stereo_f32`].
    pub fn decode_stereo_f32_with_max_frames(&self, max_frames: u64) -> AssetResult<Vec<[f32; 2]>> {
        self.validate()?;
        if self.total_frames > max_frames {
            return Err(AssetError::memory_limit(
                "decoded stereo audio frames",
                self.total_frames,
                max_frames,
            ));
        }
        let stereo_bytes = self
            .total_frames
            .checked_mul(core::mem::size_of::<[f32; 2]>() as u64)
            .ok_or_else(|| {
                AssetError::memory_limit(
                    "decoded stereo audio buffer",
                    u64::MAX,
                    MAX_RUNTIME_DECODED_STEREO_BYTES as u64,
                )
            })?;
        if stereo_bytes > MAX_RUNTIME_DECODED_STEREO_BYTES as u64 {
            return Err(AssetError::memory_limit(
                "decoded stereo audio buffer",
                stereo_bytes,
                MAX_RUNTIME_DECODED_STEREO_BYTES as u64,
            ));
        }
        let total_frames_usize = usize::try_from(self.total_frames).map_err(|_| {
            AssetError::memory_limit("decoded stereo audio frames", self.total_frames, max_frames)
        })?;
        let ch = usize::from(self.channels);
        let expected_samples_u64 = self
            .total_frames
            .checked_mul(u64::from(self.channels))
            .ok_or_else(|| {
                AssetError::memory_limit(
                    "decoded audio samples",
                    u64::MAX,
                    MAX_RUNTIME_DECODED_AUDIO_SAMPLES as u64,
                )
            })?;
        if expected_samples_u64 > MAX_RUNTIME_DECODED_AUDIO_SAMPLES as u64 {
            return Err(AssetError::memory_limit(
                "decoded audio samples",
                expected_samples_u64,
                MAX_RUNTIME_DECODED_AUDIO_SAMPLES as u64,
            ));
        }

        match self.encoding {
            AudioEncoding::Pcm16 => {
                let mut out = Vec::with_capacity(total_frames_usize);
                let frame_bytes = ch * 2;
                let mut frame_buf = [0.0_f32; 8];
                for chunk in self.payload.chunks_exact(frame_bytes) {
                    for (slot, sample_bytes) in
                        frame_buf[..ch].iter_mut().zip(chunk.chunks_exact(2))
                    {
                        let s = i16::from_le_bytes([sample_bytes[0], sample_bytes[1]]);
                        *slot = pcm_i16_to_f32(s);
                    }
                    out.push(fold_channels_to_stereo(&frame_buf[..ch]));
                }
                Ok(out)
            }
            AudioEncoding::Qoa => {
                let max_samples = usize::try_from(expected_samples_u64)
                    .unwrap_or(MAX_RUNTIME_DECODED_AUDIO_SAMPLES)
                    .min(MAX_RUNTIME_DECODED_AUDIO_SAMPLES);
                let pcm = self.decode_pcm_i16_with_max_samples(max_samples)?;
                let mut out = Vec::with_capacity(total_frames_usize);
                let mut frame_buf = [0.0_f32; 8];
                for frame in pcm.chunks_exact(ch) {
                    for (slot, &s) in frame_buf[..ch].iter_mut().zip(frame.iter()) {
                        *slot = pcm_i16_to_f32(s);
                    }
                    out.push(fold_channels_to_stereo(&frame_buf[..ch]));
                }
                Ok(out)
            }
        }
    }
}

#[inline]
fn pcm_i16_to_f32(sample: i16) -> f32 {
    canonicalize_zero_f32(f32::from(sample) / 32768.0)
}

#[inline]
fn fold_channels_to_stereo(frame: &[f32]) -> [f32; 2] {
    const CENTER_MIX: f32 = 0.707_106_77; // 1 / sqrt(2)
    match frame.len() {
        1 => [frame[0], frame[0]],
        2 => [frame[0], frame[1]],
        3 => {
            let center = frame[2] * CENTER_MIX;
            [
                canonicalize_zero_f32((frame[0] + center).clamp(-1.0, 1.0)),
                canonicalize_zero_f32((frame[1] + center).clamp(-1.0, 1.0)),
            ]
        }
        4 => [
            canonicalize_zero_f32((frame[0] + frame[2]).clamp(-1.0, 1.0)),
            canonicalize_zero_f32((frame[1] + frame[3]).clamp(-1.0, 1.0)),
        ],
        _ => {
            let center = frame[2] * CENTER_MIX;
            let mut left = frame[0] + center;
            let mut right = frame[1] + center;
            for (idx, &sample) in frame.iter().enumerate().skip(3) {
                if idx % 2 == 0 {
                    left += sample;
                } else {
                    right += sample;
                }
            }
            [
                canonicalize_zero_f32(left.clamp(-1.0, 1.0)),
                canonicalize_zero_f32(right.clamp(-1.0, 1.0)),
            ]
        }
    }
}

// =============================================================================
// 8. Ktx2HeaderSummary (80-byte Khronos KTX 2.0 Header Parser)
// =============================================================================

/// Validated summary of a Khronos KTX 2.0 container header (`80` bytes).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Ktx2HeaderSummary {
    /// Vulkan `VkFormat` enum value (`0` for BasisU universal formats, `37` UNORM, `43` SRGB, etc.).
    pub vk_format: u32,
    /// Size of the data type in bytes (`1` for byte/compressed formats).
    pub type_size: u32,
    /// Base mip level width in pixels (`> 0`).
    pub pixel_width: u32,
    /// Base mip level height in pixels (`> 0` for 2D textures).
    pub pixel_height: u32,
    /// Base mip level depth (`0` for 2D textures).
    pub pixel_depth: u32,
    /// Array layer count (`0` for non-array textures).
    pub layer_count: u32,
    /// Cubemap face count (`1` for 2D textures, `6` for cubemaps).
    pub face_count: u32,
    /// Mipmap level count (`>= 1` in cooked textures).
    pub level_count: u32,
    /// Supercompression scheme (`0` = uncompressed preview, `1` = BasisLZ, `2` = Zstd final).
    pub supercompression_scheme: u32,
}

impl Ktx2HeaderSummary {
    /// Fixed byte size of the KTX 2.0 header.
    pub const HEADER_SIZE: usize = 80;

    /// Parses and validates the 80-byte KTX 2.0 header from `bytes`.
    pub fn parse_bytes(bytes: &[u8]) -> AssetResult<Self> {
        if bytes.len() < Self::HEADER_SIZE {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                format!(
                    "buffer length ({}) is smaller than 80-byte KTX2 header",
                    bytes.len()
                ),
            ));
        }
        if bytes[..12] != KTX2_IDENTIFIER {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                "invalid 12-byte KTX2 file identifier",
            ));
        }
        let read_u32_at = |offset: usize| -> u32 {
            let mut arr = [0u8; 4];
            arr.copy_from_slice(&bytes[offset..offset + 4]);
            u32::from_le_bytes(arr)
        };

        let vk_format = read_u32_at(12);
        let type_size = read_u32_at(16);
        let pixel_width = read_u32_at(20);
        let pixel_height = read_u32_at(24);
        let pixel_depth = read_u32_at(28);
        let layer_count = read_u32_at(32);
        let face_count = read_u32_at(36);
        let level_count = read_u32_at(40);
        let supercompression_scheme = read_u32_at(44);

        if pixel_width == 0 || pixel_height == 0 {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                format!("invalid KTX2 dimensions {pixel_width}x{pixel_height}"),
            ));
        }
        if level_count == 0 || level_count > 32 {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                format!("invalid KTX2 levelCount {level_count} (expected 1..=32)"),
            ));
        }
        if face_count != 1 && face_count != 6 {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                format!("invalid KTX2 faceCount {face_count} (expected 1 or 6)"),
            ));
        }
        if !matches!(
            supercompression_scheme,
            KTX2_SUPERCOMPRESSION_NONE
                | KTX2_SUPERCOMPRESSION_BASIS_LZ
                | KTX2_SUPERCOMPRESSION_ZSTD
        ) {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                format!(
                    "unsupported KTX2 supercompressionScheme {supercompression_scheme} (expected 0=none, 1=BasisLZ, or 2=Zstd)"
                ),
            ));
        }

        Ok(Self {
            vk_format,
            type_size,
            pixel_width,
            pixel_height,
            pixel_depth,
            layer_count,
            face_count,
            level_count,
            supercompression_scheme,
        })
    }

    /// Returns `"none"`, `"basis_lz"`, or `"zstd"` for manifest reporting.
    pub const fn supercompression_label(&self) -> &'static str {
        match self.supercompression_scheme {
            KTX2_SUPERCOMPRESSION_NONE => "none",
            KTX2_SUPERCOMPRESSION_BASIS_LZ => "basis_lz",
            KTX2_SUPERCOMPRESSION_ZSTD => "zstd",
            _ => "unknown",
        }
    }
}

/// Decodes a Zstd-supercompressed Khronos KTX 2.0 container (`supercompressionScheme == 2`) into
/// an equivalent uncompressed KTX 2.0 container (`supercompressionScheme == 0`) with bounded
/// streaming decompression.
///
/// - If `ktx2_bytes` already uses `supercompressionScheme == 0`, validates the header and returns
///   an owned copy of the bytes unchanged.
/// - If `ktx2_bytes` uses `supercompressionScheme == 2` (Zstd), validates all header sections and
///   level index entries against `ktx2_bytes.len()` and [`MAX_COOKED_BYTES`], decompresses each
///   mip level via a bounded [`std::io::Read::take`] Zstd stream, preserves DFD and KVD metadata,
///   clears SGD (`0`), and rewrites the header and aligned level index with
///   `supercompressionScheme == 0`.
/// - Rejects any other supercompression scheme (such as BasisLZ) or corrupt/oversize payloads
///   with [`AssetError::corrupt_cooked`] or [`AssetError::memory_limit`].
#[cfg(feature = "ktx2-zstd")]
pub fn decode_ktx2_zstd_to_uncompressed(ktx2_bytes: &[u8]) -> AssetResult<Vec<u8>> {
    use std::io::{Cursor, Read};

    const ART: &str = "KTX2";

    if ktx2_bytes.len() > MAX_COOKED_BYTES {
        return Err(AssetError::memory_limit(
            ART,
            ktx2_bytes.len() as u64,
            MAX_COOKED_BYTES as u64,
        ));
    }

    let header = Ktx2HeaderSummary::parse_bytes(ktx2_bytes)?;
    if header.supercompression_scheme == KTX2_SUPERCOMPRESSION_NONE {
        return Ok(ktx2_bytes.to_vec());
    }
    if header.supercompression_scheme != KTX2_SUPERCOMPRESSION_ZSTD {
        return Err(AssetError::corrupt_cooked(
            ART,
            format!(
                "unsupported KTX2 supercompressionScheme {} ('{}'); runtime Zstd decoder only accepts 0 (none) or 2 (zstd)",
                header.supercompression_scheme,
                header.supercompression_label()
            ),
        ));
    }

    let read_u32_le = |offset: usize| -> u32 {
        let mut arr = [0u8; 4];
        arr.copy_from_slice(&ktx2_bytes[offset..offset + 4]);
        u32::from_le_bytes(arr)
    };
    let read_u64_le = |offset: usize| -> u64 {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&ktx2_bytes[offset..offset + 8]);
        u64::from_le_bytes(arr)
    };
    let align_up = |value: usize, align: usize| -> AssetResult<usize> {
        let rem = value % align;
        if rem == 0 {
            Ok(value)
        } else {
            value
                .checked_add(align - rem)
                .ok_or_else(|| AssetError::corrupt_cooked(ART, "KTX2 layout alignment overflow"))
        }
    };

    let dfd_offset = read_u32_le(48) as usize;
    let dfd_len = read_u32_le(52) as usize;
    let kvd_offset = read_u32_le(56) as usize;
    let kvd_len = read_u32_le(60) as usize;
    let sgd_len = read_u64_le(72);

    if sgd_len != 0 {
        return Err(AssetError::corrupt_cooked(
            ART,
            format!("Zstd-supercompressed KTX2 must have sgdByteLength == 0, got {sgd_len}"),
        ));
    }

    let level_count = header.level_count as usize;
    let level_index_bytes = level_count
        .checked_mul(24)
        .ok_or_else(|| AssetError::corrupt_cooked(ART, "KTX2 level index size overflow"))?;
    let level_index_end = Ktx2HeaderSummary::HEADER_SIZE
        .checked_add(level_index_bytes)
        .ok_or_else(|| AssetError::corrupt_cooked(ART, "KTX2 level index end overflow"))?;
    if ktx2_bytes.len() < level_index_end {
        return Err(AssetError::corrupt_cooked(
            ART,
            format!(
                "buffer ({} bytes) truncated before KTX2 level index end ({level_index_end})",
                ktx2_bytes.len()
            ),
        ));
    }

    let slice_section = |name: &str, offset: usize, len: usize| -> AssetResult<&[u8]> {
        if len == 0 {
            return Ok(&[]);
        }
        if offset < level_index_end {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!("KTX2 {name} offset ({offset}) overlaps header/level index"),
            ));
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            AssetError::corrupt_cooked(ART, format!("KTX2 {name} range overflow"))
        })?;
        if end > ktx2_bytes.len() {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "KTX2 {name} range [{offset}..{end}) exceeds buffer length ({})",
                    ktx2_bytes.len()
                ),
            ));
        }
        Ok(&ktx2_bytes[offset..end])
    };

    let dfd_slice = slice_section("DFD", dfd_offset, dfd_len)?;
    let kvd_slice = slice_section("KVD", kvd_offset, kvd_len)?;

    let mut decompressed_levels: Vec<Vec<u8>> = Vec::with_capacity(level_count);
    let mut cumulative_uncompressed: usize = 0;
    let mut scratch = [0u8; 8192];

    for level in 0..level_count {
        let base = Ktx2HeaderSummary::HEADER_SIZE + level * 24;
        let byte_offset = read_u64_le(base);
        let byte_length = read_u64_le(base + 8);
        let uncompressed_byte_length = read_u64_le(base + 16);

        if byte_length == 0 {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!("KTX2 Zstd level {level} declared byteLength == 0"),
            ));
        }
        if byte_offset < level_index_end as u64 {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "KTX2 level {level} byteOffset ({byte_offset}) overlaps header/level index ({level_index_end})"
                ),
            ));
        }
        if uncompressed_byte_length == 0 {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!("KTX2 Zstd level {level} declared uncompressedByteLength == 0"),
            ));
        }
        if uncompressed_byte_length > MAX_COOKED_BYTES as u64 {
            return Err(AssetError::memory_limit(
                format!("KTX2 mip level {level} uncompressed payload"),
                uncompressed_byte_length,
                MAX_COOKED_BYTES as u64,
            ));
        }
        let end = byte_offset
            .checked_add(byte_length)
            .ok_or_else(|| AssetError::corrupt_cooked(ART, "KTX2 level byte range overflow"))?;
        if end > ktx2_bytes.len() as u64 {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "KTX2 level {level} range [{byte_offset}..{end}) exceeds buffer length ({})",
                    ktx2_bytes.len()
                ),
            ));
        }
        let expected_uncompressed = usize::try_from(uncompressed_byte_length).map_err(|_| {
            AssetError::memory_limit(
                format!("KTX2 mip level {level} uncompressed payload"),
                uncompressed_byte_length,
                MAX_COOKED_BYTES as u64,
            )
        })?;
        let next_cumulative = cumulative_uncompressed
            .checked_add(expected_uncompressed)
            .ok_or_else(|| {
                AssetError::memory_limit(
                    "KTX2 cumulative uncompressed levels",
                    u64::MAX,
                    MAX_COOKED_BYTES as u64,
                )
            })?;
        if next_cumulative > MAX_COOKED_BYTES {
            return Err(AssetError::memory_limit(
                "KTX2 cumulative uncompressed levels",
                next_cumulative as u64,
                MAX_COOKED_BYTES as u64,
            ));
        }

        let start_idx = usize::try_from(byte_offset)
            .map_err(|_| AssetError::corrupt_cooked(ART, "KTX2 level byteOffset out of range"))?;
        let end_idx = usize::try_from(end)
            .map_err(|_| AssetError::corrupt_cooked(ART, "KTX2 level end offset out of range"))?;
        let compressed = &ktx2_bytes[start_idx..end_idx];

        let decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed)).map_err(|err| {
            AssetError::corrupt_cooked(
                ART,
                format!("KTX2 level {level} invalid Zstd stream header: {err}"),
            )
        })?;
        let mut bounded = decoder.take(uncompressed_byte_length.saturating_add(1));
        let mut level_buf = Vec::with_capacity(expected_uncompressed.min(1024 * 1024));
        loop {
            let n = bounded.read(&mut scratch).map_err(|err| {
                AssetError::corrupt_cooked(
                    ART,
                    format!("KTX2 level {level} Zstd decompression failed: {err}"),
                )
            })?;
            if n == 0 {
                break;
            }
            if level_buf.len().saturating_add(n) > expected_uncompressed {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!(
                        "KTX2 level {level} Zstd stream exceeds declared uncompressedByteLength ({expected_uncompressed})"
                    ),
                ));
            }
            level_buf.extend_from_slice(&scratch[..n]);
        }

        if level_buf.len() != expected_uncompressed {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "KTX2 level {level} Zstd decompressed length ({}) != declared uncompressedByteLength ({expected_uncompressed})",
                    level_buf.len()
                ),
            ));
        }

        cumulative_uncompressed = next_cumulative;
        decompressed_levels.push(level_buf);
    }

    // Recompute clean KTX 2.0 layout: Header (80) + Level Index (24*N) + DFD + KVD + mip levels
    // (stored smallest mip to base mip, aligned per KTX 2.0 §3.10).
    let mut cursor = level_index_end;
    let new_dfd_offset = if dfd_slice.is_empty() {
        0usize
    } else {
        cursor = align_up(cursor, 4)?;
        let off = cursor;
        cursor = cursor
            .checked_add(dfd_slice.len())
            .ok_or_else(|| AssetError::corrupt_cooked(ART, "KTX2 DFD layout overflow"))?;
        off
    };

    let new_kvd_offset = if kvd_slice.is_empty() {
        0usize
    } else {
        cursor = align_up(cursor, 4)?;
        let off = cursor;
        cursor = cursor
            .checked_add(kvd_slice.len())
            .ok_or_else(|| AssetError::corrupt_cooked(ART, "KTX2 KVD layout overflow"))?;
        off
    };

    let level_align = usize::try_from(header.type_size)
        .unwrap_or(4)
        .clamp(4, 16)
        .next_power_of_two();
    let mut level_entries: Vec<(u64, u64, u64)> = vec![(0, 0, 0); level_count];
    for level_idx in (0..level_count).rev() {
        cursor = align_up(cursor, level_align)?;
        let byte_len = decompressed_levels[level_idx].len() as u64;
        level_entries[level_idx] = (cursor as u64, byte_len, byte_len);
        cursor = cursor
            .checked_add(decompressed_levels[level_idx].len())
            .ok_or_else(|| AssetError::memory_limit(ART, u64::MAX, MAX_COOKED_BYTES as u64))?;
    }

    if cursor > MAX_COOKED_BYTES {
        return Err(AssetError::memory_limit(
            ART,
            cursor as u64,
            MAX_COOKED_BYTES as u64,
        ));
    }

    let new_dfd_offset_u32 = u32::try_from(new_dfd_offset)
        .map_err(|_| AssetError::corrupt_cooked(ART, "KTX2 DFD offset exceeds u32"))?;
    let new_dfd_len_u32 = u32::try_from(dfd_slice.len())
        .map_err(|_| AssetError::corrupt_cooked(ART, "KTX2 DFD length exceeds u32"))?;
    let new_kvd_offset_u32 = u32::try_from(new_kvd_offset)
        .map_err(|_| AssetError::corrupt_cooked(ART, "KTX2 KVD offset exceeds u32"))?;
    let new_kvd_len_u32 = u32::try_from(kvd_slice.len())
        .map_err(|_| AssetError::corrupt_cooked(ART, "KTX2 KVD length exceeds u32"))?;

    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&ktx2_bytes[..Ktx2HeaderSummary::HEADER_SIZE]);
    out[44..48].copy_from_slice(&KTX2_SUPERCOMPRESSION_NONE.to_le_bytes());
    out[48..52].copy_from_slice(&new_dfd_offset_u32.to_le_bytes());
    out[52..56].copy_from_slice(&new_dfd_len_u32.to_le_bytes());
    out[56..60].copy_from_slice(&new_kvd_offset_u32.to_le_bytes());
    out[60..64].copy_from_slice(&new_kvd_len_u32.to_le_bytes());
    out[64..72].copy_from_slice(&0_u64.to_le_bytes());
    out[72..80].copy_from_slice(&0_u64.to_le_bytes());

    for &(byte_offset, byte_length, uncomp_len) in &level_entries {
        out.extend_from_slice(&byte_offset.to_le_bytes());
        out.extend_from_slice(&byte_length.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
    }

    if !dfd_slice.is_empty() {
        out.resize(new_dfd_offset, 0);
        out.extend_from_slice(dfd_slice);
    }
    if !kvd_slice.is_empty() {
        out.resize(new_kvd_offset, 0);
        out.extend_from_slice(kvd_slice);
    }
    for level_idx in (0..level_count).rev() {
        let target_offset = level_entries[level_idx].0 as usize;
        out.resize(target_offset, 0);
        out.extend_from_slice(&decompressed_levels[level_idx]);
    }

    let decoded_header = Ktx2HeaderSummary::parse_bytes(&out)?;
    debug_assert_eq!(
        decoded_header.supercompression_scheme,
        KTX2_SUPERCOMPRESSION_NONE
    );
    Ok(out)
}

// =============================================================================
// 8. CookedMeshSdf (`.tsdf`, `b"TSDF"`) & WGSL `unpack2x16snorm` Packing Parity
// =============================================================================

/// Quantizes a local signed distance `dist_m` (in meters) into a symmetric `snorm16` integer in
/// `[-32767, +32767]` relative to `max_distance_m`.
///
/// Normalizes `dist_m / max_distance_m` into `[-1.0, 1.0]`, multiplies by `32767.0`, and rounds
/// deterministically so `-32768` is never emitted. Returns `0` when `dist_m` is `NaN` or
/// `max_distance_m` is non-finite or `<= 0.0`.
#[inline]
pub fn quantize_distance_snorm16(dist_m: f32, max_distance_m: f32) -> i16 {
    if !max_distance_m.is_finite() || max_distance_m <= 0.0 || dist_m.is_nan() {
        return 0;
    }
    let norm = (dist_m / max_distance_m).clamp(-1.0, 1.0);
    let rounded = (norm * 32_767.0).round();
    rounded.clamp(-32_767.0, 32_767.0) as i16
}

/// Dequantizes a single `snorm16` signed integer into `[-1.0, 1.0]` using the exact WGSL
/// `unpack2x16snorm` formula: `max(f32(v) / 32767.0, -1.0)` (equivalently
/// `((v as f32) / 32767.0).clamp(-1.0, 1.0)`).
#[inline]
pub fn dequantize_snorm16_unit(v: i16) -> f32 {
    canonicalize_zero_f32(((v as f32) / 32_767.0).clamp(-1.0, 1.0))
}

/// Unpacks a little-endian `u32` containing two packed `i16` values into normalized `[-1.0, 1.0]`
/// floats matching WGSL `unpack2x16snorm(word)` exactly:
/// - `[0]` decodes the low 16 bits (`word & 0xFFFF`) as `i16`.
/// - `[1]` decodes the high 16 bits (`word >> 16`) as `i16`.
#[inline]
pub fn decode_packed_u32_snorm(word: u32) -> [f32; 2] {
    let lo = (word & 0xFFFF) as u16 as i16;
    let hi = (word >> 16) as u16 as i16;
    [dequantize_snorm16_unit(lo), dequantize_snorm16_unit(hi)]
}

/// Cooked local-space 3D signed/unsigned distance field (`*.tsdf`, magic `b"TSDF"`).
///
/// Voxels are stored as quantized `snorm16` integers (`[-32767, +32767]` mapped linearly to
/// `[-max_distance_m, +max_distance_m]`) indexed linearly by `x + y * nx + z * nx * ny`.
/// For WGSL Core GPU storage buffers (which lack scalar `i16`), [`Self::to_packed_u32_snorm`]
/// packs adjacent voxel pairs into `u32` words decoded identically by WGSL `unpack2x16snorm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedMeshSdf {
    /// Grid resolution `[nx, ny, nz]` (each axis in `1..=MAX_SDF_AXIS_DIM`, product `<= MAX_SDF_VOXELS`).
    pub dims: [u32; 3],
    /// Padded local-space AABB minimum corner `[x, y, z]` in meters (`bounds_min[i] < bounds_max[i]`).
    pub bounds_min: [f32; 3],
    /// Padded local-space AABB maximum corner `[x, y, z]` in meters (`bounds_min[i] < bounds_max[i]`).
    pub bounds_max: [f32; 3],
    /// Strictly positive finite quantization scale in meters (`i16::MAX` maps to `+max_distance_m`).
    pub max_distance_m: f32,
    /// `true` when baked from a closed orientable 2-manifold mesh (negative inside, positive
    /// outside); `false` for open/non-manifold meshes (non-negative unsigned shell distances only).
    pub is_closed_manifold: bool,
    /// Linear voxel array of length `dims[0] * dims[1] * dims[2]`, indexed `x + y * nx + z * nx * ny`.
    pub voxels_i16: Vec<i16>,
}

impl CookedMeshSdf {
    /// Quantizes `dist_m` into a symmetric `snorm16` value in `[-32767, +32767]`.
    #[inline]
    pub fn quantize_distance_snorm16(dist_m: f32, max_distance_m: f32) -> i16 {
        quantize_distance_snorm16(dist_m, max_distance_m)
    }

    /// Dequantizes a single `snorm16` value into `[-1.0, 1.0]` matching WGSL `unpack2x16snorm`.
    #[inline]
    pub fn dequantize_snorm16_unit(v: i16) -> f32 {
        dequantize_snorm16_unit(v)
    }

    /// Decodes a packed `u32` word into two `[-1.0, 1.0]` floats matching WGSL `unpack2x16snorm`.
    #[inline]
    pub fn decode_packed_u32_snorm(word: u32) -> [f32; 2] {
        decode_packed_u32_snorm(word)
    }

    /// Validates dimensions, finite non-inverted bounds, positive `max_distance_m`, and exact
    /// voxel buffer length.
    pub fn validate(&self) -> AssetResult<()> {
        const ART: &str = ".tsdf";
        for (axis, &d) in self.dims.iter().enumerate() {
            if d == 0 || d > MAX_SDF_AXIS_DIM {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!("SDF dims[{axis}] ({d}) must be in 1..={MAX_SDF_AXIS_DIM}"),
                ));
            }
        }
        let expected_voxels = (self.dims[0] as usize)
            .checked_mul(self.dims[1] as usize)
            .and_then(|v| v.checked_mul(self.dims[2] as usize))
            .ok_or_else(|| AssetError::corrupt_cooked(ART, "SDF voxel count overflow"))?;
        if expected_voxels > MAX_SDF_VOXELS {
            return Err(AssetError::memory_limit(
                ART,
                expected_voxels as u64,
                MAX_SDF_VOXELS as u64,
            ));
        }
        check_finite_arr(&self.bounds_min, ART, "bounds_min")?;
        check_finite_arr(&self.bounds_max, ART, "bounds_max")?;
        for axis in 0..3 {
            if self.bounds_min[axis] >= self.bounds_max[axis] {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!(
                        "SDF bounds_min[{axis}] ({}) must be strictly less than bounds_max[{axis}] ({})",
                        self.bounds_min[axis], self.bounds_max[axis]
                    ),
                ));
            }
        }
        if !self.max_distance_m.is_finite() || self.max_distance_m <= 0.0 {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "SDF max_distance_m ({}) must be finite and > 0.0",
                    self.max_distance_m
                ),
            ));
        }
        if self.voxels_i16.len() != expected_voxels {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "SDF voxels_i16 length ({}) does not match dims product ({expected_voxels})",
                    self.voxels_i16.len()
                ),
            ));
        }
        Ok(())
    }

    /// Packs voxel pairs `(v[2*k], v[2*k+1])` into little-endian `u32` words for WGSL Core
    /// `array<u32>` storage buffers decoded via `unpack2x16snorm`.
    ///
    /// When `voxels_i16.len()` is odd, the trailing voxel is paired with `0_i16` in the high
    /// 16 bits.
    pub fn to_packed_u32_snorm(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.voxels_i16.len().div_ceil(2));
        let mut chunks = self.voxels_i16.chunks_exact(2);
        for pair in &mut chunks {
            let lo = pair[0] as u16 as u32;
            let hi = pair[1] as u16 as u32;
            out.push(lo | (hi << 16));
        }
        if let Some(&last) = chunks.remainder().first() {
            let lo = last as u16 as u32;
            out.push(lo);
        }
        out
    }

    /// Evaluates the local signed distance (in meters) at `local_pos` via trilinear interpolation
    /// using the exact GPU `dequantize_snorm16_unit(v) * max_distance_m` (`unpack2x16snorm`)
    /// formula.
    ///
    /// Coordinates inside `[bounds_min, bounds_max]` are clamped to voxel cell centers; points
    /// outside `[bounds_min, bounds_max]` combine the Euclidean distance to the padded AABB
    /// (`outside_dist`) with `max(inside_dist, 0.0)` in quadrature
    /// (`sqrt(outside_dist^2 + inner^2)`), yielding a Lipschitz-safe conservative lower bound
    /// that is continuous across every AABB face.
    pub fn sample_trilinear(&self, local_pos: [f32; 3]) -> f32 {
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        let nz = self.dims[2] as usize;
        if nx == 0 || ny == 0 || nz == 0 || self.voxels_i16.len() < nx * ny * nz {
            return canonicalize_zero_f32(self.max_distance_m.max(0.0));
        }

        let mut clamped = [0.0_f32; 3];
        let mut outside_sq = 0.0_f32;
        for a in 0..3 {
            let c = local_pos[a].clamp(self.bounds_min[a], self.bounds_max[a]);
            clamped[a] = c;
            let diff = local_pos[a] - c;
            outside_sq += diff * diff;
        }
        let outside_dist = outside_sq.sqrt();

        let mut i0 = [0_usize; 3];
        let mut i1 = [0_usize; 3];
        let mut frac = [0.0_f32; 3];
        for a in 0..3 {
            let extent = self.bounds_max[a] - self.bounds_min[a];
            let dim = self.dims[a] as usize;
            if extent <= 0.0 || dim <= 1 {
                i0[a] = 0;
                i1[a] = 0;
                frac[a] = 0.0;
                continue;
            }
            let u_norm = ((clamped[a] - self.bounds_min[a]) / extent).clamp(0.0, 1.0);
            let max_idx = (dim - 1) as f32;
            let g = (u_norm * (dim as f32) - 0.5).clamp(0.0, max_idx);
            let lo = (g.floor() as usize).min(dim - 1);
            let hi = (lo + 1).min(dim - 1);
            i0[a] = lo;
            i1[a] = hi;
            frac[a] = (g - (lo as f32)).clamp(0.0, 1.0);
        }

        let sample_voxel = |x: usize, y: usize, z: usize| -> f32 {
            let idx = x + y * nx + z * nx * ny;
            dequantize_snorm16_unit(self.voxels_i16[idx]) * self.max_distance_m
        };

        let d000 = sample_voxel(i0[0], i0[1], i0[2]);
        let d100 = sample_voxel(i1[0], i0[1], i0[2]);
        let d010 = sample_voxel(i0[0], i1[1], i0[2]);
        let d110 = sample_voxel(i1[0], i1[1], i0[2]);
        let d001 = sample_voxel(i0[0], i0[1], i1[2]);
        let d101 = sample_voxel(i1[0], i0[1], i1[2]);
        let d011 = sample_voxel(i0[0], i1[1], i1[2]);
        let d111 = sample_voxel(i1[0], i1[1], i1[2]);

        let fx = frac[0];
        let fy = frac[1];
        let fz = frac[2];

        let c00 = d000 + (d100 - d000) * fx;
        let c10 = d010 + (d110 - d010) * fx;
        let c01 = d001 + (d101 - d001) * fx;
        let c11 = d011 + (d111 - d011) * fx;

        let c0 = c00 + (c10 - c00) * fy;
        let c1 = c01 + (c11 - c01) * fy;

        let inside_dist = c0 + (c1 - c0) * fz;
        if outside_dist > 0.0 {
            let inner = inside_dist.max(0.0);
            canonicalize_zero_f32((outside_dist * outside_dist + inner * inner).sqrt())
        } else {
            canonicalize_zero_f32(inside_dist)
        }
    }

    /// Encodes this SDF into deterministic little-endian `.tsdf` bytes.
    pub fn encode_bytes(&self) -> AssetResult<Vec<u8>> {
        self.validate()?;
        let mut w = ByteWriter::new(".tsdf");
        for &d in &self.dims {
            w.write_u32(d);
        }
        w.write_f32_arr(&self.bounds_min)?;
        w.write_f32_arr(&self.bounds_max)?;
        w.write_f32(self.max_distance_m)?;
        w.write_bool(self.is_closed_manifold);
        w.write_u32(self.voxels_i16.len() as u32);
        for &v in &self.voxels_i16 {
            w.write_i16(v);
        }
        w.finish(TSDF_MAGIC)
    }

    /// Decodes a [`CookedMeshSdf`] from `.tsdf` bytes, validating header, dims, bounds, and
    /// voxel count before allocating.
    pub fn decode_bytes(bytes: &[u8]) -> AssetResult<Self> {
        const ART: &str = ".tsdf";
        let mut r = ByteReader::open(bytes, TSDF_MAGIC, ART)?;
        let dims = [r.read_u32()?, r.read_u32()?, r.read_u32()?];
        for (axis, &d) in dims.iter().enumerate() {
            if d == 0 || d > MAX_SDF_AXIS_DIM {
                return Err(AssetError::corrupt_cooked(
                    ART,
                    format!("SDF dims[{axis}] ({d}) must be in 1..={MAX_SDF_AXIS_DIM}"),
                ));
            }
        }
        let expected_voxels = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|v| v.checked_mul(dims[2] as usize))
            .ok_or_else(|| AssetError::corrupt_cooked(ART, "SDF voxel count overflow"))?;
        if expected_voxels > MAX_SDF_VOXELS {
            return Err(AssetError::memory_limit(
                ART,
                expected_voxels as u64,
                MAX_SDF_VOXELS as u64,
            ));
        }

        let bounds_min = r.read_f32_arr::<3>()?;
        let bounds_max = r.read_f32_arr::<3>()?;
        let max_distance_m = r.read_f32()?;
        let is_closed_manifold = r.read_bool()?;
        let voxel_count = r.read_len_capped(2, MAX_SDF_VOXELS)?;
        if voxel_count != expected_voxels {
            return Err(AssetError::corrupt_cooked(
                ART,
                format!(
                    "SDF voxel count ({voxel_count}) does not match dims product ({expected_voxels})"
                ),
            ));
        }

        let mut voxels_i16 = Vec::with_capacity(voxel_count);
        for _ in 0..voxel_count {
            voxels_i16.push(r.read_i16()?);
        }
        r.ensure_exhausted()?;

        let sdf = Self {
            dims,
            bounds_min,
            bounds_max,
            max_distance_m,
            is_closed_manifold,
            voxels_i16,
        };
        sdf.validate()?;
        Ok(sdf)
    }

    /// Atomically writes this cooked SDF to `path`.
    pub fn write_to_file(&self, path: &Path) -> AssetResult<()> {
        atomic_write_bytes(path, &self.encode_bytes()?)
    }

    /// Reads and decodes a [`CookedMeshSdf`] from `path`, enforcing [`MAX_COOKED_BYTES`].
    pub fn read_from_file(path: &Path) -> AssetResult<Self> {
        Self::decode_bytes(&read_cooked_file_bounded(path, ".tsdf")?)
    }
}

// =============================================================================
// Internal Bounds-Checked Deterministic Little-Endian Binary Codec
// =============================================================================

fn check_finite_arr<const N: usize>(
    arr: &[f32; N],
    artifact: &'static str,
    field: &'static str,
) -> AssetResult<()> {
    for &v in arr {
        if !v.is_finite() {
            return Err(AssetError::corrupt_cooked(
                artifact,
                format!("non-finite f32 in {field}"),
            ));
        }
    }
    Ok(())
}

fn check_finite_slice(
    slice: &[f32],
    artifact: &'static str,
    field: &'static str,
) -> AssetResult<()> {
    for &v in slice {
        if !v.is_finite() {
            return Err(AssetError::corrupt_cooked(
                artifact,
                format!("non-finite f32 in {field}"),
            ));
        }
    }
    Ok(())
}

/// Walks every relative path component of `norm_rel` under `root` using `symlink_metadata`,
/// rejecting any symlink component with [`AssetError::invalid_path`] and verifying the final
/// target exists as a regular file (`meta.is_file()`).
pub(crate) fn verify_no_symlink_under_root(root: &Path, norm_rel: &str) -> AssetResult<PathBuf> {
    let mut cur = root.to_path_buf();
    let mut final_meta = None;
    for segment in norm_rel.split('/') {
        cur.push(segment);
        let meta = std::fs::symlink_metadata(&cur).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                AssetError::not_found(norm_rel)
            } else {
                AssetError::io(cur.display().to_string(), err)
            }
        })?;
        if meta.file_type().is_symlink() {
            return Err(AssetError::invalid_path(
                norm_rel,
                "symlink path component inside project_root is forbidden",
            ));
        }
        final_meta = Some(meta);
    }
    let Some(meta) = final_meta else {
        return Err(AssetError::invalid_path(
            norm_rel,
            "relative path must not be empty",
        ));
    };
    if !meta.is_file() {
        return Err(AssetError::invalid_path(
            norm_rel,
            "cooked artifact target must be a regular file",
        ));
    }
    Ok(cur)
}

fn read_cooked_file_bounded(path: &Path, artifact: &'static str) -> AssetResult<Vec<u8>> {
    let label = path.display().to_string();
    let meta = std::fs::symlink_metadata(path).map_err(|err| AssetError::io(&label, err))?;
    if meta.file_type().is_symlink() {
        return Err(AssetError::invalid_path(
            &label,
            "cooked artifact path must not be a symlink",
        ));
    }
    if !meta.is_file() {
        return Err(AssetError::invalid_path(
            &label,
            "cooked artifact path must be a regular file",
        ));
    }
    let max_total = (MAX_COOKED_BYTES + COOKED_HEADER_BYTES) as u64;
    if meta.len() > max_total {
        return Err(AssetError::memory_limit(artifact, meta.len(), max_total));
    }
    let file = std::fs::File::open(path).map_err(|err| AssetError::io(&label, err))?;
    let mut bounded = file.take(max_total.saturating_add(1));
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(1024 * 1024));
    bounded
        .read_to_end(&mut bytes)
        .map_err(|err| AssetError::io(&label, err))?;
    if (bytes.len() as u64) > max_total {
        return Err(AssetError::memory_limit(
            artifact,
            bytes.len() as u64,
            max_total,
        ));
    }
    Ok(bytes)
}

struct ByteWriter {
    artifact: &'static str,
    payload: Vec<u8>,
}

impl ByteWriter {
    fn new(artifact: &'static str) -> Self {
        Self {
            artifact,
            payload: Vec::with_capacity(256),
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.payload.push(v);
    }

    fn write_bool(&mut self, v: bool) {
        self.payload.push(u8::from(v));
    }

    fn write_u16(&mut self, v: u16) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    fn write_i16(&mut self, v: i16) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    fn write_opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.write_u8(1);
                self.write_u32(x);
            }
            None => self.write_u8(0),
        }
    }

    fn write_opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(x) => {
                self.write_u8(1);
                self.write_u64(x);
            }
            None => self.write_u8(0),
        }
    }

    fn write_f32(&mut self, v: f32) -> AssetResult<()> {
        if !v.is_finite() {
            return Err(AssetError::corrupt_cooked(
                self.artifact,
                "attempted to encode non-finite f32",
            ));
        }
        let clean = canonicalize_zero_f32(v);
        self.payload.extend_from_slice(&clean.to_le_bytes());
        Ok(())
    }

    fn write_f32_arr<const N: usize>(&mut self, arr: &[f32; N]) -> AssetResult<()> {
        for &v in arr {
            self.write_f32(v)?;
        }
        Ok(())
    }

    fn write_f32_slice(&mut self, slice: &[f32]) -> AssetResult<()> {
        let len = u32::try_from(slice.len()).map_err(|_| {
            AssetError::memory_limit(self.artifact, slice.len() as u64, u64::from(u32::MAX))
        })?;
        self.write_u32(len);
        for &v in slice {
            self.write_f32(v)?;
        }
        Ok(())
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> AssetResult<()> {
        if bytes.len() > MAX_COOKED_BYTES {
            return Err(AssetError::memory_limit(
                self.artifact,
                bytes.len() as u64,
                MAX_COOKED_BYTES as u64,
            ));
        }
        self.write_u32(bytes.len() as u32);
        self.payload.extend_from_slice(bytes);
        Ok(())
    }

    fn write_str(&mut self, s: &str) -> AssetResult<()> {
        self.write_bytes(s.as_bytes())
    }

    fn write_vec_str(&mut self, items: &[String]) -> AssetResult<()> {
        let len = u32::try_from(items.len()).map_err(|_| {
            AssetError::memory_limit(self.artifact, items.len() as u64, u64::from(u32::MAX))
        })?;
        self.write_u32(len);
        for s in items {
            self.write_str(s)?;
        }
        Ok(())
    }

    fn finish(self, magic: [u8; 4]) -> AssetResult<Vec<u8>> {
        if self.payload.len() > MAX_COOKED_BYTES {
            return Err(AssetError::memory_limit(
                self.artifact,
                self.payload.len() as u64,
                MAX_COOKED_BYTES as u64,
            ));
        }
        let mut out = Vec::with_capacity(COOKED_HEADER_BYTES + self.payload.len());
        out.extend_from_slice(&magic);
        out.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }
}

struct ByteReader<'a> {
    artifact: &'static str,
    buf: &'a [u8],
    cursor: usize,
}

impl<'a> ByteReader<'a> {
    fn open(bytes: &'a [u8], expected_magic: [u8; 4], artifact: &'static str) -> AssetResult<Self> {
        if bytes.len() < COOKED_HEADER_BYTES {
            return Err(AssetError::corrupt_cooked(
                artifact,
                format!("truncated header ({} bytes < 16)", bytes.len()),
            ));
        }
        if bytes[..4] != expected_magic {
            return Err(AssetError::corrupt_cooked(
                artifact,
                "magic header mismatch",
            ));
        }
        let mut ver_arr = [0u8; 4];
        ver_arr.copy_from_slice(&bytes[4..8]);
        let version = u32::from_le_bytes(ver_arr);
        if version != COOKED_FORMAT_VERSION {
            return Err(AssetError::corrupt_cooked(
                artifact,
                format!(
                    "unsupported cooked format version {version} (expected {COOKED_FORMAT_VERSION})"
                ),
            ));
        }
        let mut len_arr = [0u8; 8];
        len_arr.copy_from_slice(&bytes[8..16]);
        let payload_len = u64::from_le_bytes(len_arr);
        if payload_len > MAX_COOKED_BYTES as u64 {
            return Err(AssetError::memory_limit(
                artifact,
                payload_len,
                MAX_COOKED_BYTES as u64,
            ));
        }
        let payload_slice = &bytes[COOKED_HEADER_BYTES..];
        if payload_slice.len() as u64 != payload_len {
            return Err(AssetError::corrupt_cooked(
                artifact,
                format!(
                    "payload byte length ({}) does not match header declaration ({payload_len})",
                    payload_slice.len()
                ),
            ));
        }
        Ok(Self {
            artifact,
            buf: payload_slice,
            cursor: 0,
        })
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }

    fn take(&mut self, n: usize) -> AssetResult<&'a [u8]> {
        if self.remaining() < n {
            return Err(AssetError::corrupt_cooked(
                self.artifact,
                "unexpected EOF while decoding cooked payload",
            ));
        }
        let slice = &self.buf[self.cursor..self.cursor + n];
        self.cursor += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> AssetResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_bool(&mut self) -> AssetResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(AssetError::corrupt_cooked(
                self.artifact,
                format!("invalid boolean byte {other}"),
            )),
        }
    }

    fn read_u16(&mut self) -> AssetResult<u16> {
        let mut arr = [0u8; 2];
        arr.copy_from_slice(self.take(2)?);
        Ok(u16::from_le_bytes(arr))
    }

    fn read_i16(&mut self) -> AssetResult<i16> {
        let mut arr = [0u8; 2];
        arr.copy_from_slice(self.take(2)?);
        Ok(i16::from_le_bytes(arr))
    }

    fn read_u32(&mut self) -> AssetResult<u32> {
        let mut arr = [0u8; 4];
        arr.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(arr))
    }

    fn read_u64(&mut self) -> AssetResult<u64> {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(arr))
    }

    fn read_opt_u32(&mut self) -> AssetResult<Option<u32>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u32()?)),
            other => Err(AssetError::corrupt_cooked(
                self.artifact,
                format!("invalid Option<u32> tag {other}"),
            )),
        }
    }

    fn read_opt_u64(&mut self) -> AssetResult<Option<u64>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u64()?)),
            other => Err(AssetError::corrupt_cooked(
                self.artifact,
                format!("invalid Option<u64> tag {other}"),
            )),
        }
    }

    fn read_len(&mut self, min_elem_bytes: usize) -> AssetResult<usize> {
        let count = self.read_u32()? as usize;
        let min_needed = count.checked_mul(min_elem_bytes.max(1)).ok_or_else(|| {
            AssetError::corrupt_cooked(self.artifact, "decoded element count overflow")
        })?;
        if min_needed > self.remaining() {
            return Err(AssetError::corrupt_cooked(
                self.artifact,
                format!(
                    "declared count {count} ({min_needed} bytes min) exceeds remaining buffer ({} bytes)",
                    self.remaining()
                ),
            ));
        }
        Ok(count)
    }

    fn read_len_capped(&mut self, min_elem_bytes: usize, max_items: usize) -> AssetResult<usize> {
        let count = self.read_len(min_elem_bytes)?;
        if count > max_items {
            return Err(AssetError::corrupt_cooked(
                self.artifact,
                format!("declared count {count} exceeds hard item cap ({max_items})"),
            ));
        }
        Ok(count)
    }

    fn read_f32(&mut self) -> AssetResult<f32> {
        let mut arr = [0u8; 4];
        arr.copy_from_slice(self.take(4)?);
        let v = f32::from_le_bytes(arr);
        if !v.is_finite() {
            return Err(AssetError::corrupt_cooked(
                self.artifact,
                "decoded non-finite f32 in cooked binary",
            ));
        }
        Ok(canonicalize_zero_f32(v))
    }

    fn read_f32_arr<const N: usize>(&mut self) -> AssetResult<[f32; N]> {
        let mut out = [0.0_f32; N];
        for slot in &mut out {
            *slot = self.read_f32()?;
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self) -> AssetResult<Vec<f32>> {
        let count = self.read_len(4)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }

    fn read_byte_vec(&mut self) -> AssetResult<Vec<u8>> {
        let len = self.read_u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn read_str(&mut self) -> AssetResult<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes)
            .map_err(|_| AssetError::corrupt_cooked(self.artifact, "invalid UTF-8 string"))?;
        Ok(s.to_owned())
    }

    fn read_vec_str(&mut self) -> AssetResult<Vec<String>> {
        // All cooked string lists hold non-empty UTF-8 symbol names (`4 B` len + `>= 1 B` data)
        // and are hard-capped at `MAX_STR_VEC_ITEMS` to prevent 6x heap amplification.
        let count = self.read_len_capped(5, MAX_STR_VEC_ITEMS)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_str()?);
        }
        Ok(out)
    }

    fn ensure_exhausted(&self) -> AssetResult<()> {
        if self.remaining() != 0 {
            return Err(AssetError::corrupt_cooked(
                self.artifact,
                format!(
                    "{} trailing unexpected byte(s) in cooked binary",
                    self.remaining()
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::AssetErrorCode;
    use crate::qoa::{
        QOA_FRAME_SAMPLES, QOA_HEADER_BYTES, decode_qoa_frame_at, qoa_frame_byte_size,
        qoa_seek_frame_offset, test_support::encode_test_qoa,
    };

    fn pcm_bytes_from_i16(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn cooked_audio_pcm16_mono_exact_decode() {
        let samples = [0_i16, 16_384, -16_384, -32_768, 32_767];
        let audio = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 1,
            total_frames: samples.len() as u64,
            duration_s: (samples.len() as f32) / (CANONICAL_AUDIO_SAMPLE_RATE as f32),
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Pcm16,
            payload: pcm_bytes_from_i16(&samples),
        };

        assert_eq!(audio.decode_pcm_i16().unwrap(), samples);

        let stereo = audio.decode_stereo_f32().unwrap();
        assert_eq!(stereo.len(), samples.len());
        assert_eq!(stereo[0][0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(stereo[0][1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(stereo[1], [0.5, 0.5]);
        assert_eq!(stereo[2], [-0.5, -0.5]);
        assert_eq!(stereo[3], [-1.0, -1.0]);
        assert!((stereo[4][0] - (32_767.0 / 32_768.0)).abs() < 1e-7);
        assert_eq!(stereo[4][0], stereo[4][1]);
    }

    #[test]
    fn cooked_audio_pcm16_stereo_and_4ch_deterministic_fold_down() {
        // Stereo: exact pass-through.
        let stereo_samples = [16_384_i16, -8_192, -32_768, 0];
        let stereo_audio = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: 2,
            duration_s: 2.0 / 48_000.0,
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Pcm16,
            payload: pcm_bytes_from_i16(&stereo_samples),
        };
        assert_eq!(
            stereo_audio.decode_stereo_f32().unwrap(),
            vec![[0.5, -0.25], [-1.0, 0.0]]
        );

        // 4-channel: even (0, 2) -> left, odd (1, 3) -> right, clamped to [-1.0, 1.0].
        let quad_samples = [
            16_384_i16, 8_192, 8_192,
            -16_384, // frame 0: L = 0.5 + 0.25 = 0.75, R = 0.25 - 0.5 = -0.25
            24_576, -24_576, 24_576, -24_576, // frame 1: L = 1.5 -> 1.0, R = -1.5 -> -1.0
        ];
        let quad_audio = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 4,
            total_frames: 2,
            duration_s: 2.0 / 48_000.0,
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Pcm16,
            payload: pcm_bytes_from_i16(&quad_samples),
        };
        assert_eq!(
            quad_audio.decode_stereo_f32().unwrap(),
            vec![[0.75, -0.25], [1.0, -1.0]]
        );
    }

    #[test]
    fn cooked_audio_qoa_decode_and_o1_seek_under_runtime_build() {
        let frames = 520usize;
        let channels = 2u16;
        let mut src = Vec::with_capacity(frames * usize::from(channels));
        for f in 0..frames {
            let t = (f as f32) / (CANONICAL_AUDIO_SAMPLE_RATE as f32);
            let l = ((2.0 * core::f32::consts::PI * 440.0 * t).sin() * 16_000.0) as i16;
            let r = ((2.0 * core::f32::consts::PI * 880.0 * t).sin() * 10_000.0) as i16;
            src.push(l);
            src.push(r);
        }
        let qoa_bytes = encode_test_qoa(&src, channels, CANONICAL_AUDIO_SAMPLE_RATE);

        let audio = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels,
            total_frames: frames as u64,
            duration_s: (frames as f32) / (CANONICAL_AUDIO_SAMPLE_RATE as f32),
            loop_start_frame: Some(256),
            loop_end_frame: Some(512),
            encoding: AudioEncoding::Qoa,
            payload: qoa_bytes,
        };

        let pcm = audio.decode_pcm_i16().unwrap();
        assert_eq!(pcm.len(), frames * usize::from(channels));

        let stereo = audio.decode_stereo_f32().unwrap();
        assert_eq!(stereo.len(), frames);
        for (f, &[l, r]) in stereo.iter().enumerate() {
            assert_eq!(l, pcm_i16_to_f32(pcm[f * 2]));
            assert_eq!(r, pcm_i16_to_f32(pcm[f * 2 + 1]));
        }

        // Verify public O(1) QOA seeker directly on CookedAudio.payload.
        let target = 300_u64;
        let (byte_off, sample_in_frame) = qoa_seek_frame_offset(&audio.payload, target).unwrap();
        assert_eq!(
            byte_off,
            QOA_HEADER_BYTES
                + ((target as usize) / QOA_FRAME_SAMPLES)
                    * qoa_frame_byte_size(channels, QOA_FRAME_SAMPLES)
        );
        let (ch, sr, frame_pcm) = decode_qoa_frame_at(&audio.payload, byte_off).unwrap();
        assert_eq!(ch, channels);
        assert_eq!(sr, CANONICAL_AUDIO_SAMPLE_RATE);
        assert_eq!(frame_pcm[sample_in_frame * 2], pcm[(target as usize) * 2]);
        assert_eq!(
            frame_pcm[sample_in_frame * 2 + 1],
            pcm[(target as usize) * 2 + 1]
        );
    }

    #[test]
    fn cooked_audio_decode_cap_enforcement_without_oom() {
        // 1. Custom cap helpers reject small valid clips deterministically.
        let small = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: 16,
            duration_s: 16.0 / 48_000.0,
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Pcm16,
            payload: vec![0u8; 64],
        };
        let err_pcm = small.decode_pcm_i16_with_max_samples(16).unwrap_err();
        assert_eq!(err_pcm.error_code(), AssetErrorCode::ErrAssetMemoryLimit);
        assert_eq!(err_pcm.code(), "ERR_ASSET_MEMORY_LIMIT");

        let err_stereo = small.decode_stereo_f32_with_max_frames(8).unwrap_err();
        assert_eq!(err_stereo.error_code(), AssetErrorCode::ErrAssetMemoryLimit);
        assert_eq!(err_stereo.code(), "ERR_ASSET_MEMORY_LIMIT");

        // 2. Crafted QOA metadata claiming > MAX_RUNTIME_DECODED_AUDIO_FRAMES fails BEFORE allocation.
        let huge_qoa = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: MAX_RUNTIME_DECODED_AUDIO_FRAMES + 1,
            duration_s: 200.0,
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Qoa,
            payload: Vec::new(),
        };
        let err_huge_pcm = huge_qoa.decode_pcm_i16().unwrap_err();
        assert_eq!(
            err_huge_pcm.error_code(),
            AssetErrorCode::ErrAssetMemoryLimit
        );
        let err_huge_stereo = huge_qoa.decode_stereo_f32().unwrap_err();
        assert_eq!(
            err_huge_stereo.error_code(),
            AssetErrorCode::ErrAssetMemoryLimit
        );

        // 3. Multi-channel QOA within MAX_RUNTIME_DECODED_AUDIO_FRAMES but exceeding
        //    MAX_RUNTIME_DECODED_AUDIO_SAMPLES (e.g. 5M frames * 4 ch = 20M > 16M) fails cleanly.
        let huge_4ch = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 4,
            total_frames: 5 * 1024 * 1024,
            duration_s: 110.0,
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Qoa,
            payload: Vec::new(),
        };
        assert_eq!(
            huge_4ch.decode_pcm_i16().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetMemoryLimit
        );
        assert_eq!(
            huge_4ch.decode_stereo_f32().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetMemoryLimit
        );
    }

    #[test]
    fn cooked_audio_truncated_qoa_within_cap_fails_before_stereo_prealloc() {
        // 24-byte QOA payload claiming 8_388_608 stereo frames (exact cap boundary).
        let mut truncated = Vec::with_capacity(24);
        truncated.extend_from_slice(&crate::qoa::QOA_MAGIC);
        truncated.extend_from_slice(&8_388_608_u32.to_be_bytes());
        truncated.push(2); // channels
        truncated.extend_from_slice(&[0x00, 0xBB, 0x80]); // 48_000 Hz
        truncated.extend_from_slice(&(QOA_FRAME_SAMPLES as u16).to_be_bytes());
        truncated
            .extend_from_slice(&(qoa_frame_byte_size(2, QOA_FRAME_SAMPLES) as u16).to_be_bytes());
        truncated.extend_from_slice(&[0u8; 8]);
        assert_eq!(truncated.len(), 24);

        let audio = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: 8_388_608,
            duration_s: 8_388_608.0 / (CANONICAL_AUDIO_SAMPLE_RATE as f32),
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Qoa,
            payload: truncated,
        };

        let err = audio.decode_stereo_f32().unwrap_err();
        assert_eq!(err.error_code(), AssetErrorCode::ErrAssetCorruptCooked);
    }

    #[cfg(feature = "ktx2-zstd")]
    #[test]
    fn ktx2_zstd_decode_round_trip_and_corrupt_oversize_rejection() {
        // Build a valid 2-mip Zstd KTX2 container (4x4 base mip + 2x2 mip 1) with DFD and KVD.
        let mip0: Vec<u8> = (0..(4 * 4 * 4))
            .map(|i| (i as u8).wrapping_mul(7))
            .collect();
        let mip1: Vec<u8> = (0..(2 * 2 * 4))
            .map(|i| (i as u8).wrapping_mul(13).wrapping_add(5))
            .collect();
        let comp0 = zstd::bulk::compress(&mip0, 3).expect("compress mip0");
        let comp1 = zstd::bulk::compress(&mip1, 3).expect("compress mip1");

        let dfd = [0xAA_u8; 44];
        let kvd = b"\x05\x00\x00\x00k\x00v\x00\x00\x00\x00\x00";

        let build_zstd_ktx2 = |levels: &[(&[u8], u64)], scheme: u32| -> Vec<u8> {
            let level_count = levels.len();
            let index_end = Ktx2HeaderSummary::HEADER_SIZE + level_count * 24;
            let dfd_off = index_end;
            let kvd_off = (dfd_off + dfd.len()).div_ceil(4) * 4;
            let mut cursor = (kvd_off + kvd.len()).div_ceil(4) * 4;
            let mut entries = vec![(0u64, 0u64, 0u64); level_count];
            for idx in (0..level_count).rev() {
                cursor = cursor.div_ceil(4) * 4;
                entries[idx] = (cursor as u64, levels[idx].0.len() as u64, levels[idx].1);
                cursor += levels[idx].0.len();
            }

            let mut out = vec![0u8; Ktx2HeaderSummary::HEADER_SIZE];
            out[..12].copy_from_slice(&KTX2_IDENTIFIER);
            out[12..16].copy_from_slice(&43_u32.to_le_bytes()); // VK_FORMAT_R8G8B8A8_SRGB
            out[16..20].copy_from_slice(&1_u32.to_le_bytes());
            out[20..24].copy_from_slice(&4_u32.to_le_bytes());
            out[24..28].copy_from_slice(&4_u32.to_le_bytes());
            out[36..40].copy_from_slice(&1_u32.to_le_bytes());
            out[40..44].copy_from_slice(&(level_count as u32).to_le_bytes());
            out[44..48].copy_from_slice(&scheme.to_le_bytes());
            out[48..52].copy_from_slice(&(dfd_off as u32).to_le_bytes());
            out[52..56].copy_from_slice(&(dfd.len() as u32).to_le_bytes());
            out[56..60].copy_from_slice(&(kvd_off as u32).to_le_bytes());
            out[60..64].copy_from_slice(&(kvd.len() as u32).to_le_bytes());

            for &(off, len, uncomp) in &entries {
                out.extend_from_slice(&off.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&uncomp.to_le_bytes());
            }
            out.resize(dfd_off, 0);
            out.extend_from_slice(&dfd);
            out.resize(kvd_off, 0);
            out.extend_from_slice(kvd);
            for idx in (0..level_count).rev() {
                out.resize(entries[idx].0 as usize, 0);
                out.extend_from_slice(levels[idx].0);
            }
            out
        };

        let zstd_ktx2 = build_zstd_ktx2(
            &[(&comp0, mip0.len() as u64), (&comp1, mip1.len() as u64)],
            KTX2_SUPERCOMPRESSION_ZSTD,
        );

        // 1. Round-trip decompression to uncompressed KTX2 preserves header, DFD, KVD, and exact mip bytes.
        let decoded = decode_ktx2_zstd_to_uncompressed(&zstd_ktx2).expect("decode Zstd KTX2");
        let hdr = Ktx2HeaderSummary::parse_bytes(&decoded).expect("parse decoded header");
        assert_eq!(hdr.supercompression_scheme, KTX2_SUPERCOMPRESSION_NONE);
        assert_eq!(hdr.pixel_width, 4);
        assert_eq!(hdr.pixel_height, 4);
        assert_eq!(hdr.level_count, 2);

        let read_u32 = |buf: &[u8], off: usize| -> u32 {
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
        };
        let read_u64 = |buf: &[u8], off: usize| -> u64 {
            u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
        };
        let dec_dfd_off = read_u32(&decoded, 48) as usize;
        let dec_dfd_len = read_u32(&decoded, 52) as usize;
        assert_eq!(&decoded[dec_dfd_off..dec_dfd_off + dec_dfd_len], &dfd);
        let dec_kvd_off = read_u32(&decoded, 56) as usize;
        let dec_kvd_len = read_u32(&decoded, 60) as usize;
        assert_eq!(&decoded[dec_kvd_off..dec_kvd_off + dec_kvd_len], kvd);
        assert_eq!(read_u64(&decoded, 64), 0);
        assert_eq!(read_u64(&decoded, 72), 0);

        let l0_off = read_u64(&decoded, 80) as usize;
        let l0_len = read_u64(&decoded, 88) as usize;
        let l0_uncomp = read_u64(&decoded, 96) as usize;
        assert_eq!(l0_len, mip0.len());
        assert_eq!(l0_uncomp, mip0.len());
        assert_eq!(&decoded[l0_off..l0_off + l0_len], &mip0);

        let l1_off = read_u64(&decoded, 104) as usize;
        let l1_len = read_u64(&decoded, 112) as usize;
        let l1_uncomp = read_u64(&decoded, 120) as usize;
        assert_eq!(l1_len, mip1.len());
        assert_eq!(l1_uncomp, mip1.len());
        assert_eq!(&decoded[l1_off..l1_off + l1_len], &mip1);

        // 2. Already-uncompressed KTX2 passes through identically.
        let passthrough = decode_ktx2_zstd_to_uncompressed(&decoded).expect("uncompressed pass");
        assert_eq!(passthrough, decoded);

        // 3. Non-Zstd supercompression (BasisLZ) rejected with ERR_ASSET_CORRUPT_COOKED.
        let basis_ktx2 = build_zstd_ktx2(
            &[(&comp0, mip0.len() as u64)],
            KTX2_SUPERCOMPRESSION_BASIS_LZ,
        );
        assert_eq!(
            decode_ktx2_zstd_to_uncompressed(&basis_ktx2)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // 4. Oversize stream exceeding declared uncompressedByteLength is caught by Read::take(expected + 1).
        let oversize_stream = build_zstd_ktx2(
            &[
                (&comp0, (mip0.len() - 1) as u64),
                (&comp1, mip1.len() as u64),
            ],
            KTX2_SUPERCOMPRESSION_ZSTD,
        );
        assert_eq!(
            decode_ktx2_zstd_to_uncompressed(&oversize_stream)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // 5. Declared uncompressedByteLength > MAX_COOKED_BYTES is rejected with ERR_ASSET_MEMORY_LIMIT.
        let oom_bomb = build_zstd_ktx2(
            &[(&comp0, (MAX_COOKED_BYTES as u64) + 1)],
            KTX2_SUPERCOMPRESSION_ZSTD,
        );
        assert_eq!(
            decode_ktx2_zstd_to_uncompressed(&oom_bomb)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetMemoryLimit
        );

        // 6. Corrupt Zstd payload bytes rejected with ERR_ASSET_CORRUPT_COOKED.
        let corrupt_payload = build_zstd_ktx2(
            &[(b"NOT_A_VALID_ZSTD_FRAME", mip0.len() as u64)],
            KTX2_SUPERCOMPRESSION_ZSTD,
        );
        assert_eq!(
            decode_ktx2_zstd_to_uncompressed(&corrupt_payload)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // 7. Zero byteLength level entry rejected up front with ERR_ASSET_CORRUPT_COOKED.
        let mut zero_len_ktx2 = zstd_ktx2.clone();
        zero_len_ktx2[88..96].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            decode_ktx2_zstd_to_uncompressed(&zero_len_ktx2)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // 8. Overlapping level byteOffset (< level_index_end) rejected up front.
        let mut overlap_ktx2 = zstd_ktx2.clone();
        overlap_ktx2[80..88].copy_from_slice(&16u64.to_le_bytes());
        assert_eq!(
            decode_ktx2_zstd_to_uncompressed(&overlap_ktx2)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );
    }

    #[cfg(feature = "ingest")]
    #[test]
    fn ktx2_zstd_decode_matches_ingest_uncompressed_encoder() {
        use crate::ingest::texture::encode_rgba_to_ktx2;
        use crate::options::TextureColorSpace;

        let mut rgba = Vec::with_capacity(8 * 8 * 4);
        for y in 0..8u8 {
            for x in 0..8u8 {
                rgba.extend_from_slice(&[x * 32, y * 32, (x ^ y) * 32, 255]);
            }
        }
        let (uncompressed, mips_u) =
            encode_rgba_to_ktx2(8, 8, &rgba, TextureColorSpace::Srgb, true, true)
                .expect("encode uncompressed KTX2");
        let (zstd_ktx2, mips_z) =
            encode_rgba_to_ktx2(8, 8, &rgba, TextureColorSpace::Srgb, true, false)
                .expect("encode Zstd KTX2");
        assert_eq!(mips_u, mips_z);

        let decoded =
            decode_ktx2_zstd_to_uncompressed(&zstd_ktx2).expect("decode real ingest Zstd KTX2");
        assert_eq!(decoded, uncompressed);
    }

    #[test]
    fn cooked_mesh_sdf_snorm16_unpack2x16snorm_parity_even_and_odd() {
        // Verify exact WGSL `unpack2x16snorm` clamping and quantization edge cases.
        assert_eq!(quantize_distance_snorm16(0.0, 2.0), 0);
        assert_eq!(quantize_distance_snorm16(-0.0, 2.0), 0);
        assert_eq!(quantize_distance_snorm16(2.0, 2.0), 32_767);
        assert_eq!(quantize_distance_snorm16(5.0, 2.0), 32_767);
        assert_eq!(quantize_distance_snorm16(-2.0, 2.0), -32_767);
        assert_eq!(quantize_distance_snorm16(-5.0, 2.0), -32_767);
        assert_eq!(quantize_distance_snorm16(f32::NAN, 2.0), 0);
        assert_eq!(quantize_distance_snorm16(1.0, 0.0), 0);
        assert_eq!(dequantize_snorm16_unit(-32_768), -1.0);
        assert_eq!(dequantize_snorm16_unit(-32_767), -1.0);
        assert_eq!(dequantize_snorm16_unit(32_767), 1.0);
        assert_eq!(dequantize_snorm16_unit(0).to_bits(), 0.0_f32.to_bits());

        // 1. Even voxel count (2 x 2 x 2 = 8 voxels)
        let max_d = 4.0_f32;
        let even_voxels = vec![
            quantize_distance_snorm16(-2.0, max_d),
            quantize_distance_snorm16(-1.0, max_d),
            quantize_distance_snorm16(-0.25, max_d),
            quantize_distance_snorm16(0.0, max_d),
            quantize_distance_snorm16(0.5, max_d),
            quantize_distance_snorm16(1.25, max_d),
            quantize_distance_snorm16(3.0, max_d),
            quantize_distance_snorm16(4.0, max_d),
        ];
        let even_sdf = CookedMeshSdf {
            dims: [2, 2, 2],
            bounds_min: [-1.0, -1.0, -1.0],
            bounds_max: [1.0, 1.0, 1.0],
            max_distance_m: max_d,
            is_closed_manifold: true,
            voxels_i16: even_voxels.clone(),
        };
        let packed_even = even_sdf.to_packed_u32_snorm();
        assert_eq!(packed_even.len(), 4);

        let mut gpu_decoded_even = Vec::with_capacity(8);
        for &word in &packed_even {
            let pair = decode_packed_u32_snorm(word);
            gpu_decoded_even.push(pair[0] * max_d);
            gpu_decoded_even.push(pair[1] * max_d);
        }

        // Sample exact voxel centers and assert bit-exact parity with WGSL `unpack2x16snorm` decode.
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let idx = x + y * 2 + z * 4;
                    let center = [
                        -1.0 + (x as f32 + 0.5) * 1.0,
                        -1.0 + (y as f32 + 0.5) * 1.0,
                        -1.0 + (z as f32 + 0.5) * 1.0,
                    ];
                    let cpu_val = even_sdf.sample_trilinear(center);
                    assert_eq!(
                        cpu_val.to_bits(),
                        gpu_decoded_even[idx].to_bits(),
                        "voxel ({x},{y},{z}) CPU sample_trilinear must match unpack2x16snorm bit-for-bit"
                    );
                }
            }
        }

        // Verify midpoint trilinear interpolation matches manual trilinear of `decode_packed_u32_snorm` values.
        let mid_cpu = even_sdf.sample_trilinear([0.0, 0.0, 0.0]);
        let mid_gpu = gpu_decoded_even.iter().sum::<f32>() / 8.0;
        assert!((mid_cpu - mid_gpu).abs() < 1e-6);

        // Verify outside-AABB point uses conservative quadrature lower bound `sqrt(outside^2 + inner^2)`.
        let corner_boundary = even_sdf.sample_trilinear([1.0, 1.0, 1.0]);
        let outside_pt = even_sdf.sample_trilinear([4.0, 5.0, 1.0]); // delta = (3, 4, 0) -> outside_dist = 5.0
        let expected_quad = (5.0_f32 * 5.0 + corner_boundary.max(0.0).powi(2)).sqrt();
        assert!((outside_pt - expected_quad).abs() < 1e-5);

        // 2. Odd voxel count (3 x 3 x 1 = 9 voxels -> 5 packed u32 words, high 16 bits of last word == 0).
        let odd_voxels: Vec<i16> = vec![-32_767, -16_384, -1, 0, 1, 8_192, 16_384, 24_576, 32_767];
        let odd_sdf = CookedMeshSdf {
            dims: [3, 3, 1],
            bounds_min: [0.0, 0.0, -0.5],
            bounds_max: [3.0, 3.0, 0.5],
            max_distance_m: 2.0,
            is_closed_manifold: true,
            voxels_i16: odd_voxels,
        };
        let packed_odd = odd_sdf.to_packed_u32_snorm();
        assert_eq!(packed_odd.len(), 5);
        assert_eq!(decode_packed_u32_snorm(packed_odd[4])[1], 0.0);
        for y in 0..3 {
            for x in 0..3 {
                let idx = x + y * 3;
                let pair = decode_packed_u32_snorm(packed_odd[idx / 2]);
                let gpu_d = pair[idx % 2] * odd_sdf.max_distance_m;
                let cpu_d = odd_sdf.sample_trilinear([x as f32 + 0.5, y as f32 + 0.5, 0.0]);
                assert_eq!(cpu_d.to_bits(), gpu_d.to_bits());
            }
        }
    }

    #[test]
    fn cooked_mesh_sdf_round_trip_and_corrupt_rejection() {
        let sdf = CookedMeshSdf {
            dims: [2, 3, 2],
            bounds_min: [-0.0, -1.0, -2.0],
            bounds_max: [1.0, 2.0, 3.0],
            max_distance_m: 6.0,
            is_closed_manifold: false,
            voxels_i16: vec![0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100],
        };
        let bytes = sdf.encode_bytes().unwrap();
        assert_eq!(&bytes[..4], &TSDF_MAGIC);
        let rt = CookedMeshSdf::decode_bytes(&bytes).unwrap();
        assert_eq!(rt.bounds_min[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(rt.dims, sdf.dims);
        assert_eq!(rt.bounds_max, sdf.bounds_max);
        assert_eq!(rt.max_distance_m, sdf.max_distance_m);
        assert_eq!(rt.is_closed_manifold, sdf.is_closed_manifold);
        assert_eq!(rt.voxels_i16, sdf.voxels_i16);

        // Corrupt magic
        let mut bad_magic = bytes.clone();
        bad_magic[..4].copy_from_slice(b"BAD!");
        assert_eq!(
            CookedMeshSdf::decode_bytes(&bad_magic)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // Unsupported version
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(
            CookedMeshSdf::decode_bytes(&bad_ver)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // Truncated payload
        assert_eq!(
            CookedMeshSdf::decode_bytes(&bytes[..bytes.len() - 2])
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // Oversized header OOM rejection -> ERR_ASSET_MEMORY_LIMIT
        let mut oom_hdr = Vec::new();
        oom_hdr.extend_from_slice(&TSDF_MAGIC);
        oom_hdr.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        oom_hdr.extend_from_slice(&((MAX_COOKED_BYTES as u64) + 1).to_le_bytes());
        assert_eq!(
            CookedMeshSdf::decode_bytes(&oom_hdr)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetMemoryLimit
        );

        // NaN bounds, inverted bounds, non-positive max_distance_m, zero/oversize dims, mismatched voxel len
        let mut nan_sdf = rt.clone();
        nan_sdf.bounds_min[1] = f32::NAN;
        assert_eq!(
            nan_sdf.encode_bytes().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        let mut inv_sdf = rt.clone();
        inv_sdf.bounds_min[0] = inv_sdf.bounds_max[0];
        assert_eq!(
            inv_sdf.encode_bytes().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        let mut bad_maxd = rt.clone();
        bad_maxd.max_distance_m = 0.0;
        assert_eq!(
            bad_maxd.encode_bytes().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        let mut zero_dim = rt.clone();
        zero_dim.dims = [0, 2, 2];
        assert_eq!(
            zero_dim.encode_bytes().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        let mut oversize_dim = rt.clone();
        oversize_dim.dims = [MAX_SDF_AXIS_DIM + 1, 1, 1];
        assert_eq!(
            oversize_dim.encode_bytes().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        let mut bad_len = rt.clone();
        bad_len.voxels_i16.pop();
        assert_eq!(
            bad_len.encode_bytes().unwrap_err().error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );

        // Corrupt dims on wire (oversize dim=64) must fail before allocating
        let mut bad_wire_dims = bytes.clone();
        bad_wire_dims[COOKED_HEADER_BYTES..COOKED_HEADER_BYTES + 4]
            .copy_from_slice(&64_u32.to_le_bytes());
        assert_eq!(
            CookedMeshSdf::decode_bytes(&bad_wire_dims)
                .unwrap_err()
                .error_code(),
            AssetErrorCode::ErrAssetCorruptCooked
        );
    }

    #[test]
    fn cooked_mesh_sdf_exterior_distance_is_conservative_lower_bound_and_continuous() {
        // Analytic unit sphere (radius 1.0) inside padded AABB [-1.2, 1.2]^3.
        let dim = 16_usize;
        let bounds_min = [-1.2_f32; 3];
        let bounds_max = [1.2_f32; 3];
        let extent = bounds_max[0] - bounds_min[0];
        let voxel_size = extent / (dim as f32);
        let max_distance_m = (3.0_f32 * extent * extent).sqrt();

        let mut voxels_i16 = Vec::with_capacity(dim * dim * dim);
        for z in 0..dim {
            let pz = bounds_min[2] + (z as f32 + 0.5) * voxel_size;
            for y in 0..dim {
                let py = bounds_min[1] + (y as f32 + 0.5) * voxel_size;
                for x in 0..dim {
                    let px = bounds_min[0] + (x as f32 + 0.5) * voxel_size;
                    let analytic = (px * px + py * py + pz * pz).sqrt() - 1.0;
                    voxels_i16.push(quantize_distance_snorm16(analytic, max_distance_m));
                }
            }
        }

        let sdf = CookedMeshSdf {
            dims: [dim as u32; 3],
            bounds_min,
            bounds_max,
            max_distance_m,
            is_closed_manifold: true,
            voxels_i16,
        };

        // Off-axis exterior queries must never overestimate the true analytic sphere distance.
        for p in [
            [3.0_f32, 1.2, 0.0],
            [2.4, 2.4, 0.0],
            [2.5, -1.8, 1.9],
            [-3.5, 0.0, 0.0],
        ] {
            let true_analytic = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0;
            let sampled = sdf.sample_trilinear(p);
            assert!(
                sampled > 0.0,
                "exterior point {p:?} must be strictly positive, got {sampled}"
            );
            assert!(
                sampled <= true_analytic + voxel_size,
                "off-axis exterior sample {sampled} at {p:?} exceeded true_analytic ({true_analytic}) + voxel_tol ({voxel_size})"
            );
        }

        // Continuity across the +X AABB face (`x = 1.2`).
        let on_face = sdf.sample_trilinear([1.2, 0.4, -0.3]);
        let just_out = sdf.sample_trilinear([1.2 + 1e-4, 0.4, -0.3]);
        let just_in = sdf.sample_trilinear([1.2 - 1e-4, 0.4, -0.3]);
        assert!(
            (just_out - on_face).abs() < 1e-3,
            "discontinuity across AABB face going outward: on_face={on_face}, just_out={just_out}"
        );
        assert!(
            (on_face - just_in).abs() < 1e-3,
            "discontinuity across AABB face going inward: on_face={on_face}, just_in={just_in}"
        );
    }
}
