//! Deterministic Argus diagnostic overlays (`Set-of-Mark`, physics colliders, velocity vectors,
//! navigation mesh wireframes and active paths),
//! 12-edge homogeneous near-plane clipping & off-screen culling, procedural collider proxy mesh
//! builders, and the portable [`ArgusOverlayPass`] GPU renderer (`PASS_ARGUS_OVERLAY`).
//!
//! # Zero Intra-Frame `glyphon` Clobbering Contract
//! [`ArgusOverlayPass`] shares [`UiPassRenderer`]'s bundled Noto Mono `FontSystem`, `SwashCache`,
//! `Viewport`, `TextAtlas`, and `Cache` while owning its **own dedicated `glyphon::TextRenderer`**.
//! Both passes execute `prepare()` strictly pre-pass before any `RenderPass` opens and defer
//! `TextAtlas::trim()` until after command submission, guaranteeing simultaneous HUD UI text and
//! Set-of-Mark badges never clobber each other's vertex buffers or atlas glyphs.

use core::f32::consts::{FRAC_PI_2, PI, TAU};
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tethys_assets::{CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex};
use tethys_core::math::{Mat4, Quat, Vec2, Vec3, Vec4, canonicalize_zero_f32};
use tethys_ecs::EntityId;
use tethys_sim::{ColliderFlags, StaticColliderSpec3D};

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::pipeline::ui::UiPassRenderer;
use crate::pipeline::uniforms::output_needs_srgb_encode_flag;
use crate::scene::{DynamicSlicePacker, GpuVertex, GrowableGpuBuffer};

/// WGSL source for the portable Argus overlay shader (`shaders/argus_overlay.wgsl`).
pub const ARGUS_OVERLAY_SHADER_WGSL: &str = include_str!("shaders/argus_overlay.wgsl");

/// Default screen-space thick wireframe stroke width in physical pixels (`2.0` px).
pub const DEFAULT_OVERLAY_STROKE_WIDTH_PX: f32 = 2.0;

/// Exact sRGB-intended RGBA color for [`ColliderOverlayCategory::Static`] (`#22C55E`, green).
pub const OVERLAY_COLOR_COLLIDER_STATIC: [f32; 4] = [0.1333, 0.7725, 0.3686, 0.95];

/// Exact sRGB-intended RGBA color for [`ColliderOverlayCategory::Dynamic`] (`#06B6D4`, cyan).
pub const OVERLAY_COLOR_COLLIDER_DYNAMIC: [f32; 4] = [0.0235, 0.7137, 0.8314, 0.95];

/// Exact sRGB-intended RGBA color for [`ColliderOverlayCategory::Trigger`] (`#EAB308`, yellow).
pub const OVERLAY_COLOR_COLLIDER_TRIGGER: [f32; 4] = [0.9176, 0.7020, 0.0314, 0.95];

/// Default bright orange sRGB-intended RGBA color for [`VelocityOverlayItem`] arrows.
pub const DEFAULT_VELOCITY_OVERLAY_COLOR: [f32; 4] = [1.0, 0.45, 0.1, 0.95];

/// High-contrast rose/magenta sRGB-intended RGBA color (`#EC4899`) for Set-of-Mark bounding box
/// borders (visually distinct from static green, dynamic cyan, trigger yellow, and velocity orange).
pub const OVERLAY_COLOR_SET_OF_MARK_BORDER: [f32; 4] = [0.9255, 0.2824, 0.6000, 0.95];

/// Dark semi-transparent sRGB-intended RGBA background color for Set-of-Mark badge pills.
pub const OVERLAY_COLOR_SET_OF_MARK_PILL_BG: [f32; 4] = [0.06, 0.07, 0.11, 0.90];

/// Vivid violet sRGB-intended RGBA color (`#8B5CF6`) for navigation mesh wireframe edges
/// (visually distinct from static green, dynamic cyan, trigger yellow, velocity orange, and
/// Set-of-Mark rose/magenta).
pub const OVERLAY_COLOR_NAVMESH_EDGE: [f32; 4] = [0.5451, 0.3608, 0.9647, 0.90];

/// Bright lime-yellow sRGB-intended RGBA color (`#A3E635`) for active navigation path segments.
pub const OVERLAY_COLOR_NAVMESH_PATH: [f32; 4] = [0.6392, 0.9020, 0.2078, 0.98];

/// Maximum number of [`NavmeshOverlaySegment`] entries rendered per frame to cap overlay vertex
/// buffer growth on dense navigation grids.
pub const MAX_NAVMESH_OVERLAY_SEGMENTS: usize = 32_768;

/// Minimum clip-space homogeneous `w` accepted by [`clip_segment_to_near_plane`].
const NEAR_CLIP_W_EPS: f32 = 1e-5;

/// Minimum velocity vector magnitude (m/s) rendered by velocity overlays.
const MIN_VELOCITY_LEN: f32 = 1e-4;

/// Number of segments per wireframe circle for `Ball` and `Capsule` endcaps.
const WIREFRAME_CIRCLE_SEGMENTS: usize = 16;

/// Number of segments per wireframe hemisphere meridian arc for `Capsule` endcaps.
const WIREFRAME_HEMI_SEGMENTS: usize = 8;

/// Initial vertex buffer capacity in bytes for [`ArgusOverlayPass`] (`16` KiB).
const INITIAL_OVERLAY_VERTEX_CAPACITY: u64 = 16 * 1024;

/// Initial index buffer capacity in bytes for [`ArgusOverlayPass`] (`8` KiB).
const INITIAL_OVERLAY_INDEX_CAPACITY: u64 = 8 * 1024;

/// Badge font size in physical pixels for `[#<id> <label>]` Set-of-Mark tags.
const BADGE_FONT_SIZE_PX: f32 = 13.0;

/// Badge line height in physical pixels for `[#<id> <label>]` Set-of-Mark tags.
const BADGE_LINE_HEIGHT_PX: f32 = 16.0;

/// Horizontal padding inside a Set-of-Mark badge pill in physical pixels.
const BADGE_PAD_X_PX: f32 = 4.0;

/// Vertical padding inside a Set-of-Mark badge pill in physical pixels.
const BADGE_PAD_Y_PX: f32 = 2.0;

/// Minimum clamped positive dimension used when sanitizing degenerate proxy collider shapes.
const MIN_PROXY_EXTENT: f32 = 1e-3;

mod serde_entity_id {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use tethys_ecs::EntityId;

    #[derive(Serialize, Deserialize)]
    struct EntityIdWire {
        index: u32,
        generation: u32,
    }

    pub(super) fn serialize<S: Serializer>(
        id: &EntityId,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        EntityIdWire {
            index: id.index,
            generation: id.generation,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<EntityId, D::Error> {
        let wire = EntityIdWire::deserialize(deserializer)?;
        Ok(EntityId {
            index: wire.index,
            generation: wire.generation,
        })
    }
}

/// Diagnostic overlay layer toggles rendered by [`ArgusOverlayPass`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArgusOverlayKind {
    /// Deterministic 1-based entity bounding boxes and `[#<id> <label>]` badges.
    SetOfMark,
    /// Color-coded physics collider wireframes (`Static`, `Dynamic`, `Trigger`).
    Colliders,
    /// World-space linear velocity shafts with screen-space arrowheads.
    Velocities,
    /// Navigation mesh wireframe edges and active pathfinding polylines.
    Navmesh,
}

impl ArgusOverlayKind {
    /// Returns the canonical `snake_case` identifier for this overlay layer.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SetOfMark => "set_of_mark",
            Self::Colliders => "colliders",
            Self::Velocities => "velocities",
            Self::Navmesh => "navmesh",
        }
    }
}

/// Semantic physics body/sensor classification determining collider wireframe color.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderOverlayCategory {
    /// Static world geometry collider (`#22C55E`, green).
    Static,
    /// Dynamic or kinematic moving body collider (`#06B6D4`, cyan).
    Dynamic,
    /// Non-solid trigger / sensor volume (`#EAB308`, yellow).
    Trigger,
}

impl ColliderOverlayCategory {
    /// Returns the exact sRGB-intended RGBA overlay color for this category.
    #[inline]
    pub const fn color_rgba(self) -> [f32; 4] {
        match self {
            Self::Static => OVERLAY_COLOR_COLLIDER_STATIC,
            Self::Dynamic => OVERLAY_COLOR_COLLIDER_DYNAMIC,
            Self::Trigger => OVERLAY_COLOR_COLLIDER_TRIGGER,
        }
    }
}

/// Primitive collider shape rendered as a wireframe overlay or procedural proxy mesh.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderOverlayShape {
    /// Oriented box with local half-extents `[hx, hy, hz]` in meters.
    Cuboid {
        /// Local half-extents along X, Y, and Z in meters.
        half_extents: [f32; 3],
    },
    /// Sphere with `radius` in meters.
    Ball {
        /// Sphere radius in meters.
        radius: f32,
    },
    /// Y-axis-aligned capsule with cylindrical `half_height` and hemisphere `radius` in meters.
    CapsuleY {
        /// Half-length of the central cylindrical shaft along `+Y / -Y` in meters.
        half_height: f32,
        /// Endcap and cylinder radius in meters.
        radius: f32,
    },
    /// X-axis-aligned capsule with cylindrical `half_height` and hemisphere `radius` in meters.
    CapsuleX {
        /// Half-length of the central cylindrical shaft along `+X / -X` in meters.
        half_height: f32,
        /// Endcap and cylinder radius in meters.
        radius: f32,
    },
}

impl ColliderOverlayShape {
    /// Converts this scaled primitive overlay shape into a [`StaticColliderSpec3D`] with
    /// [`ColliderFlags::STATIC`] set, preserving entity attribution, rotation, flags, and groups.
    #[must_use]
    pub fn to_static_spec_3d(
        self,
        world_center: Vec3,
        world_rot: Quat,
        entity: Option<EntityId>,
        flags: u8,
        collision_groups: u32,
        collision_mask: u32,
    ) -> StaticColliderSpec3D {
        let base = match self {
            Self::Cuboid { half_extents } => {
                StaticColliderSpec3D::cuboid(world_center, Vec3::from_array(half_extents))
            }
            Self::Ball { radius } => StaticColliderSpec3D::ball(world_center, radius),
            Self::CapsuleY {
                half_height,
                radius,
            } => StaticColliderSpec3D::capsule_y(world_center, half_height, radius),
            Self::CapsuleX {
                half_height,
                radius,
            } => StaticColliderSpec3D::capsule_x(world_center, half_height, radius),
        };
        base.with_entity(entity)
            .with_rotation(world_rot)
            .with_flags(flags | ColliderFlags::STATIC)
            .with_groups(collision_groups, collision_mask)
    }
}

/// World-space collider wireframe item queued for [`ArgusOverlayKind::Colliders`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColliderOverlayItem {
    /// World-space collider center position `[x, y, z]` in meters.
    pub world_position: [f32; 3],
    /// World-space unit rotation quaternion `[x, y, z, w]`.
    pub world_rotation: [f32; 4],
    /// Primitive shape geometry.
    pub shape: ColliderOverlayShape,
    /// Semantic category selecting wireframe color.
    pub category: ColliderOverlayCategory,
}

/// World-space linear velocity arrow queued for [`ArgusOverlayKind::Velocities`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VelocityOverlayItem {
    /// World-space tail origin `[x, y, z]` in meters.
    pub world_origin: [f32; 3],
    /// World-space linear velocity vector `[vx, vy, vz]` in meters/second.
    pub velocity: [f32; 3],
    /// sRGB-intended RGBA stroke color (defaults to [`DEFAULT_VELOCITY_OVERLAY_COLOR`]).
    pub color: [f32; 4],
}

impl VelocityOverlayItem {
    /// Creates a [`VelocityOverlayItem`] using [`DEFAULT_VELOCITY_OVERLAY_COLOR`].
    #[inline]
    pub const fn new(world_origin: [f32; 3], velocity: [f32; 3]) -> Self {
        Self {
            world_origin,
            velocity,
            color: DEFAULT_VELOCITY_OVERLAY_COLOR,
        }
    }
}

/// World-space navigation mesh edge or active path segment queued for [`ArgusOverlayKind::Navmesh`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NavmeshOverlaySegment {
    /// World-space segment start `[x, y, z]` in meters.
    pub start: [f32; 3],
    /// World-space segment end `[x, y, z]` in meters.
    pub end: [f32; 3],
    /// sRGB-intended RGBA stroke color.
    pub color: [f32; 4],
}

impl NavmeshOverlaySegment {
    /// Creates a navigation mesh wireframe edge segment using [`OVERLAY_COLOR_NAVMESH_EDGE`],
    /// canonicalizing `-0.0` coordinates to `+0.0`.
    #[inline]
    #[must_use]
    pub fn edge(start: [f32; 3], end: [f32; 3]) -> Self {
        Self {
            start: [
                canonicalize_zero_f32(start[0]),
                canonicalize_zero_f32(start[1]),
                canonicalize_zero_f32(start[2]),
            ],
            end: [
                canonicalize_zero_f32(end[0]),
                canonicalize_zero_f32(end[1]),
                canonicalize_zero_f32(end[2]),
            ],
            color: OVERLAY_COLOR_NAVMESH_EDGE,
        }
    }

    /// Creates an active navigation path segment using [`OVERLAY_COLOR_NAVMESH_PATH`],
    /// canonicalizing `-0.0` coordinates to `+0.0`.
    #[inline]
    #[must_use]
    pub fn path(start: [f32; 3], end: [f32; 3]) -> Self {
        Self {
            start: [
                canonicalize_zero_f32(start[0]),
                canonicalize_zero_f32(start[1]),
                canonicalize_zero_f32(start[2]),
            ],
            end: [
                canonicalize_zero_f32(end[0]),
                canonicalize_zero_f32(end[1]),
                canonicalize_zero_f32(end[2]),
            ],
            color: OVERLAY_COLOR_NAVMESH_PATH,
        }
    }
}

/// World-space AABB target considered for [`ArgusOverlayKind::SetOfMark`] labeling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SetOfMarkTarget {
    /// Generational ECS entity identifier (used for deterministic ascending sort order).
    #[serde(with = "serde_entity_id")]
    pub entity_id: EntityId,
    /// Human-readable entity name displayed in `[#<id> <label>]` badges.
    pub label: String,
    /// World-space AABB minimum corner `[x, y, z]` in meters.
    pub world_aabb_min: [f32; 3],
    /// World-space AABB maximum corner `[x, y, z]` in meters.
    pub world_aabb_max: [f32; 3],
}

/// Per-frame diagnostic overlay payload passed to
/// [`crate::ForwardPlusPipeline::render_offscreen_with_overlays`] and
/// [`crate::ForwardPlusPipeline::render_to_target_with_overlays`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArgusOverlayInput {
    /// Enabled overlay layers (`BTreeSet` for deterministic iteration order).
    pub enabled: BTreeSet<ArgusOverlayKind>,
    /// Candidate world-space entities for Set-of-Mark labeling (culled and sorted deterministically).
    pub set_of_mark_targets: Vec<SetOfMarkTarget>,
    /// Physics colliders to draw when [`ArgusOverlayKind::Colliders`] is enabled.
    pub colliders: Vec<ColliderOverlayItem>,
    /// Linear velocity arrows to draw when [`ArgusOverlayKind::Velocities`] is enabled.
    pub velocities: Vec<VelocityOverlayItem>,
    /// Navigation mesh edges and active path segments to draw when [`ArgusOverlayKind::Navmesh`]
    /// is enabled.
    #[serde(default)]
    pub navmesh_segments: Vec<NavmeshOverlaySegment>,
}

/// Single visible, post-cull Set-of-Mark badge record with sequential 1-based string ID and
/// clamped physical-pixel bounding box.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SetOfMarkEntry {
    /// Sequential 1-based badge identifier (`"1"`, `"2"`, ...) assigned strictly after culling.
    pub id: String,
    /// Entity label matching [`SetOfMarkTarget::label`].
    pub entity: String,
    /// Underlying generational [`EntityId`].
    #[serde(with = "serde_entity_id")]
    pub entity_id: EntityId,
    /// Clamped physical-pixel screen bounding box `[x, y, w, h]` (`w >= 1`, `h >= 1`).
    pub bbox_px: [u32; 4],
}

/// Deterministic Set-of-Mark legend mapping sequential badge IDs (`"1"`, `"2"`, ...) to entity
/// names alongside per-entry bounding boxes for visible entities only.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SetOfMarkTable {
    /// Deterministic `id -> entity_label` lookup map (`"1" -> "door_14"`, ...).
    pub mapping: BTreeMap<String, String>,
    /// Ordered visible Set-of-Mark entries matching ascending `(entity_id.index, entity_id.generation)`.
    pub entries: Vec<SetOfMarkEntry>,
}

/// 24-byte per-vertex GPU record for `shaders/argus_overlay.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OverlayVertex {
    /// Physical framebuffer pixel position `[x, y]` (`@location(0) Float32x2`).
    pub pos_px: [f32; 2],
    /// sRGB-intended RGBA color `[r, g, b, a]` (`@location(1) Float32x4`).
    pub color: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<OverlayVertex>() == 24);
    assert!(core::mem::align_of::<OverlayVertex>() == 4);
};

impl OverlayVertex {
    /// Fixed vertex attribute layout matching `shaders/argus_overlay.wgsl`.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 2] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 8,
            shader_location: 1,
        },
    ];

    /// Returns the `wgpu::VertexBufferLayout` for [`OverlayVertex`].
    #[inline]
    pub const fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// 32-byte GPU uniform block for `argus_overlay.wgsl` (`@group(0) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct OverlayViewportUniform {
    viewport: [f32; 4],
    flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<OverlayViewportUniform>() == 32);
    assert!(core::mem::size_of::<OverlayViewportUniform>() % 16 == 0);
};

// =================================================================================================
// 12-Edge Homogeneous Near-Plane Clipping & Off-Screen Culling
// =================================================================================================

/// Clips a homogeneous clip-space segment `p0 -> p1` against the WebGPU `[0, 1]` near plane
/// (`clip.z >= 0.0` AND `clip.w >= 1e-5`), computing exact linear intersection parameters where
/// `z == 0.0` or `w == 1e-5`.
///
/// Returns `None` if either endpoint is non-finite or if the entire segment lies strictly behind
/// the near plane.
pub fn clip_segment_to_near_plane(p0: Vec4, p1: Vec4) -> Option<(Vec4, Vec4)> {
    if !p0.is_finite() || !p1.is_finite() {
        return None;
    }

    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;

    // Intersect t in [0, 1] with both linear half-spaces:
    //   1) clip.w - NEAR_CLIP_W_EPS >= 0.0
    //   2) clip.z >= 0.0
    let half_spaces = [
        (
            f64::from(p0.w) - f64::from(NEAR_CLIP_W_EPS),
            f64::from(p1.w) - f64::from(NEAR_CLIP_W_EPS),
        ),
        (f64::from(p0.z), f64::from(p1.z)),
    ];

    for (d0, d1) in half_spaces {
        if d0 < 0.0 && d1 < 0.0 {
            return None;
        }
        if d0 >= 0.0 && d1 >= 0.0 {
            continue;
        }
        let denom = d1 - d0;
        if denom == 0.0 || !denom.is_finite() {
            return None;
        }
        let t_cross = (-d0 / denom).clamp(0.0, 1.0);
        if d0 < 0.0 {
            t_min = t_min.max(t_cross);
        } else {
            t_max = t_max.min(t_cross);
        }
        if t_min > t_max {
            return None;
        }
    }

    let lerp_clip = |t: f64| -> Vec4 {
        if t <= 0.0 {
            p0
        } else if t >= 1.0 {
            p1
        } else {
            let x = f64::from(p0.x) + t * (f64::from(p1.x) - f64::from(p0.x));
            let y = f64::from(p0.y) + t * (f64::from(p1.y) - f64::from(p0.y));
            let z = f64::from(p0.z) + t * (f64::from(p1.z) - f64::from(p0.z));
            let w = f64::from(p0.w) + t * (f64::from(p1.w) - f64::from(p0.w));
            Vec4::new(x as f32, y as f32, z as f32, w as f32)
        }
    };

    let mut c0 = lerp_clip(t_min);
    let mut c1 = lerp_clip(t_max);
    // Guard against tiny floating-point rounding residuals at the clip boundary.
    c0.w = c0.w.max(NEAR_CLIP_W_EPS);
    c1.w = c1.w.max(NEAR_CLIP_W_EPS);
    c0.z = c0.z.max(0.0);
    c1.z = c1.z.max(0.0);

    if !c0.is_finite() || !c1.is_finite() {
        return None;
    }
    Some((c0, c1))
}

#[inline]
fn clip_point_to_screen_px(c: Vec4, viewport_w: f32, viewport_h: f32) -> Option<[f32; 2]> {
    if !c.is_finite() || c.w < NEAR_CLIP_W_EPS {
        return None;
    }
    let inv_w = 1.0 / c.w;
    let ndc_x = c.x * inv_w;
    let ndc_y = c.y * inv_w;
    let sx = (ndc_x * 0.5 + 0.5) * viewport_w;
    let sy = (0.5 - ndc_y * 0.5) * viewport_h;
    if sx.is_finite() && sy.is_finite() {
        Some([canonicalize_zero_f32(sx), canonicalize_zero_f32(sy)])
    } else {
        None
    }
}

/// Projects a world-space segment `a -> b` into physical screen-space pixel coordinates
/// (`[0..w, 0..h]`, Y-down: `y = (0.5 - ndc.y * 0.5) * h`) after clipping against the WebGPU
/// `[0, 1]` near plane via [`clip_segment_to_near_plane`].
///
/// Returns `None` if `viewport` has a zero extent, inputs are non-finite, or the segment lies
/// strictly behind the near plane.
pub fn project_world_segment_to_screen(
    a: [f32; 3],
    b: [f32; 3],
    view_proj: Mat4,
    viewport: [u32; 2],
) -> Option<([f32; 2], [f32; 2])> {
    if viewport[0] == 0
        || viewport[1] == 0
        || !a.iter().all(|v| v.is_finite())
        || !b.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let p0 = view_proj * Vec4::new(a[0], a[1], a[2], 1.0);
    let p1 = view_proj * Vec4::new(b[0], b[1], b[2], 1.0);
    let (c0, c1) = clip_segment_to_near_plane(p0, p1)?;
    let w_f = viewport[0] as f32;
    let h_f = viewport[1] as f32;
    let s0 = clip_point_to_screen_px(c0, w_f, h_f)?;
    let s1 = clip_point_to_screen_px(c1, w_f, h_f)?;
    Some((s0, s1))
}

/// 12 edge pairs indexing the 8 canonical AABB corners (`bit0 = X`, `bit1 = Y`, `bit2 = Z`).
const AABB_EDGE_INDICES: [(usize, usize); 12] = [
    // Bottom face (y = min)
    (0, 1),
    (1, 5),
    (5, 4),
    (4, 0),
    // Top face (y = max)
    (2, 3),
    (3, 7),
    (7, 6),
    (6, 2),
    // Vertical pillars
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
];

/// Projects a world-space AABB `[min, max]` into a clamped, non-empty physical-pixel screen
/// bounding box `[x, y, w, h]` using **12-edge homogeneous near-plane clipping** and **strict
/// off-screen culling**.
///
/// - Clips all 12 AABB edges via [`clip_segment_to_near_plane`] and accumulates screen X/Y extrema
///   from BOTH surviving original corners AND all near-plane intersection points so near-plane
///   straddling geometry never collapses inward.
/// - Intersects `[raw_min_x, raw_max_x] x [raw_min_y, raw_max_y]` against `[0, width] x [0, height]`
///   and returns `None` whenever the clipped intersection has zero area (off-screen or behind camera).
/// - Guarantees `w >= 1`, `h >= 1`, `x + w <= viewport[0]`, and `y + h <= viewport[1]` on `Some`.
pub fn project_world_aabb_to_screen(
    min: [f32; 3],
    max: [f32; 3],
    view_proj: Mat4,
    viewport: [u32; 2],
) -> Option<[u32; 4]> {
    if viewport[0] == 0
        || viewport[1] == 0
        || !min.iter().all(|v| v.is_finite())
        || !max.iter().all(|v| v.is_finite())
    {
        return None;
    }

    let lo = [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])];
    let hi = [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])];

    let clip_corners = [
        view_proj * Vec4::new(lo[0], lo[1], lo[2], 1.0), // 0: ---
        view_proj * Vec4::new(hi[0], lo[1], lo[2], 1.0), // 1: +--
        view_proj * Vec4::new(lo[0], hi[1], lo[2], 1.0), // 2: -+-
        view_proj * Vec4::new(hi[0], hi[1], lo[2], 1.0), // 3: ++-
        view_proj * Vec4::new(lo[0], lo[1], hi[2], 1.0), // 4: --+
        view_proj * Vec4::new(hi[0], lo[1], hi[2], 1.0), // 5: +-+
        view_proj * Vec4::new(lo[0], hi[1], hi[2], 1.0), // 6: -++
        view_proj * Vec4::new(hi[0], hi[1], hi[2], 1.0), // 7: +++
    ];

    let w_f = viewport[0] as f32;
    let h_f = viewport[1] as f32;

    let mut raw_min_x = f32::INFINITY;
    let mut raw_max_x = f32::NEG_INFINITY;
    let mut raw_min_y = f32::INFINITY;
    let mut raw_max_y = f32::NEG_INFINITY;
    let mut any_point = false;

    for &(i, j) in &AABB_EDGE_INDICES {
        let Some((c0, c1)) = clip_segment_to_near_plane(clip_corners[i], clip_corners[j]) else {
            continue;
        };
        for c in [c0, c1] {
            if let Some([sx, sy]) = clip_point_to_screen_px(c, w_f, h_f) {
                raw_min_x = raw_min_x.min(sx);
                raw_max_x = raw_max_x.max(sx);
                raw_min_y = raw_min_y.min(sy);
                raw_max_y = raw_max_y.max(sy);
                any_point = true;
            }
        }
    }

    if !any_point
        || !raw_min_x.is_finite()
        || !raw_max_x.is_finite()
        || !raw_min_y.is_finite()
        || !raw_max_y.is_finite()
    {
        return None;
    }

    let clamped_min_x = raw_min_x.clamp(0.0, w_f);
    let clamped_max_x = raw_max_x.clamp(0.0, w_f);
    let clamped_min_y = raw_min_y.clamp(0.0, h_f);
    let clamped_max_y = raw_max_y.clamp(0.0, h_f);

    if clamped_max_x <= clamped_min_x || clamped_max_y <= clamped_min_y {
        return None;
    }

    let x0 = (clamped_min_x.floor() as u32).min(viewport[0].saturating_sub(1));
    let y0 = (clamped_min_y.floor() as u32).min(viewport[1].saturating_sub(1));
    let x1 = (clamped_max_x.ceil() as u32).clamp(x0.saturating_add(1), viewport[0]);
    let y1 = (clamped_max_y.ceil() as u32).clamp(y0.saturating_add(1), viewport[1]);

    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    Some([x0, y0, x1 - x0, y1 - y0])
}

/// Builds a deterministic [`SetOfMarkTable`] from candidate `targets` by sorting ascending on
/// `(entity_id.index, entity_id.generation)`, projecting & culling via
/// [`project_world_aabb_to_screen`] FIRST, and assigning sequential 1-based string IDs
/// (`"1"`, `"2"`, ...) strictly to surviving visible entities.
pub fn build_set_of_mark_table(
    targets: &[SetOfMarkTarget],
    view_proj: Mat4,
    viewport: [u32; 2],
) -> SetOfMarkTable {
    if targets.is_empty() || viewport[0] == 0 || viewport[1] == 0 {
        return SetOfMarkTable::default();
    }

    let mut ordered: Vec<&SetOfMarkTarget> = targets.iter().collect();
    ordered.sort_by(|a, b| {
        (a.entity_id.index, a.entity_id.generation, a.label.as_str()).cmp(&(
            b.entity_id.index,
            b.entity_id.generation,
            b.label.as_str(),
        ))
    });

    let mut table = SetOfMarkTable::default();
    let mut next_id: u32 = 1;
    for target in ordered {
        let Some(bbox_px) = project_world_aabb_to_screen(
            target.world_aabb_min,
            target.world_aabb_max,
            view_proj,
            viewport,
        ) else {
            continue;
        };
        let id = next_id.to_string();
        next_id = next_id.saturating_add(1);
        table.mapping.insert(id.clone(), target.label.clone());
        table.entries.push(SetOfMarkEntry {
            id,
            entity: target.label.clone(),
            entity_id: target.entity_id,
            bbox_px,
        });
    }
    table
}

// =================================================================================================
// Procedural Collider Proxy Mesh Builders (Headless Scene Support)
// =================================================================================================

#[inline]
fn canonical_vec3(v: Vec3) -> [f32; 3] {
    [
        canonicalize_zero_f32(v.x),
        canonicalize_zero_f32(v.y),
        canonicalize_zero_f32(v.z),
    ]
}

#[inline]
fn canonical_vec4(x: f32, y: f32, z: f32, w: f32) -> [f32; 4] {
    [
        canonicalize_zero_f32(x),
        canonicalize_zero_f32(y),
        canonicalize_zero_f32(z),
        canonicalize_zero_f32(w),
    ]
}

#[inline]
fn sanitize_positive_extent(v: f32) -> f32 {
    if v.is_finite() && v >= MIN_PROXY_EXTENT {
        v
    } else {
        MIN_PROXY_EXTENT
    }
}

#[inline]
fn sanitize_non_negative_extent(v: f32) -> f32 {
    if v.is_finite() && v >= 0.0 {
        canonicalize_zero_f32(v)
    } else {
        0.0
    }
}

fn build_cuboid_cooked_vertices(
    half_extents: [f32; 3],
) -> (Vec<CookedVertex>, Vec<u32>, [f32; 3], [f32; 3]) {
    let hx = sanitize_positive_extent(half_extents[0]);
    let hy = sanitize_positive_extent(half_extents[1]);
    let hz = sanitize_positive_extent(half_extents[2]);

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    type FaceSpec = ([[f32; 3]; 4], [f32; 3], [f32; 4]);
    // Top-left UV origin (`v=0` at top, `v=1` at bottom) with `+u` pointing right gives
    // `cross(N, T) = -dP/dv`, so MikkTSpace handedness `tangent.w` is `-1.0` on all 6 faces.
    let faces: [FaceSpec; 6] = [
        // +Z front
        (
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, -1.0],
        ),
        // -Z back
        (
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0, -1.0],
        ),
        // +X right
        (
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -1.0],
        ),
        // -X left
        (
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
        ),
        // +Y top
        (
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, -1.0],
        ),
        // -Y bottom
        (
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, -1.0],
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    for (corners, normal, tangent) in faces {
        let base = vertices.len() as u32;
        for (pos, uv0) in corners.into_iter().zip(uvs) {
            vertices.push(CookedVertex {
                pos: [
                    canonicalize_zero_f32(pos[0]),
                    canonicalize_zero_f32(pos[1]),
                    canonicalize_zero_f32(pos[2]),
                ],
                normal,
                tangent,
                uv0,
                joints: None,
                weights: None,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    (vertices, indices, [-hx, -hy, -hz], [hx, hy, hz])
}

/// Builds a deterministic UV-lathe sphere or Y-axis capsule (`half_height == 0` yields a sphere).
fn build_capsule_y_cooked_vertices(
    half_height: f32,
    radius: f32,
    hemi_stacks: usize,
    slices: usize,
) -> (Vec<CookedVertex>, Vec<u32>, [f32; 3], [f32; 3]) {
    let r = sanitize_positive_extent(radius);
    let hh = sanitize_non_negative_extent(half_height);

    // Build latitude rings from north pole (+Y) to south pole (-Y):
    // - Top hemisphere: `0..=hemi_stacks` at `y_off = +hh`, `phi in [0, PI/2]`
    // - Bottom hemisphere: `0..=hemi_stacks` at `y_off = -hh`, `phi in [PI/2, PI]`
    //   (When `hh == 0.0`, skip duplicate equator ring by starting bottom at `1`.)
    let mut rings: Vec<(f32, f32, f32)> = Vec::with_capacity(hemi_stacks * 2 + 2);
    for s in 0..=hemi_stacks {
        let frac = (s as f32) / (hemi_stacks as f32);
        let phi = FRAC_PI_2 * frac;
        rings.push((phi, hh, frac * 0.5));
    }
    let bottom_start = usize::from(hh == 0.0);
    for s in bottom_start..=hemi_stacks {
        let frac = (s as f32) / (hemi_stacks as f32);
        let phi = FRAC_PI_2 + FRAC_PI_2 * frac;
        rings.push((phi, -hh, 0.5 + frac * 0.5));
    }

    let stride = slices + 1;
    let ring_count = rings.len();
    let mut vertices = Vec::with_capacity(ring_count * stride);

    for &(phi, y_off, v_coord) in &rings {
        let (sin_phi, cos_phi) = phi.sin_cos();
        for l in 0..=slices {
            let u_coord = (l as f32) / (slices as f32);
            let theta = TAU * u_coord;
            let (sin_theta, cos_theta) = theta.sin_cos();

            let normal = Vec3::new(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta).normalize();
            let pos = Vec3::new(r * normal.x, y_off + r * normal.y, r * normal.z);
            let tangent = Vec3::new(-sin_theta, 0.0, cos_theta).normalize();

            vertices.push(CookedVertex {
                pos: canonical_vec3(pos),
                normal: canonical_vec3(normal),
                tangent: canonical_vec4(tangent.x, tangent.y, tangent.z, 1.0),
                uv0: [
                    canonicalize_zero_f32(u_coord),
                    canonicalize_zero_f32(v_coord),
                ],
                joints: None,
                weights: None,
            });
        }
    }

    let mut indices = Vec::with_capacity((ring_count.saturating_sub(1)) * slices * 6);
    for r_idx in 0..ring_count.saturating_sub(1) {
        let is_north_cap = r_idx == 0;
        let is_south_cap = r_idx + 2 == ring_count;
        for l in 0..slices {
            let a = (r_idx * stride + l) as u32;
            let b = (r_idx * stride + l + 1) as u32;
            let c = ((r_idx + 1) * stride + l + 1) as u32;
            let d = ((r_idx + 1) * stride + l) as u32;

            // Outward CCW winding: `(dp/dtheta) x (dp/dphi) = +sin(phi) * normal`.
            if !is_north_cap {
                indices.extend_from_slice(&[a, b, c]);
            }
            if !is_south_cap {
                indices.extend_from_slice(&[a, c, d]);
            }
        }
    }

    let max_y = hh + r;
    (vertices, indices, [-r, -max_y, -r], [r, max_y, r])
}

/// Builds a validated deterministic [`CookedMesh`] proxy for headless-only physics scenes so
/// callers can upload it directly via [`crate::GpuResourceRegistry::upload_mesh`].
pub fn build_collider_proxy_cooked_mesh(shape: ColliderOverlayShape) -> CookedMesh {
    let (vertices, indices, bounds_min, bounds_max) = match shape {
        ColliderOverlayShape::Cuboid { half_extents } => build_cuboid_cooked_vertices(half_extents),
        ColliderOverlayShape::Ball { radius } => {
            build_capsule_y_cooked_vertices(0.0, radius, 6, 16)
        }
        ColliderOverlayShape::CapsuleY {
            half_height,
            radius,
        } => build_capsule_y_cooked_vertices(half_height, radius, 6, 16),
        ColliderOverlayShape::CapsuleX {
            half_height,
            radius,
        } => {
            let (mut verts, idxs, _, _) =
                build_capsule_y_cooked_vertices(half_height, radius, 6, 16);
            // Pure rigid rotation (+Y -> +X, +X -> -Y, +Z -> +Z) with det = +1 preserves CCW winding.
            let rot = Quat::from_rotation_z(-FRAC_PI_2);
            for v in &mut verts {
                let p = rot * Vec3::from_array(v.pos);
                let n = (rot * Vec3::from_array(v.normal)).normalize();
                let t = (rot * Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2])).normalize();
                v.pos = canonical_vec3(p);
                v.normal = canonical_vec3(n);
                v.tangent = canonical_vec4(t.x, t.y, t.z, v.tangent[3]);
            }
            let r = sanitize_positive_extent(radius);
            let hh = sanitize_non_negative_extent(half_height);
            let max_x = hh + r;
            (verts, idxs, [-max_x, -r, -r], [max_x, r, r])
        }
    };

    let index_count = indices.len() as u32;
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices,
            submeshes: vec![CookedSubmesh {
                material: "collider_proxy".to_owned(),
                first_index: 0,
                index_count,
            }],
        }],
        materials: vec!["collider_proxy".to_owned()],
        bounds_min: [
            canonicalize_zero_f32(bounds_min[0]),
            canonicalize_zero_f32(bounds_min[1]),
            canonicalize_zero_f32(bounds_min[2]),
        ],
        bounds_max: [
            canonicalize_zero_f32(bounds_max[0]),
            canonicalize_zero_f32(bounds_max[1]),
            canonicalize_zero_f32(bounds_max[2]),
        ],
    }
}

/// Generates deterministic CPU [`GpuVertex`] and `u32` triangle index buffers with unit normals
/// and orthonormal tangents for a primitive collider proxy mesh.
pub fn build_collider_proxy_mesh(shape: ColliderOverlayShape) -> (Vec<GpuVertex>, Vec<u32>) {
    let cooked = build_collider_proxy_cooked_mesh(shape);
    let lod = &cooked.lods[0];
    let gpu_verts = lod.vertices.iter().map(GpuVertex::from_cooked).collect();
    (gpu_verts, lod.indices.clone())
}

// =================================================================================================
// Wireframe & Overlay Geometry Builders
// =================================================================================================

#[inline]
fn sanitize_world_rotation(q: [f32; 4]) -> Quat {
    if !q.iter().all(|v| v.is_finite()) {
        return Quat::IDENTITY;
    }
    let raw = Quat::from_array(q);
    if raw.length_squared() > 1e-12 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// 2D Liang-Barsky clip against `[-margin, w + margin] x [-margin, h + margin]` to prevent
/// precision blowups from far off-screen projected vertices before screen-space quad expansion.
fn clip_screen_segment_2d(
    p0: [f32; 2],
    p1: [f32; 2],
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> Option<(Vec2, Vec2)> {
    let x0 = f64::from(p0[0]);
    let y0 = f64::from(p0[1]);
    let dx = f64::from(p1[0]) - x0;
    let dy = f64::from(p1[1]) - y0;

    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, x0 - f64::from(min_x)),
        (dx, f64::from(max_x) - x0),
        (-dy, y0 - f64::from(min_y)),
        (dy, f64::from(max_y) - y0),
    ];

    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }

    let c0 = Vec2::new((x0 + t0 * dx) as f32, (y0 + t0 * dy) as f32);
    let c1 = Vec2::new((x0 + t1 * dx) as f32, (y0 + t1 * dy) as f32);
    if c0.is_finite() && c1.is_finite() {
        Some((c0, c1))
    } else {
        None
    }
}

fn push_quad(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    color: [f32; 4],
) -> RenderResult<()> {
    let base = u32::try_from(vertices.len())
        .map_err(|_| RenderError::pipeline("Argus overlay vertex count overflowed u32::MAX"))?;
    let verts = [
        OverlayVertex {
            pos_px: [canonicalize_zero_f32(p0.x), canonicalize_zero_f32(p0.y)],
            color,
        },
        OverlayVertex {
            pos_px: [canonicalize_zero_f32(p1.x), canonicalize_zero_f32(p1.y)],
            color,
        },
        OverlayVertex {
            pos_px: [canonicalize_zero_f32(p2.x), canonicalize_zero_f32(p2.y)],
            color,
        },
        OverlayVertex {
            pos_px: [canonicalize_zero_f32(p3.x), canonicalize_zero_f32(p3.y)],
            color,
        },
    ];
    vertices.push_slice(&verts)?;
    indices.push_slice(&[base, base + 1, base + 2, base, base + 2, base + 3])?;
    Ok(())
}

fn push_rect_filled(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
) -> RenderResult<()> {
    if x1 <= x0 || y1 <= y0 {
        return Ok(());
    }
    push_quad(
        vertices,
        indices,
        Vec2::new(x0, y0),
        Vec2::new(x1, y0),
        Vec2::new(x1, y1),
        Vec2::new(x0, y1),
        color,
    )
}

fn push_rect_border(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    rect: [f32; 4],
    thickness: f32,
    color: [f32; 4],
) -> RenderResult<()> {
    let [x, y, w, h] = rect;
    if w <= 0.0 || h <= 0.0 || thickness <= 0.0 {
        return Ok(());
    }
    let bw = thickness.min(w * 0.5).min(h * 0.5);
    if bw <= 0.0 {
        return Ok(());
    }
    // Top bar
    push_rect_filled(vertices, indices, x, y, x + w, y + bw, color)?;
    // Bottom bar
    let bottom_y0 = (y + h - bw).max(y + bw);
    if y + h > bottom_y0 {
        push_rect_filled(vertices, indices, x, bottom_y0, x + w, y + h, color)?;
    }
    // Left and right interior bars
    let inner_y0 = y + bw;
    let inner_y1 = bottom_y0;
    if inner_y1 > inner_y0 {
        push_rect_filled(vertices, indices, x, inner_y0, x + bw, inner_y1, color)?;
        let right_x0 = (x + w - bw).max(x + bw);
        if x + w > right_x0 {
            push_rect_filled(
                vertices,
                indices,
                right_x0,
                inner_y0,
                x + w,
                inner_y1,
                color,
            )?;
        }
    }
    Ok(())
}

fn push_thick_screen_segment(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    p0: [f32; 2],
    p1: [f32; 2],
    stroke_width: f32,
    color: [f32; 4],
    viewport: [u32; 2],
) -> RenderResult<()> {
    let margin = stroke_width * 2.0 + 4.0;
    let Some((c0, c1)) = clip_screen_segment_2d(
        p0,
        p1,
        -margin,
        -margin,
        viewport[0] as f32 + margin,
        viewport[1] as f32 + margin,
    ) else {
        return Ok(());
    };
    let delta = c1 - c0;
    let len = delta.length();
    if !len.is_finite() || len < 1e-3 {
        return Ok(());
    }
    let dir = delta / len;
    let half_w = stroke_width * 0.5;
    let perp = Vec2::new(-dir.y, dir.x) * half_w;
    push_quad(
        vertices,
        indices,
        c0 - perp,
        c1 - perp,
        c1 + perp,
        c0 + perp,
        color,
    )
}

fn push_world_segment(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    segment: (Vec3, Vec3),
    view_proj: Mat4,
    viewport: [u32; 2],
    stroke_width: f32,
    color: [f32; 4],
) -> RenderResult<()> {
    let (a, b) = segment;
    if let Some((s0, s1)) =
        project_world_segment_to_screen(a.to_array(), b.to_array(), view_proj, viewport)
    {
        push_thick_screen_segment(vertices, indices, s0, s1, stroke_width, color, viewport)?;
    }
    Ok(())
}

fn emit_collider_wireframe(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    item: &ColliderOverlayItem,
    view_proj: Mat4,
    viewport: [u32; 2],
) -> RenderResult<()> {
    let pos = Vec3::from_array(item.world_position);
    if !pos.is_finite() {
        return Ok(());
    }
    let rot = sanitize_world_rotation(item.world_rotation);
    let color = item.category.color_rgba();
    let to_world = |local: Vec3| pos + rot * local;

    match item.shape {
        ColliderOverlayShape::Cuboid { half_extents } => {
            if !half_extents.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return Ok(());
            }
            let [hx, hy, hz] = half_extents;
            if hx == 0.0 && hy == 0.0 && hz == 0.0 {
                return Ok(());
            }
            let corners = [
                to_world(Vec3::new(-hx, -hy, -hz)),
                to_world(Vec3::new(hx, -hy, -hz)),
                to_world(Vec3::new(-hx, hy, -hz)),
                to_world(Vec3::new(hx, hy, -hz)),
                to_world(Vec3::new(-hx, -hy, hz)),
                to_world(Vec3::new(hx, -hy, hz)),
                to_world(Vec3::new(-hx, hy, hz)),
                to_world(Vec3::new(hx, hy, hz)),
            ];
            for &(i, j) in &AABB_EDGE_INDICES {
                push_world_segment(
                    vertices,
                    indices,
                    (corners[i], corners[j]),
                    view_proj,
                    viewport,
                    DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                    color,
                )?;
            }
        }
        ColliderOverlayShape::Ball { radius } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Ok(());
            }
            for i in 0..WIREFRAME_CIRCLE_SEGMENTS {
                let a0 = TAU * (i as f32) / (WIREFRAME_CIRCLE_SEGMENTS as f32);
                let a1 = TAU * ((i + 1) as f32) / (WIREFRAME_CIRCLE_SEGMENTS as f32);
                let (s0, c0) = a0.sin_cos();
                let (s1, c1) = a1.sin_cos();

                // XY circle
                push_world_segment(
                    vertices,
                    indices,
                    (
                        to_world(Vec3::new(radius * c0, radius * s0, 0.0)),
                        to_world(Vec3::new(radius * c1, radius * s1, 0.0)),
                    ),
                    view_proj,
                    viewport,
                    DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                    color,
                )?;
                // XZ circle
                push_world_segment(
                    vertices,
                    indices,
                    (
                        to_world(Vec3::new(radius * c0, 0.0, radius * s0)),
                        to_world(Vec3::new(radius * c1, 0.0, radius * s1)),
                    ),
                    view_proj,
                    viewport,
                    DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                    color,
                )?;
                // YZ circle
                push_world_segment(
                    vertices,
                    indices,
                    (
                        to_world(Vec3::new(0.0, radius * c0, radius * s0)),
                        to_world(Vec3::new(0.0, radius * c1, radius * s1)),
                    ),
                    view_proj,
                    viewport,
                    DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                    color,
                )?;
            }
        }
        ColliderOverlayShape::CapsuleY {
            half_height,
            radius,
        }
        | ColliderOverlayShape::CapsuleX {
            half_height,
            radius,
        } => {
            if !radius.is_finite() || radius <= 0.0 || !half_height.is_finite() || half_height < 0.0
            {
                return Ok(());
            }
            let axis_rot = if matches!(item.shape, ColliderOverlayShape::CapsuleX { .. }) {
                rot * Quat::from_rotation_z(-FRAC_PI_2)
            } else {
                rot
            };
            let cap_world = |local: Vec3| pos + axis_rot * local;

            // 2 endcap equator rings at y = +half_height and y = -half_height
            for i in 0..WIREFRAME_CIRCLE_SEGMENTS {
                let a0 = TAU * (i as f32) / (WIREFRAME_CIRCLE_SEGMENTS as f32);
                let a1 = TAU * ((i + 1) as f32) / (WIREFRAME_CIRCLE_SEGMENTS as f32);
                let (s0, c0) = a0.sin_cos();
                let (s1, c1) = a1.sin_cos();

                for y_off in [half_height, -half_height] {
                    push_world_segment(
                        vertices,
                        indices,
                        (
                            cap_world(Vec3::new(radius * c0, y_off, radius * s0)),
                            cap_world(Vec3::new(radius * c1, y_off, radius * s1)),
                        ),
                        view_proj,
                        viewport,
                        DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                        color,
                    )?;
                }
            }

            // 2 orthogonal meridian semicircles on top and bottom hemispheres (XY & YZ planes)
            for i in 0..WIREFRAME_HEMI_SEGMENTS {
                let a0 = PI * (i as f32) / (WIREFRAME_HEMI_SEGMENTS as f32);
                let a1 = PI * ((i + 1) as f32) / (WIREFRAME_HEMI_SEGMENTS as f32);
                let (s0, c0) = a0.sin_cos();
                let (s1, c1) = a1.sin_cos();

                for sign in [1.0_f32, -1.0_f32] {
                    let y0 = sign * (half_height + radius * s0);
                    let y1 = sign * (half_height + radius * s1);
                    push_world_segment(
                        vertices,
                        indices,
                        (
                            cap_world(Vec3::new(radius * c0, y0, 0.0)),
                            cap_world(Vec3::new(radius * c1, y1, 0.0)),
                        ),
                        view_proj,
                        viewport,
                        DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                        color,
                    )?;
                    push_world_segment(
                        vertices,
                        indices,
                        (
                            cap_world(Vec3::new(0.0, y0, radius * c0)),
                            cap_world(Vec3::new(0.0, y1, radius * c1)),
                        ),
                        view_proj,
                        viewport,
                        DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                        color,
                    )?;
                }
            }

            // 4 connecting cylindrical struts along ±X and ±Z
            if half_height > 0.0 {
                let struts = [
                    (
                        Vec3::new(radius, -half_height, 0.0),
                        Vec3::new(radius, half_height, 0.0),
                    ),
                    (
                        Vec3::new(-radius, -half_height, 0.0),
                        Vec3::new(-radius, half_height, 0.0),
                    ),
                    (
                        Vec3::new(0.0, -half_height, radius),
                        Vec3::new(0.0, half_height, radius),
                    ),
                    (
                        Vec3::new(0.0, -half_height, -radius),
                        Vec3::new(0.0, half_height, -radius),
                    ),
                ];
                for (a, b) in struts {
                    push_world_segment(
                        vertices,
                        indices,
                        (cap_world(a), cap_world(b)),
                        view_proj,
                        viewport,
                        DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                        color,
                    )?;
                }
            }
        }
    }

    Ok(())
}

fn emit_velocity_arrow(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    item: &VelocityOverlayItem,
    view_proj: Mat4,
    viewport: [u32; 2],
) -> RenderResult<()> {
    let origin = Vec3::from_array(item.world_origin);
    let vel = Vec3::from_array(item.velocity);
    if !origin.is_finite() || !vel.is_finite() {
        return Ok(());
    }
    let speed = vel.length();
    if !speed.is_finite() || speed < MIN_VELOCITY_LEN {
        return Ok(());
    }

    let visual_len = (speed * 0.25).clamp(0.25, 4.0);
    let tip = origin + (vel / speed) * visual_len;
    let clip_tip = view_proj * Vec4::new(tip.x, tip.y, tip.z, 1.0);
    let tip_survived_near_clip =
        clip_tip.is_finite() && clip_tip.z >= 0.0 && clip_tip.w >= NEAR_CLIP_W_EPS;
    let Some((s0, s1)) =
        project_world_segment_to_screen(origin.to_array(), tip.to_array(), view_proj, viewport)
    else {
        return Ok(());
    };

    push_thick_screen_segment(
        vertices,
        indices,
        s0,
        s1,
        DEFAULT_OVERLAY_STROKE_WIDTH_PX,
        item.color,
        viewport,
    )?;

    // Draw screen-space arrowhead wings ONLY when the unclipped tip survived near-plane clipping
    // (`t_max == 1.0`) so a vector piercing through the near plane never draws a false arrowhead
    // at the clip boundary.
    if !tip_survived_near_clip {
        return Ok(());
    }

    let p0 = Vec2::from_array(s0);
    let p1 = Vec2::from_array(s1);
    let dir = p1 - p0;
    let screen_len = dir.length();
    if screen_len.is_finite() && screen_len > 1.0 {
        let u = dir / screen_len;
        let perp = Vec2::new(-u.y, u.x);
        let head_len = (screen_len * 0.28).clamp(6.0, 14.0);
        let head_half_w = head_len * 0.55;
        let base = p1 - u * head_len;
        let wing_l = base + perp * head_half_w;
        let wing_r = base - perp * head_half_w;
        push_thick_screen_segment(
            vertices,
            indices,
            s1,
            wing_l.to_array(),
            DEFAULT_OVERLAY_STROKE_WIDTH_PX,
            item.color,
            viewport,
        )?;
        push_thick_screen_segment(
            vertices,
            indices,
            s1,
            wing_r.to_array(),
            DEFAULT_OVERLAY_STROKE_WIDTH_PX,
            item.color,
            viewport,
        )?;
    }

    Ok(())
}

fn emit_navmesh_segments(
    vertices: &mut DynamicSlicePacker<OverlayVertex>,
    indices: &mut DynamicSlicePacker<u32>,
    segments: &[NavmeshOverlaySegment],
    view_proj: Mat4,
    viewport: [u32; 2],
) -> RenderResult<()> {
    for seg in segments.iter().take(MAX_NAVMESH_OVERLAY_SEGMENTS) {
        if !seg.start.iter().all(|v| v.is_finite())
            || !seg.end.iter().all(|v| v.is_finite())
            || !seg.color.iter().all(|v| v.is_finite())
        {
            continue;
        }
        push_world_segment(
            vertices,
            indices,
            (Vec3::from_array(seg.start), Vec3::from_array(seg.end)),
            view_proj,
            viewport,
            DEFAULT_OVERLAY_STROKE_WIDTH_PX,
            seg.color,
        )?;
    }
    Ok(())
}

// =================================================================================================
// Portable GPU Overlay Renderer (`ArgusOverlayPass`)
// =================================================================================================

struct StagedBadgeText {
    buffer: glyphon::Buffer,
    left_px: f32,
    top_px: f32,
    bounds: glyphon::TextBounds,
}

/// Persistent portable Argus overlay pass renderer (`PASS_ARGUS_OVERLAY`).
///
/// Draws screen-space thick wireframes, bounding boxes, and Set-of-Mark badge pill backgrounds via
/// `shaders/argus_overlay.wgsl` (`TriangleList`, zero `PolygonMode::Line`), followed immediately in
/// the same `LoadOp::Load` render pass by its **own dedicated [`glyphon::TextRenderer`]** sharing
/// [`UiPassRenderer`]'s bundled Noto Mono font system and glyph atlas.
pub struct ArgusOverlayPass {
    target_format: wgpu::TextureFormat,
    atlas_generation: u64,
    viewport_bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    pipeline: wgpu::RenderPipeline,
    viewport_buffer: GrowableGpuBuffer,
    viewport_bind_group: wgpu::BindGroup,
    vertex_buffer: GrowableGpuBuffer,
    index_buffer: GrowableGpuBuffer,
    text_renderer: glyphon::TextRenderer,

    // Reusable per-frame CPU staging buffers
    vertices: DynamicSlicePacker<OverlayVertex>,
    indices: DynamicSlicePacker<u32>,
    prepared_index_count: u32,
    prepared_text_count: usize,
}

impl core::fmt::Debug for ArgusOverlayPass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArgusOverlayPass")
            .field("target_format", &self.target_format)
            .field("atlas_generation", &self.atlas_generation)
            .field("prepared_index_count", &self.prepared_index_count)
            .field("prepared_text_count", &self.prepared_text_count)
            .finish()
    }
}

impl ArgusOverlayPass {
    /// Initializes an [`ArgusOverlayPass`] targeting `target_format`, allocating a dedicated
    /// [`glyphon::TextRenderer`] against `ui_pass`'s shared bundled-font `TextAtlas`.
    pub fn new(
        device: &wgpu::Device,
        ui_pass: &mut UiPassRenderer,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let viewport_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-argus-overlay-viewport-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: core::num::NonZeroU64::new(core::mem::size_of::<
                        OverlayViewportUniform,
                    >() as u64),
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-argus-overlay-pipeline-layout"),
            bind_group_layouts: &[&viewport_bgl],
            push_constant_ranges: &[],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-argus-overlay-shader"),
            source: wgpu::ShaderSource::Wgsl(ARGUS_OVERLAY_SHADER_WGSL.into()),
        });

        let pipeline = create_overlay_pipeline(device, &pipeline_layout, &shader, target_format);

        let viewport_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-argus-overlay-viewport-uniform",
            core::mem::size_of::<OverlayViewportUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let viewport_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-argus-overlay-viewport-bg"),
            layout: &viewport_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: viewport_buffer.buffer().as_entire_binding(),
            }],
        });

        let vertex_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-argus-overlay-vertices",
            INITIAL_OVERLAY_VERTEX_CAPACITY,
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-argus-overlay-indices",
            INITIAL_OVERLAY_INDEX_CAPACITY,
            wgpu::BufferUsages::INDEX,
        );

        let atlas_generation = ui_pass.atlas_generation();
        let text_renderer = glyphon::TextRenderer::new(
            ui_pass.text_atlas_mut(),
            device,
            wgpu::MultisampleState::default(),
            None,
        );

        Self {
            target_format,
            atlas_generation,
            viewport_bgl,
            pipeline_layout,
            shader,
            pipeline,
            viewport_buffer,
            viewport_bind_group,
            vertex_buffer,
            index_buffer,
            text_renderer,
            vertices: DynamicSlicePacker::new(),
            indices: DynamicSlicePacker::new(),
            prepared_index_count: 0,
            prepared_text_count: 0,
        }
    }

    /// Returns the active render-target pixel format for this overlay pass.
    #[inline]
    pub const fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Returns total persistent GPU buffer VRAM bytes owned directly by this overlay pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.viewport_buffer
            .capacity()
            .saturating_add(self.vertex_buffer.capacity())
            .saturating_add(self.index_buffer.capacity())
    }

    /// Returns `true` when at least one overlay triangle or badge text run is staged for draw.
    #[inline]
    pub(crate) const fn has_draws(&self) -> bool {
        self.prepared_index_count > 0 || self.prepared_text_count > 0
    }

    /// Returns the number of Set-of-Mark text badges prepared for the current frame.
    #[inline]
    pub(crate) const fn prepared_text_count(&self) -> usize {
        self.prepared_text_count
    }

    /// Lazily rebuilds the overlay render pipeline and/or dedicated [`glyphon::TextRenderer`] when
    /// `target_format` changes or `ui_pass`'s shared `TextAtlas` generation advances.
    pub fn ensure_target_format(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui_pass: &mut UiPassRenderer,
        target_format: wgpu::TextureFormat,
    ) {
        ui_pass.ensure_target_format(device, queue, target_format);
        let current_gen = ui_pass.atlas_generation();

        if self.target_format != target_format {
            self.target_format = target_format;
            self.pipeline =
                create_overlay_pipeline(device, &self.pipeline_layout, &self.shader, target_format);
        }
        if self.atlas_generation != current_gen {
            self.atlas_generation = current_gen;
            self.text_renderer = glyphon::TextRenderer::new(
                ui_pass.text_atlas_mut(),
                device,
                wgpu::MultisampleState::default(),
                None,
            );
        }
    }

    /// Stages all enabled overlays pre-pass (12-edge clipped wireframes, velocity arrows,
    /// Set-of-Mark bounding boxes, clamped badge pills, and dedicated `glyphon::TextRenderer`
    /// badge text) and returns the deterministic [`SetOfMarkTable`].
    ///
    /// Does NOT call `TextAtlas::trim()` so `PASS_UI_OVERLAY` glyphs prepared earlier in the same
    /// unsubmitted frame remain intact until post-submission trimming.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ui_pass: &mut UiPassRenderer,
        target_format: wgpu::TextureFormat,
        target_width: u32,
        target_height: u32,
        view_proj: Mat4,
        overlays: &ArgusOverlayInput,
    ) -> RenderResult<SetOfMarkTable> {
        self.vertices.clear();
        self.indices.clear();
        self.prepared_index_count = 0;
        self.prepared_text_count = 0;

        if target_width == 0 || target_height == 0 || overlays.enabled.is_empty() {
            return Ok(SetOfMarkTable::default());
        }

        self.ensure_target_format(device, queue, ui_pass, target_format);

        let viewport = [target_width, target_height];
        let w_f = target_width as f32;
        let h_f = target_height as f32;

        // 1. Physics collider wireframes (underneath Set-of-Mark annotations).
        if overlays.enabled.contains(&ArgusOverlayKind::Colliders) {
            for collider in &overlays.colliders {
                emit_collider_wireframe(
                    &mut self.vertices,
                    &mut self.indices,
                    collider,
                    view_proj,
                    viewport,
                )?;
            }
        }

        // 2. Velocity vectors & arrowheads.
        if overlays.enabled.contains(&ArgusOverlayKind::Velocities) {
            for velocity in &overlays.velocities {
                emit_velocity_arrow(
                    &mut self.vertices,
                    &mut self.indices,
                    velocity,
                    view_proj,
                    viewport,
                )?;
            }
        }

        // 3. Navigation mesh wireframe edges & active path segments.
        if overlays.enabled.contains(&ArgusOverlayKind::Navmesh) {
            emit_navmesh_segments(
                &mut self.vertices,
                &mut self.indices,
                &overlays.navmesh_segments,
                view_proj,
                viewport,
            )?;
        }

        // 4. Set-of-Mark bounding boxes, clamped badge pills, and shaped `[#<id> <label>]` text.
        let som_table = if overlays.enabled.contains(&ArgusOverlayKind::SetOfMark) {
            build_set_of_mark_table(&overlays.set_of_mark_targets, view_proj, viewport)
        } else {
            SetOfMarkTable::default()
        };

        let mut staged_badges: Vec<StagedBadgeText> = Vec::with_capacity(som_table.entries.len());
        if !som_table.entries.is_empty() {
            let (font_system, default_family, _swash_cache, _glyphon_viewport, _text_atlas, _cache) =
                ui_pass.glyphon_parts_mut();
            let attrs = glyphon::Attrs::new().family(glyphon::Family::Name(default_family));
            let metrics = glyphon::Metrics::new(BADGE_FONT_SIZE_PX, BADGE_LINE_HEIGHT_PX);

            for entry in &som_table.entries {
                let [bx, by, bw, bh] = entry.bbox_px;
                // Bounding box border
                push_rect_border(
                    &mut self.vertices,
                    &mut self.indices,
                    [bx as f32, by as f32, bw as f32, bh as f32],
                    DEFAULT_OVERLAY_STROKE_WIDTH_PX,
                    OVERLAY_COLOR_SET_OF_MARK_BORDER,
                )?;

                // Shape `[#<id> <label>]` using the shared deterministic Noto Mono FontSystem
                // so the badge pill wraps the actual shaped advance width tightly.
                let badge_text = format!("[#{} {}]", entry.id, entry.entity);
                let mut buffer = glyphon::Buffer::new(font_system, metrics);
                buffer.set_wrap(font_system, glyphon::Wrap::None);
                buffer.set_size(font_system, None, Some(BADGE_LINE_HEIGHT_PX + 2.0));
                buffer.set_text(font_system, &badge_text, &attrs, glyphon::Shaping::Basic);
                buffer.shape_until_scroll(font_system, false);

                let measured_w = buffer
                    .layout_runs()
                    .map(|run| run.line_w)
                    .fold(0.0_f32, f32::max)
                    .max((badge_text.len() as f32) * (BADGE_FONT_SIZE_PX * 0.6));

                let raw_pill_w = (measured_w + 2.0 * BADGE_PAD_X_PX).ceil();
                let raw_pill_h = (BADGE_LINE_HEIGHT_PX + 2.0 * BADGE_PAD_Y_PX).ceil();
                let pill_w = raw_pill_w.min(w_f).max(1.0);
                let pill_h = raw_pill_h.min(h_f).max(1.0);

                let pref_x = bx as f32;
                let pref_y = if (by as f32) >= pill_h + 2.0 {
                    (by as f32) - pill_h - 2.0
                } else {
                    by as f32
                };
                let pill_x = pref_x.clamp(0.0, (w_f - pill_w).max(0.0));
                let pill_y = pref_y.clamp(0.0, (h_f - pill_h).max(0.0));

                // Dark semi-transparent badge pill background + crisp 1 px border
                push_rect_filled(
                    &mut self.vertices,
                    &mut self.indices,
                    pill_x,
                    pill_y,
                    pill_x + pill_w,
                    pill_y + pill_h,
                    OVERLAY_COLOR_SET_OF_MARK_PILL_BG,
                )?;
                push_rect_border(
                    &mut self.vertices,
                    &mut self.indices,
                    [pill_x, pill_y, pill_w, pill_h],
                    1.0,
                    OVERLAY_COLOR_SET_OF_MARK_BORDER,
                )?;

                let bounds = glyphon::TextBounds {
                    left: (pill_x.floor() as i32).clamp(0, target_width as i32),
                    top: (pill_y.floor() as i32).clamp(0, target_height as i32),
                    right: ((pill_x + pill_w).ceil() as i32).clamp(0, target_width as i32),
                    bottom: ((pill_y + pill_h).ceil() as i32).clamp(0, target_height as i32),
                };

                staged_badges.push(StagedBadgeText {
                    buffer,
                    left_px: pill_x + BADGE_PAD_X_PX,
                    top_px: pill_y + BADGE_PAD_Y_PX,
                    bounds,
                });
            }
        }

        if self.indices.is_empty() && staged_badges.is_empty() {
            return Ok(som_table);
        }

        // 4. Single pre-pass GPU upload for viewport uniform + contiguous overlay geometry.
        let viewport_uniform = OverlayViewportUniform {
            viewport: [w_f, h_f, 1.0 / w_f, 1.0 / h_f],
            flags: [output_needs_srgb_encode_flag(target_format), 0, 0, 0],
        };
        if self.viewport_buffer.write_contiguous(
            device,
            queue,
            bytemuck::bytes_of(&viewport_uniform),
        ) {
            self.viewport_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-argus-overlay-viewport-bg"),
                layout: &self.viewport_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.viewport_buffer.buffer().as_entire_binding(),
                }],
            });
        }

        if !self.vertices.is_empty() && !self.indices.is_empty() {
            self.vertex_buffer
                .write_contiguous(device, queue, self.vertices.as_bytes());
            self.index_buffer
                .write_contiguous(device, queue, self.indices.as_bytes());
            self.prepared_index_count = u32::try_from(self.indices.len()).map_err(|_| {
                RenderError::pipeline("Argus overlay index count overflowed u32::MAX")
            })?;
        }

        // 5. Prepare dedicated `glyphon::TextRenderer` against shared `UiPassRenderer` font/atlas.
        if !staged_badges.is_empty() {
            let (font_system, _default_family, swash_cache, glyphon_viewport, text_atlas, _cache) =
                ui_pass.glyphon_parts_mut();

            glyphon_viewport.update(
                queue,
                glyphon::Resolution {
                    width: target_width,
                    height: target_height,
                },
            );

            let badge_color = glyphon::Color::rgba(255, 255, 255, 255);
            let text_areas: Vec<glyphon::TextArea<'_>> = staged_badges
                .iter()
                .map(|b| glyphon::TextArea {
                    buffer: &b.buffer,
                    left: b.left_px,
                    top: b.top_px,
                    scale: 1.0,
                    bounds: b.bounds,
                    default_color: badge_color,
                    custom_glyphs: &[],
                })
                .collect();

            self.text_renderer
                .prepare(
                    device,
                    queue,
                    font_system,
                    text_atlas,
                    glyphon_viewport,
                    text_areas,
                    swash_cache,
                )
                .map_err(|err| {
                    RenderError::pipeline(format!(
                        "ArgusOverlayPass glyphon TextRenderer::prepare failed: {err}"
                    ))
                })?;

            self.prepared_text_count = staged_badges.len();
        }

        Ok(som_table)
    }

    /// Encodes the prepared overlay geometry and dedicated `glyphon` Set-of-Mark badges in a
    /// single `LoadOp::Load` render pass using shared immutable access to `ui_pass`'s atlas.
    pub(crate) fn encode_prepared(
        &self,
        ui_pass: &UiPassRenderer,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        target_view: &wgpu::TextureView,
        target_width: u32,
        target_height: u32,
    ) -> RenderResult<()> {
        if !self.has_draws() || target_width == 0 || target_height == 0 {
            return Ok(());
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tethys-argus-overlay-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if self.prepared_index_count > 0 {
            pass.set_scissor_rect(0, 0, target_width, target_height);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.viewport_bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.buffer().slice(..));
            pass.set_index_buffer(
                self.index_buffer.buffer().slice(..),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed(0..self.prepared_index_count, 0, 0..1);
            counters.record_indexed_draw(self.prepared_index_count, 1);
        }

        if self.prepared_text_count > 0 {
            pass.set_scissor_rect(0, 0, target_width, target_height);
            let (text_atlas, glyphon_viewport) = ui_pass.glyphon_render_parts();
            self.text_renderer
                .render(text_atlas, glyphon_viewport, &mut pass)
                .map_err(|err| {
                    RenderError::pipeline(format!(
                        "ArgusOverlayPass glyphon TextRenderer::render failed: {err}"
                    ))
                })?;
            counters.record_draw(6, self.prepared_text_count as u32);
        }

        Ok(())
    }
}

fn create_overlay_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tethys-argus-overlay-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_argus_overlay"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[OverlayVertex::desc()],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_argus_overlay"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{CameraProjectionMode, RenderCamera};
    use tethys_sim::WorldProfile;

    fn test_perspective_view_proj(viewport: [u32; 2]) -> Mat4 {
        let cam = RenderCamera {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -5.0],
            up: [0.0, 1.0, 0.0],
            near: 0.5,
            far: 100.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: core::f32::consts::FRAC_PI_3,
            },
        };
        cam.compute_camera_matrices(viewport, WorldProfile::Full3D)
            .expect("valid camera")
            .view_proj
    }

    #[test]
    fn clip_segment_to_near_plane_handles_inside_behind_and_straddling() {
        let vp = test_perspective_view_proj([320, 240]);

        // Both strictly in front of near plane (z = -2, z = -4): unchanged.
        let p_a = vp * Vec4::new(-0.5, 0.0, -2.0, 1.0);
        let p_b = vp * Vec4::new(0.5, 0.0, -4.0, 1.0);
        let (c0, c1) = clip_segment_to_near_plane(p_a, p_b).expect("both in front");
        assert!((c0 - p_a).length() < 1e-5);
        assert!((c1 - p_b).length() < 1e-5);

        // Both strictly behind camera (z = +1, z = +3): culled.
        let behind_a = vp * Vec4::new(0.0, 0.0, 1.0, 1.0);
        let behind_b = vp * Vec4::new(0.0, 0.0, 3.0, 1.0);
        assert!(clip_segment_to_near_plane(behind_a, behind_b).is_none());

        // Both between eye and near plane (z = -0.1, z = -0.4, near = 0.5): culled.
        let pre_near_a = vp * Vec4::new(0.0, 0.0, -0.1, 1.0);
        let pre_near_b = vp * Vec4::new(0.0, 0.0, -0.4, 1.0);
        assert!(clip_segment_to_near_plane(pre_near_a, pre_near_b).is_none());

        // Straddling near plane: (0.5, 0.0, -1.5) -> (0.5, 0.0, +0.5) crosses z = -0.5 at t = 0.5.
        let front = vp * Vec4::new(0.5, 0.0, -1.5, 1.0);
        let back = vp * Vec4::new(0.5, 0.0, 0.5, 1.0);
        let (cf, cb) = clip_segment_to_near_plane(front, back).expect("straddling survives");
        assert!((cf - front).length() < 1e-5);
        assert!(cb.z.abs() < 1e-4, "clipped z should be ~0, got {}", cb.z);
        assert!(
            (cb.w - 0.5).abs() < 1e-4,
            "clipped w at near=0.5 should be ~0.5, got {}",
            cb.w
        );
        // Expected world intersection (0.5, 0.0, -0.5) projects to the same clip point as `cb`.
        let expected_near = vp * Vec4::new(0.5, 0.0, -0.5, 1.0);
        assert!((cb - expected_near).length() < 1e-4);

        // Non-finite inputs return None.
        assert!(clip_segment_to_near_plane(Vec4::NAN, p_a).is_none());
    }

    #[test]
    fn project_world_aabb_culls_offscreen_and_preserves_near_plane_straddling_extent() {
        let viewport = [320, 240];
        let vp = test_perspective_view_proj(viewport);

        // 1. Centered visible box at z in [-5.5, -4.5]
        let visible =
            project_world_aabb_to_screen([-0.5, -0.5, -5.5], [0.5, 0.5, -4.5], vp, viewport)
                .expect("centered box must be visible");
        assert!(visible[2] >= 1 && visible[3] >= 1);
        assert!(visible[0] + visible[2] <= viewport[0]);
        assert!(visible[1] + visible[3] <= viewport[1]);

        // 2. Completely off-screen to the left (x in [-20, -18], z in [-5, -4]) -> None!
        assert!(
            project_world_aabb_to_screen([-20.0, -0.5, -5.0], [-18.0, 0.5, -4.0], vp, viewport)
                .is_none(),
            "off-screen left AABB must be culled"
        );

        // 3. Strictly behind camera (z in [+2, +4]) -> None!
        assert!(
            project_world_aabb_to_screen([-0.5, -0.5, 2.0], [0.5, 0.5, 4.0], vp, viewport)
                .is_none(),
            "behind-camera AABB must be culled"
        );

        // 4. Near-plane straddling box: z in [-2.0, +0.5], x/y in [-0.25, +0.25].
        //    Far face at z = -2.0 is MUCH narrower on screen than near-plane cross-section at z = -0.5.
        let far_face_only =
            project_world_aabb_to_screen([-0.25, -0.25, -2.0], [0.25, 0.25, -2.0], vp, viewport)
                .expect("far face visible");
        let straddling =
            project_world_aabb_to_screen([-0.25, -0.25, -2.0], [0.25, 0.25, 0.5], vp, viewport)
                .expect("straddling box must survive");
        assert!(
            straddling[2] > far_face_only[2] * 2 && straddling[3] > far_face_only[3] * 2,
            "12-edge near-plane clipping must expand to near-plane cross-section (straddling={straddling:?}, far_face={far_face_only:?})"
        );
    }

    #[test]
    fn build_set_of_mark_table_sorts_deterministically_and_assigns_ids_after_culling() {
        let viewport = [320, 240];
        let vp = test_perspective_view_proj(viewport);

        let targets = vec![
            SetOfMarkTarget {
                entity_id: EntityId {
                    index: 10,
                    generation: 1,
                },
                label: "crate_far".to_owned(),
                world_aabb_min: [-0.5, -0.5, -6.0],
                world_aabb_max: [0.5, 0.5, -5.0],
            },
            SetOfMarkTarget {
                entity_id: EntityId {
                    index: 1,
                    generation: 1,
                },
                label: "offscreen_left".to_owned(),
                world_aabb_min: [-50.0, -0.5, -5.0],
                world_aabb_max: [-49.0, 0.5, -4.0],
            },
            SetOfMarkTarget {
                entity_id: EntityId {
                    index: 2,
                    generation: 1,
                },
                label: "behind_cam".to_owned(),
                world_aabb_min: [-0.5, -0.5, 3.0],
                world_aabb_max: [0.5, 0.5, 4.0],
            },
            SetOfMarkTarget {
                entity_id: EntityId {
                    index: 5,
                    generation: 1,
                },
                label: "door_14".to_owned(),
                world_aabb_min: [0.5, -0.5, -4.0],
                world_aabb_max: [1.5, 0.5, -3.0],
            },
        ];

        let table = build_set_of_mark_table(&targets, vp, viewport);
        assert_eq!(table.entries.len(), 2);
        assert_eq!(table.entries[0].id, "1");
        assert_eq!(table.entries[0].entity, "door_14");
        assert_eq!(table.entries[1].id, "2");
        assert_eq!(table.entries[1].entity, "crate_far");
        assert_eq!(table.mapping.get("1").map(String::as_str), Some("door_14"));
        assert_eq!(
            table.mapping.get("2").map(String::as_str),
            Some("crate_far")
        );
        assert_eq!(table.mapping.len(), 2);
    }

    #[test]
    fn procedural_collider_proxy_meshes_validate_and_have_outward_ccw_winding() {
        let shapes = [
            ColliderOverlayShape::Cuboid {
                half_extents: [0.5, 1.0, 0.25],
            },
            ColliderOverlayShape::Ball { radius: 0.75 },
            ColliderOverlayShape::CapsuleY {
                half_height: 0.6,
                radius: 0.35,
            },
            ColliderOverlayShape::CapsuleX {
                half_height: 0.6,
                radius: 0.35,
            },
        ];

        for shape in shapes {
            let cooked = build_collider_proxy_cooked_mesh(shape);
            cooked.validate().expect("proxy CookedMesh must validate");

            let (gpu_verts, idxs) = build_collider_proxy_mesh(shape);
            assert!(!gpu_verts.is_empty());
            assert!(!idxs.is_empty());
            assert_eq!(idxs.len() % 3, 0);

            if matches!(shape, ColliderOverlayShape::Cuboid { .. }) {
                assert_eq!(gpu_verts.len(), 24);
                assert_eq!(idxs.len(), 36);
            }

            // Verify unit normals, unit orthogonal tangents, and canonicalized zeros.
            for v in &gpu_verts {
                let n = Vec3::from_array(v.normal);
                let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                assert!(
                    (n.length() - 1.0).abs() < 1e-4,
                    "normal must be unit length for {shape:?}: {n:?}"
                );
                assert!(
                    (t.length() - 1.0).abs() < 1e-4,
                    "tangent must be unit length for {shape:?}: {t:?}"
                );
                assert!(
                    n.dot(t).abs() < 1e-4,
                    "tangent must be orthogonal to normal for {shape:?}: n={n:?}, t={t:?}"
                );
                assert!(
                    v.tangent[3].abs() == 1.0,
                    "tangent handedness must be ±1.0 for {shape:?}: {}",
                    v.tangent[3]
                );
            }

            // Verify every triangle has strictly outward CCW winding relative to its vertex normals
            // and consistent MikkTSpace tangent handedness (`cross(N, T) * tangent.w` aligns with `dP/dv`).
            for tri in idxs.chunks_exact(3) {
                let v0 = gpu_verts[tri[0] as usize];
                let v1 = gpu_verts[tri[1] as usize];
                let v2 = gpu_verts[tri[2] as usize];
                let p0 = Vec3::from_array(v0.pos);
                let p1 = Vec3::from_array(v1.pos);
                let p2 = Vec3::from_array(v2.pos);
                let face_n = (p1 - p0).cross(p2 - p0);
                let avg_n = Vec3::from_array(v0.normal)
                    + Vec3::from_array(v1.normal)
                    + Vec3::from_array(v2.normal);
                assert!(
                    face_n.dot(avg_n) > 0.0,
                    "triangle winding must be outward CCW for {shape:?}"
                );

                let uv0 = Vec2::from_array(v0.uv0);
                let uv1 = Vec2::from_array(v1.uv0);
                let uv2 = Vec2::from_array(v2.uv0);
                let duv1 = uv1 - uv0;
                let duv2 = uv2 - uv0;
                let det = duv1.x * duv2.y - duv1.y * duv2.x;
                if det.abs() > 1e-6 {
                    let dp_dv = ((p2 - p0) * duv1.x - (p1 - p0) * duv2.x) / det;
                    for v in [v0, v1, v2] {
                        let n = Vec3::from_array(v.normal);
                        let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                        let bitangent = n.cross(t) * v.tangent[3];
                        assert!(
                            bitangent.dot(dp_dv) > 0.0,
                            "tangent handedness must match UV bitangent for {shape:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn emit_velocity_arrow_omits_arrowhead_when_tip_clipped_by_near_plane() {
        let viewport = [320, 240];
        let vp = test_perspective_view_proj(viewport);

        // 1. Fully in front of near plane (origin at z=-3, velocity pointing -X): shaft + 2 wings = 3 quads.
        let mut verts = DynamicSlicePacker::new();
        let mut idxs = DynamicSlicePacker::new();
        let visible_arrow = VelocityOverlayItem::new([0.0, 0.0, -3.0], [-4.0, 0.0, 0.0]);
        emit_velocity_arrow(&mut verts, &mut idxs, &visible_arrow, vp, viewport)
            .expect("emit visible arrow");
        assert_eq!(verts.len(), 12, "shaft + 2 arrowhead wings = 12 vertices");
        assert_eq!(idxs.len(), 18, "shaft + 2 arrowhead wings = 18 indices");

        // 2. Origin in front of near plane (x=0.2, z=-1.0), velocity pointing +Z (visual_len=2.0 ->
        //    tip at z=+1.0 behind near plane): only the clipped shaft quad should be emitted, with
        //    NO false arrowhead at the clip boundary.
        verts.clear();
        idxs.clear();
        let piercing_arrow = VelocityOverlayItem::new([0.2, 0.0, -1.0], [0.0, 0.0, 8.0]);
        emit_velocity_arrow(&mut verts, &mut idxs, &piercing_arrow, vp, viewport)
            .expect("emit near-plane piercing arrow");
        assert_eq!(
            verts.len(),
            4,
            "near-plane clipped tip must emit shaft only (no false arrowhead)"
        );
        assert_eq!(idxs.len(), 6);
    }

    #[test]
    fn navmesh_overlay_kind_serde_canonicalization_and_segment_capping() {
        use serde::de::IntoDeserializer;

        #[derive(Debug)]
        struct DummySerError(String);

        impl core::fmt::Display for DummySerError {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl std::error::Error for DummySerError {}

        impl serde::ser::Error for DummySerError {
            fn custom<T: core::fmt::Display>(msg: T) -> Self {
                Self(msg.to_string())
            }
        }

        struct UnitVariantNameCapture;

        impl serde::Serializer for UnitVariantNameCapture {
            type Ok = &'static str;
            type Error = DummySerError;
            type SerializeSeq = serde::ser::Impossible<&'static str, DummySerError>;
            type SerializeTuple = serde::ser::Impossible<&'static str, DummySerError>;
            type SerializeTupleStruct = serde::ser::Impossible<&'static str, DummySerError>;
            type SerializeTupleVariant = serde::ser::Impossible<&'static str, DummySerError>;
            type SerializeMap = serde::ser::Impossible<&'static str, DummySerError>;
            type SerializeStruct = serde::ser::Impossible<&'static str, DummySerError>;
            type SerializeStructVariant = serde::ser::Impossible<&'static str, DummySerError>;

            fn serialize_bool(self, _: bool) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_i8(self, _: i8) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_i16(self, _: i16) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_i32(self, _: i32) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_i64(self, _: i64) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_u8(self, _: u8) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_u16(self, _: u16) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_u32(self, _: u32) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_u64(self, _: u64) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_f32(self, _: f32) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_f64(self, _: f64) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_char(self, _: char) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_str(self, _: &str) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_unit_variant(
                self,
                _: &'static str,
                _: u32,
                variant: &'static str,
            ) -> Result<Self::Ok, Self::Error> {
                Ok(variant)
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                _: &'static str,
                _: &T,
            ) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: &T,
            ) -> Result<Self::Ok, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_tuple_struct(
                self,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeTupleStruct, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_tuple_variant(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeTupleVariant, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_struct(
                self,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeStruct, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
            fn serialize_struct_variant(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeStructVariant, Self::Error> {
                Err(serde::ser::Error::custom("unexpected"))
            }
        }

        // 1. Canonical string + serde round-trip ("navmesh").
        assert_eq!(ArgusOverlayKind::Navmesh.as_str(), "navmesh");
        let wire_name = ArgusOverlayKind::Navmesh
            .serialize(UnitVariantNameCapture)
            .expect("serialize ArgusOverlayKind::Navmesh");
        assert_eq!(wire_name, "navmesh");
        let parsed: ArgusOverlayKind = ArgusOverlayKind::deserialize(wire_name.into_deserializer())
            .map_err(|e: serde::de::value::Error| e)
            .expect("deserialize navmesh");
        assert_eq!(parsed, ArgusOverlayKind::Navmesh);

        // 2. NavmeshOverlaySegment::{edge, path} canonicalize -0.0 -> +0.0 and apply canonical colors.
        let edge = NavmeshOverlaySegment::edge([-0.0, 1.5, -0.0], [2.0, -0.0, -3.0]);
        assert_eq!(edge.color, OVERLAY_COLOR_NAVMESH_EDGE);
        assert_eq!(edge.start[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(edge.start[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(edge.end[1].to_bits(), 0.0_f32.to_bits());

        let path = NavmeshOverlaySegment::path([-0.0, -0.0, 0.5], [1.0, 2.0, -0.0]);
        assert_eq!(path.color, OVERLAY_COLOR_NAVMESH_PATH);
        assert_eq!(path.start[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(path.start[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(path.end[2].to_bits(), 0.0_f32.to_bits());

        // 3. Non-finite coordinates/colors are skipped safely without panic.
        let viewport = [320, 240];
        let vp = test_perspective_view_proj(viewport);
        let mut verts = DynamicSlicePacker::new();
        let mut idxs = DynamicSlicePacker::new();
        let mixed_segments = [
            NavmeshOverlaySegment::edge([f32::NAN, 0.0, -3.0], [1.0, 0.0, -3.0]),
            NavmeshOverlaySegment::path([0.0, 0.0, -3.0], [f32::INFINITY, 0.0, -3.0]),
            NavmeshOverlaySegment {
                start: [-0.5, 0.0, -3.0],
                end: [0.5, 0.0, -3.0],
                color: [f32::NAN, 1.0, 0.0, 1.0],
            },
            NavmeshOverlaySegment::edge([-0.5, 0.0, -3.0], [0.5, 0.0, -3.0]),
        ];
        emit_navmesh_segments(&mut verts, &mut idxs, &mixed_segments, vp, viewport)
            .expect("emit mixed navmesh segments");
        assert_eq!(verts.len(), 4, "only the single finite segment should emit");
        assert_eq!(idxs.len(), 6);

        // 4. Hard cap at MAX_NAVMESH_OVERLAY_SEGMENTS.
        verts.clear();
        idxs.clear();
        let capped_segments = vec![
            NavmeshOverlaySegment::edge([-0.5, 0.0, -3.0], [0.5, 0.0, -3.0]);
            MAX_NAVMESH_OVERLAY_SEGMENTS + 32
        ];
        emit_navmesh_segments(&mut verts, &mut idxs, &capped_segments, vp, viewport)
            .expect("emit capped navmesh segments");
        assert_eq!(verts.len(), MAX_NAVMESH_OVERLAY_SEGMENTS * 4);
        assert_eq!(idxs.len(), MAX_NAVMESH_OVERLAY_SEGMENTS * 6);
    }
}
