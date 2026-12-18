//! Final UI pass (`taffy` `UiRect` quads, 9-slice panels, borders & Z-interleaved `glyphon` text).
//!
//! Consumes [`PresentationFrame::ui_primitives`] (already sorted by
//! `(effective_z_index, paint_order)` from `tethys-sim`'s `taffy` `UiTree`),
//! [`PresentationFrame::ui_visuals`], and [`PresentationFrame::scale_factor`], and renders:
//!
//! 1. Solid, bordered, textured, and 9-slice quads via `shaders/ui_quad.wgsl`.
//! 2. Crisp `glyphon = "0.9"` text using strictly the bundled deterministic font
//!    ([`crate::DEFAULT_UI_FONT_BYTES`]) with zero OS font discovery.
//! 3. Exact Z-order interleaving via contiguous [`UiRun::QuadRun`] / [`UiRun::TextRun`] runs:
//!    - ALL `QuadRun` vertices and indices across the entire UI pass are packed contiguously into
//!      persistent [`GrowableGpuBuffer`]s via **one** pre-pass upload (never repeated offset-`0`
//!      overwrites mid-frame).
//!    - ALL `glyphon::TextRenderer::prepare` calls execute **before** opening the UI
//!      `wgpu::RenderPass` using a pooled, reused `Vec<glyphon::TextRenderer>` so atlas growth
//!      completes prior to pass binding.
//!    - Immediately before every `TextRun` render, the pass resets
//!      `set_scissor_rect(0, 0, target_phys_width, target_phys_height)` so a preceding clipped
//!      `QuadRun` widget scissor never masks subsequent `glyphon` text.

use std::collections::BTreeMap;

use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::UiRect;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::pipeline::uniforms::output_needs_srgb_encode_flag;
use crate::presentation::{
    NineSliceInsets, PresentationFrame, TextureTag, UiRenderPrimitive, UiVisualStyle,
    validate_ui_scale_factor,
};
use crate::scene::{DynamicSlicePacker, GpuResourceRegistry, GrowableGpuBuffer};

/// Default line-height multiplier applied when [`tethys_sim::UiTextSpec::line_height_ratio`] is `None`.
pub const DEFAULT_UI_LINE_HEIGHT_RATIO: f32 = 1.25;

/// WGSL source for the UI quad / 9-slice / border shader (`shaders/ui_quad.wgsl`).
pub const UI_QUAD_SHADER_WGSL: &str = include_str!("../shaders/ui_quad.wgsl");

/// Initial vertex buffer capacity in bytes for [`UiPassRenderer`] (`16` KiB).
const INITIAL_UI_VERTEX_CAPACITY: u64 = 16 * 1024;

/// Initial index buffer capacity in bytes for [`UiPassRenderer`] (`8` KiB).
const INITIAL_UI_INDEX_CAPACITY: u64 = 8 * 1024;

/// Physical framebuffer scissor rectangle guaranteed to satisfy `width > 0`, `height > 0`,
/// `x + width <= target_phys_width`, and `y + height <= target_phys_height`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct PhysicalScissorRect {
    /// Left physical pixel origin (`>= 0`).
    pub x: u32,
    /// Top physical pixel origin (`>= 0`).
    pub y: u32,
    /// Scissor width in physical pixels (`> 0`).
    pub width: u32,
    /// Scissor height in physical pixels (`> 0`).
    pub height: u32,
}

impl PhysicalScissorRect {
    /// Converts this clamped physical scissor rectangle into a [`glyphon::TextBounds`] clip box.
    #[inline]
    pub fn to_text_bounds(self) -> glyphon::TextBounds {
        let left = i32::try_from(self.x).unwrap_or(i32::MAX);
        let top = i32::try_from(self.y).unwrap_or(i32::MAX);
        let right = i32::try_from(self.x.saturating_add(self.width)).unwrap_or(i32::MAX);
        let bottom = i32::try_from(self.y.saturating_add(self.height)).unwrap_or(i32::MAX);
        glyphon::TextBounds {
            left,
            top,
            right,
            bottom,
        }
    }
}

/// Converts a logical-pixel `clip_rect` into a clamped non-empty [`PhysicalScissorRect`] inside
/// `[0..target_phys_width, 0..target_phys_height]` using `scale_factor`.
///
/// Uses `[floor(x * scale), ceil((x + w) * scale)]` intersected against the physical framebuffer
/// bounds. Returns `None` for non-finite inputs, non-positive `scale_factor`, zero target extent,
/// negative/zero area, or completely offscreen rectangles so `wgpu::RenderPass::set_scissor_rect`
/// can never panic.
pub fn compute_physical_scissor_rect(
    clip_rect: UiRect,
    scale_factor: f32,
    target_phys_width: u32,
    target_phys_height: u32,
) -> Option<PhysicalScissorRect> {
    if target_phys_width == 0
        || target_phys_height == 0
        || !scale_factor.is_finite()
        || scale_factor <= 0.0
        || !clip_rect.x.is_finite()
        || !clip_rect.y.is_finite()
        || !clip_rect.w.is_finite()
        || !clip_rect.h.is_finite()
        || clip_rect.w <= 0.0
        || clip_rect.h <= 0.0
    {
        return None;
    }

    let scale = f64::from(scale_factor);
    let max_w = f64::from(target_phys_width);
    let max_h = f64::from(target_phys_height);

    let x0 = (f64::from(clip_rect.x) * scale).floor().clamp(0.0, max_w);
    let y0 = (f64::from(clip_rect.y) * scale).floor().clamp(0.0, max_h);
    let x1 = ((f64::from(clip_rect.x) + f64::from(clip_rect.w)) * scale)
        .ceil()
        .clamp(0.0, max_w);
    let y1 = ((f64::from(clip_rect.y) + f64::from(clip_rect.h)) * scale)
        .ceil()
        .clamp(0.0, max_h);

    let sx = x0 as u32;
    let sy = y0 as u32;
    let ex = x1 as u32;
    let ey = y1 as u32;

    if ex <= sx || ey <= sy {
        return None;
    }

    Some(PhysicalScissorRect {
        x: sx,
        y: sy,
        width: ex - sx,
        height: ey - sy,
    })
}

/// Selects the [`glyphon::ColorMode`] matching `target_format`.
///
/// - Hardware sRGB render targets (`target_format.is_srgb()`) use [`glyphon::ColorMode::Accurate`]
///   so `glyphon` converts sRGB glyph colors to linear before hardware sRGB encoding.
/// - Linear/unorm targets (`!target_format.is_srgb()`, e.g. `Rgba8Unorm`, `Bgra8Unorm`) use
///   [`glyphon::ColorMode::Web`] so sRGB glyph colors write directly without double-darkening.
#[inline]
pub fn color_mode_for_format(target_format: wgpu::TextureFormat) -> glyphon::ColorMode {
    if target_format.is_srgb() {
        glyphon::ColorMode::Accurate
    } else {
        glyphon::ColorMode::Web
    }
}

/// 32-byte per-vertex GPU record for `shaders/ui_quad.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiQuadVertex {
    /// Physical framebuffer pixel position `[x, y]` (`@location(0) Float32x2`).
    pub pos: [f32; 2],
    /// Normalized texture UV coordinates `[u, v]` (`@location(1) Float32x2`).
    pub uv: [f32; 2],
    /// Multiplicative RGBA color `[r, g, b, a]` (`@location(2) Float32x4`).
    pub color: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<UiQuadVertex>() == 32);
    assert!(core::mem::align_of::<UiQuadVertex>() == 4);
};

impl UiQuadVertex {
    /// Fixed vertex attribute layout matching `shaders/ui_quad.wgsl`.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 8,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 2,
        },
    ];

    /// Returns the `wgpu::VertexBufferLayout` for [`UiQuadVertex`].
    #[inline]
    pub const fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// 32-byte GPU uniform block for `ui_quad.wgsl` (`@group(0) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct UiViewportUniform {
    viewport: [f32; 4],
    flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<UiViewportUniform>() == 32);
    assert!(core::mem::size_of::<UiViewportUniform>() % 16 == 0);
};

/// Axis-aligned physical-pixel quad and normalized UV coordinates produced by UI geometry builders.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UiQuadGeometry {
    /// Left physical pixel X coordinate (`x0 < x1`).
    pub x0: f32,
    /// Top physical pixel Y coordinate (`y0 < y1`).
    pub y0: f32,
    /// Right physical pixel X coordinate (`x1 > x0`).
    pub x1: f32,
    /// Bottom physical pixel Y coordinate (`y1 > y0`).
    pub y1: f32,
    /// Left texture U coordinate.
    pub u0: f32,
    /// Top texture V coordinate.
    pub v0: f32,
    /// Right texture U coordinate.
    pub u1: f32,
    /// Bottom texture V coordinate.
    pub v1: f32,
}

#[inline]
fn sanitize_uv_rect(uv_rect: [f32; 4]) -> [f32; 4] {
    [
        if uv_rect[0].is_finite() {
            uv_rect[0]
        } else {
            0.0
        },
        if uv_rect[1].is_finite() {
            uv_rect[1]
        } else {
            0.0
        },
        if uv_rect[2].is_finite() {
            uv_rect[2]
        } else {
            1.0
        },
        if uv_rect[3].is_finite() {
            uv_rect[3]
        } else {
            1.0
        },
    ]
}

#[inline]
fn sanitize_insets(insets: NineSliceInsets) -> (f32, f32, f32, f32) {
    let clamp_non_neg = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    (
        clamp_non_neg(insets.left),
        clamp_non_neg(insets.right),
        clamp_non_neg(insets.top),
        clamp_non_neg(insets.bottom),
    )
}

/// Generates up to 9 non-degenerate textured sub-quads for a 9-slice panel in physical pixels.
///
/// `insets_phys` specifies the physical-pixel screen border widths (already scaled by
/// `scale_factor`), while `uv_insets_texels` specifies the unscaled texel border widths in the
/// source texture so HiDPI scaling stretches screen borders without consuming extra UV space.
///
/// # Degenerate Guards
/// - Returns an empty `Vec` when `rect_phys` has `w <= 0.0`, `h <= 0.0`, or non-finite values.
/// - Falls back to a single textured quad when `left + right == 0.0 && top + bottom == 0.0`.
/// - When `rect_phys[2] < left + right`, proportionally scales `left` and `right` by
///   `rect_phys[2] / (left + right)` (and identically for `top + bottom > rect_phys[3]`) so
///   interior quads never invert or produce negative dimensions.
pub fn generate_nine_slice_quads(
    rect_phys: [f32; 4],
    uv_rect: [f32; 4],
    insets_phys: NineSliceInsets,
    uv_insets_texels: NineSliceInsets,
    tex_size: [f32; 2],
) -> Vec<UiQuadGeometry> {
    let [x, y, w, h] = rect_phys;
    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0
    {
        return Vec::new();
    }

    let [u0, v0, u1, v1] = sanitize_uv_rect(uv_rect);
    let (left, right, top, bottom) = sanitize_insets(insets_phys);
    let (uv_left, uv_right, uv_top, uv_bottom) = sanitize_insets(uv_insets_texels);

    if left + right == 0.0 && top + bottom == 0.0 {
        return vec![UiQuadGeometry {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
            u0,
            v0,
            u1,
            v1,
        }];
    }

    let h_sum = f64::from(left) + f64::from(right);
    let (l_px, r_px) = if h_sum > f64::from(w) && h_sum > 0.0 {
        let s = f64::from(w) / h_sum;
        ((f64::from(left) * s) as f32, (f64::from(right) * s) as f32)
    } else {
        (left, right)
    };

    let v_sum = f64::from(top) + f64::from(bottom);
    let (t_px, b_px) = if v_sum > f64::from(h) && v_sum > 0.0 {
        let s = f64::from(h) / v_sum;
        ((f64::from(top) * s) as f32, (f64::from(bottom) * s) as f32)
    } else {
        (top, bottom)
    };

    let u_span = u1 - u0;
    let v_span = v1 - v0;
    let (du_l, du_r) =
        compute_uv_inset_fractions(uv_left, uv_right, l_px, r_px, w, tex_size[0], u_span);
    let (dv_t, dv_b) =
        compute_uv_inset_fractions(uv_top, uv_bottom, t_px, b_px, h, tex_size[1], v_span);

    let x_mid_l = x + l_px;
    let x_mid_r = (x + w - r_px).max(x_mid_l);
    let xs = [x, x_mid_l, x_mid_r, x + w];

    let y_mid_t = y + t_px;
    let y_mid_b = (y + h - b_px).max(y_mid_t);
    let ys = [y, y_mid_t, y_mid_b, y + h];

    let us = [u0, u0 + u_span * du_l, u1 - u_span * du_r, u1];
    let vs = [v0, v0 + v_span * dv_t, v1 - v_span * dv_b, v1];

    let mut out = Vec::with_capacity(9);
    for row in 0..3 {
        let qy0 = ys[row];
        let qy1 = ys[row + 1];
        if qy1 <= qy0 {
            continue;
        }
        for col in 0..3 {
            let qx0 = xs[col];
            let qx1 = xs[col + 1];
            if qx1 <= qx0 {
                continue;
            }
            out.push(UiQuadGeometry {
                x0: qx0,
                y0: qy0,
                x1: qx1,
                y1: qy1,
                u0: us[col],
                v0: vs[row],
                u1: us[col + 1],
                v1: vs[row + 1],
            });
        }
    }
    out
}

#[inline]
fn compute_uv_inset_fractions(
    uv_raw_a: f32,
    uv_raw_b: f32,
    clamped_phys_a: f32,
    clamped_phys_b: f32,
    rect_extent: f32,
    tex_extent: f32,
    uv_span: f32,
) -> (f32, f32) {
    let uv_abs = f64::from(uv_span).abs();
    let (mut fa, mut fb) =
        if tex_extent.is_finite() && tex_extent > 0.0 && uv_abs.is_finite() && uv_abs > 0.0 {
            let du_a = f64::from(uv_raw_a).max(0.0) / f64::from(tex_extent);
            let du_b = f64::from(uv_raw_b).max(0.0) / f64::from(tex_extent);
            let du_sum = du_a + du_b;
            if !du_a.is_finite() || !du_b.is_finite() || !du_sum.is_finite() {
                return (0.0, 0.0);
            }
            let (du_a, du_b) = if du_sum > uv_abs {
                let scale = uv_abs / du_sum;
                (du_a * scale, du_b * scale)
            } else {
                (du_a, du_b)
            };
            (du_a / uv_abs, du_b / uv_abs)
        } else if rect_extent.is_finite() && rect_extent > 0.0 {
            (
                f64::from(clamped_phys_a).max(0.0) / f64::from(rect_extent),
                f64::from(clamped_phys_b).max(0.0) / f64::from(rect_extent),
            )
        } else {
            (0.0, 0.0)
        };
    let sum = fa + fb;
    if !fa.is_finite() || !fb.is_finite() || !sum.is_finite() {
        return (0.0, 0.0);
    }
    if sum > 1.0 {
        fa /= sum;
        fb /= sum;
    }
    ((fa as f32).clamp(0.0, 1.0), (fb as f32).clamp(0.0, 1.0))
}

/// Generates up to 4 non-overlapping physical-pixel border frame quads around `rect_phys`.
fn generate_border_quads(rect_phys: [f32; 4], border_width_phys: f32) -> Vec<UiQuadGeometry> {
    let [x, y, w, h] = rect_phys;
    if !x.is_finite()
        || !y.is_finite()
        || !w.is_finite()
        || !h.is_finite()
        || !border_width_phys.is_finite()
        || w <= 0.0
        || h <= 0.0
        || border_width_phys <= 0.0
    {
        return Vec::new();
    }

    let bw = border_width_phys.min(w * 0.5).min(h * 0.5);
    if bw <= 0.0 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(4);
    // Top bar
    out.push(UiQuadGeometry {
        x0: x,
        y0: y,
        x1: x + w,
        y1: y + bw,
        u0: 0.0,
        v0: 0.0,
        u1: 1.0,
        v1: 1.0,
    });
    // Bottom bar
    let bottom_y0 = (y + h - bw).max(y + bw);
    if y + h > bottom_y0 {
        out.push(UiQuadGeometry {
            x0: x,
            y0: bottom_y0,
            x1: x + w,
            y1: y + h,
            u0: 0.0,
            v0: 0.0,
            u1: 1.0,
            v1: 1.0,
        });
    }
    // Left & right interior vertical bars
    let inner_y0 = y + bw;
    let inner_y1 = bottom_y0;
    if inner_y1 > inner_y0 {
        out.push(UiQuadGeometry {
            x0: x,
            y0: inner_y0,
            x1: x + bw,
            y1: inner_y1,
            u0: 0.0,
            v0: 0.0,
            u1: 1.0,
            v1: 1.0,
        });
        let right_x0 = (x + w - bw).max(x + bw);
        if x + w > right_x0 {
            out.push(UiQuadGeometry {
                x0: right_x0,
                y0: inner_y0,
                x1: x + w,
                y1: inner_y1,
                u0: 0.0,
                v0: 0.0,
                u1: 1.0,
                v1: 1.0,
            });
        }
    }
    out
}

/// Single contiguous draw batch inside a [`UiRun::QuadRun`], referencing a disjoint range of the
/// frame's packed UI index buffer.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct UiQuadBatch {
    /// First `u32` index offset inside the frame's packed UI index buffer.
    pub first_index: u32,
    /// Number of `u32` indices to draw (multiple of 6).
    pub index_count: u32,
    /// Clamped non-empty physical scissor rectangle for this batch.
    pub scissor: PhysicalScissorRect,
    /// Bound UI texture handle ([`Handle::INVALID`] selects the 1x1 white fallback).
    pub texture: Handle<TextureTag>,
}

/// Contiguous Z-order execution run inside a UI pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UiRun {
    /// One or more consecutive quad batches rendered with `shaders/ui_quad.wgsl`.
    QuadRun {
        /// Sub-batches in exact Z/paint order sharing the pre-uploaded vertex and index buffers.
        batches: Vec<UiQuadBatch>,
    },
    /// Contiguous text run rendered by pooled `text_renderers[run_idx]`.
    TextRun {
        /// Index into the pooled `Vec<glyphon::TextRenderer>` (`0..text_runs.len()`).
        run_idx: usize,
        /// Number of visible text items prepared in this run.
        item_count: usize,
    },
}

/// Pre-scaled physical text item queued for a [`UiRun::TextRun`].
#[derive(Clone, Debug, PartialEq)]
pub struct UiTextDrawItem {
    /// UTF-8 text content to shape and rasterize.
    pub content: String,
    /// Left origin in physical framebuffer pixels.
    pub left_px: f32,
    /// Top origin in physical framebuffer pixels.
    pub top_px: f32,
    /// Layout box width in physical pixels (`> 0.0` enables word-wrap constraint when `wrap == true`).
    pub width_px: f32,
    /// Layout box height in physical pixels.
    pub height_px: f32,
    /// Scaled font size in physical pixels (`> 0.0`).
    pub font_size_px: f32,
    /// Scaled line height in physical pixels (`>= 1.0`).
    pub line_height_px: f32,
    /// Whether word wrapping is enabled.
    pub wrap: bool,
    /// Clamped physical clip rectangle mapped to [`glyphon::TextBounds`].
    pub bounds: glyphon::TextBounds,
    /// Glyph color converted to 8-bit RGBA for `glyphon`.
    pub color: glyphon::Color,
}

/// CPU-staged UI pass plan containing packed disjoint quad vertices/indices and alternating Z-runs.
#[derive(Clone, Debug, Default)]
pub struct UiPassPlan {
    /// All `QuadRun` vertices across the entire UI pass packed into one contiguous buffer.
    pub vertices: DynamicSlicePacker<UiQuadVertex>,
    /// All `QuadRun` `u32` triangle indices across the entire UI pass packed into one buffer.
    pub indices: DynamicSlicePacker<u32>,
    /// Exact Z-order alternating [`UiRun::QuadRun`] and [`UiRun::TextRun`] schedule.
    pub runs: Vec<UiRun>,
    /// Per-`TextRun` queued text items indexed by [`UiRun::TextRun::run_idx`].
    pub text_runs: Vec<Vec<UiTextDrawItem>>,
}

impl UiPassPlan {
    /// Clears all staged vertices, indices, and runs while retaining heap allocations across frames.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.runs.clear();
        self.text_runs.clear();
    }

    /// Returns `true` when zero quads and zero text runs are scheduled for this frame.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }
}

/// Partitions pre-sorted [`UiRenderPrimitive`] items into contiguous Z-interleaved
/// [`UiRun::QuadRun`] and [`UiRun::TextRun`] batches, packing all quad geometry into disjoint
/// ranges of `plan.vertices` / `plan.indices`.
///
/// For any primitive that carries both visible quad/border styling and text, its quad/border is
/// emitted first and its text immediately after so text always renders on top of its own container
/// while still being occluded by higher-Z primitives.
pub fn partition_ui_primitives(
    primitives: &[UiRenderPrimitive],
    ui_visuals: &BTreeMap<u64, UiVisualStyle>,
    scale_factor: f32,
    target_phys_width: u32,
    target_phys_height: u32,
    mut texture_size_px: impl FnMut(Handle<TextureTag>) -> Option<[f32; 2]>,
    plan: &mut UiPassPlan,
) -> RenderResult<()> {
    plan.clear();

    if target_phys_width == 0 || target_phys_height == 0 {
        return Ok(());
    }
    let scale = validate_ui_scale_factor(scale_factor)?;

    for prim in primitives {
        let Some(scissor) = compute_physical_scissor_rect(
            prim.clip_rect,
            scale,
            target_phys_width,
            target_phys_height,
        ) else {
            continue;
        };

        let style = ui_visuals
            .get(&prim.node_id_hash)
            .copied()
            .unwrap_or_default();

        let rect_phys = [
            canonicalize_zero_f32(prim.rect.x * scale),
            canonicalize_zero_f32(prim.rect.y * scale),
            canonicalize_zero_f32(prim.rect.w * scale),
            canonicalize_zero_f32(prim.rect.h * scale),
        ];
        if !rect_phys.iter().all(|v| v.is_finite()) {
            continue;
        }

        // 1. Background / Textured / 9-Slice quad(s)
        if rect_phys[2] > 0.0 && rect_phys[3] > 0.0 {
            let has_texture = style.texture.is_valid();
            let fill_color = resolve_fill_color(style.background_color, has_texture);
            if let Some(color) = fill_color {
                let tex_handle = if has_texture {
                    style.texture
                } else {
                    Handle::INVALID
                };
                if let Some(insets) = style.nine_slice {
                    let insets_phys = NineSliceInsets {
                        left: insets.left * scale,
                        right: insets.right * scale,
                        top: insets.top * scale,
                        bottom: insets.bottom * scale,
                    };
                    let tex_dims = if has_texture {
                        texture_size_px(tex_handle).unwrap_or([0.0, 0.0])
                    } else {
                        [0.0, 0.0]
                    };
                    let quads = generate_nine_slice_quads(
                        rect_phys,
                        style.uv_rect,
                        insets_phys,
                        insets,
                        tex_dims,
                    );
                    push_quads_to_plan(plan, scissor, tex_handle, color, &quads)?;
                } else {
                    let x1 = rect_phys[0] + rect_phys[2];
                    let y1 = rect_phys[1] + rect_phys[3];
                    if x1.is_finite() && y1.is_finite() {
                        let [u0, v0, u1, v1] = sanitize_uv_rect(style.uv_rect);
                        let quad = UiQuadGeometry {
                            x0: rect_phys[0],
                            y0: rect_phys[1],
                            x1,
                            y1,
                            u0,
                            v0,
                            u1,
                            v1,
                        };
                        push_quads_to_plan(plan, scissor, tex_handle, color, &[quad])?;
                    }
                }
            }

            // 2. Optional crisp border frame quads (rendered over fill, under text)
            if style.border_width.is_finite()
                && style.border_width > 0.0
                && style.border_color[3].is_finite()
                && style.border_color[3] > 0.0
            {
                let border_quads = generate_border_quads(rect_phys, style.border_width * scale);
                push_quads_to_plan(
                    plan,
                    scissor,
                    Handle::INVALID,
                    style.border_color,
                    &border_quads,
                )?;
            }
        }

        // 3. Optional text content (rendered after this primitive's own quad/border)
        if let Some(text) = &prim.text
            && !text.content.is_empty()
            && style.text_color[3].is_finite()
            && style.text_color[3] > 0.0
        {
            let logical_font_size = style.font_size_override.unwrap_or(text.font_size);
            if logical_font_size.is_finite() && logical_font_size > 0.0 {
                let font_size_px = logical_font_size * scale;
                let ratio = text
                    .line_height_ratio
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .unwrap_or(DEFAULT_UI_LINE_HEIGHT_RATIO);
                let line_height_px = (font_size_px * ratio).max(1.0);
                if font_size_px.is_finite()
                    && font_size_px > 0.0
                    && line_height_px.is_finite()
                    && line_height_px > 0.0
                {
                    let item = UiTextDrawItem {
                        content: text.content.clone(),
                        left_px: rect_phys[0],
                        top_px: rect_phys[1],
                        width_px: rect_phys[2].max(0.0),
                        height_px: rect_phys[3].max(0.0),
                        font_size_px,
                        line_height_px,
                        wrap: text.wrap,
                        bounds: scissor.to_text_bounds(),
                        color: rgba_f32_to_glyphon_color(style.text_color),
                    };
                    push_text_item_to_plan(plan, item);
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn resolve_fill_color(background_color: [f32; 4], has_texture: bool) -> Option<[f32; 4]> {
    let alpha = background_color[3];
    if alpha.is_finite() && alpha > 0.0 {
        return Some(background_color);
    }
    if has_texture
        && background_color[0] == 0.0
        && background_color[1] == 0.0
        && background_color[2] == 0.0
        && background_color[3] == 0.0
    {
        return Some([1.0, 1.0, 1.0, 1.0]);
    }
    None
}

#[inline]
fn rgba_f32_to_glyphon_color(rgba: [f32; 4]) -> glyphon::Color {
    let to_u8 = |v: f32| -> u8 {
        if !v.is_finite() {
            return 0;
        }
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    glyphon::Color::rgba(
        to_u8(rgba[0]),
        to_u8(rgba[1]),
        to_u8(rgba[2]),
        to_u8(rgba[3]),
    )
}

fn push_quads_to_plan(
    plan: &mut UiPassPlan,
    scissor: PhysicalScissorRect,
    texture: Handle<TextureTag>,
    color: [f32; 4],
    quads: &[UiQuadGeometry],
) -> RenderResult<()> {
    if quads.is_empty() {
        return Ok(());
    }

    let first_index = u32::try_from(plan.indices.len())
        .map_err(|_| RenderError::pipeline("UI index buffer count overflowed u32::MAX"))?;

    for q in quads {
        let base_vertex = u32::try_from(plan.vertices.len())
            .map_err(|_| RenderError::pipeline("UI vertex buffer count overflowed u32::MAX"))?;
        let verts = [
            UiQuadVertex {
                pos: [q.x0, q.y0],
                uv: [q.u0, q.v0],
                color,
            },
            UiQuadVertex {
                pos: [q.x1, q.y0],
                uv: [q.u1, q.v0],
                color,
            },
            UiQuadVertex {
                pos: [q.x1, q.y1],
                uv: [q.u1, q.v1],
                color,
            },
            UiQuadVertex {
                pos: [q.x0, q.y1],
                uv: [q.u0, q.v1],
                color,
            },
        ];
        plan.vertices.push_slice(&verts)?;
        let idxs = [
            base_vertex,
            base_vertex + 1,
            base_vertex + 2,
            base_vertex,
            base_vertex + 2,
            base_vertex + 3,
        ];
        plan.indices.push_slice(&idxs)?;
    }

    let added_indices = (quads.len() as u32)
        .checked_mul(6)
        .ok_or_else(|| RenderError::pipeline("UI quad index count overflow"))?;

    match plan.runs.last_mut() {
        Some(UiRun::QuadRun { batches }) => {
            if let Some(last) = batches.last_mut()
                && last.scissor == scissor
                && last.texture == texture
                && last.first_index + last.index_count == first_index
            {
                last.index_count += added_indices;
            } else {
                batches.push(UiQuadBatch {
                    first_index,
                    index_count: added_indices,
                    scissor,
                    texture,
                });
            }
        }
        _ => {
            plan.runs.push(UiRun::QuadRun {
                batches: vec![UiQuadBatch {
                    first_index,
                    index_count: added_indices,
                    scissor,
                    texture,
                }],
            });
        }
    }

    Ok(())
}

fn push_text_item_to_plan(plan: &mut UiPassPlan, item: UiTextDrawItem) {
    match plan.runs.last_mut() {
        Some(UiRun::TextRun {
            run_idx,
            item_count,
        }) => {
            plan.text_runs[*run_idx].push(item);
            *item_count += 1;
        }
        _ => {
            let run_idx = plan.text_runs.len();
            plan.text_runs.push(vec![item]);
            plan.runs.push(UiRun::TextRun {
                run_idx,
                item_count: 1,
            });
        }
    }
}

/// Per-frame GPU state prepared by [`UiPassRenderer::prepare_ui_pass`] for shared-immutable
/// render-pass encoding inside the declarative render graph.
pub(crate) struct PreparedUiPass {
    texture_bind_groups: BTreeMap<Handle<TextureTag>, wgpu::BindGroup>,
}

/// Persistent final UI pass renderer managing quad pipelines, disjoint pre-pass vertex/index
/// buffers, deterministic bundled-font `glyphon` text atlas, and pooled [`glyphon::TextRenderer`]s.
pub struct UiPassRenderer {
    target_format: wgpu::TextureFormat,
    viewport_bgl: wgpu::BindGroupLayout,
    texture_bgl: wgpu::BindGroupLayout,
    quad_pipeline_layout: wgpu::PipelineLayout,
    quad_shader: wgpu::ShaderModule,
    quad_pipeline: wgpu::RenderPipeline,
    viewport_buffer: GrowableGpuBuffer,
    viewport_bind_group: wgpu::BindGroup,
    vertex_buffer: GrowableGpuBuffer,
    index_buffer: GrowableGpuBuffer,

    // Deterministic bundled-font glyphon state
    font_system: glyphon::FontSystem,
    default_font_family: String,
    swash_cache: glyphon::SwashCache,
    glyphon_cache: glyphon::Cache,
    glyphon_viewport: glyphon::Viewport,
    text_atlas: glyphon::TextAtlas,
    atlas_generation: u64,
    text_renderers: Vec<glyphon::TextRenderer>,

    // Reusable CPU staging plan across frames
    plan: UiPassPlan,
}

impl core::fmt::Debug for UiPassRenderer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UiPassRenderer")
            .field("target_format", &self.target_format)
            .field("default_font_family", &self.default_font_family)
            .field("pooled_text_renderers", &self.text_renderers.len())
            .finish()
    }
}

impl UiPassRenderer {
    /// Creates a new [`UiPassRenderer`] configured for `target_format`.
    ///
    /// Deterministically loads **only** [`crate::DEFAULT_UI_FONT_BYTES`] into a fresh
    /// `glyphon::fontdb::Database` (never calling `glyphon::FontSystem::new()`), and initializes
    /// `glyphon::TextAtlas` with [`color_mode_for_format(target_format)`].
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let viewport_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-ui-viewport-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: core::num::NonZeroU64::new(core::mem::size_of::<
                        UiViewportUniform,
                    >() as u64),
                },
                count: None,
            }],
        });

        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-ui-texture-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let quad_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-ui-quad-pipeline-layout"),
            bind_group_layouts: &[&viewport_bgl, &texture_bgl],
            push_constant_ranges: &[],
        });

        let quad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-ui-quad-shader"),
            source: wgpu::ShaderSource::Wgsl(UI_QUAD_SHADER_WGSL.into()),
        });

        let quad_pipeline =
            create_ui_quad_pipeline(device, &quad_pipeline_layout, &quad_shader, target_format);

        let viewport_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-ui-viewport-uniform",
            core::mem::size_of::<UiViewportUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let viewport_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-ui-viewport-bg"),
            layout: &viewport_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: viewport_buffer.buffer().as_entire_binding(),
            }],
        });

        let vertex_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-ui-quad-vertices",
            INITIAL_UI_VERTEX_CAPACITY,
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-ui-quad-indices",
            INITIAL_UI_INDEX_CAPACITY,
            wgpu::BufferUsages::INDEX,
        );

        let (font_system, default_font_family) = create_deterministic_font_system();
        let swash_cache = glyphon::SwashCache::new();
        let glyphon_cache = glyphon::Cache::new(device);
        let glyphon_viewport = glyphon::Viewport::new(device, &glyphon_cache);
        let text_atlas = glyphon::TextAtlas::with_color_mode(
            device,
            queue,
            &glyphon_cache,
            target_format,
            color_mode_for_format(target_format),
        );

        Self {
            target_format,
            viewport_bgl,
            texture_bgl,
            quad_pipeline_layout,
            quad_shader,
            quad_pipeline,
            viewport_buffer,
            viewport_bind_group,
            vertex_buffer,
            index_buffer,
            font_system,
            default_font_family,
            swash_cache,
            glyphon_cache,
            glyphon_viewport,
            text_atlas,
            atlas_generation: 1,
            text_renderers: Vec::new(),
            plan: UiPassPlan::default(),
        }
    }

    /// Returns the active render-target pixel format for this UI pass renderer.
    #[inline]
    pub const fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Returns the number of pooled [`glyphon::TextRenderer`] instances currently retained.
    #[inline]
    pub fn pooled_text_renderer_count(&self) -> usize {
        self.text_renderers.len()
    }

    /// Returns the resolved font family name loaded from [`crate::DEFAULT_UI_FONT_BYTES`].
    #[inline]
    pub fn default_font_family(&self) -> &str {
        &self.default_font_family
    }

    /// Lazily reconfigures the quad pipeline, `glyphon::TextAtlas`, and pooled `TextRenderer`s if
    /// `target_format` differs from the currently active format.
    pub fn ensure_target_format(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) {
        if self.target_format == target_format {
            return;
        }
        self.target_format = target_format;
        self.quad_pipeline = create_ui_quad_pipeline(
            device,
            &self.quad_pipeline_layout,
            &self.quad_shader,
            target_format,
        );
        self.text_atlas = glyphon::TextAtlas::with_color_mode(
            device,
            queue,
            &self.glyphon_cache,
            target_format,
            color_mode_for_format(target_format),
        );
        self.atlas_generation = self.atlas_generation.wrapping_add(1).max(1);
        self.text_renderers.clear();
    }

    /// Returns the monotonic generation counter incremented whenever `text_atlas` is recreated
    /// (e.g. on target format change), enabling sibling passes with dedicated `TextRenderer`s
    /// to rebuild cleanly against the active atlas.
    #[inline]
    pub(crate) const fn atlas_generation(&self) -> u64 {
        self.atlas_generation
    }

    /// Provides mutable access to the shared bundled-font `glyphon` resources so sibling passes
    /// (such as [`crate::overlay::ArgusOverlayPass`]) reuse the single Noto Mono `FontSystem`,
    /// `SwashCache`, `Viewport`, `TextAtlas`, and `Cache` without duplicate font or atlas allocation.
    #[inline]
    pub(crate) fn glyphon_parts_mut(
        &mut self,
    ) -> (
        &mut glyphon::FontSystem,
        &str,
        &mut glyphon::SwashCache,
        &mut glyphon::Viewport,
        &mut glyphon::TextAtlas,
        &glyphon::Cache,
    ) {
        (
            &mut self.font_system,
            &self.default_font_family,
            &mut self.swash_cache,
            &mut self.glyphon_viewport,
            &mut self.text_atlas,
            &self.glyphon_cache,
        )
    }

    /// Provides immutable access to the shared `glyphon` atlas and viewport for pass recording.
    #[inline]
    pub(crate) fn glyphon_render_parts(&self) -> (&glyphon::TextAtlas, &glyphon::Viewport) {
        (&self.text_atlas, &self.glyphon_viewport)
    }

    /// Provides mutable access to the shared `glyphon::TextAtlas` for constructing a dedicated
    /// sibling [`glyphon::TextRenderer`].
    #[inline]
    pub(crate) fn text_atlas_mut(&mut self) -> &mut glyphon::TextAtlas {
        &mut self.text_atlas
    }

    /// Marks unused glyphs in the shared `glyphon::TextAtlas` evictable for subsequent frames.
    ///
    /// Must only be called AFTER all passes sharing this atlas have completed `prepare()` and
    /// `render()` for the current frame.
    #[inline]
    pub(crate) fn trim_text_atlas(&mut self) {
        self.text_atlas.trim();
    }

    /// Executes the final UI pass inside a render-graph [`PassExecutionContext`] callback for
    /// `frame`, preserving the underlying scene via `LoadOp::Load`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_context(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        target_phys_width: u32,
        target_phys_height: u32,
        frame: &PresentationFrame,
        registry: &GpuResourceRegistry,
    ) -> RenderResult<()> {
        let device = ctx.device();
        let queue = ctx.queue();
        let mut pass_counters = FrameCounters::default();
        self.record_ui_pass(
            device,
            queue,
            ctx.encoder(),
            &mut pass_counters,
            target_view,
            target_format,
            target_phys_width,
            target_phys_height,
            &frame.ui_primitives,
            &frame.ui_visuals,
            frame.scale_factor,
            registry,
        )?;
        ctx.counters.merge(&pass_counters);
        Ok(())
    }

    /// Stages all UI quads and `glyphon` text runs pre-pass, then records a single `LoadOp::Load`
    /// UI `wgpu::RenderPass` into `encoder` with exact Z-order interleaving and full-viewport
    /// scissor resets before every `TextRun`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_ui_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        target_phys_width: u32,
        target_phys_height: u32,
        primitives: &[UiRenderPrimitive],
        ui_visuals: &BTreeMap<u64, UiVisualStyle>,
        scale_factor: f32,
        registry: &GpuResourceRegistry,
    ) -> RenderResult<()> {
        let Some(prepared) = self.prepare_ui_pass(
            device,
            queue,
            target_format,
            target_phys_width,
            target_phys_height,
            primitives,
            ui_visuals,
            scale_factor,
            registry,
        )?
        else {
            return Ok(());
        };

        let encode_res = self.encode_prepared_ui_pass(
            &prepared,
            encoder,
            counters,
            target_view,
            target_phys_width,
            target_phys_height,
        );
        self.trim_text_atlas();
        encode_res
    }

    /// Prepares all UI quad buffers, texture bind groups, and pooled `glyphon::TextRenderer`s
    /// pre-pass without trimming `text_atlas` so sibling passes sharing the atlas can also call
    /// `prepare()` before any `RenderPass` opens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_ui_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        target_phys_width: u32,
        target_phys_height: u32,
        primitives: &[UiRenderPrimitive],
        ui_visuals: &BTreeMap<u64, UiVisualStyle>,
        scale_factor: f32,
        registry: &GpuResourceRegistry,
    ) -> RenderResult<Option<PreparedUiPass>> {
        if target_phys_width == 0 || target_phys_height == 0 || primitives.is_empty() {
            return Ok(None);
        }

        self.ensure_target_format(device, queue, target_format);

        partition_ui_primitives(
            primitives,
            ui_visuals,
            scale_factor,
            target_phys_width,
            target_phys_height,
            |handle| {
                registry
                    .texture(handle)
                    .map(|tex| [tex.width as f32, tex.height as f32])
            },
            &mut self.plan,
        )?;

        if self.plan.is_empty() {
            return Ok(None);
        }

        // 1. Pre-pass viewport uniform update (both UI quad shader and glyphon viewport).
        let w_f = target_phys_width as f32;
        let h_f = target_phys_height as f32;
        let viewport_uniform = UiViewportUniform {
            viewport: [w_f, h_f, 1.0 / w_f, 1.0 / h_f],
            flags: [output_needs_srgb_encode_flag(target_format), 0, 0, 0],
        };
        if self.viewport_buffer.write_contiguous(
            device,
            queue,
            bytemuck::bytes_of(&viewport_uniform),
        ) {
            self.viewport_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-ui-viewport-bg"),
                layout: &self.viewport_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.viewport_buffer.buffer().as_entire_binding(),
                }],
            });
        }

        self.glyphon_viewport.update(
            queue,
            glyphon::Resolution {
                width: target_phys_width,
                height: target_phys_height,
            },
        );

        // 2. Single disjoint pre-pass upload for ALL QuadRun vertices and indices across the frame.
        if !self.plan.vertices.is_empty() {
            self.vertex_buffer
                .write_contiguous(device, queue, self.plan.vertices.as_bytes());
        }
        if !self.plan.indices.is_empty() {
            self.index_buffer
                .write_contiguous(device, queue, self.plan.indices.as_bytes());
        }

        // 3. Build deterministic per-frame texture bind groups for every unique handle used in QuadRuns.
        let mut texture_bind_groups: BTreeMap<Handle<TextureTag>, wgpu::BindGroup> =
            BTreeMap::new();
        for run in &self.plan.runs {
            if let UiRun::QuadRun { batches } = run {
                for batch in batches {
                    texture_bind_groups.entry(batch.texture).or_insert_with(|| {
                        let (view, sampler) = if batch.texture.is_valid() {
                            (
                                registry.albedo_view_or_white(batch.texture),
                                registry.sampler_for_texture(batch.texture, TextureFilter::Linear),
                            )
                        } else {
                            (registry.white_srgb_view(), registry.linear_clamp_sampler())
                        };
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("tethys-ui-texture-bg"),
                            layout: &self.texture_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(sampler),
                                },
                            ],
                        })
                    });
                }
            }
        }

        // 4. Grow pooled TextRenderers lazily and execute ALL `glyphon::TextRenderer::prepare`
        //    calls BEFORE opening the UI RenderPass so atlas growth completes prior to bind.
        let required_text_runs = self.plan.text_runs.len();
        while self.text_renderers.len() < required_text_runs {
            let renderer = glyphon::TextRenderer::new(
                &mut self.text_atlas,
                device,
                wgpu::MultisampleState::default(),
                None,
            );
            self.text_renderers.push(renderer);
        }

        let default_attrs =
            glyphon::Attrs::new().family(glyphon::Family::Name(&self.default_font_family));
        for (run_idx, items) in self.plan.text_runs.iter().enumerate() {
            let mut buffers: Vec<glyphon::Buffer> = Vec::with_capacity(items.len());
            for item in items {
                let metrics = glyphon::Metrics::new(item.font_size_px, item.line_height_px);
                let mut buffer = glyphon::Buffer::new(&mut self.font_system, metrics);
                let wrap = if item.wrap {
                    glyphon::Wrap::Word
                } else {
                    glyphon::Wrap::None
                };
                buffer.set_wrap(&mut self.font_system, wrap);
                let width_opt = if item.wrap && item.width_px > 0.0 {
                    Some(item.width_px)
                } else {
                    None
                };
                let height_opt = if item.height_px > 0.0 {
                    Some(item.height_px)
                } else {
                    None
                };
                buffer.set_size(&mut self.font_system, width_opt, height_opt);
                buffer.set_text(
                    &mut self.font_system,
                    &item.content,
                    &default_attrs,
                    glyphon::Shaping::Basic,
                );
                buffer.shape_until_scroll(&mut self.font_system, false);
                buffers.push(buffer);
            }

            let text_areas: Vec<glyphon::TextArea<'_>> = items
                .iter()
                .zip(buffers.iter())
                .map(|(item, buffer)| glyphon::TextArea {
                    buffer,
                    left: item.left_px,
                    top: item.top_px,
                    scale: 1.0,
                    bounds: item.bounds,
                    default_color: item.color,
                    custom_glyphs: &[],
                })
                .collect();

            if let Err(err) = self.text_renderers[run_idx].prepare(
                device,
                queue,
                &mut self.font_system,
                &mut self.text_atlas,
                &self.glyphon_viewport,
                text_areas,
                &mut self.swash_cache,
            ) {
                self.text_atlas.trim();
                return Err(RenderError::pipeline(format!(
                    "glyphon TextRenderer::prepare failed for TextRun {run_idx}: {err}"
                )));
            }
        }

        Ok(Some(PreparedUiPass {
            texture_bind_groups,
        }))
    }

    /// Encodes a previously prepared UI pass (`LoadOp::Load`) using strictly shared immutable
    /// references to `self` so sibling passes can concurrently borrow the shared `glyphon` atlas.
    pub(crate) fn encode_prepared_ui_pass(
        &self,
        prepared: &PreparedUiPass,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        target_view: &wgpu::TextureView,
        target_phys_width: u32,
        target_phys_height: u32,
    ) -> RenderResult<()> {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tethys-ui-pass"),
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

        for run in &self.plan.runs {
            match run {
                UiRun::QuadRun { batches } => {
                    pass.set_pipeline(&self.quad_pipeline);
                    pass.set_bind_group(0, &self.viewport_bind_group, &[]);
                    pass.set_vertex_buffer(0, self.vertex_buffer.buffer().slice(..));
                    pass.set_index_buffer(
                        self.index_buffer.buffer().slice(..),
                        wgpu::IndexFormat::Uint32,
                    );

                    for batch in batches {
                        let bg = prepared
                            .texture_bind_groups
                            .get(&batch.texture)
                            .ok_or_else(|| {
                                RenderError::pipeline("missing UI texture bind group for QuadBatch")
                            })?;
                        pass.set_scissor_rect(
                            batch.scissor.x,
                            batch.scissor.y,
                            batch.scissor.width,
                            batch.scissor.height,
                        );
                        pass.set_bind_group(1, bg, &[]);
                        pass.draw_indexed(
                            batch.first_index..batch.first_index + batch.index_count,
                            0,
                            0..1,
                        );
                        counters.record_indexed_draw(batch.index_count, 1);
                    }
                }
                UiRun::TextRun {
                    run_idx,
                    item_count,
                } => {
                    // CRITICAL SCISSOR RESET: clear any prior QuadRun widget scissor so
                    // `glyphon` text (clipped strictly by its own `TextBounds`) is never
                    // masked by an unrelated widget's scissor rectangle.
                    pass.set_scissor_rect(0, 0, target_phys_width, target_phys_height);
                    self.text_renderers[*run_idx]
                        .render(&self.text_atlas, &self.glyphon_viewport, &mut pass)
                        .map_err(|err| {
                            RenderError::pipeline(format!(
                                "glyphon TextRenderer::render failed for TextRun {run_idx}: {err}"
                            ))
                        })?;
                    if *item_count > 0 {
                        counters.record_draw(6, *item_count as u32);
                    }
                }
            }
        }

        Ok(())
    }
}

fn create_deterministic_font_system() -> (glyphon::FontSystem, String) {
    let mut font_db = glyphon::fontdb::Database::new();
    font_db.load_font_data(crate::DEFAULT_UI_FONT_BYTES.to_vec());
    let default_family = font_db
        .faces()
        .next()
        .and_then(|face| face.families.first().map(|(name, _)| name.clone()))
        .unwrap_or_else(|| "Noto Mono".to_string());
    font_db.set_sans_serif_family(&default_family);
    font_db.set_monospace_family(&default_family);
    font_db.set_serif_family(&default_family);
    let font_system = glyphon::FontSystem::new_with_locale_and_db("en-US".to_string(), font_db);
    (font_system, default_family)
}

fn create_ui_quad_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tethys-ui-quad-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_ui_quad"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[UiQuadVertex::desc()],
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
            entry_point: Some("fs_ui_quad"),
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
    use tethys_sim::{UiNodeIndex, UiTextSpec, hash_ui_node_id};

    fn make_primitive(
        id: &str,
        paint_order: u32,
        z_index: i32,
        rect: UiRect,
        clip_rect: UiRect,
        text: Option<UiTextSpec>,
    ) -> UiRenderPrimitive {
        UiRenderPrimitive {
            node_index: UiNodeIndex(paint_order),
            node_id_hash: hash_ui_node_id(id),
            id: id.to_string(),
            rect,
            clip_rect,
            effective_z_index: z_index,
            paint_order,
            text,
        }
    }

    #[test]
    fn compute_physical_scissor_rect_clamps_scales_and_skips_empty() {
        // Standard unit scale
        let r =
            compute_physical_scissor_rect(UiRect::new(10.0, 20.0, 50.0, 30.0, 0), 1.0, 200, 100)
                .expect("in-bounds rect");
        assert_eq!(
            r,
            PhysicalScissorRect {
                x: 10,
                y: 20,
                width: 50,
                height: 30,
            }
        );

        // HiDPI scale_factor = 2.0
        let scaled =
            compute_physical_scissor_rect(UiRect::new(10.0, 20.0, 50.0, 30.0, 0), 2.0, 400, 200)
                .expect("scaled rect");
        assert_eq!(
            scaled,
            PhysicalScissorRect {
                x: 20,
                y: 40,
                width: 100,
                height: 60,
            }
        );

        // Negative origin & right/bottom overflow clamped safely to viewport
        let clamped =
            compute_physical_scissor_rect(UiRect::new(-15.0, -10.0, 120.0, 90.0, 0), 1.0, 80, 60)
                .expect("partially overlapping rect");
        assert_eq!(
            clamped,
            PhysicalScissorRect {
                x: 0,
                y: 0,
                width: 80,
                height: 60,
            }
        );

        // Completely offscreen, zero-area, negative-area, and invalid scale -> None
        assert_eq!(
            compute_physical_scissor_rect(UiRect::new(300.0, 10.0, 20.0, 20.0, 0), 1.0, 200, 100),
            None
        );
        assert_eq!(
            compute_physical_scissor_rect(UiRect::new(-50.0, -50.0, 40.0, 40.0, 0), 1.0, 200, 100),
            None
        );
        assert_eq!(
            compute_physical_scissor_rect(UiRect::new(10.0, 10.0, 0.0, 20.0, 0), 1.0, 200, 100),
            None
        );
        assert_eq!(
            compute_physical_scissor_rect(UiRect::new(10.0, 10.0, -5.0, 20.0, 0), 1.0, 200, 100),
            None
        );
        assert_eq!(
            compute_physical_scissor_rect(UiRect::new(10.0, 10.0, 20.0, 20.0, 0), 0.0, 200, 100),
            None
        );
    }

    #[test]
    fn generate_nine_slice_quads_handles_standard_zero_and_degenerate_insets() {
        let std_insets = NineSliceInsets {
            left: 12.0,
            right: 16.0,
            top: 8.0,
            bottom: 10.0,
        };
        // Standard 9-slice produces 9 non-degenerate quads
        let quads = generate_nine_slice_quads(
            [10.0, 20.0, 100.0, 80.0],
            [0.0, 0.0, 1.0, 1.0],
            std_insets,
            std_insets,
            [64.0, 64.0],
        );
        assert_eq!(quads.len(), 9);
        for q in &quads {
            assert!(q.x1 > q.x0, "quad must have positive width: {q:?}");
            assert!(q.y1 > q.y0, "quad must have positive height: {q:?}");
            assert!(q.u1 >= q.u0 && q.v1 >= q.v0);
        }

        // Degenerate w < left + right & h < top + bottom proportionally clamps without inversion
        let degen_insets = NineSliceInsets {
            left: 16.0,
            right: 16.0,
            top: 12.0,
            bottom: 12.0,
        };
        let clamped = generate_nine_slice_quads(
            [0.0, 0.0, 10.0, 6.0],
            [0.0, 0.0, 1.0, 1.0],
            degen_insets,
            degen_insets,
            [64.0, 64.0],
        );
        assert!(!clamped.is_empty());
        for q in &clamped {
            assert!(q.x1 > q.x0, "no inverted X coordinates: {q:?}");
            assert!(q.y1 > q.y0, "no inverted Y coordinates: {q:?}");
            assert!(q.x0 >= 0.0 && q.x1 <= 10.0 + 1e-4);
            assert!(q.y0 >= 0.0 && q.y1 <= 6.0 + 1e-4);
        }

        // Zero or negative rect dimensions return empty
        let zero_rect_insets = NineSliceInsets {
            left: 8.0,
            right: 8.0,
            top: 8.0,
            bottom: 8.0,
        };
        assert!(
            generate_nine_slice_quads(
                [0.0, 0.0, 0.0, 50.0],
                [0.0, 0.0, 1.0, 1.0],
                zero_rect_insets,
                zero_rect_insets,
                [64.0, 64.0],
            )
            .is_empty()
        );
        assert!(
            generate_nine_slice_quads(
                [0.0, 0.0, 50.0, -4.0],
                [0.0, 0.0, 1.0, 1.0],
                NineSliceInsets::default(),
                NineSliceInsets::default(),
                [64.0, 64.0],
            )
            .is_empty()
        );

        // Zero insets fall back cleanly to 1 quad
        let single = generate_nine_slice_quads(
            [5.0, 10.0, 40.0, 30.0],
            [0.0, 0.0, 1.0, 1.0],
            NineSliceInsets::default(),
            NineSliceInsets::default(),
            [64.0, 64.0],
        );
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].x0, 5.0);
        assert_eq!(single[0].y0, 10.0);
        assert_eq!(single[0].x1, 45.0);
        assert_eq!(single[0].y1, 40.0);
    }

    #[test]
    fn textured_nine_slice_preserves_uvs_at_hidpi_and_handles_atlas_sub_rect() {
        let tex_handle = Handle::<TextureTag>::new(1, 1).expect("valid handle");
        let full_clip = UiRect::new(0.0, 0.0, 400.0, 400.0, 0);
        let prims = vec![make_primitive(
            "panel",
            0,
            0,
            UiRect::new(10.0, 20.0, 100.0, 80.0, 0),
            full_clip,
            None,
        )];
        let insets = NineSliceInsets {
            left: 16.0,
            right: 16.0,
            top: 8.0,
            bottom: 12.0,
        };

        // 1. Full texture (64x64) at scale_factor = 1.0 vs 2.0:
        //    screen positions double, UV coordinates remain identical.
        let mut visuals_full = BTreeMap::new();
        visuals_full.insert(
            hash_ui_node_id("panel"),
            UiVisualStyle {
                texture: tex_handle,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                nine_slice: Some(insets),
                ..UiVisualStyle::default()
            },
        );
        let mut plan_1x = UiPassPlan::default();
        partition_ui_primitives(
            &prims,
            &visuals_full,
            1.0,
            800,
            800,
            |_| Some([64.0, 64.0]),
            &mut plan_1x,
        )
        .expect("1x partition");
        let mut plan_2x = UiPassPlan::default();
        partition_ui_primitives(
            &prims,
            &visuals_full,
            2.0,
            800,
            800,
            |_| Some([64.0, 64.0]),
            &mut plan_2x,
        )
        .expect("2x partition");

        let verts_1x: &[UiQuadVertex] = bytemuck::cast_slice(plan_1x.vertices.as_bytes());
        let verts_2x: &[UiQuadVertex] = bytemuck::cast_slice(plan_2x.vertices.as_bytes());
        assert_eq!(verts_1x.len(), 36);
        assert_eq!(verts_2x.len(), 36);
        for (v1, v2) in verts_1x.iter().zip(verts_2x.iter()) {
            assert!((v2.pos[0] - v1.pos[0] * 2.0).abs() < 1e-5);
            assert!((v2.pos[1] - v1.pos[1] * 2.0).abs() < 1e-5);
            assert!(
                (v2.uv[0] - v1.uv[0]).abs() < 1e-6 && (v2.uv[1] - v1.uv[1]).abs() < 1e-6,
                "HiDPI 9-slice UVs must match 1x: 1x={:?} 2x={:?}",
                v1.uv,
                v2.uv
            );
        }
        // Top-left corner quad has U in [0.0, 16/64 = 0.25], V in [0.0, 8/64 = 0.125]
        let tl_verts = &verts_2x[0..4];
        assert!((tl_verts[0].uv[0] - 0.0).abs() < 1e-6);
        assert!((tl_verts[1].uv[0] - 0.25).abs() < 1e-6);
        assert!((tl_verts[2].uv[1] - 0.125).abs() < 1e-6);

        // 2. Atlas sub-rect: 64x64 sprite at uv_rect = [0.25, 0.25, 0.5, 0.5] in a 256x256 atlas.
        //    16-texel horizontal inset => du = 16/256 = 0.0625 => U splits at [0.25, 0.3125, 0.4375, 0.5].
        //    8/12-texel vertical insets => dv_t = 8/256 = 0.03125, dv_b = 12/256 = 0.046875
        //    => V splits at [0.25, 0.28125, 0.453125, 0.5].
        let mut visuals_atlas = BTreeMap::new();
        visuals_atlas.insert(
            hash_ui_node_id("panel"),
            UiVisualStyle {
                texture: tex_handle,
                uv_rect: [0.25, 0.25, 0.5, 0.5],
                nine_slice: Some(insets),
                ..UiVisualStyle::default()
            },
        );
        let mut plan_atlas_1x = UiPassPlan::default();
        partition_ui_primitives(
            &prims,
            &visuals_atlas,
            1.0,
            800,
            800,
            |_| Some([256.0, 256.0]),
            &mut plan_atlas_1x,
        )
        .expect("atlas 1x partition");
        let mut plan_atlas_2x = UiPassPlan::default();
        partition_ui_primitives(
            &prims,
            &visuals_atlas,
            2.0,
            800,
            800,
            |_| Some([256.0, 256.0]),
            &mut plan_atlas_2x,
        )
        .expect("atlas 2x partition");

        let atlas_verts_1x: &[UiQuadVertex] =
            bytemuck::cast_slice(plan_atlas_1x.vertices.as_bytes());
        let atlas_verts_2x: &[UiQuadVertex] =
            bytemuck::cast_slice(plan_atlas_2x.vertices.as_bytes());
        assert_eq!(atlas_verts_1x.len(), 36);
        assert_eq!(atlas_verts_2x.len(), 36);
        for (v1, v2) in atlas_verts_1x.iter().zip(atlas_verts_2x.iter()) {
            assert!((v2.uv[0] - v1.uv[0]).abs() < 1e-6);
            assert!((v2.uv[1] - v1.uv[1]).abs() < 1e-6);
        }
        // Center quad is index 4 (4 vertices each => verts 16..20)
        let center = &atlas_verts_2x[16..20];
        assert!((center[0].uv[0] - 0.3125).abs() < 1e-6);
        assert!((center[1].uv[0] - 0.4375).abs() < 1e-6);
        assert!((center[0].uv[1] - 0.28125).abs() < 1e-6);
        assert!((center[2].uv[1] - 0.453125).abs() < 1e-6);

        // Oversized insets inside atlas sub-rect clamp cleanly without UV inversion
        let clamped_atlas = generate_nine_slice_quads(
            [0.0, 0.0, 100.0, 100.0],
            [0.25, 0.25, 0.5, 0.5],
            NineSliceInsets {
                left: 40.0,
                right: 40.0,
                top: 40.0,
                bottom: 40.0,
            },
            NineSliceInsets {
                left: 40.0,
                right: 40.0,
                top: 40.0,
                bottom: 40.0,
            },
            [256.0, 256.0],
        );
        assert_eq!(clamped_atlas.len(), 9);
        // Center quad UVs collapse to midpoint 0.375 with zero inversion
        assert!((clamped_atlas[4].u0 - 0.375).abs() < 1e-6);
        assert!((clamped_atlas[4].u1 - 0.375).abs() < 1e-6);
        assert!((clamped_atlas[4].v0 - 0.375).abs() < 1e-6);
        assert!((clamped_atlas[4].v1 - 0.375).abs() < 1e-6);
    }

    #[test]
    fn z_run_partitioning_interleaves_quads_and_text_in_exact_order() {
        let full = UiRect::new(0.0, 0.0, 320.0, 240.0, 0);
        let primitives = vec![
            make_primitive(
                "quad1",
                0,
                0,
                UiRect::new(10.0, 10.0, 80.0, 40.0, 0),
                full,
                None,
            ),
            make_primitive(
                "text1",
                1,
                0,
                UiRect::new(10.0, 60.0, 160.0, 30.0, 0),
                full,
                Some(UiTextSpec::new("Background label")),
            ),
            make_primitive(
                "modal_quad",
                2,
                10,
                UiRect::new(20.0, 20.0, 200.0, 140.0, 10),
                full,
                None,
            ),
            make_primitive(
                "modal_text",
                3,
                10,
                UiRect::new(30.0, 40.0, 180.0, 30.0, 10),
                full,
                Some(UiTextSpec::new("Modal Title")),
            ),
        ];

        let mut visuals = BTreeMap::new();
        visuals.insert(
            hash_ui_node_id("quad1"),
            UiVisualStyle {
                background_color: [0.2, 0.3, 0.8, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("modal_quad"),
            UiVisualStyle {
                background_color: [0.1, 0.1, 0.1, 0.95],
                ..UiVisualStyle::default()
            },
        );

        let mut plan = UiPassPlan::default();
        partition_ui_primitives(&primitives, &visuals, 1.0, 320, 240, |_| None, &mut plan)
            .expect("partition succeeds");

        assert_eq!(plan.runs.len(), 4);
        assert!(matches!(plan.runs[0], UiRun::QuadRun { .. }));
        assert_eq!(
            plan.runs[1],
            UiRun::TextRun {
                run_idx: 0,
                item_count: 1
            }
        );
        assert!(matches!(plan.runs[2], UiRun::QuadRun { .. }));
        assert_eq!(
            plan.runs[3],
            UiRun::TextRun {
                run_idx: 1,
                item_count: 1
            }
        );

        // Verify disjoint index ranges between QuadRun #1 and QuadRun #2
        let UiRun::QuadRun { batches: b0 } = &plan.runs[0] else {
            unreachable!();
        };
        let UiRun::QuadRun { batches: b2 } = &plan.runs[2] else {
            unreachable!();
        };
        assert_eq!(b0[0].first_index, 0);
        assert_eq!(b0[0].index_count, 6);
        assert_eq!(b2[0].first_index, 6);
        assert_eq!(b2[0].index_count, 6);
        assert_eq!(plan.indices.len(), 12);
        assert_eq!(plan.vertices.len(), 8);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_ui_pass_scissor_reset_modal_occlusion_hidpi_and_degenerate_guards() {
        use crate::rhi::OffscreenTarget;

        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };

        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let width = 256_u32;
        let height = 128_u32;
        let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create offscreen target");
        let registry = GpuResourceRegistry::new(raw_device, dev.queue());
        let mut ui = UiPassRenderer::new(raw_device, dev.queue(), target.format());

        // Helper to clear target to solid dark blue [0, 0, 40, 255] and run UI pass
        let run_frame = |ui: &mut UiPassRenderer,
                         primitives: &[UiRenderPrimitive],
                         visuals: &BTreeMap<u64, UiVisualStyle>,
                         scale_factor: f32|
         -> (Vec<u8>, FrameCounters) {
            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ui-test-encoder"),
            });
            {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ui-test-clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target.view(),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 40.0 / 255.0,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            let mut counters = FrameCounters::default();
            ui.record_ui_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &mut counters,
                target.view(),
                target.format(),
                width,
                height,
                primitives,
                visuals,
                scale_factor,
                &registry,
            )
            .expect("record_ui_pass succeeds");
            dev.queue().submit(core::iter::once(encoder.finish()));
            let pixels = target.readback_rgba8(&dev).expect("readback");
            (pixels, counters)
        };

        let sample_px = |pixels: &[u8], x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * width + x) * 4) as usize;
            [
                pixels[idx],
                pixels[idx + 1],
                pixels[idx + 2],
                pixels[idx + 3],
            ]
        };

        let count_bright_pixels =
            |pixels: &[u8], x0: u32, y0: u32, x1: u32, y1: u32, min_r: u8, min_g: u8, min_b: u8| {
                let mut count = 0_u32;
                for py in y0..y1 {
                    for px in x0..x1 {
                        let [r, g, b, _] = sample_px(pixels, px, py);
                        if r >= min_r && g >= min_g && b >= min_b {
                            count += 1;
                        }
                    }
                }
                count
            };

        let full = UiRect::new(0.0, 0.0, width as f32, height as f32, 0);

        // Scenario 1 + 2 + 4:
        // - QuadRun #1: red corner widget clipped to [0..24, 0..24]
        // - TextRun #1: bright green text at x=40..240, y=10..50 (OUTSIDE corner clip!)
        //   AND another text line at x=40..240, y=64..100 that will be occluded by Modal QuadRun #2
        // - QuadRun #2: opaque gray modal covering [120..240, 0..120] (occludes right half of TextRun #1
        //   without overwriting QuadRun #1's vertices!)
        // - TextRun #2: bright white text inside the modal [130..235, 64..100]
        // - Plus out-of-bounds clip_rect, zero-area clip_rect, and degenerate 9-slice (zero panic!)
        let primitives = vec![
            make_primitive(
                "corner_quad",
                0,
                0,
                UiRect::new(0.0, 0.0, 48.0, 48.0, 0),
                UiRect::new(0.0, 0.0, 24.0, 24.0, 0),
                None,
            ),
            make_primitive(
                "bg_text",
                1,
                0,
                UiRect::new(40.0, 16.0, 200.0, 36.0, 0),
                full,
                Some(UiTextSpec {
                    content: "HELLO WORLD".to_string(),
                    font_size: 20.0,
                    ..UiTextSpec::default()
                }),
            ),
            make_primitive(
                "occluded_text",
                2,
                0,
                UiRect::new(132.0, 16.0, 100.0, 36.0, 0),
                full,
                Some(UiTextSpec {
                    content: "HIDDEN".to_string(),
                    font_size: 20.0,
                    ..UiTextSpec::default()
                }),
            ),
            make_primitive(
                "modal_quad",
                3,
                10,
                UiRect::new(124.0, 8.0, 124.0, 112.0, 10),
                full,
                None,
            ),
            make_primitive(
                "modal_text",
                4,
                10,
                UiRect::new(132.0, 64.0, 108.0, 36.0, 10),
                full,
                Some(UiTextSpec {
                    content: "MODAL".to_string(),
                    font_size: 20.0,
                    ..UiTextSpec::default()
                }),
            ),
            // Out-of-bounds clip_rect (must skip without panic)
            make_primitive(
                "offscreen_quad",
                5,
                20,
                UiRect::new(400.0, 400.0, 50.0, 50.0, 20),
                UiRect::new(400.0, 400.0, 50.0, 50.0, 20),
                None,
            ),
            // Zero-area clip_rect (must skip without panic)
            make_primitive(
                "zero_clip",
                6,
                20,
                UiRect::new(10.0, 10.0, 50.0, 50.0, 20),
                UiRect::new(10.0, 10.0, 0.0, 0.0, 20),
                None,
            ),
            // Degenerate 9-slice (w=12 < left+right=40, must render without panic)
            make_primitive(
                "degenerate_9slice",
                7,
                20,
                UiRect::new(4.0, 96.0, 12.0, 12.0, 20),
                full,
                None,
            ),
        ];

        let mut visuals = BTreeMap::new();
        visuals.insert(
            hash_ui_node_id("corner_quad"),
            UiVisualStyle {
                background_color: [1.0, 0.0, 0.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("bg_text"),
            UiVisualStyle {
                text_color: [0.0, 1.0, 0.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("occluded_text"),
            UiVisualStyle {
                text_color: [0.0, 1.0, 0.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("modal_quad"),
            UiVisualStyle {
                background_color: [0.25, 0.25, 0.25, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("modal_text"),
            UiVisualStyle {
                text_color: [1.0, 1.0, 1.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("offscreen_quad"),
            UiVisualStyle {
                background_color: [1.0, 1.0, 0.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("degenerate_9slice"),
            UiVisualStyle {
                background_color: [0.0, 0.5, 1.0, 1.0],
                nine_slice: Some(NineSliceInsets {
                    left: 20.0,
                    right: 20.0,
                    top: 20.0,
                    bottom: 20.0,
                }),
                ..UiVisualStyle::default()
            },
        );

        let (pixels, counters) = run_frame(&mut ui, &primitives, &visuals, 1.0);
        assert!(counters.draw_calls >= 4);
        assert_eq!(ui.pooled_text_renderer_count(), 2);

        // 1a. QuadRun #1 is red inside [0..24, 0..24] and clipped outside at (30, 10)
        let inside_corner = sample_px(&pixels, 10, 10);
        assert!(
            inside_corner[0] > 240 && inside_corner[1] < 10 && inside_corner[2] < 10,
            "corner_quad must survive without vertex overwrite: {inside_corner:?}"
        );
        let outside_corner = sample_px(&pixels, 30, 10);
        assert!(
            outside_corner[0] < 10 && outside_corner[2] >= 35,
            "corner_quad must be clipped at x=30: {outside_corner:?}"
        );

        // 1b. TextRun #1 renders visibly at [40..120, 16..52] OUTSIDE the corner clip (proves scissor reset!)
        let visible_bg_text_px = count_bright_pixels(&pixels, 40, 16, 120, 52, 0, 150, 0);
        assert!(
            visible_bg_text_px > 20,
            "TextRun #1 outside corner_quad scissor must render visibly (got {visible_bg_text_px} green pixels)"
        );

        // 2a. Modal QuadRun #2 occludes TextRun #1's "HIDDEN" text at [132..232, 16..52]
        let leaked_green_px = count_bright_pixels(&pixels, 132, 16, 232, 52, 0, 120, 0);
        assert_eq!(
            leaked_green_px, 0,
            "opaque modal_quad must completely occlude lower-Z TextRun #1"
        );
        let modal_bg = sample_px(&pixels, 140, 24);
        assert!(
            (modal_bg[0] as i32 - 64).abs() <= 4
                && (modal_bg[1] as i32 - 64).abs() <= 4
                && (modal_bg[2] as i32 - 64).abs() <= 4,
            "modal_quad interior should be opaque gray ~64: {modal_bg:?}"
        );

        // 2b. TextRun #2 ("MODAL") renders crisply above Modal QuadRun #2 at [132..240, 64..100]
        let visible_modal_text_px = count_bright_pixels(&pixels, 132, 64, 240, 100, 180, 180, 180);
        assert!(
            visible_modal_text_px > 20,
            "TextRun #2 above modal_quad must render visibly (got {visible_modal_text_px} bright pixels)"
        );

        // 3. HiDPI scale_factor = 2.0 doubles physical layout footprint cleanly (and reuses pooled renderers!)
        let hidpi_primitives = vec![make_primitive(
            "hidpi_box",
            0,
            0,
            UiRect::new(10.0, 10.0, 40.0, 20.0, 0),
            UiRect::new(0.0, 0.0, 128.0, 64.0, 0),
            None,
        )];
        let mut hidpi_visuals = BTreeMap::new();
        hidpi_visuals.insert(
            hash_ui_node_id("hidpi_box"),
            UiVisualStyle {
                background_color: [0.0, 1.0, 1.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        let (hidpi_pixels, _) = run_frame(&mut ui, &hidpi_primitives, &hidpi_visuals, 2.0);
        // Logical [10..50, 10..30] * 2.0 -> physical [20..100, 20..60]
        let before_box = sample_px(&hidpi_pixels, 15, 30);
        assert!(
            before_box[1] < 10,
            "x=15 must be outside 2x box: {before_box:?}"
        );
        let inside_2x = sample_px(&hidpi_pixels, 90, 50);
        assert!(
            inside_2x[1] > 240 && inside_2x[2] > 240,
            "(90, 50) must be inside 2x scaled box [20..100, 20..60]: {inside_2x:?}"
        );
        let after_box = sample_px(&hidpi_pixels, 105, 50);
        assert!(
            after_box[1] < 10,
            "x=105 must be outside 2x box: {after_box:?}"
        );
        // Pooled TextRenderer count must not shrink or reallocate unexpectedly
        assert_eq!(ui.pooled_text_renderer_count(), 2);

        // 4. Verify lazy target-format switch to Rgba8UnormSrgb (ColorMode::Accurate) renders white text cleanly
        let srgb_target =
            OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)
                .expect("create srgb offscreen target");
        let srgb_prims = vec![make_primitive(
            "srgb_label",
            0,
            0,
            UiRect::new(16.0, 16.0, 200.0, 40.0, 0),
            full,
            Some(UiTextSpec {
                content: "SRGB OK".to_string(),
                font_size: 20.0,
                ..UiTextSpec::default()
            }),
        )];
        let mut srgb_visuals = BTreeMap::new();
        srgb_visuals.insert(
            hash_ui_node_id("srgb_label"),
            UiVisualStyle {
                text_color: [1.0, 1.0, 1.0, 1.0],
                ..UiVisualStyle::default()
            },
        );
        let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ui-srgb-test-encoder"),
        });
        {
            let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui-srgb-test-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: srgb_target.view(),
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        let mut srgb_counters = FrameCounters::default();
        ui.record_ui_pass(
            raw_device,
            dev.queue(),
            &mut encoder,
            &mut srgb_counters,
            srgb_target.view(),
            srgb_target.format(),
            width,
            height,
            &srgb_prims,
            &srgb_visuals,
            1.0,
            &registry,
        )
        .expect("record_ui_pass on sRGB target succeeds");
        dev.queue().submit(core::iter::once(encoder.finish()));
        let srgb_pixels = srgb_target.readback_rgba8(&dev).expect("srgb readback");
        let srgb_bright = count_bright_pixels(&srgb_pixels, 16, 16, 216, 56, 200, 200, 200);
        assert!(
            srgb_bright > 20,
            "white text on Rgba8UnormSrgb target must render visibly (got {srgb_bright} bright pixels)"
        );
        assert_eq!(ui.target_format(), wgpu::TextureFormat::Rgba8UnormSrgb);

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error during UI Lavapipe test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_ui_quad_srgb_and_unorm_targets_match_solid_and_textured() {
        use crate::rhi::OffscreenTarget;
        use tethys_assets::TextureColorSpace;

        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };

        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let width = 128_u32;
        let height = 64_u32;
        let unorm_target =
            OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create unorm target");
        let srgb_target =
            OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)
                .expect("create srgb target");

        let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
        let tex_pixel = [180_u8, 120, 60, 255];
        let mut tex_bytes = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            tex_bytes.extend_from_slice(&tex_pixel);
        }
        let tex_handle = registry
            .upload_rgba8_texture(
                raw_device,
                dev.queue(),
                "ui-midtone-srgb-tex",
                4,
                4,
                &tex_bytes,
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload srgb texture");

        let full = UiRect::new(0.0, 0.0, width as f32, height as f32, 0);
        let primitives = vec![
            make_primitive(
                "solid_midtone",
                0,
                0,
                UiRect::new(8.0, 8.0, 48.0, 48.0, 0),
                full,
                None,
            ),
            make_primitive(
                "textured_midtone",
                1,
                0,
                UiRect::new(72.0, 8.0, 48.0, 48.0, 0),
                full,
                None,
            ),
        ];

        let mut visuals = BTreeMap::new();
        visuals.insert(
            hash_ui_node_id("solid_midtone"),
            UiVisualStyle {
                background_color: [0.35, 0.55, 0.75, 1.0],
                ..UiVisualStyle::default()
            },
        );
        visuals.insert(
            hash_ui_node_id("textured_midtone"),
            UiVisualStyle {
                texture: tex_handle,
                background_color: [0.8, 0.6, 0.5, 1.0],
                ..UiVisualStyle::default()
            },
        );

        let mut ui = UiPassRenderer::new(raw_device, dev.queue(), unorm_target.format());

        let render_to = |ui: &mut UiPassRenderer, target: &OffscreenTarget| -> Vec<u8> {
            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ui-color-space-encoder"),
            });
            {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ui-color-space-clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target.view(),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            let mut counters = FrameCounters::default();
            ui.record_ui_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &mut counters,
                target.view(),
                target.format(),
                width,
                height,
                &primitives,
                &visuals,
                1.0,
                &registry,
            )
            .expect("record_ui_pass succeeds");
            dev.queue().submit(core::iter::once(encoder.finish()));
            target.readback_rgba8(&dev).expect("readback")
        };

        let unorm_pixels = render_to(&mut ui, &unorm_target);
        let srgb_pixels = render_to(&mut ui, &srgb_target);

        let sample_px = |pixels: &[u8], x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * width + x) * 4) as usize;
            [
                pixels[idx],
                pixels[idx + 1],
                pixels[idx + 2],
                pixels[idx + 3],
            ]
        };

        let solid_unorm = sample_px(&unorm_pixels, 32, 32);
        let solid_srgb = sample_px(&srgb_pixels, 32, 32);
        let expected_solid = [89_u8, 140, 191, 255];
        for c in 0..4 {
            assert!(
                (solid_unorm[c] as i32 - solid_srgb[c] as i32).abs() <= 1,
                "solid quad channel {c} mismatch: unorm={solid_unorm:?} srgb={solid_srgb:?}"
            );
            assert!(
                (solid_unorm[c] as i32 - expected_solid[c] as i32).abs() <= 1,
                "solid quad channel {c} unexpected: got={solid_unorm:?} expected={expected_solid:?}"
            );
        }

        let tex_unorm = sample_px(&unorm_pixels, 96, 32);
        let tex_srgb = sample_px(&srgb_pixels, 96, 32);
        for c in 0..4 {
            assert!(
                (tex_unorm[c] as i32 - tex_srgb[c] as i32).abs() <= 1,
                "textured quad channel {c} mismatch: unorm={tex_unorm:?} srgb={tex_srgb:?}"
            );
        }
        assert!(
            tex_unorm[0] > 100 && tex_unorm[1] > 50 && tex_unorm[2] > 20 && tex_unorm[3] == 255,
            "textured mid-tone quad should render visibly: {tex_unorm:?}"
        );

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error during color-space parity test: {validation_err:?}"
        );
    }
}
