//! Right-handed Y-up `-Z` forward perspective and pixel-perfect orthographic cameras.
//!
//! All camera matrices target `wgpu` / WebGPU `[0.0, 1.0]` clip depth using [`glam::Mat4::perspective_rh`]
//! and [`glam::Mat4::orthographic_rh`], canonicalize `-0.0 -> +0.0` on public outputs, and support
//! deterministic sub-pixel temporal jitter (strictly disabled on [`WorldProfile::Pure2D`]).

use core::f32::consts::{FRAC_PI_3, PI};

use serde::{Deserialize, Serialize};
use tethys_core::math::{Mat4, Vec3, Vec4, canonicalize_zero_f32};
use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};

/// Minimum squared vector length accepted when constructing a camera orthonormal basis.
const CAMERA_BASIS_LEN_SQ_EPSILON: f32 = 1e-12;

/// Absolute dot-product threshold above which `forward` and `up` are treated as collinear
/// (triggering the deterministic orthogonal fallback axis).
const CAMERA_COLLINEAR_DOT_THRESHOLD: f32 = 0.999;

/// Computes a guaranteed-finite, right-handed orthonormal look basis `(forward, right, true_up)`
/// from `(eye, target, up)` with canonicalized `-0.0 -> +0.0` components and a deterministic
/// vertical Top-Down collinearity guard.
///
/// - If `target - eye` is non-finite or near-zero (`length_squared() <= 1e-12`), falls back
///   deterministically to `forward = Vec3::NEG_Z`.
/// - If `up` is non-finite or near-zero, falls back to `Vec3::Y`.
/// - If `|forward.dot(up_norm)| > 0.999` (e.g. a vertical Top-Down camera looking straight down
///   `-Y` with `up = [0, 1, 0]`), deterministically substitutes `Vec3::NEG_Z` (or `Vec3::X` if
///   `forward` is collinear with `Vec3::NEG_Z`).
/// - Returns unit `(forward, right, true_up)` where `right = forward.cross(ref_up).normalize()`
///   and `true_up = right.cross(forward).normalize()`.
pub fn safe_orthonormal_look_basis(eye: Vec3, target: Vec3, up: Vec3) -> (Vec3, Vec3, Vec3) {
    let delta = target - eye;
    let delta_len_sq = delta.length_squared();
    let forward = if delta.is_finite()
        && delta_len_sq.is_finite()
        && delta_len_sq > CAMERA_BASIS_LEN_SQ_EPSILON
    {
        delta.normalize()
    } else {
        Vec3::NEG_Z
    };

    let up_len_sq = up.length_squared();
    let up_norm =
        if up.is_finite() && up_len_sq.is_finite() && up_len_sq > CAMERA_BASIS_LEN_SQ_EPSILON {
            up.normalize()
        } else {
            Vec3::Y
        };

    let ref_up = if forward.dot(up_norm).abs() > CAMERA_COLLINEAR_DOT_THRESHOLD {
        if forward.dot(Vec3::NEG_Z).abs() > CAMERA_COLLINEAR_DOT_THRESHOLD {
            Vec3::X
        } else {
            Vec3::NEG_Z
        }
    } else {
        up_norm
    };

    let right = forward.cross(ref_up).normalize();
    let true_up = right.cross(forward).normalize();
    (
        canonicalize_vec3(forward),
        canonicalize_vec3(right),
        canonicalize_vec3(true_up),
    )
}

#[inline]
fn canonicalize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        canonicalize_zero_f32(v.x),
        canonicalize_zero_f32(v.y),
        canonicalize_zero_f32(v.z),
    )
}

#[inline]
pub(crate) fn canonicalize_mat4(m: Mat4) -> Mat4 {
    let mut cols = m.to_cols_array();
    for v in &mut cols {
        *v = canonicalize_zero_f32(*v);
    }
    Mat4::from_cols_array(&cols)
}

/// Camera projection model (`Perspective` vs `Orthographic`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraProjectionMode {
    /// Right-handed perspective projection with `[0, 1]` clip depth.
    Perspective {
        /// Vertical field-of-view angle in radians (`0.0 < fov_y_rad < PI`).
        fov_y_rad: f32,
    },
    /// Right-handed orthographic projection with `[0, 1]` clip depth and optional pixel-grid snapping.
    Orthographic {
        /// Nominal world-space vertical view height (`> 0.0`) used when pixel snapping is inactive.
        ///
        /// When pixel-perfect snapping is active (`pixel_snap == true` or
        /// [`WorldProfile::Pure2D`]), the effective orthographic frustum extents lock directly to
        /// `viewport_phys / pixels_per_unit` so `1` sprite texel equals `1` physical framebuffer pixel.
        ortho_height: f32,
        /// Sprite texels (or screen pixels in 1:1 pixel-perfect mode) per world unit/meter (`> 0.0`).
        pixels_per_unit: f32,
        /// Whether to snap camera translation and sprite-card draw origins onto the
        /// `1.0 / pixels_per_unit` texel grid (always forced active under [`WorldProfile::Pure2D`]).
        pixel_snap: bool,
    },
}

impl CameraProjectionMode {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(self) -> Self {
        match self {
            Self::Perspective { fov_y_rad } => Self::Perspective {
                fov_y_rad: canonicalize_zero_f32(fov_y_rad),
            },
            Self::Orthographic {
                ortho_height,
                pixels_per_unit,
                pixel_snap,
            } => Self::Orthographic {
                ortho_height: canonicalize_zero_f32(ortho_height),
                pixels_per_unit: canonicalize_zero_f32(pixels_per_unit),
                pixel_snap,
            },
        }
    }
}

/// Read-only presentation camera specification (right-handed Y-up `-Z` forward; optional temporal
/// jitter is applied per frame via [`RenderCamera::compute_camera_matrices_with_jitter`]).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderCamera {
    /// World-space camera eye position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// World-space look-at target `[x, y, z]` in meters (`target != position`).
    pub target: [f32; 3],
    /// World-space reference up vector `[x, y, z]` (must not be collinear with `target - position`).
    pub up: [f32; 3],
    /// Near clip plane distance along the view forward axis (`> 0.0` required for `Perspective`; `< far`).
    pub near: f32,
    /// Far clip plane distance along the view forward axis (`> near`).
    pub far: f32,
    /// Perspective or orthographic projection parameters.
    pub projection: CameraProjectionMode,
}

impl Default for RenderCamera {
    fn default() -> Self {
        Self {
            position: [0.0, 2.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 200.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: FRAC_PI_3,
            },
        }
    }
}

/// Resolved, canonicalized right-handed `[0, 1]`-depth camera matrices and orthonormal basis vectors.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CameraMatrices {
    /// World-to-view matrix (`right`, `up`, `-forward` rows; pixel-snapped when `pixel_snap_active`).
    pub view: Mat4,
    /// View-to-clip matrix (`[0, 1]` depth, including sub-pixel temporal jitter when active).
    pub proj: Mat4,
    /// Combined world-to-clip matrix (`proj * view`, jittered when active).
    pub view_proj: Mat4,
    /// Inverse projection matrix (`proj.inverse()`).
    pub inv_proj: Mat4,
    /// Inverse view-projection matrix (`view_proj.inverse()`).
    pub inv_view_proj: Mat4,
    /// Unjittered view-to-clip matrix (`[0, 1]` depth, zero temporal jitter).
    pub unjittered_proj: Mat4,
    /// Unjittered combined world-to-clip matrix (`unjittered_proj * view`, used for motion vectors).
    pub unjittered_view_proj: Mat4,
    /// Inverse unjittered view-projection matrix (`unjittered_view_proj.inverse()`, used for analytical skybox velocity).
    pub inv_unjittered_view_proj: Mat4,
    /// Effective sub-pixel temporal jitter `[jx, jy]` in physical screen pixels (`+x` right, `+y` down).
    pub jitter_px: [f32; 2],
    /// Effective temporal jitter in `wgpu` NDC units (`[+2 * jx / w, -2 * jy / h]`).
    pub jitter_ndc: [f32; 2],
    /// Effective temporal jitter in `wgpu` top-left UV units (`[jx / w, jy / h]`).
    pub jitter_uv: [f32; 2],
    /// Effective camera eye position in world space (pixel-grid-snapped when `pixel_snap_active`).
    pub snapped_position: Vec3,
    /// Unit world-space camera forward vector (`-Z` in view space).
    pub forward: Vec3,
    /// Unit world-space camera right vector (`+X` in view space).
    pub right: Vec3,
    /// Unit world-space camera true up vector (`+Y` in view space).
    pub up: Vec3,
    /// Validated near clip plane distance.
    pub near: f32,
    /// Validated far clip plane distance.
    pub far: f32,
    /// Effective `pixels_per_unit` (`1.0` for `Perspective`).
    pub pixels_per_unit: f32,
    /// Effective `[ortho_width, ortho_height]` in world units when orthographic, or `None` when perspective.
    pub ortho_size: Option<[f32; 2]>,
    /// `true` when [`RenderCamera::projection`] is [`CameraProjectionMode::Orthographic`].
    pub is_ortho: bool,
    /// `true` when sub-pixel grid snapping was applied to camera translation (`pixel_snap` or `Pure2D`).
    pub pixel_snap_active: bool,
}

impl RenderCamera {
    /// Constructs a pixel-perfect 2D orthographic camera looking down `-Z` from `z = eye_z` onto `z = 0`.
    pub fn orthographic_2d(
        center_xy: [f32; 2],
        eye_z: f32,
        ortho_height: f32,
        pixels_per_unit: f32,
        near: f32,
        far: f32,
        pixel_snap: bool,
    ) -> Self {
        Self {
            position: [center_xy[0], center_xy[1], eye_z],
            target: [center_xy[0], center_xy[1], 0.0],
            up: [0.0, 1.0, 0.0],
            near,
            far,
            projection: CameraProjectionMode::Orthographic {
                ortho_height,
                pixels_per_unit,
                pixel_snap,
            },
        }
        .canonicalized()
    }

    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all float fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.position = [
            canonicalize_zero_f32(self.position[0]),
            canonicalize_zero_f32(self.position[1]),
            canonicalize_zero_f32(self.position[2]),
        ];
        self.target = [
            canonicalize_zero_f32(self.target[0]),
            canonicalize_zero_f32(self.target[1]),
            canonicalize_zero_f32(self.target[2]),
        ];
        self.up = [
            canonicalize_zero_f32(self.up[0]),
            canonicalize_zero_f32(self.up[1]),
            canonicalize_zero_f32(self.up[2]),
        ];
        self.near = canonicalize_zero_f32(self.near);
        self.far = canonicalize_zero_f32(self.far);
        self.projection = self.projection.canonicalized();
        self
    }

    /// Returns a copy of `self` whose [`Self::up`] vector is replaced by the canonical
    /// collinearity-guarded `true_up` from [`safe_orthonormal_look_basis`], preventing `NaN`
    /// view matrices on vertical Top-Down cameras while leaving explicit [`Self::validate`]
    /// semantics intact for unguarded inputs.
    #[inline]
    pub fn with_safe_up(mut self) -> Self {
        let (_, _, true_up) = safe_orthonormal_look_basis(
            Vec3::from_array(self.position),
            Vec3::from_array(self.target),
            Vec3::from_array(self.up),
        );
        self.up = [true_up.x, true_up.y, true_up.z];
        self.canonicalized()
    }

    /// Validates finiteness, orthonormal view basis constructibility, near/far ordering,
    /// `near > 0.0` for perspective projection, and positive `ortho_height` / `pixels_per_unit`
    /// for orthographic projection.
    pub fn validate(&self) -> RenderResult<()> {
        let pos = Vec3::from_array(self.position);
        let target = Vec3::from_array(self.target);
        let up = Vec3::from_array(self.up);

        if !pos.is_finite()
            || !target.is_finite()
            || !up.is_finite()
            || !self.near.is_finite()
            || !self.far.is_finite()
        {
            return Err(RenderError::invalid_camera(
                "camera position, target, up, near, and far must all be finite",
            ));
        }

        if self.far <= self.near {
            return Err(RenderError::invalid_camera(format!(
                "camera far ({}) must be strictly greater than near ({})",
                self.far, self.near
            )));
        }

        let forward_delta = target - pos;
        if !forward_delta.is_finite()
            || forward_delta.length_squared() <= CAMERA_BASIS_LEN_SQ_EPSILON
        {
            return Err(RenderError::invalid_camera(
                "camera position and target must not coincide",
            ));
        }
        if up.length_squared() <= CAMERA_BASIS_LEN_SQ_EPSILON {
            return Err(RenderError::invalid_camera(
                "camera up vector must be non-zero",
            ));
        }
        let forward = forward_delta.normalize();
        let right_raw = forward.cross(up);
        if !right_raw.is_finite() || right_raw.length_squared() <= CAMERA_BASIS_LEN_SQ_EPSILON {
            return Err(RenderError::invalid_camera(
                "camera forward direction and up vector must not be collinear",
            ));
        }

        match self.projection {
            CameraProjectionMode::Perspective { fov_y_rad } => {
                if self.near <= 0.0 {
                    return Err(RenderError::invalid_camera(format!(
                        "perspective camera near ({}) must be strictly > 0.0",
                        self.near
                    )));
                }
                if !fov_y_rad.is_finite() || fov_y_rad <= 0.0 || fov_y_rad >= PI {
                    return Err(RenderError::invalid_camera(format!(
                        "perspective camera fov_y_rad ({fov_y_rad}) must be finite and within (0, PI)"
                    )));
                }
            }
            CameraProjectionMode::Orthographic {
                ortho_height,
                pixels_per_unit,
                ..
            } => {
                if !ortho_height.is_finite() || ortho_height <= 0.0 {
                    return Err(RenderError::invalid_camera(format!(
                        "orthographic camera ortho_height ({ortho_height}) must be finite and > 0.0"
                    )));
                }
                if !pixels_per_unit.is_finite() || pixels_per_unit <= 0.0 {
                    return Err(RenderError::invalid_camera(format!(
                        "orthographic camera pixels_per_unit ({pixels_per_unit}) must be finite and > 0.0"
                    )));
                }
            }
        }

        Ok(())
    }

    /// Computes right-handed `[0, 1]`-depth camera view/projection matrices for physical viewport
    /// `viewport_phys` and simulation `world_profile` with zero temporal jitter.
    ///
    /// Delegates to [`Self::compute_camera_matrices_with_jitter`] with `jitter_px = [0.0, 0.0]`.
    pub fn compute_camera_matrices(
        &self,
        viewport_phys: [u32; 2],
        world_profile: WorldProfile,
    ) -> RenderResult<CameraMatrices> {
        self.compute_camera_matrices_with_jitter(viewport_phys, world_profile, [0.0, 0.0])
    }

    /// Computes right-handed `[0, 1]`-depth camera view/projection matrices for physical viewport
    /// `viewport_phys`, simulation `world_profile`, and sub-pixel temporal jitter `jitter_px`
    /// (`+x` right, `+y` down in screen/UV pixels).
    ///
    /// # Coordinate & `Pure2D` Invariants
    /// - Validates both `jitter_px` components are finite (returning
    ///   [`RenderError::invalid_resource_desc`] otherwise).
    /// - Under [`WorldProfile::Pure2D`], hard-forces `effective_jitter_px = [0.0, 0.0]` so 2D
    ///   pixel-perfect orthographic rendering never jitters.
    /// - Follows `wgpu` top-left UV origin (`uv = ndc.xy * vec2(0.5, -0.5) + 0.5`):
    ///   - `jitter_uv = [jx / viewport_phys[0], jy / viewport_phys[1]]`
    ///   - `jitter_ndc = [2.0 * jitter_uv[0], -2.0 * jitter_uv[1]]`
    ///   - Shifts `proj` from `unjittered_proj` so `ndc_jittered.xy = ndc_unjittered.xy + jitter_ndc.xy`
    ///     (perspective: `proj.z_axis.{x,y} -= jitter_ndc.{x,y}`;
    ///     orthographic: `proj.w_axis.{x,y} += jitter_ndc.{x,y}`), guaranteeing exact cancellation
    ///     with `tsr_resolve.slang` unjitter sampling at `uv + jitter_uv`.
    /// - When orthographic pixel-grid snapping is active (`pixel_snap == true` or
    ///   `world_profile == WorldProfile::Pure2D`), locks the orthographic frustum to
    ///   `viewport_phys / pixels_per_unit` and snaps camera translation along `(right, up)` in
    ///   `1.0 / pixels_per_unit` increments — applying a `0.5`-texel parity offset on odd viewport
    ///   dimensions so integer world texel centers land dead-center (`px + 0.5`) on physical
    ///   framebuffer pixels.
    pub fn compute_camera_matrices_with_jitter(
        &self,
        viewport_phys: [u32; 2],
        world_profile: WorldProfile,
        jitter_px: [f32; 2],
    ) -> RenderResult<CameraMatrices> {
        if !jitter_px[0].is_finite() || !jitter_px[1].is_finite() {
            return Err(RenderError::invalid_resource_desc(format!(
                "camera jitter_px components must be finite, got {jitter_px:?}"
            )));
        }
        if viewport_phys[0] == 0 || viewport_phys[1] == 0 {
            return Err(RenderError::invalid_camera(format!(
                "viewport_phys must have non-zero width and height, got {:?}",
                viewport_phys
            )));
        }
        self.validate()?;

        let effective_jitter_px = if world_profile == WorldProfile::Pure2D {
            [0.0, 0.0]
        } else {
            [
                canonicalize_zero_f32(jitter_px[0]),
                canonicalize_zero_f32(jitter_px[1]),
            ]
        };

        let raw_pos = Vec3::from_array(self.position);
        let raw_target = Vec3::from_array(self.target);
        let raw_up = Vec3::from_array(self.up);

        let forward = canonicalize_vec3((raw_target - raw_pos).normalize());
        let right = canonicalize_vec3(forward.cross(raw_up).normalize());
        let cam_up = canonicalize_vec3(right.cross(forward).normalize());

        let width_f = viewport_phys[0] as f32;
        let height_f = viewport_phys[1] as f32;
        let aspect = width_f / height_f;

        let jitter_uv = [
            canonicalize_zero_f32(effective_jitter_px[0] / width_f),
            canonicalize_zero_f32(effective_jitter_px[1] / height_f),
        ];
        let jitter_ndc = [
            canonicalize_zero_f32(2.0 * jitter_uv[0]),
            canonicalize_zero_f32(-2.0 * jitter_uv[1]),
        ];

        let (
            snapped_position,
            unjittered_proj,
            pixels_per_unit,
            ortho_size,
            is_ortho,
            pixel_snap_active,
        ) = match self.projection {
            CameraProjectionMode::Perspective { fov_y_rad } => {
                let proj = Mat4::perspective_rh(fov_y_rad, aspect, self.near, self.far);
                (canonicalize_vec3(raw_pos), proj, 1.0, None, false, false)
            }
            CameraProjectionMode::Orthographic {
                ortho_height,
                pixels_per_unit,
                pixel_snap,
            } => {
                let snap_active = pixel_snap || world_profile == WorldProfile::Pure2D;
                let (effective_w, effective_h, eye) = if snap_active {
                    let texel_world = 1.0 / pixels_per_unit;
                    let eff_w = width_f * texel_world;
                    let eff_h = height_f * texel_world;

                    let u = raw_pos.dot(right);
                    let v = raw_pos.dot(cam_up);
                    let odd_x = if viewport_phys[0] % 2 == 1 { 0.5 } else { 0.0 };
                    let odd_y = if viewport_phys[1] % 2 == 1 { 0.5 } else { 0.0 };
                    let snapped_u = ((u * pixels_per_unit).round() + odd_x) * texel_world;
                    let snapped_v = ((v * pixels_per_unit).round() + odd_y) * texel_world;
                    let snapped_eye = raw_pos + right * (snapped_u - u) + cam_up * (snapped_v - v);
                    (eff_w, eff_h, canonicalize_vec3(snapped_eye))
                } else {
                    let eff_h = ortho_height;
                    let eff_w = ortho_height * aspect;
                    (eff_w, eff_h, canonicalize_vec3(raw_pos))
                };

                let half_w = 0.5 * effective_w;
                let half_h = 0.5 * effective_h;
                let proj =
                    Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, self.near, self.far);
                (
                    eye,
                    proj,
                    canonicalize_zero_f32(pixels_per_unit),
                    Some([
                        canonicalize_zero_f32(effective_w),
                        canonicalize_zero_f32(effective_h),
                    ]),
                    true,
                    snap_active,
                )
            }
        };

        let mut jittered_proj = unjittered_proj;
        if is_ortho {
            // Orthographic (`w_clip = 1.0`): shift col 3 so ndc_j.xy = ndc_u.xy + jitter_ndc.xy.
            jittered_proj.w_axis.x += jitter_ndc[0];
            jittered_proj.w_axis.y += jitter_ndc[1];
        } else {
            // Perspective (`w_clip = -z_view`, `col2.w = -1.0`): subtract from col 2 so
            // clip_j.xy = clip_u.xy - jitter_ndc.xy * z_view = clip_u.xy + jitter_ndc.xy * w_clip.
            jittered_proj.z_axis.x -= jitter_ndc[0];
            jittered_proj.z_axis.y -= jitter_ndc[1];
        }

        // Right-handed view matrix from explicit orthonormal basis `(right, cam_up, -forward)`.
        let back = -forward;
        let view = canonicalize_mat4(Mat4::from_cols(
            Vec4::new(right.x, cam_up.x, back.x, 0.0),
            Vec4::new(right.y, cam_up.y, back.y, 0.0),
            Vec4::new(right.z, cam_up.z, back.z, 0.0),
            Vec4::new(
                -right.dot(snapped_position),
                -cam_up.dot(snapped_position),
                -back.dot(snapped_position),
                1.0,
            ),
        ));
        let unjittered_proj = canonicalize_mat4(unjittered_proj);
        let unjittered_view_proj = canonicalize_mat4(unjittered_proj * view);
        let inv_unjittered_view_proj = canonicalize_mat4(unjittered_view_proj.inverse());
        let proj = canonicalize_mat4(jittered_proj);
        let view_proj = canonicalize_mat4(proj * view);
        let inv_proj = canonicalize_mat4(proj.inverse());
        let inv_view_proj = canonicalize_mat4(view_proj.inverse());

        Ok(CameraMatrices {
            view,
            proj,
            view_proj,
            inv_proj,
            inv_view_proj,
            unjittered_proj,
            unjittered_view_proj,
            inv_unjittered_view_proj,
            jitter_px: effective_jitter_px,
            jitter_ndc,
            jitter_uv,
            snapped_position,
            forward,
            right,
            up: cam_up,
            near: canonicalize_zero_f32(self.near),
            far: canonicalize_zero_f32(self.far),
            pixels_per_unit,
            ortho_size,
            is_ortho,
            pixel_snap_active,
        })
    }
}

/// Snaps a world-space point `pos` onto the camera-aligned `1.0 / pixels_per_unit` texel grid
/// along `camera_right` and `camera_up`, preserving its perpendicular view-depth component.
///
/// Paired with [`RenderCamera::compute_camera_matrices`] (which incorporates the odd-viewport
/// `0.5`-pixel parity offset into the snapped camera translation), any world origin snapped by this
/// helper lands on an exact integer framebuffer pixel boundary for both even and odd
/// `viewport_phys` dimensions.
pub fn snap_world_origin_to_pixel_grid(
    pos: Vec3,
    camera_right: Vec3,
    camera_up: Vec3,
    pixels_per_unit: f32,
    viewport_phys: [u32; 2],
) -> Vec3 {
    let _ = viewport_phys;
    if !pos.is_finite()
        || !camera_right.is_finite()
        || !camera_up.is_finite()
        || !pixels_per_unit.is_finite()
        || pixels_per_unit <= 0.0
    {
        return canonicalize_vec3(pos);
    }
    let inv_ppu = 1.0 / pixels_per_unit;
    let u = pos.dot(camera_right);
    let v = pos.dot(camera_up);
    let snapped_u = (u * pixels_per_unit).round() * inv_ppu;
    let snapped_v = (v * pixels_per_unit).round() * inv_ppu;
    canonicalize_vec3(pos + camera_right * (snapped_u - u) + camera_up * (snapped_v - v))
}

/// Snaps a Sprite-Card draw origin `pos` so that its bottom-left quad corner
/// `pos - camera_right * (pivot[0] * size[0]) - camera_up * (pivot[1] * size[1])` lands directly on
/// the `1.0 / pixels_per_unit` grid.
///
/// For even-texel center-pivoted sprites (e.g. `16x16` with `pivot = [0.5, 0.5]`), this produces the
/// exact same result as [`snap_world_origin_to_pixel_grid`]; for odd-texel center-pivoted sprites
/// (e.g. `1x1` or `15x15` with `pivot = [0.5, 0.5]`), snapping the corner prevents a half-texel shift
/// so every sprite texel center still lands dead-center (`px + 0.5`) on a framebuffer pixel.
pub fn snap_sprite_origin_to_pixel_grid(
    pos: Vec3,
    size: [f32; 2],
    pivot: [f32; 2],
    camera_right: Vec3,
    camera_up: Vec3,
    pixels_per_unit: f32,
    viewport_phys: [u32; 2],
) -> Vec3 {
    let pivot_offset = camera_right * (pivot[0] * size[0]) + camera_up * (pivot[1] * size[1]);
    let corner = pos - pivot_offset;
    let snapped_corner = snap_world_origin_to_pixel_grid(
        corner,
        camera_right,
        camera_up,
        pixels_per_unit,
        viewport_phys,
    );
    canonicalize_vec3(snapped_corner + pivot_offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn perspective_camera_maps_rh_minus_z_to_wgpu_zero_one_depth() {
        let cam = RenderCamera {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -10.0],
            up: [0.0, 1.0, 0.0],
            near: 0.5,
            far: 100.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: core::f32::consts::FRAC_PI_2,
            },
        };

        let mats = cam
            .compute_camera_matrices([1280, 720], WorldProfile::Full3D)
            .expect("valid perspective camera");
        assert!(!mats.is_ortho);
        assert!(!mats.pixel_snap_active);
        assert_eq!(mats.forward, Vec3::NEG_Z);
        assert_eq!(mats.right, Vec3::X);
        assert_eq!(mats.up, Vec3::Y);

        // Near plane point (0, 0, -0.5) must map to NDC z == 0.0 in wgpu [0, 1] clip depth.
        let near_clip = mats.view_proj * Vec4::new(0.0, 0.0, -0.5, 1.0);
        let near_ndc = near_clip.truncate() / near_clip.w;
        assert!(near_ndc.x.abs() < 1e-6);
        assert!(near_ndc.y.abs() < 1e-6);
        assert!(
            near_ndc.z.abs() < 1e-6,
            "expected near ndc.z=0, got {}",
            near_ndc.z
        );

        // Far plane point (0, 0, -100.0) must map to NDC z == 1.0 in wgpu [0, 1] clip depth.
        let far_clip = mats.view_proj * Vec4::new(0.0, 0.0, -100.0, 1.0);
        let far_ndc = far_clip.truncate() / far_clip.w;
        assert!(
            (far_ndc.z - 1.0).abs() < 1e-5,
            "expected far ndc.z=1, got {}",
            far_ndc.z
        );
    }

    #[test]
    fn rejects_non_positive_perspective_near_and_degenerate_cameras() {
        for bad_near in [0.0_f32, -0.0, -0.1, f32::NAN] {
            let cam = RenderCamera {
                near: bad_near,
                ..RenderCamera::default()
            };
            let err = cam
                .compute_camera_matrices([800, 600], WorldProfile::Full3D)
                .expect_err("expected near <= 0 rejection");
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderInvalidCamera);
        }

        // far <= near rejected
        let bad_far = RenderCamera {
            near: 10.0,
            far: 10.0,
            ..RenderCamera::default()
        };
        assert_eq!(
            bad_far.validate().unwrap_err().error_code(),
            RenderErrorCode::ErrRenderInvalidCamera
        );

        // Collinear forward and up rejected
        let collinear = RenderCamera {
            position: [0.0, 5.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            ..RenderCamera::default()
        };
        assert_eq!(
            collinear.validate().unwrap_err().error_code(),
            RenderErrorCode::ErrRenderInvalidCamera
        );

        // Zero viewport rejected
        assert_eq!(
            RenderCamera::default()
                .compute_camera_matrices([0, 600], WorldProfile::Full3D)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidCamera
        );

        // Invalid ortho params rejected, while negative near < far is allowed for Ortho
        let bad_ortho =
            RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 0.0, 16.0, -10.0, 10.0, true);
        assert_eq!(
            bad_ortho.validate().unwrap_err().error_code(),
            RenderErrorCode::ErrRenderInvalidCamera
        );
        let valid_neg_near_ortho =
            RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 4.0, 16.0, -10.0, 10.0, true);
        valid_neg_near_ortho
            .validate()
            .expect("orthographic camera may span negative near < far");
    }

    #[test]
    fn pixel_perfect_snapping_aligns_texel_centers_to_pixel_centers_for_even_and_odd_viewports() {
        let ppu = 16.0_f32;
        let texel_w = 1.0 / ppu;

        // Test both even ([64, 64]) and odd ([65, 63], [321, 181]) physical framebuffer sizes,
        // with fractional sub-texel offsets on BOTH camera and sprite!
        for viewport in [[64_u32, 64], [65, 63], [321, 181]] {
            // Even when `pixel_snap: false`, `WorldProfile::Pure2D` MUST force pixel snapping active.
            let cam =
                RenderCamera::orthographic_2d([0.017, -0.029], 10.0, 4.0, ppu, 0.1, 50.0, false);
            let mats = cam
                .compute_camera_matrices(viewport, WorldProfile::Pure2D)
                .expect("compute Pure2D ortho matrices");
            assert!(mats.is_ortho);
            assert!(mats.pixel_snap_active);

            // 16x16 texel sprite (`size = [1.0, 1.0]`, `pivot = [0.5, 0.5]`) at fractional offset.
            let raw_sprite_pos = Vec3::new(0.013, 0.021, 0.0);
            let snapped_origin =
                snap_world_origin_to_pixel_grid(raw_sprite_pos, mats.right, mats.up, ppu, viewport);
            let bottom_left_world = snapped_origin - Vec3::new(0.5, 0.5, 0.0);

            let to_screen = |world_pt: Vec3| -> [f32; 2] {
                let clip = mats.view_proj * world_pt.extend(1.0);
                let ndc = clip.truncate() / clip.w;
                let sx = (ndc.x + 1.0) * 0.5 * (viewport[0] as f32);
                let sy = (1.0 - ndc.y) * 0.5 * (viewport[1] as f32);
                [sx, sy]
            };

            // Quad corners MUST land on exact integer framebuffer pixel edges.
            let bl_px = to_screen(bottom_left_world);
            let tr_px = to_screen(bottom_left_world + Vec3::new(1.0, 1.0, 0.0));
            assert!(
                (bl_px[0] - bl_px[0].round()).abs() < 1e-4,
                "viewport {viewport:?}: left edge {} not integer",
                bl_px[0]
            );
            assert!(
                (bl_px[1] - bl_px[1].round()).abs() < 1e-4,
                "viewport {viewport:?}: bottom edge {} not integer",
                bl_px[1]
            );
            assert!(((tr_px[0] - bl_px[0]) - 16.0).abs() < 1e-4);
            assert!(((bl_px[1] - tr_px[1]) - 16.0).abs() < 1e-4);

            // First sprite texel center `(0.5 * texel_w, 0.5 * texel_w)` MUST land dead-center
            // (`integer + 0.5`) on a physical framebuffer pixel!
            let first_texel_center =
                to_screen(bottom_left_world + Vec3::new(0.5 * texel_w, 0.5 * texel_w, 0.0));
            let frac_x = (first_texel_center[0] - first_texel_center[0].floor() - 0.5).abs();
            let frac_y = (first_texel_center[1] - first_texel_center[1].floor() - 0.5).abs();
            assert!(
                frac_x < 1e-4 && frac_y < 1e-4,
                "viewport {viewport:?}: texel center {first_texel_center:?} did not land at px + 0.5"
            );

            // Odd-texel center-pivoted 1x1 sprite via `snap_sprite_origin_to_pixel_grid` also lands at px + 0.5!
            let odd_sprite_origin = snap_sprite_origin_to_pixel_grid(
                raw_sprite_pos,
                [texel_w, texel_w],
                [0.5, 0.5],
                mats.right,
                mats.up,
                ppu,
                viewport,
            );
            let odd_center_px = to_screen(odd_sprite_origin);
            assert!((odd_center_px[0] - odd_center_px[0].floor() - 0.5).abs() < 1e-4);
            assert!((odd_center_px[1] - odd_center_px[1].floor() - 0.5).abs() < 1e-4);
        }
    }

    #[test]
    fn safe_orthonormal_look_basis_guards_top_down_collinearity_and_degenerate_inputs() {
        let assert_orthonormal = |f: Vec3, r: Vec3, u: Vec3, label: &str| {
            assert!(
                f.is_finite() && r.is_finite() && u.is_finite(),
                "{label}: non-finite basis ({f:?}, {r:?}, {u:?})"
            );
            assert!(
                (f.length() - 1.0).abs() < 1e-5,
                "{label}: forward not unit: {}",
                f.length()
            );
            assert!(
                (r.length() - 1.0).abs() < 1e-5,
                "{label}: right not unit: {}",
                r.length()
            );
            assert!(
                (u.length() - 1.0).abs() < 1e-5,
                "{label}: up not unit: {}",
                u.length()
            );
            assert!(f.dot(r).abs() < 1e-5, "{label}: f.r != 0");
            assert!(f.dot(u).abs() < 1e-5, "{label}: f.u != 0");
            assert!(r.dot(u).abs() < 1e-5, "{label}: r.u != 0");
            assert!(
                (f.cross(u) - r).length() < 1e-5,
                "{label}: basis must be right-handed (forward x up == right)"
            );
            for c in [f.x, f.y, f.z, r.x, r.y, r.z, u.x, u.y, u.z] {
                assert!(
                    c != 0.0 || !c.is_sign_negative(),
                    "{label}: negative zero not canonicalized"
                );
            }
        };

        // Vertical Top-Down camera: target - eye = (0, -10, 0), up = (0, 1, 0).
        let (f, r, u) = safe_orthonormal_look_basis(
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
        );
        assert_orthonormal(f, r, u, "top_down_vertical");
        assert!((f - Vec3::NEG_Y).length() < 1e-6);
        assert!((r - Vec3::X).length() < 1e-6);
        assert!((u - Vec3::NEG_Z).length() < 1e-6);

        // Looking straight up (+Y) with up = +Y.
        let (f_up, r_up, u_up) =
            safe_orthonormal_look_basis(Vec3::ZERO, Vec3::new(0.0, 10.0, 0.0), Vec3::Y);
        assert_orthonormal(f_up, r_up, u_up, "straight_up");

        // Forward collinear with fallback Vec3::NEG_Z and up = Vec3::NEG_Z -> falls back to Vec3::X.
        let (f_nz, r_nz, u_nz) =
            safe_orthonormal_look_basis(Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0), Vec3::NEG_Z);
        assert_orthonormal(f_nz, r_nz, u_nz, "collinear_neg_z");
        assert!((u_nz - Vec3::X).length() < 1e-6);

        // Zero-length look delta and non-finite / zero-length up fall back cleanly.
        let (f_zero, r_zero, u_zero) =
            safe_orthonormal_look_basis(Vec3::splat(3.0), Vec3::splat(3.0), Vec3::ZERO);
        assert_orthonormal(f_zero, r_zero, u_zero, "coincident_and_zero_up");
        assert!((f_zero - Vec3::NEG_Z).length() < 1e-6);
        assert!((u_zero - Vec3::Y).length() < 1e-6);

        let (f_nan, r_nan, u_nan) = safe_orthonormal_look_basis(
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::new(0.0, f32::INFINITY, 0.0),
        );
        assert_orthonormal(f_nan, r_nan, u_nan, "non_finite_inputs");

        // RenderCamera::with_safe_up produces valid finite matrices for Top-Down vertical cameras.
        let top_down_cam = RenderCamera {
            position: [0.0, 10.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            ..RenderCamera::default()
        }
        .with_safe_up();
        let mats = top_down_cam
            .compute_camera_matrices([640, 360], WorldProfile::Full3D)
            .expect("guarded Top-Down RenderCamera must produce valid matrices");
        assert!(mats.view.is_finite());
        assert!(mats.proj.is_finite());
        assert!(mats.view_proj.is_finite());
        assert!((mats.up - Vec3::NEG_Z).length() < 1e-6);
    }

    #[test]
    fn jittered_camera_matrices_pin_wgpu_ndc_to_uv_sign_for_perspective_and_ortho() {
        let viewport = [320_u32, 180];
        let project_to_uv = |vp: Mat4, world_pt: Vec3| -> [f32; 2] {
            let clip = vp * world_pt.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            [ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5]
        };

        let test_jitters = [
            [0.375_f32, -0.25_f32],
            [-0.4375_f32, 0.4166667_f32],
            [0.5_f32, 0.5_f32],
        ];
        let world_pts = [
            Vec3::new(0.0, 0.0, -5.0),
            Vec3::new(1.25, -0.75, -8.5),
            Vec3::new(-0.9, 0.6, -3.2),
        ];

        // 1. Perspective camera (Full3D / Hd2D).
        let persp_cam = RenderCamera {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -10.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 100.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: core::f32::consts::FRAC_PI_3,
            },
        };
        for jitter_px in test_jitters {
            let mats = persp_cam
                .compute_camera_matrices_with_jitter(viewport, WorldProfile::Full3D, jitter_px)
                .expect("jittered perspective matrices");
            assert_eq!(mats.jitter_px, jitter_px);
            assert!((mats.jitter_uv[0] - jitter_px[0] / viewport[0] as f32).abs() < 1e-7);
            assert!((mats.jitter_uv[1] - jitter_px[1] / viewport[1] as f32).abs() < 1e-7);
            assert!((mats.jitter_ndc[0] - 2.0 * mats.jitter_uv[0]).abs() < 1e-7);
            assert!((mats.jitter_ndc[1] + 2.0 * mats.jitter_uv[1]).abs() < 1e-7);

            // inv_unjittered_view_proj * unjittered_view_proj == I
            let prod = mats.inv_unjittered_view_proj * mats.unjittered_view_proj;
            assert!((prod - Mat4::IDENTITY).abs_diff_eq(Mat4::ZERO, 1e-4));

            for &pt in &world_pts {
                let uv_0 = project_to_uv(mats.unjittered_view_proj, pt);
                let uv_j = project_to_uv(mats.view_proj, pt);
                assert!(
                    (uv_j[0] - (uv_0[0] + mats.jitter_uv[0])).abs() < 1e-5,
                    "perspective X jitter mismatch: uv_j={uv_j:?}, uv_0={uv_0:?}, jitter_uv={:?}",
                    mats.jitter_uv
                );
                assert!(
                    (uv_j[1] - (uv_0[1] + mats.jitter_uv[1])).abs() < 1e-5,
                    "perspective Y jitter mismatch: uv_j={uv_j:?}, uv_0={uv_0:?}, jitter_uv={:?}",
                    mats.jitter_uv
                );
            }
        }

        // 2. Orthographic camera (Hd2D / Side25D).
        let ortho_cam =
            RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 6.0, 16.0, 0.1, 100.0, false);
        for jitter_px in test_jitters {
            let mats = ortho_cam
                .compute_camera_matrices_with_jitter(viewport, WorldProfile::Hd2D, jitter_px)
                .expect("jittered ortho matrices");
            assert_eq!(mats.jitter_px, jitter_px);
            for &pt in &world_pts {
                let uv_0 = project_to_uv(mats.unjittered_view_proj, pt);
                let uv_j = project_to_uv(mats.view_proj, pt);
                assert!(
                    (uv_j[0] - (uv_0[0] + mats.jitter_uv[0])).abs() < 1e-5,
                    "ortho X jitter mismatch: uv_j={uv_j:?}, uv_0={uv_0:?}, jitter_uv={:?}",
                    mats.jitter_uv
                );
                assert!(
                    (uv_j[1] - (uv_0[1] + mats.jitter_uv[1])).abs() < 1e-5,
                    "ortho Y jitter mismatch: uv_j={uv_j:?}, uv_0={uv_0:?}, jitter_uv={:?}",
                    mats.jitter_uv
                );
            }
        }

        // 3. Strict Pure2D zero-jitter invariant even when non-zero jitter_px is passed.
        let pure_mats = ortho_cam
            .compute_camera_matrices_with_jitter(viewport, WorldProfile::Pure2D, [0.375, -0.42])
            .expect("Pure2D matrices with non-zero requested jitter");
        assert_eq!(pure_mats.jitter_px, [0.0, 0.0]);
        assert_eq!(pure_mats.jitter_uv, [0.0, 0.0]);
        assert_eq!(pure_mats.jitter_ndc, [0.0, 0.0]);
        assert_eq!(pure_mats.proj, pure_mats.unjittered_proj);
        assert_eq!(pure_mats.view_proj, pure_mats.unjittered_view_proj);
        assert_eq!(pure_mats.inv_view_proj, pure_mats.inv_unjittered_view_proj);

        // 4. Non-finite jitter rejected with ErrRenderInvalidResourceDesc.
        for bad_jitter in [
            [f32::NAN, 0.0],
            [0.0, f32::INFINITY],
            [f32::NEG_INFINITY, 0.0],
        ] {
            let err = persp_cam
                .compute_camera_matrices_with_jitter(viewport, WorldProfile::Full3D, bad_jitter)
                .expect_err("non-finite jitter must fail");
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }
    }
}
