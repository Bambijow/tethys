//! Resolution-normalized physical Tilt-Shift Bokeh Depth of Field passes (`PASS_TILT_SHIFT_DOF_COC`
//! and `PASS_TILT_SHIFT_DOF_BOKEH`).

/// Declarative render-graph pass name for the signed Circle-of-Confusion (CoC) computation pass.
pub const PASS_TILT_SHIFT_DOF_COC: &str = "tilt_shift_dof_coc_pass";

/// Declarative render-graph pass name for the 32-tap Golden-Angle Vogel disk bokeh gather pass.
pub const PASS_TILT_SHIFT_DOF_BOKEH: &str = "tilt_shift_dof_bokeh_pass";
