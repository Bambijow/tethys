---
title: WebGPU Core Stencil Overdraw, Lighting Audit, and GPU Budget Contract Parity
tags: [lighting-audit, overdraw, stencil, webgpu-core, wgsl, render-scale, gpu-budget, argus]
areas: [crates/tethys-render/shaders/slang/lighting_audit.slang, crates/tethys-render/shaders/slang/post_tonemap.slang, crates/tethys-render/src/pipeline/lighting_audit.rs, crates/tethys-render/src/pipeline/unified.rs, crates/tethys-mcp/src/tools.rs, crates/tethys-cli/src/main.rs]
verified_against: 42ee586e88d86cfd11008068b3afa12ac52a0599
last_verified: 2026-12-26
code_refs: [crates/tethys-render/shaders/slang/lighting_audit.slang, crates/tethys-render/shaders/slang/post_tonemap.slang, crates/tethys-render/src/pipeline/lighting_audit.rs, crates/tethys-render/src/pipeline/unified.rs, crates/tethys-render/src/pipeline/forward.rs::vs_forward_mesh, crates/tethys-render/src/counters.rs::FrameCounters, crates/tethys-mcp/src/tools.rs, crates/tethys-cli/src/main.rs]
retire_when: WebGPU Core (naga::valid::Capabilities::empty()) natively supports unsampled Texture2D<uint> stencil reads without [[vk::image_format("unknown")]] and unified Depth24PlusStencil8 normal frames have zero overhead
---

# WebGPU Core Stencil Overdraw, Lighting Audit, and GPU Budget Contract Parity

## Context / symptom

Implementing the `T-22` stencil overdraw diagnostic, lighting audit pass, and `argus` GPU budget contract enforcement under WebGPU Core (`naga::valid::Capabilities::empty()`) surfaced four coupled traps:

1. **Slang `Texture2D<uint>` SPIR-V rejection:** Sampling `TextureAspect::StencilOnly` (`Depth24PlusStencil8`) in `lighting_audit.slang` and `post_tonemap.slang` failed `naga::valid::Capabilities::empty()` when Slang emitted storage-image reads instead of sampled `OpImageFetch`.
2. **Diagnostic depth drift, skinning mismatch & counter pollution:** Mixing `Depth32Float` and `Depth24PlusStencil8` across passes caused `LessEqual` depth drift; simplified overdraw vertex shaders diverged from `vs_forward_mesh` skinning; diagnostic modes like `MotionVectors`/`ReactiveMask`/`GiProbes` risked stale staging reads or dropped probe draws; and diagnostic passes polluted `FrameCounters::draw_calls`/`triangles`.
3. **Render-scale (`render_scale < 1.0`) mismatch & `u32` histogram overflow:** Dispatching `lighting_audit.slang` at only one resolution misaligned `PASS_FOCUS_SILHOUETTE` / `DebugView::Overdraw` display pixels against internal stencil pixels, and reducing weighted stencil sums in `u32` overflowed at high resolutions.
4. **MCP vs. CLI GPU budget contract drift:** `tethys play --headless --contracts` and MCP `critic.play` risked evaluating GPU budgets at different resolutions, leaking render dependencies into `tethys-argus`, holding the `SimSession` lock across GPU work, or inserting `RecordedRun` before GPU budget violations were attached.

## Root cause / key decision

- **`[[vk::image_format("unknown")]]` for `Texture2D<uint>`:** Annotate `Texture2D<uint>` stencil bindings in `lighting_audit.slang` and `post_tonemap.slang` with `[[vk::image_format("unknown")]]` (matching `rc2d_jfa_distance.slang`) so Slang emits sampled `OpImageFetch` that passes `naga::valid::Capabilities::empty()`.
- **Lazy shared `Depth24PlusStencil8` diagnostic pipeline:** Keep normal frames on `Depth32Float` with zero overhead or readback. On diagnostic audit/overdraw frames, lazily initialize a shared `Depth24PlusStencil8` pipeline across depth, forward, overdraw, and silhouette passes so `LessEqual` depth comparisons match exactly. Mirror `vs_forward_mesh`'s weighted-matrix skinning (`skin_mat = sum(joint * w_i); skin_mat * pos`), reject `MotionVectors`/`ReactiveMask`/`GiProbes` before GPU work, and never increment `FrameCounters::draw_calls` or `FrameCounters::triangles` in diagnostic passes.
- **Display-to-internal remapping & `u64`/`f64` CPU reduction:** Dispatch `lighting_audit.slang` over `max(output_dims, internal_dims)`, remap display pixels to internal pixels when sampling `PASS_FOCUS_SILHOUETTE` or `DebugView::Overdraw`, accumulate stencil counts strictly for `gid.xy < internal_dims`, and reduce GPU `u32` atomic histograms on CPU in `u64`/`f64` to prevent `u32` weighted-sum overflow.
- **Canonical `640x360` GPU budget parity & deferred run insertion:** Pin both MCP `critic.play` (`crates/tethys-mcp/src/tools.rs`) and CLI `tethys play --headless --contracts` (`crates/tethys-cli/src/main.rs`) to `DEFAULT_SCREENSHOT_WIDTH x DEFAULT_SCREENSHOT_HEIGHT` (`640x360`) independent of CLI `--width`/`--height`. Keep `tethys-argus` Simulation-Plane-pure (`scripts/check_sim_boundary.py`), release the `SimSession` lock before GPU evaluation, and defer `insert_run_with_catalog` until GPU budget violations are applied to `RecordedRun.report`.

## Why it was easy to get wrong

- Without `[[vk::image_format("unknown")]]`, Slang compiles `Texture2D<uint>` to a storage image op that fails WebGPU Core validation only at runtime/naga-check time.
- `Depth32Float` vs. `Depth24Plus` precision differences cause subtle `LessEqual` z-fighting in overdraw/silhouette passes that only appear on angled geometry.
- `u32` weighted-sum overflow in stencil histograms only triggers at high pixel counts/overdraw, passing small unit tests silently.
- Holding `SimSession` across GPU evaluation or inserting `RecordedRun` before applying GPU budget violations causes lock contention or reports clean runs when GPU budgets actually failed.

## Failed or rejected approaches

- **Switching normal frames to `Depth24PlusStencil8`:** Rejected to avoid paying stencil/readback overhead on non-diagnostic frames.
- **GPU-side `u32` weighted-sum reduction:** Rejected because high-resolution frames with heavy overdraw overflow `u32`.
- **Evaluating CLI GPU budgets at `--width`/`--height`:** Rejected because budget thresholds must match MCP `critic.play` at canonical `640x360`.

## Resolution

1. `crates/tethys-render/shaders/slang/lighting_audit.slang` and `crates/tethys-render/shaders/slang/post_tonemap.slang` use `[[vk::image_format("unknown")]]` on `Texture2D<uint>` stencil bindings for `naga::valid::Capabilities::empty()` parity.
2. `crates/tethys-render/src/pipeline/unified.rs`, `crates/tethys-render/src/pipeline/lighting_audit.rs`, `crates/tethys-render/src/pipeline/forward.rs`, and `crates/tethys-render/src/counters.rs` share a lazy `Depth24PlusStencil8` diagnostic pipeline, mirror `vs_forward_mesh` skinning, guard unsupported diagnostic modes before GPU work, and keep `FrameCounters` clean.
3. `lighting_audit.slang` and `crates/tethys-render/src/pipeline/lighting_audit.rs` dispatch over `max(output_dims, internal_dims)`, remap display-to-internal coordinates for `render_scale < 1.0`, gate stencil histogram writes to `gid.xy < internal_dims`, and reduce `u32` atomic histograms on CPU in `u64`/`f64`.
4. `crates/tethys-mcp/src/tools.rs` and `crates/tethys-cli/src/main.rs` enforce canonical `640x360` GPU budget evaluation, release `SimSession` before GPU work, and defer `insert_run_with_catalog` until GPU budget violations are recorded on `RecordedRun.report`.

## Prevention / detection

- Run `naga` validation with `naga::valid::Capabilities::empty()` across all Slang-compiled WGSL shaders, including `lighting_audit.slang` and `post_tonemap.slang`.
- Run `scripts/check_sim_boundary.py` to verify `tethys-argus` remains Simulation-Plane-pure.
- Keep parity tests verifying `640x360` GPU budget contract enforcement across both MCP `critic.play` and CLI `tethys play --headless --contracts`.

## Pointers

- `crates/tethys-render/shaders/slang/lighting_audit.slang`
- `crates/tethys-render/shaders/slang/post_tonemap.slang`
- `crates/tethys-render/src/pipeline/lighting_audit.rs`
- `crates/tethys-render/src/pipeline/unified.rs`
- `crates/tethys-render/src/pipeline/forward.rs` (`vs_forward_mesh`)
- `crates/tethys-render/src/counters.rs` (`FrameCounters`)
- `crates/tethys-mcp/src/tools.rs`
- `crates/tethys-cli/src/main.rs`
- `scripts/check_sim_boundary.py`
- Issue #22 (`T-22`)

## Tags

`lighting-audit`, `overdraw`, `stencil`, `webgpu-core`, `wgsl`, `render-scale`, `gpu-budget`, `argus`
