---
title: WebGPU Core GI3D O(1) SDF Slab, Lipschitz Safety, and Shared3DAssetCache Lifecycle
tags: [gi3d, sdf, webgpu-core, wgsl, lipschitz, vram, asset-cache]
areas: [crates/tethys-assets/src/cooked.rs, crates/tethys-assets/src/ingest/sdf.rs, crates/tethys-render/src/scene/gpu_assets.rs, crates/tethys-render/src/pipeline/gi3d.rs, crates/tethys-render/src/scene/world_extract.rs]
verified_against: 3bbd08f70258691b332ffc2816cc786a72c11e6b
last_verified: 2026-12-26
code_refs: [crates/tethys-assets/src/cooked.rs::CookedMeshSdf.to_packed_u32_snorm, crates/tethys-assets/src/cooked.rs::CookedMeshSdf.sample_trilinear, crates/tethys-assets/src/ingest/sdf.rs::bake_mesh_sdf, crates/tethys-render/src/scene/gpu_assets.rs::GpuResourceRegistry.upload_mesh_sdf_with_handle, crates/tethys-render/src/scene/gpu_assets.rs::GpuResourceRegistry.unload_mesh_sdf, crates/tethys-render/src/scene/gpu_assets.rs::GpuResourceRegistry.sdf_slab_revision, crates/tethys-render/src/pipeline/gi3d.rs::GpuSdfInstance.from_entity, crates/tethys-render/src/pipeline/gi3d.rs::Gi3dPass.prepare_frame, crates/tethys-render/src/scene/world_extract.rs::Shared3DAssetCache.try_load_bound_sdf, crates/tethys-render/src/scene/world_extract.rs::Shared3DAssetCache.apply_async_sdf_completion]
retire_when: WebGPU Core (naga::valid::Capabilities::empty()) adds standard scalar i16 storage buffers and bindless 3D texture arrays across desktop and wasm32; verify by checking the W3C WGSL core specification and naga validator Capabilities::empty()
---

# WebGPU Core GI3D O(1) SDF Slab, Lipschitz Safety, and `Shared3DAssetCache` Lifecycle

## Context / symptom

Implementing zero-bake 3D SDF sphere-tracing GI (`T-21`) under WebGPU Core (`naga::valid::Capabilities::empty()`) hit five coupled traps:

1. **Binding & storage-type limits:** WebGPU Core has no bindless 3D texture arrays, no scalar `i16` storage buffers, and a `<= 8` fragment storage-buffer limit.
2. **Sphere-tracing oversteps:** Rays leaked through sheared or thin non-uniformly scaled walls, and exterior distances jumped discontinuously across padded SDF AABB faces.
3. **Blacked-out `fast_preview` rooms:** Unbaked single-mesh rooms (`has_sdf == false`) using an AABB fallback trapped interior rays and turned probes black.
4. **Slab corruption & stale bind groups:** Failed SDF replacements could destroy the prior entry, freeing all SDFs left peak slab VRAM allocated, and buffer reallocations risked dangling bind groups.
5. **Dual-bridge cache drift:** `tethys-player::SceneRenderBridge` and `tethys-mcp::OffscreenScreenshotEngine` diverged on SDF eviction, negative caching, and `WebLite` zero-VRAM bypass.

## Root cause / key decision

- **O(1) packed `array<u32>` slab:** Pack pairs of symmetric `snorm16` voxels (`[-32767, +32767]`, never `-32768`) into little-endian `u32` words (`CookedMeshSdf::to_packed_u32_snorm`), decoded in WGSL with `unpack2x16snorm` parity. One global slab buffer + one flat `GpuSdfInstance` array keeps `@group(3)` at 3 storage buffers (`6 <= 8` total fragment storage buffers).
- **Quadrature exterior bound:** Outside `[bounds_min, bounds_max]`, combine Euclidean distance to the padded AABB (`d_out`) with `max(d_in, 0.0)` as `sqrt(d_out^2 + max(d_in, 0.0)^2)` so local distance is continuous across AABB faces and never overestimates.
- **Shear-safe Lipschitz lower bound:** For an invertible affine transform `A` (`model`) with inverse `A^-1` (`world_to_local`), use `min(|col_i|)` only when columns are orthogonal; otherwise clamp by `1 / ||A^-1||_F` (the Frobenius norm of the upper-left 3x3 of `world_to_local`, bounded above by `min(|col_i|)` and floored at `1e-4`).
- **Hollow-bounds `fast_preview` guard:** When `has_sdf == false` (`GPU_SDF_FLAG_NONE`), skip the fallback box whenever `ray_origin_ws` lies strictly inside `[world_aabb_min, world_aabb_max]`.
- **Transactional slab + `sdf_slab_revision`:** Validate projected live word count (`<= u32::MAX`) *before* unloading an existing handle on replacement; coalesce free ranges, compact when fragmentation crosses threshold, shrink the GPU buffer back to 4 bytes when `mesh_sdfs` empties, and increment `sdf_slab_revision` on every mutation so `Gi3dPass::prepare_frame` rebuilds bind groups only on revision changes.
- **Single cache authority:** Route all GPU SDF loading, stale async completion rejection, negative caching (`failed_sdfs`), LRU/VRAM eviction, and `WebLite`/non-`Full3D` zero-VRAM bypass through `Shared3DAssetCache`.

## Why it was easy to get wrong

- `min(|col_i|)` is exact for rotation + non-uniform scale, so axis-aligned test boxes pass while sheared meshes silently overstep and leak light through walls.
- Naive exterior clamping (`outside_dist + inside_dist`) overestimates diagonal corner distances or introduces a negative pull when `inside_dist < 0` on a boundary voxel.
- Unloading the old handle before checking `u32::MAX` overflow leaves the registry without either the old or new SDF on error.
- Separate SDF caches in player vs. MCP screenshot bridges cause headless screenshots and live rendering to disagree on `Preview` fallbacks and `WebLite` VRAM budgets.

## Failed or rejected approaches

- **Per-entity 3D textures / bindless arrays:** Rejected because WebGPU Core (`Capabilities::empty()`) forbids bindless arrays and per-entity bind groups break O(1) draw/compute binding.
- **Unconditional `min(|col_i|)` scaling:** Rejected because shear can shrink the smallest singular value `sigma_min(A)` arbitrarily below `min(|col_i|)`.
- **Solid AABB fallback for all `fast_preview` meshes:** Rejected because any probe inside an unbaked single-mesh room starts inside the AABB and immediately terminates every ray as occluded.

## Resolution

1. `CookedMeshSdf` (`crates/tethys-assets/src/cooked.rs`) quantizes distances via `quantize_distance_snorm16`, packs `array<u32>` via `to_packed_u32_snorm`, and mirrors shader quadrature in `sample_trilinear`. `bake_mesh_sdf` (`crates/tethys-assets/src/ingest/sdf.rs`) stores strictly non-negative unsigned shell distances for open/non-manifold meshes (`is_closed_manifold = false`).
2. `GpuSdfInstance::from_entity` (`crates/tethys-render/src/pipeline/gi3d.rs`) computes orthogonal `min(|col_i|)` or sheared `min(1 / ||A^-1||_F, min(|col_i|)).max(1e-4)` into `world_aabb_min_scale[3]` and encodes `GPU_SDF_FLAG_NONE` / `OPEN_SDF` / `CLOSED_SDF`.
3. `eval_instance_sdf_ws` (`crates/tethys-render/shaders/slang/gi3d_probe_update.slang`) enforces the hollow-bounds `fast_preview` guard, `unpack2x16snorm`-equivalent voxel decoding, exterior quadrature, and `* min_scale`.
4. `GpuResourceRegistry::upload_mesh_sdf_with_handle` and `unload_mesh_sdf` (`crates/tethys-render/src/scene/gpu_assets.rs`) enforce transactional replacement, free-range coalescing, compaction, empty-slab shrink, and monotonic `sdf_slab_revision` invalidation consumed by `Gi3dPass::prepare_frame`.
5. `Shared3DAssetCache::try_load_bound_sdf`, `apply_async_sdf_completion`, and `prune_catalog_removed_sdfs` (`crates/tethys-render/src/scene/world_extract.rs`) unify SDF lifecycle, negative caching, and `WebLite` zero-VRAM bypass across both player and MCP bridges.

## Prevention / detection

- Run `naga` validation with `naga::valid::Capabilities::empty()` on `GI3D_PROBE_UPDATE_WGSL` and `GI3D_PROBE_DEBUG_WGSL` in `crates/tethys-render/src/pipeline/gi3d.rs` tests.
- Keep unit tests covering CPU/GPU `unpack2x16snorm` parity, sheared-transform Lipschitz bounds, `sdf_slab_revision` bind-group rebuild counts, empty-slab shrink, and `WebLite` zero-VRAM invariants.
- Enforce `Shared3DAssetCache` as the sole SDF cache path whenever adding new render bridges.

## Pointers

- `crates/tethys-assets/src/cooked.rs` (`CookedMeshSdf`, `quantize_distance_snorm16`, `decode_packed_u32_snorm`)
- `crates/tethys-assets/src/ingest/sdf.rs` (`bake_mesh_sdf`)
- `crates/tethys-render/src/scene/gpu_assets.rs` (`GpuResourceRegistry`, `sdf_slab_revision`)
- `crates/tethys-render/src/pipeline/gi3d.rs` (`GpuSdfInstance::from_entity`, `Gi3dPass::prepare_frame`, `Gi3dPass::release_resources`)
- `crates/tethys-render/shaders/slang/gi3d_probe_update.slang` (`eval_instance_sdf_ws`, `sample_sdf_voxel`)
- `crates/tethys-render/src/scene/world_extract.rs` (`Shared3DAssetCache`)
- Issue #21 (`T-21 : GI 3D Zero-Bake SDF & Rapier Probes`)

## Tags

`gi3d`, `sdf`, `webgpu-core`, `wgsl`, `lipschitz`, `vram`, `asset-cache`
