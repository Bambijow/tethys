---
title: Rapier TriMesh GI3D Probe Placement, Per-Component Signed-Volume Cavities, and Cache Invalidation
tags: [gi3d, probes, trimesh, rapier, collision, argus, cache-key]
areas: [crates/tethys-render/src/gi3d.rs, crates/tethys-argus/src/check.rs]
verified_against: 3bbd08f70258691b332ffc2816cc786a72c11e6b
last_verified: 2026-12-26
code_refs: [crates/tethys-render/src/gi3d.rs::place_gi_probes_from_static_colliders, crates/tethys-render/src/gi3d.rs::partition_closed_trimesh_components, crates/tethys-render/src/gi3d.rs::closed_component_signed_volume, crates/tethys-render/src/gi3d.rs::closed_trimesh_is_inside, crates/tethys-render/src/gi3d.rs::Gi3dProbeCacheKey.new, crates/tethys-render/src/gi3d.rs::hash_static_set_geometry, crates/tethys-render/src/gi3d.rs::query_static_signed_clearance, crates/tethys-argus/src/check.rs::critic_check_with_assets, crates/tethys-argus/src/check.rs::emit_thin_static_wall_warning]
---

# Rapier `TriMesh` GI3D Probe Placement, Per-Component Signed-Volume Cavities, and Cache Invalidation

## Context / symptom

Placing 3D GI irradiance probes against arbitrary `.glb` `StaticColliderSet3D` rooms and archways produced two opposite failure modes:

1. **Hollow rooms blacked out:** Treating an open single-sided room shell or an inward-wound interior room cavity as a solid volume classified every interior probe as "inside solid geometry" and deactivated the room.
2. **Probes trapped in solid walls or stale across recooks:** Skipping `TriMesh` inside classification trapped probes inside thick walls; ignoring `HeightField`/`RoundTriangle` fell back to solid AABBs (blacking out terrain valleys); and keying probe caches only by top-level AABB/handle missed child geometry changes inside `Compound` colliders.

## Root cause / key decision

- **Per-component closedness + `f64` signed-volume cavity filtering:** Weld vertices at `0.1 mm` (`quantize_vertex`), partition triangles into edge-connected components (`partition_closed_trimesh_components`), and require every undirected welded edge in a component to have balanced opposite directed edges (`forward_count == reverse_count >= 1`). Compute each closed component's exact `f64` signed volume (`closed_component_signed_volume`). Keep all positive-volume (`vol > 0`, outward-wound) shells, and keep negative-volume (`vol < 0`, inward-wound) shells *only* when enclosed by at least one positive-volume shell (true interior cavities). Drop lone unenclosed inward room shells from winding (while keeping all triangles for Euclidean surface clearance).
- **Signed ray crossing majority vote:** Classify `p_local` against retained closed components using 3 slightly-perturbed orthogonal rays (`closed_trimesh_is_inside`), accumulating signed crossings (`+1` outward exit, `-1` inward entry, deduplicated per-hit) and taking `>= 2` votes (`signed_winding > 0`).
- **Hard `>= 0.10 m` clearance gate:** Run up to 6 iterative outward push-out steps (bounded by `max_offset_m`), fall back to a deterministic 18-direction escape search (`try_escape_probe_search`) for concave corners/symmetry planes, and enforce a final hard verification gate (`!is_inside && unsigned_distance_m >= min_clearance_m` plus `is_point_inside == false`) so zero active probes can remain trapped inside solid geometry.
- **Explicit `HeightField` and `RoundTriangle` handling:** Convert `HeightField` to an open `TriMesh` (`closed_components = []`) so terrain never collapses to a solid AABB, and evaluate `RoundTriangle` with its `border_radius` instead of AABB fallback.
- **Geometry + transform cache key:** `Gi3dProbeCacheKey::new` hashes both `StaticColliderSet3D::topology_hash` and `hash_static_set_geometry` (every flattened non-sensor child shape variant, canonicalized local-to-world pose with antipodal quaternion sign canonicalization, primitive dimensions, convex/trimesh buffers, and heightfield heights) alongside `Gi3dProbeGridSpec::spec_hash`.

## Why it was easy to get wrong

- A single `.glb` collider often mixes closed outward solid walls, an inward cavity shell, and open decorative trim in one `TriMesh`; testing closedness globally on the whole mesh fails whenever even one open trim triangle is present.
- Keeping an unenclosed inward-wound room shell in the winding set cancels interior outward obstacles (`+1 - 1 = 0`), causing probes inside pillars/crates in that room to be misclassified as outside.
- `f32` signed-volume accumulation loses precision on large world-offset meshes, flipping cavity sign; `f64` avoids cancellation drift.
- Falling through to `LocalAabbFallback` for `HeightField` turns an entire undulating terrain mesh into a giant solid box that deactivates every probe in valleys.

## Failed or rejected approaches

- **Whole-mesh watertightness check + unsigned ray parity:** Rejected because mixed open+closed `.glb` assets fail watertightness globally, and unsigned odd/even parity fails on overlapping solid boxes (`2` crossings -> outside) and hollow rooms.
- **Skipping `Compound` child geometry in `Gi3dProbeCacheKey`:** Rejected because re-cooking a `Compound` collider within the same outer AABB leaves stale probe offsets active.
- **Single-pass push-out without a final hard gate:** Rejected because pushing a probe out of one wall in a thin corridor or L-corner can push it into an adjacent wall.

## Resolution

1. `partition_closed_trimesh_components`, `closed_component_signed_volume`, and `closed_trimesh_is_inside` in `crates/tethys-render/src/gi3d.rs` deterministically classify arbitrary mixed closed+open `.glb` `TriMesh` colliders without trapping probes in walls or blacking out hollow rooms.
2. `PreparedStaticSet::from_static_set` flattens `Compound` hierarchies and handles `HeightField` (open surface) and `RoundTriangle` (exact triangle + `border_radius`) explicitly.
3. `place_gi_probes_from_static_colliders` enforces iterative push-out, 18-direction bounded escape search, and the final hard `>= GI3D_MIN_PROBE_CLEARANCE_M` (`0.10 m`) verification gate.
4. `Gi3dProbeCacheKey::new` / `hash_static_set_geometry` invalidates probe grids deterministically on any non-sensor transform or child-shape mutation.
5. `tethys-argus` (`crates/tethys-argus/src/check.rs`) surfaces `OPEN_NON_MANIFOLD_WALL` and `WARN_THIN_STATIC_WALL` (`DEFAULT_THIN_WALL_THRESHOLD_M = 0.08 m`) early during static scene validation so authors fix leaky single-sided/thin walls before runtime GI.

## Prevention / detection

- Keep unit tests in `crates/tethys-render/src/gi3d.rs` covering: hollow rooms (outer outward + inner inward cavity), lone inward room shells containing outward pillars, mixed closed+open `TriMesh`, `HeightField` valley probes, `RoundTriangle` clearance, `Compound` child recook cache invalidation, and the `0` trapped active probes invariant.
- Run `critic_check_with_assets` (`crates/tethys-argus/src/check.rs`) in CI/authoring workflows to flag `OPEN_NON_MANIFOLD_WALL` and `WARN_THIN_STATIC_WALL`.

## Pointers

- `crates/tethys-render/src/gi3d.rs` (`place_gi_probes_from_static_colliders`, `partition_closed_trimesh_components`, `closed_component_signed_volume`, `closed_trimesh_is_inside`, `Gi3dProbeCacheKey`, `query_static_signed_clearance`)
- `crates/tethys-argus/src/check.rs` (`critic_check_with_assets`, `emit_thin_static_wall_warning`, `DEFAULT_THIN_WALL_THRESHOLD_M`)
- Issue #21 (`T-21 : GI 3D Zero-Bake SDF & Rapier Probes`)

## Tags

`gi3d`, `probes`, `trimesh`, `rapier`, `collision`, `argus`, `cache-key`
