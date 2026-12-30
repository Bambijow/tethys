//! Deterministic scratch-reusing 3D spatial Area-of-Interest (AOI) grid.
//!
//! Uses [`BTreeMap`] (zero `HashMap`) and reuses per-cell `Vec<usize>` buffers across ticks so
//! 60 Hz server interest management avoids per-tick heap allocations.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{NetError, NetResult};
use crate::prediction::{NetEntityId, ReplicatedEntityState};

/// Maximum number of free recycled cell buffers retained in the internal pool.
const MAX_FREE_CELL_VECS: usize = 256;

/// Maximum cell-box volume before [`SpatialAoiGrid::query_visible`] switches from 3D grid probing
/// to scanning currently populated cells directly (prevents degenerate loops for huge radii).
const MAX_BOX_PROBE_CELLS: i64 = 4096;

/// Deterministic 3D uniform spatial hash grid backed by [`BTreeMap`] with in-place scratch reuse.
#[derive(Clone, Debug)]
pub struct SpatialAoiGrid {
    cell_size: f32,
    cells: BTreeMap<(i32, i32, i32), Vec<usize>>,
    populated_cells: Vec<(i32, i32, i32)>,
    free_vecs: Vec<Vec<usize>>,
}

impl SpatialAoiGrid {
    /// Creates a new [`SpatialAoiGrid`] with uniform cubic cell edge length `cell_size`.
    ///
    /// Fails with [`NetError::InvalidConfig`] if `cell_size` is non-finite or `<= 0.0`.
    pub fn new(cell_size: f32) -> NetResult<Self> {
        if !cell_size.is_finite() || cell_size <= 0.0 {
            return Err(NetError::InvalidConfig(format!(
                "SpatialAoiGrid cell_size ({cell_size}) must be finite and > 0.0"
            )));
        }
        Ok(Self {
            cell_size,
            cells: BTreeMap::new(),
            populated_cells: Vec::new(),
            free_vecs: Vec::new(),
        })
    }

    /// Returns the configured cubic cell edge length in world units.
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Returns the number of cells populated during the most recent [`Self::rebuild`].
    pub fn populated_cell_count(&self) -> usize {
        self.populated_cells.len()
    }

    /// Returns the total number of retained cell entries in the underlying [`BTreeMap`].
    pub fn retained_cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Returns the aggregate allocated `Vec<usize>` capacity retained across cell buckets and pool.
    pub fn total_cell_capacity(&self) -> usize {
        let map_cap: usize = self.cells.values().map(Vec::capacity).sum();
        let pool_cap: usize = self.free_vecs.iter().map(Vec::capacity).sum();
        map_cap.saturating_add(pool_cap)
    }

    /// Converts a finite world-space 3D position into clamped deterministic `(cx, cy, cz)` cell
    /// coordinates, returning `None` if any component is non-finite.
    pub fn cell_coord(&self, position: [f32; 3]) -> Option<(i32, i32, i32)> {
        Some((
            quantize_axis(position[0], self.cell_size)?,
            quantize_axis(position[1], self.cell_size)?,
            quantize_axis(position[2], self.cell_size)?,
        ))
    }

    /// Rebuilds the spatial grid from `entities`, clearing previously populated cell buffers in
    /// place to preserve allocated `Vec<usize>` capacities across ticks.
    pub fn rebuild(&mut self, entities: &[ReplicatedEntityState]) {
        // Clear all previously populated cell buffers in place without dropping their capacities.
        for coord in self.populated_cells.drain(..) {
            if let Some(bucket) = self.cells.get_mut(&coord) {
                bucket.clear();
            }
        }

        // Insert every entity with a finite position into its spatial cell.
        for (idx, entity) in entities.iter().enumerate() {
            let Some(coord) = self.cell_coord(entity.position) else {
                continue;
            };
            if let Some(bucket) = self.cells.get_mut(&coord) {
                if bucket.is_empty() {
                    self.populated_cells.push(coord);
                }
                bucket.push(idx);
            } else {
                let mut bucket = self.free_vecs.pop().unwrap_or_default();
                bucket.clear();
                bucket.push(idx);
                self.cells.insert(coord, bucket);
                self.populated_cells.push(coord);
            }
        }

        // Prune stale empty cells only when retained map size substantially outgrows active
        // population, recycling their Vec capacities into `free_vecs`.
        let prune_threshold = self.populated_cells.len().saturating_mul(4).max(256);
        if self.cells.len() > prune_threshold {
            let mut empty_coords = Vec::new();
            for (&coord, bucket) in &self.cells {
                if bucket.is_empty() {
                    empty_coords.push(coord);
                }
            }
            for coord in empty_coords {
                if let Some(bucket) = self.cells.remove(&coord) {
                    if self.free_vecs.len() < MAX_FREE_CELL_VECS && bucket.capacity() > 0 {
                        self.free_vecs.push(bucket);
                    }
                }
            }
        }
    }

    /// Queries all entities visible from `origin` within `radius` (or `radius + hysteresis` when
    /// already present in `previously_visible`), always including `controlled_entity` if present.
    ///
    /// Clears `out_indices` (reusing caller capacity), appends matching indices, sorts
    /// deterministically by ascending `entities[idx].entity_id`, and deduplicates.
    #[allow(clippy::too_many_arguments)]
    pub fn query_visible(
        &self,
        entities: &[ReplicatedEntityState],
        origin: [f32; 3],
        controlled_entity: Option<NetEntityId>,
        previously_visible: &BTreeSet<NetEntityId>,
        radius: f32,
        hysteresis: f32,
        out_indices: &mut Vec<usize>,
    ) {
        out_indices.clear();

        if origin.iter().all(|v| v.is_finite()) {
            let r_in = if radius.is_finite() && radius > 0.0 {
                f64::from(radius)
            } else {
                0.0
            };
            let hyst = if hysteresis.is_finite() && hysteresis > 0.0 {
                f64::from(hysteresis)
            } else {
                0.0
            };
            let r_out = r_in + hyst;
            let r_in_sq = r_in * r_in;
            let r_out_sq = r_out * r_out;

            let min_x = quantize_axis_f64(f64::from(origin[0]) - r_out, self.cell_size);
            let max_x = quantize_axis_f64(f64::from(origin[0]) + r_out, self.cell_size);
            let min_y = quantize_axis_f64(f64::from(origin[1]) - r_out, self.cell_size);
            let max_y = quantize_axis_f64(f64::from(origin[1]) + r_out, self.cell_size);
            let min_z = quantize_axis_f64(f64::from(origin[2]) - r_out, self.cell_size);
            let max_z = quantize_axis_f64(f64::from(origin[2]) + r_out, self.cell_size);

            let span_x = i64::from(max_x) - i64::from(min_x) + 1;
            let span_y = i64::from(max_y) - i64::from(min_y) + 1;
            let span_z = i64::from(max_z) - i64::from(min_z) + 1;
            let probe_volume = span_x.saturating_mul(span_y).saturating_mul(span_z);

            if probe_volume <= MAX_BOX_PROBE_CELLS
                && probe_volume <= self.populated_cells.len() as i64
            {
                for cx in min_x..=max_x {
                    for cy in min_y..=max_y {
                        for cz in min_z..=max_z {
                            if let Some(bucket) = self.cells.get(&(cx, cy, cz)) {
                                collect_matching_from_bucket(
                                    bucket,
                                    entities,
                                    origin,
                                    previously_visible,
                                    r_in_sq,
                                    r_out_sq,
                                    out_indices,
                                );
                            }
                        }
                    }
                }
            } else {
                for &coord in &self.populated_cells {
                    if coord.0 < min_x
                        || coord.0 > max_x
                        || coord.1 < min_y
                        || coord.1 > max_y
                        || coord.2 < min_z
                        || coord.2 > max_z
                    {
                        continue;
                    }
                    if let Some(bucket) = self.cells.get(&coord) {
                        collect_matching_from_bucket(
                            bucket,
                            entities,
                            origin,
                            previously_visible,
                            r_in_sq,
                            r_out_sq,
                            out_indices,
                        );
                    }
                }
            }
        }

        // Always include the client's controlled entity if present in `entities`, even when outside
        // `radius + hysteresis`.
        if let Some(ctrl_id) = controlled_entity {
            if !ctrl_id.is_none()
                && !out_indices
                    .iter()
                    .any(|&idx| entities[idx].entity_id == ctrl_id)
            {
                if let Some(pos) = entities.iter().position(|e| e.entity_id == ctrl_id) {
                    out_indices.push(pos);
                }
            }
        }

        out_indices.sort_unstable_by_key(|&idx| (entities[idx].entity_id, idx));
        out_indices.dedup_by_key(|idx| entities[*idx].entity_id);
    }
}

fn collect_matching_from_bucket(
    bucket: &[usize],
    entities: &[ReplicatedEntityState],
    origin: [f32; 3],
    previously_visible: &BTreeSet<NetEntityId>,
    r_in_sq: f64,
    r_out_sq: f64,
    out_indices: &mut Vec<usize>,
) {
    for &idx in bucket {
        let Some(entity) = entities.get(idx) else {
            continue;
        };
        let dx = f64::from(entity.position[0]) - f64::from(origin[0]);
        let dy = f64::from(entity.position[1]) - f64::from(origin[1]);
        let dz = f64::from(entity.position[2]) - f64::from(origin[2]);
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if dist_sq <= r_in_sq
            || (previously_visible.contains(&entity.entity_id) && dist_sq <= r_out_sq)
        {
            out_indices.push(idx);
        }
    }
}

#[inline]
fn quantize_axis(value: f32, cell_size: f32) -> Option<i32> {
    if !value.is_finite() {
        return None;
    }
    Some(quantize_axis_f64(f64::from(value), cell_size))
}

#[inline]
fn quantize_axis_f64(value: f64, cell_size: f32) -> i32 {
    let cell = (value / f64::from(cell_size)).floor();
    if cell <= f64::from(i32::MIN) {
        i32::MIN
    } else if cell >= f64::from(i32::MAX) {
        i32::MAX
    } else {
        cell as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::PeerId;

    fn make_entity(id: u32, pos: [f32; 3]) -> ReplicatedEntityState {
        ReplicatedEntityState {
            entity_id: NetEntityId::from_parts(id, 1),
            owner_peer: PeerId(1),
            position: pos,
            ..ReplicatedEntityState::default()
        }
    }

    #[test]
    fn radius_inclusion_exclusion_and_deterministic_sorting() {
        let mut grid = SpatialAoiGrid::new(25.0).expect("valid cell size");
        // Insert deliberately out of ascending NetEntityId order.
        let entities = vec![
            make_entity(30, [10.0, 0.0, 0.0]),
            make_entity(10, [50.0, 0.0, 0.0]), // exactly on radius boundary
            make_entity(20, [50.01, 0.0, 0.0]), // just outside radius
            make_entity(5, [-20.0, 15.0, 0.0]), // distance = 25.0
        ];
        grid.rebuild(&entities);

        let mut out = Vec::new();
        let prev = BTreeSet::new();
        grid.query_visible(&entities, [0.0, 0.0, 0.0], None, &prev, 50.0, 5.0, &mut out);

        let visible_ids: Vec<NetEntityId> = out.iter().map(|&i| entities[i].entity_id).collect();
        assert_eq!(
            visible_ids,
            vec![
                NetEntityId::from_parts(5, 1),
                NetEntityId::from_parts(10, 1),
                NetEntityId::from_parts(30, 1),
            ]
        );
    }

    #[test]
    fn hysteresis_retains_previously_visible_entity_within_margin() {
        let mut grid = SpatialAoiGrid::new(20.0).expect("valid cell size");
        let e_in_hyst = make_entity(1, [53.0, 0.0, 0.0]); // between radius 50 and radius+hyst 55
        let e_beyond = make_entity(2, [56.0, 0.0, 0.0]); // beyond 55
        let entities = vec![e_in_hyst.clone(), e_beyond.clone()];
        grid.rebuild(&entities);

        let mut out = Vec::new();
        let empty_prev = BTreeSet::new();
        grid.query_visible(
            &entities,
            [0.0, 0.0, 0.0],
            None,
            &empty_prev,
            50.0,
            5.0,
            &mut out,
        );
        assert!(
            out.is_empty(),
            "neither entity enters without prior visibility"
        );

        let mut prev = BTreeSet::new();
        prev.insert(e_in_hyst.entity_id);
        prev.insert(e_beyond.entity_id);
        grid.query_visible(&entities, [0.0, 0.0, 0.0], None, &prev, 50.0, 5.0, &mut out);

        assert_eq!(out.len(), 1);
        assert_eq!(entities[out[0]].entity_id, e_in_hyst.entity_id);
    }

    #[test]
    fn controlled_entity_is_always_included_even_far_outside_radius() {
        let mut grid = SpatialAoiGrid::new(25.0).expect("valid cell size");
        let far_self = make_entity(99, [5000.0, -3000.0, 1000.0]);
        let near_other = make_entity(1, [5.0, 0.0, 0.0]);
        let entities = vec![far_self.clone(), near_other.clone()];
        grid.rebuild(&entities);

        let mut out = Vec::new();
        let prev = BTreeSet::new();
        grid.query_visible(
            &entities,
            [0.0, 0.0, 0.0],
            Some(far_self.entity_id),
            &prev,
            50.0,
            5.0,
            &mut out,
        );

        let visible_ids: Vec<NetEntityId> = out.iter().map(|&i| entities[i].entity_id).collect();
        assert_eq!(visible_ids, vec![near_other.entity_id, far_self.entity_id]);
    }

    #[test]
    fn rebuild_reuses_cell_buffer_capacities_across_ticks() {
        let mut grid = SpatialAoiGrid::new(25.0).expect("valid cell size");
        let mut entities: Vec<ReplicatedEntityState> = (1..=64)
            .map(|i| make_entity(i, [(i % 8) as f32 * 3.0, 0.0, (i / 8) as f32 * 3.0]))
            .collect();

        grid.rebuild(&entities);
        let initial_cap = grid.total_cell_capacity();
        assert!(initial_cap >= 64);

        // Rebuild repeatedly with minor movement inside the same spatial cells.
        for tick in 0..20 {
            for e in &mut entities {
                e.position[0] += if tick % 2 == 0 { 0.1 } else { -0.1 };
            }
            grid.rebuild(&entities);
            assert_eq!(
                grid.total_cell_capacity(),
                initial_cap,
                "cell capacities must be preserved without reallocation across rebuilds"
            );
        }
    }

    #[test]
    fn huge_coordinates_and_radius_do_not_overflow_or_stall() {
        let mut grid = SpatialAoiGrid::new(10.0).expect("valid cell size");
        let entities = vec![
            make_entity(1, [1.0e20, 0.0, 0.0]),
            make_entity(2, [0.0, 0.0, 0.0]),
        ];
        grid.rebuild(&entities);

        let mut out = Vec::new();
        let prev = BTreeSet::new();
        grid.query_visible(
            &entities,
            [0.0, 0.0, 0.0],
            None,
            &prev,
            1.0e12,
            1.0e6,
            &mut out,
        );
        assert_eq!(out, vec![1]);
    }

    #[test]
    fn query_visible_deduplicates_duplicate_entity_ids_in_input() {
        let mut grid = SpatialAoiGrid::new(25.0).expect("valid cell size");
        let entities = vec![
            make_entity(7, [1.0, 0.0, 0.0]),
            make_entity(7, [2.0, 0.0, 0.0]),
            make_entity(3, [3.0, 0.0, 0.0]),
        ];
        grid.rebuild(&entities);

        let mut out = Vec::new();
        let prev = BTreeSet::new();
        grid.query_visible(&entities, [0.0, 0.0, 0.0], None, &prev, 50.0, 5.0, &mut out);

        let visible_ids: Vec<NetEntityId> = out.iter().map(|&i| entities[i].entity_id).collect();
        assert_eq!(
            visible_ids,
            vec![NetEntityId::from_parts(3, 1), NetEntityId::from_parts(7, 1)]
        );
    }
}
