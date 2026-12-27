//! Strict total-order deterministic A* pathfinding engine with bounded node expansion.
//!
//! Uses a `BinaryHeap<Reverse<AStarKey>>` keyed by `(f_ord, h_ord, node_id)` so no two distinct
//! graph nodes can ever tie in the open set, guaranteeing identical expansion sequences across
//! platforms and runs.

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::nav::{NavQueryConfig, float_to_ordered_u32};

const NO_PARENT: u32 = u32::MAX;

/// Strict total-order priority key for deterministic A* open-set ordering.
///
/// Ordered lexicographically by `(f_ord, h_ord, node_id)`. Because `node_id` is unique per graph
/// node, two distinct nodes can never compare equal.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct AStarKey {
    /// Sortable canonical IEEE-754 bits of `f = g + h`.
    pub f_ord: u32,
    /// Sortable canonical IEEE-754 bits of heuristic `h` (tie-breaker preferring closer-to-goal).
    pub h_ord: u32,
    /// Unique deterministic node identifier (final strict total-order tie-breaker).
    pub node_id: u32,
}

impl AStarKey {
    /// Constructs an [`AStarKey`] from finite `f`, finite `h`, and unique `node_id`.
    #[inline]
    pub fn new(f: f32, h: f32, node_id: u32) -> Self {
        Self {
            f_ord: float_to_ordered_u32(f),
            h_ord: float_to_ordered_u32(h),
            node_id,
        }
    }
}

/// Output of a generic deterministic A* search over an indexed graph `0..node_count`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AStarSearchOutcome {
    /// Ordered node sequence `[start, ..., target]` (empty if unreachable or capped without
    /// partial paths enabled).
    pub nodes: Vec<u32>,
    /// Total number of nodes expanded during the search.
    pub nodes_expanded: u32,
    /// `true` when `nodes` is a partial path to the closest explored node after hitting the cap.
    pub partial: bool,
    /// `true` when search stopped early because `nodes_expanded == max_expanded_nodes`.
    pub cap_reached: bool,
}

fn reconstruct_path(parent: &[u32], start: u32, end: u32) -> Vec<u32> {
    let mut path = Vec::new();
    let mut cur = end;
    let max_len = parent.len().saturating_add(1);
    while path.len() < max_len {
        path.push(cur);
        if cur == start {
            path.reverse();
            return path;
        }
        let next = parent[cur as usize];
        if next == NO_PARENT || next == cur {
            return Vec::new();
        }
        cur = next;
    }
    Vec::new()
}

/// Runs bounded deterministic A* over a dense graph with node indices `0..node_count`.
///
/// - `heuristic(node)` must return a finite non-negative lower bound on remaining cost to `goal`.
/// - `for_each_neighbor(node, |neighbor, step_cost| ...)` invokes the callback with deterministic
///   neighbors and strictly positive finite step costs.
/// - If `expanded_trace` is `Some(buf)`, records each expanded `node_id` in exact expansion order.
pub fn run_astar<H, N>(
    node_count: usize,
    start: u32,
    goal: u32,
    cfg: NavQueryConfig,
    mut heuristic: H,
    mut for_each_neighbor: N,
    mut expanded_trace: Option<&mut Vec<u32>>,
) -> AStarSearchOutcome
where
    H: FnMut(u32) -> f32,
    N: FnMut(u32, &mut dyn FnMut(u32, f32)),
{
    let max_expanded_nodes = cfg.max_expanded_nodes;
    let return_partial_on_cap = cfg.return_partial_on_cap;
    if node_count == 0 || (start as usize) >= node_count || (goal as usize) >= node_count {
        return AStarSearchOutcome::default();
    }

    if start == goal {
        return AStarSearchOutcome {
            nodes: vec![start],
            nodes_expanded: 0,
            partial: false,
            cap_reached: false,
        };
    }

    let mut g_score = vec![f32::INFINITY; node_count];
    let mut parent = vec![NO_PARENT; node_count];
    let mut closed = vec![false; node_count];
    let mut open: BinaryHeap<Reverse<AStarKey>> = BinaryHeap::new();

    let start_h = heuristic(start).max(0.0);
    g_score[start as usize] = 0.0;
    open.push(Reverse(AStarKey::new(start_h, start_h, start)));

    let mut best_node = start;
    let mut best_rank = (float_to_ordered_u32(start_h), start);
    let mut nodes_expanded: u32 = 0;

    while let Some(Reverse(key)) = open.pop() {
        let u_idx = key.node_id as usize;
        if closed[u_idx] {
            continue;
        }

        if nodes_expanded >= max_expanded_nodes {
            let nodes = if return_partial_on_cap {
                reconstruct_path(&parent, start, best_node)
            } else {
                Vec::new()
            };
            let partial = return_partial_on_cap && !nodes.is_empty();
            return AStarSearchOutcome {
                nodes,
                nodes_expanded,
                partial,
                cap_reached: true,
            };
        }

        if key.node_id == goal {
            closed[u_idx] = true;
            nodes_expanded = nodes_expanded.saturating_add(1);
            if let Some(trace) = expanded_trace.as_deref_mut() {
                trace.push(key.node_id);
            }
            return AStarSearchOutcome {
                nodes: reconstruct_path(&parent, start, goal),
                nodes_expanded,
                partial: false,
                cap_reached: false,
            };
        }

        closed[u_idx] = true;
        nodes_expanded = nodes_expanded.saturating_add(1);
        if let Some(trace) = expanded_trace.as_deref_mut() {
            trace.push(key.node_id);
        }

        let u_rank = (key.h_ord, key.node_id);
        if u_rank < best_rank {
            best_rank = u_rank;
            best_node = key.node_id;
        }

        let g_u = g_score[u_idx];
        for_each_neighbor(key.node_id, &mut |v, step_cost| {
            let v_idx = v as usize;
            if v_idx >= node_count || closed[v_idx] || !step_cost.is_finite() || step_cost < 0.0 {
                return;
            }
            let tentative_g = g_u + step_cost;
            if !tentative_g.is_finite() {
                return;
            }
            // Deterministic strict improvement check using ordered IEEE-754 bits.
            let tent_ord = float_to_ordered_u32(tentative_g);
            let prev_ord = float_to_ordered_u32(g_score[v_idx]);
            if tent_ord < prev_ord
                || (tent_ord == prev_ord
                    && parent[v_idx] != NO_PARENT
                    && key.node_id < parent[v_idx])
            {
                g_score[v_idx] = tentative_g;
                parent[v_idx] = key.node_id;
                let h_v = heuristic(v).max(0.0);
                let f_v = tentative_g + h_v;
                if f_v.is_finite() {
                    open.push(Reverse(AStarKey::new(f_v, h_v, v)));
                }
            }
        });
    }

    AStarSearchOutcome {
        nodes: Vec::new(),
        nodes_expanded,
        partial: false,
        cap_reached: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn astar_key_strictly_orders_by_f_then_h_then_node_id() {
        let a = AStarKey::new(5.0, 2.0, 10);
        let b = AStarKey::new(5.0, 2.0, 11);
        let c = AStarKey::new(5.0, 3.0, 1);
        let d = AStarKey::new(6.0, 0.0, 0);
        assert!(a < b);
        assert!(b < c);
        assert!(c < d);

        let neg_zero = AStarKey::new(-0.0, -0.0, 7);
        let pos_zero = AStarKey::new(0.0, 0.0, 7);
        assert_eq!(neg_zero, pos_zero);
    }

    #[test]
    fn astar_tie_breaking_picks_lowest_node_id_deterministically() {
        // Diamond graph: 0 -> {1, 2} -> 3 with identical edge costs and heuristics.
        // Node 1 must always expand before node 2 and win as parent of 3.
        let adj: &[&[(u32, f32)]] = &[
            &[(2, 1.0), (1, 1.0)], // intentionally reversed insertion order
            &[(3, 1.0)],
            &[(3, 1.0)],
            &[],
        ];
        let mut trace = Vec::new();
        let out = run_astar(
            4,
            0,
            3,
            NavQueryConfig {
                max_expanded_nodes: 100,
                return_partial_on_cap: false,
                smooth_path: false,
            },
            |n| if n == 3 { 0.0 } else { 1.0 },
            |u, cb| {
                for &(v, c) in adj[u as usize] {
                    cb(v, c);
                }
            },
            Some(&mut trace),
        );
        assert!(!out.cap_reached);
        assert_eq!(out.nodes, vec![0, 1, 3]);
        assert_eq!(trace, vec![0, 1, 3]);
    }
}
