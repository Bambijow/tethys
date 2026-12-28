//! Cold-path wire-serializable `THRS` v1 resync snapshot encoding, decoding, and pre-mutation
//! validation for [`SimWorld`](crate::SimWorld).
//!
//! Wire snapshots serialize ONLY deterministic simulation-owned state (ECS keyframe, 2D/3D Rapier
//! physics + exact-generation slot metadata, simulation-owned UI tree/router state excluding
//! host [`TextMetricsProvider`](crate::ui::TextMetricsProvider), [`ScriptInputState`], and
//! navigation runtime/query state). Client-local [`InputActionMap`](crate::ui::InputActionMap),
//! uncommitted `staged_input`, and host `TextMetricsProvider` are strictly excluded from the wire
//! format and preserved intact across restores.

use std::collections::BTreeMap;

use bincode::Options;
use serde::ser::SerializeSeq;
use serde::{Deserialize, Serialize, Serializer};
use tethys_core::StateHash;
use tethys_ecs::EntityId;

use crate::components::{PhysicsPlane, WorldProfileConfig};
use crate::error::{SimError, SimResult};
use crate::nav::{AgentNavState, NavQueryConfig, NavRuntimeState};
use crate::physics::backend_2d::{BodySlot2D, ColliderSlot2D, PhysicsBackend2D};
use crate::physics::backend_3d::{BodySlot3D, ColliderSlot3D, PhysicsBackend3D};
use crate::physics::{ColliderSlotMeta, MembershipCacheState, PhysicsWorld};
use crate::ui::layout::UiTreeWireSnapshot;
use crate::ui::{ScriptInputState, UiRouterSnapshot};

/// Magic 4-byte prefix identifying a `tethys-sim` cold-path wire resync snapshot (`"THRS"`).
pub const RESYNC_SNAPSHOT_MAGIC: [u8; 4] = *b"THRS";

/// Wire format version for `THRS` resync snapshots (`1`).
pub const RESYNC_SNAPSHOT_VERSION: u16 = 1;

/// Fixed byte length of the `THRS` v1 little-endian binary header:
/// `4 (magic) + 2 (version) + 2 (flags) + 8 (tick) + 32 (expected_net_state_hash) + 16 (world_profile) + 4 (payload_len) + 32 (payload_checksum) = 100`.
pub(crate) const RESYNC_HEADER_SIZE: usize = 100;

/// Maximum permitted wire resync payload size in bytes (`16 MiB`, matching `tethys-net` limits).
pub(crate) const MAX_RESYNC_PAYLOAD_BYTES: u64 = 16 * 1024 * 1024;

#[inline]
fn bincode_options() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(MAX_RESYNC_PAYLOAD_BYTES)
        .reject_trailing_bytes()
}

/// Decoded fixed 100-byte `THRS` v1 wire header.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ResyncHeaderV1 {
    pub(crate) tick: u64,
    pub(crate) expected_net_state_hash: StateHash,
    pub(crate) world_profile: WorldProfileConfig,
    pub(crate) payload_len: u32,
    pub(crate) payload_checksum: [u8; 32],
}

pub(crate) fn encode_header_v1(header: &ResyncHeaderV1) -> [u8; RESYNC_HEADER_SIZE] {
    let mut profile = header.world_profile;
    profile.canonicalize();

    let mut buf = [0u8; RESYNC_HEADER_SIZE];
    buf[0..4].copy_from_slice(&RESYNC_SNAPSHOT_MAGIC);
    buf[4..6].copy_from_slice(&RESYNC_SNAPSHOT_VERSION.to_le_bytes());
    buf[6..8].copy_from_slice(&0u16.to_le_bytes());
    buf[8..16].copy_from_slice(&header.tick.to_le_bytes());
    buf[16..48].copy_from_slice(header.expected_net_state_hash.as_bytes());
    buf[48] = profile.profile;
    buf[49] = profile.physics_plane;
    buf[50..52].copy_from_slice(&profile._pad);
    buf[52..56].copy_from_slice(&profile.gravity[0].to_bits().to_le_bytes());
    buf[56..60].copy_from_slice(&profile.gravity[1].to_bits().to_le_bytes());
    buf[60..64].copy_from_slice(&profile.gravity[2].to_bits().to_le_bytes());
    buf[64..68].copy_from_slice(&header.payload_len.to_le_bytes());
    buf[68..100].copy_from_slice(&header.payload_checksum);
    buf
}

pub(crate) fn decode_header_v1(bytes: &[u8]) -> SimResult<(ResyncHeaderV1, &[u8])> {
    if bytes.len() < RESYNC_HEADER_SIZE {
        return Err(SimError::Serialization {
            reason: "resync snapshot truncated before THRS header end",
        });
    }
    if bytes[0..4] != RESYNC_SNAPSHOT_MAGIC {
        return Err(SimError::Serialization {
            reason: "resync snapshot has invalid THRS magic bytes",
        });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != RESYNC_SNAPSHOT_VERSION {
        return Err(SimError::Serialization {
            reason: "unsupported THRS resync snapshot version",
        });
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if flags != 0 {
        return Err(SimError::Serialization {
            reason: "resync snapshot contains unknown THRS header flags",
        });
    }
    let tick = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let mut hash_bytes = [0u8; 32];
    hash_bytes.copy_from_slice(&bytes[16..48]);

    let profile_pad = [bytes[50], bytes[51]];
    if profile_pad != [0, 0] {
        return Err(SimError::Serialization {
            reason: "resync snapshot WorldProfileConfig padding bytes must be zero",
        });
    }
    let mut world_profile = WorldProfileConfig {
        profile: bytes[48],
        physics_plane: bytes[49],
        _pad: profile_pad,
        gravity: [
            f32::from_bits(u32::from_le_bytes([
                bytes[52], bytes[53], bytes[54], bytes[55],
            ])),
            f32::from_bits(u32::from_le_bytes([
                bytes[56], bytes[57], bytes[58], bytes[59],
            ])),
            f32::from_bits(u32::from_le_bytes([
                bytes[60], bytes[61], bytes[62], bytes[63],
            ])),
        ],
    };
    world_profile.validate()?;
    world_profile.canonicalize();

    let payload_len = u32::from_le_bytes([bytes[64], bytes[65], bytes[66], bytes[67]]);
    if u64::from(payload_len) > MAX_RESYNC_PAYLOAD_BYTES {
        return Err(SimError::Serialization {
            reason: "resync snapshot payload exceeds maximum permitted size",
        });
    }
    let mut payload_checksum = [0u8; 32];
    payload_checksum.copy_from_slice(&bytes[68..100]);
    let payload = &bytes[RESYNC_HEADER_SIZE..];
    if payload.len() != payload_len as usize {
        return Err(SimError::Serialization {
            reason: "resync snapshot payload length does not match THRS header",
        });
    }
    if blake3::hash(payload).as_bytes() != &payload_checksum {
        return Err(SimError::Serialization {
            reason: "resync snapshot payload checksum mismatch",
        });
    }

    Ok((
        ResyncHeaderV1 {
            tick,
            expected_net_state_hash: StateHash::from_bytes(hash_bytes),
            world_profile,
            payload_len,
            payload_checksum,
        },
        payload,
    ))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WireEntityId {
    index: u32,
    generation: u32,
}

impl From<EntityId> for WireEntityId {
    #[inline]
    fn from(id: EntityId) -> Self {
        Self {
            index: id.index,
            generation: id.generation,
        }
    }
}

impl From<WireEntityId> for EntityId {
    #[inline]
    fn from(w: WireEntityId) -> Self {
        Self {
            index: w.index,
            generation: w.generation,
        }
    }
}

struct WireEntitySlice<'a>(&'a [EntityId]);

impl Serialize for WireEntitySlice<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for &e in self.0 {
            seq.serialize_element(&WireEntityId::from(e))?;
        }
        seq.end()
    }
}

struct WireNavAgentsRef<'a>(&'a BTreeMap<EntityId, AgentNavState>);

impl Serialize for WireNavAgentsRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for (&entity, state) in self.0 {
            seq.serialize_element(&(WireEntityId::from(entity), state))?;
        }
        seq.end()
    }
}

#[derive(Serialize)]
struct PhysicsWire2DRef<'a> {
    plane: u8,
    static_topology_hash: [u8; 32],
    rigid_bodies: &'a rapier2d::dynamics::RigidBodySet,
    colliders: &'a rapier2d::geometry::ColliderSet,
    impulse_joints: &'a rapier2d::dynamics::ImpulseJointSet,
    multibody_joints: &'a rapier2d::dynamics::MultibodyJointSet,
    islands: &'a rapier2d::dynamics::IslandManager,
    broad_phase: &'a rapier2d::geometry::DefaultBroadPhase,
    narrow_phase: &'a rapier2d::geometry::NarrowPhase,
    query_pipeline: &'a rapier2d::pipeline::QueryPipeline,
    ccd_solver: &'a rapier2d::dynamics::CCDSolver,
    body_slots: &'a [Option<BodySlot2D>],
    collider_slots: &'a [Option<ColliderSlot2D>],
    collider_meta_by_slot: &'a [ColliderSlotMeta],
    tracked_entities: WireEntitySlice<'a>,
    active_entities: WireEntitySlice<'a>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct PhysicsWire2DOwned {
    plane: u8,
    static_topology_hash: [u8; 32],
    rigid_bodies: rapier2d::dynamics::RigidBodySet,
    colliders: rapier2d::geometry::ColliderSet,
    impulse_joints: rapier2d::dynamics::ImpulseJointSet,
    multibody_joints: rapier2d::dynamics::MultibodyJointSet,
    islands: rapier2d::dynamics::IslandManager,
    broad_phase: rapier2d::geometry::DefaultBroadPhase,
    narrow_phase: rapier2d::geometry::NarrowPhase,
    query_pipeline: rapier2d::pipeline::QueryPipeline,
    ccd_solver: rapier2d::dynamics::CCDSolver,
    body_slots: Vec<Option<BodySlot2D>>,
    collider_slots: Vec<Option<ColliderSlot2D>>,
    collider_meta_by_slot: Vec<ColliderSlotMeta>,
    tracked_entities: Vec<WireEntityId>,
    active_entities: Vec<WireEntityId>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
}

#[derive(Serialize)]
struct PhysicsWire3DRef<'a> {
    static_topology_hash: [u8; 32],
    rigid_bodies: &'a rapier3d::dynamics::RigidBodySet,
    colliders: &'a rapier3d::geometry::ColliderSet,
    impulse_joints: &'a rapier3d::dynamics::ImpulseJointSet,
    multibody_joints: &'a rapier3d::dynamics::MultibodyJointSet,
    islands: &'a rapier3d::dynamics::IslandManager,
    broad_phase: &'a rapier3d::geometry::DefaultBroadPhase,
    narrow_phase: &'a rapier3d::geometry::NarrowPhase,
    query_pipeline: &'a rapier3d::pipeline::QueryPipeline,
    ccd_solver: &'a rapier3d::dynamics::CCDSolver,
    body_slots: &'a [Option<BodySlot3D>],
    collider_slots: &'a [Option<ColliderSlot3D>],
    collider_meta_by_slot: &'a [ColliderSlotMeta],
    tracked_entities: WireEntitySlice<'a>,
    active_entities: WireEntitySlice<'a>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct PhysicsWire3DOwned {
    static_topology_hash: [u8; 32],
    rigid_bodies: rapier3d::dynamics::RigidBodySet,
    colliders: rapier3d::geometry::ColliderSet,
    impulse_joints: rapier3d::dynamics::ImpulseJointSet,
    multibody_joints: rapier3d::dynamics::MultibodyJointSet,
    islands: rapier3d::dynamics::IslandManager,
    broad_phase: rapier3d::geometry::DefaultBroadPhase,
    narrow_phase: rapier3d::geometry::NarrowPhase,
    query_pipeline: rapier3d::pipeline::QueryPipeline,
    ccd_solver: rapier3d::dynamics::CCDSolver,
    body_slots: Vec<Option<BodySlot3D>>,
    collider_slots: Vec<Option<ColliderSlot3D>>,
    collider_meta_by_slot: Vec<ColliderSlotMeta>,
    tracked_entities: Vec<WireEntityId>,
    active_entities: Vec<WireEntityId>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
}

#[derive(Serialize)]
enum PhysicsWireRef<'a> {
    Dim2(PhysicsWire2DRef<'a>),
    Dim3(PhysicsWire3DRef<'a>),
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) enum PhysicsWireOwned {
    Dim2(PhysicsWire2DOwned),
    Dim3(PhysicsWire3DOwned),
}

#[derive(Serialize)]
struct ResyncPayloadRef<'a> {
    ecs_keyframe: &'a [u8],
    physics: PhysicsWireRef<'a>,
    ui_tree: UiTreeWireSnapshot,
    ui_router: UiRouterSnapshot,
    script_input: &'a ScriptInputState,
    anim_library_hash: Option<[u8; 32]>,
    nav_topology_hash: Option<[u8; 32]>,
    nav_query_config: NavQueryConfig,
    nav_runtime: WireNavAgentsRef<'a>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct ResyncPayloadOwned {
    pub(crate) ecs_keyframe: Vec<u8>,
    pub(crate) physics: PhysicsWireOwned,
    pub(crate) ui_tree: UiTreeWireSnapshot,
    pub(crate) ui_router: UiRouterSnapshot,
    pub(crate) script_input: ScriptInputState,
    pub(crate) anim_library_hash: Option<[u8; 32]>,
    pub(crate) nav_topology_hash: Option<[u8; 32]>,
    pub(crate) nav_query_config: NavQueryConfig,
    nav_runtime: Vec<(WireEntityId, AgentNavState)>,
}

/// Prepared, validated, owned 2D physics state ready for O(1) swap into [`PhysicsBackend2D`].
pub(crate) struct PreparedPhysics2D {
    rigid_bodies: rapier2d::dynamics::RigidBodySet,
    colliders: rapier2d::geometry::ColliderSet,
    impulse_joints: rapier2d::dynamics::ImpulseJointSet,
    multibody_joints: rapier2d::dynamics::MultibodyJointSet,
    islands: rapier2d::dynamics::IslandManager,
    broad_phase: rapier2d::geometry::DefaultBroadPhase,
    narrow_phase: rapier2d::geometry::NarrowPhase,
    query_pipeline: rapier2d::pipeline::QueryPipeline,
    ccd_solver: rapier2d::dynamics::CCDSolver,
    body_slots: Vec<Option<BodySlot2D>>,
    collider_slots: Vec<Option<ColliderSlot2D>>,
    collider_meta_by_slot: Vec<ColliderSlotMeta>,
    tracked_entities: Vec<EntityId>,
    active_entities: Vec<EntityId>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
}

/// Prepared, validated, owned 3D physics state ready for O(1) swap into [`PhysicsBackend3D`].
pub(crate) struct PreparedPhysics3D {
    rigid_bodies: rapier3d::dynamics::RigidBodySet,
    colliders: rapier3d::geometry::ColliderSet,
    impulse_joints: rapier3d::dynamics::ImpulseJointSet,
    multibody_joints: rapier3d::dynamics::MultibodyJointSet,
    islands: rapier3d::dynamics::IslandManager,
    broad_phase: rapier3d::geometry::DefaultBroadPhase,
    narrow_phase: rapier3d::geometry::NarrowPhase,
    query_pipeline: rapier3d::pipeline::QueryPipeline,
    ccd_solver: rapier3d::dynamics::CCDSolver,
    body_slots: Vec<Option<BodySlot3D>>,
    collider_slots: Vec<Option<ColliderSlot3D>>,
    collider_meta_by_slot: Vec<ColliderSlotMeta>,
    tracked_entities: Vec<EntityId>,
    active_entities: Vec<EntityId>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
}

/// Prepared, validated physics state ready for atomic O(1) swap with [`PhysicsWorld`].
pub(crate) enum PreparedPhysics {
    Dim2(Box<PreparedPhysics2D>),
    Dim3(Box<PreparedPhysics3D>),
}

impl PreparedPhysics {
    /// Atomically swaps all deterministic physics fields with `target` in O(1) time.
    ///
    /// Calling `swap_with` a second time cleanly restores `target` to its exact previous state.
    pub(crate) fn swap_with(&mut self, target: &mut PhysicsWorld) {
        match (self, target) {
            (Self::Dim2(prep), PhysicsWorld::Physics2D(backend)) => {
                core::mem::swap(&mut prep.rigid_bodies, &mut backend.rigid_bodies);
                core::mem::swap(&mut prep.colliders, &mut backend.colliders);
                core::mem::swap(&mut prep.impulse_joints, &mut backend.impulse_joints);
                core::mem::swap(&mut prep.multibody_joints, &mut backend.multibody_joints);
                core::mem::swap(&mut prep.islands, &mut backend.islands);
                core::mem::swap(&mut prep.broad_phase, &mut backend.broad_phase);
                core::mem::swap(&mut prep.narrow_phase, &mut backend.narrow_phase);
                core::mem::swap(&mut prep.query_pipeline, &mut backend.query_pipeline);
                core::mem::swap(&mut prep.ccd_solver, &mut backend.ccd_solver);
                core::mem::swap(&mut prep.body_slots, &mut backend.body_slots);
                core::mem::swap(&mut prep.collider_slots, &mut backend.collider_slots);
                core::mem::swap(
                    &mut prep.collider_meta_by_slot,
                    &mut backend.collider_meta_by_slot,
                );
                core::mem::swap(&mut prep.tracked_entities, &mut backend.tracked_entities);
                core::mem::swap(&mut prep.active_entities, &mut backend.active_entities);
                core::mem::swap(
                    &mut prep.max_collider_arena_index,
                    &mut backend.max_collider_arena_index,
                );
                core::mem::swap(&mut prep.membership_cache, &mut backend.membership_cache);
            }
            (Self::Dim3(prep), PhysicsWorld::Physics3D(backend)) => {
                core::mem::swap(&mut prep.rigid_bodies, &mut backend.rigid_bodies);
                core::mem::swap(&mut prep.colliders, &mut backend.colliders);
                core::mem::swap(&mut prep.impulse_joints, &mut backend.impulse_joints);
                core::mem::swap(&mut prep.multibody_joints, &mut backend.multibody_joints);
                core::mem::swap(&mut prep.islands, &mut backend.islands);
                core::mem::swap(&mut prep.broad_phase, &mut backend.broad_phase);
                core::mem::swap(&mut prep.narrow_phase, &mut backend.narrow_phase);
                core::mem::swap(&mut prep.query_pipeline, &mut backend.query_pipeline);
                core::mem::swap(&mut prep.ccd_solver, &mut backend.ccd_solver);
                core::mem::swap(&mut prep.body_slots, &mut backend.body_slots);
                core::mem::swap(&mut prep.collider_slots, &mut backend.collider_slots);
                core::mem::swap(
                    &mut prep.collider_meta_by_slot,
                    &mut backend.collider_meta_by_slot,
                );
                core::mem::swap(&mut prep.tracked_entities, &mut backend.tracked_entities);
                core::mem::swap(&mut prep.active_entities, &mut backend.active_entities);
                core::mem::swap(
                    &mut prep.max_collider_arena_index,
                    &mut backend.max_collider_arena_index,
                );
                core::mem::swap(&mut prep.membership_cache, &mut backend.membership_cache);
            }
            _ => unreachable!("PreparedPhysics dimensionality pre-validated against PhysicsWorld"),
        }
    }
}

fn build_physics_ref(physics: &PhysicsWorld) -> PhysicsWireRef<'_> {
    match physics {
        PhysicsWorld::Physics2D(b) => PhysicsWireRef::Dim2(PhysicsWire2DRef {
            plane: b.plane() as u8,
            static_topology_hash: *b.static_topology_hash().as_bytes(),
            rigid_bodies: &b.rigid_bodies,
            colliders: &b.colliders,
            impulse_joints: &b.impulse_joints,
            multibody_joints: &b.multibody_joints,
            islands: &b.islands,
            broad_phase: &b.broad_phase,
            narrow_phase: &b.narrow_phase,
            query_pipeline: &b.query_pipeline,
            ccd_solver: &b.ccd_solver,
            body_slots: &b.body_slots,
            collider_slots: &b.collider_slots,
            collider_meta_by_slot: &b.collider_meta_by_slot,
            tracked_entities: WireEntitySlice(&b.tracked_entities),
            active_entities: WireEntitySlice(&b.active_entities),
            max_collider_arena_index: b.max_collider_arena_index,
            membership_cache: b.membership_cache,
        }),
        PhysicsWorld::Physics3D(b) => PhysicsWireRef::Dim3(PhysicsWire3DRef {
            static_topology_hash: *b.static_topology_hash().as_bytes(),
            rigid_bodies: &b.rigid_bodies,
            colliders: &b.colliders,
            impulse_joints: &b.impulse_joints,
            multibody_joints: &b.multibody_joints,
            islands: &b.islands,
            broad_phase: &b.broad_phase,
            narrow_phase: &b.narrow_phase,
            query_pipeline: &b.query_pipeline,
            ccd_solver: &b.ccd_solver,
            body_slots: &b.body_slots,
            collider_slots: &b.collider_slots,
            collider_meta_by_slot: &b.collider_meta_by_slot,
            tracked_entities: WireEntitySlice(&b.tracked_entities),
            active_entities: WireEntitySlice(&b.active_entities),
            max_collider_arena_index: b.max_collider_arena_index,
            membership_cache: b.membership_cache,
        }),
    }
}

pub(crate) fn validate_and_prepare_physics(
    wire: PhysicsWireOwned,
    target: &PhysicsWorld,
) -> SimResult<PreparedPhysics> {
    match (wire, target) {
        (PhysicsWireOwned::Dim2(w), PhysicsWorld::Physics2D(backend)) => {
            validate_and_prepare_physics_2d(w, backend)
        }
        (PhysicsWireOwned::Dim3(w), PhysicsWorld::Physics3D(backend)) => {
            validate_and_prepare_physics_3d(w, backend)
        }
        _ => Err(SimError::InvalidPhysicsConfig {
            reason: "resync snapshot physics dimensionality does not match target SimWorld",
        }),
    }
}

fn validate_and_prepare_physics_2d(
    w: PhysicsWire2DOwned,
    backend: &PhysicsBackend2D,
) -> SimResult<PreparedPhysics> {
    let plane = PhysicsPlane::from_u8(w.plane)?;
    if plane != backend.plane() {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "resync snapshot 2D physics plane does not match target SimWorld",
        });
    }
    if w.static_topology_hash != *backend.static_topology_hash().as_bytes() {
        return Err(SimError::StaticTopologyMismatch);
    }
    for &sh in backend.static_handles() {
        if !w.colliders.contains(sh) {
            return Err(SimError::Serialization {
                reason: "resync 2D physics snapshot missing required static collider handle",
            });
        }
    }
    for slot in w.body_slots.iter().flatten() {
        if !w.rigid_bodies.contains(slot.handle) {
            return Err(SimError::Serialization {
                reason: "resync 2D body_slot references missing RigidBodyHandle",
            });
        }
    }
    for slot in w.collider_slots.iter().flatten() {
        if !w.colliders.contains(slot.handle) {
            return Err(SimError::Serialization {
                reason: "resync 2D collider_slot references missing ColliderHandle",
            });
        }
        if let Some(bh) = slot.attached_body
            && !w.rigid_bodies.contains(bh)
        {
            return Err(SimError::Serialization {
                reason: "resync 2D collider_slot references missing attached RigidBodyHandle",
            });
        }
    }

    let max_idx_out_of_bounds = if w.collider_meta_by_slot.is_empty() {
        w.max_collider_arena_index != 0
    } else {
        (w.max_collider_arena_index as usize) >= w.collider_meta_by_slot.len()
    };
    if max_idx_out_of_bounds {
        return Err(SimError::Serialization {
            reason: "resync 2D physics snapshot max_collider_arena_index exceeds collider_meta_by_slot bounds",
        });
    }

    let tracked_entities: Vec<EntityId> = w.tracked_entities.into_iter().map(Into::into).collect();
    if tracked_entities.iter().any(|e| !e.is_valid()) {
        return Err(SimError::Serialization {
            reason: "resync 2D physics snapshot tracked_entities contains invalid EntityId",
        });
    }
    let active_entities: Vec<EntityId> = w.active_entities.into_iter().map(Into::into).collect();
    if active_entities.iter().any(|e| !e.is_valid()) {
        return Err(SimError::Serialization {
            reason: "resync 2D physics snapshot active_entities contains invalid EntityId",
        });
    }

    Ok(PreparedPhysics::Dim2(Box::new(PreparedPhysics2D {
        rigid_bodies: w.rigid_bodies,
        colliders: w.colliders,
        impulse_joints: w.impulse_joints,
        multibody_joints: w.multibody_joints,
        islands: w.islands,
        broad_phase: w.broad_phase,
        narrow_phase: w.narrow_phase,
        query_pipeline: w.query_pipeline,
        ccd_solver: w.ccd_solver,
        body_slots: w.body_slots,
        collider_slots: w.collider_slots,
        collider_meta_by_slot: w.collider_meta_by_slot,
        tracked_entities,
        active_entities,
        max_collider_arena_index: w.max_collider_arena_index,
        membership_cache: w.membership_cache,
    })))
}

fn validate_and_prepare_physics_3d(
    w: PhysicsWire3DOwned,
    backend: &PhysicsBackend3D,
) -> SimResult<PreparedPhysics> {
    if w.static_topology_hash != *backend.static_topology_hash().as_bytes() {
        return Err(SimError::StaticTopologyMismatch);
    }
    for &sh in backend.static_handles() {
        if !w.colliders.contains(sh) {
            return Err(SimError::Serialization {
                reason: "resync 3D physics snapshot missing required static collider handle",
            });
        }
    }
    for slot in w.body_slots.iter().flatten() {
        if !w.rigid_bodies.contains(slot.handle) {
            return Err(SimError::Serialization {
                reason: "resync 3D body_slot references missing RigidBodyHandle",
            });
        }
    }
    for slot in w.collider_slots.iter().flatten() {
        if !w.colliders.contains(slot.handle) {
            return Err(SimError::Serialization {
                reason: "resync 3D collider_slot references missing ColliderHandle",
            });
        }
        if let Some(bh) = slot.attached_body
            && !w.rigid_bodies.contains(bh)
        {
            return Err(SimError::Serialization {
                reason: "resync 3D collider_slot references missing attached RigidBodyHandle",
            });
        }
    }

    let max_idx_out_of_bounds = if w.collider_meta_by_slot.is_empty() {
        w.max_collider_arena_index != 0
    } else {
        (w.max_collider_arena_index as usize) >= w.collider_meta_by_slot.len()
    };
    if max_idx_out_of_bounds {
        return Err(SimError::Serialization {
            reason: "resync 3D physics snapshot max_collider_arena_index exceeds collider_meta_by_slot bounds",
        });
    }

    let tracked_entities: Vec<EntityId> = w.tracked_entities.into_iter().map(Into::into).collect();
    if tracked_entities.iter().any(|e| !e.is_valid()) {
        return Err(SimError::Serialization {
            reason: "resync 3D physics snapshot tracked_entities contains invalid EntityId",
        });
    }
    let active_entities: Vec<EntityId> = w.active_entities.into_iter().map(Into::into).collect();
    if active_entities.iter().any(|e| !e.is_valid()) {
        return Err(SimError::Serialization {
            reason: "resync 3D physics snapshot active_entities contains invalid EntityId",
        });
    }

    Ok(PreparedPhysics::Dim3(Box::new(PreparedPhysics3D {
        rigid_bodies: w.rigid_bodies,
        colliders: w.colliders,
        impulse_joints: w.impulse_joints,
        multibody_joints: w.multibody_joints,
        islands: w.islands,
        broad_phase: w.broad_phase,
        narrow_phase: w.narrow_phase,
        query_pipeline: w.query_pipeline,
        ccd_solver: w.ccd_solver,
        body_slots: w.body_slots,
        collider_slots: w.collider_slots,
        collider_meta_by_slot: w.collider_meta_by_slot,
        tracked_entities,
        active_entities,
        max_collider_arena_index: w.max_collider_arena_index,
        membership_cache: w.membership_cache,
    })))
}

pub(crate) fn validate_and_build_nav_runtime(
    entries: Vec<(WireEntityId, AgentNavState)>,
) -> SimResult<NavRuntimeState> {
    let mut agents = BTreeMap::new();
    for (wire_entity, mut state) in entries {
        let entity = EntityId::from(wire_entity);
        if !entity.is_valid() {
            return Err(SimError::Serialization {
                reason: "resync NavRuntimeState contains invalid EntityId",
            });
        }
        state.validate_and_canonicalize()?;
        if agents.insert(entity, state).is_some() {
            return Err(SimError::Serialization {
                reason: "resync NavRuntimeState contains duplicate EntityId",
            });
        }
    }
    Ok(NavRuntimeState::from_agents(agents))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_resync_snapshot_into(
    tick: u64,
    expected_net_state_hash: StateHash,
    world_profile: WorldProfileConfig,
    ecs_keyframe: &[u8],
    physics: &PhysicsWorld,
    ui_tree: UiTreeWireSnapshot,
    ui_router: UiRouterSnapshot,
    script_input: &ScriptInputState,
    anim_library_hash: Option<[u8; 32]>,
    nav_topology_hash: Option<[u8; 32]>,
    nav_query_config: NavQueryConfig,
    nav_runtime: &NavRuntimeState,
    out: &mut Vec<u8>,
) -> SimResult<()> {
    out.clear();

    let placeholder_header = encode_header_v1(&ResyncHeaderV1 {
        tick,
        expected_net_state_hash,
        world_profile,
        payload_len: 0,
        payload_checksum: [0u8; 32],
    });
    out.extend_from_slice(&placeholder_header);

    let payload = ResyncPayloadRef {
        ecs_keyframe,
        physics: build_physics_ref(physics),
        ui_tree,
        ui_router,
        script_input,
        anim_library_hash,
        nav_topology_hash,
        nav_query_config,
        nav_runtime: WireNavAgentsRef(nav_runtime.agents()),
    };

    if bincode_options()
        .serialize_into(&mut *out, &payload)
        .is_err()
    {
        out.clear();
        return Err(SimError::Serialization {
            reason: "failed to encode THRS resync snapshot payload",
        });
    }

    let payload_len = out.len().saturating_sub(RESYNC_HEADER_SIZE);
    if (payload_len as u64) > MAX_RESYNC_PAYLOAD_BYTES {
        out.clear();
        return Err(SimError::Serialization {
            reason: "encoded THRS resync snapshot exceeds 16 MiB limit",
        });
    }
    let payload_len_u32 = u32::try_from(payload_len).map_err(|_| {
        out.clear();
        SimError::Serialization {
            reason: "encoded THRS resync snapshot payload length overflowed u32",
        }
    })?;
    let payload_checksum = *blake3::hash(&out[RESYNC_HEADER_SIZE..]).as_bytes();
    out[64..68].copy_from_slice(&payload_len_u32.to_le_bytes());
    out[68..100].copy_from_slice(&payload_checksum);

    Ok(())
}

pub(crate) fn decode_resync_payload(payload: &[u8]) -> SimResult<ResyncPayloadOwned> {
    bincode_options()
        .deserialize::<ResyncPayloadOwned>(payload)
        .map_err(|_| SimError::Serialization {
            reason: "failed to decode THRS resync snapshot payload",
        })
}

impl ResyncPayloadOwned {
    pub(crate) fn take_nav_runtime(&mut self) -> Vec<(WireEntityId, AgentNavState)> {
        core::mem::take(&mut self.nav_runtime)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{Collider, RigidBody, Transform3D};
    use crate::physics::{StaticColliderSet2D, StaticColliderSet3D};
    use crate::sim_world::SimWorld;
    use tethys_core::math::{Vec2, Vec3};

    fn forge_snapshot_payload(
        valid_wire: &[u8],
        mutate: impl FnOnce(&mut ResyncPayloadOwned),
    ) -> Vec<u8> {
        let (mut header, payload_bytes) = decode_header_v1(valid_wire).unwrap();
        let mut payload = decode_resync_payload(payload_bytes).unwrap();
        mutate(&mut payload);

        let encoded_payload = bincode_options().serialize(&payload).unwrap();
        header.payload_len = u32::try_from(encoded_payload.len()).unwrap();
        header.payload_checksum = *blake3::hash(&encoded_payload).as_bytes();

        let mut forged = Vec::with_capacity(RESYNC_HEADER_SIZE + encoded_payload.len());
        forged.extend_from_slice(&encode_header_v1(&header));
        forged.extend_from_slice(&encoded_payload);
        forged
    }

    #[test]
    fn resync_rejects_forged_max_collider_arena_index_2d() {
        let mut static_b = StaticColliderSet2D::builder();
        static_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(10.0, 0.5));
        let static_set = static_b.build_arc().unwrap();

        let mut source = SimWorld::builder()
            .seed(11)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(static_set.clone())
            .build()
            .unwrap();
        let e = source.world_mut().spawn();
        source
            .world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        source.world_mut().insert(e, RigidBody::dynamic()).unwrap();
        source.world_mut().insert(e, Collider::ball(0.5)).unwrap();
        source.step_n(2).unwrap();

        let valid_wire = source.capture_resync_snapshot().unwrap();

        let mut target = SimWorld::builder()
            .seed(11)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(static_set)
            .build()
            .unwrap();
        target.step_n(1).unwrap();
        let orig_state_hash = target.state_hash();
        let orig_net_hash = target.net_state_hash();

        for forged_idx in [u32::MAX, 1024] {
            let forged = forge_snapshot_payload(&valid_wire, |p| match &mut p.physics {
                PhysicsWireOwned::Dim2(w) => w.max_collider_arena_index = forged_idx,
                PhysicsWireOwned::Dim3(_) => unreachable!(),
            });
            let err = target.restore_resync_snapshot(&forged).unwrap_err();
            assert!(
                matches!(err, SimError::Serialization { .. }),
                "expected SimError::Serialization for forged 2D max_collider_arena_index={forged_idx}, got {err:?}"
            );
            assert_eq!(target.state_hash(), orig_state_hash);
            assert_eq!(target.net_state_hash(), orig_net_hash);
        }
    }

    #[test]
    fn resync_rejects_forged_max_collider_arena_index_3d() {
        let mut static_b = StaticColliderSet3D::builder();
        static_b.add_cuboid(Vec3::new(0.0, -1.0, 0.0), Vec3::new(10.0, 0.5, 10.0));
        let static_set = static_b.build_arc().unwrap();

        let mut source = SimWorld::builder()
            .seed(22)
            .profile(WorldProfileConfig::full_3d())
            .static_colliders(static_set.clone())
            .build()
            .unwrap();
        let e = source.world_mut().spawn();
        source
            .world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        source.world_mut().insert(e, RigidBody::dynamic()).unwrap();
        source.world_mut().insert(e, Collider::ball(0.5)).unwrap();
        source.step_n(2).unwrap();

        let valid_wire = source.capture_resync_snapshot().unwrap();

        let mut target = SimWorld::builder()
            .seed(22)
            .profile(WorldProfileConfig::full_3d())
            .static_colliders(static_set)
            .build()
            .unwrap();
        target.step_n(1).unwrap();
        let orig_state_hash = target.state_hash();
        let orig_net_hash = target.net_state_hash();

        for forged_idx in [u32::MAX, 1024] {
            let forged = forge_snapshot_payload(&valid_wire, |p| match &mut p.physics {
                PhysicsWireOwned::Dim3(w) => w.max_collider_arena_index = forged_idx,
                PhysicsWireOwned::Dim2(_) => unreachable!(),
            });
            let err = target.restore_resync_snapshot(&forged).unwrap_err();
            assert!(
                matches!(err, SimError::Serialization { .. }),
                "expected SimError::Serialization for forged 3D max_collider_arena_index={forged_idx}, got {err:?}"
            );
            assert_eq!(target.state_hash(), orig_state_hash);
            assert_eq!(target.net_state_hash(), orig_net_hash);
        }
    }

    #[test]
    fn resync_rejects_nonzero_max_collider_arena_index_when_collider_meta_empty() {
        let mut source = SimWorld::builder()
            .seed(33)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .build()
            .unwrap();
        source.step_n(1).unwrap();
        let valid_wire = source.capture_resync_snapshot().unwrap();

        let mut target = SimWorld::builder()
            .seed(33)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .build()
            .unwrap();
        let orig_state_hash = target.state_hash();

        let forged = forge_snapshot_payload(&valid_wire, |p| match &mut p.physics {
            PhysicsWireOwned::Dim2(w) => {
                assert!(w.collider_meta_by_slot.is_empty());
                w.max_collider_arena_index = 1;
            }
            PhysicsWireOwned::Dim3(_) => unreachable!(),
        });
        let err = target.restore_resync_snapshot(&forged).unwrap_err();
        assert!(matches!(err, SimError::Serialization { .. }));
        assert_eq!(target.state_hash(), orig_state_hash);
    }
}
