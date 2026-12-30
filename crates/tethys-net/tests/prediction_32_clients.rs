//! End-to-end 32-client headless 3D prediction, reconciliation, spatial AOI, and zero-divergence
//! Luau gameplay integration tests for `tethys-net`.
//!
//! Both the authoritative server and all 32 predicting clients load and execute the **exact same**
//! `--!strict` stateless Luau gameplay script (`SHARED_PLAYER_MOVEMENT_LUAU`) against identical 3D
//! [`SimWorld`] physics geometry (`StaticColliderSet3D`) and POD `PlayerMoveCmd` schema.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use tethys_core::FixedTick;
use tethys_core::math::Vec3;
use tethys_ecs::{ComponentId, EntityId};
use tethys_net::{
    AuthoritativeSimulation, NetEntityId, NetError, NetResult, NetTransport, NetworkSimConfig,
    NoopPredictionObserver, PeerId, PlayerMoveInput, PredictedClientSimulation, PredictionClient,
    PredictionClientConfig, PredictionServer, PredictionServerConfig, ReplicatedEntityState,
    SimEndpoint, SimNetwork, SpatialAoiGrid,
};
use tethys_script::{ComponentSchemaFile, ScriptPhase, ScriptRuntime, ScriptVmConfig};
use tethys_sim::{
    Collider, RigidBody, RigidBodyFlags, SimWorld, StaticColliderSet3D, StaticColliderSet3DBuilder,
    Transform3D, WorldProfileConfig,
};

const PLAYER_COUNT: usize = 32;
const SIM_TICKS: u64 = 1_800;
// Must exceed full jump airtime (~67 ticks at vy=5.5, g=-9.81) + RTT/loss flush so all players
// land and come to rest before comparing final client-predicted vs server-authoritative positions.
const SETTLE_TICKS: u64 = 90;

const AOI_RADIUS: f32 = 22.0;
const AOI_HYSTERESIS: f32 = 3.0;
const SERVER_TICK_BUDGET_MS: f64 = 10.0;
const MAX_ALLOWED_POSITION_ERROR: f32 = 0.05;

const PLAYER_SPAWN_Y: f32 = 0.5;

const BUTTON_JUMP: u32 = 1 << 0;
const BUTTON_SPRINT: u32 = 1 << 1;

/// POD gameplay component schema shared verbatim between server and all 32 clients.
const PLAYER_MOVE_CMD_SCHEMA_JSON: &str = r#"{
    "schema_version": 1,
    "components": {
        "PlayerMoveCmd": {
            "fields": [
                { "name": "move_x", "type": "f32", "default": 0.0 },
                { "name": "move_z", "type": "f32", "default": 0.0 },
                { "name": "yaw", "type": "f32", "default": 0.0 },
                { "name": "buttons", "type": "u32", "default": 0 }
            ]
        }
    }
}"#;

/// Exact `--!strict` stateless Luau gameplay script executed identically on the authoritative
/// server and every predicting client (zero client-vs-server branching).
const SHARED_PLAYER_MOVEMENT_LUAU: &str = r#"--!strict
local M = {}

local MOVE_SPEED: number = 9.0
local SPRINT_MULTIPLIER: number = 1.4
local JUMP_VELOCITY: number = 5.5
local GRAVITY: number = 9.81
local DT: number = 1.0 / 60.0
local FLOOR_Y: number = 0.5
local ARENA_BOUND: number = 58.5
local BUTTON_JUMP: number = 1
local BUTTON_SPRINT: number = 2

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D", "RigidBody", "PlayerMoveCmd" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local tstride: number = batch.Transform3D.stride
        local px_off: number = batch.Transform3D.offsets.pos_x
        local py_off: number = batch.Transform3D.offsets.pos_y
        local pz_off: number = batch.Transform3D.offsets.pos_z

        local rbuf = batch.RigidBody.buffer
        local rstride: number = batch.RigidBody.stride
        local vx_off: number = batch.RigidBody.offsets.linear_velocity_x
        local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
        local vz_off: number = batch.RigidBody.offsets.linear_velocity_z

        local cbuf = batch.PlayerMoveCmd.buffer
        local cstride: number = batch.PlayerMoveCmd.stride
        local mx_off: number = batch.PlayerMoveCmd.offsets.move_x
        local mz_off: number = batch.PlayerMoveCmd.offsets.move_z
        local btn_off: number = batch.PlayerMoveCmd.offsets.buttons

        for i = 0, batch.count - 1 do
            local tbase: number = i * tstride
            local rbase: number = i * rstride
            local cbase: number = i * cstride

            local pos_x: number = buffer.readf32(tbuf, tbase + px_off)
            local pos_y: number = buffer.readf32(tbuf, tbase + py_off)
            local pos_z: number = buffer.readf32(tbuf, tbase + pz_off)

            local mx: number = buffer.readf32(cbuf, cbase + mx_off)
            local mz: number = buffer.readf32(cbuf, cbase + mz_off)
            local buttons: number = buffer.readu32(cbuf, cbase + btn_off)

            local len_sq: number = mx * mx + mz * mz
            if len_sq > 1.0 then
                local inv_len: number = 1.0 / math.sqrt(len_sq)
                mx = mx * inv_len
                mz = mz * inv_len
            end

            local speed: number = MOVE_SPEED
            if bit32.band(buttons, BUTTON_SPRINT) ~= 0 then
                speed = MOVE_SPEED * SPRINT_MULTIPLIER
            end

            local vx: number = mx * speed
            local vz: number = mz * speed
            if (pos_x >= ARENA_BOUND and vx > 0.0) or (pos_x <= -ARENA_BOUND and vx < 0.0) then
                vx = 0.0
            end
            if (pos_z >= ARENA_BOUND and vz > 0.0) or (pos_z <= -ARENA_BOUND and vz < 0.0) then
                vz = 0.0
            end

            local vy: number = buffer.readf32(rbuf, rbase + vy_off)
            if pos_y <= FLOOR_Y + 0.01 and vy <= 0.0 then
                if bit32.band(buttons, BUTTON_JUMP) ~= 0 then
                    vy = JUMP_VELOCITY
                else
                    vy = 0.0
                end
            else
                vy = vy - GRAVITY * DT
                if pos_y + vy * DT <= FLOOR_Y then
                    vy = (FLOOR_Y - pos_y) / DT
                end
            end

            buffer.writef32(rbuf, rbase + vx_off, vx)
            buffer.writef32(rbuf, rbase + vy_off, vy)
            buffer.writef32(rbuf, rbase + vz_off, vz)
        end
    end)
end

return M
"#;

#[inline]
fn canonical_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn encode_player_move_cmd(input: &PlayerMoveInput) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0..4].copy_from_slice(&canonical_f32(input.move_axis[0]).to_le_bytes());
    bytes[4..8].copy_from_slice(&canonical_f32(input.move_axis[2]).to_le_bytes());
    bytes[8..12].copy_from_slice(&canonical_f32(input.yaw).to_le_bytes());
    bytes[12..16].copy_from_slice(&input.buttons.to_le_bytes());
    bytes
}

fn build_arena_static_colliders() -> Arc<StaticColliderSet3D> {
    let mut builder = StaticColliderSet3DBuilder::new();
    // 120 x 120 floor (top surface at y = 0.0)
    builder.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(62.0, 0.5, 62.0));
    // 4 perimeter boundary walls enclosing x in [-60, 60], z in [-60, 60]
    builder
        .add_cuboid(Vec3::new(0.0, 3.5, -60.5), Vec3::new(62.0, 4.0, 0.5))
        .add_cuboid(Vec3::new(0.0, 3.5, 60.5), Vec3::new(62.0, 4.0, 0.5))
        .add_cuboid(Vec3::new(-60.5, 3.5, 0.0), Vec3::new(0.5, 4.0, 62.0))
        .add_cuboid(Vec3::new(60.5, 3.5, 0.0), Vec3::new(0.5, 4.0, 62.0));
    Arc::new(builder.build().expect("valid 3D arena static collider set"))
}

fn spawn_positions_32() -> Vec<[f32; 3]> {
    let mut positions = Vec::with_capacity(PLAYER_COUNT);
    for idx in 0..PLAYER_COUNT {
        let col = idx % 8;
        let row = idx / 8;
        let x = -49.0 + (col as f32) * 14.0;
        let z = -45.0 + (row as f32) * 30.0;
        positions.push([x, PLAYER_SPAWN_Y, z]);
    }
    positions
}

fn init_sim_and_runtime(
    seed: u64,
    static_set: Arc<StaticColliderSet3D>,
    schema: &ComponentSchemaFile,
) -> (SimWorld, ScriptRuntime, ComponentId) {
    let mut sim = SimWorld::builder()
        .seed(seed)
        .profile(WorldProfileConfig::full_3d())
        .static_colliders(static_set)
        .checkpoint_slots(0)
        .build_unsealed()
        .expect("build unsealed 3D SimWorld");
    schema
        .stage_into_world(sim.world_mut())
        .expect("stage PlayerMoveCmd schema");
    sim.seal().expect("seal 3D SimWorld");

    let cmd_comp_id = sim
        .world()
        .component_registry()
        .id_by_name("PlayerMoveCmd")
        .expect("PlayerMoveCmd registered");

    let mut runtime =
        ScriptRuntime::from_sealed_world(sim.world(), Some(schema), ScriptVmConfig::default())
            .expect("create ScriptRuntime");
    runtime
        .load_script(
            "shared_player_movement.luau",
            ScriptPhase::PrePhysics,
            SHARED_PLAYER_MOVEMENT_LUAU,
        )
        .expect("load shared Luau gameplay script");

    (sim, runtime, cmd_comp_id)
}

fn spawn_player_entity(sim: &mut SimWorld, cmd_comp_id: ComponentId, pos: [f32; 3]) -> EntityId {
    let entity = sim.world_mut().spawn();
    sim.world_mut()
        .insert(entity, Transform3D::from_translation(Vec3::from_array(pos)))
        .expect("insert player Transform3D");
    sim.world_mut()
        .insert(
            entity,
            RigidBody::kinematic_velocity().with_flags(RigidBodyFlags::LOCK_ROTATIONS),
        )
        .expect("insert player RigidBody");
    let default_cmd = encode_player_move_cmd(&PlayerMoveInput::default());
    sim.world_mut()
        .insert_raw(entity, cmd_comp_id, &default_cmd)
        .expect("insert PlayerMoveCmd");
    entity
}

struct PropEntity {
    net_id: NetEntityId,
    ecs_entity: EntityId,
    base_pos: [f32; 3],
    moving: bool,
    phase_idx: usize,
}

struct ServerSim3D {
    sim: SimWorld,
    runtime: ScriptRuntime,
    cmd_comp_id: ComponentId,
    peer_to_entity: BTreeMap<PeerId, (NetEntityId, EntityId)>,
    player_flags: BTreeMap<NetEntityId, u32>,
    props: Vec<PropEntity>,
    active_ticks: u64,
}

impl ServerSim3D {
    fn new(
        seed: u64,
        static_set: Arc<StaticColliderSet3D>,
        schema: &ComponentSchemaFile,
        client_spawns: &[(PeerId, NetEntityId, [f32; 3])],
        active_ticks: u64,
    ) -> Self {
        let (mut sim, runtime, cmd_comp_id) = init_sim_and_runtime(seed, static_set, schema);

        let mut peer_to_entity = BTreeMap::new();
        let mut player_flags = BTreeMap::new();
        for &(peer, net_id, spawn_pos) in client_spawns {
            let ecs_entity = spawn_player_entity(&mut sim, cmd_comp_id, spawn_pos);
            peer_to_entity.insert(peer, (net_id, ecs_entity));
            player_flags.insert(net_id, 0);
        }

        // 2 dynamic physics crates resting on the floor + 2 static landmark props + 4 moving
        // patrol beacons spread across the 120x120 arena.
        let prop_specs: &[([f32; 3], bool, bool)] = &[
            ([-25.0, 0.5, -25.0], false, true),
            ([25.0, 0.5, 25.0], false, true),
            ([25.0, 1.5, -25.0], false, false),
            ([-25.0, 1.5, 25.0], false, false),
            ([-30.0, 1.0, 0.0], true, false),
            ([30.0, 1.0, 0.0], true, false),
            ([0.0, 1.0, -30.0], true, false),
            ([0.0, 1.0, 30.0], true, false),
        ];
        let mut props = Vec::with_capacity(prop_specs.len());
        for (idx, &(base_pos, moving, dynamic_crate)) in prop_specs.iter().enumerate() {
            let ecs_entity = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    ecs_entity,
                    Transform3D::from_translation(Vec3::from_array(base_pos)),
                )
                .expect("insert prop Transform3D");
            if dynamic_crate {
                sim.world_mut()
                    .insert(
                        ecs_entity,
                        RigidBody::dynamic().with_flags(RigidBodyFlags::LOCK_ROTATIONS),
                    )
                    .expect("insert crate RigidBody");
                sim.world_mut()
                    .insert(ecs_entity, Collider::ball(0.5))
                    .expect("insert crate Collider");
            }
            let net_id = NetEntityId::from_parts(1_000 + idx as u32, 1);
            props.push(PropEntity {
                net_id,
                ecs_entity,
                base_pos,
                moving,
                phase_idx: idx,
            });
        }

        Self {
            sim,
            runtime,
            cmd_comp_id,
            peer_to_entity,
            player_flags,
            props,
            active_ticks,
        }
    }

    fn authoritative_player_state(&self, peer: PeerId) -> ReplicatedEntityState {
        let (net_id, ecs_entity) = self.peer_to_entity[&peer];
        let tf = self
            .sim
            .world()
            .get::<Transform3D>(ecs_entity)
            .expect("query Transform3D")
            .expect("player Transform3D exists");
        let rb = self
            .sim
            .world()
            .get::<RigidBody>(ecs_entity)
            .expect("query RigidBody")
            .expect("player RigidBody exists");
        let mut state = ReplicatedEntityState {
            entity_id: net_id,
            owner_peer: peer,
            position: tf.pos,
            rotation: tf.rot,
            velocity: rb.linear_velocity,
            flags: self.player_flags.get(&net_id).copied().unwrap_or(0),
            custom_state: Vec::new(),
        };
        state.canonicalize();
        state
    }
}

impl AuthoritativeSimulation for ServerSim3D {
    type Input = PlayerMoveInput;

    fn apply_client_inputs_and_step(
        &mut self,
        tick: u64,
        inputs: &[(PeerId, Self::Input)],
    ) -> NetResult<()> {
        for &(peer, input) in inputs {
            if let Some(&(net_id, ecs_entity)) = self.peer_to_entity.get(&peer) {
                let bytes = encode_player_move_cmd(&input);
                if let Some(slot) = self
                    .sim
                    .world_mut()
                    .get_raw_mut(ecs_entity, self.cmd_comp_id)
                    .map_err(|err| NetError::Protocol(err.to_string()))?
                {
                    slot.copy_from_slice(&bytes);
                }
                self.player_flags.insert(net_id, input.buttons);
            }
        }

        // Deterministic patrol motion for moving props during active ticks (halts cleanly during settle).
        if tick < self.active_ticks {
            let phase_t = (tick as f32) * (1.0 / 60.0);
            for prop in &self.props {
                if !prop.moving {
                    continue;
                }
                let angle = phase_t * 0.8 + (prop.phase_idx as f32) * 1.1;
                let offset_x = angle.sin() * 6.0;
                let offset_z = angle.cos() * 6.0;
                if let Some(tf) = self
                    .sim
                    .world_mut()
                    .get_mut::<Transform3D>(prop.ecs_entity)
                    .map_err(|err| NetError::Protocol(err.to_string()))?
                {
                    tf.set_position(Vec3::new(
                        prop.base_pos[0] + offset_x,
                        prop.base_pos[1],
                        prop.base_pos[2] + offset_z,
                    ));
                }
            }
        }

        self.runtime
            .step_sim_world(&mut self.sim)
            .map_err(|err| NetError::Protocol(err.to_string()))?;
        Ok(())
    }

    fn collect_replicated_entities(&self, out: &mut Vec<ReplicatedEntityState>) {
        for (&peer, &(net_id, ecs_entity)) in &self.peer_to_entity {
            if let (Ok(Some(tf)), Ok(Some(rb))) = (
                self.sim.world().get::<Transform3D>(ecs_entity),
                self.sim.world().get::<RigidBody>(ecs_entity),
            ) {
                let mut state = ReplicatedEntityState {
                    entity_id: net_id,
                    owner_peer: peer,
                    position: tf.pos,
                    rotation: tf.rot,
                    velocity: rb.linear_velocity,
                    flags: self.player_flags.get(&net_id).copied().unwrap_or(0),
                    custom_state: Vec::new(),
                };
                state.canonicalize();
                out.push(state);
            }
        }
        for prop in &self.props {
            if let Ok(Some(tf)) = self.sim.world().get::<Transform3D>(prop.ecs_entity) {
                let mut state = ReplicatedEntityState {
                    entity_id: prop.net_id,
                    owner_peer: PeerId::NONE,
                    position: tf.pos,
                    rotation: tf.rot,
                    velocity: [0.0, 0.0, 0.0],
                    flags: 0,
                    custom_state: Vec::new(),
                };
                state.canonicalize();
                out.push(state);
            }
        }
    }

    fn client_interest_origin(&self, peer: PeerId) -> Option<[f32; 3]> {
        let (_, ecs_entity) = self.peer_to_entity.get(&peer)?;
        self.sim
            .world()
            .get::<Transform3D>(*ecs_entity)
            .ok()?
            .map(|tf| tf.pos)
    }

    fn client_controlled_entity(&self, peer: PeerId) -> Option<NetEntityId> {
        self.peer_to_entity.get(&peer).map(|&(net_id, _)| net_id)
    }

    fn state_hash(&self) -> [u8; 32] {
        *self.sim.net_state_hash().as_bytes()
    }
}

struct ClientSim3D {
    sim: SimWorld,
    runtime: ScriptRuntime,
    cmd_comp_id: ComponentId,
    peer: PeerId,
    local_net_id: NetEntityId,
    local_ecs_entity: EntityId,
    local_flags: u32,
    remote_entities: BTreeMap<NetEntityId, ReplicatedEntityState>,
}

impl ClientSim3D {
    fn new(
        seed: u64,
        static_set: Arc<StaticColliderSet3D>,
        schema: &ComponentSchemaFile,
        peer: PeerId,
        local_net_id: NetEntityId,
        spawn_pos: [f32; 3],
    ) -> Self {
        let (mut sim, runtime, cmd_comp_id) = init_sim_and_runtime(seed, static_set, schema);
        let local_ecs_entity = spawn_player_entity(&mut sim, cmd_comp_id, spawn_pos);
        Self {
            sim,
            runtime,
            cmd_comp_id,
            peer,
            local_net_id,
            local_ecs_entity,
            local_flags: 0,
            remote_entities: BTreeMap::new(),
        }
    }
}

impl PredictedClientSimulation for ClientSim3D {
    type Input = PlayerMoveInput;

    fn step_predicted(&mut self, _tick: u64, local_input: &Self::Input) -> NetResult<()> {
        let bytes = encode_player_move_cmd(local_input);
        if let Some(slot) = self
            .sim
            .world_mut()
            .get_raw_mut(self.local_ecs_entity, self.cmd_comp_id)
            .map_err(|err| NetError::Protocol(err.to_string()))?
        {
            slot.copy_from_slice(&bytes);
        }
        self.local_flags = local_input.buttons;
        self.runtime
            .step_sim_world(&mut self.sim)
            .map_err(|err| NetError::Protocol(err.to_string()))?;
        Ok(())
    }

    fn local_entity_state(&self) -> Option<ReplicatedEntityState> {
        let tf = self
            .sim
            .world()
            .get::<Transform3D>(self.local_ecs_entity)
            .ok()??;
        let rb = self
            .sim
            .world()
            .get::<RigidBody>(self.local_ecs_entity)
            .ok()??;
        let mut state = ReplicatedEntityState {
            entity_id: self.local_net_id,
            owner_peer: self.peer,
            position: tf.pos,
            rotation: tf.rot,
            velocity: rb.linear_velocity,
            flags: self.local_flags,
            custom_state: Vec::new(),
        };
        state.canonicalize();
        Some(state)
    }

    fn apply_authoritative_local_state(
        &mut self,
        _tick: u64,
        local_entity: &ReplicatedEntityState,
    ) -> NetResult<()> {
        if let Some(tf) = self
            .sim
            .world_mut()
            .get_mut::<Transform3D>(self.local_ecs_entity)
            .map_err(|err| NetError::Protocol(err.to_string()))?
        {
            tf.pos = local_entity.position;
            tf.rot = local_entity.rotation;
            tf.scale = [1.0, 1.0, 1.0];
            tf.canonicalize();
        }
        if let Some(rb) = self
            .sim
            .world_mut()
            .get_mut::<RigidBody>(self.local_ecs_entity)
            .map_err(|err| NetError::Protocol(err.to_string()))?
        {
            rb.set_linear_velocity(Vec3::from_array(local_entity.velocity));
        }
        self.local_flags = local_entity.flags;
        Ok(())
    }

    fn apply_remote_entities(
        &mut self,
        _tick: u64,
        remote_entities: &[ReplicatedEntityState],
        removed_entities: &[NetEntityId],
    ) -> NetResult<()> {
        for id in removed_entities {
            self.remote_entities.remove(id);
        }
        for state in remote_entities {
            self.remote_entities.insert(state.entity_id, state.clone());
        }
        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        *self.sim.net_state_hash().as_bytes()
    }
}

/// Deterministic smooth patrol + jump + sprint inputs for 32 players spread across the 120x120
/// arena so neighbors regularly enter and leave each other's 25-unit AOI radii while staying well
/// within arena bounds.
fn generate_player_input(player_idx: usize, tick: u64, boundary_sweep: bool) -> PlayerMoveInput {
    if tick >= SIM_TICKS {
        return PlayerMoveInput::default();
    }

    let phase = (tick as f32) * (1.0 / 60.0);
    let idx_f = player_idx as f32;

    let (mx, mz) = if boundary_sweep {
        // Opposite-phase long sweeps across the 25m AOI radius so pairs repeatedly enter and exit AOI.
        let dir_sign = if player_idx % 2 == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        let sweep_cycle = ((tick / 180) % 2) as f32;
        let lateral = if sweep_cycle == 0.0 {
            dir_sign
        } else {
            -dir_sign
        };
        let depth = ((phase * 0.55) + idx_f * 0.37).sin() * 0.65;
        (lateral * 0.9, depth)
    } else {
        let period = 120u64 + ((player_idx % 5) as u64) * 30;
        let half = period / 2;
        let seg_x = if (tick % period) < half {
            1.0_f32
        } else {
            -1.0_f32
        };
        let seg_z = if ((tick + (player_idx as u64) * 17) % (period * 2)) < period {
            0.7_f32
        } else {
            -0.7_f32
        };
        let sign = if player_idx % 2 == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        (seg_x * sign * 0.85, seg_z * sign * 0.6)
    };

    let mut buttons = 0u32;
    if (tick + (player_idx as u64) * 13) % 95 == 0 {
        buttons |= BUTTON_JUMP;
    }
    if ((tick / 90) + player_idx as u64) % 4 == 0 {
        buttons |= BUTTON_SPRINT;
    }

    PlayerMoveInput {
        move_axis: [mx, 0.0, mz],
        yaw: (phase * 0.5 + idx_f * 0.2) % core::f32::consts::TAU,
        buttons,
    }
}

struct ClientHarness {
    peer: PeerId,
    net_id: NetEntityId,
    endpoint: SimEndpoint,
    client: PredictionClient<PlayerMoveInput>,
    sim: ClientSim3D,
    min_visible_entities: usize,
    max_visible_entities: usize,
    aoi_entries_observed: u64,
    aoi_exits_observed: u64,
    prev_visible_set: BTreeSet<NetEntityId>,
}

struct SimRunReport {
    avg_server_tick_ms: f64,
    p95_server_tick_ms: f64,
    p99_server_tick_ms: f64,
    max_server_tick_ms: f64,
    max_position_error: f32,
    total_hard_snaps: u64,
    total_reconciliations: u64,
    total_reconciliations_skipped: u64,
    total_aoi_entries: u64,
    total_aoi_exits: u64,
    server_stats: tethys_net::PredictionServerStats,
    network_stats: tethys_net::NetworkSimStats,
}

fn assert_server_tick_budget(report: &SimRunReport) {
    assert!(
        report.avg_server_tick_ms < SERVER_TICK_BUDGET_MS,
        "average server tick {:.3}ms exceeded {SERVER_TICK_BUDGET_MS}ms budget",
        report.avg_server_tick_ms
    );
    #[cfg(debug_assertions)]
    assert!(
        report.p95_server_tick_ms < SERVER_TICK_BUDGET_MS,
        "debug p95 server tick {:.3}ms exceeded {SERVER_TICK_BUDGET_MS}ms budget",
        report.p95_server_tick_ms
    );
    #[cfg(not(debug_assertions))]
    assert!(
        report.p99_server_tick_ms < SERVER_TICK_BUDGET_MS,
        "release p99 server tick {:.3}ms exceeded {SERVER_TICK_BUDGET_MS}ms budget",
        report.p99_server_tick_ms
    );
}

fn run_32_client_prediction_scenario(
    net_cfg: NetworkSimConfig,
    boundary_sweep: bool,
) -> SimRunReport {
    let static_set = build_arena_static_colliders();
    let schema =
        ComponentSchemaFile::from_json_str(PLAYER_MOVE_CMD_SCHEMA_JSON).expect("valid POD schema");
    let spawns = spawn_positions_32();

    let net = SimNetwork::new_shared(net_cfg).expect("valid SimNetwork");
    let mut server_ep = SimNetwork::create_endpoint(&net);
    let server_peer = server_ep.local_peer_id();

    let mut client_spawns = Vec::with_capacity(PLAYER_COUNT);
    let mut client_eps = Vec::with_capacity(PLAYER_COUNT);
    for (idx, &spawn_pos) in spawns.iter().enumerate() {
        let ep = SimNetwork::create_endpoint(&net);
        let peer = ep.local_peer_id();
        let net_id = NetEntityId::from_parts((idx as u32) + 1, 1);
        client_spawns.push((peer, net_id, spawn_pos));
        client_eps.push(ep);
    }

    let mut server_sim = ServerSim3D::new(
        7001,
        Arc::clone(&static_set),
        &schema,
        &client_spawns,
        SIM_TICKS,
    );

    let server_cfg = PredictionServerConfig {
        max_clients: PLAYER_COUNT,
        sim_tick_rate_hz: 60,
        snapshot_rate_hz: 20,
        aoi_radius: AOI_RADIUS,
        aoi_hysteresis: AOI_HYSTERESIS,
        ..PredictionServerConfig::default()
    };
    let mut server =
        PredictionServer::<PlayerMoveInput>::new(server_cfg.clone()).expect("valid server config");

    let mut clients: Vec<ClientHarness> = client_eps
        .into_iter()
        .enumerate()
        .map(|(idx, ep)| {
            let (peer, net_id, spawn_pos) = client_spawns[idx];
            let sim = ClientSim3D::new(
                7001,
                Arc::clone(&static_set),
                &schema,
                peer,
                net_id,
                spawn_pos,
            );
            let client =
                PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer))
                    .expect("valid client config");
            ClientHarness {
                peer,
                net_id,
                endpoint: ep,
                client,
                sim,
                min_visible_entities: usize::MAX,
                max_visible_entities: 0,
                aoi_entries_observed: 0,
                aoi_exits_observed: 0,
                prev_visible_set: BTreeSet::new(),
            }
        })
        .collect();

    // Complete reliable Hello/Welcome handshakes for all 32 clients before ticking gameplay so
    // every one of the 1,800 active ticks runs all 32 clients with active AOI + delta snapshots.
    for _ in 0..120 {
        for c in &mut clients {
            c.client
                .poll_network(&mut c.endpoint)
                .expect("client handshake poll");
        }
        server
            .poll_network(&mut server_ep, &server_sim)
            .expect("server handshake poll");
        if clients.iter().all(|c| c.client.is_handshake_complete()) {
            break;
        }
        net.lock().expect("lock net").advance_tick(FixedTick::HZ_60);
    }
    assert_eq!(server.connected_client_count(), PLAYER_COUNT);
    for c in &clients {
        assert!(
            c.client.is_handshake_complete(),
            "client {} handshake must complete before active run",
            c.peer
        );
        assert_eq!(c.client.assigned_entity(), Some(c.net_id));
    }

    // Mirror exact server SpatialAoiGrid state on snapshot broadcast ticks so we can verify exact
    // zero-ghost AOI set equality for all 32 clients at the end of the run (including hysteresis).
    let mut shadow_aoi_grid = SpatialAoiGrid::new(AOI_RADIUS).expect("shadow AOI grid");
    let mut shadow_visible: BTreeMap<PeerId, BTreeSet<NetEntityId>> =
        clients.iter().map(|c| (c.peer, BTreeSet::new())).collect();
    let mut shadow_entities_buf = Vec::new();
    let mut shadow_indices_buf = Vec::new();

    let mut observer = NoopPredictionObserver;
    let mut total_server_ns: u128 = 0;
    let mut max_server_ns: u128 = 0;
    let mut tick_samples_ns: Vec<u128> = Vec::with_capacity(SIM_TICKS as usize);
    let total_ticks = SIM_TICKS + SETTLE_TICKS;

    for tick in 0..total_ticks {
        // 1. Poll & step all 32 predicting clients with deterministic inputs.
        for (idx, c) in clients.iter_mut().enumerate() {
            let input = generate_player_input(idx, tick, boundary_sweep);
            c.client
                .poll_network(&mut c.endpoint)
                .expect("client poll_network");
            let outcome = c
                .client
                .step(input, &mut c.sim, &mut c.endpoint, &mut observer)
                .expect("client step");

            if outcome.snapshots_applied > 0 {
                let current_ids: BTreeSet<NetEntityId> =
                    c.client.authoritative_entities().keys().copied().collect();
                let count = current_ids.len();
                c.min_visible_entities = c.min_visible_entities.min(count);
                c.max_visible_entities = c.max_visible_entities.max(count);
                if !c.prev_visible_set.is_empty() {
                    c.aoi_entries_observed +=
                        current_ids.difference(&c.prev_visible_set).count() as u64;
                    c.aoi_exits_observed +=
                        c.prev_visible_set.difference(&current_ids).count() as u64;
                }
                c.prev_visible_set = current_ids;
            }
        }

        // 2. Measure authoritative server poll + simulation + AOI + snapshot encoding CPU time
        // strictly in the test harness (never inside deterministic simulation logic).
        #[allow(clippy::disallowed_types)]
        let tick_start = std::time::Instant::now();
        server
            .poll_network(&mut server_ep, &server_sim)
            .expect("server poll_network");
        let server_outcome = server
            .tick(&mut server_sim, &mut server_ep)
            .expect("server tick");
        let elapsed_ns = tick_start.elapsed().as_nanos();

        if tick < SIM_TICKS {
            total_server_ns = total_server_ns.saturating_add(elapsed_ns);
            max_server_ns = max_server_ns.max(elapsed_ns);
            tick_samples_ns.push(elapsed_ns);
        }

        if server_outcome.snapshot_broadcast {
            shadow_entities_buf.clear();
            server_sim.collect_replicated_entities(&mut shadow_entities_buf);
            for ent in &mut shadow_entities_buf {
                ent.canonicalize();
            }
            shadow_aoi_grid.rebuild(&shadow_entities_buf);
            for (&peer, prev_set) in &mut shadow_visible {
                let origin = server_sim
                    .client_interest_origin(peer)
                    .unwrap_or([0.0, 0.0, 0.0]);
                let controlled = server_sim.client_controlled_entity(peer);
                shadow_aoi_grid.query_visible(
                    &shadow_entities_buf,
                    origin,
                    controlled,
                    prev_set,
                    AOI_RADIUS,
                    AOI_HYSTERESIS,
                    &mut shadow_indices_buf,
                );
                prev_set.clear();
                for &idx in &shadow_indices_buf {
                    prev_set.insert(shadow_entities_buf[idx].entity_id);
                }
            }
        }

        // 3. Advance deterministic SimNetwork virtual clock by one 60 Hz fixed tick.
        net.lock().expect("lock net").advance_tick(FixedTick::HZ_60);
    }

    // Verify convergence, zero ghost entities, and zero excessive teleports across all 32 clients.
    let mut final_server_entities = BTreeMap::new();
    shadow_entities_buf.clear();
    server_sim.collect_replicated_entities(&mut shadow_entities_buf);
    for ent in &shadow_entities_buf {
        final_server_entities.insert(ent.entity_id, ent.clone());
    }

    let mut max_position_error = 0.0_f32;
    let mut total_hard_snaps = 0u64;
    let mut total_reconciliations = 0u64;
    let mut total_reconciliations_skipped = 0u64;
    let mut total_aoi_entries = 0u64;
    let mut total_aoi_exits = 0u64;

    for c in &clients {
        let stats = c.client.stats();
        assert!(
            stats.snapshots_received > 0,
            "client {} must receive snapshots",
            c.peer
        );
        assert_eq!(
            stats.dropped_malformed_packets, 0,
            "client {} observed malformed packets",
            c.peer
        );

        total_hard_snaps += stats.hard_snaps;
        total_reconciliations += stats.reconciliations;
        total_reconciliations_skipped += stats.reconciliations_skipped_within_epsilon;
        total_aoi_entries += c.aoi_entries_observed;
        total_aoi_exits += c.aoi_exits_observed;

        // 1. Controlled local entity position convergence against authoritative server state.
        let auth_local = server_sim.authoritative_player_state(c.peer);
        let pred_local = c
            .sim
            .local_entity_state()
            .expect("client local entity exists");
        let pos_err = auth_local.position_distance(&pred_local);
        max_position_error = max_position_error.max(pos_err);
        assert!(
            pos_err <= MAX_ALLOWED_POSITION_ERROR,
            "client {} failed position convergence: err={pos_err:.6}, auth={:?}, pred={:?}",
            c.peer,
            auth_local.position,
            pred_local.position
        );

        // 2. Zero ghost entities: client authoritative set MUST exactly match server's final AOI set.
        let expected_aoi = &shadow_visible[&c.peer];
        let actual_auth_ids: BTreeSet<NetEntityId> =
            c.client.authoritative_entities().keys().copied().collect();
        assert_eq!(
            actual_auth_ids, *expected_aoi,
            "client {} authoritative entity set diverged from server final AOI set (ghost or missing entity)",
            c.peer
        );

        // ClientSim3D remote_entities + local_net_id MUST also match with zero leaked ghosts.
        let mut sim_tracked_ids: BTreeSet<NetEntityId> =
            c.sim.remote_entities.keys().copied().collect();
        sim_tracked_ids.insert(c.net_id);
        assert_eq!(
            sim_tracked_ids, *expected_aoi,
            "client {} ClientSim3D remote entity map leaked ghost entities",
            c.peer
        );

        // Every entity outside this client's final AOI MUST have zero buffered interpolation samples.
        for &server_entity_id in final_server_entities.keys() {
            if !expected_aoi.contains(&server_entity_id) {
                assert_eq!(
                    c.client.remote_interpolation_sample_count(server_entity_id),
                    0,
                    "client {} retained stale remote interpolation buffer for out-of-AOI entity {}",
                    c.peer,
                    server_entity_id
                );
            }
        }
    }

    tick_samples_ns.sort_unstable();
    let avg_server_tick_ms = (total_server_ns as f64) / (SIM_TICKS as f64) / 1_000_000.0;
    let p95_server_tick_ms =
        (tick_samples_ns[(tick_samples_ns.len() * 95) / 100] as f64) / 1_000_000.0;
    let p99_server_tick_ms =
        (tick_samples_ns[(tick_samples_ns.len() * 99) / 100] as f64) / 1_000_000.0;
    let max_server_tick_ms = (max_server_ns as f64) / 1_000_000.0;
    let server_stats = server.stats().clone();
    let network_stats = net.lock().expect("lock net").stats().clone();

    SimRunReport {
        avg_server_tick_ms,
        p95_server_tick_ms,
        p99_server_tick_ms,
        max_server_tick_ms,
        max_position_error,
        total_hard_snaps,
        total_reconciliations,
        total_reconciliations_skipped,
        total_aoi_entries,
        total_aoi_exits,
        server_stats,
        network_stats,
    }
}

#[test]
fn prediction_32_clients_1800_ticks_60ms_rtt() {
    let report = run_32_client_prediction_scenario(
        NetworkSimConfig {
            rtt_ms: 60,
            jitter_ms: 0,
            packet_loss_pct: 0.0,
            seed: 2026_0027,
            ..NetworkSimConfig::default()
        },
        false,
    );

    eprintln!(
        "[prediction_32_clients_1800_ticks_60ms_rtt] avg_tick={:.3}ms p95={:.3}ms p99={:.3}ms max_tick={:.3}ms \
         max_pos_err={:.6} hard_snaps={} reconciliations={} skipped_eps={} \
         snapshots={} full={} delta={} avg_aoi={:.2} raw_bytes={} wire_bytes={} \
         aoi_entries={} aoi_exits={}",
        report.avg_server_tick_ms,
        report.p95_server_tick_ms,
        report.p99_server_tick_ms,
        report.max_server_tick_ms,
        report.max_position_error,
        report.total_hard_snaps,
        report.total_reconciliations,
        report.total_reconciliations_skipped,
        report.server_stats.snapshots_sent,
        report.server_stats.full_snapshots_sent,
        report.server_stats.delta_snapshots_sent,
        report.server_stats.avg_aoi_entities,
        report.server_stats.raw_snapshot_bytes,
        report.server_stats.wire_snapshot_bytes,
        report.total_aoi_entries,
        report.total_aoi_exits,
    );

    assert_server_tick_budget(&report);
    assert_eq!(
        report.total_hard_snaps, 0,
        "expected zero excessive teleports (hard_snaps == 0) across all 32 clients"
    );
    assert!(
        report.max_position_error <= MAX_ALLOWED_POSITION_ERROR,
        "max position error {:.6} exceeded {MAX_ALLOWED_POSITION_ERROR}",
        report.max_position_error
    );
    assert!(
        report.total_reconciliations_skipped > 0,
        "shared Luau gameplay script should achieve exact prediction hits within epsilon"
    );

    // AOI filtering must genuinely cull distant entities across the 120x120 arena.
    assert!(
        report.server_stats.avg_aoi_entities < PLAYER_COUNT as f32,
        "expected avg_aoi_entities < {PLAYER_COUNT}, got {:.2}",
        report.server_stats.avg_aoi_entities
    );
    assert!(
        report.server_stats.delta_snapshots_sent > report.server_stats.full_snapshots_sent,
        "expected steady-state delta snapshots ({}) to far exceed full keyframes ({})",
        report.server_stats.delta_snapshots_sent,
        report.server_stats.full_snapshots_sent
    );

    // Verify AOI + delta snapshots save substantial wire bytes compared to naive full-world
    // uncompressed keyframes (40 entities * ~56 bytes/entity per snapshot).
    let naive_full_world_bytes = report.server_stats.snapshots_sent * (40 * 56);
    assert!(
        report.server_stats.wire_snapshot_bytes < naive_full_world_bytes / 2,
        "expected AOI + delta snapshots ({} wire bytes) to save >50% vs naive full-world snapshots ({} bytes)",
        report.server_stats.wire_snapshot_bytes,
        naive_full_world_bytes
    );
}

#[test]
fn prediction_32_clients_lossy_network_convergence() {
    let report = run_32_client_prediction_scenario(
        NetworkSimConfig {
            rtt_ms: 60,
            jitter_ms: 5,
            packet_loss_pct: 1.5,
            seed: 2026_1505,
            ..NetworkSimConfig::default()
        },
        true,
    );

    eprintln!(
        "[prediction_32_clients_lossy_network_convergence] avg_tick={:.3}ms p95={:.3}ms p99={:.3}ms max_tick={:.3}ms \
         max_pos_err={:.6} hard_snaps={} reconciliations={} skipped_eps={} \
         snapshots={} delta={} avg_aoi={:.2} datagrams_dropped={} \
         aoi_entries={} aoi_exits={}",
        report.avg_server_tick_ms,
        report.p95_server_tick_ms,
        report.p99_server_tick_ms,
        report.max_server_tick_ms,
        report.max_position_error,
        report.total_hard_snaps,
        report.total_reconciliations,
        report.total_reconciliations_skipped,
        report.server_stats.snapshots_sent,
        report.server_stats.delta_snapshots_sent,
        report.server_stats.avg_aoi_entities,
        report.network_stats.datagrams_dropped,
        report.total_aoi_entries,
        report.total_aoi_exits,
    );

    assert!(
        report.network_stats.datagrams_dropped > 0,
        "lossy 1.5% network test must genuinely drop datagrams"
    );
    assert_server_tick_budget(&report);
    assert_eq!(
        report.total_hard_snaps, 0,
        "expected zero excessive teleports (hard_snaps == 0) under 60ms RTT / 1.5% loss / 5ms jitter"
    );
    assert!(
        report.max_position_error <= MAX_ALLOWED_POSITION_ERROR,
        "max position error {:.6} exceeded {MAX_ALLOWED_POSITION_ERROR}",
        report.max_position_error
    );
    assert!(
        report.server_stats.avg_aoi_entities < PLAYER_COUNT as f32,
        "expected avg_aoi_entities < {PLAYER_COUNT}, got {:.2}",
        report.server_stats.avg_aoi_entities
    );
    assert!(
        report.total_aoi_entries > 0 && report.total_aoi_exits > 0,
        "expected players crossing AOI boundaries (entries={}, exits={})",
        report.total_aoi_entries,
        report.total_aoi_exits
    );
    assert!(
        report.server_stats.delta_snapshots_sent > report.server_stats.full_snapshots_sent,
        "expected delta snapshot recovery under 1.5% loss"
    );
}
