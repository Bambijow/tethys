//! Criterion benchmarks measuring authoritative [`PredictionServer`] tick latency
//! (`apply_client_inputs_and_step` with 3D [`SimWorld`] + shared `--!strict` Luau gameplay script,
//! [`SpatialAoiGrid`] rebuild + per-client AOI culling, differential snapshot encoding, and Zstd
//! compression) for **32 clients** and **64 clients**.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use bytes::Bytes;
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use tethys_core::math::Vec3;
use tethys_ecs::{ComponentId, EntityId};
use tethys_net::{
    AuthoritativeSimulation, ChannelId, ClientInputDatagram, NetEntityId, NetError, NetEvent,
    NetResult, NetTransport, PeerId, PlayerMoveInput, PredictionControlMessage, PredictionServer,
    PredictionServerConfig, PredictionWireScratch, ReplicatedEntityState, SnapshotCodecMask,
    decode_snapshot_resync_chunk, encode_client_input_datagram_into,
    encode_prediction_control_into,
};
use tethys_script::{ComponentSchemaFile, ScriptPhase, ScriptRuntime, ScriptVmConfig};
use tethys_sim::{
    Collider, RigidBody, RigidBodyFlags, SimWorld, StaticColliderSet3D, StaticColliderSet3DBuilder,
    Transform3D, WorldProfileConfig,
};

const PLAYER_COLLISION_GROUP: u32 = 1 << 1;
const WORLD_COLLISION_MASK: u32 = 1 << 0;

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

const SHARED_PLAYER_MOVEMENT_LUAU: &str = r#"--!strict
local M = {}

local MOVE_SPEED: number = 9.0
local SPRINT_MULTIPLIER: number = 1.4
local JUMP_VELOCITY: number = 5.5
local GROUNDED_Y_MAX: number = 0.65
local BUTTON_JUMP: number = 1
local BUTTON_SPRINT: number = 2

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D", "RigidBody", "PlayerMoveCmd" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local tstride: number = batch.Transform3D.stride
        local py_off: number = batch.Transform3D.offsets.pos_y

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

            buffer.writef32(rbuf, rbase + vx_off, mx * speed)
            buffer.writef32(rbuf, rbase + vz_off, mz * speed)

            if bit32.band(buttons, BUTTON_JUMP) ~= 0 then
                local pos_y: number = buffer.readf32(tbuf, tbase + py_off)
                local cur_vy: number = buffer.readf32(rbuf, rbase + vy_off)
                if pos_y <= GROUNDED_Y_MAX and cur_vy <= 0.25 then
                    buffer.writef32(rbuf, rbase + vy_off, JUMP_VELOCITY)
                end
            end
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
    builder
        .add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(62.0, 0.5, 62.0))
        .add_cuboid(Vec3::new(0.0, 3.5, -60.5), Vec3::new(62.0, 4.0, 0.5))
        .add_cuboid(Vec3::new(0.0, 3.5, 60.5), Vec3::new(62.0, 4.0, 0.5))
        .add_cuboid(Vec3::new(-60.5, 3.5, 0.0), Vec3::new(0.5, 4.0, 62.0))
        .add_cuboid(Vec3::new(60.5, 3.5, 0.0), Vec3::new(0.5, 4.0, 62.0));
    for &(px, pz) in &[
        (-20.0, -20.0),
        (20.0, -20.0),
        (-20.0, 20.0),
        (20.0, 20.0),
        (-40.0, -40.0),
        (40.0, -40.0),
        (-40.0, 40.0),
        (40.0, 40.0),
    ] {
        builder.add_cuboid(Vec3::new(px, 1.5, pz), Vec3::new(1.5, 1.5, 1.5));
    }
    Arc::new(builder.build().expect("valid static arena"))
}

struct BenchServerSim3D {
    sim: SimWorld,
    runtime: ScriptRuntime,
    cmd_comp_id: ComponentId,
    peer_to_entity: BTreeMap<PeerId, (NetEntityId, EntityId)>,
    player_flags: BTreeMap<NetEntityId, u32>,
    props: Vec<(NetEntityId, EntityId)>,
}

impl BenchServerSim3D {
    fn new(client_count: usize) -> Self {
        let static_set = build_arena_static_colliders();
        let schema =
            ComponentSchemaFile::from_json_str(PLAYER_MOVE_CMD_SCHEMA_JSON).expect("schema");

        let mut sim = SimWorld::builder()
            .seed(9001 + client_count as u64)
            .profile(WorldProfileConfig::full_3d())
            .static_colliders(static_set)
            .checkpoint_slots(0)
            .build_unsealed()
            .expect("build SimWorld");
        schema.stage_into_world(sim.world_mut()).expect("stage");
        sim.seal().expect("seal");

        let cmd_comp_id = sim
            .world()
            .component_registry()
            .id_by_name("PlayerMoveCmd")
            .expect("PlayerMoveCmd");
        let mut runtime =
            ScriptRuntime::from_sealed_world(sim.world(), Some(&schema), ScriptVmConfig::default())
                .expect("ScriptRuntime");
        runtime
            .load_script(
                "shared_player_movement.luau",
                ScriptPhase::PrePhysics,
                SHARED_PLAYER_MOVEMENT_LUAU,
            )
            .expect("load Luau script");

        let cols = 8usize;
        let rows = client_count.div_ceil(cols);
        let mut peer_to_entity = BTreeMap::new();
        let mut player_flags = BTreeMap::new();
        let default_cmd = encode_player_move_cmd(&PlayerMoveInput::default());

        for idx in 0..client_count {
            let col = idx % cols;
            let row = idx / cols;
            let x = -49.0 + (col as f32) * 14.0;
            let z = if rows <= 4 {
                -45.0 + (row as f32) * 30.0
            } else {
                -49.0 + (row as f32) * 14.0
            };

            let ecs_entity = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    ecs_entity,
                    Transform3D::from_translation(Vec3::new(x, 0.5, z)),
                )
                .expect("tf");
            sim.world_mut()
                .insert(
                    ecs_entity,
                    RigidBody::dynamic()
                        .with_flags(RigidBodyFlags::LOCK_ROTATIONS)
                        .with_linear_damping(0.2),
                )
                .expect("rb");
            sim.world_mut()
                .insert(
                    ecs_entity,
                    Collider::cuboid(0.45, 0.5, 0.45)
                        .with_friction(0.0)
                        .with_groups(PLAYER_COLLISION_GROUP, WORLD_COLLISION_MASK),
                )
                .expect("col");
            sim.world_mut()
                .insert_raw(ecs_entity, cmd_comp_id, &default_cmd)
                .expect("cmd");

            let peer = PeerId((idx as u64) + 2);
            let net_id = NetEntityId::from_parts((idx as u32) + 1, 1);
            peer_to_entity.insert(peer, (net_id, ecs_entity));
            player_flags.insert(net_id, 0);
        }

        let mut props = Vec::with_capacity(8);
        for (idx, &(px, pz)) in [
            (-20.0, -20.0),
            (20.0, -20.0),
            (-20.0, 20.0),
            (20.0, 20.0),
            (-40.0, -40.0),
            (40.0, -40.0),
            (-40.0, 40.0),
            (40.0, 40.0),
        ]
        .iter()
        .enumerate()
        {
            let ecs_entity = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    ecs_entity,
                    Transform3D::from_translation(Vec3::new(px, 1.5, pz)),
                )
                .expect("prop tf");
            props.push((NetEntityId::from_parts(1_000 + idx as u32, 1), ecs_entity));
        }

        Self {
            sim,
            runtime,
            cmd_comp_id,
            peer_to_entity,
            player_flags,
            props,
        }
    }
}

impl AuthoritativeSimulation for BenchServerSim3D {
    type Input = PlayerMoveInput;

    fn apply_client_inputs_and_step(
        &mut self,
        _tick: u64,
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
        for &(net_id, ecs_entity) in &self.props {
            if let Ok(Some(tf)) = self.sim.world().get::<Transform3D>(ecs_entity) {
                let mut state = ReplicatedEntityState {
                    entity_id: net_id,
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

/// Low-overhead benchmark transport that completes handshakes with Zstd support and echoes back
/// `acked_snapshot_seq` alongside fresh `PlayerMoveInput` datagrams so `PredictionServer` runs
/// steady-state differential snapshot encoding + Zstd compression every snapshot tick.
struct BenchNoopTransport {
    local_peer: PeerId,
    peers: Vec<PeerId>,
    inbound: VecDeque<NetEvent>,
    last_sent_seq: BTreeMap<PeerId, u32>,
    wire_scratch: PredictionWireScratch,
    resync_chunk_cap: usize,
    max_uncompressed_bytes: usize,
    last_bytes_emitted: usize,
}

impl BenchNoopTransport {
    fn new(client_count: usize, config: &PredictionServerConfig) -> Self {
        let peers: Vec<PeerId> = (0..client_count)
            .map(|idx| PeerId((idx as u64) + 2))
            .collect();
        let mut inbound = VecDeque::with_capacity(client_count * 2);
        let mut wire_scratch = PredictionWireScratch::new();
        let hello_bytes = encode_prediction_control_into(
            &PredictionControlMessage::Hello {
                client_codecs: SnapshotCodecMask::platform_default(),
            },
            &mut wire_scratch,
        )
        .expect("encode Hello");
        let mut last_sent_seq = BTreeMap::new();
        for &peer in &peers {
            inbound.push_back(NetEvent::PeerConnected { peer });
            inbound.push_back(NetEvent::Reliable {
                from: peer,
                channel: ChannelId::CONTROL,
                payload: hello_bytes.clone(),
            });
            last_sent_seq.insert(peer, 0);
        }
        Self {
            local_peer: PeerId(1),
            peers,
            inbound,
            last_sent_seq,
            wire_scratch,
            resync_chunk_cap: config.resync_chunk_payload_bytes,
            max_uncompressed_bytes: config.max_snapshot_uncompressed_bytes,
            last_bytes_emitted: 0,
        }
    }

    fn enqueue_tick_inputs(&mut self, input_tick: u64) {
        let dir = if (input_tick / 120) % 2 == 0 {
            0.85_f32
        } else {
            -0.85_f32
        };
        let jump = if input_tick % 90 == 0 { 1u32 } else { 0u32 };
        for (idx, &peer) in self.peers.iter().enumerate() {
            let sign = if idx % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let input = PlayerMoveInput {
                move_axis: [dir * sign, 0.0, 0.4 * sign],
                yaw: (idx as f32) * 0.1,
                buttons: jump,
            };
            let acked = self.last_sent_seq.get(&peer).copied().unwrap_or(0);
            let datagram = ClientInputDatagram {
                latest_input_tick: input_tick,
                acked_snapshot_seq: acked,
                entries: vec![(input_tick, input)],
            };
            let payload = encode_client_input_datagram_into(&datagram, &mut self.wire_scratch)
                .expect("encode input datagram");
            self.inbound.push_back(NetEvent::Datagram {
                from: peer,
                payload,
            });
        }
    }
}

impl NetTransport for BenchNoopTransport {
    fn local_peer_id(&self) -> PeerId {
        self.local_peer
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        out_peers.extend_from_slice(&self.peers);
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        self.last_bytes_emitted = self.last_bytes_emitted.wrapping_add(payload.len());
        if let Some(seq) = self.last_sent_seq.get_mut(&to) {
            *seq = seq.saturating_add(1);
        }
        Ok(())
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        self.last_bytes_emitted = self.last_bytes_emitted.wrapping_add(payload.len());
        if channel == ChannelId::RESYNC {
            if let Ok((hdr, _)) = decode_snapshot_resync_chunk(
                &payload,
                self.resync_chunk_cap,
                self.max_uncompressed_bytes,
            ) {
                if hdr.chunk_index.saturating_add(1) == hdr.total_chunks {
                    self.last_sent_seq.insert(to, hdr.snapshot_seq);
                }
            }
        }
        Ok(())
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        while let Some(ev) = self.inbound.pop_front() {
            out_events.push(ev);
        }
        Ok(())
    }

    fn disconnect_peer(&mut self, peer: PeerId, _reason: &str) -> NetResult<()> {
        self.peers.retain(|&p| p != peer);
        self.last_sent_seq.remove(&peer);
        Ok(())
    }
}

struct ServerBenchFixture {
    server: PredictionServer<PlayerMoveInput>,
    sim: BenchServerSim3D,
    transport: BenchNoopTransport,
    next_input_tick: u64,
}

impl ServerBenchFixture {
    fn new(client_count: usize, snapshot_rate_hz: u16) -> Self {
        let config = PredictionServerConfig {
            max_clients: client_count,
            sim_tick_rate_hz: 60,
            snapshot_rate_hz,
            aoi_radius: 40.0,
            aoi_hysteresis: 5.0,
            ..PredictionServerConfig::default()
        };
        let mut server =
            PredictionServer::<PlayerMoveInput>::new(config.clone()).expect("valid server config");
        let mut sim = BenchServerSim3D::new(client_count);
        let mut transport = BenchNoopTransport::new(client_count, &config);

        // Complete initial PeerConnected + Hello handshakes.
        server
            .poll_network(&mut transport, &sim)
            .expect("handshake poll");
        assert_eq!(server.connected_client_count(), client_count);

        // Warm up 12 ticks so Rapier islands, Luau query batch cache, AOI grid scratch, and delta
        // snapshot baselines are all in steady state.
        let mut next_input_tick = 1u64;
        for _ in 0..12 {
            transport.enqueue_tick_inputs(next_input_tick);
            next_input_tick += 1;
            server.poll_network(&mut transport, &sim).expect("warmup");
            server.tick(&mut sim, &mut transport).expect("warmup tick");
        }
        assert!(
            server.stats().delta_snapshots_sent > 0,
            "benchmark warmup must enter steady-state differential snapshot emission"
        );
        assert!(
            server.stats().zstd_snapshots_sent > 0,
            "benchmark warmup must exercise Zstd snapshot compression"
        );

        Self {
            server,
            sim,
            transport,
            next_input_tick,
        }
    }

    fn step_one_tick(&mut self) -> (u64, usize) {
        self.transport.enqueue_tick_inputs(self.next_input_tick);
        self.next_input_tick += 1;
        self.server
            .poll_network(&mut self.transport, &self.sim)
            .expect("poll");
        let outcome = self
            .server
            .tick(&mut self.sim, &mut self.transport)
            .expect("tick");
        (outcome.server_tick, self.transport.last_bytes_emitted)
    }
}

fn bench_prediction_server(c: &mut Criterion) {
    let mut group = c.benchmark_group("prediction_server");

    let mut fix_32_20hz = ServerBenchFixture::new(32, 20);
    group.bench_function("32_clients_60hz_sim_20hz_snapshot", |b| {
        b.iter(|| black_box(fix_32_20hz.step_one_tick()));
    });

    let mut fix_32_snap = ServerBenchFixture::new(32, 60);
    group.bench_function("32_clients_snapshot_broadcast_tick_zstd", |b| {
        b.iter(|| black_box(fix_32_snap.step_one_tick()));
    });

    let mut fix_64_20hz = ServerBenchFixture::new(64, 20);
    group.bench_function("64_clients_60hz_sim_20hz_snapshot", |b| {
        b.iter(|| black_box(fix_64_20hz.step_one_tick()));
    });

    let mut fix_64_snap = ServerBenchFixture::new(64, 60);
    group.bench_function("64_clients_snapshot_broadcast_tick_zstd", |b| {
        b.iter(|| black_box(fix_64_snap.step_one_tick()));
    });

    group.finish();
}

criterion_group!(benches, bench_prediction_server);
criterion_main!(benches);
