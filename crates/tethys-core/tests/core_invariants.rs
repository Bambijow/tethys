//! Determinism, layout, and safety invariant tests for `tethys-core`.

use std::hint::black_box;

use bytemuck::Zeroable;
use tethys_core::math::{
    Mat3, Mat4, Quat, Vec2, Vec3, Vec3A, Vec4, WORLD_FORWARD, WORLD_RIGHT, WORLD_UP,
    canonical_f32_bits, canonical_f64_bits, canonicalize_zero_f32, ensure_finite_f32,
    ensure_finite_vec3, ensure_unit_quat,
};
use tethys_core::{CoreError, FixedTick, Handle, SimRng, StateHash, StateHasher};

fn compute_golden_scenario(zero_a: f32, zero_b: f32, nan_a: f32, nan_b: f32) -> StateHash {
    let mut tick = FixedTick::HZ_60;
    for _ in 0..7 {
        tick = tick.checked_advance().expect("tick advance");
    }

    let mut rng = SimRng::from_seed_u64(0x5445_5448_5953_0001);
    let r_u32 = rng.next_u32();
    let r_u64 = rng.next_u64();
    let r_bool = rng.next_bool();
    let r_f32 = rng.next_f32();
    let r_f64 = rng.next_f64();
    let r_ru32 = rng.range_u32(10, 1000).expect("range_u32");
    let r_ri32 = rng.range_i32(-500, 500).expect("range_i32");
    let r_rf32 = rng.range_f32(-2.5, 7.5).expect("range_f32");

    let mut forked = rng.fork(42);
    let f_u64 = forked.next_u64();
    let f_f32 = forked.next_f32();

    let axis = Vec3::new(0.0, 1.0, 0.0);
    let quat = Quat::from_axis_angle(axis, 0.75_f32);
    let mat3 = Mat3::from_quat(quat);
    let mat4 = Mat4::from_scale_rotation_translation(
        Vec3::new(1.5, 2.0, 0.5),
        quat,
        Vec3::new(-3.25, 4.5, 12.75),
    );
    let vec3a = Vec3A::new(1.25, zero_a, 3.5);
    let handle = Handle::<()>::new(42, 7).expect("valid handle");

    let mut hasher = StateHasher::new();
    hasher.update_str("tethys.core.golden.v1");
    hasher.update_fixed_tick(tick);
    hasher.update_handle(handle);
    hasher.update_u32(r_u32);
    hasher.update_u64(r_u64);
    hasher.update_bool(r_bool);
    hasher.update_f32_canonical(r_f32);
    hasher.update_f64_canonical(r_f64);
    hasher.update_u32(r_ru32);
    hasher.update_i32(r_ri32);
    hasher.update_f32_canonical(r_rf32);
    hasher.update_u64(f_u64);
    hasher.update_f32_canonical(f_f32);
    rng.update_hash(&mut hasher);
    forked.update_hash(&mut hasher);
    hasher.update_vec2(Vec2::new(zero_a, 2.25));
    hasher.update_vec3(Vec3::new(1.0, -2.0, 3.0));
    hasher.update_vec3a(vec3a);
    hasher.update_vec4(Vec4::new(0.25, 0.5, 0.75, 1.0));
    hasher.update_quat(quat);
    hasher.update_mat3(mat3);
    hasher.update_mat4(mat4);
    hasher.update_f32_canonical(zero_a);
    hasher.update_f32_canonical(zero_b);
    hasher.update_f32_canonical(nan_a);
    hasher.update_f32_canonical(nan_b);
    hasher.update_u32_slice(&[1, 2, 3, 4]);
    hasher.update_f32_slice(&[zero_a, zero_b, nan_a, nan_b]);
    hasher.finish()
}

#[test]
fn fma_contraction_is_disabled() {
    let x = black_box(1.0_f32 + f32::EPSILON);
    let y = black_box(-(1.0_f32 + 2.0 * f32::EPSILON));
    let res = black_box(x) * black_box(x) + black_box(y);
    assert_eq!(
        res.to_bits(),
        0.0_f32.to_bits(),
        "hardware FMA contraction must be disabled"
    );
}

#[test]
fn cross_arch_golden_state_hash() {
    let nan_a = f32::from_bits(0x7FC0_0001);
    let nan_b = f32::from_bits(0xFFC0_1234);

    let hash_primary = compute_golden_scenario(-0.0_f32, 0.0_f32, nan_a, nan_b);
    let hash_swapped = compute_golden_scenario(0.0_f32, -0.0_f32, nan_b, nan_a);

    assert_eq!(hash_primary, hash_swapped);

    const GOLDEN_DIGEST: StateHash = StateHash::from_bytes([
        0x9d, 0xa4, 0x02, 0x4d, 0x0e, 0x4f, 0x04, 0xe3, 0xb8, 0x0a, 0x59, 0x6f, 0x69, 0x1d, 0xe5,
        0xa6, 0x8c, 0x25, 0xcc, 0x38, 0x24, 0x18, 0xf9, 0xc2, 0xbd, 0x1d, 0x8b, 0x83, 0x46, 0x19,
        0x2c, 0x94,
    ]);
    assert_eq!(hash_primary, GOLDEN_DIGEST);
}

#[test]
fn handle_lifecycle_and_slot_zero_safety() {
    // Default must be INVALID (never slot-0 zeroed).
    let def: Handle<()> = Handle::default();
    assert_eq!(def, Handle::INVALID);
    assert!(!def.is_valid());
    assert_eq!(def.index(), None);
    assert_eq!(def.generation(), None);

    // Zeroed POD memory must also be invalid (generation 0).
    let zeroed: Handle<()> = Handle::zeroed();
    assert_eq!(zeroed.raw(), 0);
    assert!(!zeroed.is_valid());
    assert_eq!(zeroed.index(), None);
    assert_eq!(zeroed.generation(), None);

    // Generation 0x0FFF with non-MAX index must also be invalid.
    let reserved_gen = Handle::<()>::from_raw(0xFFF0_0000);
    assert!(!reserved_gen.is_valid());
    assert_eq!(reserved_gen.index(), None);
    assert_eq!(reserved_gen.generation(), None);

    // Boundary rejections.
    assert_eq!(
        Handle::<()>::new(0, 0),
        Err(CoreError::InvalidHandle {
            index: 0,
            generation: 0,
        })
    );
    assert_eq!(
        Handle::<()>::new(0, Handle::<()>::MAX_GENERATION + 1),
        Err(CoreError::InvalidHandle {
            index: 0,
            generation: Handle::<()>::MAX_GENERATION + 1,
        })
    );
    assert_eq!(
        Handle::<()>::new(Handle::<()>::MAX_INDEX + 1, 1),
        Err(CoreError::InvalidHandle {
            index: Handle::<()>::MAX_INDEX + 1,
            generation: 1,
        })
    );

    // Valid slot-0 handle with generation 1.
    let slot_zero = Handle::<()>::new(0, 1).expect("slot 0 gen 1 valid");
    assert!(slot_zero.is_valid());
    assert_eq!(slot_zero.index(), Some(0));
    assert_eq!(slot_zero.generation(), Some(1));

    // Maximum valid bounds.
    let max_handle =
        Handle::<()>::new(Handle::<()>::MAX_INDEX, Handle::<()>::MAX_GENERATION).expect("max");
    assert!(max_handle.is_valid());
    assert_eq!(max_handle.index(), Some(Handle::<()>::MAX_INDEX));
    assert_eq!(max_handle.generation(), Some(Handle::<()>::MAX_GENERATION));

    // fill_invalid helper.
    let mut handles = [slot_zero, max_handle, zeroed];
    Handle::fill_invalid(&mut handles);
    assert!(
        handles
            .iter()
            .all(|h| *h == Handle::INVALID && !h.is_valid())
    );

    // POD / Zeroable / Copy / Send / Sync even when T is non-Pod, non-Copy, !Send, !Sync.
    struct NonPodTag {
        _name: String,
        _not_send: *const (),
    }

    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Handle<NonPodTag>>();

    let h1 = Handle::<NonPodTag>::new(123, 45).expect("valid");
    let h2 = Handle::<NonPodTag>::new(999, 1024).expect("valid");
    let slice = [h1, h2];
    let raw_bytes: &[u8] = bytemuck::cast_slice(&slice);
    assert_eq!(raw_bytes.len(), 8);
    let round_trip: &[Handle<NonPodTag>] = bytemuck::cast_slice(raw_bytes);
    assert_eq!(round_trip, &slice);
    assert_eq!(bytemuck::bytes_of(&h1), &h1.raw().to_ne_bytes());
}

#[test]
fn fixed_tick_zeroable_safety_overflow_and_exact_rational_time() {
    let zeroed: FixedTick = FixedTick::zeroed();
    assert!(!zeroed.is_valid());
    let expected_err = CoreError::InvalidTimestep {
        dt_num: 0,
        dt_den: 0,
    };
    assert_eq!(zeroed.validate().unwrap_err(), expected_err);
    assert_eq!(zeroed.dt_secs_f32().unwrap_err(), expected_err);
    assert_eq!(zeroed.dt_secs_f64().unwrap_err(), expected_err);
    assert_eq!(zeroed.hz_f64().unwrap_err(), expected_err);
    assert_eq!(zeroed.elapsed_rational().unwrap_err(), expected_err);
    assert_eq!(zeroed.elapsed_secs_f64().unwrap_err(), expected_err);
    assert_eq!(zeroed.elapsed_secs_f32().unwrap_err(), expected_err);
    assert_eq!(zeroed.checked_advance().unwrap_err(), expected_err);
    assert_eq!(zeroed.checked_advance_by(5).unwrap_err(), expected_err);

    assert_eq!(
        FixedTick::new(0, 60),
        Err(CoreError::InvalidTimestep {
            dt_num: 0,
            dt_den: 60,
        })
    );
    assert_eq!(
        FixedTick::from_hz(0),
        Err(CoreError::InvalidTimestep {
            dt_num: 1,
            dt_den: 0,
        })
    );

    // Strict overflow check (never saturates).
    let at_max = FixedTick::with_tick(u64::MAX, 1, 60).expect("valid");
    assert_eq!(
        at_max.checked_advance(),
        Err(CoreError::TickOverflow { tick: u64::MAX })
    );
    let near_max = FixedTick::with_tick(u64::MAX - 2, 1, 60).expect("valid");
    assert_eq!(
        near_max.checked_advance_by(3),
        Err(CoreError::TickOverflow { tick: u64::MAX - 2 })
    );
    let exact_max = near_max.checked_advance_by(2).expect("exact u64::MAX");
    assert_eq!(exact_max.tick(), u64::MAX);

    // Exact u128 rational elapsed time without accumulated step error.
    let long_run = FixedTick::with_tick(3_600_000_000, 1, 60).expect("valid");
    assert_eq!(
        long_run.elapsed_rational().expect("rational"),
        (3_600_000_000_u128, 60_u32)
    );
    assert_eq!(long_run.elapsed_secs_f64().expect("f64"), 60_000_000.0_f64);
    assert_eq!(long_run.elapsed_secs_f32().expect("f32"), 60_000_000.0_f32);

    // Presets.
    assert_eq!(FixedTick::HZ_30.hz_f64().expect("30hz"), 30.0);
    assert_eq!(FixedTick::HZ_60.hz_f64().expect("60hz"), 60.0);
    assert_eq!(FixedTick::HZ_120.hz_f64().expect("120hz"), 120.0);
}

#[test]
fn sim_rng_snapshot_restore_and_lock_free_fork() {
    let mut rng = SimRng::from_seed_u64(0xDEAD_BEEF_CAFE_BABE);
    for _ in 0..5 {
        let _ = rng.next_u64();
    }

    let snapshot = rng.snapshot();

    let draw_sequence = |prng: &mut SimRng| -> (Vec<u64>, StateHash) {
        let mut values = Vec::new();
        let mut hasher = StateHasher::new();
        for _ in 0..16 {
            let a = prng.next_u32();
            let b = prng.next_u64();
            let c = prng.next_bool();
            let d = prng.next_f32();
            let e = prng.next_f64();
            let f = prng.range_u32(7, 77).expect("range_u32");
            let g = prng.range_i32(-100, 100).expect("range_i32");
            let h = prng.range_f32(-5.0, 5.0).expect("range_f32");

            assert!((0.0..1.0).contains(&d));
            assert!((0.0..1.0).contains(&e));
            assert!((7..77).contains(&f));
            assert!((-100..100).contains(&g));
            assert!((-5.0..5.0).contains(&h));

            values.push(b);
            hasher.update_u32(a);
            hasher.update_u64(b);
            hasher.update_bool(c);
            hasher.update_f32_canonical(d);
            hasher.update_f64_canonical(e);
            hasher.update_u32(f);
            hasher.update_i32(g);
            hasher.update_f32_canonical(h);
        }
        prng.update_hash(&mut hasher);
        (values, hasher.finish())
    };

    let (first_vals, first_hash) = draw_sequence(&mut rng);
    rng.restore(&snapshot);
    let (second_vals, second_hash) = draw_sequence(&mut rng);
    assert_eq!(first_vals, second_vals);
    assert_eq!(first_hash, second_hash);

    // `fork` takes `&self` and does not mutate parent state.
    let before_fork = rng.snapshot();
    let mut fork_a = rng.fork(1);
    let after_fork = rng.snapshot();
    assert_eq!(before_fork, after_fork);

    // Nested forks do not collide: fork(1).fork(99) != fork(2).fork(99).
    let mut nested_a = rng.fork(1).fork(99);
    let mut nested_b = rng.fork(2).fork(99);
    let seq_nested_a: Vec<u64> = (0..8).map(|_| nested_a.next_u64()).collect();
    let seq_nested_b: Vec<u64> = (0..8).map(|_| nested_b.next_u64()).collect();
    assert_ne!(seq_nested_a, seq_nested_b);

    // Advancing parent changes subsequent fork(1) output (no cross-tick replay collision).
    let seq_pre_advance: Vec<u64> = (0..8).map(|_| fork_a.next_u64()).collect();
    let _ = rng.next_u64();
    let mut fork_post_advance = rng.fork(1);
    let seq_post_advance: Vec<u64> = (0..8).map(|_| fork_post_advance.next_u64()).collect();
    assert_ne!(seq_pre_advance, seq_post_advance);

    // Range validation & full signed span safety.
    assert_eq!(
        rng.range_u32(5, 5),
        Err(CoreError::InvalidRange { label: "range_u32" })
    );
    assert_eq!(
        rng.range_i32(5, 4),
        Err(CoreError::InvalidRange { label: "range_i32" })
    );
    assert_eq!(
        rng.range_f32(1.0, 1.0),
        Err(CoreError::InvalidRange { label: "range_f32" })
    );
    assert_eq!(
        rng.range_f32(f32::NAN, 1.0),
        Err(CoreError::NonFiniteValue { label: "range_f32" })
    );
    assert_eq!(
        rng.range_f32(0.0, f32::INFINITY),
        Err(CoreError::NonFiniteValue { label: "range_f32" })
    );
    assert_eq!(
        rng.range_f32(-f32::MAX, f32::MAX),
        Err(CoreError::InvalidRange { label: "range_f32" })
    );
    let wide = rng.range_i32(i32::MIN, i32::MAX).expect("full i32 range");
    assert!(wide < i32::MAX);
}

#[test]
fn sim_rng_range_f32_strict_half_open_bounds() {
    let mut rng = SimRng::from_seed_u64(0xCAFE_BABE_1234_5678);

    // Narrow offset range where `min + t * span` can round up to `max`.
    let (offset_min, offset_max) = (1000.0_f32, 1000.001_f32);
    for _ in 0..4_096 {
        let v = rng
            .range_f32(offset_min, offset_max)
            .expect("narrow offset range");
        assert!(
            v >= offset_min && v < offset_max,
            "expected {v} in [{offset_min}, {offset_max})"
        );
    }

    // Adjacent positive floats: only `1.0_f32` is strictly in `[min, max)`.
    let pos_min = 1.0_f32;
    let pos_max = f32::from_bits(pos_min.to_bits() + 1);
    for _ in 0..256 {
        let v = rng
            .range_f32(pos_min, pos_max)
            .expect("adjacent positive floats");
        assert_eq!(v, pos_min);
        assert!(v >= pos_min && v < pos_max);
    }

    // Adjacent negative floats: only `neg_min` is strictly in `[min, max)`.
    let neg_max = -1.0_f32;
    let neg_min = f32::from_bits(neg_max.to_bits() + 1);
    for _ in 0..256 {
        let v = rng
            .range_f32(neg_min, neg_max)
            .expect("adjacent negative floats");
        assert_eq!(v, neg_min);
        assert!(v >= neg_min && v < neg_max);
    }

    // Negative subnormal upper bound at zero.
    let subnormal_min = f32::from_bits(0x8000_0001);
    for _ in 0..256 {
        let v = rng
            .range_f32(subnormal_min, 0.0_f32)
            .expect("negative subnormal to zero");
        assert_eq!(v, subnormal_min);
        assert!(v >= subnormal_min && v < 0.0_f32);
    }

    let neg_small_min = -1e-6_f32;
    for _ in 0..256 {
        let v = rng
            .range_f32(neg_small_min, 0.0_f32)
            .expect("negative small range to zero");
        assert!(
            v >= neg_small_min && v < 0.0_f32,
            "expected {v} in [{neg_small_min}, 0.0)"
        );
    }
}

#[test]
fn state_hasher_canonical_floats_and_length_prefix_framing() {
    // Canonical f32 zero & NaN normalization.
    let mut h_neg_zero = StateHasher::new();
    h_neg_zero.update_f32_canonical(-0.0_f32);
    let mut h_pos_zero = StateHasher::new();
    h_pos_zero.update_f32_canonical(0.0_f32);
    assert_eq!(h_neg_zero.finish(), h_pos_zero.finish());

    let mut h_nan_1 = StateHasher::new();
    h_nan_1.update_f32_canonical(f32::from_bits(0x7FC0_0001));
    let mut h_nan_2 = StateHasher::new();
    h_nan_2.update_f32_canonical(f32::from_bits(0xFFC0_1234));
    assert_eq!(h_nan_1.finish(), h_nan_2.finish());

    // Canonical f64 zero & NaN normalization.
    let mut h64_neg = StateHasher::new();
    h64_neg.update_f64_canonical(-0.0_f64);
    let mut h64_pos = StateHasher::new();
    h64_pos.update_f64_canonical(0.0_f64);
    assert_eq!(h64_neg.finish(), h64_pos.finish());

    let mut h64_nan_1 = StateHasher::new();
    h64_nan_1.update_f64_canonical(f64::from_bits(0x7FF8_0000_0000_0001));
    let mut h64_nan_2 = StateHasher::new();
    h64_nan_2.update_f64_canonical(f64::from_bits(0xFFF8_1234_5678_9ABC));
    assert_eq!(h64_nan_1.finish(), h64_nan_2.finish());

    // Length-prefix framing prevents boundary collisions.
    let mut bytes_1 = StateHasher::new();
    bytes_1.update_bytes(b"AB");
    bytes_1.update_bytes(b"C");
    let mut bytes_2 = StateHasher::new();
    bytes_2.update_bytes(b"A");
    bytes_2.update_bytes(b"BC");
    assert_ne!(bytes_1.finish(), bytes_2.finish());

    let mut u32_1 = StateHasher::new();
    u32_1.update_u32_slice(&[1, 2]);
    u32_1.update_u32_slice(&[3]);
    let mut u32_2 = StateHasher::new();
    u32_2.update_u32_slice(&[1]);
    u32_2.update_u32_slice(&[2, 3]);
    assert_ne!(u32_1.finish(), u32_2.finish());

    let mut f32_1 = StateHasher::new();
    f32_1.update_f32_slice(&[1.0, 2.0]);
    f32_1.update_f32_slice(&[3.0]);
    let mut f32_2 = StateHasher::new();
    f32_2.update_f32_slice(&[1.0]);
    f32_2.update_f32_slice(&[2.0, 3.0]);
    assert_ne!(f32_1.finish(), f32_2.finish());

    // Hex round-trip & invalid hex rejection.
    let mut h = StateHasher::new();
    h.update_str("hex-roundtrip");
    let digest = h.finish();
    let hex = digest.to_hex();
    assert_eq!(hex.len(), 64);
    assert_eq!(format!("{digest}"), hex);
    assert_eq!(StateHash::from_hex(&hex).expect("lowercase hex"), digest);
    assert_eq!(
        StateHash::from_hex(&hex.to_uppercase()).expect("uppercase hex"),
        digest
    );
    assert_eq!(
        StateHash::from_hex("abcd").unwrap_err().code(),
        "CORE_INVALID_HASH_HEX"
    );
    assert_eq!(
        StateHash::from_hex(&"z".repeat(64)).unwrap_err().code(),
        "CORE_INVALID_HASH_HEX"
    );
}

#[test]
fn math_invariants() {
    // Right-handed Y-up coordinate system: +X cross +Y == +Z == -WORLD_FORWARD.
    assert_eq!(WORLD_RIGHT.cross(WORLD_UP), -WORLD_FORWARD);

    assert_eq!(canonicalize_zero_f32(-0.0_f32).to_bits(), 0.0_f32.to_bits());
    assert_eq!(canonical_f32_bits(-0.0_f32), canonical_f32_bits(0.0_f32));
    assert_eq!(canonical_f64_bits(-0.0_f64), canonical_f64_bits(0.0_f64));

    // Finite scalar checks.
    assert_eq!(ensure_finite_f32(1.5, "speed"), Ok(1.5));
    let nan_err = ensure_finite_f32(f32::NAN, "speed").unwrap_err();
    assert_eq!(nan_err.code(), "CORE_NON_FINITE_VALUE");
    let inf_err = ensure_finite_f32(f32::NEG_INFINITY, "speed").unwrap_err();
    assert_eq!(inf_err.code(), "CORE_NON_FINITE_VALUE");

    // Finite Vec3 checks.
    assert_eq!(
        ensure_finite_vec3(Vec3::new(1.0, 2.0, 3.0), "pos"),
        Ok(Vec3::new(1.0, 2.0, 3.0))
    );
    let vec_err = ensure_finite_vec3(Vec3::new(1.0, f32::INFINITY, 3.0), "pos").unwrap_err();
    assert_eq!(vec_err.code(), "CORE_NON_FINITE_VALUE");

    // Unit quaternion checks.
    let valid_q = Quat::from_axis_angle(WORLD_UP, 1.23_f32);
    assert_eq!(ensure_unit_quat(valid_q), Ok(valid_q));

    let unnorm_q = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
    let unnorm_err = ensure_unit_quat(unnorm_q).unwrap_err();
    assert_eq!(unnorm_err.code(), "CORE_UNNORMALIZED_QUATERNION");

    let nan_q = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
    let nan_q_err = ensure_unit_quat(nan_q).unwrap_err();
    assert_eq!(nan_q_err.code(), "CORE_NON_FINITE_VALUE");
}

#[test]
fn error_codes_are_stable() {
    let cases = [
        (
            CoreError::InvalidTimestep {
                dt_num: 0,
                dt_den: 60,
            },
            "CORE_INVALID_TIMESTEP",
        ),
        (
            CoreError::TickOverflow { tick: u64::MAX },
            "CORE_TICK_OVERFLOW",
        ),
        (
            CoreError::InvalidHandle {
                index: 0,
                generation: 0,
            },
            "CORE_INVALID_HANDLE",
        ),
        (
            CoreError::InvalidHashHex { reason: "bad len" },
            "CORE_INVALID_HASH_HEX",
        ),
        (
            CoreError::NonFiniteValue { label: "x" },
            "CORE_NON_FINITE_VALUE",
        ),
        (CoreError::InvalidRange { label: "r" }, "CORE_INVALID_RANGE"),
        (
            CoreError::UnnormalizedQuaternion {
                length_sq_bits: 4.0_f32.to_bits(),
            },
            "CORE_UNNORMALIZED_QUATERNION",
        ),
    ];

    for (err, expected_code) in cases {
        assert_eq!(err.code(), expected_code);
        assert!(!err.to_string().is_empty());
    }
}
