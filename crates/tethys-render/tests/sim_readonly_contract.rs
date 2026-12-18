//! Read-only Simulation Plane extraction contract, same-tick sub-stepping, mirrored signed-TRS
//! interpolation, despawned/recycled `EntityId` history GC, and static `&mut SimWorld` /
//! `&mut World` source audit tests.

use core::f32::consts::FRAC_PI_2;
use std::fs;
use std::path::{Path, PathBuf};

use tethys_core::Handle;
use tethys_core::math::{Mat3, Quat, Vec3};
use tethys_ecs::EntityId;
use tethys_render::{
    AudioCmd, FlipbookRenderState, FlipbookTag, PresentationAuxInputs, PresentationExtractor,
    SoundTag,
};
use tethys_sim::{GlobalTransform3D, PhysicsPlane, SimWorld, Transform3D, WorldProfileConfig};

fn assert_vec3_approx(actual: Vec3, expected: Vec3, eps: f32) {
    let diff = (actual - expected).length();
    assert!(
        diff <= eps,
        "expected {expected:?}, got {actual:?} (diff={diff})"
    );
}

fn spawn_entity(
    sim: &mut SimWorld,
    name: Option<&str>,
    translation: Vec3,
    rotation: Quat,
    scale: Vec3,
) -> EntityId {
    let entity = match name {
        Some(n) => sim.world_mut().spawn_named(n).expect("spawn named entity"),
        None => sim.world_mut().spawn(),
    };
    let tf = Transform3D {
        pos: translation.to_array(),
        rot: rotation.to_array(),
        scale: scale.to_array(),
    };
    sim.world_mut()
        .insert(entity, tf)
        .expect("insert Transform3D");
    sim.world_mut()
        .insert(entity, GlobalTransform3D::from_mat4(tf.to_mat4()))
        .expect("insert GlobalTransform3D");
    entity
}

#[test]
fn presentation_extraction_preserves_sim_world_state_hash_bit_for_bit() {
    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::hd_2d(PhysicsPlane::XZ))
        .build()
        .expect("build SimWorld");
    let _e1 = spawn_entity(
        &mut sim,
        Some("player"),
        Vec3::new(1.5, 2.0, -3.25),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    let _e2 = spawn_entity(
        &mut sim,
        Some("enemy"),
        Vec3::new(-4.0, 0.5, 8.0),
        Quat::from_rotation_y(FRAC_PI_2),
        Vec3::new(2.0, 2.0, 2.0),
    );
    let _ = sim.step().expect("step sim");

    let mut extractor = PresentationExtractor::new();
    let hash_before = sim.state_hash();
    let frame = extractor.extract(&sim, 0.5).expect("extract frame");
    let hash_after = sim.state_hash();

    assert_eq!(hash_before, hash_after);
    assert_eq!(frame.entities.len(), 2);
}

#[test]
fn same_tick_substepping_advances_smoothly_with_motion_vectors_and_no_duplicate_events() {
    let mut sim = SimWorld::builder().build().expect("build SimWorld");
    let runner = spawn_entity(
        &mut sim,
        Some("runner"),
        Vec3::new(0.0, 0.0, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );

    let mut extractor = PresentationExtractor::new();
    let _ = extractor.extract(&sim, 0.0).expect("extract tick 0");

    // Advance simulation by one fixed tick (tick 0 -> tick 1).
    sim.world_mut()
        .insert(
            runner,
            Transform3D::from_translation(Vec3::new(12.0, 4.0, 0.0)),
        )
        .expect("update runner transform");
    let _ = sim.step().expect("step to tick 1");

    let mut aux = PresentationAuxInputs::default();
    aux.flipbooks.insert(
        runner,
        FlipbookRenderState {
            flipbook_handle: Handle::<FlipbookTag>::new(1, 1).expect("flipbook handle"),
            frame_index: 4,
            changed_this_frame: true,
        },
    );
    aux.audio_commands.push(AudioCmd {
        tick: 1,
        entity_id: runner,
        event_id: 7,
        sound_handle: Handle::<SoundTag>::new(2, 1).expect("sound handle"),
        pos: [12.0, 4.0, 0.0],
        volume: 0.9,
        pitch: 1.0,
    });

    let hash_before = sim.state_hash();

    // First presentation of tick 1 at alpha = 0.25.
    let sub_a = extractor
        .extract_with_aux(&sim, 0.25, &aux)
        .expect("extract tick 1 at alpha=0.25");
    assert!(!sub_a.reset_history);
    assert_eq!(sub_a.tick, 1);
    assert_eq!(sub_a.prev_tick, 0);
    assert_eq!(sub_a.audio_commands.len(), 1);
    assert!(
        sub_a.entities[0]
            .flipbook
            .expect("flipbook")
            .changed_this_frame
    );
    assert_vec3_approx(
        sub_a.entities[0].world_transform.translation(),
        Vec3::new(3.0, 1.0, 0.0),
        1e-4,
    );

    // Second presentation of the SAME tick 1 at alpha = 0.75.
    let sub_b = extractor
        .extract_with_aux(&sim, 0.75, &aux)
        .expect("extract tick 1 at alpha=0.75");
    assert!(!sub_b.reset_history);
    assert_eq!(sub_b.tick, 1);
    assert_eq!(sub_b.prev_tick, 0);
    assert_vec3_approx(
        sub_b.entities[0].world_transform.translation(),
        Vec3::new(9.0, 3.0, 0.0),
        1e-4,
    );
    assert_vec3_approx(
        sub_b.entities[0].prev_world_transform.translation(),
        Vec3::new(3.0, 1.0, 0.0),
        1e-4,
    );
    assert_ne!(
        sub_b.entities[0].prev_world_transform, sub_b.entities[0].world_transform,
        "motion vector history must differ from current interpolated transform across sub-steps"
    );
    assert!(
        sub_b.audio_commands.is_empty(),
        "same-tick sub-step must emit zero duplicate AudioCmd"
    );
    assert!(
        !sub_b.entities[0]
            .flipbook
            .expect("flipbook")
            .changed_this_frame,
        "same-tick sub-step must suppress duplicate changed_this_frame"
    );

    assert_eq!(hash_before, sim.state_hash());
}

#[test]
fn mirrored_rotating_entity_preserves_negative_determinant_and_unit_scale_at_half_alpha() {
    let mut sim = SimWorld::builder().build().expect("build SimWorld");
    let mirrored = spawn_entity(
        &mut sim,
        Some("mirrored_spinner"),
        Vec3::new(2.0, 0.0, 0.0),
        Quat::IDENTITY,
        Vec3::new(-1.0, 1.0, 1.0),
    );

    let mut extractor = PresentationExtractor::new();
    let _ = extractor.extract(&sim, 0.0).expect("extract tick 0");

    // Rotate the mirrored entity by 90 degrees around Y while keeping scale.x = -1.0.
    sim.world_mut()
        .insert(
            mirrored,
            Transform3D {
                pos: [4.0, 0.0, 0.0],
                rot: Quat::from_rotation_y(FRAC_PI_2).to_array(),
                scale: [-1.0, 1.0, 1.0],
            },
        )
        .expect("update mirrored entity");
    let _ = sim.step().expect("step to tick 1");

    let frame = extractor.extract(&sim, 0.5).expect("extract at alpha=0.5");
    assert_eq!(frame.entities.len(), 1);

    let mat = frame.entities[0].world_transform.to_mat4();
    assert!(
        mat.is_finite(),
        "interpolated mirrored matrix must not contain NaN or Inf"
    );

    let c0 = mat.x_axis.truncate();
    let c1 = mat.y_axis.truncate();
    let c2 = mat.z_axis.truncate();
    let det = Mat3::from_cols(c0, c1, c2).determinant();

    assert!(
        det < -0.99 && (det - (-1.0)).abs() < 1e-3,
        "mirrored entity must preserve negative determinant -1.0 (got {det})"
    );
    assert!(
        (c0.length() - 1.0).abs() < 1e-3
            && (c1.length() - 1.0).abs() < 1e-3
            && (c2.length() - 1.0).abs() < 1e-3,
        "mirrored entity must preserve unit scale magnitude (lengths: {}, {}, {})",
        c0.length(),
        c1.length(),
        c2.length()
    );
    assert_vec3_approx(
        frame.entities[0].world_transform.translation(),
        Vec3::new(3.0, 0.0, 0.0),
        1e-4,
    );
}

#[test]
fn despawned_and_recycled_entity_ids_are_garbage_collected() {
    let mut sim = SimWorld::builder().build().expect("build SimWorld");
    let old_entity = spawn_entity(
        &mut sim,
        Some("ephemeral"),
        Vec3::new(100.0, 0.0, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    let persistent_entity = spawn_entity(
        &mut sim,
        Some("persistent"),
        Vec3::new(0.0, 1.0, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );

    let mut extractor = PresentationExtractor::new();
    let _ = extractor.extract(&sim, 0.0).expect("extract tick 0");
    assert_eq!(extractor.tracked_entity_count(), 2);

    // Despawn old_entity and advance tick -> history GC must drop tracked_entity_count to 1.
    sim.world_mut()
        .despawn(old_entity)
        .expect("despawn old_entity");
    let _ = sim.step().expect("step to tick 1");
    let f1 = extractor.extract(&sim, 0.5).expect("extract tick 1");
    assert_eq!(extractor.tracked_entity_count(), 1);
    assert_eq!(f1.entities.len(), 1);
    assert_eq!(f1.entities[0].entity, persistent_entity);

    // Spawn a new entity reusing the recycled ECS index with a bumped generation.
    let recycled = spawn_entity(
        &mut sim,
        Some("respawned"),
        Vec3::new(-5.0, 0.0, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    assert_eq!(recycled.index, old_entity.index);
    assert_ne!(recycled.generation, old_entity.generation);

    let _ = sim.step().expect("step to tick 2");
    let f2 = extractor.extract(&sim, 0.5).expect("extract tick 2");
    assert_eq!(extractor.tracked_entity_count(), 2);

    let extracted_recycled = f2
        .entities
        .iter()
        .find(|e| e.entity == recycled)
        .expect("recycled entity must be extracted");
    assert_vec3_approx(
        extracted_recycled.world_transform.translation(),
        Vec3::new(-5.0, 0.0, 0.0),
        1e-4,
    );
    assert_eq!(
        extracted_recycled.prev_world_transform, extracted_recycled.world_transform,
        "recycled EntityId must snap cleanly without inheriting despawned entity history"
    );
}

/// Strips Rust line comments (`//...`), nested block comments (`/*...*/`), string/char literals,
/// and `#[cfg(test)]` items/modules from Rust source so static audits inspect only production code.
fn strip_comments_and_cfg_test(source: &str) -> String {
    let bytes = source.as_bytes();
    let len = bytes.len();

    // Pass 1: strip comments and mask string/char literal bodies (keeping quotes) so comment
    // markers or braces inside literals never confuse #[cfg(test)] item stripping.
    let mut no_comments = String::with_capacity(len);
    let mut i = 0;
    while i < len {
        // Line comment (`//`, `///`, `//!`).
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment (`/* ... */`).
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < len && depth > 0 {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        no_comments.push('\n');
                    }
                    i += 1;
                }
            }
            no_comments.push(' ');
            continue;
        }
        // Raw string literal (`r"..."`, `r#"..."#`, `br#"..."#`).
        if (bytes[i] == b'r' || (bytes[i] == b'b' && i + 1 < len && bytes[i + 1] == b'r'))
            && let Some(end_idx) = skip_raw_string(bytes, i)
        {
            no_comments.push_str("\"\"");
            i = end_idx;
            continue;
        }
        // Normal or byte string literal (`"..."` / `b"..."`).
        if bytes[i] == b'"' || (bytes[i] == b'b' && i + 1 < len && bytes[i + 1] == b'"') {
            i += if bytes[i] == b'b' { 2 } else { 1 };
            while i < len {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            no_comments.push_str("\"\"");
            continue;
        }
        // Char literal (`'x'`, `'\''`, `'\n'`, `b'{'`), avoiding Rust lifetimes (`'a`, `'static`).
        if bytes[i] == b'\''
            && let Some(end_idx) = skip_char_literal(bytes, i)
        {
            no_comments.push_str("' '");
            i = end_idx;
            continue;
        }

        // Copy UTF-8 char intact.
        let ch = source[i..].chars().next().expect("valid UTF-8 char");
        no_comments.push(ch);
        i += ch.len_utf8();
    }

    // Pass 2: remove `#[cfg(test)]` attributes and the item/module immediately following them.
    let mut out = String::with_capacity(no_comments.len());
    let chars: Vec<char> = no_comments.chars().collect();
    let n = chars.len();
    let mut idx = 0;

    while idx < n {
        if let Some(after_attr) = match_cfg_test_attr(&chars, idx) {
            idx = skip_annotated_item(&chars, after_attr);
            continue;
        }
        out.push(chars[idx]);
        idx += 1;
    }

    out
}

fn skip_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut j = start;
    if bytes[j] == b'b' {
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'r' {
        return None;
    }
    j += 1;
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'"' {
        return None;
    }
    j += 1;
    while j < bytes.len() {
        if bytes[j] == b'"' {
            let mut k = 0;
            while k < hashes && j + 1 + k < bytes.len() && bytes[j + 1 + k] == b'#' {
                k += 1;
            }
            if k == hashes {
                return Some(j + 1 + hashes);
            }
        }
        j += 1;
    }
    Some(bytes.len())
}

fn skip_char_literal(bytes: &[u8], start: usize) -> Option<usize> {
    if start + 2 >= bytes.len() {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        let mut j = start + 2;
        while j < bytes.len() && j < start + 12 {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            j += 1;
        }
        None
    } else if bytes[start + 2] == b'\'' {
        Some(start + 3)
    } else {
        None
    }
}

fn match_cfg_test_attr(chars: &[char], start: usize) -> Option<usize> {
    if chars[start] != '#' {
        return None;
    }
    let mut j = start + 1;
    while j < chars.len() && chars[j].is_whitespace() {
        j += 1;
    }
    if j >= chars.len() || chars[j] != '[' {
        return None;
    }
    let mut depth = 1usize;
    j += 1;
    let content_start = j;
    while j < chars.len() && depth > 0 {
        match chars[j] {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ => {}
        }
        j += 1;
    }
    if depth != 0 {
        return None;
    }
    let attr_inner: String = chars[content_start..j - 1]
        .iter()
        .filter(|c| !c.is_whitespace())
        .collect();
    if attr_inner == "cfg(test)" {
        Some(j)
    } else {
        None
    }
}

fn skip_annotated_item(chars: &[char], mut idx: usize) -> usize {
    let n = chars.len();
    loop {
        while idx < n && chars[idx].is_whitespace() {
            idx += 1;
        }
        // Skip any stacked attributes (`#[allow(...)]`, etc.) on the same test item.
        if idx < n && chars[idx] == '#' {
            idx += 1;
            while idx < n && chars[idx].is_whitespace() {
                idx += 1;
            }
            if idx < n && chars[idx] == '[' {
                let mut depth = 1usize;
                idx += 1;
                while idx < n && depth > 0 {
                    match chars[idx] {
                        '[' => depth += 1,
                        ']' => depth -= 1,
                        _ => {}
                    }
                    idx += 1;
                }
                continue;
            }
        }
        break;
    }

    // Advance until either the item's `{ ... }` block closes or a top-level `;` terminates it.
    let mut brace_depth = 0usize;
    while idx < n {
        match chars[idx] {
            '{' => {
                brace_depth += 1;
                idx += 1;
            }
            '}' => {
                idx += 1;
                if brace_depth > 0 {
                    brace_depth -= 1;
                    if brace_depth == 0 {
                        return idx;
                    }
                }
            }
            ';' if brace_depth == 0 => {
                return idx + 1;
            }
            _ => {
                idx += 1;
            }
        }
    }
    idx
}

fn contains_forbidden_mut_sim_borrow(production_code: &str) -> Option<&'static str> {
    // Collapse consecutive whitespace to single spaces and normalize `& mut` -> `&mut`
    // and `&'a mut` -> `&mut`.
    let mut normalized = String::with_capacity(production_code.len());
    let mut prev_space = false;
    for ch in production_code.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }

    let bytes = normalized.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let mut rest = normalized[i + 1..].trim_start();
            // Skip optional lifetime token (`'a `, `'static `).
            if let Some(after_quote) = rest.strip_prefix('\'') {
                let lt_len = after_quote
                    .find(|c: char| !c.is_alphanumeric() && c != '_')
                    .unwrap_or(after_quote.len());
                rest = after_quote[lt_len..].trim_start();
            }
            if let Some(after_mut) = rest.strip_prefix("mut")
                && after_mut.starts_with(|c: char| c.is_whitespace())
            {
                let ty = after_mut.trim_start();
                for (pattern, label) in [
                    ("SimWorld", "&mut SimWorld"),
                    ("tethys_sim::SimWorld", "&mut tethys_sim::SimWorld"),
                    ("World", "&mut World"),
                    ("tethys_ecs::World", "&mut tethys_ecs::World"),
                ] {
                    if let Some(tail) = ty.strip_prefix(pattern) {
                        let boundary = tail.is_empty()
                            || !tail
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_alphanumeric() || c == '_');
                        if boundary {
                            return Some(label);
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read src directory")
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();

    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn static_source_audit_forbids_mutable_sim_world_borrows_in_production_src() {
    // Self-check the auditor to prevent vacuous passes.
    let positive_sim = strip_comments_and_cfg_test("pub fn bad(sim: &mut SimWorld) {}");
    assert_eq!(
        contains_forbidden_mut_sim_borrow(&positive_sim),
        Some("&mut SimWorld")
    );
    let positive_world = strip_comments_and_cfg_test("pub fn bad(w: &'a mut World) {}");
    assert_eq!(
        contains_forbidden_mut_sim_borrow(&positive_world),
        Some("&mut World")
    );
    let ignored_comment_and_test = strip_comments_and_cfg_test(
        r#"
        //! Never takes &mut SimWorld or &mut World.
        /* Nested /* &mut SimWorld */ block comment &mut World */
        pub fn ok(sim: &SimWorld) {}
        #[cfg(test)]
        mod tests {
            fn helper(sim: &mut SimWorld, w: &mut World) {}
        }
        "#,
    );
    assert_eq!(
        contains_forbidden_mut_sim_borrow(&ignored_comment_and_test),
        None
    );

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut rs_files = Vec::new();
    collect_rs_files(&src_dir, &mut rs_files);
    assert!(
        !rs_files.is_empty(),
        "expected production .rs files under {}",
        src_dir.display()
    );

    let mut violations = Vec::new();
    for file in &rs_files {
        let content = fs::read_to_string(file).expect("read source file");
        let prod_only = strip_comments_and_cfg_test(&content);
        if let Some(found) = contains_forbidden_mut_sim_borrow(&prod_only) {
            violations.push(format!("{}: found forbidden `{found}`", file.display()));
        }
    }

    assert!(
        violations.is_empty(),
        "Read-only Presentation Plane contract violated in crates/tethys-render/src/:\n{}",
        violations.join("\n")
    );
}
