//! Pure, deterministic phase-anchored flipbook frame selection and clip-hash validation shared
//! across presentation consumers (`tethys-player`, `tethys-mcp`).

use std::collections::BTreeMap;

use tethys_assets::{CookedAtlas, CookedFlipbook};
use tethys_sim::{FlipbookState, flipbook_clip_id};
use thiserror::Error;

/// Resolved deterministic sprite UV rectangle and frame pixel dimensions produced by phase-anchored
/// flipbook or static atlas frame selection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedSpriteUv {
    /// Normalized `[u_min, v_min, u_max, v_max]` UV rectangle in the bound sprite atlas.
    pub uv_rect: [f32; 4],
    /// Selected sprite frame width in pixels.
    pub frame_width: u32,
    /// Selected sprite frame height in pixels.
    pub frame_height: u32,
    /// Selected sprite index within [`CookedAtlas::sprites`].
    pub sprite_index: u32,
}

/// Deterministic validation or selection failure returned by [`validate_flipbook_clip_hashes`] and
/// [`select_flipbook_frame`].
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum FlipbookSelectError {
    /// A flipbook tag name resolved to the reserved empty `clip_hash == 0`.
    #[error("flipbook tag '{tag}' resolved to reserved empty clip_hash 0")]
    ReservedEmptyClipHash {
        /// Tag name that hashed to `0`.
        tag: String,
    },
    /// Two flipbook tags hashed to the same 32-bit [`flipbook_clip_id`].
    #[error(
        "duplicate 32-bit flipbook clip hash 0x{hash:08x} between tags '{first_tag}' and '{second_tag}'"
    )]
    DuplicateClipHash {
        /// Colliding 32-bit clip hash.
        hash: u32,
        /// Earlier tag name with this hash.
        first_tag: String,
        /// Later tag name with this hash.
        second_tag: String,
    },
    /// The selected flipbook frame references a sprite index outside [`CookedAtlas::sprites`].
    #[error(
        "flipbook tag '{tag}' references sprite_index {sprite_index} out of bounds for atlas ({atlas_len} sprites)"
    )]
    SpriteIndexOutOfBounds {
        /// Flipbook tag containing the invalid frame reference.
        tag: String,
        /// Out-of-bounds sprite index.
        sprite_index: u32,
        /// Number of sprites available in the atlas.
        atlas_len: usize,
    },
}

/// Validates that every tag in `flipbook.tags` hashes to a non-zero, strictly distinct 32-bit
/// [`flipbook_clip_id`] identifier.
///
/// Returns `Err(FlipbookSelectError)` if any tag produces `0` or if two tags collide on the same
/// 32-bit clip hash so runtime playback never silently picks the wrong tag.
pub fn validate_flipbook_clip_hashes(flipbook: &CookedFlipbook) -> Result<(), FlipbookSelectError> {
    let mut seen: BTreeMap<u32, &str> = BTreeMap::new();
    for tag in &flipbook.tags {
        let hash = flipbook_clip_id(&tag.name);
        if hash == 0 {
            return Err(FlipbookSelectError::ReservedEmptyClipHash {
                tag: tag.name.clone(),
            });
        }
        if let Some(prev) = seen.insert(hash, tag.name.as_str()) {
            return Err(FlipbookSelectError::DuplicateClipHash {
                hash,
                first_tag: prev.to_owned(),
                second_tag: tag.name.clone(),
            });
        }
    }
    Ok(())
}

/// Pure, phase-anchored flipbook frame resolver over `(flipbook, atlas, flipbook_state, anim_clip,
/// tick)`.
///
/// Rejects flipbooks with duplicate 32-bit clip hashes via [`validate_flipbook_clip_hashes`].
pub fn select_flipbook_frame(
    flipbook: &CookedFlipbook,
    atlas: &CookedAtlas,
    flipbook_state: Option<FlipbookState>,
    anim_clip: Option<&str>,
    tick: u64,
) -> Result<Option<ResolvedSpriteUv>, FlipbookSelectError> {
    validate_flipbook_clip_hashes(flipbook)?;

    let selected_tag = flipbook_state
        .filter(|s| s.clip_hash != 0)
        .and_then(|s| {
            flipbook
                .tags
                .iter()
                .find(|tag| flipbook_clip_id(&tag.name) == s.clip_hash)
        })
        .or_else(|| {
            anim_clip.and_then(|clip_name| {
                let trimmed = clip_name.trim();
                flipbook
                    .tags
                    .iter()
                    .find(|tag| tag.name == clip_name || tag.name.trim() == trimmed)
            })
        })
        .or_else(|| flipbook.tags.first());

    let Some(tag) = selected_tag else {
        return Ok(None);
    };
    if tag.frames.is_empty() {
        return Ok(None);
    }

    let start_tick = flipbook_state.map_or(0, |s| s.start_tick);
    let elapsed = tick.saturating_sub(start_tick);
    let total_ticks: u64 = tag
        .frames
        .iter()
        .map(|fr| u64::from(fr.duration_ticks_60hz.max(1)))
        .sum();
    if total_ticks == 0 {
        return Ok(None);
    }

    let selected_frame = if !tag.looping && elapsed >= total_ticks {
        tag.frames
            .last()
            .expect("non-empty flipbook tag frames checked above")
    } else {
        let target = if tag.looping {
            elapsed % total_ticks
        } else {
            elapsed
        };
        let mut accum: u64 = 0;
        let mut chosen = tag
            .frames
            .last()
            .expect("non-empty flipbook tag frames checked above");
        for fr in &tag.frames {
            let dur = u64::from(fr.duration_ticks_60hz.max(1));
            if target < accum.saturating_add(dur) {
                chosen = fr;
                break;
            }
            accum = accum.saturating_add(dur);
        }
        chosen
    };

    let idx = selected_frame.sprite_index as usize;
    let sprite =
        atlas
            .sprites
            .get(idx)
            .ok_or_else(|| FlipbookSelectError::SpriteIndexOutOfBounds {
                tag: tag.name.clone(),
                sprite_index: selected_frame.sprite_index,
                atlas_len: atlas.sprites.len(),
            })?;

    Ok(Some(ResolvedSpriteUv {
        uv_rect: [
            sprite.uv_min[0],
            sprite.uv_min[1],
            sprite.uv_max[0],
            sprite.uv_max[1],
        ],
        frame_width: sprite.w,
        frame_height: sprite.h,
        sprite_index: selected_frame.sprite_index,
    }))
}
