//! Pure Simulation-Plane deterministic animation assets, minimal-chain socket skeletons,
//! fixed-point playback, and `SimPhase::AnimationTick` execution.
//!
//! Zero dependency on `tethys-assets` or `tethys-render`.

pub mod clip;
pub mod skeleton;
pub mod system;

use std::collections::BTreeMap;
use std::sync::Arc;

use tethys_core::math::canonical_f32_bits;

pub use clip::{
    AnimChannel, AnimClip, AnimInterpolation, AnimMarker, AnimTargetProperty, Q16_ONE,
    SimAnimChannel, SimAnimInterpolation, SimAnimMarker, SimAnimProperty,
};
pub use skeleton::{SimJoint, SimJointIbmInput, SimSkeleton, SocketChain};
pub use system::{socket_world_transform, step_animation_tick};

use crate::components::anim_clip_id;
use crate::error::{SimError, SimResult};

/// Immutable simulation-plane registry of [`AnimClip`]s and [`SimSkeleton`]s shared across
/// [`crate::SimWorld`] ticks and rollbacks via `Arc<AnimLibrary>`.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimLibrary {
    clips: BTreeMap<u32, AnimClip>,
    clip_channel_maps: BTreeMap<u32, BTreeMap<u32, [Option<usize>; 3]>>,
    skeletons: BTreeMap<u32, SimSkeleton>,
    library_hash: [u8; 32],
}

impl Default for AnimLibrary {
    fn default() -> Self {
        Self::empty()
    }
}

impl AnimLibrary {
    /// Creates an empty [`AnimLibrary`].
    pub fn empty() -> Self {
        let clips = BTreeMap::new();
        let skeletons = BTreeMap::new();
        let library_hash = compute_library_hash(&skeletons, &clips);
        Self {
            clips,
            clip_channel_maps: BTreeMap::new(),
            skeletons,
            library_hash,
        }
    }

    /// Returns a fresh [`AnimLibraryBuilder`] for assembling a validated immutable library.
    pub fn builder() -> AnimLibraryBuilder {
        AnimLibraryBuilder::new()
    }

    /// Returns `true` if the library contains neither clips nor skeletons.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty() && self.skeletons.is_empty()
    }

    /// Looks up an [`AnimClip`] by its deterministic 32-bit clip handle.
    #[inline]
    pub fn clip(&self, handle: u32) -> Option<&AnimClip> {
        self.clips.get(&handle)
    }

    /// Looks up an [`AnimClip`] by name via [`anim_clip_id`].
    #[inline]
    pub fn clip_by_name(&self, name: &str) -> Option<&AnimClip> {
        self.clips.get(&anim_clip_id(name))
    }

    /// Looks up a [`SimSkeleton`] by its unique 32-bit identifier.
    #[inline]
    pub fn skeleton(&self, id: u32) -> Option<&SimSkeleton> {
        self.skeletons.get(&id)
    }

    /// Returns all registered clips keyed by handle in ascending canonical order.
    #[inline]
    pub fn clips(&self) -> &BTreeMap<u32, AnimClip> {
        &self.clips
    }

    /// Returns all registered skeletons keyed by ID in ascending canonical order.
    #[inline]
    pub fn skeletons(&self) -> &BTreeMap<u32, SimSkeleton> {
        &self.skeletons
    }

    /// Returns the deterministic 256-bit BLAKE3 digest of all skeletons and clips in this library.
    #[inline]
    pub const fn library_hash(&self) -> &[u8; 32] {
        &self.library_hash
    }

    #[inline]
    pub(crate) fn clip_channel_map(
        &self,
        handle: u32,
    ) -> Option<&BTreeMap<u32, [Option<usize>; 3]>> {
        self.clip_channel_maps.get(&handle)
    }
}

/// Ergonomic validating builder for immutable [`AnimLibrary`] instances.
#[derive(Clone, Debug, Default)]
pub struct AnimLibraryBuilder {
    clips: BTreeMap<u32, AnimClip>,
    skeletons: BTreeMap<u32, SimSkeleton>,
}

impl AnimLibraryBuilder {
    /// Creates an empty [`AnimLibraryBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a validated [`SimSkeleton`], rejecting duplicate skeleton IDs.
    pub fn add_skeleton(&mut self, skeleton: SimSkeleton) -> SimResult<&mut Self> {
        let id = skeleton.id();
        if self.skeletons.contains_key(&id) {
            return Err(SimError::InvalidAnimation {
                reason: format!(
                    "duplicate SimSkeleton id {id} ('{}') in AnimLibrary",
                    skeleton.name()
                ),
            });
        }
        self.skeletons.insert(id, skeleton);
        Ok(self)
    }

    /// Validates, normalizes, and inserts an [`AnimClip`], rejecting duplicate clip handles.
    pub fn add_clip(&mut self, mut clip: AnimClip) -> SimResult<&mut Self> {
        clip.validate_and_normalize()?;
        let handle = clip.handle;
        if self.clips.contains_key(&handle) {
            return Err(SimError::InvalidAnimation {
                reason: format!(
                    "duplicate AnimClip handle 0x{handle:08x} ('{}') in AnimLibrary",
                    clip.name
                ),
            });
        }
        self.clips.insert(handle, clip);
        Ok(self)
    }

    /// Finalizes the [`AnimLibrary`], verifying every clip's `skeleton_id` reference (if set),
    /// building per-joint channel lookup tables, and computing the canonical BLAKE3 library hash.
    pub fn build(self) -> SimResult<AnimLibrary> {
        let mut clip_channel_maps = BTreeMap::new();
        for (&handle, clip) in &self.clips {
            if let Some(skel_id) = clip.skeleton_id {
                if !self.skeletons.contains_key(&skel_id) {
                    return Err(SimError::InvalidAnimation {
                        reason: format!(
                            "AnimClip '{}' references unknown skeleton_id {skel_id}",
                            clip.name
                        ),
                    });
                }
            }
            let mut per_joint: BTreeMap<u32, [Option<usize>; 3]> = BTreeMap::new();
            for (ch_idx, ch) in clip.channels.iter().enumerate() {
                let entry = per_joint
                    .entry(ch.joint_index)
                    .or_insert([None, None, None]);
                entry[ch.property.slot_index()] = Some(ch_idx);
            }
            clip_channel_maps.insert(handle, per_joint);
        }

        let library_hash = compute_library_hash(&self.skeletons, &self.clips);
        Ok(AnimLibrary {
            clips: self.clips,
            clip_channel_maps,
            skeletons: self.skeletons,
            library_hash,
        })
    }

    /// Finalizes the [`AnimLibrary`] wrapped in an [`Arc`].
    pub fn build_arc(self) -> SimResult<Arc<AnimLibrary>> {
        Ok(Arc::new(self.build()?))
    }
}

fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn compute_library_hash(
    skeletons: &BTreeMap<u32, SimSkeleton>,
    clips: &BTreeMap<u32, AnimClip>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"tethys.sim.anim_library.v1");

    hasher.update(&(skeletons.len() as u64).to_le_bytes());
    for (&id, skel) in skeletons {
        hasher.update(&id.to_le_bytes());
        hash_str(&mut hasher, skel.name());
        hasher.update(&(skel.joints().len() as u64).to_le_bytes());
        for joint in skel.joints() {
            hash_str(&mut hasher, &joint.name);
            match joint.parent {
                Some(p) => {
                    hasher.update(&[1u8]);
                    hasher.update(&p.to_le_bytes());
                }
                None => {
                    hasher.update(&[0u8]);
                }
            }
            for &v in &joint.rest_translation {
                hasher.update(&canonical_f32_bits(v).to_le_bytes());
            }
            for &v in &joint.rest_rotation {
                hasher.update(&canonical_f32_bits(v).to_le_bytes());
            }
            for &v in &joint.rest_scale {
                hasher.update(&canonical_f32_bits(v).to_le_bytes());
            }
            hasher.update(&[u8::from(joint.is_socket)]);
            hasher.update(&joint.socket_id.to_le_bytes());
        }
    }

    hasher.update(&(clips.len() as u64).to_le_bytes());
    for (&handle, clip) in clips {
        hasher.update(&handle.to_le_bytes());
        hash_str(&mut hasher, &clip.name);
        hasher.update(&clip.duration_ticks.to_le_bytes());
        hasher.update(&canonical_f32_bits(clip.duration_s).to_le_bytes());
        hasher.update(&[u8::from(clip.looping)]);
        match clip.skeleton_id {
            Some(sid) => {
                hasher.update(&[1u8]);
                hasher.update(&sid.to_le_bytes());
            }
            None => {
                hasher.update(&[0u8]);
            }
        }
        hasher.update(&(clip.markers.len() as u64).to_le_bytes());
        for marker in &clip.markers {
            hasher.update(&marker.tick.to_le_bytes());
            hasher.update(&marker.event_id.to_le_bytes());
            hash_str(&mut hasher, &marker.name);
        }
        hasher.update(&(clip.channels.len() as u64).to_le_bytes());
        for ch in &clip.channels {
            hasher.update(&ch.joint_index.to_le_bytes());
            hasher.update(&[ch.property.as_u8()]);
            hasher.update(&[ch.interpolation.as_u8()]);
            hasher.update(&(ch.times_s.len() as u64).to_le_bytes());
            for &t in &ch.times_s {
                hasher.update(&canonical_f32_bits(t).to_le_bytes());
            }
            hasher.update(&(ch.values.len() as u64).to_le_bytes());
            for &v in &ch.values {
                hasher.update(&canonical_f32_bits(v).to_le_bytes());
            }
        }
    }

    *hasher.finalize().as_bytes()
}
