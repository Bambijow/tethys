//! Read-only simulation-to-presentation snapshot extraction and interpolation contracts.

pub mod extractor;
pub mod frame;

pub use extractor::{PresentationExtractor, decompose_signed_trs, interpolate_global_transform};
pub use frame::{
    AnimationPoseRef, AnimationPoseTag, AudioCmd, ExtractedEntity, FlipbookRenderState,
    FlipbookTag, MaterialTag, MeshTag, PresentationAuxInputs, PresentationFrame, SoundTag,
    UiRenderPrimitive,
};
