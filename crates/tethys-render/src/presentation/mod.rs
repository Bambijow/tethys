//! Read-only simulation-to-presentation snapshot extraction and interpolation contracts.

pub mod extractor;
pub mod flipbook;
pub mod frame;

pub use extractor::{PresentationExtractor, decompose_signed_trs, interpolate_global_transform};
pub use flipbook::{
    FlipbookSelectError, ResolvedSpriteUv, select_flipbook_frame, validate_flipbook_clip_hashes,
};
pub use frame::{
    AlphaMode, AnimationPoseRef, AnimationPoseTag, AtlasTag, AudioCmd, BillboardMode,
    DirectionalLight, ExtractedEntity, FlipbookRenderState, FlipbookTag, MaterialTag, MeshTag,
    NineSliceInsets, PresentationAuxInputs, PresentationFrame, PunctualLight, PunctualLightKind,
    RenderEnvironment, RenderMaterial, ShaderTag, ShadingModel, SkeletonTag, SoundTag,
    SpriteCardInstance, TextureTag, UiRenderPrimitive, UiVisualStyle, sort_punctual_lights,
    sort_sprite_cards, validate_ui_scale_factor,
};
