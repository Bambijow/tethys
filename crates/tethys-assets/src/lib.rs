//! Asset quarantine, semantic ingestion, scale/winding-aware cooked binary codecs, two-tier
//! racy-clean BLAKE3 cache, compact `< 250`-token `AssetManifest` + Draft 2020-12 JSON Schema,
//! and runtime `AssetCatalog` for Tethys (`RFC-005`).
//!
//! # Feature Split
//! - `default = ["ingest"]`: enables dev/build-time asset quarantine (`gltf`, `png`, `flate2`,
//!   `hound`, `lewton`, `base64`, `zstd`, `rayon`) under [`ingest`] and [`pipeline`].
//! - `ktx2-zstd`: enables lightweight runtime Zstd supercompressed KTX2 decoding
//!   ([`decode_ktx2_zstd_to_uncompressed`]) without pulling heavy ingest dependencies.
//! - `--no-default-features`: links only the lightweight standalone runtime loader (`cooked`,
//!   `qoa`, `manifest`, `schema`, `options`, `cache`, `catalog`, `error`).

#![deny(missing_docs)]

pub mod cache;
pub mod catalog;
pub mod cooked;
pub mod error;
#[cfg(feature = "ingest")]
pub mod ingest;
pub mod manifest;
pub mod options;
#[cfg(feature = "ingest")]
pub mod pipeline;
pub mod qoa;
pub mod schema;

pub use cache::{
    AssetCache, CachedAssetRecord, SourceHashResolution, StatIndex, StatIndexEntry,
    atomic_write_bytes, blake3_bytes_tag, compute_composite_cache_key,
};
pub use catalog::{
    AssetCatalog, CatalogEntry, MAX_CATALOG_AXIS_SCALE, SCALE_QUANTIZATION_FACTOR,
    quantize_world_scale,
};
#[cfg(feature = "ktx2-zstd")]
pub use cooked::decode_ktx2_zstd_to_uncompressed;
pub use cooked::{
    AnimChannelTrack, AnimInterpolation, AnimMarker, AnimTargetProperty, AtlasSpriteEntry,
    AudioEncoding, CANONICAL_AUDIO_SAMPLE_RATE, COOKED_FORMAT_VERSION, COOKED_HEADER_BYTES,
    CookedAnimClip, CookedAnimSet, CookedAtlas, CookedAudio, CookedCollider, CookedColliderShape,
    CookedFlipbook, CookedJoint, CookedMesh, CookedMeshLod, CookedMeshSdf, CookedSkeleton,
    CookedSubmesh, CookedVertex, FlipbookFrame, FlipbookTag, KTX2_IDENTIFIER,
    KTX2_SUPERCOMPRESSION_BASIS_LZ, KTX2_SUPERCOMPRESSION_NONE, KTX2_SUPERCOMPRESSION_ZSTD,
    Ktx2HeaderSummary, MAX_COOKED_BYTES, MAX_HULLS, MAX_MESH_LODS,
    MAX_RUNTIME_DECODED_AUDIO_FRAMES, MAX_RUNTIME_DECODED_AUDIO_SAMPLES,
    MAX_RUNTIME_DECODED_STEREO_BYTES, MAX_SDF_AXIS_DIM, MAX_SDF_VOXELS, MAX_STR_VEC_ITEMS,
    MIN_COLLIDER_AXIS_SCALE, MIN_SDF_AXIS_DIM, PrimitiveColliderShape, TANIM_MAGIC, TATLAS_MAGIC,
    TAUDIO_MAGIC, TCOL_MAGIC, TFLIPBOOK_MAGIC, TMESH_MAGIC, TSDF_MAGIC, TSKEL_MAGIC,
    UNIFORM_COLLIDER_SCALE_TOLERANCE, decode_packed_u32_snorm, dequantize_snorm16_unit,
    quantize_distance_snorm16,
};
pub use error::{AssetError, AssetErrorCode, AssetResult};
#[cfg(feature = "ingest")]
pub use ingest::{CookedAssetArtifacts, IngestContext, IngestFormatResult, SourceAssetFormat};
pub use manifest::{
    AnimMarkerManifest, AnimationManifest, AssetKind, AssetManifest, AssetWarning,
    AssetWarningCode, AudioManifest, Bounds3M, ColliderManifest, CookQuality, LodSummary,
    MANIFEST_TARGET_MAX_TOKENS, SkeletonManifest, SpriteManifest, SpriteTagManifest,
    TextureManifest, estimate_json_tokens, estimate_manifest_tokens,
};
pub use options::{
    AssetProjectProfile, ColliderMode, DEFAULT_VHACD_MAX_HULLS, INGEST_PIPELINE_VERSION,
    IngestOptions, MAX_ASSET_PATH_LEN, MAX_SYMBOL_IDENTIFIER_LEN, MAX_VHACD_HULLS_LIMIT,
    MIN_IMPORT_SCALE_OVERRIDE, TextureColorSpace, TextureFilter, normalize_and_validate_asset_path,
    sidecar_import_path, validate_symbol_identifier,
};
#[cfg(feature = "ingest")]
pub use pipeline::AssetPipeline;
pub use qoa::{
    QOA_FRAME_HEADER_BYTES, QOA_FRAME_SAMPLES, QOA_HEADER_BYTES, QOA_MAGIC, QOA_SLICE_LEN,
    QOA_SLICES_PER_FULL_FRAME, decode_qoa_frame_at, decode_qoa_samples,
    decode_qoa_samples_with_max, qoa_frame_byte_size, qoa_seek_frame_offset,
};
pub use schema::{
    DRAFT_2020_12_SCHEMA_URI, IMPORT_OPTIONS_JSON_SCHEMA, MANIFEST_JSON_SCHEMA,
    import_options_json_schema_value, is_valid_blake3_hash_tag, manifest_json_schema_value,
    validate_import_options_json, validate_manifest_json,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_NONCE: AtomicU64 = AtomicU64::new(0);

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            let pid = std::process::id();
            let n = TEST_DIR_NONCE.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("tethys_assets_test_{prefix}_{pid}_{n}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn path_and_symbol_hygiene_contracts() {
        assert_eq!(
            normalize_and_validate_asset_path("././characters\\knight.glb").unwrap(),
            "characters/knight.glb"
        );
        assert_eq!(
            normalize_and_validate_asset_path(".\\audio\\hit_01.wav").unwrap(),
            "audio/hit_01.wav"
        );

        for invalid in [
            "",
            ".",
            "./",
            "./.",
            "..",
            "../secret.glb",
            "a/../b.glb",
            "a/./b.glb",
            "/abs/path.glb",
            "\\abs\\path.glb",
            "trailing/",
            "a//b.glb",
            ".//b.glb",
            "C:/knight.glb",
            "http:knight.glb",
            "bad\0null.glb",
            "bad\nline.glb",
        ] {
            let err = normalize_and_validate_asset_path(invalid).unwrap_err();
            assert_eq!(
                err.code(),
                "ERR_ASSET_INVALID_PATH",
                "expected '{invalid}' to fail with ERR_ASSET_INVALID_PATH"
            );
        }

        // Symbol identifiers MUST allow `:` and `|` for glTF rig/bone/socket/clip/slot names!
        for valid_sym in [
            "mixamorig:RightHand",
            "arm|wrist",
            "Armature|Slash_01",
            "Material.001",
            "hand_r",
            "*",
        ] {
            validate_symbol_identifier(valid_sym).unwrap();
        }
        let max_sym = "b".repeat(MAX_SYMBOL_IDENTIFIER_LEN);
        validate_symbol_identifier(&max_sym).unwrap();

        let too_long_sym = "b".repeat(MAX_SYMBOL_IDENTIFIER_LEN + 1);
        for bad_sym in [
            "",
            &too_long_sym,
            "bone\0null",
            "clip\nname",
            "slot\x7fname",
        ] {
            let err = validate_symbol_identifier(bad_sym).unwrap_err();
            assert_eq!(err.code(), "ERR_ASSET_INVALID_IDENTIFIER");
        }
    }

    #[test]
    fn cooked_binary_round_trips_and_corrupt_oversized_header_rejection() {
        // 1. CookedMesh (.tmesh) with -0.0 canonicalization
        let mesh = CookedMesh {
            lods: vec![
                CookedMeshLod {
                    level: 0,
                    vertices: vec![
                        CookedVertex {
                            pos: [-0.0, 1.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [0.0, -0.0],
                            joints: Some([0, 1, 0, 0]),
                            weights: Some([0.75, 0.25, 0.0, 0.0]),
                        },
                        CookedVertex {
                            pos: [1.0, 0.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [1.0, 0.0],
                            joints: Some([0, 1, 0, 0]),
                            weights: Some([0.5, 0.5, 0.0, 0.0]),
                        },
                        CookedVertex {
                            pos: [0.0, 0.0, 1.0],
                            normal: [0.0, 1.0, 0.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [0.0, 1.0],
                            joints: Some([0, 0, 0, 0]),
                            weights: Some([1.0, 0.0, 0.0, 0.0]),
                        },
                    ],
                    indices: vec![0, 1, 2],
                    submeshes: vec![CookedSubmesh {
                        material: "armor_steel".to_owned(),
                        first_index: 0,
                        index_count: 3,
                    }],
                },
                CookedMeshLod {
                    level: 1,
                    vertices: vec![
                        CookedVertex {
                            pos: [0.0, 1.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [0.0, 0.0],
                            joints: None,
                            weights: None,
                        },
                        CookedVertex {
                            pos: [1.0, 0.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [1.0, 0.0],
                            joints: None,
                            weights: None,
                        },
                        CookedVertex {
                            pos: [0.0, 0.0, 1.0],
                            normal: [0.0, 1.0, 0.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [0.0, 1.0],
                            joints: None,
                            weights: None,
                        },
                    ],
                    indices: vec![0, 1, 2],
                    submeshes: vec![CookedSubmesh {
                        material: "armor_steel".to_owned(),
                        first_index: 0,
                        index_count: 3,
                    }],
                },
            ],
            materials: vec!["armor_steel".to_owned()],
            bounds_min: [-0.0, 0.0, 0.0],
            bounds_max: [1.0, 1.0, 1.0],
        };
        let mesh_bytes = mesh.encode_bytes().unwrap();
        assert_eq!(&mesh_bytes[..4], &TMESH_MAGIC);
        let mesh_rt = CookedMesh::decode_bytes(&mesh_bytes).unwrap();
        assert_eq!(mesh_rt.bounds_min[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            mesh_rt.lods[0].vertices[0].pos[0].to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(mesh_rt.lods.len(), 2);

        // NaN float rejection on encode
        let mut nan_mesh = mesh_rt.clone();
        nan_mesh.bounds_max[1] = f32::NAN;
        assert_eq!(
            nan_mesh.encode_bytes().unwrap_err().code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        // 2. CookedSkeleton (.tskel)
        let skel = CookedSkeleton {
            joints: vec![
                CookedJoint {
                    name: "root".to_owned(),
                    parent: None,
                    inverse_bind_matrix: [
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    is_socket: true,
                },
                CookedJoint {
                    name: "mixamorig:RightHand".to_owned(),
                    parent: Some(0),
                    inverse_bind_matrix: [
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.4, -1.1,
                        0.0, 1.0,
                    ],
                    is_socket: true,
                },
            ],
            sockets: vec!["root".to_owned(), "mixamorig:RightHand".to_owned()],
            hierarchy_compact: "root>mixamorig:RightHand".to_owned(),
        };
        let skel_bytes = skel.encode_bytes().unwrap();
        assert_eq!(&skel_bytes[..4], &TSKEL_MAGIC);
        assert_eq!(CookedSkeleton::decode_bytes(&skel_bytes).unwrap(), skel);

        // 3. CookedAnimSet (.tanim)
        let anim = CookedAnimSet {
            clips: vec![CookedAnimClip {
                name: "Armature|Slash_01".to_owned(),
                duration_s: 0.45,
                ticks_60hz: 27,
                looping: false,
                markers: vec![
                    AnimMarker {
                        name: "hitbox_open".to_owned(),
                        tick: 9,
                    },
                    AnimMarker {
                        name: "hitbox_close".to_owned(),
                        tick: 16,
                    },
                ],
                channels: vec![AnimChannelTrack {
                    joint_index: 1,
                    property: AnimTargetProperty::Translation,
                    interpolation: AnimInterpolation::Linear,
                    times_s: vec![0.0, 0.45],
                    values: vec![0.0, 1.0, 0.0, 0.2, 1.1, 0.0],
                }],
            }],
        };
        let anim_bytes = anim.encode_bytes().unwrap();
        assert_eq!(&anim_bytes[..4], &TANIM_MAGIC);
        assert_eq!(CookedAnimSet::decode_bytes(&anim_bytes).unwrap(), anim);

        // 4. CookedCollider (.tcol) across all variants + file I/O
        let dir = TempTestDir::new("cooked_roundtrip");
        let colliders = [
            CookedCollider {
                shape: CookedColliderShape::None,
            },
            CookedCollider {
                shape: CookedColliderShape::TriMeshStatic {
                    vertices: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
                    indices: vec![[0, 2, 1]],
                },
            },
            CookedCollider {
                shape: CookedColliderShape::ConvexHull {
                    points: vec![
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                },
            },
            CookedCollider {
                shape: CookedColliderShape::CompoundVhacd {
                    hulls: vec![vec![
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]],
                    volumetric_error_ratio: 0.025,
                },
            },
            CookedCollider {
                shape: CookedColliderShape::PrimitiveFit(PrimitiveColliderShape::CapsuleY {
                    radius: 0.35,
                    half_height: 0.56,
                    center: [0.0, 0.91, 0.0],
                }),
            },
        ];
        for (i, col) in colliders.iter().enumerate() {
            let p = dir.path().join(format!("c_{i}.tcol"));
            col.write_to_file(&p).unwrap();
            let loaded = CookedCollider::read_from_file(&p).unwrap();
            assert_eq!(&loaded, col);
        }

        // 5. CookedAtlas (.tatlas)
        let atlas = CookedAtlas {
            width: 128,
            height: 64,
            padding: 2,
            channels: vec!["albedo".to_owned(), "normal".to_owned()],
            sprites: vec![AtlasSpriteEntry {
                name: "hero_0".to_owned(),
                x: 2,
                y: 2,
                w: 32,
                h: 32,
                pivot_px: [16.0, 32.0],
                uv_min: [2.0 / 128.0, 2.0 / 64.0],
                uv_max: [34.0 / 128.0, 34.0 / 64.0],
            }],
        };
        let atlas_bytes = atlas.encode_bytes().unwrap();
        assert_eq!(&atlas_bytes[..4], &TATLAS_MAGIC);
        assert_eq!(CookedAtlas::decode_bytes(&atlas_bytes).unwrap(), atlas);

        // 6. CookedFlipbook (.tflipbook)
        let flipbook = CookedFlipbook {
            atlas_ref: ".tethys/cooked/b3_0123456789abcdef/hero.tatlas".to_owned(),
            tags: vec![FlipbookTag {
                name: "idle".to_owned(),
                direction: "forward".to_owned(),
                looping: true,
                frames: vec![FlipbookFrame {
                    sprite_index: 0,
                    duration_ms: 100,
                    duration_ticks_60hz: 6,
                }],
            }],
        };
        let fb_bytes = flipbook.encode_bytes().unwrap();
        assert_eq!(&fb_bytes[..4], &TFLIPBOOK_MAGIC);
        assert_eq!(CookedFlipbook::decode_bytes(&fb_bytes).unwrap(), flipbook);

        // 7. CookedAudio (.taudio)
        let audio = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: 4,
            duration_s: 4.0 / 48_000.0,
            loop_start_frame: Some(1),
            loop_end_frame: Some(3),
            encoding: AudioEncoding::Pcm16,
            payload: vec![0u8; 16],
        };
        let aud_bytes = audio.encode_bytes().unwrap();
        assert_eq!(&aud_bytes[..4], &TAUDIO_MAGIC);
        assert_eq!(CookedAudio::decode_bytes(&aud_bytes).unwrap(), audio);

        // 8. Corrupt magic, unsupported version, truncated payload, oversized header, & OOM vector bomb
        assert_eq!(
            CookedMesh::decode_bytes(b"BAD!").unwrap_err().code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );
        let mut wrong_magic = aud_bytes.clone();
        wrong_magic[..4].copy_from_slice(b"TMSH");
        assert_eq!(
            CookedAudio::decode_bytes(&wrong_magic).unwrap_err().code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        let mut wrong_ver = aud_bytes.clone();
        wrong_ver[4..8].copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(
            CookedAudio::decode_bytes(&wrong_ver).unwrap_err().code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        let mut oversized_hdr = Vec::new();
        oversized_hdr.extend_from_slice(&TMESH_MAGIC);
        oversized_hdr.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        oversized_hdr.extend_from_slice(&((MAX_COOKED_BYTES as u64) + 1).to_le_bytes());
        assert_eq!(
            CookedMesh::decode_bytes(&oversized_hdr).unwrap_err().code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );

        // Inner count bomb (`u32::MAX` elements inside a tiny 5-byte payload) must reject without OOM!
        let mut count_bomb = Vec::new();
        count_bomb.extend_from_slice(&TCOL_MAGIC);
        count_bomb.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        count_bomb.extend_from_slice(&5_u64.to_le_bytes());
        count_bomb.push(1); // TriMeshStatic tag
        count_bomb.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            CookedCollider::decode_bytes(&count_bomb)
                .unwrap_err()
                .code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        // 9. KTX2 header parser
        let mut ktx2 = vec![0u8; 80];
        ktx2[..12].copy_from_slice(&KTX2_IDENTIFIER);
        ktx2[12..16].copy_from_slice(&43_u32.to_le_bytes()); // VK_FORMAT_R8G8B8A8_SRGB
        ktx2[16..20].copy_from_slice(&1_u32.to_le_bytes());
        ktx2[20..24].copy_from_slice(&256_u32.to_le_bytes());
        ktx2[24..28].copy_from_slice(&128_u32.to_le_bytes());
        ktx2[36..40].copy_from_slice(&1_u32.to_le_bytes());
        ktx2[40..44].copy_from_slice(&8_u32.to_le_bytes());
        ktx2[44..48].copy_from_slice(&KTX2_SUPERCOMPRESSION_ZSTD.to_le_bytes());
        let parsed_ktx2 = Ktx2HeaderSummary::parse_bytes(&ktx2).unwrap();
        assert_eq!(parsed_ktx2.pixel_width, 256);
        assert_eq!(parsed_ktx2.pixel_height, 128);
        assert_eq!(parsed_ktx2.level_count, 8);
        assert_eq!(parsed_ktx2.supercompression_label(), "zstd");
    }

    #[test]
    fn cooked_collider_scale_baking_and_mirrored_winding_inversion() {
        // Counter-clockwise triangle in XZ plane with +Y outward normal:
        // v0=(0,0,0), v1=(0,0,1), v2=(1,0,0) -> (v1-v0) x (v2-v0) = (0,0,1) x (1,0,0) = (0, +1, 0).
        let trimesh_col = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                indices: vec![[0, 1, 2]],
            },
        };

        // 1. Unit scale [1, 1, 1]: preserves [0, 1, 2] winding and +Y normal.
        let unit_shape = trimesh_col.to_rapier_shared_shape(Vec3::ONE).unwrap();
        let unit_tm = unit_shape.as_trimesh().unwrap();
        assert_eq!(unit_tm.indices()[0], [0, 1, 2]);
        let unit_e1 = unit_tm.vertices()[1] - unit_tm.vertices()[0];
        let unit_e2 = unit_tm.vertices()[2] - unit_tm.vertices()[0];
        assert!(unit_e1.cross(&unit_e2).y > 0.0);

        // 2. Non-unit positive scale [2, 1, 3]: scales vertices, keeps [0, 1, 2] winding.
        let scaled_shape = trimesh_col
            .to_rapier_shared_shape(Vec3::new(2.0, 1.0, 3.0))
            .unwrap();
        let scaled_tm = scaled_shape.as_trimesh().unwrap();
        assert_eq!(scaled_tm.indices()[0], [0, 1, 2]);
        assert!((scaled_tm.vertices()[2].x - 2.0).abs() < 1e-6);
        assert!((scaled_tm.vertices()[1].z - 3.0).abs() < 1e-6);

        // 3. Mirrored negative scale [-1, 1, 1] (`det = -1 < 0`): MUST invert winding to [0, 2, 1]
        //    so outward triangle normal STILL points along +Y instead of flipping to -Y!
        let mirrored_shape = trimesh_col
            .to_rapier_shared_shape(Vec3::new(-1.0, 1.0, 1.0))
            .unwrap();
        let mir_tm = mirrored_shape.as_trimesh().unwrap();
        assert_eq!(mir_tm.indices()[0], [0, 2, 1]);
        assert!((mir_tm.vertices()[2].x - (-1.0)).abs() < 1e-6);
        let idx = mir_tm.indices()[0];
        let mir_e1 = mir_tm.vertices()[idx[1] as usize] - mir_tm.vertices()[idx[0] as usize];
        let mir_e2 = mir_tm.vertices()[idx[2] as usize] - mir_tm.vertices()[idx[0] as usize];
        assert!(
            mir_e1.cross(&mir_e2).y > 0.0,
            "mirrored winding inversion must preserve +Y outward normal"
        );

        // Double mirror [-1, 1, -1] (`det = +1 > 0`): even reflections preserve original winding!
        let double_mirror = trimesh_col
            .to_rapier_shared_shape(Vec3::new(-1.0, 1.0, -1.0))
            .unwrap();
        assert_eq!(double_mirror.as_trimesh().unwrap().indices()[0], [0, 1, 2]);

        // 4. Zero / NaN / Inf scale rejection -> ERR_ASSET_INVALID_SCALE
        for bad_scale in [
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(1.0, -1e-7, 1.0),
            Vec3::new(f32::NAN, 1.0, 1.0),
            Vec3::new(1.0, f32::INFINITY, 1.0),
        ] {
            let err = trimesh_col.to_rapier_shared_shape(bad_scale).unwrap_err();
            assert_eq!(err.code(), "ERR_ASSET_INVALID_SCALE");
        }

        // 5. Non-uniform scale allowed on Box, rejected on Sphere & CapsuleY -> ERR_ASSET_INVALID_SCALE
        let box_col = CookedCollider {
            shape: CookedColliderShape::PrimitiveFit(PrimitiveColliderShape::Box {
                half_extents: [0.5, 1.0, 0.25],
                center: [0.0, 0.0, 0.0],
            }),
        };
        let box_shape = box_col
            .to_rapier_shared_shape(Vec3::new(2.0, 3.0, 4.0))
            .unwrap();
        let cub = box_shape.as_cuboid().unwrap();
        assert!((cub.half_extents.x - 1.0).abs() < 1e-6);
        assert!((cub.half_extents.y - 3.0).abs() < 1e-6);
        assert!((cub.half_extents.z - 1.0).abs() < 1e-6);

        let sphere_col = CookedCollider {
            shape: CookedColliderShape::PrimitiveFit(PrimitiveColliderShape::Sphere {
                radius: 0.5,
                center: [0.0, 0.0, 0.0],
            }),
        };
        assert_eq!(
            sphere_col
                .to_rapier_shared_shape(Vec3::new(2.0, 1.0, 1.0))
                .unwrap_err()
                .code(),
            "ERR_ASSET_INVALID_SCALE"
        );
        // Uniform negative/mirrored scale [-2, 2, 2] IS uniform in abs magnitude -> succeeds with r = 1.0!
        let sphere_shape = sphere_col
            .to_rapier_shared_shape(Vec3::new(-2.0, 2.0, 2.0))
            .unwrap();
        assert!((sphere_shape.as_ball().unwrap().radius - 1.0).abs() < 1e-6);

        let capsule_col = CookedCollider {
            shape: CookedColliderShape::PrimitiveFit(PrimitiveColliderShape::CapsuleY {
                radius: 0.35,
                half_height: 0.56,
                center: [0.0, 0.91, 0.0],
            }),
        };
        assert_eq!(
            capsule_col
                .check_scale_compatibility(Vec3::new(1.0, 1.2, 1.0))
                .unwrap_err()
                .code(),
            "ERR_ASSET_INVALID_SCALE"
        );
        assert!(capsule_col.to_rapier_shared_shape(Vec3::splat(2.0)).is_ok());

        // 6. None collider -> ERR_ASSET_INVALID_COLLIDER
        let none_col = CookedCollider {
            shape: CookedColliderShape::None,
        };
        assert_eq!(
            none_col
                .to_rapier_shared_shape(Vec3::ONE)
                .unwrap_err()
                .code(),
            "ERR_ASSET_INVALID_COLLIDER"
        );
    }

    #[test]
    fn two_tier_racy_clean_blake3_cache_and_catalog_memoization() {
        let dir = TempTestDir::new("cache_and_catalog");
        let root = dir.path();

        let glb_rel = "props/crate.glb";
        let glb_abs = root.join(glb_rel);
        atomic_write_bytes(&glb_abs, b"GLB_V1_PAYLOAD_16").unwrap();

        let tmesh_rel = ".tethys/cooked/crate/crate.tmesh";
        let tcol_rel = ".tethys/cooked/crate/crate.tcol";
        atomic_write_bytes(&root.join(tmesh_rel), b"dummy_tmesh").unwrap();
        let cooked_col = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                indices: vec![[0, 1, 2]],
            },
        };
        cooked_col.write_to_file(&root.join(tcol_rel)).unwrap();

        let cache = AssetCache::open(root).unwrap();
        let base_opts = IngestOptions::default();

        let make_manifest = |quality: CookQuality, hash: &str| AssetManifest {
            asset_id: glb_rel.to_owned(),
            content_hash: hash.to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: quality,
            bounds_m: Some(Bounds3M::from_min_max([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
            pivot: Some("bottom_center".to_owned()),
            lods: vec![LodSummary {
                level: 0,
                triangles: 12,
            }],
            collider: Some(ColliderManifest {
                mode: ColliderMode::TrimeshStatic,
                shape: Some("trimesh".to_owned()),
                triangles: Some(1),
                vertices: Some(3),
                hull_count: None,
                volumetric_error_ratio: None,
                half_extents_m: None,
                radius_m: None,
                half_height_m: None,
                center_m: None,
            }),
            materials: vec!["wood_oak".to_owned()],
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([
                ("mesh".to_owned(), tmesh_rel.to_owned()),
                ("collider".to_owned(), tcol_rel.to_owned()),
            ]),
            warnings: Vec::new(),
        };

        let (_, _, key1) = cache
            .compute_lookup_key_for_asset(glb_rel, &base_opts)
            .unwrap();

        // 1. Store Preview: satisfies `require_final: false`, NEVER satisfies `require_final: true`!
        let preview_manifest = make_manifest(CookQuality::Preview, &key1);
        cache.store(glb_rel, &base_opts, &preview_manifest).unwrap();

        assert!(
            cache
                .lookup_fast(glb_rel, &base_opts, true)
                .unwrap()
                .is_none(),
            "Preview record must NEVER satisfy require_final=true"
        );
        let hit_preview = cache
            .lookup_fast(glb_rel, &base_opts, false)
            .unwrap()
            .expect("Preview record must satisfy require_final=false");
        assert_eq!(hit_preview.cook_quality, CookQuality::Preview);

        // 2. Store Final under same composite key: satisfies BOTH `require_final: true` AND
        //    `require_final: false` (preferring Final over Preview!).
        let final_manifest = make_manifest(CookQuality::Final, &key1);
        cache.store(glb_rel, &base_opts, &final_manifest).unwrap();

        let hit_final_strict = cache
            .lookup_fast(glb_rel, &base_opts, true)
            .unwrap()
            .unwrap();
        assert_eq!(hit_final_strict.cook_quality, CookQuality::Final);
        let hit_final_fast = cache
            .lookup_fast(glb_rel, &base_opts, false)
            .unwrap()
            .unwrap();
        assert_eq!(hit_final_fast.cook_quality, CookQuality::Final);

        // 3. Mutating `<asset>.import.json` sidecar WITHOUT touching `.glb` invalidates composite key!
        let sidecar = sidecar_import_path(&glb_abs);
        atomic_write_bytes(&sidecar, br#"{ "collider_mode": "convex_hull" }"#).unwrap();
        let (_, _, key_after_sidecar) = cache
            .compute_lookup_key_for_asset(glb_rel, &base_opts)
            .unwrap();
        assert_ne!(key1, key_after_sidecar);
        assert!(
            cache
                .lookup_fast(glb_rel, &base_opts, false)
                .unwrap()
                .is_none()
        );
        std::fs::remove_file(&sidecar).unwrap();

        // 4. Git-style racy-clean guard:
        //    - Flush stat-index strictly in the future (`u64::MAX`) -> fast path is clean & taken.
        cache.flush_stat_index_at(u64::MAX, 999_999_999).unwrap();
        let fast_res = cache.resolve_source_hash_detailed(glb_rel).unwrap();
        assert!(fast_res.used_stat_fast_path);

        //    - Flush stat-index at `(0, 0)` so `file.mtime >= stat_index.written_at`, AND mutate
        //      file bytes in-place to the EXACT same byte length: racy-clean guard MUST force
        //      re-hashing from disk rather than trusting stale `(len, mtime)`!
        let snap = cache.stat_index_snapshot();
        let entry_mtime = &snap.entries[glb_rel];
        cache
            .flush_stat_index_at(entry_mtime.mtime_sec, entry_mtime.mtime_nanos)
            .unwrap();
        let racy_res = cache.resolve_source_hash_detailed(glb_rel).unwrap();
        assert!(
            !racy_res.used_stat_fast_path,
            "mtime == written_at must trigger racy-clean fallback to raw BLAKE3 byte hashing"
        );

        // 5. Missing cooked artifact on disk MUST invalidate cache hit!
        assert!(
            cache
                .lookup_fast(glb_rel, &base_opts, true)
                .unwrap()
                .is_some()
        );
        std::fs::remove_file(root.join(tmesh_rel)).unwrap();
        assert!(
            cache
                .lookup_fast(glb_rel, &base_opts, true)
                .unwrap()
                .is_none(),
            "deleting a referenced cooked artifact on disk must invalidate the cache hit"
        );
        assert!(
            cache
                .lookup_fast(glb_rel, &base_opts, false)
                .unwrap()
                .is_none(),
            "missing cooked artifact must invalidate Preview tier as well"
        );

        // 6. AssetCatalog `(content_hash, quantized_scale)` SharedShape memoization:
        let mut catalog = AssetCatalog::new(Some(root.to_path_buf()));
        catalog.upsert(final_manifest).unwrap();
        assert!(catalog.has_material(glb_rel, "wood_oak"));

        let s1 = catalog
            .get_or_hydrate_collider(glb_rel, Vec3::new(2.0, 1.0, 1.0))
            .unwrap();
        assert_eq!(catalog.cached_shape_count(), 1);

        // Delete `.tcol` on disk and bump `catalog_rev`: second hydration with same quantized scale
        // MUST return the memoized `Arc`-backed `SharedShape` with zero disk I/O!
        std::fs::remove_file(root.join(tcol_rel)).unwrap();
        catalog.bump_revision();
        let s2 = catalog
            .get_or_hydrate_collider(&key1, Vec3::new(2.0 + 1e-7, 1.0, 1.0))
            .unwrap();
        assert!(
            Arc::ptr_eq(&s1.0, &s2.0),
            "memoized SharedShape must share exact underlying Arc allocation across rev bumps"
        );
    }

    fn dummy_static_manifest(asset_id: &str, content_hash: &str, tmesh_rel: &str) -> AssetManifest {
        AssetManifest {
            asset_id: asset_id.to_owned(),
            content_hash: content_hash.to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
            pivot: Some("bottom_center".to_owned()),
            lods: vec![LodSummary {
                level: 0,
                triangles: 12,
            }],
            collider: None,
            materials: vec!["wood_oak".to_owned()],
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([("mesh".to_owned(), tmesh_rel.to_owned())]),
            warnings: Vec::new(),
        }
    }

    #[test]
    #[allow(clippy::disallowed_types)]
    fn fix1_real_store_flush_stat_index_catches_same_mtime_same_len_rewrite() {
        use std::io::Write;
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let dir = TempTestDir::new("fix1_racy_clean_real_flush");
        let root = dir.path();

        let glb_rel = "props/racy.glb";
        let glb_abs = root.join(glb_rel);
        let tmesh_rel = ".tethys/cooked/racy/racy.tmesh";
        atomic_write_bytes(&root.join(tmesh_rel), b"dummy_tmesh").unwrap();

        let opts = IngestOptions::default();
        let cache = AssetCache::open(root).unwrap();

        // Write V1 and call the REAL `store()` -> `flush_stat_index()` path (NO `flush_stat_index_at`).
        // Retry once only if a wall-clock 1-second boundary crossed between writing the asset and
        // writing `stat-index.json`.
        let mut orig_mtime = SystemTime::UNIX_EPOCH;
        for _ in 0..4 {
            atomic_write_bytes(&glb_abs, b"GLB_V1_PAYLOAD_16").unwrap();
            let (_, _, key_v1) = cache.compute_lookup_key_for_asset(glb_rel, &opts).unwrap();
            let manifest_v1 = dummy_static_manifest(glb_rel, &key_v1, tmesh_rel);
            cache.store(glb_rel, &opts, &manifest_v1).unwrap();

            orig_mtime = std::fs::symlink_metadata(&glb_abs)
                .unwrap()
                .modified()
                .unwrap();
            let idx_mtime = std::fs::symlink_metadata(cache.stat_index_path())
                .unwrap()
                .modified()
                .unwrap();
            let orig_sec = orig_mtime.duration_since(UNIX_EPOCH).unwrap().as_secs();
            let idx_sec = idx_mtime.duration_since(UNIX_EPOCH).unwrap().as_secs();
            if orig_sec == idx_sec {
                break;
            }
        }

        // Rewrite `props/racy.glb` in-place with DIFFERENT bytes of the EXACT SAME length and
        // restore the exact original `mtime` via `File::set_modified`.
        let v2_bytes = b"GLB_V2_PAYLOAD_16";
        assert_eq!(v2_bytes.len(), b"GLB_V1_PAYLOAD_16".len());
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&glb_abs)
                .unwrap();
            f.write_all(v2_bytes).unwrap();
            f.flush().unwrap();
            f.set_modified(orig_mtime).unwrap();
        }

        // 1. Live `AssetCache` instance MUST re-hash and detect the new content (cache MISS for V1).
        assert!(
            cache.lookup_fast(glb_rel, &opts, true).unwrap().is_none(),
            "same-mtime same-length rewrite in racy window must invalidate lookup_fast"
        );
        let res = cache.resolve_source_hash_detailed(glb_rel).unwrap();
        assert!(!res.used_stat_fast_path);
        assert_eq!(res.source_bytes_hash, blake3_bytes_tag(v2_bytes));

        // 2. Reopened `AssetCache::open(root)` MUST ALSO anchor to `stat-index.json`'s filesystem
        //    mtime and detect V2 without trusting the stale stat entry!
        let reopened = AssetCache::open(root).unwrap();
        assert!(
            reopened
                .lookup_fast(glb_rel, &opts, true)
                .unwrap()
                .is_none()
        );
        let reopened_res = reopened.resolve_source_hash_detailed(glb_rel).unwrap();
        assert!(!reopened_res.used_stat_fast_path);
        assert_eq!(reopened_res.source_bytes_hash, blake3_bytes_tag(v2_bytes));

        // 3. Conversely, a genuinely older file (mtime 10 s before `stat-index.json`) MUST take
        //    the fast path both in-memory and after reopening!
        let old_rel = "props/old.glb";
        let old_abs = root.join(old_rel);
        atomic_write_bytes(&old_abs, b"OLD_STATIC_ASSET").unwrap();
        let old_time = SystemTime::now() - Duration::from_secs(10);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&old_abs)
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        let (_, _, old_key) = cache.compute_lookup_key_for_asset(old_rel, &opts).unwrap();
        let old_manifest = dummy_static_manifest(old_rel, &old_key, tmesh_rel);
        cache.store(old_rel, &opts, &old_manifest).unwrap();

        let clean_in_mem = cache.resolve_source_hash_detailed(old_rel).unwrap();
        assert!(clean_in_mem.used_stat_fast_path);
        let reopened_clean = AssetCache::open(root)
            .unwrap()
            .resolve_source_hash_detailed(old_rel)
            .unwrap();
        assert!(reopened_clean.used_stat_fast_path);
    }

    #[test]
    #[allow(clippy::disallowed_types)]
    fn fix1_flush_smudging_prevents_racy_entry_promotion_on_later_store() {
        use std::io::Write;
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let dir = TempTestDir::new("fix1_flush_smudging");
        let root = dir.path();

        let asset_a = "props/asset_a.glb";
        let asset_b = "props/asset_b.glb";
        let asset_a_abs = root.join(asset_a);
        let asset_b_abs = root.join(asset_b);
        let tmesh_rel = ".tethys/cooked/shared/smudge.tmesh";
        atomic_write_bytes(&root.join(tmesh_rel), b"dummy_tmesh").unwrap();

        let opts = IngestOptions::default();
        let cache = AssetCache::open(root).unwrap();

        let v1_bytes = b"ASSET_A_V1_BYTES";
        let v2_bytes = b"ASSET_A_V2_BYTES";
        assert_eq!(v1_bytes.len(), v2_bytes.len());

        // 1. Store A with V1 bytes so `stat-index.json` flushes in the same second `T` as A's mtime.
        let mut orig_a_mtime = SystemTime::UNIX_EPOCH;
        let mut orig_a_sec = 0_u64;
        for _ in 0..4 {
            atomic_write_bytes(&asset_a_abs, v1_bytes).unwrap();
            let (_, _, key_a) = cache.compute_lookup_key_for_asset(asset_a, &opts).unwrap();
            let manifest_a = dummy_static_manifest(asset_a, &key_a, tmesh_rel);
            cache.store(asset_a, &opts, &manifest_a).unwrap();

            orig_a_mtime = std::fs::symlink_metadata(&asset_a_abs)
                .unwrap()
                .modified()
                .unwrap();
            let idx_mtime = std::fs::symlink_metadata(cache.stat_index_path())
                .unwrap()
                .modified()
                .unwrap();
            orig_a_sec = orig_a_mtime.duration_since(UNIX_EPOCH).unwrap().as_secs();
            let idx_sec = idx_mtime.duration_since(UNIX_EPOCH).unwrap().as_secs();
            if orig_a_sec == idx_sec {
                break;
            }
        }
        assert!(
            !cache.stat_index_snapshot().entries.contains_key(asset_a),
            "racy entry A must be smudged/dropped at flush time"
        );

        // 2. Rewrite A in-place with same-length V2 bytes and force identical mtime `T`.
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&asset_a_abs)
                .unwrap();
            f.write_all(v2_bytes).unwrap();
            f.flush().unwrap();
            f.set_modified(orig_a_mtime).unwrap();
        }

        // 3. Wait across a 1-second boundary WITHOUT looking up A in between, then `store(B)` so
        //    `flush_stat_index()` runs at `t >= T + 1`.
        std::thread::sleep(Duration::from_millis(1100));
        atomic_write_bytes(&asset_b_abs, b"ASSET_B_V1_BYTES").unwrap();
        let (_, _, key_b) = cache.compute_lookup_key_for_asset(asset_b, &opts).unwrap();
        let manifest_b = dummy_static_manifest(asset_b, &key_b, tmesh_rel);
        cache.store(asset_b, &opts, &manifest_b).unwrap();

        let idx_b_sec = std::fs::symlink_metadata(cache.stat_index_path())
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        assert!(
            idx_b_sec > orig_a_sec,
            "store(B) must flush stat-index.json in a strictly later second than A's mtime"
        );

        // 4. Both the SAME in-memory `AssetCache` AND a freshly reopened `AssetCache::open(root)`
        //    MUST re-hash A from disk and return the V2 digest (never promoted to clean!).
        let expected_v2_hash = blake3_bytes_tag(v2_bytes);

        let in_mem_res = cache.resolve_source_hash_detailed(asset_a).unwrap();
        assert!(
            !in_mem_res.used_stat_fast_path,
            "in-memory AssetCache must re-hash smudged A instead of promoting it to clean"
        );
        assert_eq!(in_mem_res.source_bytes_hash, expected_v2_hash);

        let reopened = AssetCache::open(root).unwrap();
        let reopened_res = reopened.resolve_source_hash_detailed(asset_a).unwrap();
        assert!(
            !reopened_res.used_stat_fast_path,
            "reopened AssetCache must re-hash smudged A instead of promoting it to clean"
        );
        assert_eq!(reopened_res.source_bytes_hash, expected_v2_hash);
    }

    #[test]
    fn fix2_duplicate_content_assets_isolate_asset_id_and_coexist_in_catalog() {
        let dir = TempTestDir::new("fix2_duplicate_content");
        let root = dir.path();

        let crate_a = "props/crate_a.glb";
        let crate_b = "props/crate_b.glb";
        let identical_bytes = b"IDENTICAL_GLB_BINARY_BYTES";
        atomic_write_bytes(&root.join(crate_a), identical_bytes).unwrap();
        atomic_write_bytes(&root.join(crate_b), identical_bytes).unwrap();

        let tmesh_rel = ".tethys/cooked/shared/crate.tmesh";
        atomic_write_bytes(&root.join(tmesh_rel), b"shared_cooked_mesh").unwrap();

        let cache = AssetCache::open(root).unwrap();
        let opts = IngestOptions::default();

        let (_, _, shared_key) = cache.compute_lookup_key_for_asset(crate_a, &opts).unwrap();
        let manifest_a = dummy_static_manifest(crate_a, &shared_key, tmesh_rel);
        cache.store(crate_a, &opts, &manifest_a).unwrap();

        // Looking up byte-identical `props/crate_b.glb` hits the content-addressed cache AND
        // rebinds `manifest.asset_id` to `"props/crate_b.glb"`.
        let hit_b = cache
            .lookup_fast(crate_b, &opts, true)
            .unwrap()
            .expect("byte-identical crate_b must share cooked cache record");
        assert_eq!(hit_b.composite_key, shared_key);
        assert_eq!(hit_b.manifest.asset_id, crate_b);
        assert_eq!(
            hit_b
                .manifest
                .cooked_artifacts
                .get("mesh")
                .map(String::as_str),
            Some(tmesh_rel)
        );

        let hit_a = cache
            .lookup_fast("./props\\crate_a.glb", &opts, true)
            .unwrap()
            .expect("crate_a lookup must also succeed with canonical asset_id");
        assert_eq!(hit_a.manifest.asset_id, crate_a);

        // Both byte-identical manifests coexist in `AssetCatalog` under `by_hash: BTreeMap<String, BTreeSet<String>>`.
        let mut catalog = AssetCatalog::new(Some(root.to_path_buf()));
        catalog.upsert(hit_b.manifest.clone()).unwrap();
        catalog.upsert(hit_a.manifest.clone()).unwrap();
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog.get(crate_a).unwrap().asset_id, crate_a);
        assert_eq!(catalog.get(crate_b).unwrap().asset_id, crate_b);
        // Hash lookup resolves deterministically to the first lexicographic asset ID (`crate_a`).
        assert_eq!(catalog.get(&shared_key).unwrap().asset_id, crate_a);
        assert_eq!(catalog.by_hash()[&shared_key].len(), 2);

        // Removing `crate_a` MUST NOT delete `crate_b`'s hash mapping!
        let removed_a = catalog.remove(crate_a).unwrap();
        assert_eq!(removed_a.manifest.asset_id, crate_a);
        assert_eq!(catalog.len(), 1);
        assert!(catalog.get(crate_a).is_none());
        assert_eq!(catalog.get(crate_b).unwrap().asset_id, crate_b);
        assert_eq!(
            catalog.get(&shared_key).unwrap().asset_id,
            crate_b,
            "removing crate_a must preserve crate_b's content_hash lookup"
        );

        // Removing the last remaining asset cleans up the hash bucket completely.
        catalog.remove(crate_b).unwrap();
        assert!(catalog.is_empty());
        assert!(catalog.by_hash().is_empty());
    }

    #[test]
    #[allow(clippy::disallowed_types)]
    fn fix4_external_gltf_dependency_edit_invalidates_cache_hit() {
        use std::io::Write;
        use std::time::{Duration, SystemTime};

        let dir = TempTestDir::new("fix4_gltf_deps");
        let root = dir.path();

        let gltf_rel = "models/chest.gltf";
        let bin_rel = "models/chest.bin";
        let gltf_abs = root.join(gltf_rel);
        let bin_abs = root.join(bin_rel);
        let tmesh_rel = ".tethys/cooked/chest/chest.tmesh";

        atomic_write_bytes(
            &gltf_abs,
            br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"chest.bin"}]}"#,
        )
        .unwrap();
        atomic_write_bytes(&bin_abs, b"BIN_GEOMETRY_V1!").unwrap();
        atomic_write_bytes(&root.join(tmesh_rel), b"cooked_chest_mesh").unwrap();

        // Backdate `.gltf` so it is strictly older than `stat-index.json` (would hit stat fast path!).
        let old_time = SystemTime::now() - Duration::from_secs(10);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&gltf_abs)
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        let bin_mtime_before = std::fs::symlink_metadata(&bin_abs)
            .unwrap()
            .modified()
            .unwrap();

        let cache = AssetCache::open(root).unwrap();
        let opts = IngestOptions::default();
        let (_, _, key) = cache.compute_lookup_key_for_asset(gltf_rel, &opts).unwrap();
        let manifest = dummy_static_manifest(gltf_rel, &key, tmesh_rel);

        let stored = cache
            .store_with_deps(gltf_rel, &opts, &manifest, &[bin_rel.to_owned()])
            .unwrap();
        assert_eq!(
            stored.dependency_hashes.get(bin_rel).map(String::as_str),
            Some(blake3_bytes_tag(b"BIN_GEOMETRY_V1!").as_str())
        );

        // Unchanged `.gltf` + unchanged `.bin` -> cache HIT!
        let hit = cache
            .lookup_fast(gltf_rel, &opts, true)
            .unwrap()
            .expect("unchanged .gltf and .bin must hit cache");
        assert_eq!(hit.manifest.asset_id, gltf_rel);

        // Cross-directory identical `.gltf` with external dependencies must NOT alias `models/chest.gltf`.
        let other_gltf_rel = "other_models/chest.gltf";
        atomic_write_bytes(
            &root.join(other_gltf_rel),
            br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"chest.bin"}]}"#,
        )
        .unwrap();
        assert!(
            cache
                .lookup_fast(other_gltf_rel, &opts, true)
                .unwrap()
                .is_none(),
            "cross-directory .gltf with external dependencies must not alias sibling cache record"
        );

        // Edit ONLY `models/chest.bin` (same byte length, preserving mtime!) while leaving
        // `models/chest.gltf` bytes and mtime completely untouched -> MUST invalidate cache hit!
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&bin_abs)
                .unwrap();
            f.write_all(b"BIN_GEOMETRY_V2!").unwrap();
            f.flush().unwrap();
            f.set_modified(bin_mtime_before).unwrap();
        }
        assert!(
            cache.lookup_fast(gltf_rel, &opts, true).unwrap().is_none(),
            "editing external .bin dependency must invalidate .gltf cache hit even when .gltf is untouched"
        );

        // Deleting the external dependency file must also invalidate the cache hit.
        std::fs::remove_file(&bin_abs).unwrap();
        assert!(
            cache.lookup_fast(gltf_rel, &opts, true).unwrap().is_none(),
            "missing external .bin dependency must invalidate .gltf cache hit"
        );
    }

    #[test]
    fn hardening_cooked_caps_and_catalog_cached_sphere_uniform_scale_guard() {
        // 1. CompoundVhacd: 10 hulls with only 40 bytes (previously passed `read_len(4)`) must fail
        //    immediately because each valid hull needs at least 52 bytes (`4 + 4*12`).
        let mut short_vhacd = Vec::new();
        short_vhacd.extend_from_slice(&TCOL_MAGIC);
        short_vhacd.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        let payload_len = (1 + 4 + 4 + 40) as u64;
        short_vhacd.extend_from_slice(&payload_len.to_le_bytes());
        short_vhacd.push(3); // CompoundVhacd tag
        short_vhacd.extend_from_slice(&0.01_f32.to_le_bytes());
        short_vhacd.extend_from_slice(&10_u32.to_le_bytes());
        short_vhacd.extend_from_slice(&[0u8; 40]);
        assert_eq!(
            CookedCollider::decode_bytes(&short_vhacd)
                .unwrap_err()
                .code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        // 2. CompoundVhacd exceeding hard `MAX_HULLS` cap (257 hulls with full 52 B each) must reject.
        let over_hulls = MAX_HULLS + 1;
        let over_payload = 1 + 4 + 4 + over_hulls * 52;
        let mut cap_vhacd = Vec::with_capacity(COOKED_HEADER_BYTES + over_payload);
        cap_vhacd.extend_from_slice(&TCOL_MAGIC);
        cap_vhacd.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        cap_vhacd.extend_from_slice(&(over_payload as u64).to_le_bytes());
        cap_vhacd.push(3);
        cap_vhacd.extend_from_slice(&0.01_f32.to_le_bytes());
        cap_vhacd.extend_from_slice(&(over_hulls as u32).to_le_bytes());
        cap_vhacd.resize(COOKED_HEADER_BYTES + over_payload, 0);
        assert_eq!(
            CookedCollider::decode_bytes(&cap_vhacd).unwrap_err().code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        // 3. `read_vec_str` exceeding `MAX_STR_VEC_ITEMS` (65_537 entries) must reject before alloc.
        let over_strs = MAX_STR_VEC_ITEMS + 1;
        let str_payload = 4 + over_strs * 5;
        let mut str_bomb = Vec::with_capacity(COOKED_HEADER_BYTES + str_payload);
        str_bomb.extend_from_slice(&TMESH_MAGIC);
        str_bomb.extend_from_slice(&COOKED_FORMAT_VERSION.to_le_bytes());
        str_bomb.extend_from_slice(&(str_payload as u64).to_le_bytes());
        str_bomb.extend_from_slice(&(over_strs as u32).to_le_bytes());
        str_bomb.resize(COOKED_HEADER_BYTES + str_payload, 0);
        assert_eq!(
            CookedMesh::decode_bytes(&str_bomb).unwrap_err().code(),
            "ERR_ASSET_CORRUPT_COOKED"
        );

        // 4. AssetCatalog cached Sphere collider MUST still reject non-uniform scales that fall
        //    into the same small-scale quantization bucket `[1, 1, 1]`!
        let sphere_hash = "b3_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut catalog = AssetCatalog::new(None);
        catalog
            .upsert(dummy_static_manifest(
                "props/orb.glb",
                sphere_hash,
                ".tethys/cooked/orb/orb.tmesh",
            ))
            .unwrap();
        catalog.register_in_memory_collider(
            sphere_hash,
            CookedCollider {
                shape: CookedColliderShape::PrimitiveFit(PrimitiveColliderShape::Sphere {
                    radius: 0.5,
                    center: [0.0, 0.0, 0.0],
                }),
            },
        );

        // Hydrate at uniform small scale `1e-5` -> quantizes to `[1, 1, 1]` and populates cache.
        let s1 = catalog
            .get_or_hydrate_collider("props/orb.glb", Vec3::splat(1e-5))
            .unwrap();
        assert_eq!(catalog.cached_shape_count(), 1);

        // Non-uniform `[1e-5, 1.4e-4, 1e-5]` ALSO quantizes to `[1, 1, 1]`, but differs by
        // `1.3e-4 > UNIFORM_COLLIDER_SCALE_TOLERANCE (1e-4)` -> MUST reject on cache hit!
        assert_eq!(
            quantize_world_scale(Vec3::new(1e-5, 1.4e-4, 1e-5)).unwrap(),
            [1, 1, 1]
        );
        let err = catalog
            .get_or_hydrate_collider("props/orb.glb", Vec3::new(1e-5, 1.4e-4, 1e-5))
            .unwrap_err();
        assert_eq!(err.code(), "ERR_ASSET_INVALID_SCALE");

        // Uniform small scale still hits the exact memoized `SharedShape`.
        let s2 = catalog
            .get_or_hydrate_collider("props/orb.glb", Vec3::splat(1e-5))
            .unwrap();
        assert!(Arc::ptr_eq(&s1.0, &s2.0));
    }

    #[test]
    fn manifest_draft_2020_12_schema_validation_and_under_250_token_budget() {
        // 1. Typical static prop, compact rigged mesh, sprite atlas, texture, and audio manifests
        //    all validate against Draft 2020-12 and stay strictly < 250 conservative tokens!
        let static_prop = AssetManifest {
            asset_id: "props/door.glb".to_owned(),
            content_hash: "b3_9e1c4a0123456789".to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max([-0.5, -0.0, -0.1], [0.5, 2.0, 0.1])),
            pivot: Some("bottom_center".to_owned()),
            lods: vec![LodSummary {
                level: 0,
                triangles: 320,
            }],
            collider: Some(ColliderManifest {
                mode: ColliderMode::TrimeshStatic,
                shape: Some("trimesh".to_owned()),
                triangles: Some(320),
                vertices: None,
                hull_count: None,
                volumetric_error_ratio: None,
                half_extents_m: None,
                radius_m: None,
                half_height_m: None,
                center_m: None,
            }),
            materials: vec!["oak_wood".to_owned()],
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([
                (
                    "mesh".to_owned(),
                    ".tethys/cooked/9e1c4a/m.tmesh".to_owned(),
                ),
                (
                    "collider".to_owned(),
                    ".tethys/cooked/9e1c4a/c.tcol".to_owned(),
                ),
            ]),
            warnings: Vec::new(),
        };
        static_prop.validate().unwrap();
        let prop_tokens = estimate_manifest_tokens(&static_prop);
        assert!(
            prop_tokens < MANIFEST_TARGET_MAX_TOKENS,
            "typical static mesh manifest must be < {MANIFEST_TARGET_MAX_TOKENS} tokens, got {prop_tokens}"
        );

        let compact_rigged = AssetManifest {
            asset_id: "chars/slime.glb".to_owned(),
            content_hash: "b3_1122334455667788".to_owned(),
            kind: AssetKind::MeshRigged,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max([-0.5, 0.0, -0.5], [0.5, 1.0, 0.5])),
            pivot: None,
            lods: vec![LodSummary {
                level: 0,
                triangles: 640,
            }],
            collider: None,
            materials: vec!["slime_gel".to_owned()],
            skeleton: Some(SkeletonManifest {
                bone_count: 4,
                bones: Vec::new(),
                sockets: vec!["top".to_owned()],
                hierarchy_compact: "root>core>(top,base)".to_owned(),
            }),
            animations: vec![AnimationManifest {
                name: "idle".to_owned(),
                duration_s: 1.0,
                ticks_60hz: 60,
                looping: true,
                markers: Vec::new(),
            }],
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::new(),
            warnings: Vec::new(),
        };
        compact_rigged.validate().unwrap();
        let compact_rig_tokens = estimate_manifest_tokens(&compact_rigged);
        assert!(
            compact_rig_tokens < MANIFEST_TARGET_MAX_TOKENS,
            "compact rigged manifest must be < {MANIFEST_TARGET_MAX_TOKENS} tokens, got {compact_rig_tokens}"
        );

        let sprite_manifest = AssetManifest {
            asset_id: "sprites/hero.aseprite".to_owned(),
            content_hash: "b3_aabbccddeeff0011".to_owned(),
            kind: AssetKind::SpriteAtlas,
            cook_quality: CookQuality::Final,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: Some(SpriteManifest {
                atlas_width: 128,
                atlas_height: 64,
                frames: 6,
                layers: vec!["albedo".to_owned(), "normal".to_owned()],
                tags: vec![SpriteTagManifest {
                    name: "idle".to_owned(),
                    frames: 4,
                    duration_ms: 400,
                    looping: true,
                }],
            }),
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([(
                "atlas".to_owned(),
                ".tethys/cooked/aabbcc/a.tatlas".to_owned(),
            )]),
            warnings: Vec::new(),
        };
        sprite_manifest.validate().unwrap();
        assert!(estimate_manifest_tokens(&sprite_manifest) < MANIFEST_TARGET_MAX_TOKENS);

        let tex_manifest = AssetManifest {
            asset_id: "textures/brick_albedo.png".to_owned(),
            content_hash: "b3_0123456789abcdef0123456789abcdef".to_owned(),
            kind: AssetKind::Texture,
            cook_quality: CookQuality::Final,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: Some(TextureManifest {
                width: 512,
                height: 512,
                color_space: TextureColorSpace::Srgb,
                filter: TextureFilter::Linear,
                mip_levels: 10,
                supercompression: "zstd".to_owned(),
            }),
            audio: None,
            cooked_artifacts: BTreeMap::from([(
                "texture".to_owned(),
                ".tethys/cooked/0123456789abcdef/final/tex.ktx2".to_owned(),
            )]),
            warnings: Vec::new(),
        };
        tex_manifest.validate().unwrap();
        assert!(estimate_manifest_tokens(&tex_manifest) < MANIFEST_TARGET_MAX_TOKENS);

        let audio_manifest = AssetManifest {
            asset_id: "audio/slash.wav".to_owned(),
            content_hash: "b3_fedcba9876543210".to_owned(),
            kind: AssetKind::Audio,
            cook_quality: CookQuality::Final,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: Some(AudioManifest {
                sample_rate: 48_000,
                channels: 1,
                duration_s: 0.35,
                encoding: AudioEncoding::Pcm16,
                loop_points: None,
            }),
            cooked_artifacts: BTreeMap::from([(
                "audio".to_owned(),
                ".tethys/cooked/fedcba/s.taudio".to_owned(),
            )]),
            warnings: Vec::new(),
        };
        audio_manifest.validate().unwrap();
        assert!(estimate_manifest_tokens(&audio_manifest) < MANIFEST_TARGET_MAX_TOKENS);

        // 2. Full RFC-005 §5 heavy rigged character validates AND prunes cleanly below 250 tokens.
        let knight = AssetManifest {
            asset_id: "characters/knight.glb".to_owned(),
            content_hash: "b3_9e1c4a0123456789abcdef0123456789".to_owned(),
            kind: AssetKind::MeshRigged,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max(
                [-0.38, -0.0, -0.32],
                [0.38, 1.82, 0.32],
            )),
            pivot: Some("bottom_center".to_owned()),
            lods: vec![
                LodSummary {
                    level: 0,
                    triangles: 4820,
                },
                LodSummary {
                    level: 1,
                    triangles: 2140,
                },
                LodSummary {
                    level: 2,
                    triangles: 890,
                },
            ],
            collider: Some(ColliderManifest {
                mode: ColliderMode::PrimitiveFit,
                shape: Some("capsule".to_owned()),
                triangles: None,
                vertices: None,
                hull_count: None,
                volumetric_error_ratio: None,
                half_extents_m: None,
                radius_m: Some(0.35),
                half_height_m: Some(0.56),
                center_m: None,
            }),
            materials: vec!["armor_steel".to_owned(), "cape_cloth".to_owned()],
            skeleton: Some(SkeletonManifest {
                bone_count: 28,
                bones: Vec::new(),
                sockets: vec![
                    "hand_r".to_owned(),
                    "hand_l".to_owned(),
                    "head".to_owned(),
                    "root".to_owned(),
                ],
                hierarchy_compact:
                    "root>hips>(spine>chest>(head,shoulder_l>hand_l,shoulder_r>hand_r),thigh_l>foot_l,thigh_r>foot_r)"
                        .to_owned(),
            }),
            animations: vec![
                AnimationManifest {
                    name: "idle".to_owned(),
                    duration_s: 1.6,
                    ticks_60hz: 96,
                    looping: true,
                    markers: Vec::new(),
                },
                AnimationManifest {
                    name: "slash_01".to_owned(),
                    duration_s: 0.45,
                    ticks_60hz: 27,
                    looping: false,
                    markers: vec![
                        AnimMarkerManifest {
                            name: "hitbox_open".to_owned(),
                            tick: 9,
                        },
                        AnimMarkerManifest {
                            name: "hitbox_close".to_owned(),
                            tick: 16,
                        },
                    ],
                },
            ],
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([
                (
                    "mesh".to_owned(),
                    ".tethys/cooked/knight/mesh.tmesh".to_owned(),
                ),
                (
                    "collider".to_owned(),
                    ".tethys/cooked/knight/col.tcol".to_owned(),
                ),
            ]),
            warnings: Vec::new(),
        };

        knight.validate().unwrap();
        let pruned_knight = knight.pruned_for_token_budget(MANIFEST_TARGET_MAX_TOKENS - 1);
        pruned_knight.validate().unwrap();
        assert!(estimate_manifest_tokens(&pruned_knight) < MANIFEST_TARGET_MAX_TOKENS);

        let schema_val = manifest_json_schema_value();
        assert_eq!(schema_val["$schema"], DRAFT_2020_12_SCHEMA_URI);

        let mut bad_unknown = knight.to_canonical_json_value().unwrap();
        bad_unknown
            .as_object_mut()
            .unwrap()
            .insert("rogue_prop".to_owned(), json!(123));
        assert_eq!(
            validate_manifest_json(&bad_unknown).unwrap_err().code(),
            "ERR_ASSET_SCHEMA_VIOLATION"
        );

        let mut bad_hash = knight.to_canonical_json_value().unwrap();
        bad_hash["content_hash"] = json!("sha256_not_blake3");
        assert_eq!(
            validate_manifest_json(&bad_hash).unwrap_err().code(),
            "ERR_ASSET_SCHEMA_VIOLATION"
        );

        // Verify skeleton compact hierarchy parsing indexes every bone and socket in AssetCatalog.
        let mut catalog = AssetCatalog::default();
        catalog.upsert(knight).unwrap();
        assert!(catalog.has_bone_or_socket("characters/knight.glb", "shoulder_r"));
        assert!(catalog.has_bone_or_socket("characters/knight.glb", "hand_r"));
        assert!(catalog.has_anim_clip("characters/knight.glb", "slash_01"));
    }

    #[cfg(feature = "ingest")]
    #[test]
    fn parallel_ingest_stubs_compile_and_return_clean_unsupported_error() {
        let ctx = IngestContext::new(
            "/tmp/proj",
            "props/door.glb",
            "b3_0123456789abcdef0123456789abcdef",
            IngestOptions::default(),
        );
        for res in [
            ingest::gltf::ingest_gltf(&ctx, b""),
            ingest::aseprite::ingest_aseprite(&ctx, b""),
            ingest::texture::ingest_texture(&ctx, b""),
            ingest::audio::ingest_audio(&ctx, b""),
        ] {
            assert_eq!(res.unwrap_err().code(), "ERR_ASSET_UNSUPPORTED_FORMAT");
        }
    }
}
