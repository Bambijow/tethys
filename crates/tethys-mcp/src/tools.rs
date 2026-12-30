//! All 20 Model Context Protocol (MCP) tools, JSON Schema `inputSchema` definitions,
//! and tool execution handlers for Tethys, Open-Argus, `tethys-render`, `tethys-assets`,
//! and Swarm ChangeSet staging/committing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, PoisonError};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tethys_argus::{
    Aabb3, CheckOptions, DEFAULT_RESTING_CONTACT_SLOP_M, DEFAULT_THIN_WALL_THRESHOLD_M,
    FlightRecorderConfig, PlayBudgets, PlayInvariant, PlayLimits, PlayNetworkSimConfig,
    PlayRequest, PlayScenario, ReplayFile, critic_check_with_assets_and_shaders,
    critic_play_with_assets, diagnose_failure, diff_entity, quantize_1e3, trace_input,
};
use tethys_assets::{
    AssetError, AssetKind, AssetProjectProfile, ColliderMode, IngestOptions,
    MANIFEST_TARGET_MAX_TOKENS, TextureColorSpace, TextureFilter,
    normalize_and_validate_asset_path,
};
use tethys_core::math::{Mat4, Quat, Vec3, canonicalize_zero_f32};
use tethys_render::{
    ArgusOverlayKind, DEFAULT_OVERDRAW_THRESHOLD, DebugView, ScreenshotFormat,
    ShaderDiagnosticSeverity, ShaderPipelineProfile, TemporalUpscalerMode, TsrConfig,
    validate_reflection_against_pipeline,
};
use tethys_scene::{
    PATCH_SCHEMA_VERSION, ProjectProfile, ResolvedEntity, SceneError, SceneErrorCode, ScenePatch,
    SchemaKind, resolve_entity,
};
use tethys_script::ScriptPhase;
use tethys_sim::WorldProfile;

use crate::error::{McpError, McpResult};
use crate::measure_wall_time_ms;
use crate::screenshot::{
    DEFAULT_SCREENSHOT_HEIGHT, DEFAULT_SCREENSHOT_WIDTH, LightingAuditRequestData,
    MAX_SCREENSHOT_DIMENSION, ScreenshotCameraOverride, ScreenshotRequestData,
    TemporalScreenshotPrefixFrame, build_and_validate_render_camera_for_world,
    prepare_gpu_budget_tick_requests,
};
use crate::session::{
    SessionPool, SimSession, SimSessionId, TransportSessionId, validate_shader_path,
};

/// Bounded deterministic `MitTsr` warmup window (in ticks) preceding `args.tick` when capturing
/// `DebugView::Final` screenshots with `upscaler = "mit_tsr"`.
const TSR_SCREENSHOT_WARMUP_TICKS: u64 = 6;

/// Default row limit for `scene.query` (`100`).
pub const DEFAULT_SCENE_QUERY_LIMIT: usize = 100;

/// Default result limit for `asset.search` (`100`).
pub const DEFAULT_ASSET_SEARCH_LIMIT: usize = 100;

/// Metadata and Draft 2020-12 / MCP JSON Schema definition for a registered MCP tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Canonical dot-namespaced MCP tool name (e.g. `"scene.patch"`).
    pub name: String,
    /// Concise human- and LLM-readable tool description.
    pub description: String,
    /// JSON Schema describing the tool's expected object arguments.
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

/// Base64-encoded multimodal image attachment returned alongside a tool's structured JSON payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolImageAttachment {
    /// IANA image MIME type (e.g. `"image/png"` or `"image/webp"`).
    pub mime_type: String,
    /// Standard base64-encoded image bytes.
    pub base64_data: String,
}

/// Complete MCP tool execution result pairing `structured` JSON with an optional multimodal image
/// attachment (emitted as `content[1]` in `CallToolResult`).
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallOutput {
    /// Structured JSON payload (`structuredContent` and compact JSON text in `content[0]`).
    pub structured: Value,
    /// Optional base64-encoded image attachment returned by multimodal tools such as
    /// `argus.screenshot`.
    pub image: Option<ToolImageAttachment>,
}

impl ToolCallOutput {
    /// Constructs a text/JSON-only tool output with no image attachment.
    #[inline]
    pub fn json_only(structured: Value) -> Self {
        Self {
            structured,
            image: None,
        }
    }

    /// Constructs a multimodal tool output carrying `structured` JSON plus an image attachment.
    #[inline]
    pub fn with_image(
        structured: Value,
        mime_type: impl Into<String>,
        base64_data: impl Into<String>,
    ) -> Self {
        Self {
            structured,
            image: Some(ToolImageAttachment {
                mime_type: mime_type.into(),
                base64_data: base64_data.into(),
            }),
        }
    }
}

/// Returns `true` if `name` is one of the 20 registered Tethys MCP tools.
pub fn is_known_tool(name: &str) -> bool {
    matches!(
        name,
        "project.info"
            | "session.fork"
            | "session.close"
            | "scene.query"
            | "scene.inspect"
            | "scene.patch"
            | "script.put"
            | "critic.check"
            | "critic.play"
            | "argus.diff_entity"
            | "argus.trace_input"
            | "argus.diagnose_failure"
            | "argus.screenshot"
            | "argus.lighting_audit"
            | "asset.ingest"
            | "asset.manifest"
            | "asset.search"
            | "shader.put"
            | "changeset.propose"
            | "workspace.commit_changeset"
    )
}

/// Returns all 20 Tethys MCP tool definitions in deterministic catalog order.
pub fn list_tool_definitions() -> Vec<ToolDefinition> {
    let vec3_schema = json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3
    });

    let aabb_schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["min", "max"],
        "properties": {
            "min": vec3_schema,
            "max": vec3_schema
        }
    });

    let rollback_schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "max_rollback_frames": {
                "type": "integer",
                "minimum": 1,
                "maximum": 16
            },
            "input_delay": {
                "type": "integer",
                "minimum": 0,
                "maximum": 3
            },
            "input_redundancy": {
                "type": "integer",
                "minimum": 1,
                "maximum": 16
            },
            "checksum_interval": {
                "type": "integer",
                "minimum": 1,
                "maximum": 3600
            },
            "resync_authority_peer": {
                "type": "integer",
                "minimum": 1,
                "maximum": 8
            },
            "inject_desync": {
                "type": "object",
                "additionalProperties": false,
                "required": ["tick", "peer_index"],
                "properties": {
                    "tick": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "peer_index": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 7
                    }
                }
            }
        }
    });

    let prediction_schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "snapshot_rate_hz": {
                "type": "integer",
                "minimum": 1,
                "maximum": 60
            },
            "aoi_radius": {
                "type": "number",
                "exclusiveMinimum": 0.0
            },
            "aoi_hysteresis": {
                "type": "number",
                "minimum": 0.0
            },
            "reconciliation_epsilon": {
                "type": "number",
                "minimum": 0.0
            },
            "snap_threshold": {
                "type": "number",
                "exclusiveMinimum": 0.0
            },
            "max_prediction_window": {
                "type": "integer",
                "minimum": 1
            },
            "input_redundancy": {
                "type": "integer",
                "minimum": 1,
                "maximum": 16
            },
            "max_future_input_ticks": {
                "type": "integer",
                "minimum": 1
            }
        }
    });

    vec![
        ToolDefinition {
            name: "project.info".to_owned(),
            description: "Return immutable baseline workspace metadata, profile, physics_plane, fixed_dt, gravity, head_rev, scenes, prefabs, scripts, ui_docs, and session pool capacity.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        },
        ToolDefinition {
            name: "session.fork".to_owned(),
            description: "Fork an isolated in-memory Copy-on-Write SimSession sharing baseline static colliders in O(1) with zero disk writes.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "base_rev": {
                        "type": "string",
                        "description": "Optional optimistic precondition matching project head_rev."
                    },
                    "scene": {
                        "type": "string",
                        "description": "Optional canonical scene directory or unique scene ID."
                    }
                }
            }),
        },
        ToolDefinition {
            name: "session.close".to_owned(),
            description: "Close an active SimSession, cancel any in-flight playtest, and immediately release its pool slot.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id"],
                "properties": {
                    "session_id": { "type": "string" }
                }
            }),
        },
        ToolDefinition {
            name: "scene.query".to_owned(),
            description: "Query scene entities with component, layer, wildcard glob (* and ?), and world-space AABB filters, returning a compact tabular summary.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id"],
                "properties": {
                    "session_id": { "type": "string" },
                    "scene": { "type": "string" },
                    "filter": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "components": {
                                "type": "array",
                                "items": { "type": "string" }
                            },
                            "layer": { "type": "string" },
                            "name_glob": { "type": "string" },
                            "bbox": aabb_schema
                        }
                    },
                    "fields": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 0,
                        "default": DEFAULT_SCENE_QUERY_LIMIT
                    }
                }
            }),
        },
        ToolDefinition {
            name: "scene.inspect".to_owned(),
            description: "Inspect a single scene entity's layer, parent, prefab lineage, removed_components, differential overrides, and fully materialized resolved_components.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "entity"],
                "properties": {
                    "session_id": { "type": "string" },
                    "scene": { "type": "string" },
                    "entity": { "type": "string" }
                }
            }),
        },
        ToolDefinition {
            name: "scene.patch".to_owned(),
            description: "Apply an atomic semantic ScenePatch transaction to the session's in-memory workspace overlay with automatic rollback on validation error and selective per-scene StaticColliders invalidation.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "ops"],
                "properties": {
                    "session_id": { "type": "string" },
                    "base_rev": { "type": "string" },
                    "scene": { "type": "string" },
                    "ops": {
                        "type": "array",
                        "minItems": 1,
                        "items": { "type": "object" }
                    }
                }
            }),
        },
        ToolDefinition {
            name: "script.put".to_owned(),
            description: "Validate a --!strict stateless Luau script against ComponentCatalog and hot-reload it in the session's in-memory ScriptRuntime with zero disk writes.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "path", "source"],
                "properties": {
                    "session_id": { "type": "string" },
                    "path": { "type": "string" },
                    "source": { "type": "string" },
                    "phase": {
                        "type": "string",
                        "enum": ["pre_physics", "post_physics"]
                    }
                }
            }),
        },
        ToolDefinition {
            name: "critic.check".to_owned(),
            description: "Run fast (< 15 ms) in-memory pre-flight static, schema, hierarchy, Luau --!strict/purity, T=0 narrowphase non-penetration, and 3D thin-wall validation.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id"],
                "properties": {
                    "session_id": { "type": "string" },
                    "scene": { "type": "string" },
                    "resting_contact_slop_m": { "type": "number", "minimum": 0.0 },
                    "thin_wall_threshold_m": { "type": "number", "minimum": 0.0 }
                }
            }),
        },
        ToolDefinition {
            name: "critic.play".to_owned(),
            description: "Run a bounded, parallel multi-seed headless simulation playtest with programmable invariants, resource budgets, and FlightRecorder retention. Supports scenario kinds: timeline, replay, replay_bytes, and nav_bot.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "scenario", "max_ticks"],
                "properties": {
                    "session_id": { "type": "string" },
                    "scene": { "type": "string" },
                    "scenario": {
                        "type": "object",
                        "description": "Playtest scenario specification (kind: \"timeline\" | \"replay\" | \"replay_bytes\" | \"nav_bot\")."
                    },
                    "seeds": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 }
                    },
                    "invariants": {
                        "type": "array",
                        "description": "Playtest invariants (kind: \"reach_entity_or_zone\" | \"stay_within_bounds\" | \"no_script_errors\" | \"no_fuel_exhausted\" | \"component_predicate\" | \"determinism_check\" | \"zero_desync\" | \"max_rollback_depth\" | \"max_server_tick_ms\" | \"prediction_converged\").",
                        "items": { "type": "object" }
                    },
                    "budgets": { "type": "object" },
                    "max_ticks": { "type": "integer", "minimum": 0 },
                    "recorder_config": { "type": "object" },
                    "limits": { "type": "object" },
                    "network_sim": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "rtt_ms": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 10000
                            },
                            "jitter_ms": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 5000
                            },
                            "packet_loss_pct": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 100.0
                            },
                            "reorder_pct": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 100.0
                            },
                            "duplicate_pct": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 100.0
                            },
                            "peer_count": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 64
                            },
                            "channel_mode": {
                                "type": "string",
                                "enum": ["reliable_ordered", "unreliable_datagram"]
                            },
                            "seed_override": {
                                "type": "integer",
                                "minimum": 0
                            },
                            "rollback": rollback_schema,
                            "prediction": prediction_schema
                        }
                    }
                }
            }),
        },
        ToolDefinition {
            name: "argus.diff_entity".to_owned(),
            description: "Compute a zero-resim, generational-lifecycle-safe, token-disciplined (< 300 tokens default) POD component diff for an entity across [tick_a, tick_b].".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "run_id", "entity", "tick_a", "tick_b"],
                "properties": {
                    "session_id": { "type": "string" },
                    "run_id": { "type": "string" },
                    "entity": { "type": "string" },
                    "tick_a": { "type": "integer", "minimum": 0 },
                    "tick_b": { "type": "integer", "minimum": 0 },
                    "max_tokens": { "type": "integer", "minimum": 1 }
                }
            }),
        },
        ToolDefinition {
            name: "argus.trace_input".to_owned(),
            description: "Trace the end-to-end UI Taffy -> Luau Guard -> Rapier Physics causal chain for an input action at a 0-based pre-step simulation tick.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "run_id", "tick", "action"],
                "properties": {
                    "session_id": { "type": "string" },
                    "run_id": { "type": "string" },
                    "tick": { "type": "integer", "minimum": 0 },
                    "action": { "type": "string" }
                }
            }),
        },
        ToolDefinition {
            name: "argus.diagnose_failure".to_owned(),
            description: "Diagnose a failed critic.play assertion with zero physics re-simulation, exact Parry narrowphase clearances, jump trajectory metrics, and <= 600 token structural pruning.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "run_id", "assertion_id"],
                "properties": {
                    "session_id": { "type": "string" },
                    "run_id": { "type": "string" },
                    "assertion_id": { "type": "string" },
                    "max_tokens": { "type": "integer", "minimum": 1 }
                }
            }),
        },
        ToolDefinition {
            name: "argus.screenshot".to_owned(),
            description: "Lazily wake an offscreen wgpu renderer (hardware GPU or Lavapipe fallback) to render a deterministic single-frame PNG or lossless WebP capture of a recorded playtest run at an exact tick with optional Set-of-Mark, collider wireframe, velocity vector, and navmesh overlays, and DebugView modes.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "run_id", "tick"],
                "properties": {
                    "session_id": { "type": "string" },
                    "run_id": { "type": "string" },
                    "tick": { "type": "integer", "minimum": 0 },
                    "camera": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "projection": {
                                "type": "string",
                                "enum": ["perspective", "orthographic"]
                            },
                            "pos": vec3_schema,
                            "target": vec3_schema,
                            "up": vec3_schema,
                            "fov_deg": { "type": "number" },
                            "ortho_height": { "type": "number" },
                            "near": { "type": "number" },
                            "far": { "type": "number" }
                        }
                    },
                    "resolution": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_SCREENSHOT_DIMENSION
                        },
                        "default": [DEFAULT_SCREENSHOT_WIDTH, DEFAULT_SCREENSHOT_HEIGHT]
                    },
                    "overlays": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["set_of_mark", "colliders", "velocities", "navmesh"]
                        },
                        "default": []
                    },
                    "debug_view": {
                        "type": "string",
                        "enum": [
                            "final",
                            "albedo",
                            "normals",
                            "depth",
                            "motion_vectors",
                            "reactive_mask",
                            "gi_probes",
                            "overdraw"
                        ],
                        "default": "final"
                    },
                    "upscaler": {
                        "type": "string",
                        "enum": ["passthrough", "mit_tsr"],
                        "default": "passthrough"
                    },
                    "render_scale": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 1.0,
                        "default": 1.0
                    },
                    "format": {
                        "type": "string",
                        "enum": ["png", "webp"],
                        "default": "png"
                    }
                }
            }),
        },
        ToolDefinition {
            name: "argus.lighting_audit".to_owned(),
            description: "Run a deterministic photometric luminance, hardware stencil overdraw, and focus-entity silhouette contrast audit against a recorded playtest tick, returning pure JSON with zero image tokens.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "run_id", "tick"],
                "properties": {
                    "session_id": { "type": "string" },
                    "run_id": { "type": "string" },
                    "tick": { "type": "integer", "minimum": 0 },
                    "camera": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "projection": {
                                "type": "string",
                                "enum": ["perspective", "orthographic"]
                            },
                            "pos": vec3_schema,
                            "target": vec3_schema,
                            "up": vec3_schema,
                            "fov_deg": { "type": "number" },
                            "ortho_height": { "type": "number" },
                            "near": { "type": "number" },
                            "far": { "type": "number" }
                        }
                    },
                    "resolution": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_SCREENSHOT_DIMENSION
                        },
                        "default": [DEFAULT_SCREENSHOT_WIDTH, DEFAULT_SCREENSHOT_HEIGHT]
                    },
                    "focus_entity": { "type": "string" },
                    "overdraw_threshold": {
                        "type": "integer",
                        "minimum": 1,
                        "default": DEFAULT_OVERDRAW_THRESHOLD
                    },
                    "upscaler": {
                        "type": "string",
                        "enum": ["passthrough", "mit_tsr"],
                        "default": "passthrough"
                    },
                    "render_scale": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 1.0,
                        "default": 1.0
                    }
                }
            }),
        },
        ToolDefinition {
            name: "asset.ingest".to_owned(),
            description: "Quarantine and cook one or more relative source assets (.glb/.gltf, .aseprite, .png/.ktx2, .wav/.ogg) in parallel on rayon without blocking active SimSessions, atomically publishing updated manifests to AssetCatalog.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["paths"],
                "properties": {
                    "paths": {
                        "type": "array",
                        "minItems": 1,
                        "items": { "type": "string" }
                    },
                    "options": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "collider_mode": {
                                "type": "string",
                                "enum": [
                                    "trimesh_static",
                                    "convex_hull",
                                    "compound_vhacd",
                                    "primitive_fit",
                                    "none"
                                ]
                            },
                            "scale_override": {
                                "type": "number",
                                "exclusiveMinimum": 0.0
                            },
                            "color_space": {
                                "type": "string",
                                "enum": ["srgb", "linear"]
                            },
                            "filter": {
                                "type": "string",
                                "enum": ["linear", "nearest"]
                            },
                            "fast_preview": { "type": "boolean" },
                            "vhacd_max_hulls": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 64
                            },
                            "project_profile": {
                                "type": "string",
                                "enum": ["Pure2D", "Side25D", "Hd2D", "Full3D"]
                            }
                        }
                    }
                }
            }),
        },
        ToolDefinition {
            name: "asset.manifest".to_owned(),
            description: "Look up an ingested asset manifest by workspace-relative path or b3_... content hash, returning a Draft 2020-12 schema-valid canonical JSON manifest guaranteed < 250 tokens.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["handle_or_path"],
                "properties": {
                    "handle_or_path": { "type": "string" }
                }
            }),
        },
        ToolDefinition {
            name: "asset.search".to_owned(),
            description: "Search the published in-memory AssetCatalog by optional kind, tag, and substring query (matching asset_id, materials, animations, bones/sockets, and tags).".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "mesh_static",
                            "mesh_rigged",
                            "sprite_atlas",
                            "texture",
                            "audio"
                        ]
                    },
                    "tag": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": {
                        "type": "integer",
                        "minimum": 0,
                        "default": DEFAULT_ASSET_SEARCH_LIMIT
                    }
                }
            }),
        },
        ToolDefinition {
            name: "shader.put".to_owned(),
            description: "Compile, dual-naga-audit, and transactionally stage a Slang-Core shader (shaders/**/*.slang) in the session's in-memory RAM overlay and live offscreen wgpu pipeline with atomic rollback on compiler or GPU validation failure and zero disk writes.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "path", "source"],
                "properties": {
                    "session_id": { "type": "string" },
                    "path": { "type": "string" },
                    "source": { "type": "string" },
                    "profile": {
                        "type": "string",
                        "enum": ["forward_mesh", "compute", "post_process"],
                        "default": "forward_mesh"
                    }
                }
            }),
        },
        ToolDefinition {
            name: "changeset.propose".to_owned(),
            description: "Run critic.check and a dry-run 3-way semantic merge against current head, then atomically spool a PendingChangeSet under .tethys/changesets/ with zero workspace game file writes.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "summary"],
                "properties": {
                    "session_id": { "type": "string" },
                    "summary": { "type": "string" },
                    "critic_report_id": {
                        "type": "string",
                        "description": "Optional passing critic.play run_id from this session to attach to the ChangeSet."
                    },
                    "agent_id": {
                        "type": "string",
                        "description": "Optional safe semantic identifier of the authoring swarm agent."
                    }
                }
            }),
        },
        ToolDefinition {
            name: "workspace.commit_changeset".to_owned(),
            description: "Serialize under commit_lock, reconcile external on-disk authority, perform 3-way semantic merge and post-merge critic.check, atomically persist merged workspace/scripts/shaders and approved ChangeSet metadata with rollback on I/O failure, and advance head.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["changeset_id"],
                "properties": {
                    "changeset_id": { "type": "string" },
                    "persist_to_disk": {
                        "type": "boolean",
                        "description": "Whether to reconcile disk authority and atomically persist merged files to disk (defaults to true when disk-backed; false is only permitted on in-memory pools because disk-backed workspaces enforce disk authority)."
                    }
                }
            }),
        },
    ]
}

/// Invokes a named MCP tool against `pool` under optional `transport_id` lease ownership,
/// returning structured JSON plus any optional multimodal image attachment.
pub fn call_tool_with_attachments(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    name: &str,
    arguments: Value,
) -> McpResult<ToolCallOutput> {
    if !is_known_tool(name) {
        return Err(McpError::UnknownTool {
            tool: name.to_owned(),
        });
    }

    let args_obj = match arguments {
        Value::Null => Value::Object(Map::new()),
        Value::Object(map) => Value::Object(map),
        _ => {
            return Err(McpError::InvalidParams {
                reason: format!("tool '{name}' arguments must be a JSON object"),
            });
        }
    };

    match name {
        "project.info" => handle_project_info(pool, args_obj).map(ToolCallOutput::json_only),
        "session.fork" => {
            handle_session_fork(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "session.close" => {
            handle_session_close(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "scene.query" => {
            handle_scene_query(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "scene.inspect" => {
            handle_scene_inspect(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "scene.patch" => {
            handle_scene_patch(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "script.put" => {
            handle_script_put(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "critic.check" => {
            handle_critic_check(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "critic.play" => {
            handle_critic_play(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "argus.diff_entity" => {
            handle_argus_diff_entity(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "argus.trace_input" => {
            handle_argus_trace_input(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "argus.diagnose_failure" => handle_argus_diagnose_failure(pool, transport_id, args_obj)
            .map(ToolCallOutput::json_only),
        "argus.screenshot" => handle_argus_screenshot(pool, transport_id, args_obj),
        "argus.lighting_audit" => {
            handle_argus_lighting_audit(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "asset.ingest" => handle_asset_ingest(pool, args_obj).map(ToolCallOutput::json_only),
        "asset.manifest" => handle_asset_manifest(pool, args_obj).map(ToolCallOutput::json_only),
        "asset.search" => handle_asset_search(pool, args_obj).map(ToolCallOutput::json_only),
        "shader.put" => {
            handle_shader_put(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "changeset.propose" => {
            handle_changeset_propose(pool, transport_id, args_obj).map(ToolCallOutput::json_only)
        }
        "workspace.commit_changeset" => {
            handle_workspace_commit_changeset(pool, args_obj).map(ToolCallOutput::json_only)
        }
        _ => Err(McpError::UnknownTool {
            tool: name.to_owned(),
        }),
    }
}

/// Invokes a named MCP tool against `pool` under optional `transport_id` lease ownership,
/// returning its structured JSON payload.
pub fn call_tool(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    name: &str,
    arguments: Value,
) -> McpResult<Value> {
    call_tool_with_attachments(pool, transport_id, name, arguments).map(|out| out.structured)
}

fn parse_tool_args<T: for<'de> Deserialize<'de>>(tool_name: &str, raw: Value) -> McpResult<T> {
    serde_json::from_value(raw).map_err(|err| McpError::InvalidParams {
        reason: format!("invalid arguments for '{tool_name}': {err}"),
    })
}

// =============================================================================
// 1. `project.info`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectInfoArgs {}

fn handle_project_info(pool: &Arc<SessionPool>, raw: Value) -> McpResult<Value> {
    let _: ProjectInfoArgs = parse_tool_args("project.info", raw)?;
    let base = pool.base();
    let cfg = &base.workspace.config;

    let scenes: Vec<String> = base.workspace.scenes.keys().cloned().collect();
    let prefabs: Vec<String> = base.workspace.prefabs.keys().cloned().collect();
    let scripts: Vec<String> = base.scripts.keys().cloned().collect();
    let shaders: Vec<String> = base.shaders.keys().cloned().collect();
    let ui_docs: Vec<String> = base.workspace.ui_docs.keys().cloned().collect();
    let gravity = [
        canonicalize_zero_f32(cfg.gravity[0]),
        canonicalize_zero_f32(cfg.gravity[1]),
        canonicalize_zero_f32(cfg.gravity[2]),
    ];

    Ok(json!({
        "name": cfg.name,
        "profile": cfg.profile,
        "physics_plane": cfg.physics_plane,
        "fixed_dt": cfg.fixed_dt,
        "gravity": gravity,
        "head_rev": base.base_rev,
        "scenes": scenes,
        "prefabs": prefabs,
        "scripts": scripts,
        "shaders": shaders,
        "ui_docs": ui_docs,
        "max_sessions": pool.max_sessions(),
        "active_sessions": pool.active_sessions(),
    }))
}

// =============================================================================
// 2. `session.fork`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionForkArgs {
    #[serde(default)]
    base_rev: Option<String>,
    #[serde(default)]
    scene: Option<String>,
}

fn handle_session_fork(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: SessionForkArgs = parse_tool_args("session.fork", raw)?;
    let (session_id, base_rev, scene) = pool.fork_session(
        args.base_rev.as_deref(),
        args.scene.as_deref(),
        transport_id.cloned(),
    )?;
    Ok(json!({
        "session_id": session_id.as_str(),
        "base_rev": base_rev,
        "scene": scene,
    }))
}

// =============================================================================
// 3. `session.close`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionCloseArgs {
    session_id: String,
}

fn handle_session_close(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: SessionCloseArgs = parse_tool_args("session.close", raw)?;
    let sim_id = SimSessionId(args.session_id);
    pool.close_session(&sim_id, transport_id)?;
    Ok(json!({
        "session_id": sim_id.as_str(),
        "closed": true,
    }))
}

// =============================================================================
// 4. `scene.query`
// =============================================================================

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneQueryFilter {
    #[serde(default)]
    components: Option<Vec<String>>,
    #[serde(default)]
    layer: Option<String>,
    #[serde(default)]
    name_glob: Option<String>,
    #[serde(default)]
    bbox: Option<Aabb3>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneQueryArgs {
    session_id: String,
    #[serde(default)]
    scene: Option<String>,
    #[serde(default)]
    filter: Option<SceneQueryFilter>,
    #[serde(default)]
    fields: Option<Vec<String>>,
    #[serde(default)]
    limit: Option<usize>,
}

/// Linear-time (`O(P * T)`) iterative wildcard glob matcher supporting `*` (zero or more chars)
/// and `?` (any single char) without exponential backtracking.
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();

    let mut p = 0usize;
    let mut t = 0usize;
    let mut star_idx: Option<usize> = None;
    let mut match_t = 0usize;

    while t < txt.len() {
        if p < pat.len() && (pat[p] == '?' || pat[p] == txt[t]) {
            p += 1;
            t += 1;
        } else if p < pat.len() && pat[p] == '*' {
            star_idx = Some(p);
            match_t = t;
            p += 1;
        } else if let Some(star_p) = star_idx {
            p = star_p + 1;
            match_t += 1;
            t = match_t;
        } else {
            return false;
        }
    }

    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }

    p == pat.len()
}

fn resolve_target_scene<'a>(
    session: &'a SimSession,
    explicit_scene: Option<&str>,
) -> McpResult<(String, &'a tethys_scene::LoadedScene)> {
    let target = match explicit_scene {
        Some(s) => s,
        None if !session.scene.is_empty() => session.scene.as_str(),
        None => {
            return Err(McpError::InvalidParams {
                reason: "workspace has no default active scene; specify 'scene' explicitly"
                    .to_owned(),
            });
        }
    };
    let (scene_dir, loaded) = session.workspace.lookup_scene(target).ok_or_else(|| {
        McpError::Scene(Box::new(SceneError::new(
            SceneErrorCode::ErrSceneNotFound,
            "/scene",
            format!("scene '{target}' not found in workspace"),
        )))
    })?;
    Ok((scene_dir.to_owned(), loaded))
}

fn extract_vec3_json(val: &Value) -> Option<[f32; 3]> {
    let arr = val.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        canonicalize_zero_f32(arr[0].as_f64()? as f32),
        canonicalize_zero_f32(arr[1].as_f64()? as f32),
        canonicalize_zero_f32(arr[2].as_f64()? as f32),
    ])
}

fn extract_quat_json(val: &Value) -> Option<Quat> {
    let arr = val.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let q = Quat::from_xyzw(
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
        arr[3].as_f64()? as f32,
    );
    let len_sq = q.length_squared();
    if len_sq <= 1.0e-24 {
        Some(Quat::IDENTITY)
    } else {
        Some(q.normalize())
    }
}

fn local_entity_matrix(entity: &ResolvedEntity) -> Option<Mat4> {
    if let Some(tf) = entity.components.get("Transform3D") {
        let pos = tf
            .get("pos")
            .and_then(extract_vec3_json)
            .unwrap_or([0.0, 0.0, 0.0]);
        let rot = tf
            .get("rot")
            .and_then(extract_quat_json)
            .unwrap_or(Quat::IDENTITY);
        let scale = tf
            .get("scale")
            .and_then(extract_vec3_json)
            .unwrap_or([1.0, 1.0, 1.0]);
        return Some(Mat4::from_scale_rotation_translation(
            Vec3::from_array(scale),
            rot,
            Vec3::from_array(pos),
        ));
    }
    if let Some(gt) = entity.components.get("GlobalTransform3D") {
        let col3 = gt.get("col3")?.as_array()?;
        if col3.len() == 4 {
            let pos = Vec3::new(
                col3[0].as_f64()? as f32,
                col3[1].as_f64()? as f32,
                col3[2].as_f64()? as f32,
            );
            return Some(Mat4::from_translation(pos));
        }
    }
    None
}

fn compute_world_positions(
    entities_by_id: &BTreeMap<String, ResolvedEntity>,
) -> BTreeMap<String, [f32; 3]> {
    let mut world_pos = BTreeMap::new();
    for (id, entity) in entities_by_id {
        let Some(mut acc_mat) = local_entity_matrix(entity) else {
            continue;
        };
        let mut cursor = entity.parent.as_deref();
        let mut visited = BTreeSet::from([id.as_str()]);
        while let Some(parent_id) = cursor {
            if !visited.insert(parent_id) {
                break;
            }
            let Some(parent_ent) = entities_by_id.get(parent_id) else {
                break;
            };
            if let Some(parent_mat) = local_entity_matrix(parent_ent) {
                acc_mat = parent_mat * acc_mat;
            }
            cursor = parent_ent.parent.as_deref();
        }
        let tr = acc_mat.w_axis;
        world_pos.insert(
            id.clone(),
            [
                canonicalize_zero_f32(tr.x),
                canonicalize_zero_f32(tr.y),
                canonicalize_zero_f32(tr.z),
            ],
        );
    }
    world_pos
}

fn extract_projected_field(
    field_spec: &str,
    entity: &ResolvedEntity,
    world_pos: Option<[f32; 3]>,
) -> Value {
    match field_spec {
        "entity" | "id" => Value::String(entity.id.clone()),
        "layer" => Value::String(entity.layer.clone()),
        "parent" => entity
            .parent
            .as_ref()
            .map_or(Value::Null, |p| Value::String(p.clone())),
        "prefab" => entity
            .prefab
            .as_ref()
            .map_or(Value::Null, |p| Value::String(p.clone())),
        "pos" => entity
            .components
            .get("Transform3D")
            .and_then(|tf| tf.get("pos"))
            .cloned()
            .or_else(|| world_pos.map(|p| json!(p)))
            .unwrap_or(Value::Null),
        "world_pos" => world_pos.map_or(Value::Null, |p| json!(p)),
        "components" => {
            let names: Vec<String> = entity.components.keys().cloned().collect();
            json!(names)
        }
        other => {
            if let Some(comp) = entity.components.get(other) {
                return json!(comp);
            }
            let mut parts = other.split('.');
            let Some(comp_name) = parts.next() else {
                return Value::Null;
            };
            let Some(field_name) = parts.next() else {
                return Value::Null;
            };
            let Some(mut cur_val) = entity
                .components
                .get(comp_name)
                .and_then(|c| c.get(field_name))
            else {
                return Value::Null;
            };
            for sub in parts {
                match cur_val {
                    Value::Array(arr) => {
                        let idx = match sub {
                            "x" | "0" => Some(0usize),
                            "y" | "1" => Some(1usize),
                            "z" | "2" => Some(2usize),
                            "w" | "3" => Some(3usize),
                            _ => sub.parse::<usize>().ok(),
                        };
                        if let Some(v) = idx.and_then(|i| arr.get(i)) {
                            cur_val = v;
                        } else {
                            return Value::Null;
                        }
                    }
                    Value::Object(map) => {
                        if let Some(v) = map.get(sub) {
                            cur_val = v;
                        } else {
                            return Value::Null;
                        }
                    }
                    _ => return Value::Null,
                }
            }
            cur_val.clone()
        }
    }
}

fn handle_scene_query(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: SceneQueryArgs = parse_tool_args("scene.query", raw)?;
    let filter = args.filter.unwrap_or_default();
    let validated_bbox = match filter.bbox {
        Some(ref bbox) => Some(bbox.validate("scene.query filter.bbox").map_err(|err| {
            McpError::InvalidParams {
                reason: err.to_string(),
            }
        })?),
        None => None,
    };
    let limit = args.limit.unwrap_or(DEFAULT_SCENE_QUERY_LIMIT);

    let columns: Vec<String> = match args.fields {
        Some(ref custom) if !custom.is_empty() => custom.clone(),
        _ => vec![
            "entity".to_owned(),
            "layer".to_owned(),
            "parent".to_owned(),
            "prefab".to_owned(),
            "pos".to_owned(),
            "components".to_owned(),
        ],
    };

    let sim_id = SimSessionId(args.session_id);
    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let (scene_dir, loaded_scene) = resolve_target_scene(session, args.scene.as_deref())?;

        let mut ordered_entities: Vec<ResolvedEntity> = Vec::new();
        let mut by_id: BTreeMap<String, ResolvedEntity> = BTreeMap::new();

        for (layer_name, layer_doc) in loaded_scene.ordered_layers() {
            for entity_spec in &layer_doc.entities {
                let resolved = resolve_entity(
                    entity_spec,
                    layer_name,
                    &session.workspace.resolved_prefabs,
                    &session.workspace.registry,
                )?;
                by_id.insert(resolved.id.clone(), resolved.clone());
                ordered_entities.push(resolved);
            }
        }

        let world_positions = compute_world_positions(&by_id);

        let mut total_matched = 0usize;
        let mut rows: Vec<Value> = Vec::new();

        for entity in &ordered_entities {
            if let Some(ref target_layer) = filter.layer
                && &entity.layer != target_layer
            {
                continue;
            }
            if let Some(ref pattern) = filter.name_glob
                && !glob_matches(pattern, &entity.id)
            {
                continue;
            }
            if let Some(ref req_comps) = filter.components {
                let has_all = req_comps.iter().all(|c| {
                    if c == "Parent" {
                        entity.parent.is_some()
                    } else {
                        entity.components.contains_key(c)
                    }
                });
                if !has_all {
                    continue;
                }
            }
            let wpos = world_positions.get(&entity.id).copied();
            if let Some(ref aabb) = validated_bbox {
                let Some(pos3) = wpos else {
                    continue;
                };
                if !aabb.contains_point(pos3) {
                    continue;
                }
            }

            total_matched += 1;
            if rows.len() < limit {
                let row: Vec<Value> = columns
                    .iter()
                    .map(|col| extract_projected_field(col, entity, wpos))
                    .collect();
                rows.push(Value::Array(row));
            }
        }

        let returned = rows.len();
        Ok(json!({
            "scene": scene_dir,
            "total_matched": total_matched,
            "returned": returned,
            "columns": columns,
            "rows": rows,
        }))
    })
}

// =============================================================================
// 5. `scene.inspect`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneInspectArgs {
    session_id: String,
    #[serde(default)]
    scene: Option<String>,
    entity: String,
}

fn handle_scene_inspect(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: SceneInspectArgs = parse_tool_args("scene.inspect", raw)?;
    let sim_id = SimSessionId(args.session_id);

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let (_scene_dir, loaded_scene) = resolve_target_scene(session, args.scene.as_deref())?;

        for (layer_name, layer_doc) in loaded_scene.ordered_layers() {
            if let Some(entity_spec) = layer_doc.entities.iter().find(|e| e.id == args.entity) {
                let resolved = resolve_entity(
                    entity_spec,
                    layer_name,
                    &session.workspace.resolved_prefabs,
                    &session.workspace.registry,
                )?;
                let removed: Vec<&String> = entity_spec.removed_components.iter().collect();
                return Ok(json!({
                    "entity": entity_spec.id,
                    "layer": layer_name,
                    "parent": entity_spec.parent,
                    "prefab": resolved.prefab.or_else(|| entity_spec.prefab.clone()),
                    "removed_components": removed,
                    "overrides": entity_spec.overrides,
                    "resolved_components": resolved.components,
                }));
            }
        }

        Err(McpError::Scene(Box::new(SceneError::new(
            SceneErrorCode::ErrEntityNotFound,
            "/entity",
            format!(
                "entity '{}' not found in scene '{}'",
                args.entity, loaded_scene.scene.id
            ),
        ))))
    })
}

// =============================================================================
// 6. `scene.patch`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenePatchArgs {
    session_id: String,
    ops: Vec<Value>,
    #[serde(default)]
    base_rev: Option<String>,
    #[serde(default)]
    scene: Option<String>,
}

fn handle_scene_patch(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: ScenePatchArgs = parse_tool_args("scene.patch", raw)?;
    let sim_id = SimSessionId(args.session_id);

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let effective_scene = args
            .scene
            .or_else(|| (!session.scene.is_empty()).then(|| session.scene.clone()));

        let mut patch_map = Map::new();
        patch_map.insert("schema_version".to_owned(), json!(PATCH_SCHEMA_VERSION));
        if let Some(ref base_rev) = args.base_rev {
            patch_map.insert("base_rev".to_owned(), Value::String(base_rev.clone()));
        }
        if let Some(ref scene_ref) = effective_scene {
            patch_map.insert("scene".to_owned(), Value::String(scene_ref.clone()));
        }
        patch_map.insert("ops".to_owned(), Value::Array(args.ops));
        let patch_val = Value::Object(patch_map);

        session
            .workspace
            .schemas
            .validate_value(SchemaKind::ScenePatch, &patch_val)?;
        let patch: ScenePatch = serde_json::from_value(patch_val).map_err(|err| {
            SceneError::new(SceneErrorCode::ErrSchemaValidation, "", err.to_string())
        })?;

        let (receipt, invalidated_scenes) = session.apply_scene_patch(&patch)?;
        let touched: Vec<String> = receipt.touched_files.into_iter().collect();

        Ok(json!({
            "prev_rev": receipt.prev_rev,
            "new_rev": receipt.new_rev,
            "applied_ops": receipt.applied_ops,
            "touched_files": touched,
            "static_colliders_invalidated_scenes": invalidated_scenes,
        }))
    })
}

// =============================================================================
// 7. `script.put`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptPutArgs {
    session_id: String,
    path: String,
    source: String,
    #[serde(default)]
    phase: Option<String>,
}

fn parse_script_phase(raw: Option<&str>) -> McpResult<Option<ScriptPhase>> {
    match raw {
        None => Ok(None),
        Some("pre_physics") => Ok(Some(ScriptPhase::PrePhysics)),
        Some("post_physics") => Ok(Some(ScriptPhase::PostPhysics)),
        Some(other) => Err(McpError::InvalidParams {
            reason: format!(
                "invalid script phase '{other}' (expected 'pre_physics' or 'post_physics')"
            ),
        }),
    }
}

const fn script_phase_str(phase: ScriptPhase) -> &'static str {
    match phase {
        ScriptPhase::PrePhysics => "pre_physics",
        ScriptPhase::PostPhysics => "post_physics",
    }
}

fn handle_script_put(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: ScriptPutArgs = parse_tool_args("script.put", raw)?;
    let requested_phase = parse_script_phase(args.phase.as_deref())?;
    let sim_id = SimSessionId(args.session_id);

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let outcome = session.put_script(&args.path, &args.source, requested_phase, |op| {
            measure_wall_time_ms(op)
        })?;

        Ok(json!({
            "path": outcome.path,
            "phase": script_phase_str(outcome.phase),
            "validated": true,
            "hot_reload_ms": quantize_1e3(outcome.hot_reload_ms),
            "queried_components": outcome.queried_components,
            "exported_functions": outcome.exported_functions,
        }))
    })
}

// =============================================================================
// 8. `critic.check`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CriticCheckArgs {
    session_id: String,
    #[serde(default)]
    scene: Option<String>,
    #[serde(default)]
    resting_contact_slop_m: Option<f32>,
    #[serde(default)]
    thin_wall_threshold_m: Option<f32>,
}

fn handle_critic_check(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: CriticCheckArgs = parse_tool_args("critic.check", raw)?;
    let sim_id = SimSessionId(args.session_id);

    let options = CheckOptions {
        scene: args.scene,
        resting_contact_slop_m: args
            .resting_contact_slop_m
            .unwrap_or(DEFAULT_RESTING_CONTACT_SLOP_M),
        thin_wall_threshold_m: args
            .thin_wall_threshold_m
            .unwrap_or(DEFAULT_THIN_WALL_THRESHOLD_M),
    };

    let catalog = pool.base().asset_catalog_snapshot();
    let base_validator = pool.base().shader_validator();
    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let shader_profiles: BTreeMap<String, ShaderPipelineProfile> = session
            .compiled_shaders
            .iter()
            .map(|(path, artifact)| (path.clone(), artifact.profile))
            .collect();
        let validator = base_validator.with_profiles(shader_profiles);
        let (report, elapsed_ms) = measure_wall_time_ms(|| {
            critic_check_with_assets_and_shaders(
                &session.workspace,
                &session.scripts,
                &session.shaders,
                &options,
                Some(catalog.as_ref()),
                Some(&validator),
            )
        });

        Ok(json!({
            "ok": report.ok,
            "elapsed_ms": quantize_1e3(elapsed_ms),
            "checked_scenes": report.checked_scenes,
            "checked_scripts": report.checked_scripts,
            "checked_shaders": report.checked_shaders,
            "checked_entities": report.checked_entities,
            "diagnostics": report.diagnostics,
        }))
    })
}

// =============================================================================
// 9. `critic.play`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CriticPlayArgs {
    session_id: String,
    #[serde(default)]
    scene: Option<String>,
    scenario: PlayScenario,
    #[serde(default)]
    seeds: Vec<u64>,
    #[serde(default)]
    invariants: Vec<PlayInvariant>,
    #[serde(default)]
    budgets: PlayBudgets,
    max_ticks: u64,
    #[serde(default)]
    recorder_config: Option<FlightRecorderConfig>,
    #[serde(default)]
    limits: Option<PlayLimits>,
    #[serde(default)]
    network_sim: Option<PlayNetworkSimConfig>,
}

fn resolve_play_scene_hint(session: &SimSession, args: &CriticPlayArgs) -> Option<String> {
    if let Some(ref explicit) = args.scene {
        return Some(explicit.clone());
    }
    match &args.scenario {
        PlayScenario::Replay { replay } => Some(replay.scene.clone()),
        PlayScenario::ReplayBytes { bytes } => ReplayFile::from_bytes(bytes)
            .ok()
            .map(|decoded| decoded.scene),
        PlayScenario::Timeline { .. } | PlayScenario::NavBot(_) => {
            if !session.scene.is_empty() {
                Some(session.scene.clone())
            } else {
                session.workspace.config.entry_scene.clone()
            }
        }
    }
}

fn handle_critic_play(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: CriticPlayArgs = parse_tool_args("critic.play", raw)?;
    let sim_id = SimSessionId(args.session_id.clone());
    let budgets = args.budgets.clone();
    let eval_gpu_budgets = budgets.has_gpu_budgets();

    enum PlayInsertStage {
        Inserted {
            run_id: String,
            report: tethys_argus::PlayReport,
        },
        DeferredGpuEval {
            recorded_run: Box<tethys_argus::RecordedRun>,
            gpu_requests: Vec<ScreenshotRequestData>,
            compiled_shaders: BTreeMap<String, Arc<tethys_render::CompiledShaderArtifact>>,
        },
    }

    let catalog = pool.base().asset_catalog_snapshot();
    let (stage, elapsed_ms, ticks_per_sec) =
        pool.with_session(&sim_id, transport_id, |session, cancel_flag| {
            let scene_hint = resolve_play_scene_hint(session, &args);
            let shared_static = match scene_hint.as_deref() {
                Some(target) if session.workspace.lookup_scene(target).is_some() => Some(
                    session.get_or_build_static_colliders_with_assets(target, catalog.as_ref())?,
                ),
                _ => None,
            };

            let effective_request_scene = match (&args.scene, &args.scenario) {
                (Some(s), _) => Some(s.clone()),
                (None, PlayScenario::Timeline { .. } | PlayScenario::NavBot(_))
                    if !session.scene.is_empty() =>
                {
                    Some(session.scene.clone())
                }
                (None, _) => None,
            };

            let play_request = PlayRequest {
                scene: effective_request_scene,
                scenario: args.scenario,
                seeds: args.seeds,
                max_ticks: args.max_ticks,
                invariants: args.invariants,
                budgets: args.budgets,
                recorder_config: args.recorder_config,
                limits: args.limits,
                network_sim: args.network_sim,
            };

            let (outcome_res, elapsed_ms) = measure_wall_time_ms(|| {
                critic_play_with_assets(
                    &session.workspace,
                    &session.scripts,
                    &play_request,
                    shared_static,
                    Some(catalog.as_ref()),
                    Some(cancel_flag.as_ref()),
                )
            });
            let outcome = outcome_res?;

            let elapsed_secs = elapsed_ms / 1_000.0;
            let ticks_per_sec = if elapsed_secs > 1.0e-9 {
                (outcome.report.total_ticks as f64) / elapsed_secs
            } else {
                0.0
            };

            if eval_gpu_budgets {
                let retained_ticks = outcome
                    .report
                    .seed_results
                    .iter()
                    .find(|s| s.seed == outcome.report.retained_seed)
                    .map_or(outcome.report.total_ticks, |s| s.ticks_executed);
                let sampled_ticks = budgets.resolved_gpu_budget_ticks(retained_ticks);
                let gpu_requests = prepare_gpu_budget_tick_requests(
                    &outcome.recorded_run,
                    &catalog,
                    &sampled_ticks,
                    DEFAULT_SCREENSHOT_WIDTH,
                    DEFAULT_SCREENSHOT_HEIGHT,
                )?;
                let compiled_shaders = session.compiled_shaders.clone();
                Ok((
                    PlayInsertStage::DeferredGpuEval {
                        recorded_run: Box::new(outcome.recorded_run),
                        gpu_requests,
                        compiled_shaders,
                    },
                    elapsed_ms,
                    ticks_per_sec,
                ))
            } else {
                let report = outcome.report;
                let run_id =
                    session.insert_run_with_catalog(outcome.recorded_run, Arc::clone(&catalog));
                Ok((
                    PlayInsertStage::Inserted { run_id, report },
                    elapsed_ms,
                    ticks_per_sec,
                ))
            }
        })?;

    // SimSession lock is now completely released before any optional offscreen GPU budget pass.
    let (run_id, report, gpu_budget_evaluation_json) = match stage {
        PlayInsertStage::Inserted { run_id, report } => (run_id, report, None),
        PlayInsertStage::DeferredGpuEval {
            mut recorded_run,
            gpu_requests,
            compiled_shaders,
        } => {
            let gpu_eval = pool.with_offscreen_renderer(
                DEFAULT_SCREENSHOT_WIDTH,
                DEFAULT_SCREENSHOT_HEIGHT,
                |engine| {
                    engine.evaluate_gpu_budget_requests(
                        &gpu_requests,
                        &budgets,
                        &compiled_shaders,
                        None,
                    )
                },
            )?;
            if !gpu_eval.violations.is_empty() {
                let retained_seed = recorded_run.report.retained_seed;
                if let Some(retained) = recorded_run
                    .report
                    .seed_results
                    .iter_mut()
                    .find(|s| s.seed == retained_seed)
                {
                    retained
                        .budget_violations
                        .extend(gpu_eval.violations.iter().cloned());
                    retained.passed = false;
                }
                recorded_run.report.passed = false;
            }
            let report = recorded_run.report.clone();
            let run_id = pool.with_session(&sim_id, transport_id, |session, _| {
                Ok(session.insert_run_with_catalog(*recorded_run, catalog))
            })?;
            let gpu_eval_json = json!({
                "samples": gpu_eval.samples,
                "violations": gpu_eval.violations,
                "adapter": {
                    "name": gpu_eval.adapter_name,
                    "backend": gpu_eval.adapter_backend,
                    "is_software": gpu_eval.adapter_is_software,
                }
            });
            (run_id, report, Some(gpu_eval_json))
        }
    };

    let mut response = json!({
        "run_id": run_id,
        "passed": report.passed,
        "elapsed_ms": quantize_1e3(elapsed_ms),
        "ticks_per_sec": quantize_1e3(ticks_per_sec),
        "retained_seed": report.retained_seed,
        "seeds_run": report.seeds_run,
        "total_ticks": report.total_ticks,
        "seed_results": report.seed_results,
        "failed_assertions": report.failed_assertions,
    });
    if let Some(gpu_eval_val) = gpu_budget_evaluation_json
        && let Some(obj) = response.as_object_mut()
    {
        obj.insert("gpu_budget_evaluation".to_owned(), gpu_eval_val);
    }
    Ok(response)
}

// =============================================================================
// 10. `argus.diff_entity`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArgusDiffEntityArgs {
    session_id: String,
    run_id: String,
    entity: String,
    tick_a: u64,
    tick_b: u64,
    #[serde(default)]
    max_tokens: Option<usize>,
}

fn handle_argus_diff_entity(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: ArgusDiffEntityArgs = parse_tool_args("argus.diff_entity", raw)?;
    let sim_id = SimSessionId(args.session_id);

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let run = session.get_run(&args.run_id)?;
        let report = diff_entity(run, &args.entity, args.tick_a, args.tick_b, args.max_tokens)?;
        serde_json::to_value(report).map_err(|err| McpError::Internal {
            reason: format!("failed to serialize EntityDiffReport: {err}"),
        })
    })
}

// =============================================================================
// 11. `argus.trace_input`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArgusTraceInputArgs {
    session_id: String,
    run_id: String,
    tick: u64,
    action: String,
}

fn handle_argus_trace_input(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: ArgusTraceInputArgs = parse_tool_args("argus.trace_input", raw)?;
    let sim_id = SimSessionId(args.session_id);

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let run = session.get_run(&args.run_id)?;
        let report = trace_input(run, args.tick, &args.action)?;
        serde_json::to_value(report).map_err(|err| McpError::Internal {
            reason: format!("failed to serialize InputTraceReport: {err}"),
        })
    })
}

// =============================================================================
// 12. `argus.diagnose_failure`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArgusDiagnoseFailureArgs {
    session_id: String,
    run_id: String,
    assertion_id: String,
    #[serde(default)]
    max_tokens: Option<usize>,
}

fn handle_argus_diagnose_failure(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: ArgusDiagnoseFailureArgs = parse_tool_args("argus.diagnose_failure", raw)?;
    let sim_id = SimSessionId(args.session_id);

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let run = session.get_run(&args.run_id)?;
        let diagnosis = diagnose_failure(run, &args.assertion_id, args.max_tokens)?;
        serde_json::to_value(diagnosis).map_err(|err| McpError::Internal {
            reason: format!("failed to serialize FailureDiagnosis: {err}"),
        })
    })
}

// =============================================================================
// 13. `argus.screenshot`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArgusScreenshotArgs {
    session_id: String,
    run_id: String,
    tick: u64,
    #[serde(default)]
    camera: Option<ScreenshotCameraOverride>,
    #[serde(default)]
    resolution: Option<[u32; 2]>,
    #[serde(default)]
    overlays: Option<Vec<String>>,
    #[serde(default)]
    debug_view: Option<String>,
    #[serde(default)]
    upscaler: Option<String>,
    #[serde(default)]
    render_scale: Option<f32>,
    #[serde(default)]
    format: Option<String>,
}

fn parse_screenshot_overlays(raw: Option<Vec<String>>) -> McpResult<BTreeSet<ArgusOverlayKind>> {
    let mut out = BTreeSet::new();
    let Some(items) = raw else {
        return Ok(out);
    };
    for item in items {
        let kind = match item.as_str() {
            "set_of_mark" => ArgusOverlayKind::SetOfMark,
            "colliders" => ArgusOverlayKind::Colliders,
            "velocities" => ArgusOverlayKind::Velocities,
            "navmesh" => ArgusOverlayKind::Navmesh,
            other => {
                return Err(McpError::InvalidParams {
                    reason: format!(
                        "invalid argus.screenshot overlay '{other}' (expected 'set_of_mark', 'colliders', 'velocities', or 'navmesh')"
                    ),
                });
            }
        };
        out.insert(kind);
    }
    Ok(out)
}

fn parse_screenshot_debug_view(raw: Option<&str>) -> McpResult<DebugView> {
    match raw {
        None | Some("final") => Ok(DebugView::Final),
        Some("albedo") => Ok(DebugView::Albedo),
        Some("normals") => Ok(DebugView::Normals),
        Some("depth") => Ok(DebugView::Depth),
        Some("motion_vectors") => Ok(DebugView::MotionVectors),
        Some("reactive_mask") => Ok(DebugView::ReactiveMask),
        Some("gi_probes") => Ok(DebugView::GiProbes),
        Some("overdraw") => Ok(DebugView::Overdraw),
        Some(other) => Err(McpError::InvalidParams {
            reason: format!(
                "invalid argus.screenshot debug_view '{other}' (expected 'final', 'albedo', 'normals', 'depth', 'motion_vectors', 'reactive_mask', 'gi_probes', or 'overdraw')"
            ),
        }),
    }
}

fn parse_screenshot_upscaler_mode(
    upscaler: Option<&str>,
    render_scale: Option<f32>,
) -> McpResult<TemporalUpscalerMode> {
    let scale = render_scale.unwrap_or(1.0);
    let tsr_cfg = TsrConfig {
        render_scale: scale,
        ..TsrConfig::default()
    }
    .canonicalized();
    tsr_cfg.validate().map_err(|err| McpError::InvalidParams {
        reason: format!("invalid argus.screenshot render_scale: {err}"),
    })?;

    match upscaler {
        None | Some("passthrough") => Ok(TemporalUpscalerMode::Passthrough),
        Some("mit_tsr") => Ok(TemporalUpscalerMode::MitTsr(tsr_cfg)),
        Some(other) => Err(McpError::InvalidParams {
            reason: format!(
                "invalid argus.screenshot upscaler '{other}' (expected 'passthrough' or 'mit_tsr')"
            ),
        }),
    }
}

fn parse_screenshot_format(raw: Option<&str>) -> McpResult<ScreenshotFormat> {
    match raw {
        None | Some("png") => Ok(ScreenshotFormat::Png),
        Some("webp") => Ok(ScreenshotFormat::Webp),
        Some(other) => Err(McpError::InvalidParams {
            reason: format!("invalid argus.screenshot format '{other}' (expected 'png' or 'webp')"),
        }),
    }
}

fn handle_argus_screenshot(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<ToolCallOutput> {
    // 1. Validate all input parameters strictly BEFORE acquiring any session or GPU lock.
    let args: ArgusScreenshotArgs = parse_tool_args("argus.screenshot", raw)?;
    let [width, height] = args
        .resolution
        .unwrap_or([DEFAULT_SCREENSHOT_WIDTH, DEFAULT_SCREENSHOT_HEIGHT]);
    if width == 0
        || height == 0
        || width > MAX_SCREENSHOT_DIMENSION
        || height > MAX_SCREENSHOT_DIMENSION
    {
        return Err(McpError::InvalidParams {
            reason: format!(
                "argus.screenshot resolution [{width}, {height}] out of supported range 1..={MAX_SCREENSHOT_DIMENSION}"
            ),
        });
    }
    if let Some(ref cam_ov) = args.camera {
        cam_ov.validate_raw()?;
    }
    let overlays = parse_screenshot_overlays(args.overlays)?;
    let debug_view = parse_screenshot_debug_view(args.debug_view.as_deref())?;
    let upscaler_mode =
        parse_screenshot_upscaler_mode(args.upscaler.as_deref(), args.render_scale)?;
    let format = parse_screenshot_format(args.format.as_deref())?;

    // 2. Acquire `SimSession` lock ONLY long enough to reconstruct the historical `World` at
    //    `args.tick` (plus any bounded temporal prefix ticks strictly prior to `args.tick`) and
    //    clone immutable play-time snapshot data, then RELEASE the session lock.
    let sim_id = SimSessionId(args.session_id.clone());
    let (
        scratch_world,
        prefix_worlds,
        world_profile,
        scene_snapshot,
        geometry,
        scene,
        catalog,
        session_compiled_shaders,
        nav_world,
        bot_path,
    ) = pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let (run, catalog) = session.get_run_with_catalog(&args.run_id)?;
        let world_profile = run
            .scene_snapshot
            .world_profile
            .world_profile()
            .map_err(|err| McpError::InvalidParams {
                reason: format!("invalid recorded world_profile: {err}"),
            })?;
        let mut scratch_world = run.build_scratch_world()?;
        run.recorder
            .reconstruct_ecs_at(args.tick, &mut scratch_world)?;

        let segment_start = run.recorder.oldest_reconstructible_tick().unwrap_or(0);
        let prefix_start = if debug_view.requires_prepass() {
            if args.tick > 0 && args.tick > segment_start {
                Some(args.tick - 1)
            } else {
                None
            }
        } else if debug_view == DebugView::Final
            && world_profile != WorldProfile::Pure2D
            && matches!(upscaler_mode, TemporalUpscalerMode::MitTsr(_))
        {
            if args.tick > segment_start {
                Some(segment_start.max(args.tick.saturating_sub(TSR_SCREENSHOT_WARMUP_TICKS)))
            } else {
                None
            }
        } else {
            None
        };

        let mut prefix_worlds: Vec<(u64, tethys_ecs::World)> = Vec::new();
        if let Some(start_tick) = prefix_start {
            for t in start_tick..args.tick {
                let mut prefix_world = run.build_scratch_world()?;
                if run
                    .recorder
                    .reconstruct_ecs_at(t, &mut prefix_world)
                    .is_ok()
                {
                    prefix_worlds.push((t, prefix_world));
                } else {
                    // Treat any un-reconstructible gap as a segment boundary.
                    prefix_worlds.clear();
                }
            }
        }

        Ok((
            scratch_world,
            prefix_worlds,
            world_profile,
            run.scene_snapshot.clone(),
            run.geometry.clone(),
            run.report.scene.clone(),
            catalog,
            session.compiled_shaders.clone(),
            (!run.nav_world.is_none()).then(|| run.nav_world.clone()),
            run.bot_path.clone(),
        ))
    })?;

    // 3. Validate merged camera + projection matrices strictly BEFORE initializing `wgpu`.
    let camera = build_and_validate_render_camera_for_world(
        &scratch_world,
        &scene_snapshot.camera,
        args.camera.as_ref(),
        [width, height],
        world_profile,
    )?;

    let mut temporal_prefix = Vec::with_capacity(prefix_worlds.len());
    for (prefix_tick, prefix_world) in prefix_worlds {
        let prefix_camera = build_and_validate_render_camera_for_world(
            &prefix_world,
            &scene_snapshot.camera,
            args.camera.as_ref(),
            [width, height],
            world_profile,
        )?;
        temporal_prefix.push(TemporalScreenshotPrefixFrame {
            tick: prefix_tick,
            world: prefix_world,
            camera: prefix_camera,
        });
    }

    let request_data = ScreenshotRequestData {
        tick: args.tick,
        scene: scene.clone(),
        world: scratch_world,
        scene_snapshot,
        geometry,
        catalog,
        camera,
        width,
        height,
        overlays: overlays.clone(),
        debug_view,
        format,
        temporal_prefix,
        upscaler_mode,
        nav_world,
        bot_path,
    };

    // 4. Lazily acquire/initialize the offscreen `wgpu` engine (with NO `SimSession` lock held)
    //    and render the deterministic single-frame capture with session-isolated custom shaders.
    let capture = pool.with_offscreen_renderer(width, height, |engine| {
        engine.capture_screenshot_with_shaders(&request_data, &session_compiled_shaders)
    })?;

    let mut overlay_names: Vec<&'static str> = overlays.iter().map(|k| k.as_str()).collect();
    overlay_names.sort_unstable();

    let mut frame_counters = json!({
        "draw_calls": capture.frame_counters.draw_calls,
        "triangles": capture.frame_counters.triangles,
        "vram_estimate_bytes": capture.frame_counters.vram_estimate_bytes,
        "executed_passes": capture.frame_counters.executed_passes,
        "culled_passes": capture.frame_counters.culled_passes,
    });
    if let Some(overdraw_ratio) = capture.frame_counters.overdraw_ratio
        && let Some(obj) = frame_counters.as_object_mut()
    {
        obj.insert("overdraw_ratio".to_owned(), json!(overdraw_ratio));
    }

    let structured = json!({
        "session_id": args.session_id,
        "run_id": args.run_id,
        "tick": args.tick,
        "scene": scene,
        "width": capture.width,
        "height": capture.height,
        "format": capture.format.as_str(),
        "mime_type": capture.format.mime_type(),
        "byte_len": capture.encoded_bytes.len(),
        "image_blake3": capture.image_blake3,
        "debug_view": debug_view.as_str(),
        "overlays": overlay_names,
        "adapter": {
            "name": capture.adapter_name,
            "backend": capture.adapter_backend,
            "is_software": capture.adapter_is_software,
        },
        "set_of_mark": capture.set_of_mark.mapping,
        "set_of_mark_entries": capture.set_of_mark.entries,
        "frame_counters": frame_counters,
    });

    Ok(ToolCallOutput::with_image(
        structured,
        capture.format.mime_type(),
        capture.base64_data,
    ))
}

// =============================================================================
// 14. `argus.lighting_audit`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArgusLightingAuditArgs {
    session_id: String,
    run_id: String,
    tick: u64,
    #[serde(default)]
    camera: Option<ScreenshotCameraOverride>,
    #[serde(default)]
    resolution: Option<[u32; 2]>,
    #[serde(default)]
    focus_entity: Option<String>,
    #[serde(default)]
    overdraw_threshold: Option<u32>,
    #[serde(default)]
    upscaler: Option<String>,
    #[serde(default)]
    render_scale: Option<f32>,
}

fn handle_argus_lighting_audit(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    // 1. Validate all input parameters strictly BEFORE acquiring any session or GPU lock.
    let args: ArgusLightingAuditArgs = parse_tool_args("argus.lighting_audit", raw)?;
    let [width, height] = args
        .resolution
        .unwrap_or([DEFAULT_SCREENSHOT_WIDTH, DEFAULT_SCREENSHOT_HEIGHT]);
    if width == 0
        || height == 0
        || width > MAX_SCREENSHOT_DIMENSION
        || height > MAX_SCREENSHOT_DIMENSION
    {
        return Err(McpError::InvalidParams {
            reason: format!(
                "argus.lighting_audit resolution [{width}, {height}] out of supported range 1..={MAX_SCREENSHOT_DIMENSION}"
            ),
        });
    }
    if let Some(ref cam_ov) = args.camera {
        cam_ov.validate_raw()?;
    }
    let overdraw_threshold = args
        .overdraw_threshold
        .unwrap_or(DEFAULT_OVERDRAW_THRESHOLD);
    if overdraw_threshold < 1 {
        return Err(McpError::InvalidParams {
            reason: format!(
                "argus.lighting_audit overdraw_threshold ({overdraw_threshold}) must be >= 1"
            ),
        });
    }
    let upscaler_mode =
        parse_screenshot_upscaler_mode(args.upscaler.as_deref(), args.render_scale)?;

    // 2. Acquire `SimSession` lock ONLY long enough to validate `run_id`, `tick`, optional explicit
    //    `focus_entity`, reconstruct `World` at `args.tick` (+ TSR prefix if `MitTsr`), and clone
    //    immutable snapshot/catalog/compiled shaders, then RELEASE the session lock.
    let sim_id = SimSessionId(args.session_id.clone());
    let (
        scratch_world,
        prefix_worlds,
        world_profile,
        scene_snapshot,
        geometry,
        scene,
        entity_ids,
        catalog,
        session_compiled_shaders,
    ) = pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let (run, catalog) = session.get_run_with_catalog(&args.run_id)?;
        let world_profile = run
            .scene_snapshot
            .world_profile
            .world_profile()
            .map_err(|err| McpError::InvalidParams {
                reason: format!("invalid recorded world_profile: {err}"),
            })?;
        let mut scratch_world = run.build_scratch_world()?;
        run.recorder
            .reconstruct_ecs_at(args.tick, &mut scratch_world)?;

        if let Some(ref focus_name) = args.focus_entity {
            let exists_in_run = run.entity_ids.contains_key(focus_name)
                || scratch_world
                    .iter_entities()
                    .any(|e| scratch_world.stable_name(e) == Some(focus_name.as_str()));
            if !exists_in_run {
                return Err(McpError::InvalidParams {
                    reason: format!(
                        "argus.lighting_audit focus_entity '{focus_name}' not found in run '{}'",
                        args.run_id
                    ),
                });
            }
        }

        let segment_start = run.recorder.oldest_reconstructible_tick().unwrap_or(0);
        let prefix_start = if world_profile != WorldProfile::Pure2D
            && matches!(upscaler_mode, TemporalUpscalerMode::MitTsr(_))
            && args.tick > segment_start
        {
            Some(segment_start.max(args.tick.saturating_sub(TSR_SCREENSHOT_WARMUP_TICKS)))
        } else {
            None
        };

        let mut prefix_worlds: Vec<(u64, tethys_ecs::World)> = Vec::new();
        if let Some(start_tick) = prefix_start {
            for t in start_tick..args.tick {
                let mut prefix_world = run.build_scratch_world()?;
                if run
                    .recorder
                    .reconstruct_ecs_at(t, &mut prefix_world)
                    .is_ok()
                {
                    prefix_worlds.push((t, prefix_world));
                } else {
                    prefix_worlds.clear();
                }
            }
        }

        Ok((
            scratch_world,
            prefix_worlds,
            world_profile,
            run.scene_snapshot.clone(),
            run.geometry.clone(),
            run.report.scene.clone(),
            run.entity_ids.clone(),
            catalog,
            session.compiled_shaders.clone(),
        ))
    })?;

    // 3. Validate merged camera + projection matrices strictly BEFORE initializing `wgpu`.
    let camera = build_and_validate_render_camera_for_world(
        &scratch_world,
        &scene_snapshot.camera,
        args.camera.as_ref(),
        [width, height],
        world_profile,
    )?;

    let mut temporal_prefix = Vec::with_capacity(prefix_worlds.len());
    for (prefix_tick, prefix_world) in prefix_worlds {
        let prefix_camera = build_and_validate_render_camera_for_world(
            &prefix_world,
            &scene_snapshot.camera,
            args.camera.as_ref(),
            [width, height],
            world_profile,
        )?;
        temporal_prefix.push(TemporalScreenshotPrefixFrame {
            tick: prefix_tick,
            world: prefix_world,
            camera: prefix_camera,
        });
    }

    let request_data = LightingAuditRequestData {
        tick: args.tick,
        scene,
        world: scratch_world,
        scene_snapshot,
        geometry,
        catalog,
        entity_ids,
        camera,
        width,
        height,
        temporal_prefix,
        upscaler_mode,
        focus_entity: args.focus_entity,
        overdraw_threshold,
    };

    // 4. Lazily acquire/initialize the offscreen `wgpu` engine (with NO `SimSession` lock held)
    //    and execute the pure-JSON lighting + overdraw + focus-contrast audit (ZERO image tokens).
    let capture = pool.with_offscreen_renderer(width, height, |engine| {
        engine.run_lighting_audit_with_shaders(&request_data, &session_compiled_shaders)
    })?;

    let report = &capture.report;
    let focus_contrast = report.focus.as_ref().map(|fc| {
        json!({
            "entity_id": {
                "index": fc.entity_id.index,
                "generation": fc.entity_id.generation,
            },
            "entity_name": fc.entity_name,
            "silhouette_pixels": fc.silhouette_pixels,
            "background_pixels": fc.background_pixels,
            "focus_mean_luminance": fc.focus_mean_luminance,
            "halo_mean_luminance": fc.halo_mean_luminance,
            "contrast_ratio": fc.contrast_ratio,
            "occluded_or_absent": fc.occluded_or_absent,
        })
    });

    Ok(json!({
        "run_id": args.run_id,
        "tick": args.tick,
        "resolution": report.output_dimensions,
        "internal_resolution": report.internal_dimensions,
        "luminance": {
            "mean": report.mean_luminance,
            "median": report.median_luminance,
            "p95": report.p95_luminance,
            "burned_pixels": report.burned_pixels,
            "burned_pixels_pct": report.burned_pixels_pct,
            "crushed_pixels": report.crushed_pixels,
            "crushed_pixels_pct": report.crushed_pixels_pct,
            "log2_histogram": report.log2_histogram,
        },
        "focus_contrast": focus_contrast,
        "overdraw": {
            "overdraw_ratio": report.overdraw.overdraw_ratio,
            "covered_overdraw_mean": report.overdraw.covered_overdraw_mean,
            "covered_pixels": report.overdraw.covered_pixels,
            "total_internal_pixels": report.overdraw.total_internal_pixels,
            "total_stencil_writes": report.overdraw.total_stencil_writes,
            "max_overdraw": report.overdraw.max_overdraw,
            "saturated_stencil_pixels": report.overdraw.saturated_stencil_pixels,
            "threshold": report.overdraw.threshold,
            "pixels_over_threshold": report.overdraw.pixels_over_threshold,
            "pixels_over_threshold_pct": report.overdraw.pixels_over_threshold_pct,
        },
        "diagnostics": {
            "underexposed": report.underexposed,
            "overexposed": report.overexposed,
            "low_focus_contrast": report.low_focus_contrast,
            "excessive_overdraw": report.excessive_overdraw,
        },
        "frame_counters": {
            "draw_calls": capture.frame_counters.draw_calls,
            "triangles": capture.frame_counters.triangles,
            "vram_estimate_bytes": capture.frame_counters.vram_estimate_bytes,
            "overdraw_ratio": capture.frame_counters.overdraw_ratio,
            "executed_passes": capture.frame_counters.executed_passes,
            "culled_passes": capture.frame_counters.culled_passes,
        },
        "adapter": {
            "name": capture.adapter_name,
            "backend": capture.adapter_backend,
            "is_software": capture.adapter_is_software,
        },
    }))
}

// =============================================================================
// 14. `asset.ingest`
// =============================================================================

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AssetIngestOptionsArgs {
    collider_mode: Option<ColliderMode>,
    scale_override: Option<f32>,
    color_space: Option<TextureColorSpace>,
    filter: Option<TextureFilter>,
    fast_preview: Option<bool>,
    vhacd_max_hulls: Option<u32>,
    project_profile: Option<AssetProjectProfile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetIngestArgs {
    paths: Vec<String>,
    #[serde(default)]
    options: Option<AssetIngestOptionsArgs>,
}

const fn map_project_profile(profile: ProjectProfile) -> AssetProjectProfile {
    match profile {
        ProjectProfile::Pure2D => AssetProjectProfile::Pure2D,
        ProjectProfile::Side25D => AssetProjectProfile::Side25D,
        ProjectProfile::Hd2D => AssetProjectProfile::Hd2D,
        ProjectProfile::Full3D => AssetProjectProfile::Full3D,
    }
}

fn handle_asset_ingest(pool: &Arc<SessionPool>, raw: Value) -> McpResult<Value> {
    let args: AssetIngestArgs = parse_tool_args("asset.ingest", raw)?;
    let default_profile = map_project_profile(pool.base().workspace.config.profile);
    let raw_opts = args.options.unwrap_or_default();

    let ingest_options = IngestOptions {
        collider_mode: raw_opts.collider_mode,
        scale_override: raw_opts.scale_override,
        color_space: raw_opts.color_space,
        filter: raw_opts.filter,
        fast_preview: raw_opts.fast_preview.unwrap_or(false),
        vhacd_max_hulls: raw_opts.vhacd_max_hulls,
        project_profile: raw_opts.project_profile.unwrap_or(default_profile),
    };

    // Execute parallel rayon asset ingestion completely outside `SessionPool::state` and outside
    // every `SimSession` mutex so active playtests and edits are never blocked!
    let (batch, catalog_rev) = pool
        .asset_store()
        .ingest_batch(&args.paths, &ingest_options)?;

    let total = batch.outcomes.len();
    let ingested: Vec<Value> = batch
        .outcomes
        .into_iter()
        .map(|outcome| {
            json!({
                "asset_id": outcome.manifest.asset_id,
                "content_hash": outcome.manifest.content_hash,
                "kind": outcome.manifest.kind,
                "cook_quality": outcome.manifest.cook_quality,
                "cache_hit": outcome.cache_hit,
                "background_upgrade_scheduled": outcome.background_upgrade_scheduled,
                "warnings": outcome.manifest.warnings,
            })
        })
        .collect();

    Ok(json!({
        "ingested": ingested,
        "cache_hits": batch.cache_hits,
        "total": total,
        "catalog_rev": catalog_rev,
    }))
}

// =============================================================================
// 14. `asset.manifest`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetManifestArgs {
    handle_or_path: String,
}

fn handle_asset_manifest(pool: &Arc<SessionPool>, raw: Value) -> McpResult<Value> {
    let args: AssetManifestArgs = parse_tool_args("asset.manifest", raw)?;
    if !args.handle_or_path.starts_with("b3_") {
        let _ = normalize_and_validate_asset_path(&args.handle_or_path)?;
    }

    let catalog = pool.asset_catalog_snapshot();
    let Some(manifest) = catalog.get(&args.handle_or_path) else {
        return Err(McpError::from(AssetError::not_found(&args.handle_or_path)));
    };

    let pruned = manifest.pruned_for_token_budget(MANIFEST_TARGET_MAX_TOKENS - 1);
    let canonical = pruned.to_canonical_json_value()?;
    Ok(canonical)
}

// =============================================================================
// 15. `asset.search`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetSearchArgs {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

fn parse_asset_kind_filter(raw: Option<&str>) -> McpResult<Option<AssetKind>> {
    let Some(kind_str) = raw else {
        return Ok(None);
    };
    let parsed: AssetKind =
        serde_json::from_value(Value::String(kind_str.to_owned())).map_err(|_| {
            McpError::InvalidParams {
                reason: format!(
                    "invalid asset kind '{kind_str}' (expected 'mesh_static', 'mesh_rigged', 'sprite_atlas', 'texture', or 'audio')"
                ),
            }
        })?;
    Ok(Some(parsed))
}

fn handle_asset_search(pool: &Arc<SessionPool>, raw: Value) -> McpResult<Value> {
    let args: AssetSearchArgs = parse_tool_args("asset.search", raw)?;
    let kind_filter = parse_asset_kind_filter(args.kind.as_deref())?;
    let limit = args.limit.unwrap_or(DEFAULT_ASSET_SEARCH_LIMIT);

    let catalog = pool.asset_catalog_snapshot();
    let matched = catalog.search(kind_filter, args.tag.as_deref(), args.query.as_deref());
    let total = matched.len();
    let results: Vec<Value> = matched
        .into_iter()
        .take(limit)
        .map(|manifest| {
            json!({
                "asset_id": manifest.asset_id,
                "content_hash": manifest.content_hash,
                "kind": manifest.kind,
                "cook_quality": manifest.cook_quality,
                "warning_count": manifest.warnings.len(),
            })
        })
        .collect();

    Ok(json!({
        "total": total,
        "results": results,
    }))
}

// =============================================================================
// 17. `shader.put`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShaderPutArgs {
    session_id: String,
    path: String,
    source: String,
    #[serde(default)]
    profile: Option<String>,
}

fn parse_shader_profile(raw: Option<&str>) -> McpResult<ShaderPipelineProfile> {
    match raw {
        None | Some("forward_mesh") => Ok(ShaderPipelineProfile::ForwardMesh),
        Some("compute") => Ok(ShaderPipelineProfile::Compute),
        Some("post_process") => Ok(ShaderPipelineProfile::PostProcess),
        Some(other) => Err(McpError::InvalidParams {
            reason: format!(
                "invalid shader profile '{other}' (expected 'forward_mesh', 'compute', or 'post_process')"
            ),
        }),
    }
}

fn handle_shader_put(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    // 1. Parse and validate path/profile strictly BEFORE touching compiler, GPU, or session state.
    let args: ShaderPutArgs = parse_tool_args("shader.put", raw)?;
    let profile = parse_shader_profile(args.profile.as_deref())?;
    let canonical_path = validate_shader_path(&args.path)?;
    let sim_id = SimSessionId(args.session_id);

    // Confirm session existence & lease ownership before running compiler/GPU staging.
    pool.with_session(&sim_id, transport_id, |_, _| Ok(()))?;

    // 2. Compile & validate Slang-Core source (lexical scan + slangc + dual naga audit +
    //    reflection check) outside any SimSession or GPU renderer lock.
    let (artifact, compile_ms, cache_hit) = {
        let head = pool.base();
        let mut compiler = head
            .shader_compiler()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let cache_key = compiler.cache_key_for(&args.source, profile);
        let cache_hit = compiler.cache_mut().get(&cache_key).is_some();
        let (compile_res, compile_ms) =
            measure_wall_time_ms(|| compiler.compile(&canonical_path, &args.source, profile));
        let artifact = compile_res
            .map_err(|diags| McpError::from_shader_diagnostics(&canonical_path, diags))?;
        (artifact, compile_ms, cache_hit)
    };

    let refl_diags =
        validate_reflection_against_pipeline(&canonical_path, &artifact.reflection, profile, None);
    if refl_diags
        .iter()
        .any(|d| d.severity == ShaderDiagnosticSeverity::Error)
    {
        return Err(McpError::from_shader_diagnostics(
            &canonical_path,
            refl_diags,
        ));
    }

    // 3. For ForwardMesh graphics shaders, stage & validate inside a `wgpu::ErrorFilter::Validation`
    //    error scope BEFORE mutating `session.shaders`, `session.compiled_shaders`, or
    //    `session.shader_rev` so GPU rejection rolls back cleanly with zero session drift.
    let (gpu_generation, hot_reload_ms) = if profile == ShaderPipelineProfile::ForwardMesh {
        let (gpu_gen, elapsed_ms) = pool.with_offscreen_renderer(
            DEFAULT_SCREENSHOT_WIDTH,
            DEFAULT_SCREENSHOT_HEIGHT,
            |engine| {
                let (stage_res, elapsed_ms) =
                    measure_wall_time_ms(|| engine.stage_and_hot_reload_custom_shader(&artifact));
                let (_handle, gpu_gen) = stage_res?;
                Ok((gpu_gen, elapsed_ms))
            },
        )?;
        (Some(gpu_gen), elapsed_ms)
    } else {
        (None, 0.0)
    };

    // 4. ONLY AFTER BOTH compiler validation AND GPU error-scope staging succeed, commit to the
    //    session's RAM CoW overlay atomically!
    let artifact_arc = Arc::new(artifact);
    let session_rev = pool.with_session(&sim_id, transport_id, |session, _cancel| {
        Ok(session.record_shader_put(
            canonical_path.clone(),
            args.source.clone(),
            Arc::clone(&artifact_arc),
        ))
    })?;

    let generation =
        gpu_generation.unwrap_or_else(|| u32::try_from(session_rev).unwrap_or(u32::MAX));
    let spirv_bytes = artifact_arc
        .spirv
        .len()
        .saturating_mul(std::mem::size_of::<u32>());
    let wgsl_bytes = artifact_arc.wgsl.len();

    Ok(json!({
        "path": canonical_path,
        "profile": profile.as_str(),
        "validated": true,
        "cache_hit": cache_hit,
        "compile_ms": quantize_1e3(compile_ms),
        "hot_reload_ms": quantize_1e3(hot_reload_ms),
        "content_hash": artifact_arc.content_hash,
        "generation": generation,
        "spirv_bytes": spirv_bytes,
        "wgsl_bytes": wgsl_bytes,
        "entry_points": artifact_arc.reflection.entry_points,
        "reflection": artifact_arc.reflection,
    }))
}

// =============================================================================
// 19. `changeset.propose`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangeSetProposeArgs {
    session_id: String,
    summary: String,
    #[serde(default)]
    critic_report_id: Option<String>,
    #[serde(default)]
    agent_id: Option<String>,
}

fn handle_changeset_propose(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw: Value,
) -> McpResult<Value> {
    let args: ChangeSetProposeArgs = parse_tool_args("changeset.propose", raw)?;
    let sim_id = SimSessionId(args.session_id);
    let outcome = pool.propose_changeset(
        &sim_id,
        transport_id,
        args.summary,
        args.critic_report_id.as_deref(),
        args.agent_id,
    )?;

    Ok(json!({
        "changeset_id": outcome.changeset_id,
        "status": outcome.status,
        "base_rev": outcome.base_rev,
        "head_rev": outcome.head_rev,
        "merged_automatically": outcome.merged_automatically,
        "critic_check": outcome.critic_check,
        "critic_play": outcome.critic_play,
    }))
}

// =============================================================================
// 20. `workspace.commit_changeset`
// =============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkspaceCommitChangeSetArgs {
    changeset_id: String,
    #[serde(default)]
    persist_to_disk: Option<bool>,
}

fn handle_workspace_commit_changeset(pool: &Arc<SessionPool>, raw: Value) -> McpResult<Value> {
    let args: WorkspaceCommitChangeSetArgs = parse_tool_args("workspace.commit_changeset", raw)?;
    let outcome = pool.commit_changeset(&args.changeset_id, args.persist_to_disk)?;

    Ok(json!({
        "changeset_id": outcome.changeset_id,
        "status": outcome.status,
        "base_rev": outcome.base_rev,
        "prev_head_rev": outcome.prev_head_rev,
        "head_rev": outcome.head_rev,
        "merged_automatically": outcome.merged_automatically,
        "persisted_to_disk": outcome.persisted_to_disk,
        "critic_check": outcome.critic_check,
    }))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use tethys_assets::{
        AnimationManifest, AssetManifest, Bounds3M, CookQuality, LodSummary,
        MANIFEST_TARGET_MAX_TOKENS, SkeletonManifest, atomic_write_bytes, estimate_json_tokens,
        validate_manifest_json,
    };

    use super::*;
    use crate::protocol::{DispatchOutcome, dispatch_json_rpc_value};
    use crate::session::SharedProjectBase;

    static MCP_TOOLS_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempWorkspaceDir(PathBuf);

    impl TempWorkspaceDir {
        fn new(prefix: &str) -> Self {
            let seq = MCP_TOOLS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tethys_mcp_tools_{prefix}_{}_{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempWorkspaceDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        let crc = crc32_ieee(&out[crc_start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    /// Encodes a valid 8-bit RGBA `.png` using an uncompressed stored zlib/DEFLATE stream with
    /// zero extra crate dependencies.
    fn make_stored_rgba_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        let row_bytes = 1 + (width as usize) * 4;
        let raw_len = row_bytes * (height as usize);
        assert!(raw_len <= 65_535);
        let mut row = Vec::with_capacity(row_bytes);
        row.push(0); // Filter type 0 (None)
        for _ in 0..width {
            row.extend_from_slice(&rgba);
        }
        let mut raw = Vec::with_capacity(raw_len);
        for _ in 0..height {
            raw.extend_from_slice(&row);
        }

        // Compute Adler-32 over `raw`.
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        let adler = (s2 << 16) | s1;

        let len16 = raw.len() as u16;
        let nlen16 = !len16;
        let mut zlib_stream = Vec::with_capacity(2 + 5 + raw.len() + 4);
        zlib_stream.extend_from_slice(&[0x78, 0x01]);
        zlib_stream.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        zlib_stream.extend_from_slice(&len16.to_le_bytes());
        zlib_stream.extend_from_slice(&nlen16.to_le_bytes());
        zlib_stream.extend_from_slice(&raw);
        zlib_stream.extend_from_slice(&adler.to_be_bytes());

        let mut png_bytes = Vec::new();
        png_bytes.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(6); // color type RGBA
        ihdr.extend_from_slice(&[0, 0, 0]);
        push_png_chunk(&mut png_bytes, b"IHDR", &ihdr);
        push_png_chunk(&mut png_bytes, b"IDAT", &zlib_stream);
        push_png_chunk(&mut png_bytes, b"IEND", &[]);
        png_bytes
    }

    /// Encodes a valid 16-bit mono PCM RIFF `.wav` with zero extra crate dependencies.
    fn make_pcm16_wav(sample_rate: u32, frames: u32) -> Vec<u8> {
        let data_bytes = frames * 2;
        let riff_size = 36 + data_bytes;
        let mut wav = Vec::with_capacity((44 + data_bytes) as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let sample: i16 = if (i % 32) < 16 { 4_000 } else { -4_000 };
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    struct MiniGlbBuilder {
        buf: Vec<u8>,
        views: Vec<Value>,
        accessors: Vec<Value>,
    }

    impl MiniGlbBuilder {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                views: Vec::new(),
                accessors: Vec::new(),
            }
        }

        fn align4(&mut self) {
            while !self.buf.len().is_multiple_of(4) {
                self.buf.push(0);
            }
        }

        fn push_view(&mut self, data: &[u8], target: Option<u32>) -> usize {
            self.align4();
            let offset = self.buf.len();
            self.buf.extend_from_slice(data);
            let idx = self.views.len();
            let mut v = json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": data.len(),
            });
            if let Some(t) = target {
                v["target"] = json!(t);
            }
            self.views.push(v);
            idx
        }

        fn push_positions(&mut self, positions: &[[f32; 3]]) -> usize {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            let mut bytes = Vec::with_capacity(positions.len() * 12);
            for p in positions {
                for a in 0..3 {
                    min[a] = min[a].min(p[a]);
                    max[a] = max[a].max(p[a]);
                    bytes.extend_from_slice(&p[a].to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, Some(34962));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": positions.len(),
                "type": "VEC3",
                "min": min,
                "max": max,
            }));
            acc
        }

        fn push_indices_u32(&mut self, indices: &[u32]) -> usize {
            let mut bytes = Vec::with_capacity(indices.len() * 4);
            for &i in indices {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let view = self.push_view(&bytes, Some(34963));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5125,
                "count": indices.len(),
                "type": "SCALAR",
            }));
            acc
        }

        fn push_joints_u16(&mut self, joints: &[[u16; 4]]) -> usize {
            let mut bytes = Vec::with_capacity(joints.len() * 8);
            for j in joints {
                for c in j {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, Some(34962));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5123,
                "count": joints.len(),
                "type": "VEC4",
            }));
            acc
        }

        fn push_vec4(&mut self, vals: &[[f32; 4]]) -> usize {
            let mut bytes = Vec::with_capacity(vals.len() * 16);
            for v in vals {
                for c in v {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, Some(34962));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": vals.len(),
                "type": "VEC4",
            }));
            acc
        }

        fn push_scalars(&mut self, vals: &[f32]) -> usize {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                min = min.min(v);
                max = max.max(v);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let view = self.push_view(&bytes, None);
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": vals.len(),
                "type": "SCALAR",
                "min": [min],
                "max": [max],
            }));
            acc
        }

        fn push_mat4s(&mut self, mats: &[[f32; 16]]) -> usize {
            let mut bytes = Vec::with_capacity(mats.len() * 64);
            for m in mats {
                for c in m {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, None);
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": mats.len(),
                "type": "MAT4",
            }));
            acc
        }

        fn finish(mut self, mut doc: Value) -> Vec<u8> {
            self.align4();
            doc["asset"] = json!({ "version": "2.0" });
            doc["buffers"] = json!([{ "byteLength": self.buf.len() }]);
            doc["bufferViews"] = Value::Array(self.views);
            doc["accessors"] = Value::Array(self.accessors);
            let mut json_bytes = serde_json::to_vec(&doc).unwrap();
            while !json_bytes.len().is_multiple_of(4) {
                json_bytes.push(b' ');
            }
            let total = 12 + 8 + json_bytes.len() + 8 + self.buf.len();
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(b"glTF");
            out.extend_from_slice(&2_u32.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(b"JSON");
            out.extend_from_slice(&json_bytes);
            out.extend_from_slice(&(self.buf.len() as u32).to_le_bytes());
            out.extend_from_slice(b"BIN\0");
            out.extend_from_slice(&self.buf);
            out
        }
    }

    fn make_static_floor_glb() -> Vec<u8> {
        // Closed 3D slab `[-6, 6] x [-0.5, 0.0] x [-6, 6]`.
        let positions = [
            [-6.0, -0.5, -6.0],
            [6.0, -0.5, -6.0],
            [6.0, -0.5, 6.0],
            [-6.0, -0.5, 6.0],
            [-6.0, 0.0, -6.0],
            [6.0, 0.0, -6.0],
            [6.0, 0.0, 6.0],
            [-6.0, 0.0, 6.0],
        ];
        let indices: [u32; 36] = [
            4, 7, 6, 4, 6, 5, // +Y top
            0, 1, 2, 0, 2, 3, // -Y bottom
            0, 4, 5, 0, 5, 1, // -Z
            3, 2, 6, 3, 6, 7, // +Z
            0, 3, 7, 0, 7, 4, // -X
            1, 5, 6, 1, 6, 2, // +X
        ];
        let mut b = MiniGlbBuilder::new();
        let pos_acc = b.push_positions(&positions);
        let idx_acc = b.push_indices_u32(&indices);
        b.finish(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "FloorSlab", "mesh": 0 }],
            "materials": [{ "name": "stone_floor" }],
            "meshes": [{
                "name": "FloorMesh",
                "primitives": [{
                    "attributes": { "POSITION": pos_acc },
                    "indices": idx_acc,
                    "material": 0
                }]
            }]
        }))
    }

    fn make_rigged_character_glb() -> Vec<u8> {
        let mut b = MiniGlbBuilder::new();
        let id_mat = Mat4::IDENTITY.to_cols_array();
        let ibm_acc = b.push_mat4s(&[id_mat, id_mat]);

        let positions = [
            [-0.3, 0.0, -0.3],
            [0.3, 0.0, -0.3],
            [0.3, 0.0, 0.3],
            [-0.3, 0.0, 0.3],
            [0.0, 1.7, 0.0],
        ];
        let indices: [u32; 18] = [0, 1, 2, 0, 2, 3, 0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0];
        let joints = [[0_u16, 1, 0, 0]; 5];
        let weights = [[0.5_f32, 0.5, 0.0, 0.0]; 5];

        let pos_acc = b.push_positions(&positions);
        let idx_acc = b.push_indices_u32(&indices);
        let j_acc = b.push_joints_u16(&joints);
        let w_acc = b.push_vec4(&weights);
        let t_acc = b.push_scalars(&[0.0, 0.5]);
        let r_acc = b.push_vec4(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]);

        b.finish(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0, 2] }],
            "nodes": [
                { "name": "root", "children": [1] },
                { "name": "mixamorig:RightHand", "translation": [0.4, 1.0, 0.0] },
                { "name": "KnightMeshNode", "mesh": 0, "skin": 0 }
            ],
            "skins": [{
                "inverseBindMatrices": ibm_acc,
                "joints": [0, 1],
                "skeleton": 0
            }],
            "materials": [{ "name": "armor_steel" }],
            "meshes": [{
                "name": "KnightMesh",
                "primitives": [{
                    "attributes": {
                        "POSITION": pos_acc,
                        "JOINTS_0": j_acc,
                        "WEIGHTS_0": w_acc
                    },
                    "indices": idx_acc,
                    "material": 0
                }]
            }],
            "animations": [{
                "name": "Armature|Idle",
                "samplers": [{
                    "input": t_acc,
                    "output": r_acc,
                    "interpolation": "LINEAR"
                }],
                "channels": [{
                    "sampler": 0,
                    "target": { "node": 1, "path": "rotation" }
                }]
            }]
        }))
    }

    fn write_test_project_on_disk(root: &std::path::Path) {
        let project_toml = r#"
schema_version = 1
name = "mcp_assets_e2e"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 12.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["world"],
            "ui": []
        }"#;
        let world_layer = r#"{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {
                    "id": "floor",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, 0.0] }
                    }
                },
                {
                    "id": "knight",
                    "components": {
                        "Transform3D": { "pos": [0.0, 2.0, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;

        atomic_write_bytes(&root.join("project.toml"), project_toml.as_bytes()).unwrap();
        atomic_write_bytes(&root.join("scenes/arena/scene.json"), scene_json.as_bytes()).unwrap();
        atomic_write_bytes(
            &root.join("scenes/arena/layers/world.layer.json"),
            world_layer.as_bytes(),
        )
        .unwrap();

        atomic_write_bytes(&root.join("env/floor.glb"), &make_static_floor_glb()).unwrap();
        atomic_write_bytes(
            &root.join("characters/knight.glb"),
            &make_rigged_character_glb(),
        )
        .unwrap();
        atomic_write_bytes(
            &root.join("textures/gold.png"),
            &make_stored_rgba_png(16, 16, [240, 200, 60, 255]),
        )
        .unwrap();
        atomic_write_bytes(&root.join("audio/hit.wav"), &make_pcm16_wav(48_000, 2_400)).unwrap();
    }

    #[test]
    fn tools_list_exposes_all_20_mcp_tools_with_valid_schemas() {
        let defs = list_tool_definitions();
        assert_eq!(defs.len(), 20);
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "project.info",
                "session.fork",
                "session.close",
                "scene.query",
                "scene.inspect",
                "scene.patch",
                "script.put",
                "critic.check",
                "critic.play",
                "argus.diff_entity",
                "argus.trace_input",
                "argus.diagnose_failure",
                "argus.screenshot",
                "argus.lighting_audit",
                "asset.ingest",
                "asset.manifest",
                "asset.search",
                "shader.put",
                "changeset.propose",
                "workspace.commit_changeset",
            ]
        );
        for d in &defs {
            assert!(is_known_tool(&d.name));
            assert!(!d.description.is_empty());
            assert_eq!(d.input_schema["type"], "object");
            assert_eq!(d.input_schema["additionalProperties"], false);
            assert!(d.input_schema["properties"].is_object());
        }
    }

    #[test]
    fn asset_ingest_manifest_token_budget_search_patch_check_play_and_fast_preview_upgrade() {
        let tmp = TempWorkspaceDir::new("asset_e2e");
        write_test_project_on_disk(&tmp.0);

        let base = SharedProjectBase::load_from_dir(&tmp.0).unwrap();
        assert!(base.project_root.is_some());
        let pool = SessionPool::new(base);

        // 0. Verify JSON-RPC `tools/list` returns 20 tools.
        let DispatchOutcome::Response(list_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }),
        ) else {
            panic!("expected tools/list response");
        };
        assert_eq!(list_rpc["result"]["tools"].as_array().unwrap().len(), 20);

        // 1. Path traversal in `asset.ingest` maps cleanly to `ERR_ASSET_INVALID_PATH` (`-32015`).
        let bad_err = call_tool(
            &pool,
            None,
            "asset.ingest",
            json!({ "paths": ["../escape.glb"] }),
        )
        .unwrap_err();
        assert_eq!(bad_err.code(), "ERR_ASSET_INVALID_PATH");
        assert_eq!(bad_err.json_rpc_code(), -32015);

        // 2. Ingest `env/floor.glb` (as `trimesh_static`), `characters/knight.glb`, and `audio/hit.wav`.
        let floor_ing = call_tool(
            &pool,
            None,
            "asset.ingest",
            json!({
                "paths": ["env/floor.glb"],
                "options": { "collider_mode": "trimesh_static" }
            }),
        )
        .unwrap();
        assert_eq!(floor_ing["total"], 1);
        assert_eq!(floor_ing["cache_hits"], 0);
        assert_eq!(floor_ing["ingested"][0]["asset_id"], "env/floor.glb");

        let batch_ing = call_tool(
            &pool,
            None,
            "asset.ingest",
            json!({
                "paths": ["characters/knight.glb", "audio/hit.wav"]
            }),
        )
        .unwrap();
        assert_eq!(batch_ing["total"], 2);
        assert_eq!(batch_ing["cache_hits"], 0);
        let knight_hash = batch_ing["ingested"][0]["content_hash"]
            .as_str()
            .unwrap()
            .to_owned();
        let rev_after_batch = batch_ing["catalog_rev"].as_u64().unwrap();
        assert!(rev_after_batch >= 3);

        // Re-ingesting the same assets hits cache immediately!
        let cached_ing = call_tool(
            &pool,
            None,
            "asset.ingest",
            json!({
                "paths": ["characters/knight.glb", "audio/hit.wav"]
            }),
        )
        .unwrap();
        assert_eq!(cached_ing["cache_hits"], 2);

        // 3. `asset.manifest` (by path AND by `b3_...` hash): guaranteed `< 250` tokens & schema valid!
        for handle in ["characters/knight.glb", knight_hash.as_str()] {
            let m_val = call_tool(
                &pool,
                None,
                "asset.manifest",
                json!({ "handle_or_path": handle }),
            )
            .unwrap();
            validate_manifest_json(&m_val)
                .expect("asset.manifest output must pass Draft 2020-12 schema");
            let compact = serde_json::to_string(&m_val).unwrap();
            let tokens = estimate_json_tokens(&compact);
            assert!(
                tokens < MANIFEST_TARGET_MAX_TOKENS,
                "asset.manifest exceeded 250 token budget: {tokens} tokens"
            );
            assert_eq!(m_val["asset_id"], "characters/knight.glb");
        }

        // Also stress-test `asset.manifest` pruning on a huge manifest (40 clips + 30 materials)
        // to prove `< 250` token ceiling & Draft 2020-12 schema compliance under worst-case bloat!
        let bloated = AssetManifest {
            asset_id: "characters/boss_bloated.glb".to_owned(),
            content_hash: "b3_abcdef0123456789abcdef0123456789abcdef0123456789abcdef01234567"
                .to_owned(),
            kind: AssetKind::MeshRigged,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max([-2.0, 0.0, -2.0], [2.0, 4.0, 2.0])),
            pivot: Some("bottom_center".to_owned()),
            lods: (0..4)
                .map(|l| LodSummary {
                    level: l,
                    triangles: 4000 >> l,
                })
                .collect(),
            collider: None,
            materials: (0..30)
                .map(|i| format!("boss_material_slot_{i:02}"))
                .collect(),
            skeleton: Some(SkeletonManifest {
                bone_count: 10,
                bones: (0..10).map(|i| format!("mixamorig:Spine_{i:02}")).collect(),
                sockets: vec!["weapon_r".to_owned(), "shield_l".to_owned()],
                hierarchy_compact: "root>mixamorig:Spine_00>mixamorig:Spine_01".to_owned(),
            }),
            animations: (0..40)
                .map(|i| AnimationManifest {
                    name: format!("Armature|BossAttackCombo_{i:02}"),
                    duration_s: 1.25,
                    ticks_60hz: 75,
                    looping: false,
                    markers: Vec::new(),
                })
                .collect(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([(
                "mesh".to_owned(),
                ".tethys/cooked/boss/mesh.tmesh".to_owned(),
            )]),
            warnings: Vec::new(),
        };
        pool.asset_store().upsert_manifest(bloated).unwrap();
        let bloated_out = call_tool(
            &pool,
            None,
            "asset.manifest",
            json!({ "handle_or_path": "characters/boss_bloated.glb" }),
        )
        .unwrap();
        validate_manifest_json(&bloated_out).unwrap();
        let bloated_tokens = estimate_json_tokens(&serde_json::to_string(&bloated_out).unwrap());
        assert!(
            bloated_tokens < MANIFEST_TARGET_MAX_TOKENS,
            "pruned bloated manifest must stay strictly < 250 tokens, got {bloated_tokens}"
        );

        // 4. `asset.search` by `kind`, `tag`, and `query`.
        let search_rigged = call_tool(
            &pool,
            None,
            "asset.search",
            json!({ "kind": "mesh_rigged", "query": "RightHand" }),
        )
        .unwrap();
        assert_eq!(search_rigged["total"], 1);
        assert_eq!(
            search_rigged["results"][0]["asset_id"],
            "characters/knight.glb"
        );

        // 5. `session.fork` -> `scene.patch` (`update_assets`) -> `critic.check` -> `critic.play`:
        let fork = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = fork["session_id"].as_str().unwrap().to_owned();

        // Patch with typo bone & typo clip -> `critic.check` MUST fail!
        call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid,
                "ops": [
                    {
                        "op": "update_assets",
                        "entity": "knight",
                        "assets": {
                            "mesh": "characters/knight.glb",
                            "bone_socket": "mixamorig:TypoBone",
                            "anim_clip": "Armature|TypoClip"
                        }
                    }
                ]
            }),
        )
        .unwrap();

        let check_bad =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid })).unwrap();
        assert_eq!(check_bad["ok"], false);
        let diag_codes: Vec<&str> = check_bad["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["code"].as_str().unwrap())
            .collect();
        assert!(diag_codes.contains(&"ERR_BONE_NOT_FOUND"));
        assert!(diag_codes.contains(&"ERR_ANIM_CLIP_NOT_FOUND"));

        // Patch valid bindings + `use_mesh_collider: true` on `floor` -> `critic.check` AND `critic.play` PASS!
        let patch_good = call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid,
                "ops": [
                    {
                        "op": "update_assets",
                        "entity": "knight",
                        "assets": {
                            "bone_socket": "mixamorig:RightHand",
                            "anim_clip": "Armature|Idle",
                            "sound": "audio/hit.wav"
                        }
                    },
                    {
                        "op": "update_assets",
                        "entity": "floor",
                        "assets": {
                            "mesh": "env/floor.glb",
                            "use_mesh_collider": true
                        }
                    }
                ]
            }),
        )
        .unwrap();
        assert_eq!(
            patch_good["static_colliders_invalidated_scenes"],
            json!(["scenes/arena"])
        );

        let check_good =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid })).unwrap();
        assert_eq!(
            check_good["ok"], true,
            "expected clean critic.check, got: {check_good}"
        );

        let play_good = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid,
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [42],
                "max_ticks": 90,
                "invariants": [
                    {
                        "kind": "stay_within_bounds",
                        "id": "knight_rests_on_cooked_floor",
                        "entity": "knight",
                        "aabb": { "min": [-2.0, 0.2, -2.0], "max": [2.0, 4.0, 2.0] }
                    }
                ]
            }),
        )
        .unwrap();
        assert_eq!(
            play_good["passed"], true,
            "knight fell through cooked trimesh floor in critic.play: {play_good}"
        );

        // 6. Background `fast_preview` upgrade atomically bumps `catalog_rev` in `AssetStore` so
        //    subsequent `asset.manifest` reflects `cook_quality: "final"`!
        let rev_before_preview = pool.asset_store().catalog_rev();
        let preview_ing = call_tool(
            &pool,
            None,
            "asset.ingest",
            json!({
                "paths": ["textures/gold.png"],
                "options": { "fast_preview": true }
            }),
        )
        .unwrap();
        assert_eq!(preview_ing["ingested"][0]["cook_quality"], "preview");
        assert_eq!(
            preview_ing["ingested"][0]["background_upgrade_scheduled"],
            true
        );
        let rev_during_preview = preview_ing["catalog_rev"].as_u64().unwrap();
        assert!(
            rev_during_preview > rev_before_preview,
            "fast_preview ingest must bump catalog_rev ({rev_before_preview} -> {rev_during_preview})"
        );

        pool.asset_store().wait_background_jobs();

        let rev_after_upgrade = pool.asset_store().catalog_rev();
        assert!(
            rev_after_upgrade >= rev_during_preview,
            "catalog_rev must not regress after background upgrade ({rev_during_preview} -> {rev_after_upgrade})"
        );
        assert!(
            rev_after_upgrade >= rev_before_preview + 2,
            "preview + background fast_preview upgrade must bump catalog_rev by at least 2 ({rev_before_preview} -> {rev_after_upgrade})"
        );
        let upgraded_manifest = call_tool(
            &pool,
            None,
            "asset.manifest",
            json!({ "handle_or_path": "textures/gold.png" }),
        )
        .unwrap();
        assert_eq!(upgraded_manifest["cook_quality"], "final");
    }

    fn build_test_minimal_spirv_forward_mesh() -> Vec<u32> {
        let mut words = Vec::new();
        words.extend_from_slice(&[tethys_render::SPIRV_MAGIC, 0x0001_0300, 0, 32, 0]);

        let push_op = |buf: &mut Vec<u32>, opcode: u16, operands: &[u32]| {
            let count = (1 + operands.len()) as u32;
            buf.push((count << 16) | u32::from(opcode));
            buf.extend_from_slice(operands);
        };
        let str_words = |s: &str| -> Vec<u32> {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        push_op(&mut words, 17, &[1]); // OpCapability Shader
        push_op(&mut words, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

        let mut vs_ep = vec![0, 10];
        vs_ep.extend(str_words("vs_forward_mesh"));
        vs_ep.push(12);
        push_op(&mut words, 15, &vs_ep);

        let mut fs_ep = vec![4, 20];
        fs_ep.extend(str_words("fs_forward_opaque"));
        fs_ep.push(22);
        push_op(&mut words, 15, &fs_ep);

        push_op(&mut words, 16, &[20, 7]); // OpExecutionMode OriginUpperLeft
        push_op(&mut words, 71, &[12, 11, 0]); // BuiltIn Position
        push_op(&mut words, 71, &[22, 30, 0]); // Location 0

        push_op(&mut words, 19, &[1]); // void
        push_op(&mut words, 33, &[2, 1]); // fn() -> void
        push_op(&mut words, 22, &[3, 32]); // f32
        push_op(&mut words, 23, &[4, 3, 4]); // vec4<f32>
        push_op(&mut words, 32, &[5, 3, 4]); // ptr Output vec4<f32>
        push_op(&mut words, 43, &[3, 6, 0.0_f32.to_bits()]);
        push_op(&mut words, 43, &[3, 7, 1.0_f32.to_bits()]);
        push_op(&mut words, 44, &[4, 8, 6, 6, 6, 7]);
        push_op(&mut words, 44, &[4, 9, 7, 6, 6, 7]);
        push_op(&mut words, 59, &[5, 12, 3]);
        push_op(&mut words, 59, &[5, 22, 3]);

        push_op(&mut words, 54, &[1, 10, 0, 2]);
        push_op(&mut words, 248, &[11]);
        push_op(&mut words, 62, &[12, 8]);
        push_op(&mut words, 253, &[]);
        push_op(&mut words, 56, &[]);

        push_op(&mut words, 54, &[1, 20, 0, 2]);
        push_op(&mut words, 248, &[21]);
        push_op(&mut words, 62, &[22, 9]);
        push_op(&mut words, 253, &[]);
        push_op(&mut words, 56, &[]);

        words
    }

    fn build_test_minimal_spirv_compute() -> Vec<u32> {
        let mut words = Vec::new();
        words.extend_from_slice(&[tethys_render::SPIRV_MAGIC, 0x0001_0300, 0, 16, 0]);

        let push_op = |buf: &mut Vec<u32>, opcode: u16, operands: &[u32]| {
            let count = (1 + operands.len()) as u32;
            buf.push((count << 16) | u32::from(opcode));
            buf.extend_from_slice(operands);
        };
        let str_words = |s: &str| -> Vec<u32> {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        push_op(&mut words, 17, &[1]); // OpCapability Shader
        push_op(&mut words, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

        let mut ep_ops = vec![5, 4]; // GLCompute (5), %4
        ep_ops.extend(str_words("cs_main"));
        push_op(&mut words, 15, &ep_ops); // OpEntryPoint

        push_op(&mut words, 16, &[4, 17, 8, 1, 1]); // OpExecutionMode LocalSize 8 1 1
        push_op(&mut words, 19, &[1]); // OpTypeVoid
        push_op(&mut words, 33, &[2, 1]); // OpTypeFunction %1
        push_op(&mut words, 54, &[1, 4, 0, 2]); // OpFunction
        push_op(&mut words, 248, &[5]); // OpLabel
        push_op(&mut words, 253, &[]); // OpReturn
        push_op(&mut words, 56, &[]); // OpFunctionEnd

        words
    }

    #[derive(Clone, Debug)]
    struct MockSlangBackend {
        calls: Arc<AtomicU64>,
    }

    impl MockSlangBackend {
        fn new() -> Self {
            Self {
                calls: Arc::new(AtomicU64::new(0)),
            }
        }
    }

    impl tethys_render::SlangCompilerBackend for MockSlangBackend {
        fn version_fingerprint(&self) -> &str {
            "mock-slang:1.0"
        }

        fn compile_slang_source(
            &self,
            canonical_path: &str,
            composed_source: &str,
            profile: ShaderPipelineProfile,
        ) -> Result<tethys_render::RawSlangCompileOutput, tethys_render::shader::SlangBackendError>
        {
            self.calls.fetch_add(1, Ordering::SeqCst);

            // Parse marker lines embedded in test Slang sources:
            //   `// MOCK_SYNTAX_ERROR:<line>` -> returns structured ERR_SLANG_SYNTAX
            //   `// MOCK_WGPU_BAD_VERTEX_TYPE` -> valid naga WGSL/SPIR-V that fails wgpu validation
            //   `// MOCK_COLOR:<r>,<g>,<b>` -> emits valid solid-color ForwardMesh WGSL + matching SPIR-V
            if let Some(pos) = composed_source.find("// MOCK_SYNTAX_ERROR:") {
                let tail = &composed_source[pos + "// MOCK_SYNTAX_ERROR:".len()..];
                let line_num = tail
                    .lines()
                    .next()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(2);
                return Err(tethys_render::shader::SlangBackendError::Diagnostics(vec![
                    tethys_render::ShaderDiagnostic::error(
                        tethys_render::ERR_SLANG_SYNTAX,
                        canonical_path,
                        Some(line_num),
                        "mock syntax error: unexpected token",
                        Some("Fix Slang syntax at the reported line.".to_owned()),
                    ),
                ]));
            }

            if profile == ShaderPipelineProfile::Compute {
                return Ok(tethys_render::RawSlangCompileOutput {
                    spirv: build_test_minimal_spirv_compute(),
                    wgsl: "@compute @workgroup_size(8, 1, 1) fn cs_main() {}".to_owned(),
                    reflection_json: None,
                });
            }

            if composed_source.contains("// MOCK_WGPU_BAD_VERTEX_TYPE") {
                // Valid WGSL to naga and valid reflection (`location == 0 <= 5`),
                // but `vec3<u32>` mismatches `GpuVertex::desc()` (`Float32x3`), triggering a
                // real `wgpu::ErrorFilter::Validation` rejection during pipeline staging!
                let bad_wgsl = r#"
@vertex
fn vs_forward_mesh(@location(0) pos: vec3<u32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(pos.x), f32(pos.y), 0.5, 1.0);
}

@fragment
fn fs_forward_opaque() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 0.0, 1.0);
}
"#
                .to_owned();
                return Ok(tethys_render::RawSlangCompileOutput {
                    spirv: build_test_minimal_spirv_forward_mesh(),
                    wgsl: bad_wgsl,
                    reflection_json: None,
                });
            }

            let (r, g, b) = if let Some(pos) = composed_source.find("// MOCK_COLOR:") {
                let tail = &composed_source[pos + "// MOCK_COLOR:".len()..];
                let parts: Vec<f32> = tail
                    .lines()
                    .next()
                    .unwrap_or("1.0,0.0,0.0")
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f32>().ok())
                    .collect();
                if parts.len() == 3 {
                    (parts[0], parts[1], parts[2])
                } else {
                    (1.0, 0.0, 0.0)
                }
            } else {
                (0.95, 0.1, 0.1)
            };

            let wgsl = format!(
                r#"
@vertex
fn vs_forward_mesh(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {{
    return vec4<f32>(pos.x * 0.6, pos.y * 0.6, 0.5, 1.0);
}}

@fragment
fn fs_forward_opaque() -> @location(0) vec4<f32> {{
    return vec4<f32>({r:.4}, {g:.4}, {b:.4}, 1.0);
}}
"#
            );

            Ok(tethys_render::RawSlangCompileOutput {
                spirv: build_test_minimal_spirv_forward_mesh(),
                wgsl,
                reflection_json: None,
            })
        }
    }

    fn build_shader_scene_workspace(hero_shader: Option<&str>) -> tethys_scene::ProjectWorkspace {
        let project_toml = r#"
schema_version = 1
name = "shader_put_test"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 0.0, 5.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["actors"]
        }"#;
        let assets_field = match hero_shader {
            Some(s) => format!(r#""assets": {{ "shader": "{s}" }},"#),
            None => String::new(),
        };
        let actors_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "actors",
                "entities": [
                    {{
                        "id": "hero",
                        {assets_field}
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "half_extents": [1.5, 1.5, 0.5]
                            }}
                        }}
                    }}
                ]
            }}"#
        );
        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/actors.layer.json".to_owned(),
                actors_layer,
            ),
        ]);
        tethys_scene::ProjectWorkspace::load_from_files(&files).unwrap()
    }

    fn lock_lavapipe_gpu() -> std::sync::MutexGuard<'static, ()> {
        match crate::LAVAPIPE_TEST_MUTEX.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    #[test]
    fn shader_put_transactional_hot_reload_rollback_cache_bounds_and_patch_clear() {
        let _gpu_guard = lock_lavapipe_gpu();
        let backend = MockSlangBackend::new();
        let ws = build_shader_scene_workspace(Some("shaders/custom.slang"));
        let base = SharedProjectBase::from_in_memory_with_shaders_and_backend(
            ws,
            BTreeMap::new(),
            BTreeMap::new(),
            backend.clone(),
        )
        .unwrap();
        let pool = SessionPool::new(base);

        // Fork two isolated sessions A and B.
        let fork_a = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid_a = fork_a["session_id"].as_str().unwrap().to_owned();
        let fork_b = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid_b = fork_b["session_id"].as_str().unwrap().to_owned();

        // Reject invalid path before touching GPU.
        let bad_path_err = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "../escape.slang",
                "source": "// MOCK_COLOR:1.0,0.0,0.0"
            }),
        )
        .unwrap_err();
        assert_eq!(bad_path_err.code(), "ERR_INVALID_PATH");
        assert!(!pool.has_initialized_renderer());

        // 1. Valid shader #1 (bright red) commits to session A overlay, passes critic.check, and
        //    renders via argus.screenshot.
        let src_v1 = "// MOCK_COLOR:0.95,0.05,0.05\nfloat4 fs() { return float4(1,0,0,1); }\n";
        let put_v1 = match call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "shaders/custom.slang",
                "source": src_v1
            }),
        ) {
            Ok(val) => val,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("shader.put v1 failed with TETHYS_REQUIRE_LAVAPIPE=1: {err}");
                }
                return;
            }
        };
        assert_eq!(put_v1["path"], "shaders/custom.slang");
        assert_eq!(put_v1["profile"], "forward_mesh");
        assert_eq!(put_v1["validated"], true);
        assert_eq!(put_v1["cache_hit"], false);
        assert_eq!(put_v1["generation"], 1);
        assert!(put_v1["spirv_bytes"].as_u64().unwrap() > 0);
        assert!(put_v1["wgsl_bytes"].as_u64().unwrap() > 0);
        assert_eq!(put_v1["entry_points"].as_array().unwrap().len(), 2);
        assert_eq!(pool.custom_pipeline_cache_len(), 1);

        let check_ok =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid_a })).unwrap();
        assert_eq!(check_ok["ok"], true, "critic.check failed: {check_ok}");
        assert_eq!(check_ok["checked_shaders"], 1);

        let play_a = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid_a,
                "max_ticks": 1,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap();
        let run_a = play_a["run_id"].as_str().unwrap().to_owned();

        let shot_v1 = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid_a,
                "run_id": run_a,
                "tick": 0,
                "resolution": [64, 64]
            }),
        )
        .unwrap();
        let digest_v1 = shot_v1.structured["image_blake3"]
            .as_str()
            .unwrap()
            .to_owned();

        // Session B does NOT see Session A's shader overlay!
        let check_b =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid_b })).unwrap();
        assert_eq!(check_b["ok"], false);
        assert_eq!(check_b["checked_shaders"], 0);
        assert!(
            check_b["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["code"] == "ERR_SHADER_NOT_FOUND")
        );

        // 2a. Invalid non-portable shader (`#include`) fails WITHOUT mutating session overlay!
        let err_include = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "shaders/custom.slang",
                "source": "// line 1\n#include \"forbidden.slang\"\n"
            }),
        )
        .unwrap_err();
        assert_eq!(
            err_include.code(),
            tethys_render::ERR_SLANG_INCLUDE_FORBIDDEN
        );
        let inc_json = err_include.to_structured_json();
        assert_eq!(inc_json["file"], "shaders/custom.slang");
        assert_eq!(inc_json["line"], 2);

        // 2b. Invalid syntax shader fails with exact line WITHOUT mutating session overlay!
        let err_syntax = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "shaders/custom.slang",
                "source": "// MOCK_SYNTAX_ERROR:7\nbroken syntax\n"
            }),
        )
        .unwrap_err();
        assert_eq!(err_syntax.code(), tethys_render::ERR_SLANG_SYNTAX);
        let syn_json = err_syntax.to_structured_json();
        assert_eq!(syn_json["file"], "shaders/custom.slang");
        assert_eq!(syn_json["line"], 7);

        // 2c. Shader that passes naga/reflection but fails `wgpu::ErrorFilter::Validation`
        //     aborts BEFORE mutating session overlay or active GPU pipeline!
        let err_wgpu = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "shaders/custom.slang",
                "source": "// MOCK_WGPU_BAD_VERTEX_TYPE\n"
            }),
        )
        .unwrap_err();
        assert_eq!(err_wgpu.code(), "ERR_RENDER_SHADER_COMPILE");
        assert_eq!(
            err_wgpu.to_structured_json()["file"],
            "shaders/custom.slang"
        );

        // Verify atomic rollback: critic.check STILL passes with v1, session.shaders STILL has v1,
        // and argus.screenshot STILL renders bit-identical v1 pixels!
        let check_after_failures =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid_a })).unwrap();
        assert_eq!(check_after_failures["ok"], true);
        pool.with_session(&SimSessionId(sid_a.clone()), None, |session, _| {
            assert_eq!(session.shaders["shaders/custom.slang"], src_v1);
            assert_eq!(session.shader_rev, 1);
            Ok(())
        })
        .unwrap();

        let shot_after_rollback = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid_a,
                "run_id": run_a,
                "tick": 0,
                "resolution": [64, 64]
            }),
        )
        .unwrap();
        assert_eq!(
            shot_after_rollback.structured["image_blake3"]
                .as_str()
                .unwrap(),
            digest_v1,
            "failed shader.put must preserve active GPU pipeline pixels bit-identically"
        );
        assert_eq!(pool.custom_pipeline_cache_len(), 1);

        // 3. Valid shader #2 (bright green) hot-reloads in-place and visibly changes pixels!
        let src_v2 = "// MOCK_COLOR:0.05,0.95,0.05\nfloat4 fs() { return float4(0,1,0,1); }\n";
        let put_v2 = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "shaders/custom.slang",
                "source": src_v2
            }),
        )
        .unwrap();
        assert_eq!(put_v2["generation"], 2);
        assert_eq!(pool.custom_pipeline_cache_len(), 1);

        let shot_v2 = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid_a,
                "run_id": run_a,
                "tick": 0,
                "resolution": [64, 64]
            }),
        )
        .unwrap();
        let digest_v2 = shot_v2.structured["image_blake3"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_ne!(
            digest_v1, digest_v2,
            "hot-reloaded shader #2 must visibly change argus.screenshot RGBA8 BLAKE3 digest"
        );

        // 4. 5+ repeated hot-reloads keep `custom_pipeline_cache_len()` strictly constant (O(1))!
        for rev in 3..=8u32 {
            let b = (rev as f32) * 0.1;
            let src = format!("// MOCK_COLOR:0.10,0.20,{b:.2}\n// rev {rev}\n");
            let res = call_tool(
                &pool,
                None,
                "shader.put",
                json!({
                    "session_id": sid_a,
                    "path": "shaders/custom.slang",
                    "source": src
                }),
            )
            .unwrap();
            assert_eq!(res["generation"], rev);
            assert_eq!(
                pool.custom_pipeline_cache_len(),
                1,
                "custom pipeline cache must stay O(1) across repeated hot-reloads (rev {rev})"
            );
        }

        // Warm cache hit when re-putting identical source.
        let put_v2_cached = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid_a,
                "path": "shaders/custom.slang",
                "source": src_v2
            }),
        )
        .unwrap();
        assert_eq!(put_v2_cached["cache_hit"], true);

        // 5. Clearing `shader` via `scene.patch` reverts `argus.screenshot` to default pipeline!
        let clear_patch = call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid_a,
                "ops": [{
                    "op": "update_assets",
                    "layer": "actors",
                    "entity": "hero",
                    "assets": { "shader": null }
                }]
            }),
        )
        .unwrap();
        assert_eq!(clear_patch["applied_ops"], 1);

        let play_cleared = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid_a,
                "max_ticks": 1,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap();
        let run_cleared = play_cleared["run_id"].as_str().unwrap().to_owned();
        let shot_cleared = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid_a,
                "run_id": run_cleared,
                "tick": 0,
                "resolution": [64, 64]
            }),
        )
        .unwrap();
        let digest_cleared = shot_cleared.structured["image_blake3"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_ne!(
            digest_cleared, digest_v2,
            "clearing assets.shader via scene.patch must revert screenshot to default pipeline"
        );

        // Compare against a fresh scene with no custom shader at all -> must match bit-identically!
        let ws_default = build_shader_scene_workspace(None);
        let pool_default = SessionPool::new(
            SharedProjectBase::from_in_memory(ws_default, BTreeMap::new()).unwrap(),
        );
        let sid_def =
            call_tool(&pool_default, None, "session.fork", json!({})).unwrap()["session_id"]
                .as_str()
                .unwrap()
                .to_owned();
        let run_def = call_tool(
            &pool_default,
            None,
            "critic.play",
            json!({
                "session_id": sid_def,
                "max_ticks": 1,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap()["run_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let shot_default = call_tool_with_attachments(
            &pool_default,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid_def,
                "run_id": run_def,
                "tick": 0,
                "resolution": [64, 64]
            }),
        )
        .unwrap();
        assert_eq!(
            digest_cleared,
            shot_default.structured["image_blake3"].as_str().unwrap(),
            "cleared custom shader must render bit-identically to default built-in Forward+ pipeline"
        );
    }

    #[test]
    fn critic_check_warm_shader_cache_preserves_file_and_line_and_skips_invalid_paths() {
        let backend = MockSlangBackend::new();
        let ws = build_shader_scene_workspace(Some("shaders/broken.slang"));
        let shaders = BTreeMap::from([(
            "shaders/broken.slang".to_owned(),
            "// line 1\n// line 2\n// MOCK_SYNTAX_ERROR:3\nfoo bar;\n".to_owned(),
        )]);
        let base = SharedProjectBase::from_in_memory_with_shaders_and_backend(
            ws,
            BTreeMap::new(),
            shaders,
            backend.clone(),
        )
        .unwrap();
        let pool = SessionPool::new(base);
        let sid = call_tool(&pool, None, "session.fork", json!({})).unwrap()["session_id"]
            .as_str()
            .unwrap()
            .to_owned();

        // First critic.check compiles and negatively caches the syntax error.
        let r1 = call_tool(&pool, None, "critic.check", json!({ "session_id": sid })).unwrap();
        assert_eq!(r1["ok"], false);
        assert_eq!(r1["checked_shaders"], 1);
        let calls_after_first = backend.calls.load(Ordering::SeqCst);
        assert_eq!(calls_after_first, 1);

        let diag1 = r1["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["code"] == tethys_render::ERR_SLANG_SYNTAX)
            .expect("expected cached ERR_SLANG_SYNTAX diagnostic");
        assert_eq!(diag1["file"], "shaders/broken.slang");
        assert_eq!(diag1["line"], 3);

        // Second critic.check serves from composite BLAKE3 cache (zero backend calls!) preserving
        // exact file and line!
        let r2 = call_tool(&pool, None, "critic.check", json!({ "session_id": sid })).unwrap();
        assert_eq!(r2["ok"], false);
        assert_eq!(
            backend.calls.load(Ordering::SeqCst),
            calls_after_first,
            "second critic.check must hit warm composite BLAKE3 cache"
        );
        let diag2 = r2["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["code"] == tethys_render::ERR_SLANG_SYNTAX)
            .expect("expected warm-cached ERR_SLANG_SYNTAX diagnostic");
        assert_eq!(diag2["file"], "shaders/broken.slang");
        assert_eq!(diag2["line"], 3);

        // Also verify `SlangPreFlightValidator` skips invalid shader path keys cleanly without
        // emitting duplicate diagnostics (already reported by tethys-argus as ERR_INVALID_SHADER_PATH).
        let validator = pool.base().shader_validator();
        let bad_map = BTreeMap::from([("../bad.slang".to_owned(), "#include \"x\"".to_owned())]);
        let skipped =
            tethys_argus::ShaderPreFlightValidator::validate_shaders(&validator, &bad_map, &[]);
        assert!(
            skipped.is_empty(),
            "invalid shader path keys must be skipped cleanly, got {skipped:?}"
        );
    }

    #[test]
    fn shader_put_compute_profile_passes_critic_check_and_rejects_entity_binding() {
        let backend = MockSlangBackend::new();
        let ws = build_shader_scene_workspace(None);
        let base = SharedProjectBase::from_in_memory_with_shaders_and_backend(
            ws,
            BTreeMap::new(),
            BTreeMap::new(),
            backend.clone(),
        )
        .unwrap();
        let pool = SessionPool::new(base);
        let sid = call_tool(&pool, None, "session.fork", json!({})).unwrap()["session_id"]
            .as_str()
            .unwrap()
            .to_owned();

        let compute_src = "[shader(\"compute\")]\n[numthreads(8, 1, 1)]\nvoid cs_main() {}\n";
        let put_cs = call_tool(
            &pool,
            None,
            "shader.put",
            json!({
                "session_id": sid,
                "path": "shaders/sim_step.slang",
                "profile": "compute",
                "source": compute_src
            }),
        )
        .unwrap();
        assert_eq!(put_cs["path"], "shaders/sim_step.slang");
        assert_eq!(put_cs["profile"], "compute");
        assert_eq!(put_cs["validated"], true);
        assert_eq!(put_cs["entry_points"][0]["name"], "cs_main");
        assert_eq!(put_cs["entry_points"][0]["stage"], "compute");

        let calls_after_put = backend.calls.load(Ordering::SeqCst);
        assert_eq!(calls_after_put, 1);

        // `critic.check` preserves the `Compute` profile recorded in `session.compiled_shaders`,
        // hits the warm composite BLAKE3 cache, and passes cleanly.
        let check_ok =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid })).unwrap();
        assert_eq!(
            check_ok["ok"], true,
            "critic.check must preserve Compute profile for compute shaders: {check_ok}"
        );
        assert!(
            check_ok["checked_shaders"].as_u64().unwrap() >= 1,
            "expected checked_shaders >= 1, got {check_ok}"
        );
        assert_eq!(
            backend.calls.load(Ordering::SeqCst),
            calls_after_put,
            "critic.check should reuse cached Compute compilation"
        );

        // If an entity explicitly binds a Compute shader as its ForwardMesh material shader,
        // `critic.check` must reject that entity usage against `ForwardMesh`.
        let bind_patch = call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid,
                "ops": [{
                    "op": "update_assets",
                    "layer": "actors",
                    "entity": "hero",
                    "assets": { "shader": "shaders/sim_step.slang" }
                }]
            }),
        )
        .unwrap();
        assert_eq!(bind_patch["applied_ops"], 1);

        let check_bad =
            call_tool(&pool, None, "critic.check", json!({ "session_id": sid })).unwrap();
        assert_eq!(check_bad["ok"], false);
        assert!(
            check_bad["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(
                    |d| d["code"] == tethys_render::ERR_SHADER_BINDING_INCOMPATIBLE
                        && d["entity"] == "hero"
                ),
            "expected ERR_SHADER_BINDING_INCOMPATIBLE on entity 'hero', got: {check_bad}"
        );
    }

    #[test]
    fn argus_screenshot_schema_and_temporal_params_validation() {
        let defs = list_tool_definitions();
        let shot_def = defs
            .iter()
            .find(|d| d.name == "argus.screenshot")
            .expect("argus.screenshot tool definition");
        let props = &shot_def.input_schema["properties"];
        let debug_views: Vec<&str> = props["debug_view"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(
            debug_views,
            vec![
                "final",
                "albedo",
                "normals",
                "depth",
                "motion_vectors",
                "reactive_mask",
                "gi_probes",
                "overdraw"
            ]
        );
        let upscalers: Vec<&str> = props["upscaler"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(upscalers, vec!["passthrough", "mit_tsr"]);
        assert_eq!(props["render_scale"]["minimum"], json!(0.5));
        assert_eq!(props["render_scale"]["maximum"], json!(1.0));

        // Parser accepts motion_vectors, reactive_mask, gi_probes, and overdraw.
        assert_eq!(
            parse_screenshot_debug_view(Some("motion_vectors")).unwrap(),
            DebugView::MotionVectors
        );
        assert_eq!(
            parse_screenshot_debug_view(Some("reactive_mask")).unwrap(),
            DebugView::ReactiveMask
        );
        assert_eq!(
            parse_screenshot_debug_view(Some("gi_probes")).unwrap(),
            DebugView::GiProbes
        );
        assert_eq!(
            parse_screenshot_debug_view(Some("overdraw")).unwrap(),
            DebugView::Overdraw
        );

        // Upscaler & render_scale parser validation.
        assert_eq!(
            parse_screenshot_upscaler_mode(None, None).unwrap(),
            TemporalUpscalerMode::Passthrough
        );
        assert_eq!(
            parse_screenshot_upscaler_mode(Some("passthrough"), Some(1.0)).unwrap(),
            TemporalUpscalerMode::Passthrough
        );
        assert_eq!(
            parse_screenshot_upscaler_mode(Some("mit_tsr"), Some(0.7)).unwrap(),
            TemporalUpscalerMode::MitTsr(
                TsrConfig {
                    render_scale: 0.7,
                    ..TsrConfig::default()
                }
                .canonicalized()
            )
        );
        assert_eq!(
            parse_screenshot_upscaler_mode(Some("fsr3"), Some(0.7))
                .unwrap_err()
                .code(),
            "ERR_INVALID_PARAMS"
        );
        for bad_scale in [0.49_f32, 1.01, 0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                parse_screenshot_upscaler_mode(Some("mit_tsr"), Some(bad_scale))
                    .unwrap_err()
                    .code(),
                "ERR_INVALID_PARAMS"
            );
        }
    }

    fn decode_base64_png_rgba8(b64: &str) -> (u32, u32, Vec<u8>) {
        use base64::Engine as _;
        let png_bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("decode base64 png");
        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let mut reader = decoder.read_info().expect("read png info");
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).expect("decode png frame");
        assert_eq!(info.color_type, png::ColorType::Rgba);
        buf.truncate(info.buffer_size());
        (info.width, info.height, buf)
    }

    #[test]
    fn argus_screenshot_temporal_motion_vectors_reactive_mask_and_mit_tsr_warmup_lavapipe() {
        let _gpu_guard = lock_lavapipe_gpu();
        let tmp = TempWorkspaceDir::new("temporal_screenshot");
        let root = &tmp.0;

        // 1. Write a minimal Hd2D workspace with a moving cuboid and a 2-frame animated flipbook sprite.
        let project_toml = r#"
schema_version = 1
name = "temporal_screenshot_test"
profile = "Hd2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 0.0, 4.5],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["actors"]
        }"#;
        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "mover",
                    "components": {
                        "Transform3D": { "pos": [-0.8, 0.0, 0.0] },
                        "RigidBody": {
                            "body_type": 0,
                            "linear_velocity": [6.0, 0.0, 0.0],
                            "gravity_scale": 0.0
                        },
                        "Collider": {
                            "shape_kind": 0,
                            "half_extents": [0.6, 0.6, 0.4]
                        }
                    }
                },
                {
                    "id": "hero_sprite",
                    "assets": {
                        "flipbook": "sprites/hero.aseprite",
                        "anim_clip": "idle"
                    },
                    "components": {
                        "Transform3D": { "pos": [0.9, 0.0, 0.2] },
                        "FlipbookState": {
                            "clip_hash": 0,
                            "start_tick": 0,
                            "flags": 1
                        }
                    }
                }
            ]
        }"#;

        atomic_write_bytes(&root.join("project.toml"), project_toml.as_bytes()).unwrap();
        atomic_write_bytes(&root.join("scenes/arena/scene.json"), scene_json.as_bytes()).unwrap();
        atomic_write_bytes(
            &root.join("scenes/arena/layers/actors.layer.json"),
            actors_layer.as_bytes(),
        )
        .unwrap();

        // 2. Write cooked 64x32 sprite atlas (2 opaque 32x32 frames), flipbook (2 ticks/frame),
        //    and manifest so `hero_sprite` transitions from frame 0 -> frame 1 at tick 2!
        let mut atlas_rgba = vec![0u8; 64 * 32 * 4];
        for y in 0..32usize {
            for x in 0..64usize {
                let idx = (y * 64 + x) * 4;
                if x < 32 {
                    atlas_rgba[idx..idx + 4].copy_from_slice(&[240, 40, 40, 255]);
                } else {
                    atlas_rgba[idx..idx + 4].copy_from_slice(&[40, 220, 80, 255]);
                }
            }
        }
        let (ktx2_bytes, _) = tethys_assets::ingest::texture::encode_rgba_to_ktx2(
            64,
            32,
            &atlas_rgba,
            TextureColorSpace::Srgb,
            false,
            true,
        )
        .expect("encode atlas ktx2");
        let tex_rel = ".tethys/cooked/hero/hero.ktx2";
        atomic_write_bytes(&root.join(tex_rel), &ktx2_bytes).unwrap();

        let atlas = tethys_assets::CookedAtlas {
            width: 64,
            height: 32,
            padding: 0,
            channels: vec!["albedo".to_owned()],
            sprites: vec![
                tethys_assets::AtlasSpriteEntry {
                    name: "f0".to_owned(),
                    x: 0,
                    y: 0,
                    w: 32,
                    h: 32,
                    pivot_px: [16.0, 16.0],
                    uv_min: [0.0, 0.0],
                    uv_max: [0.5, 1.0],
                },
                tethys_assets::AtlasSpriteEntry {
                    name: "f1".to_owned(),
                    x: 32,
                    y: 0,
                    w: 32,
                    h: 32,
                    pivot_px: [16.0, 16.0],
                    uv_min: [0.5, 0.0],
                    uv_max: [1.0, 1.0],
                },
            ],
        };
        let atlas_rel = ".tethys/cooked/hero/hero.tatlas";
        atlas.write_to_file(&root.join(atlas_rel)).unwrap();

        let flipbook = tethys_assets::CookedFlipbook {
            atlas_ref: atlas_rel.to_owned(),
            tags: vec![tethys_assets::FlipbookTag {
                name: "idle".to_owned(),
                direction: "forward".to_owned(),
                looping: true,
                frames: vec![
                    tethys_assets::FlipbookFrame {
                        sprite_index: 0,
                        duration_ms: 33,
                        duration_ticks_60hz: 2,
                    },
                    tethys_assets::FlipbookFrame {
                        sprite_index: 1,
                        duration_ms: 33,
                        duration_ticks_60hz: 2,
                    },
                ],
            }],
        };
        let fb_rel = ".tethys/cooked/hero/hero.tflipbook";
        flipbook.write_to_file(&root.join(fb_rel)).unwrap();

        let manifest = AssetManifest {
            asset_id: "sprites/hero.aseprite".to_owned(),
            content_hash: "b3_1111111111111111111111111111111111111111111111111111111111111111"
                .to_owned(),
            kind: AssetKind::SpriteAtlas,
            cook_quality: CookQuality::Final,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: Some(tethys_assets::SpriteManifest {
                atlas_width: 64,
                atlas_height: 32,
                frames: 2,
                layers: vec!["albedo".to_owned()],
                tags: vec![tethys_assets::SpriteTagManifest {
                    name: "idle".to_owned(),
                    frames: 2,
                    duration_ms: 66,
                    looping: true,
                }],
            }),
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([
                ("texture".to_owned(), tex_rel.to_owned()),
                ("atlas".to_owned(), atlas_rel.to_owned()),
                ("flipbook".to_owned(), fb_rel.to_owned()),
            ]),
            warnings: Vec::new(),
        };
        let manifest_path = root.join(".tethys/manifests/sprites/hero.aseprite.manifest.json");
        atomic_write_bytes(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap().as_bytes(),
        )
        .unwrap();

        let base = SharedProjectBase::load_from_dir(root).expect("load project base");
        let pool = SessionPool::new(base);
        let sid = call_tool(&pool, None, "session.fork", json!({})).unwrap()["session_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let play = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid,
                "max_ticks": 10,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap();
        let run_id = play["run_id"].as_str().unwrap().to_owned();

        // 3a. `motion_vectors` at tick == 0 -> clean Reset: only sky (0,0,0) or static foreground (128,128,0).
        let mv_t0 = match call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [64, 64],
                "debug_view": "motion_vectors"
            }),
        ) {
            Ok(out) => out,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("argus.screenshot failed with TETHYS_REQUIRE_LAVAPIPE=1: {err}");
                }
                return;
            }
        };
        assert_eq!(mv_t0.structured["debug_view"], "motion_vectors");
        let (_, _, rgba_t0) = decode_base64_png_rgba8(&mv_t0.image.as_ref().unwrap().base64_data);
        let mut static_fg_t0 = 0usize;
        for px in rgba_t0.chunks_exact(4) {
            let is_sky = px[0] == 0 && px[1] == 0 && px[2] == 0;
            let is_static_fg =
                (127..=128).contains(&px[0]) && (127..=128).contains(&px[1]) && px[2] == 0;
            assert!(
                is_sky || is_static_fg,
                "tick 0 motion_vectors must only contain sky (0,0,0) or static foreground (~128,~128,0), got {px:?}"
            );
            if is_static_fg {
                static_fg_t0 += 1;
            }
        }
        assert!(
            static_fg_t0 > 0,
            "expected visible static foreground at tick 0"
        );

        // 3b. `motion_vectors` at tick == 4 -> moving cuboid produces non-zero velocity pixels!
        let mv_t4 = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 4,
                "resolution": [64, 64],
                "debug_view": "motion_vectors"
            }),
        )
        .unwrap();
        let (_, _, rgba_t4) = decode_base64_png_rgba8(&mv_t4.image.as_ref().unwrap().base64_data);
        let moving_pixels = rgba_t4
            .chunks_exact(4)
            .filter(|px| {
                !(px[0] == 0 && px[1] == 0 && px[2] == 0)
                    && (!(127..=128).contains(&px[0]) || !(127..=128).contains(&px[1]))
            })
            .count();
        assert!(
            moving_pixels > 0,
            "tick 4 motion_vectors must contain non-zero velocity pixels for moving entity"
        );

        // 3c. `reactive_mask` at tick == 2 -> flipbook frame transition (f0 -> f1) produces 255 reactive pixels!
        let reactive_t2 = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 2,
                "resolution": [64, 64],
                "debug_view": "reactive_mask"
            }),
        )
        .unwrap();
        assert_eq!(reactive_t2.structured["debug_view"], "reactive_mask");
        let (_, _, rgba_reactive) =
            decode_base64_png_rgba8(&reactive_t2.image.as_ref().unwrap().base64_data);
        let reactive_255_pixels = rgba_reactive
            .chunks_exact(4)
            .filter(|px| px[0] == 255 && px[1] == 255 && px[2] == 255)
            .count();
        assert!(
            reactive_255_pixels > 0,
            "tick 2 reactive_mask must contain 255 reactive pixels on flipbook transition frame"
        );

        // 3d. `final` with `upscaler: "mit_tsr"` and `render_scale: 0.7` warms up deterministically
        //     and produces identical `image_blake3` across two independent calls (even with an
        //     intervening Passthrough call on the shared offscreen engine!).
        let tsr_a = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 8,
                "resolution": [64, 64],
                "debug_view": "final",
                "upscaler": "mit_tsr",
                "render_scale": 0.7
            }),
        )
        .unwrap();
        let _intervening_passthrough = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 3,
                "resolution": [64, 64],
                "debug_view": "final",
                "upscaler": "passthrough"
            }),
        )
        .unwrap();
        let tsr_b = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 8,
                "resolution": [64, 64],
                "debug_view": "final",
                "upscaler": "mit_tsr",
                "render_scale": 0.7
            }),
        )
        .unwrap();
        assert_eq!(
            tsr_a.structured["image_blake3"], tsr_b.structured["image_blake3"],
            "MitTsr warmup screenshots must be byte-identical across independent calls"
        );
    }

    #[test]
    fn argus_screenshot_gi_probes_produces_valid_png_and_places_probes_outside_walls() {
        let _gpu_guard = lock_lavapipe_gpu();
        let tmp = TempWorkspaceDir::new("gi_probes_screenshot");
        let root = &tmp.0;

        std::fs::create_dir_all(root.join("scenes/room/layers")).unwrap();
        let project_toml = r#"
schema_version = 1
name = "gi-probes-test"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/room/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        std::fs::write(root.join("project.toml"), project_toml).unwrap();
        std::fs::write(
            root.join("scenes/room/scene.json"),
            json!({
                "schema_version": 1,
                "id": "room",
                "layers": ["main"],
                "camera": {
                    "projection": "perspective",
                    "pos": [0.0, 2.0, 5.0],
                    "target": [0.0, 1.0, 0.0],
                    "up": [0.0, 1.0, 0.0],
                    "fov_deg": 60.0,
                    "near": 0.1,
                    "far": 100.0
                },
                "environment": {
                    "ambient_color": [0.2, 0.2, 0.25],
                    "ambient_intensity": 0.2,
                    "clear_color": [0.05, 0.06, 0.09, 1.0]
                }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            root.join("scenes/room/layers/main.layer.json"),
            json!({
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "floor",
                        "components": {
                            "Transform3D": { "pos": [0.0, -0.25, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                            "Collider": { "shape_kind": 0, "half_extents": [4.0, 0.25, 4.0], "flags": 1 }
                        }
                    },
                    {
                        "id": "back_wall",
                        "components": {
                            "Transform3D": { "pos": [0.0, 1.5, -2.5], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                            "Collider": { "shape_kind": 0, "half_extents": [4.0, 1.5, 0.25], "flags": 1 }
                        }
                    },
                    {
                        "id": "left_wall",
                        "components": {
                            "Transform3D": { "pos": [-3.5, 1.5, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                            "Collider": { "shape_kind": 0, "half_extents": [0.25, 1.5, 3.0], "flags": 1 }
                        }
                    }
                ]
            })
            .to_string(),
        )
        .unwrap();

        let base = SharedProjectBase::load_from_dir(root).unwrap();
        let pool = SessionPool::new(base);
        let forked = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = forked["session_id"].as_str().unwrap().to_owned();

        let play_out = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid,
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [1],
                "max_ticks": 4
            }),
        )
        .unwrap();
        let run_id = play_out["run_id"].as_str().unwrap().to_owned();

        let gi_shot = match call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [96, 64],
                "debug_view": "gi_probes",
                "format": "png"
            }),
        ) {
            Ok(out) => out,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!(
                        "argus.screenshot gi_probes failed with TETHYS_REQUIRE_LAVAPIPE=1: {err}"
                    );
                }
                return;
            }
        };

        assert_eq!(gi_shot.structured["debug_view"], "gi_probes");
        assert_eq!(gi_shot.structured["format"], "png");
        let gi_img = gi_shot.image.expect("gi_probes image attachment");
        assert_eq!(gi_img.mime_type, "image/png");
        let (w, h, gi_rgba) = decode_base64_png_rgba8(&gi_img.base64_data);
        assert_eq!((w, h), (96, 64));
        assert_eq!(gi_rgba.len(), (96 * 64 * 4) as usize);

        let final_shot = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [96, 64],
                "debug_view": "final",
                "format": "png"
            }),
        )
        .unwrap();
        assert_ne!(
            gi_shot.structured["image_blake3"], final_shot.structured["image_blake3"],
            "gi_probes screenshot must render visible probe spheres distinct from final view"
        );
    }

    #[test]
    fn nav_bot_scene_hint_and_navmesh_overlay_schema_and_parser() {
        let defs = list_tool_definitions();
        let screenshot_def = defs
            .iter()
            .find(|d| d.name == "argus.screenshot")
            .expect("argus.screenshot tool definition");
        let overlay_enum = screenshot_def.input_schema["properties"]["overlays"]["items"]["enum"]
            .as_array()
            .expect("overlays enum array");
        assert!(
            overlay_enum.iter().any(|v| v == "navmesh"),
            "argus.screenshot overlays schema must include 'navmesh': {overlay_enum:?}"
        );

        let parsed =
            parse_screenshot_overlays(Some(vec!["set_of_mark".to_owned(), "navmesh".to_owned()]))
                .expect("parse navmesh overlay");
        assert!(parsed.contains(&ArgusOverlayKind::SetOfMark));
        assert!(parsed.contains(&ArgusOverlayKind::Navmesh));

        let err = parse_screenshot_overlays(Some(vec!["bogus_overlay".to_owned()]))
            .expect_err("unknown overlay must fail");
        assert!(
            err.to_string().contains("'navmesh'"),
            "overlay parse error must mention 'navmesh': {err}"
        );

        let ws = build_shader_scene_workspace(None);
        let base = SharedProjectBase::from_in_memory(ws, BTreeMap::new()).unwrap();
        let pool = SessionPool::new(base);
        let forked = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = forked["session_id"].as_str().unwrap().to_owned();
        let sim_id = SimSessionId(sid.clone());
        let nav_args = CriticPlayArgs {
            session_id: sid,
            scene: None,
            scenario: PlayScenario::NavBot(tethys_argus::NavBotScenario {
                entity: "hero".to_owned(),
                target_entity: None,
                target_pos: Some([4.0, 0.0, 0.0]),
                move_speed: None,
                arrival_radius: None,
                repath_interval_ticks: None,
                agent_radius: None,
                agent_height: None,
                cell_size: None,
                max_expanded_nodes: None,
                action_mapping: None,
            }),
            seeds: vec![1],
            invariants: Vec::new(),
            budgets: PlayBudgets::default(),
            max_ticks: 10,
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let hint = pool
            .with_session(&sim_id, None, |session, _| {
                Ok(resolve_play_scene_hint(session, &nav_args))
            })
            .expect("resolve_play_scene_hint");
        assert_eq!(
            hint.as_deref(),
            Some("scenes/arena"),
            "PlayScenario::NavBot must resolve session scene hint identically to Timeline"
        );
    }

    #[test]
    fn argus_lighting_audit_pure_json_zero_image_tokens_and_overdraw_screenshot() {
        let _gpu_guard = lock_lavapipe_gpu();
        let tmp = TempWorkspaceDir::new("lighting_audit_and_overdraw");
        let root = &tmp.0;

        std::fs::create_dir_all(root.join("scenes/stage/layers")).unwrap();
        let project_toml = r#"
schema_version = 1
name = "lighting-audit-test"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/stage/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        std::fs::write(root.join("project.toml"), project_toml).unwrap();
        std::fs::write(
            root.join("scenes/stage/scene.json"),
            json!({
                "schema_version": 1,
                "id": "stage",
                "layers": ["main"],
                "camera": {
                    "projection": "perspective",
                    "pos": [0.0, 2.0, 6.0],
                    "target": [0.0, 0.5, 0.0],
                    "up": [0.0, 1.0, 0.0],
                    "fov_deg": 60.0,
                    "near": 0.1,
                    "far": 100.0
                },
                "environment": {
                    "ambient_color": [0.3, 0.3, 0.35],
                    "ambient_intensity": 0.3,
                    "clear_color": [0.08, 0.1, 0.14, 1.0]
                }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            root.join("scenes/stage/layers/main.layer.json"),
            json!({
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "floor",
                        "components": {
                            "Transform3D": { "pos": [0.0, -0.25, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                            "Collider": { "shape_kind": 0, "half_extents": [4.0, 0.25, 4.0], "flags": 1 }
                        }
                    },
                    {
                        "id": "hero",
                        "components": {
                            "Transform3D": { "pos": [0.0, 0.75, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                            "Collider": { "shape_kind": 0, "half_extents": [0.5, 0.75, 0.5], "flags": 0 }
                        }
                    }
                ]
            })
            .to_string(),
        )
        .unwrap();

        let base = SharedProjectBase::load_from_dir(root).unwrap();
        let pool = SessionPool::new(base);
        let forked = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = forked["session_id"].as_str().unwrap().to_owned();

        // 1. Plain critic.play with NO GPU budgets MUST NOT wake the offscreen renderer.
        let play_out = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid,
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [1],
                "max_ticks": 6,
                "budgets": { "max_sim_tick_us": 1 }
            }),
        )
        .unwrap();
        assert_eq!(play_out["passed"], true);
        assert!(play_out.get("gpu_budget_evaluation").is_none());
        assert!(
            !pool.has_initialized_renderer(),
            "critic.play without GPU budgets must never wake offscreen GPU renderer"
        );
        let run_id = play_out["run_id"].as_str().unwrap().to_owned();

        // 2. Unknown focus_entity -> -32602 InvalidParams BEFORE waking GPU!
        let bad_focus = call_tool_with_attachments(
            &pool,
            None,
            "argus.lighting_audit",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "focus_entity": "does_not_exist"
            }),
        )
        .unwrap_err();
        assert_eq!(bad_focus.json_rpc_code(), -32602);
        assert_eq!(bad_focus.code(), "ERR_INVALID_PARAMS");
        assert!(
            !pool.has_initialized_renderer(),
            "invalid focus_entity must fail before waking offscreen GPU renderer"
        );

        // 3. Invalid overdraw_threshold = 0 -> -32602 InvalidParams.
        let bad_thresh = call_tool_with_attachments(
            &pool,
            None,
            "argus.lighting_audit",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "overdraw_threshold": 0
            }),
        )
        .unwrap_err();
        assert_eq!(bad_thresh.json_rpc_code(), -32602);

        // 4. Valid `argus.lighting_audit` returns pure JSON with ZERO image attachments / fields!
        let audit_out = match call_tool_with_attachments(
            &pool,
            None,
            "argus.lighting_audit",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 4,
                "resolution": [96, 64],
                "overdraw_threshold": 2,
                "upscaler": "mit_tsr",
                "render_scale": 0.75
            }),
        ) {
            Ok(out) => out,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("argus.lighting_audit failed with TETHYS_REQUIRE_LAVAPIPE=1: {err}");
                }
                return;
            }
        };
        assert!(
            audit_out.image.is_none(),
            "INV-1: argus.lighting_audit MUST NOT attach any image"
        );
        let s = &audit_out.structured;
        assert!(s.get("base64_data").is_none());
        assert!(s.get("image_blake3").is_none());
        assert!(s.get("mime_type").is_none());
        assert_eq!(s["run_id"], run_id);
        assert_eq!(s["tick"], 4);
        assert_eq!(s["resolution"], json!([96, 64]));
        assert!(s["internal_resolution"].is_array());
        assert_eq!(
            s["luminance"]["log2_histogram"].as_array().unwrap().len(),
            16
        );
        assert_eq!(s["overdraw"]["threshold"], 2);
        assert_eq!(s["focus_contrast"]["entity_name"], "hero");
        assert!(s["diagnostics"]["underexposed"].is_boolean());
        assert!(s["diagnostics"]["overexposed"].is_boolean());
        assert!(s["diagnostics"]["low_focus_contrast"].is_boolean());
        assert!(s["diagnostics"]["excessive_overdraw"].is_boolean());
        assert!(s["frame_counters"]["draw_calls"].is_u64());
        assert!(s["adapter"]["name"].is_string());

        // 5. `argus.screenshot` accepts `debug_view: "overdraw"` and returns a valid PNG.
        let overdraw_shot = call_tool_with_attachments(
            &pool,
            None,
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [64, 64],
                "debug_view": "overdraw",
                "format": "png"
            }),
        )
        .unwrap();
        assert_eq!(overdraw_shot.structured["debug_view"], "overdraw");
        let img = overdraw_shot.image.expect("overdraw screenshot image");
        let (w, h, _) = decode_base64_png_rgba8(&img.base64_data);
        assert_eq!((w, h), (64, 64));

        // 6. `critic.play` with tight GPU budgets fails with deterministic `budget_violations`
        //    while `max_sim_tick_us: 1` never triggers a violation.
        let tight_play = call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sid,
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [1],
                "max_ticks": 4,
                "budgets": {
                    "max_sim_tick_us": 1,
                    "max_draw_calls": 0,
                    "max_triangles": 0,
                    "max_overdraw_ratio": 0.0,
                    "gpu_budget_ticks": [0, 4]
                }
            }),
        )
        .unwrap();
        assert_eq!(tight_play["passed"], false);
        let seed0 = &tight_play["seed_results"][0];
        assert_eq!(seed0["passed"], false);
        let seed_violations = seed0["budget_violations"].as_array().unwrap();
        assert!(
            !seed_violations.is_empty(),
            "expected deterministic GPU budget violations, got: {tight_play}"
        );
        assert!(
            seed_violations
                .iter()
                .all(|v| !v.as_str().unwrap().contains("max_sim_tick_us")),
            "wall-clock max_sim_tick_us must never produce a violation"
        );
        let gpu_eval = &tight_play["gpu_budget_evaluation"];
        assert_eq!(gpu_eval["samples"].as_array().unwrap().len(), 2);
        assert_eq!(gpu_eval["samples"][0]["tick"], 0);
        assert_eq!(gpu_eval["samples"][1]["tick"], 4);
        assert!(gpu_eval["samples"][0]["observation"]["overdraw_ratio"].is_number());

        // 7. Verify the stored RecordedRun.report inside SimSession matches the failed status
        //    and GPU budget_violations returned by `critic.play`.
        let tight_run_id = tight_play["run_id"].as_str().unwrap().to_owned();
        let expected_violations: Vec<String> = seed_violations
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        pool.with_session(&SimSessionId(sid.clone()), None, |session, _| {
            let stored = session.get_run(&tight_run_id)?;
            assert!(!stored.report.passed);
            let stored_seed = stored
                .report
                .seed_results
                .iter()
                .find(|s| s.seed == stored.report.retained_seed)
                .expect("stored retained seed result");
            assert!(!stored_seed.passed);
            assert_eq!(stored_seed.budget_violations, expected_violations);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn critic_play_network_sim_returns_deterministic_stats_rejects_invalid_and_preserves_legacy() {
        let tmp = TempWorkspaceDir::new("network_sim_mcp");
        write_test_project_on_disk(&tmp.0);
        let base = SharedProjectBase::load_from_dir(&tmp.0).unwrap();
        let pool = SessionPool::new(base);

        let forked = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = forked["session_id"].as_str().unwrap().to_owned();

        // 1. Omitting `network_sim` over JSON-RPC succeeds cleanly with `network_stats` omitted.
        let DispatchOutcome::Response(legacy_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 30
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC response for legacy critic.play");
        };
        assert!(
            legacy_rpc.get("error").is_none(),
            "unexpected error: {legacy_rpc}"
        );
        let legacy = &legacy_rpc["result"]["structuredContent"];
        assert_eq!(legacy["passed"], true);
        assert!(legacy["seed_results"][0].get("network_stats").is_none());

        // 2. Enabling `network_sim` over JSON-RPC returns deterministic `network_stats`.
        let net_rpc_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "critic.play",
                "arguments": {
                    "session_id": sid,
                    "scenario": { "kind": "timeline", "entries": [] },
                    "seeds": [42],
                    "max_ticks": 60,
                    "network_sim": {
                        "rtt_ms": 80,
                        "jitter_ms": 15,
                        "packet_loss_pct": 5.0,
                        "reorder_pct": 10.0,
                        "peer_count": 3,
                        "channel_mode": "reliable_ordered"
                    }
                }
            }
        });
        let DispatchOutcome::Response(net_a_rpc) =
            dispatch_json_rpc_value(&pool, None, net_rpc_req.clone())
        else {
            panic!("expected JSON-RPC response for net_a");
        };
        let DispatchOutcome::Response(net_b_rpc) =
            dispatch_json_rpc_value(&pool, None, net_rpc_req)
        else {
            panic!("expected JSON-RPC response for net_b");
        };
        assert!(
            net_a_rpc.get("error").is_none(),
            "unexpected error: {net_a_rpc}"
        );
        let net_a = &net_a_rpc["result"]["structuredContent"];
        let net_b = &net_b_rpc["result"]["structuredContent"];
        assert_eq!(net_a["passed"], true);
        let stats_a = &net_a["seed_results"][0]["network_stats"];
        let stats_b = &net_b["seed_results"][0]["network_stats"];
        assert_eq!(stats_a, stats_b);
        assert_eq!(stats_a["peer_count"], 3);
        assert_eq!(stats_a["packets_sent"], 120);
        assert!(stats_a["packets_dropped"].as_u64().unwrap() > 0);
        assert!(stats_a["reliable_hol_stall_ticks"].as_u64().unwrap() > 0);
        assert_eq!(stats_a["endpoints_converged"], true);
        assert_eq!(stats_a["desync_detected"], false);

        // 3. Invalid `network_sim` returns a structured JSON-RPC tool error (`isError: true`).
        let DispatchOutcome::Response(bad_pct_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 10,
                        "network_sim": {
                            "packet_loss_pct": 101.0
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC error response for invalid packet_loss_pct");
        };
        assert_eq!(bad_pct_rpc["result"]["isError"], true);
        assert_eq!(
            bad_pct_rpc["result"]["structuredContent"]["code"],
            "ERR_ARGUS_ERROR"
        );

        let DispatchOutcome::Response(neg_rtt_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 10,
                        "network_sim": {
                            "rtt_ms": -10
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC error response for negative rtt_ms");
        };
        assert_eq!(neg_rtt_rpc["result"]["isError"], true);
        assert_eq!(
            neg_rtt_rpc["result"]["structuredContent"]["code"],
            "ERR_INVALID_PARAMS"
        );

        // 4. Verify `critic.play` inputSchema exposes the complete strict nested `network_sim` schema.
        let play_def = list_tool_definitions()
            .into_iter()
            .find(|t| t.name == "critic.play")
            .expect("critic.play tool definition");
        let net_schema = &play_def.input_schema["properties"]["network_sim"];
        assert_eq!(net_schema["type"], "object");
        assert_eq!(net_schema["additionalProperties"], false);
        let props = net_schema["properties"]
            .as_object()
            .expect("network_sim properties");
        assert_eq!(props.len(), 10);
        assert_eq!(
            props["rtt_ms"],
            json!({ "type": "integer", "minimum": 0, "maximum": 10000 })
        );
        assert_eq!(
            props["jitter_ms"],
            json!({ "type": "integer", "minimum": 0, "maximum": 5000 })
        );
        assert_eq!(
            props["packet_loss_pct"],
            json!({ "type": "number", "minimum": 0.0, "maximum": 100.0 })
        );
        assert_eq!(
            props["reorder_pct"],
            json!({ "type": "number", "minimum": 0.0, "maximum": 100.0 })
        );
        assert_eq!(
            props["duplicate_pct"],
            json!({ "type": "number", "minimum": 0.0, "maximum": 100.0 })
        );
        assert_eq!(
            props["peer_count"],
            json!({ "type": "integer", "minimum": 1, "maximum": 64 })
        );
        assert_eq!(
            props["channel_mode"],
            json!({ "type": "string", "enum": ["reliable_ordered", "unreliable_datagram"] })
        );
        assert_eq!(
            props["seed_override"],
            json!({ "type": "integer", "minimum": 0 })
        );
        assert_eq!(
            props["rollback"],
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "max_rollback_frames": { "type": "integer", "minimum": 1, "maximum": 16 },
                    "input_delay": { "type": "integer", "minimum": 0, "maximum": 3 },
                    "input_redundancy": { "type": "integer", "minimum": 1, "maximum": 16 },
                    "checksum_interval": { "type": "integer", "minimum": 1, "maximum": 3600 },
                    "resync_authority_peer": { "type": "integer", "minimum": 1, "maximum": 8 },
                    "inject_desync": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["tick", "peer_index"],
                        "properties": {
                            "tick": { "type": "integer", "minimum": 1 },
                            "peer_index": { "type": "integer", "minimum": 0, "maximum": 7 }
                        }
                    }
                }
            })
        );
        assert_eq!(
            props["prediction"],
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "snapshot_rate_hz": { "type": "integer", "minimum": 1, "maximum": 60 },
                    "aoi_radius": { "type": "number", "exclusiveMinimum": 0.0 },
                    "aoi_hysteresis": { "type": "number", "minimum": 0.0 },
                    "reconciliation_epsilon": { "type": "number", "minimum": 0.0 },
                    "snap_threshold": { "type": "number", "exclusiveMinimum": 0.0 },
                    "max_prediction_window": { "type": "integer", "minimum": 1 },
                    "input_redundancy": { "type": "integer", "minimum": 1, "maximum": 16 },
                    "max_future_input_ticks": { "type": "integer", "minimum": 1 }
                }
            })
        );
        let invariants_desc = play_def.input_schema["properties"]["invariants"]["description"]
            .as_str()
            .expect("invariants description");
        assert!(invariants_desc.contains("zero_desync"));
        assert!(invariants_desc.contains("max_rollback_depth"));
        assert!(invariants_desc.contains("max_server_tick_ms"));
        assert!(invariants_desc.contains("prediction_converged"));
    }

    #[test]
    fn critic_play_rollback_mcp_schema_and_invariants_preserve_legacy_compat() {
        let tmp = TempWorkspaceDir::new("rollback_mcp_e2e");
        write_test_project_on_disk(&tmp.0);
        let base = SharedProjectBase::load_from_dir(&tmp.0).unwrap();
        let pool = SessionPool::new(base);

        let forked = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = forked["session_id"].as_str().unwrap().to_owned();

        // 1. Legacy T-25 `network_sim` (no `rollback` field) continues to pass with `zero_desync`
        //    and `max_rollback_depth`.
        let DispatchOutcome::Response(legacy_net_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 30,
                        "invariants": [
                            { "kind": "zero_desync", "id": "zd_legacy" },
                            { "kind": "max_rollback_depth", "id": "mrd_legacy" }
                        ],
                        "network_sim": {
                            "rtt_ms": 40,
                            "packet_loss_pct": 0.0,
                            "peer_count": 2,
                            "channel_mode": "reliable_ordered"
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC response for legacy network_sim");
        };
        let legacy_sc = &legacy_net_rpc["result"]["structuredContent"];
        assert_eq!(
            legacy_sc["passed"], true,
            "legacy_net_rpc: {legacy_net_rpc}"
        );
        assert_eq!(
            legacy_sc["seed_results"][0]["network_stats"]["max_rollback_depth"],
            0
        );
        assert_eq!(
            legacy_sc["seed_results"][0]["network_stats"]["desync_count"],
            0
        );

        // 2. Rollback mode with `zero_desync` + `max_rollback_depth` passes cleanly over JSON-RPC.
        let DispatchOutcome::Response(rb_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": {
                            "kind": "timeline",
                            "entries": [
                                { "tick_start": 28, "tick_end": 30, "action": "jump" },
                                { "tick_start": 58, "tick_end": 60, "action": "jump" }
                            ]
                        },
                        "seeds": [42],
                        "max_ticks": 90,
                        "invariants": [
                            { "kind": "zero_desync", "id": "zd_rb" },
                            { "kind": "max_rollback_depth", "id": "mrd_rb", "max_depth": 8 }
                        ],
                        "network_sim": {
                            "rtt_ms": 100,
                            "packet_loss_pct": 5.0,
                            "peer_count": 2,
                            "rollback": {
                                "max_rollback_frames": 8,
                                "input_delay": 0,
                                "input_redundancy": 8,
                                "checksum_interval": 30
                            }
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC response for rollback critic.play");
        };
        let rb_sc = &rb_rpc["result"]["structuredContent"];
        assert_eq!(rb_sc["passed"], true, "rb_rpc: {rb_rpc}");
        let rb_stats = &rb_sc["seed_results"][0]["network_stats"];
        assert_eq!(rb_stats["endpoints_converged"], true);
        assert_eq!(rb_stats["desync_count"], 0);
        assert!(rb_stats["checksums_verified"].as_u64().unwrap() >= 2);
        assert!(rb_stats["max_rollback_depth"].as_u64().unwrap() <= 8);

        // 3. Rollback mode with `inject_desync` over JSON-RPC records `desync_recoveries` and
        //    fails `zero_desync` cleanly.
        let DispatchOutcome::Response(inj_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 120,
                        "invariants": [
                            { "kind": "zero_desync", "id": "zd_inj" }
                        ],
                        "network_sim": {
                            "rtt_ms": 60,
                            "packet_loss_pct": 0.0,
                            "peer_count": 2,
                            "rollback": {
                                "max_rollback_frames": 8,
                                "checksum_interval": 30,
                                "inject_desync": {
                                    "tick": 45,
                                    "peer_index": 1
                                }
                            }
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC response for inject_desync critic.play");
        };
        let inj_sc = &inj_rpc["result"]["structuredContent"];
        assert_eq!(inj_sc["passed"], false);
        let inj_stats = &inj_sc["seed_results"][0]["network_stats"];
        assert_eq!(inj_stats["endpoints_converged"], true);
        assert_eq!(inj_stats["desync_recoveries"].as_array().unwrap().len(), 1);
        assert_eq!(inj_stats["desync_recoveries"][0]["codec"], "zstd");

        // 4. Unknown field in `rollback` or `inject_desync` is rejected by strict serde schema.
        let DispatchOutcome::Response(unknown_rb) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 10,
                        "network_sim": {
                            "peer_count": 2,
                            "rollback": {
                                "bogus_field": true
                            }
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC error response for unknown rollback field");
        };
        assert_eq!(unknown_rb["result"]["isError"], true);
        assert_eq!(
            unknown_rb["result"]["structuredContent"]["code"],
            "ERR_INVALID_PARAMS"
        );
    }

    #[test]
    fn critic_play_prediction_mcp_schema_execution_and_mutual_exclusion() {
        let tmp = TempWorkspaceDir::new("prediction_mcp_e2e");
        write_test_project_on_disk(&tmp.0);
        // Add a static floor collider so `knight` lands and rests cleanly instead of free-falling.
        let grounded_layer = r#"{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {
                    "id": "floor",
                    "components": {
                        "Transform3D": { "pos": [0.0, -0.5, 0.0] },
                        "Collider": {
                            "shape_kind": 0,
                            "flags": 1,
                            "half_extents": [20.0, 0.5, 20.0]
                        }
                    }
                },
                {
                    "id": "knight",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.5, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;
        atomic_write_bytes(
            &tmp.0.join("scenes/arena/layers/world.layer.json"),
            grounded_layer.as_bytes(),
        )
        .unwrap();
        let base = SharedProjectBase::load_from_dir(&tmp.0).unwrap();
        let pool = SessionPool::new(base);

        let forked = call_tool(&pool, None, "session.fork", json!({})).unwrap();
        let sid = forked["session_id"].as_str().unwrap().to_owned();

        // 1. Prediction mode over JSON-RPC with `prediction_converged` + `max_server_tick_ms`
        //    succeeds cleanly and emits `network_stats.prediction`.
        let DispatchOutcome::Response(pred_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": {
                            "kind": "timeline",
                            "entries": [
                                { "tick_start": 10, "tick_end": 12, "action": "jump" }
                            ]
                        },
                        "seeds": [42],
                        "max_ticks": 60,
                        "invariants": [
                            { "kind": "no_script_errors", "id": "no_err" },
                            {
                                "kind": "prediction_converged",
                                "id": "pred_conv",
                                "max_position_error": 0.05,
                                "max_teleports": 0
                            },
                            {
                                "kind": "max_server_tick_ms",
                                "id": "server_tick_budget",
                                "max_ms": 25.0
                            }
                        ],
                        "network_sim": {
                            "rtt_ms": 60,
                            "packet_loss_pct": 0.0,
                            "peer_count": 4,
                            "prediction": {
                                "snapshot_rate_hz": 20,
                                "aoi_radius": 50.0,
                                "aoi_hysteresis": 5.0,
                                "reconciliation_epsilon": 0.001,
                                "snap_threshold": 4.0,
                                "max_prediction_window": 64,
                                "input_redundancy": 8,
                                "max_future_input_ticks": 12
                            }
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC response for prediction critic.play");
        };
        assert!(
            pred_rpc.get("error").is_none(),
            "unexpected error: {pred_rpc}"
        );
        let pred_sc = &pred_rpc["result"]["structuredContent"];
        assert_eq!(pred_sc["passed"], true, "pred_rpc: {pred_rpc}");
        let net_stats = &pred_sc["seed_results"][0]["network_stats"];
        assert_eq!(net_stats["peer_count"], 4);
        assert_eq!(net_stats["endpoints_converged"], true);
        let pstats = &net_stats["prediction"];
        assert_eq!(pstats["client_count"], 4);
        assert_eq!(pstats["all_clients_converged"], true);
        assert_eq!(pstats["excessive_teleports"], 0);
        assert!(pstats["snapshots_sent"].as_u64().unwrap() > 0);
        assert!(pstats["delta_snapshots_sent"].as_u64().unwrap() > 0);

        // 2. Simultaneous `rollback` + `prediction` is rejected as an Argus invalid config error.
        let DispatchOutcome::Response(both_rpc) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 10,
                        "network_sim": {
                            "peer_count": 2,
                            "rollback": { "max_rollback_frames": 8 },
                            "prediction": { "snapshot_rate_hz": 20 }
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC error response for simultaneous rollback + prediction");
        };
        assert_eq!(both_rpc["result"]["isError"], true);
        assert_eq!(
            both_rpc["result"]["structuredContent"]["code"],
            "ERR_ARGUS_ERROR"
        );

        // 3. Unknown field inside `prediction` is rejected by strict serde schema.
        let DispatchOutcome::Response(unknown_pred) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "critic.play",
                    "arguments": {
                        "session_id": sid,
                        "scenario": { "kind": "timeline", "entries": [] },
                        "seeds": [42],
                        "max_ticks": 10,
                        "network_sim": {
                            "peer_count": 2,
                            "prediction": {
                                "bogus_field": 123
                            }
                        }
                    }
                }
            }),
        ) else {
            panic!("expected JSON-RPC error response for unknown prediction field");
        };
        assert_eq!(unknown_pred["result"]["isError"], true);
        assert_eq!(
            unknown_pred["result"]["structuredContent"]["code"],
            "ERR_INVALID_PARAMS"
        );
    }
}
