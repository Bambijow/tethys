//! All 12 M1 Model Context Protocol (MCP) tools, JSON Schema `inputSchema` definitions,
//! and purely in-memory RAM tool execution handlers for Tethys and Open-Argus.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tethys_argus::{
    Aabb3, CheckOptions, DEFAULT_RESTING_CONTACT_SLOP_M, DEFAULT_THIN_WALL_THRESHOLD_M,
    FlightRecorderConfig, PlayBudgets, PlayInvariant, PlayLimits, PlayRequest, PlayScenario,
    ReplayFile, critic_check, critic_play, diagnose_failure, diff_entity, quantize_1e3,
    trace_input,
};
use tethys_core::math::{Mat4, Quat, Vec3, canonicalize_zero_f32};
use tethys_scene::{
    PATCH_SCHEMA_VERSION, ResolvedEntity, SceneError, SceneErrorCode, ScenePatch, SchemaKind,
    resolve_entity,
};
use tethys_script::ScriptPhase;

use crate::error::{McpError, McpResult};
use crate::measure_wall_time_ms;
use crate::session::{SessionPool, SimSession, SimSessionId, TransportSessionId};

/// Default row limit for `scene.query` (`100`).
pub const DEFAULT_SCENE_QUERY_LIMIT: usize = 100;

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

/// Returns `true` if `name` is one of the 12 registered M1 MCP tools.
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
    )
}

/// Returns all 12 M1 MCP tool definitions in deterministic catalog order.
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
            description: "Run a bounded, parallel multi-seed headless simulation playtest with programmable invariants, resource budgets, and FlightRecorder retention.".to_owned(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["session_id", "scenario", "max_ticks"],
                "properties": {
                    "session_id": { "type": "string" },
                    "scene": { "type": "string" },
                    "scenario": { "type": "object" },
                    "seeds": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 }
                    },
                    "invariants": {
                        "type": "array",
                        "items": { "type": "object" }
                    },
                    "budgets": { "type": "object" },
                    "max_ticks": { "type": "integer", "minimum": 0 },
                    "recorder_config": { "type": "object" },
                    "limits": { "type": "object" }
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
    ]
}

/// Invokes a named MCP tool against `pool` under optional `transport_id` lease ownership.
pub fn call_tool(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    name: &str,
    arguments: Value,
) -> McpResult<Value> {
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
        "project.info" => handle_project_info(pool, args_obj),
        "session.fork" => handle_session_fork(pool, transport_id, args_obj),
        "session.close" => handle_session_close(pool, transport_id, args_obj),
        "scene.query" => handle_scene_query(pool, transport_id, args_obj),
        "scene.inspect" => handle_scene_inspect(pool, transport_id, args_obj),
        "scene.patch" => handle_scene_patch(pool, transport_id, args_obj),
        "script.put" => handle_script_put(pool, transport_id, args_obj),
        "critic.check" => handle_critic_check(pool, transport_id, args_obj),
        "critic.play" => handle_critic_play(pool, transport_id, args_obj),
        "argus.diff_entity" => handle_argus_diff_entity(pool, transport_id, args_obj),
        "argus.trace_input" => handle_argus_trace_input(pool, transport_id, args_obj),
        "argus.diagnose_failure" => handle_argus_diagnose_failure(pool, transport_id, args_obj),
        _ => Err(McpError::UnknownTool {
            tool: name.to_owned(),
        }),
    }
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

    pool.with_session(&sim_id, transport_id, |session, _cancel| {
        let (report, elapsed_ms) =
            measure_wall_time_ms(|| critic_check(&session.workspace, &session.scripts, &options));

        Ok(json!({
            "ok": report.ok,
            "elapsed_ms": quantize_1e3(elapsed_ms),
            "checked_scenes": report.checked_scenes,
            "checked_scripts": report.checked_scripts,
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
        PlayScenario::Timeline { .. } => {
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

    pool.with_session(&sim_id, transport_id, |session, cancel_flag| {
        let scene_hint = resolve_play_scene_hint(session, &args);
        let shared_static = match scene_hint.as_deref() {
            Some(target) if session.workspace.lookup_scene(target).is_some() => {
                Some(session.get_or_build_static_colliders(target)?)
            }
            _ => None,
        };

        let effective_request_scene = match (&args.scene, &args.scenario) {
            (Some(s), _) => Some(s.clone()),
            (None, PlayScenario::Timeline { .. }) if !session.scene.is_empty() => {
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
        };

        let (outcome_res, elapsed_ms) = measure_wall_time_ms(|| {
            critic_play(
                &session.workspace,
                &session.scripts,
                &play_request,
                shared_static,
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

        let report = outcome.report;
        let run_id = session.insert_run(outcome.recorded_run);

        Ok(json!({
            "run_id": run_id,
            "passed": report.passed,
            "elapsed_ms": quantize_1e3(elapsed_ms),
            "ticks_per_sec": quantize_1e3(ticks_per_sec),
            "retained_seed": report.retained_seed,
            "seeds_run": report.seeds_run,
            "total_ticks": report.total_ticks,
            "seed_results": report.seed_results,
            "failed_assertions": report.failed_assertions,
        }))
    })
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
