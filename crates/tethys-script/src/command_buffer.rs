//! Deferred [`CommandBuffer`], [`ScriptCommand`], and deterministic [`PrefabSpawner`]
//! execution for Luau gameplay systems.

use std::collections::{BTreeMap, BTreeSet};

use tethys_ecs::{ComponentId, EntityId, World};
use tethys_sim::{SimClock, SimError, UiTextSpec, UiTree};

use crate::error::{ScriptError, ScriptResult};
use crate::events::{AudioCmd, GuardBuffer, GuardEval};
use crate::schema::ComponentCatalog;

/// Deterministic component-name -> field-name -> JSON override map used by [`ScriptCommand::Spawn`]
/// and [`DefaultPrefabSpawner`].
pub type ComponentOverrideMap = BTreeMap<String, BTreeMap<String, serde_json::Value>>;

/// Deferred UI mutation command produced by a Luau system (`cmd:set_ui_visible`,
/// `cmd:set_ui_text`) and applied atomically onto [`UiTree`] only after transactional
/// pre-validation succeeds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UiScriptCommand {
    /// Set local visibility on a UI node by string ID.
    SetVisible {
        /// Target UI node identifier.
        node_id: String,
        /// Desired local visibility flag.
        visible: bool,
    },
    /// Update text content on a UI node by string ID while preserving existing text metrics.
    SetText {
        /// Target UI node identifier.
        node_id: String,
        /// Desired UTF-8 text content.
        text: String,
    },
}

/// Deferred command queued by a Luau system (`cmd:spawn`, `cmd:despawn`, `cmd:emit_audio`,
/// `cmd:guard`, `cmd:set_ui_visible`, `cmd:set_ui_text`) and flushed in strict FIFO order only
/// after the system succeeds.
#[derive(Clone, Debug, PartialEq)]
pub enum ScriptCommand {
    /// Spawn a registered prefab with optional per-component POD field overrides.
    Spawn {
        /// Registered prefab identifier.
        prefab: String,
        /// Per-component field value overrides applied on top of prefab defaults.
        overrides: ComponentOverrideMap,
    },
    /// Despawn an entity (idempotent if the entity is already dead).
    Despawn {
        /// Target generational [`EntityId`].
        entity: EntityId,
    },
    /// Emit a canonical 32-byte POD [`AudioCmd`] tagged with the current simulation tick (and
    /// bridge to [`tethys_sim::AudioCmd`] when registered on [`World`]).
    EmitAudio {
        /// Deterministic non-zero audio cue/event identifier (`1..=u32::MAX`).
        event_id: u32,
        /// World-space emission coordinates `[x, y, z]` in meters.
        pos: [f32; 3],
        /// Optional associated entity (defaults to [`EntityId::INVALID`]).
        entity: EntityId,
    },
    /// Record a deferred gameplay guard evaluation into [`GuardBuffer`].
    Guard(GuardEval),
    /// Set local visibility on a UI node by string ID.
    SetUiVisible {
        /// Target UI node identifier.
        node_id: String,
        /// Desired local visibility flag.
        visible: bool,
    },
    /// Update text content on a UI node by string ID while preserving existing text metrics.
    SetUiText {
        /// Target UI node identifier.
        node_id: String,
        /// Desired UTF-8 text content.
        text: String,
    },
}

/// Applies a single [`UiScriptCommand`] to `ui_tree` with zero-dirty, zero-allocation
/// short-circuiting when the target node already holds the requested value.
pub fn apply_ui_command(ui_tree: &mut UiTree, cmd: &UiScriptCommand) -> ScriptResult<()> {
    match cmd {
        UiScriptCommand::SetVisible { node_id, visible } => {
            let Some(node) = ui_tree.node_by_id(node_id) else {
                return Err(ScriptError::Sim(SimError::UnknownUiNodeId {
                    id: node_id.clone(),
                }));
            };
            if node.visible == *visible {
                return Ok(());
            }
            ui_tree.set_visible(node_id, *visible)?;
            Ok(())
        }
        UiScriptCommand::SetText { node_id, text } => {
            let Some(node) = ui_tree.node_by_id(node_id) else {
                return Err(ScriptError::Sim(SimError::UnknownUiNodeId {
                    id: node_id.clone(),
                }));
            };
            if node.text.as_ref().map(|t| t.content.as_str()) == Some(text.as_str()) {
                return Ok(());
            }
            let next_spec = match &node.text {
                Some(existing) => UiTextSpec {
                    content: text.clone(),
                    font_size: existing.font_size,
                    line_height_ratio: existing.line_height_ratio,
                    advance_ratio: existing.advance_ratio,
                    wrap: existing.wrap,
                },
                None => UiTextSpec::new(text.clone()),
            };
            ui_tree.set_text(node_id, Some(next_spec))?;
            Ok(())
        }
    }
}

/// Pre-validated and pre-encoded prefab spawn payload produced by [`PrefabSpawner::prepare_spawn`]
/// prior to transactional [`World`] commit.
#[derive(Clone, Debug, PartialEq)]
pub enum PreparedSpawn {
    /// Pre-encoded canonical `(ComponentId, row_bytes)` pairs ready for direct insertion into
    /// [`World`].
    EncodedRows(Vec<(ComponentId, Vec<u8>)>),
    /// Validated custom spawner invocation deferred to [`PrefabSpawner::spawn_prefab`].
    Custom {
        /// Validated prefab identifier.
        prefab: String,
        /// Validated per-component field value overrides.
        overrides: ComponentOverrideMap,
    },
}

/// Pluggable deterministic prefab spawner invoked when flushing [`ScriptCommand::Spawn`].
pub trait PrefabSpawner: Send {
    /// Pre-validates and optionally pre-encodes a `cmd:spawn` request before transactional commit
    /// so any unknown prefab or invalid override aborts the entire system without partial mutations.
    ///
    /// Custom spawners should override this method to validate prefab names and overrides ahead of
    /// [`Self::spawn_prefab`]. The default implementation validates that all override component
    /// names and fields exist in `catalog` and encode cleanly.
    fn prepare_spawn(
        &self,
        catalog: &ComponentCatalog,
        prefab: &str,
        overrides: &ComponentOverrideMap,
    ) -> ScriptResult<PreparedSpawn> {
        for (comp_name, fields) in overrides {
            let layout = catalog
                .by_name(comp_name)
                .ok_or_else(|| ScriptError::UnknownComponent(comp_name.clone()))?;
            if !fields.is_empty() {
                let mut scratch = layout.default_bytes.clone();
                catalog.encode_field_overrides(layout.id, &mut scratch, fields)?;
            }
        }
        Ok(PreparedSpawn::Custom {
            prefab: prefab.to_owned(),
            overrides: overrides.clone(),
        })
    }

    /// Spawns a new entity in `world` from `prefab` and optional `overrides`.
    fn spawn_prefab(
        &self,
        world: &mut World,
        catalog: &ComponentCatalog,
        prefab: &str,
        overrides: &ComponentOverrideMap,
    ) -> ScriptResult<EntityId>;
}

/// Schema-driven [`PrefabSpawner`] backed by an in-memory `BTreeMap` of prefab definitions.
///
/// Initializes each component from [`crate::schema::ComponentLayout::default_bytes`], layers
/// registered prefab field values, then layers call-site `overrides` via
/// [`ComponentCatalog::encode_field_overrides`] before spawning and inserting into [`World`].
#[derive(Clone, Debug, Default)]
pub struct DefaultPrefabSpawner {
    prefabs: BTreeMap<String, ComponentOverrideMap>,
}

impl DefaultPrefabSpawner {
    /// Creates an empty [`DefaultPrefabSpawner`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a named prefab definition mapping component names to field overrides.
    pub fn register_prefab(&mut self, name: impl Into<String>, components: ComponentOverrideMap) {
        self.prefabs.insert(name.into(), components);
    }

    /// Returns `true` if `name` is registered in this spawner.
    pub fn has_prefab(&self, name: &str) -> bool {
        self.prefabs.contains_key(name)
    }

    /// Returns the number of registered prefabs.
    pub fn len(&self) -> usize {
        self.prefabs.len()
    }

    /// Returns `true` if no prefabs are registered.
    pub fn is_empty(&self) -> bool {
        self.prefabs.is_empty()
    }

    /// Returns a read-only view of all registered prefab definitions.
    pub fn prefabs(&self) -> &BTreeMap<String, ComponentOverrideMap> {
        &self.prefabs
    }
}

impl PrefabSpawner for DefaultPrefabSpawner {
    fn prepare_spawn(
        &self,
        catalog: &ComponentCatalog,
        prefab: &str,
        overrides: &ComponentOverrideMap,
    ) -> ScriptResult<PreparedSpawn> {
        let base_components =
            self.prefabs
                .get(prefab)
                .ok_or_else(|| ScriptError::RuntimeError {
                    script: "<prefab_spawner>".to_owned(),
                    message: format!("unknown prefab '{prefab}'"),
                })?;

        let mut all_component_names: BTreeSet<&str> = BTreeSet::new();
        for name in base_components.keys() {
            all_component_names.insert(name.as_str());
        }
        for name in overrides.keys() {
            all_component_names.insert(name.as_str());
        }

        let mut prepared_rows: Vec<(ComponentId, Vec<u8>)> =
            Vec::with_capacity(all_component_names.len());
        for comp_name in all_component_names {
            let layout = catalog
                .by_name(comp_name)
                .ok_or_else(|| ScriptError::UnknownComponent(comp_name.to_owned()))?;
            let mut row_bytes = layout.default_bytes.clone();
            if let Some(prefab_fields) = base_components.get(comp_name) {
                if !prefab_fields.is_empty() {
                    catalog.encode_field_overrides(layout.id, &mut row_bytes, prefab_fields)?;
                }
            }
            if let Some(call_fields) = overrides.get(comp_name) {
                if !call_fields.is_empty() {
                    catalog.encode_field_overrides(layout.id, &mut row_bytes, call_fields)?;
                }
            }
            prepared_rows.push((layout.id, row_bytes));
        }

        Ok(PreparedSpawn::EncodedRows(prepared_rows))
    }

    fn spawn_prefab(
        &self,
        world: &mut World,
        catalog: &ComponentCatalog,
        prefab: &str,
        overrides: &ComponentOverrideMap,
    ) -> ScriptResult<EntityId> {
        let PreparedSpawn::EncodedRows(prepared_rows) =
            self.prepare_spawn(catalog, prefab, overrides)?
        else {
            unreachable!("DefaultPrefabSpawner::prepare_spawn always returns EncodedRows");
        };

        let entity = world.spawn();
        for (comp_id, row_bytes) in &prepared_rows {
            world.insert_raw(entity, *comp_id, row_bytes)?;
        }
        Ok(entity)
    }
}

/// Reusable FIFO buffer of [`ScriptCommand`] entries staged during system execution and flushed
/// atomically at system commit time.
#[derive(Clone, Debug, Default)]
pub struct CommandBuffer {
    commands: Vec<ScriptCommand>,
}

impl CommandBuffer {
    /// Creates an empty [`CommandBuffer`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an arbitrary [`ScriptCommand`] to the buffer.
    pub fn push(&mut self, command: ScriptCommand) {
        self.commands.push(command);
    }

    /// Queues a [`ScriptCommand::Spawn`] command.
    pub fn push_spawn(&mut self, prefab: impl Into<String>, overrides: ComponentOverrideMap) {
        self.commands.push(ScriptCommand::Spawn {
            prefab: prefab.into(),
            overrides,
        });
    }

    /// Queues a [`ScriptCommand::Despawn`] command.
    pub fn push_despawn(&mut self, entity: EntityId) {
        self.commands.push(ScriptCommand::Despawn { entity });
    }

    /// Queues a [`ScriptCommand::EmitAudio`] command.
    pub fn push_emit_audio(&mut self, event_id: u32, pos: [f32; 3], entity: EntityId) {
        self.commands.push(ScriptCommand::EmitAudio {
            event_id,
            pos,
            entity,
        });
    }

    /// Queues a [`ScriptCommand::Guard`] command.
    pub fn push_guard(&mut self, eval: GuardEval) {
        self.commands.push(ScriptCommand::Guard(eval));
    }

    /// Queues a [`ScriptCommand::SetUiVisible`] command.
    pub fn push_set_ui_visible(&mut self, node_id: impl Into<String>, visible: bool) {
        self.commands.push(ScriptCommand::SetUiVisible {
            node_id: node_id.into(),
            visible,
        });
    }

    /// Queues a [`ScriptCommand::SetUiText`] command.
    pub fn push_set_ui_text(&mut self, node_id: impl Into<String>, text: impl Into<String>) {
        self.commands.push(ScriptCommand::SetUiText {
            node_id: node_id.into(),
            text: text.into(),
        });
    }

    /// Clears all queued commands while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.commands.clear();
    }

    /// Returns the number of currently queued commands.
    #[inline]
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Returns `true` if no commands are currently queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Returns a slice of all queued commands in FIFO emission order.
    #[inline]
    pub fn commands(&self) -> &[ScriptCommand] {
        &self.commands
    }

    /// Pre-validates and prepares all queued [`ScriptCommand::Spawn`], [`ScriptCommand::EmitAudio`],
    /// and deferred UI commands (`SetUiVisible`, `SetUiText`) into `out` without mutating `world`
    /// or `ui_tree`.
    pub fn prepare_with_ui_into(
        &self,
        world: &World,
        catalog: &ComponentCatalog,
        spawner: &dyn PrefabSpawner,
        ui_tree: Option<&UiTree>,
        out: &mut Vec<PreparedSpawn>,
    ) -> ScriptResult<()> {
        out.clear();
        let sim_audio_registered = world.events::<tethys_sim::AudioCmd>().is_ok();
        for cmd in &self.commands {
            match cmd {
                ScriptCommand::Spawn { prefab, overrides } => {
                    let prepared = spawner.prepare_spawn(catalog, prefab, overrides)?;
                    if let PreparedSpawn::EncodedRows(ref rows) = prepared {
                        for (comp_id, row_bytes) in rows {
                            let desc = world.component_registry().get(*comp_id).ok_or(
                                tethys_ecs::EcsError::UnregisteredComponent { id: comp_id.0 },
                            )?;
                            if row_bytes.len() != desc.size {
                                return Err(ScriptError::Ecs(
                                    tethys_ecs::EcsError::ComponentLayoutMismatch {
                                        id: comp_id.0,
                                        expected_size: desc.size,
                                        expected_align: desc.align,
                                        actual_size: row_bytes.len(),
                                        actual_align: desc.align,
                                    },
                                ));
                            }
                        }
                    }
                    out.push(prepared);
                }
                ScriptCommand::EmitAudio { event_id, .. } => {
                    if sim_audio_registered {
                        let _ = tethys_sim::sound_handle_from_cue_id(*event_id)?;
                    }
                }
                ScriptCommand::SetUiVisible { node_id, .. }
                | ScriptCommand::SetUiText { node_id, .. } => {
                    let Some(tree) = ui_tree else {
                        return Err(ScriptError::Sim(SimError::UnknownUiNodeId {
                            id: node_id.clone(),
                        }));
                    };
                    if tree.index_of(node_id).is_none() {
                        return Err(ScriptError::Sim(SimError::UnknownUiNodeId {
                            id: node_id.clone(),
                        }));
                    }
                }
                ScriptCommand::Despawn { .. } | ScriptCommand::Guard(_) => {}
            }
        }
        Ok(())
    }

    /// Pre-validates and prepares all queued [`ScriptCommand::Spawn`] entries into `out` without
    /// mutating `world`.
    pub fn prepare_into(
        &self,
        world: &World,
        catalog: &ComponentCatalog,
        spawner: &dyn PrefabSpawner,
        out: &mut Vec<PreparedSpawn>,
    ) -> ScriptResult<()> {
        self.prepare_with_ui_into(world, catalog, spawner, None, out)
    }

    /// Pre-validates and prepares all queued [`ScriptCommand::Spawn`] entries without mutating
    /// `world`.
    pub fn prepare(
        &self,
        world: &World,
        catalog: &ComponentCatalog,
        spawner: &dyn PrefabSpawner,
    ) -> ScriptResult<Vec<PreparedSpawn>> {
        let mut out = Vec::new();
        self.prepare_into(world, catalog, spawner, &mut out)?;
        Ok(out)
    }

    /// Applies and drains all queued commands in strict FIFO order using pre-validated
    /// `prepared_spawns` produced by [`Self::prepare_with_ui_into`] (or [`Self::prepare_into`]),
    /// applying deferred UI mutations onto `ui_tree` with zero-dirty short-circuiting.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_prepared_with_ui(
        &mut self,
        world: &mut World,
        catalog: &ComponentCatalog,
        spawner: &dyn PrefabSpawner,
        prepared_spawns: &[PreparedSpawn],
        audio_out: &mut Vec<AudioCmd>,
        guard_out: &mut GuardBuffer,
        mut ui_tree: Option<&mut UiTree>,
    ) -> ScriptResult<()> {
        if self.commands.is_empty() {
            return Ok(());
        }

        let tick = world.resource::<SimClock>().ok().map_or(0, |c| c.tick());
        let audio_event_registered = world.events::<AudioCmd>().is_ok();
        let sim_audio_event_registered = world.events::<tethys_sim::AudioCmd>().is_ok();
        let mut spawn_idx = 0usize;
        let mut result = Ok(());

        for cmd in self.commands.drain(..) {
            if result.is_err() {
                continue;
            }
            result = match cmd {
                ScriptCommand::Spawn { .. } => {
                    let Some(prepared) = prepared_spawns.get(spawn_idx) else {
                        result = Err(ScriptError::RuntimeError {
                            script: "<command_buffer>".to_owned(),
                            message: "prepared_spawns count mismatch in apply_prepared".to_owned(),
                        });
                        continue;
                    };
                    spawn_idx += 1;
                    match prepared {
                        PreparedSpawn::EncodedRows(rows) => {
                            let entity = world.spawn();
                            let mut insert_res = Ok(());
                            for (comp_id, row_bytes) in rows {
                                if let Err(err) = world.insert_raw(entity, *comp_id, row_bytes) {
                                    insert_res = Err(ScriptError::Ecs(err));
                                    break;
                                }
                            }
                            insert_res
                        }
                        PreparedSpawn::Custom { prefab, overrides } => spawner
                            .spawn_prefab(world, catalog, prefab, overrides)
                            .map(|_| ()),
                    }
                }
                ScriptCommand::Despawn { entity } => {
                    if world.is_alive(entity) {
                        world.despawn(entity)?;
                    }
                    Ok(())
                }
                ScriptCommand::EmitAudio {
                    event_id,
                    pos,
                    entity,
                } => {
                    let audio_cmd = AudioCmd::new(tick, entity, event_id, pos);
                    audio_out.push(audio_cmd);
                    if audio_event_registered {
                        world.send_event(audio_cmd)?;
                    }
                    if sim_audio_event_registered {
                        let sound_handle = tethys_sim::sound_handle_from_cue_id(event_id)?;
                        let sim_cmd = tethys_sim::AudioCmd::spatial(
                            tick,
                            entity,
                            event_id,
                            sound_handle,
                            pos,
                            1.0,
                            1.0,
                        );
                        world.send_event(sim_cmd)?;
                    }
                    Ok(())
                }
                ScriptCommand::Guard(eval) => {
                    guard_out.record(eval);
                    Ok(())
                }
                ScriptCommand::SetUiVisible { node_id, visible } => match ui_tree.as_deref_mut() {
                    Some(tree) => {
                        apply_ui_command(tree, &UiScriptCommand::SetVisible { node_id, visible })
                    }
                    None => Err(ScriptError::Sim(SimError::UnknownUiNodeId { id: node_id })),
                },
                ScriptCommand::SetUiText { node_id, text } => match ui_tree.as_deref_mut() {
                    Some(tree) => {
                        apply_ui_command(tree, &UiScriptCommand::SetText { node_id, text })
                    }
                    None => Err(ScriptError::Sim(SimError::UnknownUiNodeId { id: node_id })),
                },
            };
        }

        result
    }

    /// Applies and drains all queued commands in strict FIFO order using pre-validated
    /// `prepared_spawns` produced by [`Self::prepare`] or [`Self::prepare_into`].
    pub fn apply_prepared(
        &mut self,
        world: &mut World,
        catalog: &ComponentCatalog,
        spawner: &dyn PrefabSpawner,
        prepared_spawns: &[PreparedSpawn],
        audio_out: &mut Vec<AudioCmd>,
        guard_out: &mut GuardBuffer,
    ) -> ScriptResult<()> {
        self.apply_prepared_with_ui(
            world,
            catalog,
            spawner,
            prepared_spawns,
            audio_out,
            guard_out,
            None,
        )
    }

    /// Pre-validates all spawns, then applies and drains all queued commands in strict FIFO order
    /// into `world`, `audio_out`, and `guard_out`, retaining internal `Vec` capacity.
    pub fn apply(
        &mut self,
        world: &mut World,
        catalog: &ComponentCatalog,
        spawner: &dyn PrefabSpawner,
        audio_out: &mut Vec<AudioCmd>,
        guard_out: &mut GuardBuffer,
    ) -> ScriptResult<()> {
        if self.commands.is_empty() {
            return Ok(());
        }
        let prepared = match self.prepare(world, catalog, spawner) {
            Ok(prepared) => prepared,
            Err(err) => {
                self.clear();
                return Err(err);
            }
        };
        self.apply_prepared(world, catalog, spawner, &prepared, audio_out, guard_out)
    }
}

/// Extracts the 1-based Luau caller source line from the VM call stack (`0` if unavailable).
pub(crate) fn caller_line(lua: &mlua::Lua) -> u32 {
    for level in 1..=4 {
        let Some(line_opt) = lua.inspect_stack(level, |d| d.current_line()) else {
            break;
        };
        if let Some(line) = line_opt {
            if line > 0 {
                return u32::try_from(line).unwrap_or(u32::MAX);
            }
        }
    }
    0
}

/// Converts a Lua `cmd:spawn` override table into a deterministic [`ComponentOverrideMap`].
pub(crate) fn lua_table_to_component_overrides(
    tbl: &mlua::Table,
) -> mlua::Result<ComponentOverrideMap> {
    let mut out = BTreeMap::new();
    tbl.for_each::<mlua::Value, mlua::Value>(|comp_key, comp_val| {
        let mlua::Value::String(comp_name_str) = comp_key else {
            return Err(mlua::Error::RuntimeError(format!(
                "cmd:spawn override component key must be a string, got {}",
                comp_key.type_name()
            )));
        };
        let comp_name = comp_name_str.to_str()?.to_owned();
        let mlua::Value::Table(fields_tbl) = comp_val else {
            return Err(mlua::Error::RuntimeError(format!(
                "cmd:spawn overrides for component '{comp_name}' must be a table, got {}",
                comp_val.type_name()
            )));
        };

        let mut field_map = BTreeMap::new();
        fields_tbl.for_each::<mlua::Value, mlua::Value>(|field_key, field_val| {
            let mlua::Value::String(field_name_str) = field_key else {
                return Err(mlua::Error::RuntimeError(format!(
                    "cmd:spawn field key in component '{comp_name}' must be a string, got {}",
                    field_key.type_name()
                )));
            };
            let field_name = field_name_str.to_str()?.to_owned();
            let json_val = lua_field_value_to_json(&comp_name, &field_name, field_val, 0)?;
            field_map.insert(field_name, json_val);
            Ok(())
        })?;

        out.insert(comp_name, field_map);
        Ok(())
    })?;
    Ok(out)
}

fn lua_field_value_to_json(
    comp: &str,
    field: &str,
    val: mlua::Value,
    depth: usize,
) -> mlua::Result<serde_json::Value> {
    if depth > 4 {
        return Err(mlua::Error::RuntimeError(format!(
            "cmd:spawn override for '{comp}.{field}' exceeds maximum table nesting depth"
        )));
    }
    match val {
        mlua::Value::Nil => Ok(serde_json::Value::Null),
        mlua::Value::Boolean(b) => Ok(serde_json::Value::Bool(b)),
        mlua::Value::Integer(i) => Ok(serde_json::Value::Number(serde_json::Number::from(i))),
        mlua::Value::Number(n) => lua_number_to_json(comp, field, n),
        mlua::Value::Vector(v) => Ok(serde_json::Value::Array(vec![
            lua_number_to_json(comp, field, f64::from(v.x()))?,
            lua_number_to_json(comp, field, f64::from(v.y()))?,
            lua_number_to_json(comp, field, f64::from(v.z()))?,
        ])),
        mlua::Value::Table(sub) => {
            let seq_len = sub.raw_len();
            let mut total_pairs = 0usize;
            sub.for_each::<mlua::Value, mlua::Value>(|_, _| {
                total_pairs += 1;
                Ok(())
            })?;

            if seq_len > 0 && seq_len == total_pairs {
                let mut arr = Vec::with_capacity(seq_len);
                for i in 1..=seq_len {
                    let elem: mlua::Value = sub.raw_get(i)?;
                    arr.push(lua_field_value_to_json(comp, field, elem, depth + 1)?);
                }
                return Ok(serde_json::Value::Array(arr));
            }

            let mut named: BTreeMap<String, mlua::Value> = BTreeMap::new();
            sub.for_each::<mlua::Value, mlua::Value>(|k, v| {
                let mlua::Value::String(ks) = k else {
                    return Err(mlua::Error::RuntimeError(format!(
                        "cmd:spawn override table for '{comp}.{field}' contains unsupported key type {}",
                        k.type_name()
                    )));
                };
                named.insert(ks.to_str()?.to_owned(), v);
                Ok(())
            })?;

            // Support `{ index = u32, generation = u32 }` entity override tables.
            if named.len() == 2 && named.contains_key("index") && named.contains_key("generation") {
                let idx = parse_lua_u32(&named["index"], "entity.index")?;
                let generation = parse_lua_u32(&named["generation"], "entity.generation")?;
                let mut map = serde_json::Map::with_capacity(2);
                map.insert("index".to_owned(), serde_json::Value::from(idx));
                map.insert("generation".to_owned(), serde_json::Value::from(generation));
                return Ok(serde_json::Value::Object(map));
            }

            // Support `{ x = ..., y = ... [, z = ... [, w = ...]] }` vector/quat tables.
            if (2..=4).contains(&named.len())
                && named.contains_key("x")
                && named.contains_key("y")
                && (named.len() < 3 || named.contains_key("z"))
                && (named.len() < 4 || named.contains_key("w"))
            {
                let mut coords = Vec::with_capacity(named.len());
                for axis in &["x", "y", "z", "w"][..named.len()] {
                    let v = named.remove(*axis).expect("checked axis key");
                    coords.push(lua_field_value_to_json(comp, field, v, depth + 1)?);
                }
                return Ok(serde_json::Value::Array(coords));
            }

            Err(mlua::Error::RuntimeError(format!(
                "cmd:spawn override table for '{comp}.{field}' must be a numeric array, {{x, y, ...}}, or {{index, generation}}"
            )))
        }
        other => Err(mlua::Error::RuntimeError(format!(
            "unsupported Lua value type '{}' in cmd:spawn override for '{comp}.{field}'",
            other.type_name()
        ))),
    }
}

fn lua_number_to_json(comp: &str, field: &str, raw: f64) -> mlua::Result<serde_json::Value> {
    if !raw.is_finite() {
        return Err(mlua::Error::RuntimeError(format!(
            "non-finite number in cmd:spawn override for '{comp}.{field}'"
        )));
    }
    let canonical = if raw == 0.0 { 0.0 } else { raw };
    // Preserve integer JSON representation for integral Lua numbers so `serde_json::Value::as_u64`
    // and `as_i64` succeed on integer POD schema fields while `as_f64` still succeeds on floats.
    if canonical.fract() == 0.0 {
        // 2^53 is the exact integer precision boundary for IEEE 754 `f64`.
        const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;
        if (0.0..=MAX_EXACT_F64_INT).contains(&canonical) {
            return Ok(serde_json::Value::Number(serde_json::Number::from(
                canonical as u64,
            )));
        }
        if (-MAX_EXACT_F64_INT..0.0).contains(&canonical) {
            return Ok(serde_json::Value::Number(serde_json::Number::from(
                canonical as i64,
            )));
        }
    }
    let num = serde_json::Number::from_f64(canonical).ok_or_else(|| {
        mlua::Error::RuntimeError(format!(
            "invalid number in cmd:spawn override for '{comp}.{field}'"
        ))
    })?;
    Ok(serde_json::Value::Number(num))
}

/// Converts a Lua metrics table into a deterministic `BTreeMap<String, f64>`.
pub(crate) fn lua_table_to_guard_metrics(tbl: &mlua::Table) -> mlua::Result<BTreeMap<String, f64>> {
    let mut metrics = BTreeMap::new();
    tbl.for_each::<mlua::Value, mlua::Value>(|k, v| {
        let mlua::Value::String(key_str) = k else {
            return Err(mlua::Error::RuntimeError(format!(
                "guard metrics key must be a string, got {}",
                k.type_name()
            )));
        };
        let num = match v {
            mlua::Value::Integer(i) => i as f64,
            mlua::Value::Number(n) => n,
            other => {
                return Err(mlua::Error::RuntimeError(format!(
                    "guard metric '{}' must be a number, got {}",
                    key_str.to_string_lossy(),
                    other.type_name()
                )));
            }
        };
        metrics.insert(key_str.to_str()?.to_owned(), num);
        Ok(())
    })?;
    Ok(metrics)
}

/// Strictly validates and converts a Luau integer/number value as a non-zero `u32` audio cue ID
/// (`1..=u32::MAX`). Rejects `0`, negative numbers, `NaN`, `inf`, fractional values, and values
/// above `u32::MAX`.
pub(crate) fn parse_lua_cue_id(val: &mlua::Value, label: &str) -> mlua::Result<u32> {
    match *val {
        mlua::Value::Integer(i) => {
            let id = u32::try_from(i).map_err(|_| {
                mlua::Error::RuntimeError(format!(
                    "{label} value {i} must be an integer in 1..={}",
                    u32::MAX
                ))
            })?;
            if id == 0 {
                return Err(mlua::Error::RuntimeError(format!(
                    "{label} value 0 is invalid; cue ID must be an integer in 1..={}",
                    u32::MAX
                )));
            }
            Ok(id)
        }
        mlua::Value::Number(n) => {
            if !n.is_finite() || n.fract() != 0.0 || !(1.0..=f64::from(u32::MAX)).contains(&n) {
                return Err(mlua::Error::RuntimeError(format!(
                    "{label} value {n} must be a finite integer in 1..={}",
                    u32::MAX
                )));
            }
            Ok(n as u32)
        }
        ref other => Err(mlua::Error::RuntimeError(format!(
            "{label} expected non-zero u32 cue ID number, got {}",
            other.type_name()
        ))),
    }
}

/// Validates and converts a Lua integer/number value strictly within `u32` bounds.
pub(crate) fn parse_lua_u32(val: &mlua::Value, label: &str) -> mlua::Result<u32> {
    match *val {
        mlua::Value::Integer(i) => u32::try_from(i).map_err(|_| {
            mlua::Error::RuntimeError(format!("{label} value {i} is out of u32 range"))
        }),
        mlua::Value::Number(n) => {
            if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > f64::from(u32::MAX) {
                return Err(mlua::Error::RuntimeError(format!(
                    "{label} value {n} must be an integer in 0..={}",
                    u32::MAX
                )));
            }
            Ok(n as u32)
        }
        ref other => Err(mlua::Error::RuntimeError(format!(
            "{label} expected u32 number, got {}",
            other.type_name()
        ))),
    }
}

fn parse_lua_f32(val: &mlua::Value, label: &str) -> mlua::Result<f32> {
    match *val {
        mlua::Value::Integer(i) => Ok(i as f32),
        mlua::Value::Number(n) => Ok(n as f32),
        ref other => Err(mlua::Error::RuntimeError(format!(
            "{label} expected number, got {}",
            other.type_name()
        ))),
    }
}

fn parse_entity_table(tbl: &mlua::Table, label: &str) -> mlua::Result<EntityId> {
    let idx_val: mlua::Value = tbl.raw_get("index")?;
    let gen_val: mlua::Value = tbl.raw_get("generation")?;
    let index = parse_lua_u32(&idx_val, &format!("{label}.index"))?;
    let generation = parse_lua_u32(&gen_val, &format!("{label}.generation"))?;
    Ok(EntityId { index, generation })
}

/// Parses `cmd:despawn(index, generation)` (or `cmd:despawn({ index = i, generation = g })`).
pub(crate) fn parse_despawn_args(args: &mlua::MultiValue) -> mlua::Result<EntityId> {
    // `args[0]` is `self` (`cmd` table).
    match args.len() {
        2 => {
            let mlua::Value::Table(ref tbl) = args[1] else {
                return Err(mlua::Error::RuntimeError(
                    "cmd:despawn expects (index: number, generation: number) or { index, generation }".to_owned(),
                ));
            };
            parse_entity_table(tbl, "cmd:despawn")
        }
        3 => {
            let index = parse_lua_u32(&args[1], "cmd:despawn index")?;
            let generation = parse_lua_u32(&args[2], "cmd:despawn generation")?;
            Ok(EntityId { index, generation })
        }
        n => Err(mlua::Error::RuntimeError(format!(
            "cmd:despawn expected 2 arguments (index, generation), got {}",
            n.saturating_sub(1)
        ))),
    }
}

/// Parses `cmd:emit_audio` supporting both `cmd:emit_audio(id, { x, y, z }, entity_idx?, entity_gen?)`
/// and `cmd:emit_audio(id, x, y, z, entity_idx?, entity_gen?)`.
pub(crate) fn parse_emit_audio_args(
    args: &mlua::MultiValue,
) -> mlua::Result<(u32, [f32; 3], EntityId)> {
    // `args[0]` is `self` (`cmd` table).
    if args.len() < 3 {
        return Err(mlua::Error::RuntimeError(
            "cmd:emit_audio requires at least (event_id, pos_or_x, ...)".to_owned(),
        ));
    }

    let event_id = parse_lua_cue_id(&args[1], "cmd:emit_audio event_id")?;

    match args[2] {
        mlua::Value::Table(ref pos_tbl) => {
            let pos = parse_pos3_table(pos_tbl)?;
            let entity = parse_optional_trailing_entity(args, 3)?;
            Ok((event_id, pos, entity))
        }
        mlua::Value::Vector(v) => {
            let pos = [v.x(), v.y(), v.z()];
            let entity = parse_optional_trailing_entity(args, 3)?;
            Ok((event_id, pos, entity))
        }
        mlua::Value::Integer(_) | mlua::Value::Number(_) => {
            if args.len() < 5 {
                return Err(mlua::Error::RuntimeError(
                    "cmd:emit_audio with scalar position requires (event_id, x, y, z [, entity_idx, entity_gen])".to_owned(),
                ));
            }
            let x = parse_lua_f32(&args[2], "cmd:emit_audio x")?;
            let y = parse_lua_f32(&args[3], "cmd:emit_audio y")?;
            let z = parse_lua_f32(&args[4], "cmd:emit_audio z")?;
            let entity = parse_optional_trailing_entity(args, 5)?;
            Ok((event_id, [x, y, z], entity))
        }
        ref other => Err(mlua::Error::RuntimeError(format!(
            "cmd:emit_audio position must be a {{x, y, z}} table, vector, or (x, y, z) numbers, got {}",
            other.type_name()
        ))),
    }
}

fn parse_pos3_table(tbl: &mlua::Table) -> mlua::Result<[f32; 3]> {
    if tbl.raw_len() == 3 {
        let x = parse_lua_f32(&tbl.raw_get(1)?, "pos[1]")?;
        let y = parse_lua_f32(&tbl.raw_get(2)?, "pos[2]")?;
        let z = parse_lua_f32(&tbl.raw_get(3)?, "pos[3]")?;
        return Ok([x, y, z]);
    }
    let xv: mlua::Value = tbl.raw_get("x")?;
    let yv: mlua::Value = tbl.raw_get("y")?;
    let zv: mlua::Value = tbl.raw_get("z")?;
    if !matches!(xv, mlua::Value::Nil)
        && !matches!(yv, mlua::Value::Nil)
        && !matches!(zv, mlua::Value::Nil)
    {
        return Ok([
            parse_lua_f32(&xv, "pos.x")?,
            parse_lua_f32(&yv, "pos.y")?,
            parse_lua_f32(&zv, "pos.z")?,
        ]);
    }
    Err(mlua::Error::RuntimeError(
        "cmd:emit_audio position table must be { x, y, z } or { x = ..., y = ..., z = ... }"
            .to_owned(),
    ))
}

fn parse_optional_trailing_entity(
    args: &mlua::MultiValue,
    start_idx: usize,
) -> mlua::Result<EntityId> {
    let remaining = args.len().saturating_sub(start_idx);
    match remaining {
        0 => Ok(EntityId::INVALID),
        1 => match args[start_idx] {
            mlua::Value::Nil => Ok(EntityId::INVALID),
            mlua::Value::Table(ref tbl) => parse_entity_table(tbl, "cmd:emit_audio entity"),
            _ => Err(mlua::Error::RuntimeError(
                "cmd:emit_audio entity requires both (entity_idx, entity_gen) or { index, generation }".to_owned(),
            )),
        },
        2 => {
            if matches!(args[start_idx], mlua::Value::Nil)
                && matches!(args[start_idx + 1], mlua::Value::Nil)
            {
                return Ok(EntityId::INVALID);
            }
            let index = parse_lua_u32(&args[start_idx], "cmd:emit_audio entity_idx")?;
            let generation = parse_lua_u32(&args[start_idx + 1], "cmd:emit_audio entity_gen")?;
            Ok(EntityId { index, generation })
        }
        _ => Err(mlua::Error::RuntimeError(
            "too many arguments passed to cmd:emit_audio".to_owned(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::register_script_events;
    use crate::schema::{CANONICAL_F32_NAN_BITS, ComponentSchemaFile};
    use tethys_sim::{SimClock, Transform3D, WorldProfileConfig, register_sim_defaults};

    fn build_test_world() -> (World, ComponentCatalog) {
        let mut world = World::with_seed(99);
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        register_script_events(&mut world).unwrap();
        let schema_json = r#"{
            "schema_version": 1,
            "components": {
                "Projectile": {
                    "fields": [
                        { "name": "damage", "type": "i32", "default": 10 },
                        { "name": "speed", "type": "f32", "default": 20.0 },
                        { "name": "homing", "type": "bool", "default": false },
                        { "name": "owner", "type": "entity" }
                    ]
                }
            }
        }"#;
        let schema = ComponentSchemaFile::from_json_str(schema_json).unwrap();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();
        (world, catalog)
    }

    #[test]
    fn command_buffer_applies_spawn_despawn_audio_and_guard_in_fifo_order() {
        let (mut world, catalog) = build_test_world();
        let proj_id = catalog.by_name("Projectile").unwrap().id;

        let owner = world.spawn();
        let victim = world.spawn();

        let mut spawner = DefaultPrefabSpawner::new();
        let mut prefab_comps: ComponentOverrideMap = BTreeMap::new();
        prefab_comps.insert(
            "Transform3D".to_owned(),
            BTreeMap::from([("pos".to_owned(), serde_json::json!([1.0, 2.0, 3.0]))]),
        );
        prefab_comps.insert(
            "Projectile".to_owned(),
            BTreeMap::from([
                ("damage".to_owned(), serde_json::json!(25)),
                ("speed".to_owned(), serde_json::json!(40.0)),
            ]),
        );
        spawner.register_prefab("Bolt", prefab_comps);
        assert!(spawner.has_prefab("Bolt"));
        assert_eq!(spawner.len(), 1);

        let mut cmd_buf = CommandBuffer::new();

        // 1. Spawn "Bolt" overriding `damage`, `homing`, `owner`, and `Transform3D.pos`.
        let call_overrides: ComponentOverrideMap = BTreeMap::from([
            (
                "Transform3D".to_owned(),
                BTreeMap::from([("pos".to_owned(), serde_json::json!([4.0, 5.0, 6.0]))]),
            ),
            (
                "Projectile".to_owned(),
                BTreeMap::from([
                    ("damage".to_owned(), serde_json::json!(55)),
                    ("homing".to_owned(), serde_json::json!(true)),
                    (
                        "owner".to_owned(),
                        serde_json::json!({
                            "index": owner.index,
                            "generation": owner.generation,
                        }),
                    ),
                ]),
            ),
        ]);
        cmd_buf.push_spawn("Bolt", call_overrides);

        // 2. Despawn `victim` twice (second despawn must be idempotent on already-dead entity).
        cmd_buf.push_despawn(victim);
        cmd_buf.push_despawn(victim);

        // 3. Emit audio with `-0.0` and payload `NaN` to verify canonicalization + ECS event send.
        cmd_buf.push_emit_audio(7, [-0.0, 12.5, f32::from_bits(0x7fa0_1111)], owner);

        // 4. Record deferred guard.
        cmd_buf.push_guard(GuardEval::new(
            0,
            "shoot.luau",
            18,
            "ammo_positive",
            true,
            BTreeMap::from([("ammo".to_owned(), -0.0)]),
        ));

        assert_eq!(cmd_buf.len(), 5);
        let mut audio_out = Vec::new();
        let mut guard_out = GuardBuffer::new(true);

        cmd_buf
            .apply(
                &mut world,
                &catalog,
                &spawner,
                &mut audio_out,
                &mut guard_out,
            )
            .unwrap();
        assert!(cmd_buf.is_empty());
        assert!(!world.is_alive(victim));

        // Verify spawned entity recycled or allocated cleanly with merged prefab + override values.
        let alive: Vec<EntityId> = world.iter_entities().collect();
        assert_eq!(alive.len(), 2);
        let spawned = alive.into_iter().find(|&e| e != owner).unwrap();
        let tf = world.get::<Transform3D>(spawned).unwrap().unwrap();
        assert_eq!(tf.pos, [4.0, 5.0, 6.0]);

        let proj_bytes = world.get_raw(spawned, proj_id).unwrap().unwrap();
        let proj_layout = catalog.by_id(proj_id).unwrap();
        let dmg_off = proj_layout.field("damage").unwrap().offset;
        let spd_off = proj_layout.field("speed").unwrap().offset;
        let hom_off = proj_layout.field("homing").unwrap().offset;
        let own_off = proj_layout.field("owner").unwrap().offset;
        assert_eq!(
            i32::from_le_bytes(proj_bytes[dmg_off..dmg_off + 4].try_into().unwrap()),
            55
        );
        assert_eq!(
            f32::from_le_bytes(proj_bytes[spd_off..spd_off + 4].try_into().unwrap()),
            40.0
        );
        assert_eq!(proj_bytes[hom_off], 1);
        assert_eq!(
            u32::from_le_bytes(proj_bytes[own_off..own_off + 4].try_into().unwrap()),
            owner.index
        );
        assert_eq!(
            u32::from_le_bytes(proj_bytes[own_off + 4..own_off + 8].try_into().unwrap()),
            owner.generation
        );

        // Verify AudioCmd canonicalization & World event queue delivery.
        assert_eq!(audio_out.len(), 1);
        assert_eq!(audio_out[0].event_id, 7);
        assert_eq!(audio_out[0].entity, owner);
        assert_eq!(audio_out[0].pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(audio_out[0].pos[1], 12.5);
        assert_eq!(audio_out[0].pos[2].to_bits(), CANONICAL_F32_NAN_BITS);

        let world_audio: Vec<AudioCmd> = world
            .events::<AudioCmd>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert_eq!(world_audio.len(), audio_out.len());
        assert_eq!(
            bytemuck::bytes_of(&world_audio[0]),
            bytemuck::bytes_of(&audio_out[0])
        );

        // Verify GuardBuffer entry.
        assert_eq!(guard_out.entries().len(), 1);
        assert_eq!(guard_out.entries()[0].guard, "ammo_positive");
        assert_eq!(
            guard_out.entries()[0].metrics["ammo"].to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn failed_prefab_spawn_does_not_leak_orphan_entity() {
        let (mut world, catalog) = build_test_world();
        let spawner = DefaultPrefabSpawner::new();
        let count_before = world.entity_count();
        let hash_before = world.state_hash();

        let err = spawner
            .spawn_prefab(&mut world, &catalog, "MissingPrefab", &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(err, ScriptError::RuntimeError { .. }));
        assert_eq!(world.entity_count(), count_before);
        assert_eq!(world.state_hash(), hash_before);
    }
}
