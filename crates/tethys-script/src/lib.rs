//! Deterministic Luau scripting runtime, POD component schema catalog, and script events
//! for the Tethys Simulation Plane.
//!
//! `tethys-script` provides:
//! - Structured script errors, static-analysis diagnostics, and fuel-exhaustion payloads
//!   ([`ScriptError`], [`ScriptResult`], [`ScriptDiagnostic`], [`DiagnosticSeverity`],
//!   [`ScriptFuelExhausted`]).
//! - Dynamic `schemas/components.json` POD schema loading, C-style layout validation, and
//!   [`ComponentCatalog`] float/padding canonicalization for native and gameplay components.
//! - Canonical POD script events ([`AudioCmd`], [`AUDIO_CMD_EVENT_ID`], [`register_script_events`])
//!   and deterministic guard telemetry ([`GuardEval`], [`GuardBuffer`]).
//! - Fast, pure-Rust `--!strict` Luau static validation, hardened stateless purity analysis, and
//!   optional `luau-analyze` integration ([`validate_script`], [`ValidatorConfig`],
//!   [`LuauAnalyzeMode`], [`ValidatedScript`], [`generate_tethys_definitions`]).
//! - Hardened sandboxed Luau VM with uncatchable `pcall`/`xpcall` fuel metering ([`ScriptVm`],
//!   [`ScriptVmConfig`], [`FuelState`], [`DEFAULT_FUEL_BUDGET`],
//!   [`DEFAULT_FUEL_COST_PER_INTERRUPT`], [`DEFAULT_MEMORY_LIMIT_BYTES`],
//!   [`freeze_table_recursive`]).
//! - Zero-GC cached Luau `buffer` batch query and collision views ([`BatchBufferCache`],
//!   [`StagedBatchWrite`], [`StagedCommitQueue`], [`ENTITY_BATCH_STRIDE`],
//!   [`COLLISION_EVENT_STRIDE`]).
//! - Deferred [`CommandBuffer`] and [`PrefabSpawner`] / [`DefaultPrefabSpawner`] execution
//!   ([`ScriptCommand`], [`PreparedSpawn`], [`ComponentOverrideMap`]).
//! - Transactional [`ScriptRuntime`], atomic `<= 5 ms` bytecode hot-reload, and
//!   [`tethys_sim::SimWorld`] / [`ScriptPhaseSystem`] integration ([`ScriptPhase`]).

#![deny(missing_docs)]

pub mod batch;
pub mod command_buffer;
pub mod error;
pub mod events;
pub mod runtime;
pub mod schema;
pub mod validator;
pub mod vm;

pub use batch::{
    ANIM_EVENT_STRIDE, BatchBufferCache, COLLISION_EVENT_STRIDE, ENTITY_BATCH_STRIDE,
    StagedBatchWrite, StagedCommitQueue,
};
pub use command_buffer::{
    CommandBuffer, ComponentOverrideMap, DefaultPrefabSpawner, PrefabSpawner, PreparedSpawn,
    ScriptCommand, UiScriptCommand, apply_ui_command,
};
pub use error::{
    DiagnosticSeverity, ScriptDiagnostic, ScriptError, ScriptFuelExhausted, ScriptResult,
};
pub use events::{AUDIO_CMD_EVENT_ID, AudioCmd, GuardBuffer, GuardEval, register_script_events};
pub use runtime::{ScriptPhase, ScriptPhaseSystem, ScriptRuntime, ScriptUiSnapshot};
pub use schema::{
    CANONICAL_F32_NAN_BITS, CANONICAL_F64_NAN_BITS, COMPONENT_SCHEMA_VERSION, ComponentCatalog,
    ComponentLayout, ComponentSchemaDef, ComponentSchemaFile, FieldLayout, FieldSchemaDef,
    FloatFieldOffset, FloatKind, PodFieldType,
};
pub use tethys_sim::ui::ScriptInputState;
pub use validator::{
    LuauAnalyzeMode, ValidatedScript, ValidatorConfig, generate_tethys_definitions, validate_script,
};
pub use vm::{
    BASE_NAV_CALL_FUEL, DEFAULT_FUEL_BUDGET, DEFAULT_FUEL_COST_PER_INTERRUPT,
    DEFAULT_MEMORY_LIMIT_BYTES, FUEL_PER_EXPANDED_NODE, FuelState, ScriptVm, ScriptVmConfig,
    freeze_table_recursive,
};

#[cfg(test)]
mod tests {
    #[test]
    fn mlua_luau_vm_executes_deterministic_expression() {
        let lua = mlua::Lua::new();
        let value: i64 = lua.load("return 6 * 7").eval().unwrap();
        assert_eq!(value, 42);
    }
}
