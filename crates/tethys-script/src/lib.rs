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

#![deny(missing_docs)]

use mlua as _;

pub mod error;
pub mod events;
pub mod schema;

pub use error::{
    DiagnosticSeverity, ScriptDiagnostic, ScriptError, ScriptFuelExhausted, ScriptResult,
};
pub use events::{AUDIO_CMD_EVENT_ID, AudioCmd, GuardBuffer, GuardEval, register_script_events};
pub use schema::{
    CANONICAL_F32_NAN_BITS, CANONICAL_F64_NAN_BITS, COMPONENT_SCHEMA_VERSION, ComponentCatalog,
    ComponentLayout, ComponentSchemaDef, ComponentSchemaFile, FieldLayout, FieldSchemaDef,
    FloatFieldOffset, FloatKind, PodFieldType,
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
