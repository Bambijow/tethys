//! Model Context Protocol (MCP) server and tool dispatch layer for Tethys and Open-Argus.
//!
//! This crate exposes deterministic scene authoring, simulation playback, causal flight-recorder
//! inspection, invariant checking, and failure diagnosis tools over JSON-RPC.

#![deny(missing_docs)]

use {
    serde as _, serde_json as _, tethys_argus as _, tethys_core as _, tethys_ecs as _,
    tethys_scene as _, tethys_script as _, tethys_sim as _, thiserror as _,
};

/// Canonical crate version string reported by the Tethys MCP server handshake.
pub const TETHYS_MCP_VERSION: &str = env!("CARGO_PKG_VERSION");
