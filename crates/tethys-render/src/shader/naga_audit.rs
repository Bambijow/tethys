//! Dual `naga 25.0.1` (`Capabilities::empty()`) SPIR-V + WGSL validation, authoritative
//! lowered-IR portability audit, and Khronos Slang `-reflection-json` parsing/reconciliation.
//!
//! Only compiled when the dev/build `slang-compiler` feature is enabled.

use std::collections::{BTreeMap, BTreeSet};

use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::shader::model::{
    ERR_SHADER_BINDING_INCOMPATIBLE, ERR_SLANG_COMPILE, ERR_SLANG_NON_PORTABLE_WEBGPU,
    ERR_SLANG_UNSUPPORTED_PROFILE, FORWARD_MESH_MAX_VERTEX_LOCATION, ReflectedBinding,
    ReflectedBindingKind, ReflectedEntryPoint, ReflectedVertexInput, ShaderDiagnostic,
    ShaderDiagnosticSeverity, ShaderPipelineProfile, ShaderReflection, ShaderStageKind,
    WEBGPU_CORE_MAX_BIND_GROUPS, validate_reflection_against_pipeline,
};

/// Result of parsing, auditing, and validating a lowered `naga::Module`.
#[derive(Clone, Debug)]
pub struct NagaAuditReport {
    /// Authoritative reflection extracted from the lowered `naga::Module`.
    pub reflection: ShaderReflection,
    /// Structured portability, binding, and validation diagnostics (empty when valid).
    pub diagnostics: Vec<ShaderDiagnostic>,
}

/// Parses WGSL via `naga::front::wgsl::parse_str`, audits lowered IR against WebGPU Core +
/// `SharedPipelineLayouts`, and validates with `naga::valid::Capabilities::empty()`.
pub fn parse_and_audit_wgsl(
    path: &str,
    wgsl: &str,
    profile: ShaderPipelineProfile,
) -> Result<NagaAuditReport, Vec<ShaderDiagnostic>> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|err| {
        let loc = err.location(wgsl);
        vec![ShaderDiagnostic::error(
            ERR_SLANG_COMPILE,
            path,
            loc.map(|l| l.line_number),
            format!("naga WGSL parse failed: {}", err.emit_to_string(wgsl)),
            Some("Verify the generated WGSL conforms to WebGPU Core WGSL syntax.".to_owned()),
        )]
    })?;
    Ok(audit_and_validate_naga_module(path, &module, profile))
}

/// Parses SPIR-V words via `naga::front::spv::parse_u8_slice`, audits lowered IR against WebGPU
/// Core + `SharedPipelineLayouts`, and validates with `naga::valid::Capabilities::empty()`.
pub fn parse_and_audit_spirv(
    path: &str,
    spirv_words: &[u32],
    profile: ShaderPipelineProfile,
) -> Result<NagaAuditReport, Vec<ShaderDiagnostic>> {
    let spirv_bytes: &[u8] = bytemuck::cast_slice(spirv_words);
    let module =
        naga::front::spv::parse_u8_slice(spirv_bytes, &naga::front::spv::Options::default())
            .map_err(|err| {
                vec![ShaderDiagnostic::error(
                    ERR_SLANG_COMPILE,
                    path,
                    None,
                    format!("naga SPIR-V parse failed: {err}"),
                    Some(
                        "Verify the compiled SPIR-V targets WebGPU-compatible Vulkan SPIR-V."
                            .to_owned(),
                    ),
                )]
            })?;
    Ok(audit_and_validate_naga_module(path, &module, profile))
}

/// Audits a lowered `naga::Module` for WebGPU Core portability, `SharedPipelineLayouts` binding
/// compatibility, and strict `naga::valid::Validator` (`Capabilities::empty()`) soundness.
pub fn audit_and_validate_naga_module(
    path: &str,
    module: &naga::Module,
    profile: ShaderPipelineProfile,
) -> NagaAuditReport {
    let (reflection, mut diagnostics) = audit_naga_module(path, module, profile);

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    if let Err(err) = validator.validate(module) {
        // Only add a generic validation diagnostic if the specific lowered-IR audit did not
        // already emit a targeted error for this failure, OR always emit if `diagnostics` has no
        // errors so no validation failure can ever pass silently.
        let has_prior_error = diagnostics
            .iter()
            .any(|d| d.severity == ShaderDiagnosticSeverity::Error);
        let msg = err.emit_to_string("");
        let is_capability_error =
            msg.contains("capability") || msg.contains("Capability") || msg.contains("unsupported");
        if !has_prior_error || !is_capability_error {
            let code = if is_capability_error {
                ERR_SLANG_NON_PORTABLE_WEBGPU
            } else {
                ERR_SLANG_COMPILE
            };
            diagnostics.push(ShaderDiagnostic::error(
                code,
                path,
                None,
                format!("naga Capabilities::empty() validation failed: {msg}"),
                Some(
                    "Ensure the shader uses only WebGPU Core features with zero optional extensions."
                        .to_owned(),
                ),
            ));
        }
    }

    NagaAuditReport {
        reflection,
        diagnostics,
    }
}

/// Walks a lowered `naga::Module` directly (ground-truth IR audit catching macro-obfuscated
/// non-portable constructs) and extracts a deterministic [`ShaderReflection`].
pub fn audit_naga_module(
    path: &str,
    module: &naga::Module,
    profile: ShaderPipelineProfile,
) -> (ShaderReflection, Vec<ShaderDiagnostic>) {
    let mut diagnostics = Vec::new();
    let mut reflection = ShaderReflection::default();

    // 1. Audit all declared IR types (catches f64, 64-bit atomics, BindingArray, RayQuery, AS).
    for (_ty_handle, ty) in module.types.iter() {
        let ty_name = ty.name.as_deref().unwrap_or("<anonymous>");
        match &ty.inner {
            naga::TypeInner::Scalar(scalar)
            | naga::TypeInner::Vector { scalar, .. }
            | naga::TypeInner::Matrix { scalar, .. }
            | naga::TypeInner::ValuePointer { scalar, .. } => {
                if scalar.kind == naga::ScalarKind::Float && scalar.width > 4 {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SLANG_NON_PORTABLE_WEBGPU,
                        path,
                        None,
                        format!(
                            "lowered IR type '{ty_name}' uses 64-bit floating point (`f64`), forbidden in WebGPU Core"
                        ),
                        Some("Replace `double`/`float64_t`/`f64` with 32-bit `float`/`f32`.".to_owned()),
                    ));
                }
            }
            naga::TypeInner::Atomic(scalar) => {
                if scalar.width > 4 {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SLANG_NON_PORTABLE_WEBGPU,
                        path,
                        None,
                        format!(
                            "lowered IR type '{ty_name}' uses {}-bit atomic scalar, forbidden in WebGPU Core",
                            u32::from(scalar.width) * 8
                        ),
                        Some("Use 32-bit `atomic<u32>` / `atomic<i32>` only.".to_owned()),
                    ));
                }
            }
            naga::TypeInner::BindingArray { .. } => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    None,
                    format!(
                        "lowered IR type '{ty_name}' uses a descriptor `BindingArray`, forbidden in WebGPU Core"
                    ),
                    Some("Bind fixed SharedPipelineLayouts slots instead of descriptor arrays.".to_owned()),
                ));
            }
            naga::TypeInner::AccelerationStructure { .. } | naga::TypeInner::RayQuery { .. } => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_UNSUPPORTED_PROFILE,
                    path,
                    None,
                    format!(
                        "lowered IR type '{ty_name}' uses Slang-RT ray-tracing IR, unsupported in Slang-Core"
                    ),
                    Some("Remove ray-tracing types and queries for portable WebGPU Core.".to_owned()),
                ));
            }
            _ => {}
        }
    }

    // 2. Audit helper functions for subgroup / ray-query statements.
    for (_fn_handle, func) in module.functions.iter() {
        let fn_name = func.name.as_deref().unwrap_or("<fn>");
        audit_block_statements(path, fn_name, &func.body, &mut diagnostics);
    }

    // 3. Collect entry points, audit stages / vertex inputs / subgroup builtins / statements,
    //    and compute per-global stage visibility.
    let mut global_visibility: BTreeMap<
        naga::Handle<naga::GlobalVariable>,
        BTreeSet<ShaderStageKind>,
    > = BTreeMap::new();

    for ep in &module.entry_points {
        audit_block_statements(path, &ep.name, &ep.function.body, &mut diagnostics);
        audit_function_builtins(path, &ep.name, module, &ep.function, &mut diagnostics);

        let stage_kind = match ep.stage {
            naga::ShaderStage::Vertex => Some(ShaderStageKind::Vertex),
            naga::ShaderStage::Fragment => Some(ShaderStageKind::Fragment),
            naga::ShaderStage::Compute => Some(ShaderStageKind::Compute),
            naga::ShaderStage::Task | naga::ShaderStage::Mesh => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    None,
                    format!(
                        "entry point '{}' uses non-WebGPU shader stage {:?}",
                        ep.name, ep.stage
                    ),
                    Some("Use only Vertex, Fragment, or Compute stages.".to_owned()),
                ));
                None
            }
        };

        if let Some(stage) = stage_kind {
            let workgroup_size = (stage == ShaderStageKind::Compute).then_some(ep.workgroup_size);
            reflection.entry_points.push(ReflectedEntryPoint {
                name: ep.name.clone(),
                stage,
                workgroup_size,
            });

            if stage == ShaderStageKind::Vertex {
                collect_vertex_inputs(
                    path,
                    module,
                    &ep.function,
                    profile,
                    &mut reflection,
                    &mut diagnostics,
                );
            }

            let used_globals = collect_reachable_globals(module, &ep.function);
            for gv_handle in used_globals {
                global_visibility
                    .entry(gv_handle)
                    .or_default()
                    .insert(stage);
            }
        }
    }

    // 4. Audit global variables (PushConstant, @group/@binding reflection).
    for (gv_handle, gv) in module.global_variables.iter() {
        let gv_name = gv
            .name
            .clone()
            .unwrap_or_else(|| format!("global_{}", gv_handle.index()));

        if gv.space == naga::AddressSpace::PushConstant {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SLANG_NON_PORTABLE_WEBGPU,
                path,
                None,
                format!(
                    "global '{gv_name}' uses `AddressSpace::PushConstant`, forbidden in WebGPU Core"
                ),
                Some("Pass per-frame/per-draw data through uniform buffers instead of push constants.".to_owned()),
            ));
            continue;
        }

        let Some(res_binding) = gv.binding else {
            continue;
        };

        if res_binding.group >= WEBGPU_CORE_MAX_BIND_GROUPS {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SHADER_BINDING_INCOMPATIBLE,
                path,
                None,
                format!(
                    "global '{gv_name}' uses @group({}) >= {WEBGPU_CORE_MAX_BIND_GROUPS} (exceeds WebGPU Core limit)",
                    res_binding.group
                ),
                Some("Use bind groups 0..=3 only.".to_owned()),
            ));
        }

        let ty = &module.types[gv.ty];
        let kind = match classify_naga_binding(gv.space, &ty.inner) {
            Some(k) => k,
            None => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    format!(
                        "global '{gv_name}' at @group({}) @binding({}) has unsupported resource type {:?}",
                        res_binding.group, res_binding.binding, ty.inner
                    ),
                    Some(
                        "Use WebGPU Core Uniform, Storage, Texture2D, TextureDepth2DArray, or Sampler bindings."
                            .to_owned(),
                    ),
                ));
                continue;
            }
        };

        let min_binding_size = match kind {
            ReflectedBindingKind::UniformBuffer => Some(u64::from(ty.inner.size(module.to_ctx()))),
            ReflectedBindingKind::StorageBufferReadOnly
            | ReflectedBindingKind::StorageBufferReadWrite => {
                let sz = ty.inner.size(module.to_ctx());
                (sz > 0).then_some(u64::from(sz))
            }
            _ => None,
        };

        let visibility = global_visibility
            .get(&gv_handle)
            .map(|stages| stages.iter().copied().collect())
            .unwrap_or_default();

        reflection.bindings.push(ReflectedBinding {
            group: res_binding.group,
            binding: res_binding.binding,
            name: gv_name,
            kind,
            min_binding_size,
            visibility,
        });
    }

    reflection.canonicalize();

    // 5. Enforce SharedPipelineLayouts & profile binding/stage/workgroup compatibility.
    let layout_diags = validate_reflection_against_pipeline(path, &reflection, profile, None);
    for diag in layout_diags {
        if !diagnostics.contains(&diag) {
            diagnostics.push(diag);
        }
    }

    (reflection, diagnostics)
}

fn classify_naga_binding(
    space: naga::AddressSpace,
    inner: &naga::TypeInner,
) -> Option<ReflectedBindingKind> {
    match space {
        naga::AddressSpace::Uniform => Some(ReflectedBindingKind::UniformBuffer),
        naga::AddressSpace::Storage { access } => {
            if access.contains(naga::StorageAccess::STORE) {
                Some(ReflectedBindingKind::StorageBufferReadWrite)
            } else {
                Some(ReflectedBindingKind::StorageBufferReadOnly)
            }
        }
        naga::AddressSpace::Handle => match inner {
            naga::TypeInner::Image {
                dim: naga::ImageDimension::D2,
                arrayed: false,
                class: naga::ImageClass::Sampled { multi: false, .. },
            } => Some(ReflectedBindingKind::Texture2D),
            naga::TypeInner::Image {
                dim: naga::ImageDimension::D2,
                arrayed: true,
                class: naga::ImageClass::Depth { multi: false },
            } => Some(ReflectedBindingKind::TextureDepth2DArray),
            naga::TypeInner::Sampler { comparison: false } => {
                Some(ReflectedBindingKind::SamplerFiltering)
            }
            naga::TypeInner::Sampler { comparison: true } => {
                Some(ReflectedBindingKind::SamplerComparison)
            }
            _ => None,
        },
        _ => None,
    }
}

fn collect_vertex_inputs(
    path: &str,
    module: &naga::Module,
    func: &naga::Function,
    profile: ShaderPipelineProfile,
    reflection: &mut ShaderReflection,
    diagnostics: &mut Vec<ShaderDiagnostic>,
) {
    let mut record_location = |location: u32, name: String| {
        if profile == ShaderPipelineProfile::ForwardMesh
            && location > FORWARD_MESH_MAX_VERTEX_LOCATION
        {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SHADER_BINDING_INCOMPATIBLE,
                path,
                None,
                format!(
                    "vertex input '{name}' uses @location({location}) outside frozen GpuVertex::desc() range 0..={FORWARD_MESH_MAX_VERTEX_LOCATION}"
                ),
                Some(
                    "Use only GpuVertex locations 0=pos, 1=normal, 2=tangent, 3=uv0, 4=joints, 5=weights."
                        .to_owned(),
                ),
            ));
        }
        reflection
            .vertex_inputs
            .push(ReflectedVertexInput { location, name });
    };

    for (arg_idx, arg) in func.arguments.iter().enumerate() {
        let arg_name = arg.name.clone().unwrap_or_else(|| format!("arg_{arg_idx}"));
        if let Some(naga::Binding::Location { location, .. }) = arg.binding {
            record_location(location, arg_name);
            continue;
        }
        if let naga::TypeInner::Struct { members, .. } = &module.types[arg.ty].inner {
            for (member_idx, member) in members.iter().enumerate() {
                if let Some(naga::Binding::Location { location, .. }) = member.binding {
                    let member_name = member
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("field_{member_idx}"));
                    record_location(location, member_name);
                }
            }
        }
    }
}

fn is_subgroup_builtin(builtin: naga::BuiltIn) -> bool {
    matches!(
        builtin,
        naga::BuiltIn::NumSubgroups
            | naga::BuiltIn::SubgroupId
            | naga::BuiltIn::SubgroupSize
            | naga::BuiltIn::SubgroupInvocationId
    )
}

fn audit_function_builtins(
    path: &str,
    ep_name: &str,
    module: &naga::Module,
    func: &naga::Function,
    diagnostics: &mut Vec<ShaderDiagnostic>,
) {
    let mut check_binding = |binding: Option<&naga::Binding>| {
        if let Some(naga::Binding::BuiltIn(bi)) = binding
            && is_subgroup_builtin(*bi)
        {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SLANG_NON_PORTABLE_WEBGPU,
                path,
                None,
                format!(
                    "entry point '{ep_name}' uses subgroup built-in `{bi:?}`, forbidden in WebGPU Core"
                ),
                Some("Remove subgroup built-ins to remain portable across WebGPU Core.".to_owned()),
            ));
        }
    };

    for arg in &func.arguments {
        check_binding(arg.binding.as_ref());
        if let naga::TypeInner::Struct { members, .. } = &module.types[arg.ty].inner {
            for m in members {
                check_binding(m.binding.as_ref());
            }
        }
    }
    if let Some(res) = &func.result {
        check_binding(res.binding.as_ref());
        if let naga::TypeInner::Struct { members, .. } = &module.types[res.ty].inner {
            for m in members {
                check_binding(m.binding.as_ref());
            }
        }
    }
}

fn audit_block_statements(
    path: &str,
    func_name: &str,
    block: &naga::Block,
    diagnostics: &mut Vec<ShaderDiagnostic>,
) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(inner) => {
                audit_block_statements(path, func_name, inner, diagnostics);
            }
            naga::Statement::If { accept, reject, .. } => {
                audit_block_statements(path, func_name, accept, diagnostics);
                audit_block_statements(path, func_name, reject, diagnostics);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    audit_block_statements(path, func_name, &case.body, diagnostics);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                audit_block_statements(path, func_name, body, diagnostics);
                audit_block_statements(path, func_name, continuing, diagnostics);
            }
            naga::Statement::SubgroupBallot { .. }
            | naga::Statement::SubgroupCollectiveOperation { .. }
            | naga::Statement::SubgroupGather { .. } => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    None,
                    format!(
                        "function '{func_name}' executes a subgroup operation (`{stmt:?}`), forbidden in WebGPU Core"
                    ),
                    Some("Avoid subgroup/wave intrinsics to stay portable across WebGPU Core.".to_owned()),
                ));
            }
            naga::Statement::RayQuery { .. } => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_UNSUPPORTED_PROFILE,
                    path,
                    None,
                    format!(
                        "function '{func_name}' executes a `RayQuery` operation, unsupported in Slang-Core"
                    ),
                    Some("Remove ray-tracing queries to stay within Slang-Core.".to_owned()),
                ));
            }
            _ => {}
        }
    }
}

fn collect_reachable_globals(
    module: &naga::Module,
    root_func: &naga::Function,
) -> BTreeSet<naga::Handle<naga::GlobalVariable>> {
    let mut globals = BTreeSet::new();
    let mut visited_fns: BTreeSet<naga::Handle<naga::Function>> = BTreeSet::new();
    let mut worklist: Vec<naga::Handle<naga::Function>> = Vec::new();

    collect_function_globals_and_calls(root_func, &mut globals, &mut worklist);
    while let Some(fn_handle) = worklist.pop() {
        if !visited_fns.insert(fn_handle) {
            continue;
        }
        collect_function_globals_and_calls(
            &module.functions[fn_handle],
            &mut globals,
            &mut worklist,
        );
    }

    globals
}

fn collect_function_globals_and_calls(
    func: &naga::Function,
    globals: &mut BTreeSet<naga::Handle<naga::GlobalVariable>>,
    calls: &mut Vec<naga::Handle<naga::Function>>,
) {
    for (_expr_handle, expr) in func.expressions.iter() {
        if let naga::Expression::GlobalVariable(gv_handle) = expr {
            globals.insert(*gv_handle);
        }
    }
    collect_block_calls(&func.body, calls);
}

fn collect_block_calls(block: &naga::Block, calls: &mut Vec<naga::Handle<naga::Function>>) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(inner) => collect_block_calls(inner, calls),
            naga::Statement::If { accept, reject, .. } => {
                collect_block_calls(accept, calls);
                collect_block_calls(reject, calls);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_block_calls(&case.body, calls);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                collect_block_calls(body, calls);
                collect_block_calls(continuing, calls);
            }
            naga::Statement::Call { function, .. } => {
                calls.push(*function);
            }
            _ => {}
        }
    }
}

/// Parses Khronos Slang `-reflection-json` output into a deterministic [`ShaderReflection`].
pub fn parse_slang_reflection_json(json: &str) -> Result<ShaderReflection, String> {
    let value: serde_json::Value = serde_json::from_str(json)
        .map_err(|err| format!("invalid Slang reflection JSON: {err}"))?;
    let mut reflection = ShaderReflection::default();

    if let Some(entry_points) = value.get("entryPoints").and_then(|v| v.as_array()) {
        for ep in entry_points {
            let Some(name) = ep.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let stage = match ep
                .get("stage")
                .and_then(|v| v.as_str())
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("vertex") => ShaderStageKind::Vertex,
                Some("fragment") | Some("pixel") => ShaderStageKind::Fragment,
                Some("compute") => ShaderStageKind::Compute,
                _ => continue,
            };
            let workgroup_size = if stage == ShaderStageKind::Compute {
                ep.get("threadGroupSize")
                    .and_then(|v| v.as_array())
                    .and_then(|arr| {
                        if arr.len() == 3 {
                            Some([
                                arr[0].as_u64()? as u32,
                                arr[1].as_u64()? as u32,
                                arr[2].as_u64()? as u32,
                            ])
                        } else {
                            None
                        }
                    })
            } else {
                None
            };
            reflection.entry_points.push(ReflectedEntryPoint {
                name: name.to_owned(),
                stage,
                workgroup_size,
            });
        }
    }

    if let Some(params) = value.get("parameters").and_then(|v| v.as_array()) {
        for param in params {
            let Some(name) = param.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let binding_obj = param.get("binding").or_else(|| {
                param
                    .get("bindings")
                    .and_then(|b| b.as_array())
                    .and_then(|arr| arr.first())
            });
            let Some(binding_obj) = binding_obj else {
                continue;
            };
            let group = binding_obj
                .get("space")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let Some(binding) = binding_obj.get("index").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some((kind, min_binding_size)) = classify_slang_json_type(param.get("type")) else {
                continue;
            };
            reflection.bindings.push(ReflectedBinding {
                group,
                binding: binding as u32,
                name: name.to_owned(),
                kind,
                min_binding_size,
                visibility: Vec::new(),
            });
        }
    }

    reflection.canonicalize();
    Ok(reflection)
}

fn classify_slang_json_type(
    ty: Option<&serde_json::Value>,
) -> Option<(ReflectedBindingKind, Option<u64>)> {
    let ty = ty?;
    let kind_str = ty.get("kind")?.as_str()?;
    match kind_str {
        "constantBuffer" | "parameterBlock" => {
            let size = ty
                .get("elementVarLayout")
                .and_then(|v| v.get("binding"))
                .and_then(|b| b.get("size"))
                .and_then(|s| s.as_u64());
            Some((ReflectedBindingKind::UniformBuffer, size))
        }
        "shaderStorageBuffer" => {
            let access = ty
                .get("access")
                .and_then(|v| v.as_str())
                .unwrap_or("readWrite");
            let kind = if access == "read" {
                ReflectedBindingKind::StorageBufferReadOnly
            } else {
                ReflectedBindingKind::StorageBufferReadWrite
            };
            Some((kind, None))
        }
        "samplerState" => {
            let is_cmp = ty
                .get("comparison")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if is_cmp {
                Some((ReflectedBindingKind::SamplerComparison, None))
            } else {
                Some((ReflectedBindingKind::SamplerFiltering, None))
            }
        }
        "resource" => {
            let base_shape = ty.get("baseShape").and_then(|v| v.as_str()).unwrap_or("");
            let is_array = ty.get("array").and_then(|v| v.as_bool()).unwrap_or(false);
            let access = ty.get("access").and_then(|v| v.as_str()).unwrap_or("read");
            match base_shape {
                "structuredBuffer" | "byteAddressBuffer" => {
                    if access == "readWrite" || access == "write" {
                        Some((ReflectedBindingKind::StorageBufferReadWrite, None))
                    } else {
                        Some((ReflectedBindingKind::StorageBufferReadOnly, None))
                    }
                }
                "texture2D" => {
                    if is_array {
                        Some((ReflectedBindingKind::TextureDepth2DArray, None))
                    } else {
                        Some((ReflectedBindingKind::Texture2D, None))
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Reconciles lowered-IR `naga` reflection (authoritative for types, binding kinds, buffer sizes,
/// stage visibility, and vertex locations) with optional Slang JSON reflection (enriching friendly
/// symbol names when lowered IR names are anonymous).
pub fn reconcile_reflections(
    naga_reflection: &ShaderReflection,
    slang_json: Option<&ShaderReflection>,
) -> ShaderReflection {
    let mut merged = naga_reflection.clone();
    if let Some(slang) = slang_json {
        let slang_names: BTreeMap<(u32, u32), &str> = slang
            .bindings
            .iter()
            .map(|b| ((b.group, b.binding), b.name.as_str()))
            .collect();
        for binding in &mut merged.bindings {
            if (binding.name.is_empty() || binding.name.starts_with("global_"))
                && let Some(&friendly) = slang_names.get(&(binding.group, binding.binding))
            {
                binding.name = friendly.to_owned();
            }
        }
    }
    merged.canonicalize();
    merged
}

/// Cross-checks lowered SPIR-V and WGSL [`ShaderReflection`] summaries to verify that both targets
/// agree on entry points `(name, stage)` and binding `(group, binding)` slots.
///
/// Emits `ERR_SLANG_COMPILE` diagnostics whenever SPIR-V and WGSL disagree on entry points or
/// resource binding slots.
pub fn cross_check_spirv_wgsl_reflection(
    path: &str,
    wgsl_reflection: &ShaderReflection,
    spirv_reflection: &ShaderReflection,
) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = Vec::new();

    let wgsl_eps: BTreeSet<(ShaderStageKind, &str)> = wgsl_reflection
        .entry_points
        .iter()
        .map(|ep| (ep.stage, ep.name.as_str()))
        .collect();
    let spv_eps: BTreeSet<(ShaderStageKind, &str)> = spirv_reflection
        .entry_points
        .iter()
        .map(|ep| (ep.stage, ep.name.as_str()))
        .collect();

    for &(stage, name) in wgsl_eps.difference(&spv_eps) {
        diagnostics.push(ShaderDiagnostic::error(
            ERR_SLANG_COMPILE,
            path,
            None,
            format!(
                "WGSL/SPIR-V reflection mismatch: entry point '{}' ({}) exists in WGSL but is missing from SPIR-V",
                name,
                stage.as_str()
            ),
            Some(
                "Ensure both SPIR-V and WGSL compilation targets emit identical entry points and stages."
                    .to_owned(),
            ),
        ));
    }
    for &(stage, name) in spv_eps.difference(&wgsl_eps) {
        diagnostics.push(ShaderDiagnostic::error(
            ERR_SLANG_COMPILE,
            path,
            None,
            format!(
                "WGSL/SPIR-V reflection mismatch: entry point '{}' ({}) exists in SPIR-V but is missing from WGSL",
                name,
                stage.as_str()
            ),
            Some(
                "Ensure both SPIR-V and WGSL compilation targets emit identical entry points and stages."
                    .to_owned(),
            ),
        ));
    }

    let wgsl_slots: BTreeMap<(u32, u32), ReflectedBindingKind> = wgsl_reflection
        .bindings
        .iter()
        .map(|b| ((b.group, b.binding), b.kind))
        .collect();
    let spv_slots: BTreeMap<(u32, u32), ReflectedBindingKind> = spirv_reflection
        .bindings
        .iter()
        .map(|b| ((b.group, b.binding), b.kind))
        .collect();

    for (&(group, binding), &wgsl_kind) in &wgsl_slots {
        match spv_slots.get(&(group, binding)) {
            None => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_COMPILE,
                    path,
                    None,
                    format!(
                        "WGSL/SPIR-V reflection mismatch: binding @group({group}) @binding({binding}) ({}) exists in WGSL but is missing from SPIR-V",
                        wgsl_kind.as_str()
                    ),
                    Some(
                        "Ensure SPIR-V and WGSL outputs bind identical (@group, @binding) slots."
                            .to_owned(),
                    ),
                ));
            }
            Some(&spv_kind) if spv_kind != wgsl_kind => {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_COMPILE,
                    path,
                    None,
                    format!(
                        "WGSL/SPIR-V reflection mismatch at @group({group}) @binding({binding}): WGSL has '{}' but SPIR-V has '{}'",
                        wgsl_kind.as_str(),
                        spv_kind.as_str()
                    ),
                    Some(
                        "Ensure SPIR-V and WGSL outputs lower each binding slot to matching resource kinds."
                            .to_owned(),
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    for (&(group, binding), &spv_kind) in &spv_slots {
        if !wgsl_slots.contains_key(&(group, binding)) {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                path,
                None,
                format!(
                    "WGSL/SPIR-V reflection mismatch: binding @group({group}) @binding({binding}) ({}) exists in SPIR-V but is missing from WGSL",
                    spv_kind.as_str()
                ),
                Some(
                    "Ensure SPIR-V and WGSL outputs bind identical (@group, @binding) slots."
                        .to_owned(),
                ),
            ));
        }
    }

    diagnostics
}

/// Validates a WGSL shader source directly against WebGPU Core (`Capabilities::empty()`) with
/// zero diagnostic suppression.
///
/// Parses the module via `naga::front::wgsl::parse_str`, runs
/// `naga::valid::Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module)`
/// unconditionally, verifies every global resource binding uses `group < WEBGPU_CORE_MAX_BIND_GROUPS`
/// and zero push constants/immediates, and returns the sorted list of validated entry-point names.
pub fn validate_wgsl_webgpu_core(wgsl_source: &str) -> Result<Vec<String>, String> {
    let module = naga::front::wgsl::parse_str(wgsl_source).map_err(|err| {
        format!(
            "naga WGSL parse failed: {}",
            err.emit_to_string(wgsl_source)
        )
    })?;
    validate_module_webgpu_core(&module, wgsl_source)
}

/// Validates a SPIR-V word slice directly against WebGPU Core (`Capabilities::empty()`) with
/// zero diagnostic suppression.
///
/// Parses the module via `naga::front::spv::parse_u8_slice`, runs
/// `naga::valid::Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module)`
/// unconditionally, verifies every global resource binding uses `group < WEBGPU_CORE_MAX_BIND_GROUPS`
/// and zero push constants/immediates, and returns the sorted list of validated entry-point names.
pub fn validate_spirv_webgpu_core(spirv_words: &[u32]) -> Result<Vec<String>, String> {
    let spirv_bytes: &[u8] = bytemuck::cast_slice(spirv_words);
    let module =
        naga::front::spv::parse_u8_slice(spirv_bytes, &naga::front::spv::Options::default())
            .map_err(|err| format!("naga SPIR-V parse failed: {err}"))?;
    validate_module_webgpu_core(&module, "")
}

fn validate_module_webgpu_core(module: &naga::Module, source: &str) -> Result<Vec<String>, String> {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator.validate(module).map_err(|err| {
        format!(
            "naga WebGPU Core validation failed: {}",
            err.emit_to_string(source)
        )
    })?;

    for (gv_handle, gv) in module.global_variables.iter() {
        let gv_name = gv
            .name
            .as_deref()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("global_{}", gv_handle.index()));

        if gv.space == naga::AddressSpace::PushConstant {
            return Err(format!(
                "global '{gv_name}' uses `AddressSpace::PushConstant`, forbidden in WebGPU Core"
            ));
        }

        if let Some(res_binding) = gv.binding
            && res_binding.group >= WEBGPU_CORE_MAX_BIND_GROUPS
        {
            return Err(format!(
                "global '{gv_name}' uses @group({}) >= {WEBGPU_CORE_MAX_BIND_GROUPS} (exceeds WebGPU Core limit)",
                res_binding.group
            ));
        }
    }

    let mut entry_points: Vec<String> = module
        .entry_points
        .iter()
        .map(|ep| ep.name.clone())
        .collect();
    entry_points.sort();
    Ok(entry_points)
}

#[cfg(test)]
mod tests {
    use super::validate_wgsl_webgpu_core;

    #[test]
    fn validate_wgsl_webgpu_core_accepts_core_compute_shader() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(1)
fn main() {
    buf[0] = 1u;
}
"#;
        let eps = validate_wgsl_webgpu_core(wgsl).expect("valid WebGPU Core WGSL must pass");
        assert_eq!(eps, vec!["main".to_owned()]);
    }

    #[test]
    fn validate_wgsl_webgpu_core_rejects_f16_capability() {
        let wgsl = r#"
enable f16;

@group(0) @binding(0) var<storage, read_write> buf: array<f16>;

@compute @workgroup_size(1)
fn main() {
    buf[0] = 1.0h;
}
"#;
        let err = validate_wgsl_webgpu_core(wgsl)
            .expect_err("enable f16 must be rejected under Capabilities::empty()");
        assert!(
            !err.is_empty(),
            "expected non-empty validation error for f16 capability"
        );
    }

    #[test]
    fn validate_wgsl_webgpu_core_rejects_group_4_binding() {
        let wgsl = r#"
@group(4) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(1)
fn main() {
    buf[0] = 1u;
}
"#;
        let err = validate_wgsl_webgpu_core(wgsl)
            .expect_err("@group(4) must be rejected as exceeding WebGPU Core max bind groups");
        assert!(
            err.contains("@group(4)"),
            "expected @group(4) rejection message, got: {err}"
        );
    }
}
