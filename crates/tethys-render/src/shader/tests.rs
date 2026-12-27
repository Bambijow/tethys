//! Comprehensive unit and Lavapipe GPU tests for `crates/tethys-render/src/shader/`.

use std::collections::BTreeMap;

use super::*;
use crate::presentation::{AlphaMode, ShaderTag};

fn minimal_forward_mesh_reflection() -> ShaderReflection {
    let mut refl = ShaderReflection {
        entry_points: vec![
            ReflectedEntryPoint {
                name: "vs_forward_mesh".to_owned(),
                stage: ShaderStageKind::Vertex,
                workgroup_size: None,
            },
            ReflectedEntryPoint {
                name: "fs_forward_opaque".to_owned(),
                stage: ShaderStageKind::Fragment,
                workgroup_size: None,
            },
        ],
        bindings: vec![
            ReflectedBinding {
                group: 0,
                binding: 0,
                name: "frame".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(416),
                visibility: vec![ShaderStageKind::Vertex, ShaderStageKind::Fragment],
            },
            ReflectedBinding {
                group: 1,
                binding: 0,
                name: "material".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(96),
                visibility: vec![ShaderStageKind::Fragment],
            },
            ReflectedBinding {
                group: 2,
                binding: 0,
                name: "instance".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(128),
                visibility: vec![ShaderStageKind::Vertex],
            },
        ],
        vertex_inputs: vec![
            ReflectedVertexInput {
                location: 0,
                name: "pos".to_owned(),
            },
            ReflectedVertexInput {
                location: 1,
                name: "normal".to_owned(),
            },
        ],
    };
    refl.canonicalize();
    refl
}

fn solid_color_forward_wgsl(rgb: [f32; 3]) -> String {
    let shared = crate::pipeline::SHARED_ABI_WGSL;
    let g0 = crate::pipeline::uniforms::GROUP0_FRAME_LIGHTING_WGSL;
    let g1 = crate::pipeline::uniforms::GROUP1_MATERIAL_WGSL;
    let g2 = crate::pipeline::uniforms::GROUP2_MESH_INSTANCE_WGSL;
    format!(
        r#"{shared}
{g0}
{g1}
{g2}

struct VsOut {{
    @builtin(position) clip_pos: vec4<f32>,
}};

@vertex
fn vs_forward_mesh(v: GpuVertexInput) -> VsOut {{
    var out: VsOut;
    let world_pos = instance.model * vec4<f32>(v.pos, 1.0);
    out.clip_pos = frame.view_proj * world_pos;
    return out;
}}

@fragment
fn fs_forward_opaque(in: VsOut) -> @location(0) vec4<f32> {{
    let _touch = material.albedo_color.a;
    return vec4<f32>({:.4}, {:.4}, {:.4}, 1.0);
}}
"#,
        rgb[0], rgb[1], rgb[2]
    )
}

#[test]
fn feature_flags_report_expected_compile_time_state() {
    assert_eq!(
        crate::slang_compiler_enabled(),
        cfg!(feature = "slang-compiler")
    );
    assert_eq!(
        crate::standalone_runtime_enabled(),
        cfg!(feature = "standalone-runtime")
    );
}

#[test]
fn reflection_validation_accepts_valid_and_rejects_incompatible_slots() {
    let valid = minimal_forward_mesh_reflection();
    assert!(
        validate_reflection_against_pipeline(
            "shaders/ok.slang",
            &valid,
            ShaderPipelineProfile::ForwardMesh,
            None,
        )
        .is_empty()
    );
    assert_eq!(
        valid.resolve_forward_vertex_entry(),
        Some("vs_forward_mesh")
    );
    assert_eq!(
        valid.resolve_forward_fragment_entry(AlphaMode::Opaque),
        Some("fs_forward_opaque")
    );

    // Out-of-range @group(3) on ForwardMesh
    let mut bad_group = valid.clone();
    bad_group.bindings.push(ReflectedBinding {
        group: 3,
        binding: 0,
        name: "extra".to_owned(),
        kind: ReflectedBindingKind::UniformBuffer,
        min_binding_size: Some(16),
        visibility: vec![ShaderStageKind::Fragment],
    });
    let diags = validate_reflection_against_pipeline(
        "shaders/bad_group.slang",
        &bad_group,
        ShaderPipelineProfile::ForwardMesh,
        None,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == ERR_SHADER_BINDING_INCOMPATIBLE),
        "group 3 on ForwardMesh must emit ERR_SHADER_BINDING_INCOMPATIBLE: {diags:?}"
    );

    // Wrong binding kind at @group(1) @binding(1) (expects Texture2D)
    let mut wrong_kind = valid.clone();
    wrong_kind.bindings.push(ReflectedBinding {
        group: 1,
        binding: 1,
        name: "bad_albedo".to_owned(),
        kind: ReflectedBindingKind::SamplerFiltering,
        min_binding_size: None,
        visibility: vec![ShaderStageKind::Fragment],
    });
    let diags = validate_reflection_against_pipeline(
        "shaders/wrong_kind.slang",
        &wrong_kind,
        ShaderPipelineProfile::ForwardMesh,
        None,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == ERR_SHADER_BINDING_INCOMPATIBLE)
    );

    // Oversized MaterialUniform (> 96 B)
    let mut oversized = valid.clone();
    oversized.bindings[1].min_binding_size = Some(128);
    let diags = validate_reflection_against_pipeline(
        "shaders/oversized.slang",
        &oversized,
        ShaderPipelineProfile::ForwardMesh,
        None,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == ERR_SHADER_BINDING_INCOMPATIBLE)
    );

    // Vertex @location(6) outside GpuVertex::desc() 0..=5
    let mut bad_loc = valid.clone();
    bad_loc.vertex_inputs.push(ReflectedVertexInput {
        location: 6,
        name: "extra_uv".to_owned(),
    });
    let diags = validate_reflection_against_pipeline(
        "shaders/bad_loc.slang",
        &bad_loc,
        ShaderPipelineProfile::ForwardMesh,
        None,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == ERR_SHADER_BINDING_INCOMPATIBLE)
    );

    // Compute workgroup size limits
    let bad_compute = ShaderReflection {
        entry_points: vec![ReflectedEntryPoint {
            name: "cs_main".to_owned(),
            stage: ShaderStageKind::Compute,
            workgroup_size: Some([16, 16, 2]), // 512 > 256
        }],
        bindings: Vec::new(),
        vertex_inputs: Vec::new(),
    };
    let diags = validate_reflection_against_pipeline(
        "shaders/bad_cs.slang",
        &bad_compute,
        ShaderPipelineProfile::Compute,
        None,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == ERR_SHADER_BINDING_INCOMPATIBLE)
    );

    // PostProcess valid bindings vs invalid group
    let ok_post = ShaderReflection {
        entry_points: vec![
            ReflectedEntryPoint {
                name: "vs_main".to_owned(),
                stage: ShaderStageKind::Vertex,
                workgroup_size: None,
            },
            ReflectedEntryPoint {
                name: "fs_main".to_owned(),
                stage: ShaderStageKind::Fragment,
                workgroup_size: None,
            },
        ],
        bindings: vec![
            ReflectedBinding {
                group: 0,
                binding: 0,
                name: "tonemap".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(16),
                visibility: vec![ShaderStageKind::Fragment],
            },
            ReflectedBinding {
                group: 0,
                binding: 1,
                name: "hdr_color_tex".to_owned(),
                kind: ReflectedBindingKind::Texture2D,
                min_binding_size: None,
                visibility: vec![ShaderStageKind::Fragment],
            },
            ReflectedBinding {
                group: 0,
                binding: 2,
                name: "hdr_color_sampler".to_owned(),
                kind: ReflectedBindingKind::SamplerFiltering,
                min_binding_size: None,
                visibility: vec![ShaderStageKind::Fragment],
            },
        ],
        vertex_inputs: Vec::new(),
    };
    assert!(
        validate_reflection_against_pipeline(
            "shaders/post.slang",
            &ok_post,
            ShaderPipelineProfile::PostProcess,
            Some(&BTreeMap::new()),
        )
        .is_empty()
    );
}

#[cfg(feature = "slang-compiler")]
mod compiler_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Builds a minimal valid SPIR-V 1.3 compute shader (`OpEntryPoint GLCompute %main "cs_main"`,
    /// `LocalSize 8 1 1`, empty body) with optional extra capabilities/types for unit testing.
    fn build_minimal_spirv_compute(with_f64: bool) -> Vec<u32> {
        let mut words = Vec::new();
        // Header: magic, version 1.3 (0x00010300), generator 0, bound, schema 0
        words.extend_from_slice(&[SPIRV_MAGIC, 0x0001_0300, 0, 16, 0]);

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

        // OpCapability Shader (1)
        push_op(&mut words, 17, &[1]);
        if with_f64 {
            // OpCapability Float64 (10)
            push_op(&mut words, 17, &[10]);
        }
        // OpMemoryModel Logical (0) GLSL450 (1)
        push_op(&mut words, 14, &[0, 1]);

        // OpEntryPoint GLCompute (5), %4 ("cs_main")
        let mut ep_ops = vec![5, 4];
        ep_ops.extend(str_words("cs_main"));
        push_op(&mut words, 15, &ep_ops);

        // OpExecutionMode %4 LocalSize (17) 8 1 1
        push_op(&mut words, 16, &[4, 17, 8, 1, 1]);

        // %1 = OpTypeVoid
        push_op(&mut words, 19, &[1]);
        // %2 = OpTypeFunction %1
        push_op(&mut words, 33, &[2, 1]);
        if with_f64 {
            // %6 = OpTypeFloat 64
            push_op(&mut words, 22, &[6, 64]);
        }

        // %4 = OpFunction %1 None(0) %2
        push_op(&mut words, 54, &[1, 4, 0, 2]);
        // %5 = OpLabel
        push_op(&mut words, 248, &[5]);
        // OpReturn
        push_op(&mut words, 253, &[]);
        // OpFunctionEnd
        push_op(&mut words, 56, &[]);

        words
    }

    /// Builds a minimal valid SPIR-V 1.3 ForwardMesh shader with `vs_forward_mesh` (Vertex) and
    /// `fs_forward_opaque` (Fragment) and zero bindings, matching `minimal_matching_forward_wgsl`.
    pub(super) fn build_minimal_spirv_forward_mesh() -> Vec<u32> {
        let mut words = Vec::new();
        words.extend_from_slice(&[SPIRV_MAGIC, 0x0001_0300, 0, 32, 0]);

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

        // OpCapability Shader (1)
        push_op(&mut words, 17, &[1]);
        // OpMemoryModel Logical (0) GLSL450 (1)
        push_op(&mut words, 14, &[0, 1]);

        // OpEntryPoint Vertex (0) %10 "vs_forward_mesh" %12
        let mut vs_ep = vec![0, 10];
        vs_ep.extend(str_words("vs_forward_mesh"));
        vs_ep.push(12);
        push_op(&mut words, 15, &vs_ep);

        // OpEntryPoint Fragment (4) %20 "fs_forward_opaque" %22
        let mut fs_ep = vec![4, 20];
        fs_ep.extend(str_words("fs_forward_opaque"));
        fs_ep.push(22);
        push_op(&mut words, 15, &fs_ep);

        // OpExecutionMode %20 OriginUpperLeft (7)
        push_op(&mut words, 16, &[20, 7]);

        // OpDecorate %12 BuiltIn (11) Position (0)
        push_op(&mut words, 71, &[12, 11, 0]);
        // OpDecorate %22 Location (30) 0
        push_op(&mut words, 71, &[22, 30, 0]);

        // %1 = OpTypeVoid
        push_op(&mut words, 19, &[1]);
        // %2 = OpTypeFunction %1
        push_op(&mut words, 33, &[2, 1]);
        // %3 = OpTypeFloat 32
        push_op(&mut words, 22, &[3, 32]);
        // %4 = OpTypeVector %3 4
        push_op(&mut words, 23, &[4, 3, 4]);
        // %5 = OpTypePointer Output (3) %4
        push_op(&mut words, 32, &[5, 3, 4]);
        // %6 = OpConstant %3 0.0
        push_op(&mut words, 43, &[3, 6, 0.0_f32.to_bits()]);
        // %7 = OpConstant %3 1.0
        push_op(&mut words, 43, &[3, 7, 1.0_f32.to_bits()]);
        // %8 = OpConstantComposite %4 (0, 0, 0, 1)
        push_op(&mut words, 44, &[4, 8, 6, 6, 6, 7]);
        // %9 = OpConstantComposite %4 (1, 0, 0, 1)
        push_op(&mut words, 44, &[4, 9, 7, 6, 6, 7]);

        // %12 = OpVariable %5 Output (3)
        push_op(&mut words, 59, &[5, 12, 3]);
        // %22 = OpVariable %5 Output (3)
        push_op(&mut words, 59, &[5, 22, 3]);

        // vs_forward_mesh
        push_op(&mut words, 54, &[1, 10, 0, 2]);
        push_op(&mut words, 248, &[11]);
        push_op(&mut words, 62, &[12, 8]);
        push_op(&mut words, 253, &[]);
        push_op(&mut words, 56, &[]);

        // fs_forward_opaque
        push_op(&mut words, 54, &[1, 20, 0, 2]);
        push_op(&mut words, 248, &[21]);
        push_op(&mut words, 62, &[22, 9]);
        push_op(&mut words, 253, &[]);
        push_op(&mut words, 56, &[]);

        words
    }

    pub(super) const MINIMAL_MATCHING_FORWARD_WGSL: &str = r#"
@vertex
fn vs_forward_mesh() -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_forward_opaque() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

    #[test]
    fn lexical_prescanner_rejects_forbidden_constructs_with_exact_crlf_lines() {
        let src = concat!(
            "// line 1 comment: #include import RayQuery double WaveActiveSum Texture2D foo[]\r\n",
            "/* line 2 block comment\r\n",
            "   #include \"ignored.slang\" [[vk::push_constant]]\r\n",
            "*/\r\n",
            "#include \"bad.slang\"\r\n",           // line 5
            "import external_mod;\r\n",             // line 6
            "RayQuery<1> rq;\r\n",                  // line 7
            "double bad_f64 = 1.0;\r\n",            // line 8
            "[[vk::push_constant]] float4 pc;\r\n", // line 9
            "float s = WaveActiveSum(1.0);\r\n",    // line 10
            "Texture2D bindless_arr[];\r\n",        // line 11
            "[shader(\"raygeneration\")] void rt_main() {}\r\n", // line 12
            "[shader(\"mesh\")] void mesh_main() {}\r\n", // line 13
            "Atomic<uint64_t> a64;\r\n",            // line 14
            "static const char* msg = \"#include import double RayQuery WaveActiveSum\";\r\n", // line 15 (ignored)
        );

        let diags = scan_slang_core_portability("shaders/test.slang", src);
        let by_line: BTreeMap<u32, &str> = diags
            .iter()
            .filter_map(|d| d.line.map(|l| (l, d.code.as_str())))
            .collect();

        assert_eq!(by_line.get(&5), Some(&ERR_SLANG_INCLUDE_FORBIDDEN));
        assert_eq!(by_line.get(&6), Some(&ERR_SLANG_INCLUDE_FORBIDDEN));
        assert_eq!(by_line.get(&7), Some(&ERR_SLANG_UNSUPPORTED_PROFILE));
        assert_eq!(by_line.get(&8), Some(&ERR_SLANG_NON_PORTABLE_WEBGPU));
        assert_eq!(by_line.get(&9), Some(&ERR_SLANG_NON_PORTABLE_WEBGPU));
        assert_eq!(by_line.get(&10), Some(&ERR_SLANG_NON_PORTABLE_WEBGPU));
        assert_eq!(by_line.get(&11), Some(&ERR_SLANG_NON_PORTABLE_WEBGPU));
        assert_eq!(by_line.get(&12), Some(&ERR_SLANG_UNSUPPORTED_PROFILE));
        assert_eq!(by_line.get(&13), Some(&ERR_SLANG_NON_PORTABLE_WEBGPU));
        assert_eq!(by_line.get(&14), Some(&ERR_SLANG_NON_PORTABLE_WEBGPU));
        assert!(
            !by_line.contains_key(&1)
                && !by_line.contains_key(&2)
                && !by_line.contains_key(&3)
                && !by_line.contains_key(&15),
            "comments and string literals must not trigger diagnostics: {diags:?}"
        );
    }

    #[test]
    fn lexical_prescanner_handles_utf8_escapes_and_rejects_slang_module_composition() {
        // Must not panic on escaped multi-byte UTF-8 characters inside double/single quotes.
        let utf8_src = concat!(
            "static const char* s = \"\\é\";\r\n", // line 1
            "static const int c = '\\é';\r\n",     // line 2
            "// __include implementing __implementing __import\r\n", // line 3 (comment)
            "static const char* lit = \"__include implementing __implementing __import\";\r\n", // line 4 (string)
            "__include helper_mod;\r\n",      // line 5
            "implementing parent_mod;\r\n",   // line 6
            "__implementing parent_mod;\r\n", // line 7
            "__import external_mod;\r\n",     // line 8
        );

        let diags = scan_slang_core_portability("shaders/utf8_mod.slang", utf8_src);
        let by_line: BTreeMap<u32, &str> = diags
            .iter()
            .filter_map(|d| d.line.map(|l| (l, d.code.as_str())))
            .collect();

        assert_eq!(by_line.get(&5), Some(&ERR_SLANG_INCLUDE_FORBIDDEN));
        assert_eq!(by_line.get(&6), Some(&ERR_SLANG_INCLUDE_FORBIDDEN));
        assert_eq!(by_line.get(&7), Some(&ERR_SLANG_INCLUDE_FORBIDDEN));
        assert_eq!(by_line.get(&8), Some(&ERR_SLANG_INCLUDE_FORBIDDEN));
        assert_eq!(
            diags.len(),
            4,
            "only lines 5..=8 should emit diagnostics, got: {diags:?}"
        );

        // Minimal standalone snippets from the repair spec must never panic either.
        assert!(scan_slang_core_portability("shaders/s.slang", "\"\\é\"").is_empty());
        assert!(scan_slang_core_portability("shaders/c.slang", "'\\é'").is_empty());
    }

    #[test]
    fn composite_blake3_cache_key_changes_on_every_input_and_caches_ok_and_err() {
        let base = compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            "slangc:2025.1",
            TETHYS_CORE_SLANG_PRELUDE,
            ShaderPipelineProfile::ForwardMesh,
            "float4 fs() { return 1.0; }",
        );
        let diff_schema = compute_slang_cache_key(
            "tethys.slang_core_cache.v99",
            "slangc:2025.1",
            TETHYS_CORE_SLANG_PRELUDE,
            ShaderPipelineProfile::ForwardMesh,
            "float4 fs() { return 1.0; }",
        );
        let diff_ver = compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            "slangc:2025.2",
            TETHYS_CORE_SLANG_PRELUDE,
            ShaderPipelineProfile::ForwardMesh,
            "float4 fs() { return 1.0; }",
        );
        let diff_prelude = compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            "slangc:2025.1",
            "// modified prelude",
            ShaderPipelineProfile::ForwardMesh,
            "float4 fs() { return 1.0; }",
        );
        let diff_profile = compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            "slangc:2025.1",
            TETHYS_CORE_SLANG_PRELUDE,
            ShaderPipelineProfile::Compute,
            "float4 fs() { return 1.0; }",
        );
        let diff_source = compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            "slangc:2025.1",
            TETHYS_CORE_SLANG_PRELUDE,
            ShaderPipelineProfile::ForwardMesh,
            "float4 fs() { return 0.5; }",
        );

        for (label, candidate) in [
            ("schema", &diff_schema),
            ("version", &diff_ver),
            ("prelude", &diff_prelude),
            ("profile", &diff_profile),
            ("source", &diff_source),
        ] {
            assert_ne!(
                &base, candidate,
                "cache key must change when {label} changes"
            );
        }

        // Mock backend counting invocations to prove warm cache hits skip backend on BOTH Ok and Err.
        struct CountingMockBackend {
            calls: AtomicUsize,
            spirv: Vec<u32>,
            wgsl: String,
        }
        impl SlangCompilerBackend for CountingMockBackend {
            fn version_fingerprint(&self) -> &str {
                "mock-slangc:1.0"
            }

            fn compile_slang_source(
                &self,
                canonical_path: &str,
                composed_source: &str,
                _profile: ShaderPipelineProfile,
            ) -> Result<RawSlangCompileOutput, SlangBackendError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if composed_source.contains("TRIGGER_BACKEND_ERROR") {
                    return Err(SlangBackendError::Diagnostics(vec![
                        ShaderDiagnostic::error(
                            ERR_SLANG_SYNTAX,
                            canonical_path,
                            Some(1),
                            "mock syntax error",
                            None,
                        ),
                    ]));
                }
                Ok(RawSlangCompileOutput {
                    spirv: self.spirv.clone(),
                    wgsl: self.wgsl.clone(),
                    reflection_json: None,
                })
            }
        }

        let valid_cs_wgsl = "@compute @workgroup_size(8, 1, 1) fn cs_main() {}".to_owned();
        let backend = CountingMockBackend {
            calls: AtomicUsize::new(0),
            spirv: build_minimal_spirv_compute(false),
            wgsl: valid_cs_wgsl,
        };
        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());

        // 1. First compile (Ok) invokes backend once; second compile is warm cache hit.
        let art1 = compiler
            .compile(
                "shaders/cs.slang",
                "[shader(\"compute\")] [numthreads(8,1,1)] void cs_main() {}",
                ShaderPipelineProfile::Compute,
            )
            .expect("first compile succeeds");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 1);

        let art2 = compiler
            .compile(
                "shaders/cs.slang",
                "[shader(\"compute\")] [numthreads(8,1,1)] void cs_main() {}",
                ShaderPipelineProfile::Compute,
            )
            .expect("second compile hits cache");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 1);
        assert_eq!(art1, art2);

        // 2. First failing compile (Err) invokes backend once; second failing compile hits cache!
        let err1 = compiler
            .compile(
                "shaders/bad.slang",
                "TRIGGER_BACKEND_ERROR",
                ShaderPipelineProfile::Compute,
            )
            .expect_err("bad shader must fail");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 2);
        let err2 = compiler
            .compile(
                "shaders/bad.slang",
                "TRIGGER_BACKEND_ERROR",
                ShaderPipelineProfile::Compute,
            )
            .expect_err("cached failure must still fail");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 2);
        assert_eq!(err1, err2);
    }

    #[test]
    fn transient_infra_failure_is_never_negatively_cached() {
        struct FlakyInfraBackend {
            calls: AtomicUsize,
            spirv: Vec<u32>,
            wgsl: String,
        }
        impl SlangCompilerBackend for FlakyInfraBackend {
            fn version_fingerprint(&self) -> &str {
                "flaky-mock:1.0"
            }

            fn compile_slang_source(
                &self,
                canonical_path: &str,
                _composed_source: &str,
                _profile: ShaderPipelineProfile,
            ) -> Result<RawSlangCompileOutput, SlangBackendError> {
                let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    return Err(SlangBackendError::Infra(ShaderDiagnostic::error(
                        ERR_SLANG_COMPILE,
                        canonical_path,
                        None,
                        "transient slangc spawn failure",
                        None,
                    )));
                }
                Ok(RawSlangCompileOutput {
                    spirv: self.spirv.clone(),
                    wgsl: self.wgsl.clone(),
                    reflection_json: None,
                })
            }
        }

        let backend = FlakyInfraBackend {
            calls: AtomicUsize::new(0),
            spirv: build_minimal_spirv_compute(false),
            wgsl: "@compute @workgroup_size(8, 1, 1) fn cs_main() {}".to_owned(),
        };
        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());
        let src = "[shader(\"compute\")] [numthreads(8,1,1)] void cs_main() {}";

        // First call fails with Infra -> MUST NOT populate cache.
        let err = compiler
            .compile("shaders/flaky.slang", src, ShaderPipelineProfile::Compute)
            .expect_err("first call should fail with Infra");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].code, ERR_SLANG_COMPILE);
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 1);
        assert!(
            compiler.cache().is_empty(),
            "Infra failure must never be inserted into RAM cache"
        );

        // Second call with identical source invokes backend again and succeeds!
        let ok = compiler
            .compile("shaders/flaky.slang", src, ShaderPipelineProfile::Compute)
            .expect("second call must retry backend and succeed");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 2);
        assert_eq!(ok.path, "shaders/flaky.slang");
        assert_eq!(compiler.cache().len(), 1);

        // Third call serves warm cache hit without invoking backend again.
        let ok2 = compiler
            .compile("shaders/flaky.slang", src, ShaderPipelineProfile::Compute)
            .expect("third call hits cache");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 2);
        assert_eq!(ok, ok2);
    }

    #[test]
    fn cache_hit_stamps_canonical_path_for_ok_and_err() {
        struct PathStampMockBackend {
            calls: AtomicUsize,
            spirv: Vec<u32>,
            wgsl: String,
        }
        impl SlangCompilerBackend for PathStampMockBackend {
            fn version_fingerprint(&self) -> &str {
                "path-stamp-mock:1.0"
            }

            fn compile_slang_source(
                &self,
                canonical_path: &str,
                composed_source: &str,
                _profile: ShaderPipelineProfile,
            ) -> Result<RawSlangCompileOutput, SlangBackendError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if composed_source.contains("BAD_SYNTAX") {
                    return Err(SlangBackendError::Diagnostics(vec![
                        ShaderDiagnostic::error(
                            ERR_SLANG_SYNTAX,
                            canonical_path,
                            Some(1),
                            "syntax error",
                            None,
                        ),
                    ]));
                }
                Ok(RawSlangCompileOutput {
                    spirv: self.spirv.clone(),
                    wgsl: self.wgsl.clone(),
                    reflection_json: None,
                })
            }
        }

        let backend = PathStampMockBackend {
            calls: AtomicUsize::new(0),
            spirv: build_minimal_spirv_compute(false),
            wgsl: "@compute @workgroup_size(8, 1, 1) fn cs_main() {}".to_owned(),
        };
        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());

        let valid_src = "[shader(\"compute\")] [numthreads(8,1,1)] void cs_main() {}";
        let art_a = compiler
            .compile("shaders/a.slang", valid_src, ShaderPipelineProfile::Compute)
            .expect("compile a");
        let art_b = compiler
            .compile("shaders/b.slang", valid_src, ShaderPipelineProfile::Compute)
            .expect("compile b (cache hit)");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 1);
        assert_eq!(art_a.path, "shaders/a.slang");
        assert_eq!(art_b.path, "shaders/b.slang");

        let invalid_src = "BAD_SYNTAX";
        let err_a = compiler
            .compile(
                "shaders/a.slang",
                invalid_src,
                ShaderPipelineProfile::Compute,
            )
            .expect_err("invalid a");
        let err_b = compiler
            .compile(
                "shaders/b.slang",
                invalid_src,
                ShaderPipelineProfile::Compute,
            )
            .expect_err("invalid b (cache hit)");
        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 2);
        assert!(err_a.iter().all(|d| d.file == "shaders/a.slang"));
        assert!(err_b.iter().all(|d| d.file == "shaders/b.slang"));
    }

    #[test]
    fn schema_version_prelude_shadow_helper_and_spirv_wgsl_cross_check() {
        // 1. Pinned v3 schema version reflecting -matrix-layout-column-major ABI.
        assert_eq!(SLANG_CACHE_SCHEMA_VERSION, "tethys.slang_core_cache.v3");

        // 2. Prelude retains shadow_map_array (DepthTexture2DArray) + shadow_sampler and provides tethys_sample_shadow_cmp.
        assert!(
            TETHYS_CORE_SLANG_PRELUDE
                .contains("[[vk::binding(5, 0)]] DepthTexture2DArray shadow_map_array;")
        );
        assert!(
            TETHYS_CORE_SLANG_PRELUDE
                .contains("[[vk::binding(6, 0)]] SamplerComparisonState shadow_sampler;")
        );
        assert!(
            TETHYS_CORE_SLANG_PRELUDE
                .contains("float tethys_sample_shadow_cmp(float2 uv, int layer, float depth_ref)")
        );
        assert!(TETHYS_CORE_SLANG_PRELUDE.contains(
            "shadow_map_array.SampleCmpLevelZero(shadow_sampler, float3(uv, float(layer)), depth_ref)"
        ));

        // 3. SPIR-V vs WGSL cross-check rejects mismatched entry points and mismatched binding slots.
        struct MismatchMockBackend {
            spirv: Vec<u32>,
            wgsl: String,
        }
        impl SlangCompilerBackend for MismatchMockBackend {
            fn version_fingerprint(&self) -> &str {
                "mismatch-mock:1.0"
            }

            fn compile_slang_source(
                &self,
                _canonical_path: &str,
                _composed_source: &str,
                _profile: ShaderPipelineProfile,
            ) -> Result<RawSlangCompileOutput, SlangBackendError> {
                Ok(RawSlangCompileOutput {
                    spirv: self.spirv.clone(),
                    wgsl: self.wgsl.clone(),
                    reflection_json: None,
                })
            }
        }

        // Entry-point mismatch: SPIR-V has `cs_main`, WGSL has `cs_other`.
        let mut ep_compiler = SlangShaderCompiler::new(
            MismatchMockBackend {
                spirv: build_minimal_spirv_compute(false),
                wgsl: "@compute @workgroup_size(8, 1, 1) fn cs_other() {}".to_owned(),
            },
            SlangShaderCache::new_in_memory(),
        );
        let ep_err = ep_compiler
            .compile(
                "shaders/ep_mismatch.slang",
                "void cs_other() {}",
                ShaderPipelineProfile::Compute,
            )
            .expect_err("entry point mismatch must fail");
        assert!(
            ep_err.iter().any(|d| d.code == ERR_SLANG_COMPILE),
            "expected ERR_SLANG_COMPILE on entry point mismatch, got: {ep_err:?}"
        );

        // Binding slot mismatch: WGSL declares @group(0) @binding(0), SPIR-V has zero bindings.
        let mut slot_compiler = SlangShaderCompiler::new(
            MismatchMockBackend {
                spirv: build_minimal_spirv_compute(false),
                wgsl: "@group(0) @binding(0) var<uniform> extra: vec4<f32>;\n\
                       @compute @workgroup_size(8, 1, 1) fn cs_main() { let _x = extra.x; }"
                    .to_owned(),
            },
            SlangShaderCache::new_in_memory(),
        );
        let slot_err = slot_compiler
            .compile(
                "shaders/slot_mismatch.slang",
                "void cs_main() {}",
                ShaderPipelineProfile::Compute,
            )
            .expect_err("binding slot mismatch must fail");
        assert!(
            slot_err.iter().any(|d| d.code == ERR_SLANG_COMPILE),
            "expected ERR_SLANG_COMPILE on binding slot mismatch, got: {slot_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn slangc_flags_pin_column_major_and_scoped_temp_dir_uses_exclusive_create() {
        assert!(
            crate::shader::compiler::SLANGC_SPIRV_ARGS.contains(&"-matrix-layout-column-major")
        );
        assert!(crate::shader::compiler::SLANGC_WGSL_ARGS.contains(&"-matrix-layout-column-major"));

        let root = crate::shader::compiler::ScopedTempDir::create("tethys_temp_test_root")
            .expect("create root dir");
        let dir_a = crate::shader::compiler::ScopedTempDir::create_in(root.path(), "slot")
            .expect("create dir_a");
        let dir_b = crate::shader::compiler::ScopedTempDir::create_in(root.path(), "slot")
            .expect("create dir_b");
        assert_ne!(dir_a.path(), dir_b.path());
        assert!(dir_a.path().is_dir());
        assert!(dir_b.path().is_dir());

        let path_a = dir_a.path().to_path_buf();
        drop(dir_a);
        assert!(!path_a.exists(), "ScopedTempDir must remove dir on Drop");
    }

    #[test]
    fn naga_lowered_ir_audit_validates_valid_wgsl_spirv_and_rejects_violations() {
        // 1. Valid ForwardMesh WGSL passes `Capabilities::empty()` and SharedPipelineLayouts!
        let valid_wgsl = solid_color_forward_wgsl([1.0, 0.25, 0.1]);
        let report = parse_and_audit_wgsl(
            "shaders/solid.slang",
            &valid_wgsl,
            ShaderPipelineProfile::ForwardMesh,
        )
        .expect("valid ForwardMesh WGSL parses");
        assert!(
            report.diagnostics.is_empty(),
            "valid ForwardMesh WGSL must have zero diagnostics: {:?}",
            report.diagnostics
        );
        assert_eq!(
            report.reflection.resolve_forward_vertex_entry(),
            Some("vs_forward_mesh")
        );
        assert_eq!(
            report
                .reflection
                .resolve_forward_fragment_entry(AlphaMode::Opaque),
            Some("fs_forward_opaque")
        );

        // 2. Valid minimal SPIR-V compute passes `Capabilities::empty()`!
        let valid_spv = build_minimal_spirv_compute(false);
        let spv_ok = parse_and_audit_spirv(
            "shaders/cs.slang",
            &valid_spv,
            ShaderPipelineProfile::Compute,
        )
        .expect("valid compute SPIR-V parses");
        assert!(
            spv_ok.diagnostics.is_empty(),
            "valid compute SPIR-V must have zero diagnostics: {:?}",
            spv_ok.diagnostics
        );

        // 3. SPIR-V with f64 is rejected with ERR_SLANG_NON_PORTABLE_WEBGPU!
        let f64_spv = build_minimal_spirv_compute(true);
        let f64_report = parse_and_audit_spirv(
            "shaders/f64.slang",
            &f64_spv,
            ShaderPipelineProfile::Compute,
        )
        .expect("SPIR-V with f64 parses for IR audit");
        assert!(
            f64_report
                .diagnostics
                .iter()
                .any(|d| d.code == ERR_SLANG_NON_PORTABLE_WEBGPU),
            "SPIR-V with f64 must emit ERR_SLANG_NON_PORTABLE_WEBGPU: {:?}",
            f64_report.diagnostics
        );

        // 4. WGSL with push_constant is rejected with ERR_SLANG_NON_PORTABLE_WEBGPU!
        let pc_wgsl = r#"
            var<push_constant> pc: vec4<f32>;
            @compute @workgroup_size(1, 1, 1)
            fn cs_main() { let _x = pc.x; }
        "#;
        let pc_report =
            parse_and_audit_wgsl("shaders/pc.slang", pc_wgsl, ShaderPipelineProfile::Compute)
                .expect("push_constant WGSL parses");
        assert!(
            pc_report
                .diagnostics
                .iter()
                .any(|d| d.code == ERR_SLANG_NON_PORTABLE_WEBGPU),
            "push_constant must emit ERR_SLANG_NON_PORTABLE_WEBGPU: {:?}",
            pc_report.diagnostics
        );

        // 5. Lowered naga::Module with SubgroupBallot is rejected even if lexical scanner didn't see `Wave*`!
        let mut sub_module = naga::Module::default();
        let uvec4_ty = sub_module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Vector {
                    size: naga::VectorSize::Quad,
                    scalar: naga::Scalar::U32,
                },
            },
            naga::Span::UNDEFINED,
        );
        let mut func = naga::Function::default();
        let ballot_res = func.expressions.append(
            naga::Expression::SubgroupBallotResult,
            naga::Span::UNDEFINED,
        );
        func.body.push(
            naga::Statement::SubgroupBallot {
                result: ballot_res,
                predicate: None,
            },
            naga::Span::UNDEFINED,
        );
        let _ = uvec4_ty;
        sub_module.entry_points.push(naga::EntryPoint {
            name: "cs_main".to_owned(),
            stage: naga::ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [8, 1, 1],
            workgroup_size_overrides: None,
            function: func,
        });
        let (_, sub_diags) = audit_naga_module(
            "shaders/macro_wave.slang",
            &sub_module,
            ShaderPipelineProfile::Compute,
        );
        assert!(
            sub_diags
                .iter()
                .any(|d| d.code == ERR_SLANG_NON_PORTABLE_WEBGPU),
            "SubgroupBallot in lowered IR must emit ERR_SLANG_NON_PORTABLE_WEBGPU: {sub_diags:?}"
        );

        // 6. WGSL ForwardMesh with @group(3), wrong kind at @group(1) @binding(1), and @location(6)
        let bad_forward_wgsl = r#"
            @group(3) @binding(0) var<uniform> forbidden_g3: vec4<f32>;
            @group(1) @binding(1) var<uniform> wrong_kind_albedo: vec4<f32>;
            struct VIn {
                @location(0) pos: vec3<f32>,
                @location(6) illegal_loc: vec2<f32>,
            };
            @vertex
            fn vs_main(v: VIn) -> @builtin(position) vec4<f32> {
                return vec4<f32>(v.pos + vec3<f32>(v.illegal_loc, 0.0), 1.0);
            }
            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return forbidden_g3 + wrong_kind_albedo;
            }
        "#;
        let bad_report = parse_and_audit_wgsl(
            "shaders/bad_forward.slang",
            bad_forward_wgsl,
            ShaderPipelineProfile::ForwardMesh,
        )
        .expect("bad ForwardMesh WGSL parses");
        let incompat_count = bad_report
            .diagnostics
            .iter()
            .filter(|d| d.code == ERR_SHADER_BINDING_INCOMPATIBLE)
            .count();
        assert!(
            incompat_count >= 3,
            "expected >= 3 ERR_SHADER_BINDING_INCOMPATIBLE diagnostics (group 3, wrong kind, location 6), got: {:?}",
            bad_report.diagnostics
        );
    }

    #[test]
    fn slangc_stderr_and_reflection_json_parsers_extract_structured_fields() {
        let stderr = "shaders/water.slang(42): error 30003: undeclared identifier 'foo'\n\
                      shaders/water.slang:51:9: warning: unused variable 'bar'\n";
        let diags = parse_slangc_stderr("shaders/water.slang", stderr);
        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].file, "shaders/water.slang");
        assert_eq!(diags[0].line, Some(42));
        assert_eq!(diags[0].severity, ShaderDiagnosticSeverity::Error);
        assert_eq!(diags[0].code, ERR_SLANG_SYNTAX);
        assert_eq!(diags[1].line, Some(51));
        assert_eq!(diags[1].severity, ShaderDiagnosticSeverity::Warning);

        let refl_json = r#"{
            "entryPoints": [
                { "name": "vs_forward_mesh", "stage": "vertex" },
                { "name": "fs_forward_opaque", "stage": "fragment" }
            ],
            "parameters": [
                {
                    "name": "frame",
                    "binding": { "kind": "descriptorTableSlot", "index": 0, "space": 0 },
                    "type": {
                        "kind": "constantBuffer",
                        "elementVarLayout": { "binding": { "kind": "uniform", "size": 416 } }
                    }
                }
            ]
        }"#;
        let parsed = parse_slang_reflection_json(refl_json).expect("parse slang reflection JSON");
        assert_eq!(parsed.entry_points.len(), 2);
        assert_eq!(parsed.bindings.len(), 1);
        assert_eq!(parsed.bindings[0].name, "frame");
        assert_eq!(parsed.bindings[0].min_binding_size, Some(416));
    }

    #[test]
    fn slangc_stderr_parser_handles_v2026_rust_style_multiline_errors_warnings_and_notes() {
        // 1. Multi-line error + warning in Rust-style slangc v2026.24.2 output.
        let stderr = r#"error[E20001]: unexpected token
 --> shaders/bad_syntax.slang:3:19
  |
3 | INVALID_TOKEN @@@ ;
  |               ^ unexpected '@', expected identifier
--'
warning[E30001]: unused variable 'tmp'
 --> shaders/bad_syntax.slang:7:11
  |
7 |     float tmp = 1.0;
  |           ^^^
---'
"#;
        let diags = parse_slangc_stderr("shaders/bad_syntax.slang", stderr);
        assert_eq!(
            diags.len(),
            2,
            "expected exactly 2 diagnostics (1 error + 1 warning), got: {diags:?}"
        );
        assert_eq!(diags[0].code, ERR_SLANG_SYNTAX);
        assert_eq!(diags[0].severity, ShaderDiagnosticSeverity::Error);
        assert_eq!(diags[0].file, "shaders/bad_syntax.slang");
        assert_eq!(diags[0].line, Some(3));
        assert!(
            diags[0].message.contains("unexpected token")
                && diags[0].message.contains("unexpected '@'"),
            "unexpected error message: {:?}",
            diags[0].message
        );
        assert_eq!(diags[1].code, ERR_SLANG_SYNTAX);
        assert_eq!(diags[1].severity, ShaderDiagnosticSeverity::Warning);
        assert_eq!(diags[1].file, "shaders/bad_syntax.slang");
        assert_eq!(diags[1].line, Some(7));
        assert!(diags[1].message.contains("unused variable"));

        // 2. Internal file (`hlsl.meta.slang`) error followed by `note:` stack pointing back to
        //    the user's `canonical_path`: must emit ONE diagnostic attributed to user file + line
        //    without misclassifying `note:` frames as separate errors.
        let meta_stderr = r#"error[E41400]: static assertion failed
--> hlsl.meta.slang:1394:18
 | static assertion failed, WGSL comparison sampling (SampleCmp, GatherCmp) needs a depth texture: declare the texture as DepthTexture2D, DepthTexture2DArray, DepthTextureCube or DepthTextureCubeArray
-'
note: see call to '__wgsl_check_compare_texture'
--> hlsl.meta.slang:3559:51
-'
note: see call to '_Texture.SampleCmpLevelZero'
  --> /tmp/tethys_slangc_12345_0/shader.slang:87:47
   |
87 | return shadow_map_array.SampleCmpLevelZero(shadow_sampler, float3(uv, float(layer)), depth_ref);
   |                                           ^
---'
note: see call to 'tethys_sample_shadow_cmp'
  --> shaders/custom_tint.slang:17:51
   |
17 | float shadow_factor = tethys_sample_shadow_cmp(input.uv, 0, 0.5);
   |                                               ^
---'
"#;
        let meta_diags = parse_slangc_stderr("shaders/custom_tint.slang", meta_stderr);
        assert_eq!(
            meta_diags.len(),
            1,
            "note continuations must not spawn separate diagnostics: {meta_diags:?}"
        );
        assert_eq!(meta_diags[0].code, ERR_SLANG_SYNTAX);
        assert_eq!(meta_diags[0].severity, ShaderDiagnosticSeverity::Error);
        assert_eq!(meta_diags[0].file, "shaders/custom_tint.slang");
        assert_eq!(meta_diags[0].line, Some(17));
        assert!(
            meta_diags[0]
                .message
                .contains("WGSL comparison sampling (SampleCmp, GatherCmp) needs a depth texture"),
            "detail message should be preserved: {:?}",
            meta_diags[0].message
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn live_slangc_forward_mesh_shadow_cmp_reflects_depth_texture_2d_array_and_caches_syntax_err() {
        let require = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1");
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(err) if require => {
                panic!("TETHYS_REQUIRE_SLANG=1 but slangc discovery failed: {err:?}")
            }
            Err(_) => return,
        };

        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());

        let shadow_slang = r#"
struct VsOut {
    float4 clip_pos : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {
    VsOut o;
    float4 world_pos = mul(instance.model, float4(v.pos, 1.0));
    o.clip_pos = mul(frame.view_proj, world_pos);
    o.uv = v.uv0;
    return o;
}

[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {
    float shadow = tethys_sample_shadow_cmp(input.uv, 0, 0.5);
    return float4(material.albedo_color.rgb * shadow, 1.0);
}
"#;
        let art = compiler
            .compile(
                "shaders/live_shadow_cmp.slang",
                shadow_slang,
                ShaderPipelineProfile::ForwardMesh,
            )
            .expect("live slangc ForwardMesh shader calling tethys_sample_shadow_cmp must succeed");
        assert_eq!(art.spirv.first().copied(), Some(SPIRV_MAGIC));
        assert!(!art.wgsl.is_empty());

        let depth_binding = art
            .reflection
            .bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 5)
            .expect("binding (0, 5) shadow_map_array must be reflected");
        assert_eq!(
            depth_binding.kind,
            ReflectedBindingKind::TextureDepth2DArray,
            "binding (0, 5) must reflect as TextureDepth2DArray, got: {depth_binding:?}"
        );
        let cmp_sampler = art
            .reflection
            .bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 6)
            .expect("binding (0, 6) shadow_sampler must be reflected");
        assert_eq!(
            cmp_sampler.kind,
            ReflectedBindingKind::SamplerComparison,
            "binding (0, 6) must reflect as SamplerComparison, got: {cmp_sampler:?}"
        );

        // Verify live slangc syntax error returns structured ERR_SLANG_SYNTAX with exact file/line
        // AND is negatively cached in SlangShaderCache!
        let bad_syntax =
            "struct VsOut {\n    float4 clip_pos : SV_Position;\n    INVALID_TOKEN @@@ ;\n};\n";
        let cache_len_before = compiler.cache().len();
        let diags = compiler
            .compile(
                "shaders/live_bad_syntax.slang",
                bad_syntax,
                ShaderPipelineProfile::ForwardMesh,
            )
            .expect_err("invalid syntax must fail");
        assert!(
            diags.iter().any(|d| {
                d.code == ERR_SLANG_SYNTAX
                    && d.file == "shaders/live_bad_syntax.slang"
                    && d.line == Some(3)
            }),
            "expected ERR_SLANG_SYNTAX at shaders/live_bad_syntax.slang:3, got: {diags:?}"
        );
        assert_eq!(
            compiler.cache().len(),
            cache_len_before + 1,
            "structured slangc syntax error must be negatively cached"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn live_slangc_compiles_forward_mesh_and_compute_shaders_when_installed() {
        let require = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1");
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(err) if require => {
                panic!("TETHYS_REQUIRE_SLANG=1 but slangc discovery failed: {err:?}")
            }
            Err(_) => return,
        };

        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());

        let forward_slang = r#"
struct VsOut {
    float4 clip_pos : SV_Position;
};

[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {
    VsOut o;
    float4 world_pos = mul(instance.model, float4(v.pos, 1.0));
    o.clip_pos = mul(frame.view_proj, world_pos);
    return o;
}

[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {
    return float4(material.albedo_color.rgb, 1.0);
}
"#;
        let fwd_art = compiler
            .compile(
                "shaders/live_forward.slang",
                forward_slang,
                ShaderPipelineProfile::ForwardMesh,
            )
            .expect("live slangc ForwardMesh compile must succeed");
        assert_eq!(fwd_art.spirv.first().copied(), Some(SPIRV_MAGIC));
        assert!(!fwd_art.wgsl.is_empty());

        let compute_slang = r#"
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_buf;

[shader("compute")]
[numthreads(8, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    out_buf[tid.x] = tid.x;
}
"#;
        let cs_art = compiler
            .compile(
                "shaders/live_compute.slang",
                compute_slang,
                ShaderPipelineProfile::Compute,
            )
            .expect("live slangc Compute compile must succeed");
        assert_eq!(cs_art.spirv.first().copied(), Some(SPIRV_MAGIC));
        assert!(!cs_art.wgsl.is_empty());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn depfile_parser_handles_continuations_escaped_spaces_and_rejects_external_deps() {
        use std::path::Path;

        use crate::shader::compiler::{parse_makefile_depfile, verify_hermetic_depfile_content};

        // 1. Normal single-input depfile passes.
        let base_dir = Path::new("/tmp/tethys_dep_unit");
        let allowed = base_dir.join("shader.slang");
        let normal = "/tmp/tethys_dep_unit/shader.spv: /tmp/tethys_dep_unit/shader.slang\n";
        assert_eq!(
            parse_makefile_depfile(normal).expect("parse normal depfile"),
            vec!["/tmp/tethys_dep_unit/shader.slang".to_owned()]
        );
        verify_hermetic_depfile_content("shaders/ok.slang", normal, base_dir, &allowed)
            .expect("single allowed input must pass hermeticity check");

        // 2. Multi-line `\<LF>` and `\<CRLF>` continuations + escaped spaces `\ ` parse cleanly.
        let escaped_base = Path::new("/tmp/tethys unit dir");
        let escaped_allowed = escaped_base.join("shader.slang");
        let multiline_only_allowed =
            "/tmp/tethys\\ unit\\ dir/shader.spv: \\\n  /tmp/tethys\\ unit\\ dir/shader.slang\r\n";
        assert_eq!(
            parse_makefile_depfile(multiline_only_allowed).expect("parse multiline depfile"),
            vec!["/tmp/tethys unit dir/shader.slang".to_owned()]
        );
        verify_hermetic_depfile_content(
            "shaders/ok_spaces.slang",
            multiline_only_allowed,
            escaped_base,
            &escaped_allowed,
        )
        .expect("single allowed input with escaped spaces and continuation must pass");

        // 3. Multi-line continuation with an extra external dependency (with escaped spaces)
        //    must be rejected with ERR_SLANG_INCLUDE_FORBIDDEN.
        let with_extra = concat!(
            "/tmp/tethys_dep_unit/shader.spv: \\\n",
            "  /tmp/tethys_dep_unit/shader.slang \\\r\n",
            "  /etc/secret\\ dir/helper.slang\n",
        );
        assert_eq!(
            parse_makefile_depfile(with_extra).expect("parse multi-dep depfile"),
            vec![
                "/tmp/tethys_dep_unit/shader.slang".to_owned(),
                "/etc/secret dir/helper.slang".to_owned(),
            ]
        );
        let err =
            verify_hermetic_depfile_content("shaders/escape.slang", with_extra, base_dir, &allowed)
                .expect_err("extra external dep must be rejected");
        match err {
            SlangBackendError::Diagnostics(diags) => {
                assert_eq!(diags.len(), 1);
                assert_eq!(diags[0].code, ERR_SLANG_INCLUDE_FORBIDDEN);
                assert_eq!(diags[0].severity, ShaderDiagnosticSeverity::Error);
                assert_eq!(diags[0].file, "shaders/escape.slang");
                assert_eq!(diags[0].line, None);
                assert!(
                    diags[0].message.contains("/etc/secret dir/helper.slang"),
                    "diagnostic should name the offending external dependency: {:?}",
                    diags[0]
                );
            }
            other => panic!("expected Diagnostics(ERR_SLANG_INCLUDE_FORBIDDEN), got: {other:?}"),
        }

        // 4. Malformed depfile fails closed as transient Infra error.
        let malformed_err = verify_hermetic_depfile_content(
            "shaders/malformed.slang",
            "no colon separator here\n",
            base_dir,
            &allowed,
        )
        .expect_err("malformed depfile must fail closed");
        assert!(
            matches!(malformed_err, SlangBackendError::Infra(_)),
            "expected Infra error on malformed depfile, got: {malformed_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn live_slangc_rejects_macro_pasted_external_include_and_import_via_depfile() {
        let require = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1");
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(err) if require => {
                panic!("TETHYS_REQUIRE_SLANG=1 but slangc discovery failed: {err:?}")
            }
            Err(_) => return,
        };

        // Place real helper `.slang` files in a separate temp directory whose path includes spaces
        // to simultaneously exercise `slangc -depfile` escaped-space parsing against real slangc.
        let ext_dir = crate::shader::compiler::ScopedTempDir::create("tethys ext helper")
            .expect("create separate external temp dir");
        let helper_inc = ext_dir.path().join("helper_inc.slang");
        let helper_imp = ext_dir.path().join("helper_imp.slang");
        std::fs::write(
            &helper_inc,
            "implementing shader;\nstatic const uint SECRET_INC = 7u;\n",
        )
        .expect("write helper_inc.slang");
        std::fs::write(&helper_imp, "static const uint SECRET_IMP = 9u;\n")
            .expect("write helper_imp.slang");

        let helper_inc_str = helper_inc.to_string_lossy().replace('\\', "/");
        let helper_imp_str = helper_imp.to_string_lossy().replace('\\', "/");

        let macro_include_src = format!(
            r#"#define CAT(a, b) a##b
CAT(__inc, lude) "{helper_inc_str}";
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_buf;

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {{
    out_buf[tid.x] = SECRET_INC;
}}
"#
        );
        let macro_import_src = format!(
            r#"#define CAT(a, b) a##b
CAT(imp, ort) "{helper_imp_str}";
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_buf;

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {{
    out_buf[tid.x] = SECRET_IMP;
}}
"#
        );

        // Both shaders must slip past the lexical pre-scanner so ground-truth `-depfile`
        // enforcement is proven against real Khronos `slangc`.
        assert!(
            scan_slang_core_portability("shaders/macro_include.slang", &macro_include_src)
                .is_empty(),
            "CAT(__inc, lude) must bypass lexical pre-scanner to exercise -depfile enforcement"
        );
        assert!(
            scan_slang_core_portability("shaders/macro_import.slang", &macro_import_src).is_empty(),
            "CAT(imp, ort) must bypass lexical pre-scanner to exercise -depfile enforcement"
        );

        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());

        let inc_err = compiler
            .compile(
                "shaders/macro_include.slang",
                &macro_include_src,
                ShaderPipelineProfile::Compute,
            )
            .expect_err("macro-pasted __include of external file must be rejected by -depfile");
        assert!(
            inc_err.iter().any(|d| {
                d.code == ERR_SLANG_INCLUDE_FORBIDDEN
                    && d.severity == ShaderDiagnosticSeverity::Error
                    && d.file == "shaders/macro_include.slang"
                    && d.line.is_none()
            }),
            "expected ERR_SLANG_INCLUDE_FORBIDDEN for CAT(__inc, lude), got: {inc_err:?}"
        );

        let imp_err = compiler
            .compile(
                "shaders/macro_import.slang",
                &macro_import_src,
                ShaderPipelineProfile::Compute,
            )
            .expect_err("macro-pasted import of external file must be rejected by -depfile");
        assert!(
            imp_err.iter().any(|d| {
                d.code == ERR_SLANG_INCLUDE_FORBIDDEN
                    && d.severity == ShaderDiagnosticSeverity::Error
                    && d.file == "shaders/macro_import.slang"
                    && d.line.is_none()
            }),
            "expected ERR_SLANG_INCLUDE_FORBIDDEN for CAT(imp, ort), got: {imp_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn unlocated_slangc_io_error_classifies_as_infra_and_from_path_checks_exit_status() {
        let io_stderr = "slangc: error: failed to write output: No space left on device\n";

        // 1. `parse_slangc_stderr` must NOT synthesize a diagnostic for unlocated tool/I/O errors.
        let parsed = parse_slangc_stderr("shaders/io_fail.slang", io_stderr);
        assert!(
            parsed.is_empty(),
            "unlocated slangc tool/I/O error must parse to empty Vec, got: {parsed:?}"
        );

        // 2. `classify_slangc_failure` must return `SlangBackendError::Infra` so it is never cached.
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt as _;

            let output = std::process::Output {
                status: std::process::ExitStatus::from_raw(1 << 8),
                stdout: Vec::new(),
                stderr: io_stderr.as_bytes().to_vec(),
            };
            let classified = LibSlangCliBackend::classify_slangc_failure(
                "shaders/io_fail.slang",
                "SPIR-V",
                &output,
            );
            match classified {
                SlangBackendError::Infra(diag) => {
                    assert_eq!(diag.code, ERR_SLANG_COMPILE);
                    assert_eq!(diag.file, "shaders/io_fail.slang");
                    assert_eq!(diag.line, None);
                    assert!(
                        diag.message.contains("No space left on device"),
                        "Infra diagnostic should preserve raw stderr detail: {diag:?}"
                    );
                }
                other => {
                    panic!(
                        "expected SlangBackendError::Infra for unlocated I/O error, got: {other:?}"
                    )
                }
            }

            // 3. `LibSlangCliBackend::from_path` must reject a binary that exits non-zero.
            let false_bin = [
                std::path::Path::new("/bin/false"),
                std::path::Path::new("/usr/bin/false"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .expect("expected /bin/false or /usr/bin/false on unix host");
            let err = LibSlangCliBackend::from_path(false_bin.to_path_buf())
                .expect_err("from_path must fail when `slangc -v` exits non-zero");
            assert_eq!(err.code, ERR_SLANG_COMPILE);
            assert!(
                err.message.contains("exited with"),
                "expected exit status diagnostic from from_path, got: {err:?}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn live_slangc_builtin_t18_shaders_validate_dual_spirv_wgsl_and_match_checked_in_wgsl_parity() {
        use std::path::Path;
        use std::process::Command;

        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let require = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1");
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(err) if require => {
                panic!("TETHYS_REQUIRE_SLANG=1 but slangc discovery failed: {err:?}")
            }
            Err(_) => return,
        };

        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let slang_dir = crate_dir.join("shaders").join("slang");
        let generated_dir = crate_dir.join("src").join("shaders").join("generated");

        let mut slang_files: Vec<String> = std::fs::read_dir(&slang_dir)
            .expect("read crates/tethys-render/shaders/slang")
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                if path.extension().and_then(|e| e.to_str()) == Some("slang") {
                    path.file_stem().and_then(|s| s.to_str()).map(str::to_owned)
                } else {
                    None
                }
            })
            .collect();
        slang_files.sort();
        assert_eq!(
            slang_files,
            vec![
                "bloom_downsample".to_owned(),
                "bloom_upsample".to_owned(),
                "dof_bokeh".to_owned(),
                "dof_coc".to_owned(),
                "gi3d_probe_debug".to_owned(),
                "gi3d_probe_update".to_owned(),
                "lighting_audit".to_owned(),
                "pixel_art_aa".to_owned(),
                "post_tonemap".to_owned(),
                "prepass_mesh".to_owned(),
                "prepass_sprite".to_owned(),
                "rc2d_cascade".to_owned(),
                "rc2d_jfa_distance".to_owned(),
                "rc2d_jfa_seed".to_owned(),
                "rc2d_jfa_step".to_owned(),
                "rc2d_scene_mesh".to_owned(),
                "rc2d_scene_sprite".to_owned(),
                "sdsm_build_cascades".to_owned(),
                "sdsm_depth_reduce".to_owned(),
                "tsr_resolve".to_owned(),
                "tsr_sharpen".to_owned(),
            ],
            "all twenty-one canonical T-18 + T-19 + T-20 + T-21 + T-22 Slang-Core shaders must be present"
        );

        let temp_dir = crate::shader::compiler::ScopedTempDir::create("tethys_t18_slang_parity")
            .expect("create temp dir for slang parity");

        for stem in &slang_files {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let checked_in_wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let canonical_rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");

            let slang_src = std::fs::read_to_string(&slang_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", slang_path.display()));
            let scan_diags = scan_slang_core_portability(&canonical_rel, &slang_src);
            assert!(
                scan_diags.is_empty(),
                "Slang-Core portability pre-scan failed for {canonical_rel}: {scan_diags:?}"
            );

            let out_wgsl = temp_dir.path().join(format!("{stem}.wgsl"));
            let out_spv = temp_dir.path().join(format!("{stem}.spv"));

            let wgsl_status = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("run slangc for WGSL");
            assert!(
                wgsl_status.status.success(),
                "slangc WGSL compile failed for {stem}: {}",
                String::from_utf8_lossy(&wgsl_status.stderr)
            );

            let spv_status = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args([
                    "-target",
                    "spirv",
                    "-emit-spirv-directly",
                    "-fvk-use-entrypoint-name",
                    "-matrix-layout-column-major",
                    "-o",
                ])
                .arg(&out_spv)
                .output()
                .expect("run slangc for SPIR-V");
            assert!(
                spv_status.status.success(),
                "slangc SPIR-V compile failed for {stem}: {}",
                String::from_utf8_lossy(&spv_status.stderr)
            );

            let compiled_wgsl = std::fs::read_to_string(&out_wgsl).expect("read compiled WGSL");
            let checked_in_wgsl =
                std::fs::read_to_string(&checked_in_wgsl_path).unwrap_or_else(|e| {
                    panic!(
                        "missing checked-in generated WGSL {}: {e}",
                        checked_in_wgsl_path.display()
                    )
                });
            assert_eq!(
                normalize_shader_line_endings(&compiled_wgsl),
                normalize_shader_line_endings(&checked_in_wgsl),
                "checked-in generated WGSL {} drifted from live slangc output for {stem}.slang",
                checked_in_wgsl_path.display()
            );

            // Validate BOTH WGSL and SPIR-V strictly through naga 25 (`ValidationFlags::all()`, `Capabilities::empty()`).
            let wgsl_mod = naga::front::wgsl::parse_str(&compiled_wgsl).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL parse failed for {stem}: {}",
                    e.emit_to_string(&compiled_wgsl)
                )
            });
            let mut wgsl_validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            wgsl_validator.validate(&wgsl_mod).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL Capabilities::empty() validation failed for {stem}: {}",
                    e.emit_to_string(&compiled_wgsl)
                )
            });

            let spv_bytes = std::fs::read(&out_spv).expect("read compiled SPIR-V");
            assert!(spv_bytes.len() >= 4 && spv_bytes.len() % 4 == 0);
            let spv_mod =
                naga::front::spv::parse_u8_slice(&spv_bytes, &naga::front::spv::Options::default())
                    .unwrap_or_else(|e| panic!("naga SPIR-V parse failed for {stem}: {e}"));
            let mut spv_validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            spv_validator.validate(&spv_mod).unwrap_or_else(|e| {
                panic!(
                    "naga SPIR-V Capabilities::empty() validation failed for {stem}: {}",
                    e.emit_to_string("")
                )
            });
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod lavapipe_gpu_tests {
    use std::collections::BTreeSet;

    use tethys_assets::{CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex};
    use tethys_core::Handle;
    use tethys_ecs::EntityId;
    use tethys_sim::{GlobalTransform3D, WorldProfile};

    use super::*;
    use crate::error::RenderErrorCode;
    use crate::pipeline::ForwardPlusPipeline;
    use crate::presentation::{
        ExtractedEntity, PresentationFrame, RenderEnvironment, RenderMaterial,
    };
    use crate::resource::RenderProfile;
    use crate::rhi::{OffscreenTarget, blake3_rgba8_digest};
    use crate::scene::{CameraProjectionMode, GpuResourceRegistry, RenderCamera};
    use crate::screenshot::DebugView;

    fn make_fullscreen_quad_mesh() -> CookedMesh {
        CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    CookedVertex {
                        pos: [-2.0, -2.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 1.0],
                        joints: None,
                        weights: None,
                    },
                    CookedVertex {
                        pos: [2.0, -2.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [1.0, 1.0],
                        joints: None,
                        weights: None,
                    },
                    CookedVertex {
                        pos: [2.0, 2.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [1.0, 0.0],
                        joints: None,
                        weights: None,
                    },
                    CookedVertex {
                        pos: [-2.0, 2.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 0.0],
                        joints: None,
                        weights: None,
                    },
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 6,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-2.0, -2.0, 0.0],
            bounds_max: [2.0, 2.0, 0.0],
        }
    }

    fn make_frame(
        mesh: Handle<crate::presentation::MeshTag>,
        material: Handle<crate::presentation::MaterialTag>,
    ) -> PresentationFrame {
        PresentationFrame {
            tick: 1,
            prev_tick: 0,
            alpha: 0.0,
            reset_history: true,
            profile: WorldProfile::Full3D,
            physics_plane: tethys_sim::PhysicsPlane::XY,
            viewport: [32.0, 32.0],
            render_profile: RenderProfile::IndieStandard,
            debug_view: DebugView::Final,
            scale_factor: 1.0,
            camera: RenderCamera {
                position: [0.0, 0.0, 3.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 50.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: 60.0_f32.to_radians(),
                },
            },
            prev_camera: None,
            environment: RenderEnvironment {
                ambient_color: [1.0, 1.0, 1.0],
                ambient_intensity: 0.5,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            },
            directional_light: None,
            punctual_lights: Vec::new(),
            entities: vec![ExtractedEntity {
                entity: EntityId {
                    index: 1,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                mesh_handle: mesh,
                material_handle: material,
                sdf_handle: Handle::INVALID,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            }],
            sprite_cards: Vec::new(),
            joint_palettes: Vec::new(),
            prev_joint_palettes: Vec::new(),
            temporal_frame_index: 0,
            ui_primitives: Vec::new(),
            ui_visuals: BTreeMap::new(),
            audio_commands: Vec::new(),
            static_colliders_3d: None,
        }
    }

    fn make_solid_artifact(path: &str, rgb: [f32; 3]) -> CompiledShaderArtifact {
        let wgsl = solid_color_forward_wgsl(rgb);
        let content_hash = blake3::hash(wgsl.as_bytes()).to_hex().to_string();
        CompiledShaderArtifact {
            path: path.to_owned(),
            content_hash,
            profile: ShaderPipelineProfile::ForwardMesh,
            spirv: Vec::new(),
            wgsl,
            reflection: minimal_forward_mesh_reflection(),
        }
    }

    #[test]
    fn transactional_error_scope_rollback_preserves_previous_generation_and_pipeline() {
        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut pipeline =
            ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("init pipeline");
        let target = OffscreenTarget::new(&dev, 32, 32, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create target");

        let mesh = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "quad",
                &make_fullscreen_quad_mesh(),
            )
            .expect("upload quad");

        // 1. Stage valid gen-1 custom shader (bright red).
        let valid_v1 = make_solid_artifact("shaders/hero.slang", [0.95, 0.05, 0.05]);
        let (handle, gen1) = pipeline
            .stage_and_hot_reload_custom_shader(&dev, &mut registry, &valid_v1)
            .expect("valid v1 must stage cleanly");
        assert_eq!(gen1, 1);
        assert_eq!(
            registry.custom_shader_generation("shaders/hero.slang"),
            Some(1)
        );
        assert_eq!(pipeline.custom_pipeline_cache_len(), 1);

        let mat = registry
            .register_material(RenderMaterial {
                custom_shader: Some(handle),
                ..RenderMaterial::default()
            })
            .expect("register material");
        let frame = make_frame(mesh, mat);
        pipeline
            .render_offscreen(&dev, &registry, &frame, &target)
            .expect("render gen 1");
        let pixels_gen1 = target.readback_rgba8(&dev).expect("readback gen 1");
        let digest_gen1 = blake3_rgba8_digest(&pixels_gen1);

        // 2. Attempt hot-reload with invalid WGSL -> MUST fail with ErrRenderShaderCompile
        //    AND leave gen 1 shader + pipeline 100% intact!
        let mut invalid_v2 = valid_v1.clone();
        invalid_v2.content_hash = "bad_hash_v2".to_owned();
        invalid_v2.wgsl = "this is not valid wgsl syntax !!!".to_owned();
        let err = pipeline
            .stage_and_hot_reload_custom_shader(&dev, &mut registry, &invalid_v2)
            .expect_err("invalid WGSL must be rejected by transactional wgpu error scope");
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderShaderCompile);

        assert_eq!(
            registry.custom_shader_handle("shaders/hero.slang"),
            Some(handle)
        );
        assert_eq!(
            registry.custom_shader_generation("shaders/hero.slang"),
            Some(1)
        );
        assert_eq!(
            registry
                .custom_shader(handle)
                .map(|s| s.content_hash.as_str()),
            Some(valid_v1.content_hash.as_str())
        );
        assert_eq!(pipeline.custom_pipeline_cache_len(), 1);

        // Re-rendering after failed reload must produce bit-identical gen 1 pixels!
        pipeline
            .render_offscreen(&dev, &registry, &frame, &target)
            .expect("render after rollback");
        let pixels_after = target
            .readback_rgba8(&dev)
            .expect("readback after rollback");
        assert_eq!(blake3_rgba8_digest(&pixels_after), digest_gen1);
    }

    #[test]
    fn zero_leak_o1_pipeline_cache_overwrite_across_six_hot_reloads() {
        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut pipeline =
            ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("init pipeline");
        let target = OffscreenTarget::new(&dev, 32, 32, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create target");

        let mesh = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "quad",
                &make_fullscreen_quad_mesh(),
            )
            .expect("upload quad");

        let colors: [[f32; 3]; 6] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ];

        let mut shader_handle: Option<Handle<ShaderTag>> = None;
        let mut mat_handle = None;
        let mut digests: BTreeSet<[u8; 32]> = BTreeSet::new();

        for (idx, rgb) in colors.iter().enumerate() {
            let expected_gen = (idx as u32) + 1;
            let artifact = make_solid_artifact("shaders/cycle.slang", *rgb);
            let (handle, generation) = pipeline
                .stage_and_hot_reload_custom_shader(&dev, &mut registry, &artifact)
                .expect("stage reload");
            assert_eq!(generation, expected_gen);
            if let Some(prev) = shader_handle {
                assert_eq!(handle, prev, "hot-reload must preserve Handle<ShaderTag>");
            } else {
                shader_handle = Some(handle);
                mat_handle = Some(
                    registry
                        .register_material(RenderMaterial {
                            custom_shader: Some(handle),
                            ..RenderMaterial::default()
                        })
                        .expect("register material"),
                );
            }

            let frame = make_frame(mesh, mat_handle.expect("material handle"));
            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render reloaded revision");

            assert_eq!(
                pipeline.custom_pipeline_cache_len(),
                1,
                "custom pipeline cache must stay O(1) at 1 entry across hot-reload {expected_gen}"
            );

            let rgba = target.readback_rgba8(&dev).expect("readback");
            digests.insert(blake3_rgba8_digest(&rgba));
        }

        assert_eq!(
            digests.len(),
            colors.len(),
            "every hot-reloaded shader revision must visibly change rendered pixels"
        );
    }

    #[test]
    fn custom_shader_none_and_unresolved_handle_fall_back_cleanly_to_builtin_pipeline() {
        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut pipeline =
            ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("init pipeline");
        let target = OffscreenTarget::new(&dev, 32, 32, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create target");

        let mesh = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "quad",
                &make_fullscreen_quad_mesh(),
            )
            .expect("upload quad");

        // 1. `custom_shader: None`
        let mat_none = registry
            .register_material(RenderMaterial {
                albedo_color: [0.8, 0.4, 0.2, 1.0],
                custom_shader: None,
                ..RenderMaterial::default()
            })
            .expect("register default material");
        let frame_none = make_frame(mesh, mat_none);
        pipeline
            .render_offscreen(&dev, &registry, &frame_none, &target)
            .expect("render with custom_shader=None");
        let digest_none = blake3_rgba8_digest(&target.readback_rgba8(&dev).expect("readback none"));

        // 2. `custom_shader: Some(unloaded_handle)` -> must fall back to built-in Forward+ identically!
        let missing_handle = Handle::<ShaderTag>::new(99, 1).expect("valid synthetic handle");
        let mat_missing = registry
            .register_material(RenderMaterial {
                albedo_color: [0.8, 0.4, 0.2, 1.0],
                custom_shader: Some(missing_handle),
                ..RenderMaterial::default()
            })
            .expect("register missing-shader material");
        let frame_missing = make_frame(mesh, mat_missing);
        pipeline
            .render_offscreen(&dev, &registry, &frame_missing, &target)
            .expect("render with unresolved custom_shader handle must fall back cleanly");
        let digest_missing =
            blake3_rgba8_digest(&target.readback_rgba8(&dev).expect("readback missing"));

        assert_eq!(digest_none, digest_missing);
        assert_eq!(pipeline.custom_pipeline_cache_len(), 0);
    }

    #[cfg(feature = "slang-compiler")]
    #[test]
    fn identical_source_under_distinct_paths_cache_hits_and_registers_distinct_handles() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };

        struct ForwardMockBackend {
            calls: AtomicUsize,
            spirv: Vec<u32>,
            wgsl: String,
        }
        impl SlangCompilerBackend for ForwardMockBackend {
            fn version_fingerprint(&self) -> &str {
                "fwd-path-stamp-mock:1.0"
            }

            fn compile_slang_source(
                &self,
                _canonical_path: &str,
                _composed_source: &str,
                _profile: ShaderPipelineProfile,
            ) -> Result<RawSlangCompileOutput, SlangBackendError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(RawSlangCompileOutput {
                    spirv: self.spirv.clone(),
                    wgsl: self.wgsl.clone(),
                    reflection_json: None,
                })
            }
        }

        let backend = ForwardMockBackend {
            calls: AtomicUsize::new(0),
            spirv: compiler_tests::build_minimal_spirv_forward_mesh(),
            wgsl: compiler_tests::MINIMAL_MATCHING_FORWARD_WGSL.to_owned(),
        };
        let mut compiler = SlangShaderCompiler::new(backend, SlangShaderCache::new_in_memory());
        let shared_src = "[shader(\"vertex\")] void vs_forward_mesh() {}\n[shader(\"fragment\")] void fs_forward_opaque() {}";

        let art_a = compiler
            .compile(
                "shaders/a.slang",
                shared_src,
                ShaderPipelineProfile::ForwardMesh,
            )
            .expect("compile shaders/a.slang");
        let art_b = compiler
            .compile(
                "shaders/b.slang",
                shared_src,
                ShaderPipelineProfile::ForwardMesh,
            )
            .expect("compile shaders/b.slang (cache hit)");

        assert_eq!(compiler.backend().calls.load(Ordering::SeqCst), 1);
        assert_eq!(art_a.path, "shaders/a.slang");
        assert_eq!(art_b.path, "shaders/b.slang");

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut pipeline =
            ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("init pipeline");

        let (handle_a, gen_a) = pipeline
            .stage_and_hot_reload_custom_shader(&dev, &mut registry, &art_a)
            .expect("register shaders/a.slang");
        let (handle_b, gen_b) = pipeline
            .stage_and_hot_reload_custom_shader(&dev, &mut registry, &art_b)
            .expect("register shaders/b.slang");

        assert_ne!(
            handle_a, handle_b,
            "byte-identical source under distinct paths must register distinct Handle<ShaderTag> entries"
        );
        assert_eq!(gen_a, 1);
        assert_eq!(gen_b, 1);
        assert_eq!(
            registry.custom_shader_handle("shaders/a.slang"),
            Some(handle_a)
        );
        assert_eq!(
            registry.custom_shader_handle("shaders/b.slang"),
            Some(handle_b)
        );
    }

    #[test]
    fn unloaded_custom_shader_pipelines_are_pruned_across_unload_reregister_cycles() {
        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut pipeline =
            ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("init pipeline");
        let target = OffscreenTarget::new(&dev, 32, 32, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create target");

        let mesh = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "quad",
                &make_fullscreen_quad_mesh(),
            )
            .expect("upload quad");

        // 1. Register v1 (red) -> render
        let art_v1 = make_solid_artifact("shaders/unload_cycle.slang", [1.0, 0.0, 0.0]);
        let (handle_1, _) = pipeline
            .stage_and_hot_reload_custom_shader(&dev, &mut registry, &art_v1)
            .expect("stage v1");
        let mat_1 = registry
            .register_material(RenderMaterial {
                custom_shader: Some(handle_1),
                ..RenderMaterial::default()
            })
            .expect("register mat 1");
        pipeline
            .render_offscreen(&dev, &registry, &make_frame(mesh, mat_1), &target)
            .expect("render v1");
        assert_eq!(pipeline.custom_pipeline_cache_len(), 1);

        // 2. Unload handle_1 directly in registry, then re-register same path (gets fresh handle_2)
        //    and render -> orphaned handle_1 pipeline must be pruned immediately!
        assert!(registry.unload_custom_shader(handle_1));
        let art_v2 = make_solid_artifact("shaders/unload_cycle.slang", [0.0, 1.0, 0.0]);
        let (handle_2, _) = pipeline
            .stage_and_hot_reload_custom_shader(&dev, &mut registry, &art_v2)
            .expect("re-register v2");
        assert_ne!(handle_1, handle_2);

        let mat_2 = registry
            .register_material(RenderMaterial {
                custom_shader: Some(handle_2),
                ..RenderMaterial::default()
            })
            .expect("register mat 2");
        pipeline
            .render_offscreen(&dev, &registry, &make_frame(mesh, mat_2), &target)
            .expect("render v2");
        assert_eq!(
            pipeline.custom_pipeline_cache_len(),
            1,
            "orphaned pipeline for unloaded handle_1 must be pruned on render"
        );

        // 3. Unload handle_2 by path and render with fallback material -> cache drops to 0!
        assert!(registry.unload_custom_shader_by_path("shaders/unload_cycle.slang"));
        pipeline
            .render_offscreen(&dev, &registry, &make_frame(mesh, mat_2), &target)
            .expect("render after unload falls back cleanly");
        assert_eq!(
            pipeline.custom_pipeline_cache_len(),
            0,
            "unloaded custom shader pipeline must be pruned even when no custom shaders remain active"
        );
    }
}
