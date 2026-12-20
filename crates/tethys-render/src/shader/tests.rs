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
            ) -> Result<RawSlangCompileOutput, Vec<ShaderDiagnostic>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if composed_source.contains("TRIGGER_BACKEND_ERROR") {
                    return Err(vec![ShaderDiagnostic::error(
                        ERR_SLANG_SYNTAX,
                        canonical_path,
                        Some(1),
                        "mock syntax error",
                        None,
                    )]);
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
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                flipbook: None,
                animation_pose: None,
            }],
            sprite_cards: Vec::new(),
            joint_palettes: Vec::new(),
            ui_primitives: Vec::new(),
            ui_visuals: BTreeMap::new(),
            audio_commands: Vec::new(),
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
}
