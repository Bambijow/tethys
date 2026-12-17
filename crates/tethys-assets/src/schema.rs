//! Embedded Draft 2020-12 JSON Schemas (`MANIFEST_JSON_SCHEMA` and `IMPORT_OPTIONS_JSON_SCHEMA`)
//! and pure-Rust deterministic validators.

use serde_json::{Map, Value};

use crate::error::{AssetError, AssetResult};
use crate::options::{
    MAX_VHACD_HULLS_LIMIT, MIN_IMPORT_SCALE_OVERRIDE, normalize_and_validate_asset_path,
    validate_symbol_identifier,
};

/// Official JSON Schema Draft 2020-12 meta-schema URI.
pub const DRAFT_2020_12_SCHEMA_URI: &str = "https://json-schema.org/draft/2020-12/schema";

/// Embedded Draft 2020-12 JSON Schema for `AssetManifest` (`*.manifest.json`).
pub const MANIFEST_JSON_SCHEMA: &str = r##"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://tethys.engine/schemas/v1/asset_manifest.schema.json",
  "title": "Tethys Semantic Asset Manifest",
  "type": "object",
  "additionalProperties": false,
  "required": ["asset_id", "content_hash", "kind", "cook_quality"],
  "properties": {
    "asset_id": { "type": "string", "minLength": 1, "maxLength": 512 },
    "content_hash": {
      "type": "string",
      "pattern": "^b3_[0-9a-f]{16,64}$"
    },
    "kind": {
      "type": "string",
      "enum": ["mesh_static", "mesh_rigged", "sprite_atlas", "texture", "audio"]
    },
    "cook_quality": {
      "type": "string",
      "enum": ["preview", "final"]
    },
    "bounds_m": { "$ref": "#/$defs/bounds_3m" },
    "pivot": { "type": "string", "minLength": 1, "maxLength": 128 },
    "lods": {
      "type": "array",
      "maxItems": 4,
      "items": { "$ref": "#/$defs/lod_summary" }
    },
    "collider": { "$ref": "#/$defs/collider_manifest" },
    "materials": {
      "type": "array",
      "items": { "type": "string", "minLength": 1, "maxLength": 128 }
    },
    "skeleton": { "$ref": "#/$defs/skeleton_manifest" },
    "animations": {
      "type": "array",
      "items": { "$ref": "#/$defs/animation_manifest" }
    },
    "sprite": { "$ref": "#/$defs/sprite_manifest" },
    "texture": { "$ref": "#/$defs/texture_manifest" },
    "audio": { "$ref": "#/$defs/audio_manifest" },
    "cooked_artifacts": {
      "type": "object",
      "additionalProperties": { "type": "string", "minLength": 1, "maxLength": 512 }
    },
    "warnings": {
      "type": "array",
      "items": { "$ref": "#/$defs/asset_warning" }
    }
  },
  "$defs": {
    "vec3": {
      "type": "array",
      "minItems": 3,
      "maxItems": 3,
      "items": { "type": "number" }
    },
    "bounds_3m": {
      "type": "object",
      "additionalProperties": false,
      "required": ["min", "max", "size"],
      "properties": {
        "min": { "$ref": "#/$defs/vec3" },
        "max": { "$ref": "#/$defs/vec3" },
        "size": { "$ref": "#/$defs/vec3" }
      }
    },
    "lod_summary": {
      "type": "object",
      "additionalProperties": false,
      "required": ["level", "triangles"],
      "properties": {
        "level": { "type": "integer", "minimum": 0, "maximum": 3 },
        "triangles": { "type": "integer", "minimum": 0 }
      }
    },
    "collider_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["mode"],
      "properties": {
        "mode": {
          "type": "string",
          "enum": ["trimesh_static", "convex_hull", "compound_vhacd", "primitive_fit", "none"]
        },
        "shape": { "type": "string", "minLength": 1, "maxLength": 64 },
        "triangles": { "type": "integer", "minimum": 0 },
        "vertices": { "type": "integer", "minimum": 0 },
        "hull_count": { "type": "integer", "minimum": 1 },
        "volumetric_error_ratio": { "type": "number", "minimum": 0 },
        "half_extents_m": { "$ref": "#/$defs/vec3" },
        "radius_m": { "type": "number", "exclusiveMinimum": 0 },
        "half_height_m": { "type": "number", "minimum": 0 },
        "center_m": { "$ref": "#/$defs/vec3" }
      }
    },
    "skeleton_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["bone_count", "hierarchy_compact"],
      "properties": {
        "bone_count": { "type": "integer", "minimum": 1 },
        "bones": {
          "type": "array",
          "items": { "type": "string", "minLength": 1, "maxLength": 128 }
        },
        "sockets": {
          "type": "array",
          "items": { "type": "string", "minLength": 1, "maxLength": 128 }
        },
        "hierarchy_compact": { "type": "string", "minLength": 1 }
      }
    },
    "anim_marker": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "tick"],
      "properties": {
        "name": { "type": "string", "minLength": 1, "maxLength": 128 },
        "tick": { "type": "integer", "minimum": 0 }
      }
    },
    "animation_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "duration_s", "ticks_60hz", "loop"],
      "properties": {
        "name": { "type": "string", "minLength": 1, "maxLength": 128 },
        "duration_s": { "type": "number", "minimum": 0 },
        "ticks_60hz": { "type": "integer", "minimum": 0 },
        "loop": { "type": "boolean" },
        "markers": {
          "type": "array",
          "items": { "$ref": "#/$defs/anim_marker" }
        }
      }
    },
    "sprite_tag_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "frames", "duration_ms", "loop"],
      "properties": {
        "name": { "type": "string", "minLength": 1, "maxLength": 128 },
        "frames": { "type": "integer", "minimum": 1 },
        "duration_ms": { "type": "integer", "minimum": 0 },
        "loop": { "type": "boolean" }
      }
    },
    "sprite_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["atlas_width", "atlas_height", "frames"],
      "properties": {
        "atlas_width": { "type": "integer", "minimum": 1 },
        "atlas_height": { "type": "integer", "minimum": 1 },
        "frames": { "type": "integer", "minimum": 1 },
        "layers": {
          "type": "array",
          "items": { "type": "string", "minLength": 1, "maxLength": 128 }
        },
        "tags": {
          "type": "array",
          "items": { "$ref": "#/$defs/sprite_tag_manifest" }
        }
      }
    },
    "texture_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["width", "height", "color_space", "filter", "mip_levels", "supercompression"],
      "properties": {
        "width": { "type": "integer", "minimum": 1 },
        "height": { "type": "integer", "minimum": 1 },
        "color_space": { "type": "string", "enum": ["srgb", "linear"] },
        "filter": { "type": "string", "enum": ["linear", "nearest"] },
        "mip_levels": { "type": "integer", "minimum": 1 },
        "supercompression": { "type": "string", "enum": ["none", "zstd", "basis_lz"] }
      }
    },
    "audio_manifest": {
      "type": "object",
      "additionalProperties": false,
      "required": ["sample_rate", "channels", "duration_s", "encoding"],
      "properties": {
        "sample_rate": { "type": "integer", "minimum": 1 },
        "channels": { "type": "integer", "minimum": 1, "maximum": 8 },
        "duration_s": { "type": "number", "minimum": 0 },
        "encoding": { "type": "string", "enum": ["pcm16", "qoa"] },
        "loop_points": {
          "type": "array",
          "minItems": 2,
          "maxItems": 2,
          "items": { "type": "integer", "minimum": 0 }
        }
      }
    },
    "asset_warning": {
      "type": "object",
      "additionalProperties": false,
      "required": ["code", "message"],
      "properties": {
        "code": {
          "type": "string",
          "enum": [
            "EXTREME_SCALE",
            "OPEN_NON_MANIFOLD_WALL",
            "MISSING_NORMAL_MAP_ON_HD2D_SPRITE",
            "HIGH_TRIANGLE_DENSITY"
          ]
        },
        "message": { "type": "string", "minLength": 1 }
      }
    }
  }
}"##;

/// Embedded Draft 2020-12 JSON Schema for `<asset>.import.json` sidecar options.
pub const IMPORT_OPTIONS_JSON_SCHEMA: &str = r##"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://tethys.engine/schemas/v1/asset_import_options.schema.json",
  "title": "Tethys Asset Sidecar Import Options",
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "collider_mode": {
      "oneOf": [
        { "type": "null" },
        {
          "type": "string",
          "enum": ["trimesh_static", "convex_hull", "compound_vhacd", "primitive_fit", "none"]
        }
      ]
    },
    "scale_override": {
      "oneOf": [
        { "type": "null" },
        { "type": "number", "minimum": 0.000001 }
      ]
    },
    "color_space": {
      "oneOf": [
        { "type": "null" },
        { "type": "string", "enum": ["srgb", "linear"] }
      ]
    },
    "filter": {
      "oneOf": [
        { "type": "null" },
        { "type": "string", "enum": ["linear", "nearest"] }
      ]
    },
    "fast_preview": { "type": "boolean" },
    "vhacd_max_hulls": {
      "oneOf": [
        { "type": "null" },
        { "type": "integer", "minimum": 1, "maximum": 64 }
      ]
    },
    "project_profile": {
      "type": "string",
      "enum": ["Pure2D", "Side25D", "Hd2D", "Full3D", "pure_2d", "side_25d", "hd_2d", "full_3d"]
    }
  }
}"##;

/// Parses [`MANIFEST_JSON_SCHEMA`] into a [`serde_json::Value`].
pub fn manifest_json_schema_value() -> Value {
    serde_json::from_str(MANIFEST_JSON_SCHEMA).expect("embedded MANIFEST_JSON_SCHEMA is valid JSON")
}

/// Parses [`IMPORT_OPTIONS_JSON_SCHEMA`] into a [`serde_json::Value`].
pub fn import_options_json_schema_value() -> Value {
    serde_json::from_str(IMPORT_OPTIONS_JSON_SCHEMA)
        .expect("embedded IMPORT_OPTIONS_JSON_SCHEMA is valid JSON")
}

/// Validates a JSON [`Value`] against [`IMPORT_OPTIONS_JSON_SCHEMA`] rules.
pub fn validate_import_options_json(value: &Value) -> AssetResult<()> {
    let obj = expect_object(value, "")?;
    check_allowed_keys(
        obj,
        &[
            "collider_mode",
            "scale_override",
            "color_space",
            "filter",
            "fast_preview",
            "vhacd_max_hulls",
            "project_profile",
        ],
        "",
    )?;

    if let Some(v) = obj.get("collider_mode")
        && !v.is_null()
    {
        expect_enum_str(
            v,
            &[
                "trimesh_static",
                "convex_hull",
                "compound_vhacd",
                "primitive_fit",
                "none",
            ],
            "/collider_mode",
        )?;
    }
    if let Some(v) = obj.get("scale_override")
        && !v.is_null()
    {
        let f = expect_finite_f64(v, "/scale_override")?;
        if f < f64::from(MIN_IMPORT_SCALE_OVERRIDE) {
            return Err(AssetError::schema_violation(
                "/scale_override",
                format!("scale_override ({f}) must be >= {MIN_IMPORT_SCALE_OVERRIDE}"),
            ));
        }
    }
    if let Some(v) = obj.get("color_space")
        && !v.is_null()
    {
        expect_enum_str(v, &["srgb", "linear"], "/color_space")?;
    }
    if let Some(v) = obj.get("filter")
        && !v.is_null()
    {
        expect_enum_str(v, &["linear", "nearest"], "/filter")?;
    }
    if let Some(v) = obj.get("fast_preview") {
        expect_bool(v, "/fast_preview")?;
    }
    if let Some(v) = obj.get("vhacd_max_hulls")
        && !v.is_null()
    {
        let h = expect_u64_range(v, 1, u64::from(MAX_VHACD_HULLS_LIMIT), "/vhacd_max_hulls")?;
        let _ = h;
    }
    if let Some(v) = obj.get("project_profile") {
        expect_enum_str(
            v,
            &[
                "Pure2D", "Side25D", "Hd2D", "Full3D", "pure_2d", "side_25d", "hd_2d", "full_3d",
                "pure2d", "side25d", "hd2d", "full3d",
            ],
            "/project_profile",
        )?;
    }
    Ok(())
}

/// Pure-Rust deterministic Draft 2020-12 validator for `AssetManifest` JSON documents.
///
/// Enforces required fields, property types, enum sets, `additionalProperties: false` at every
/// nesting level, canonical asset paths, `"b3_<hex>"` content hashes, and symbol identifier bounds.
pub fn validate_manifest_json(value: &Value) -> AssetResult<()> {
    let obj = expect_object(value, "")?;

    check_allowed_keys(
        obj,
        &[
            "asset_id",
            "content_hash",
            "kind",
            "cook_quality",
            "bounds_m",
            "pivot",
            "lods",
            "collider",
            "materials",
            "skeleton",
            "animations",
            "sprite",
            "texture",
            "audio",
            "cooked_artifacts",
            "warnings",
        ],
        "",
    )?;

    for req in ["asset_id", "content_hash", "kind", "cook_quality"] {
        if !obj.contains_key(req) {
            return Err(AssetError::schema_violation(
                "",
                format!("missing required property '{req}'"),
            ));
        }
    }

    let asset_id = expect_str(&obj["asset_id"], "/asset_id")?;
    let norm_id = normalize_and_validate_asset_path(asset_id).map_err(|e| {
        AssetError::schema_violation("/asset_id", format!("invalid canonical asset_id: {e}"))
    })?;
    if norm_id != asset_id {
        return Err(AssetError::schema_violation(
            "/asset_id",
            format!("asset_id '{asset_id}' is not canonical (expected '{norm_id}')"),
        ));
    }

    let content_hash = expect_str(&obj["content_hash"], "/content_hash")?;
    if !is_valid_blake3_hash_tag(content_hash) {
        return Err(AssetError::schema_violation(
            "/content_hash",
            format!("content_hash '{content_hash}' must match '^b3_[0-9a-f]{{16,64}}$'"),
        ));
    }

    expect_enum_str(
        &obj["kind"],
        &[
            "mesh_static",
            "mesh_rigged",
            "sprite_atlas",
            "texture",
            "audio",
        ],
        "/kind",
    )?;
    expect_enum_str(&obj["cook_quality"], &["preview", "final"], "/cook_quality")?;

    if let Some(bounds_val) = obj.get("bounds_m") {
        let b_obj = expect_object(bounds_val, "/bounds_m")?;
        check_allowed_keys(b_obj, &["min", "max", "size"], "/bounds_m")?;
        check_required_keys(b_obj, &["min", "max", "size"], "/bounds_m")?;
        let min_v = expect_vec3(&b_obj["min"], "/bounds_m/min")?;
        let max_v = expect_vec3(&b_obj["max"], "/bounds_m/max")?;
        let size_v = expect_vec3(&b_obj["size"], "/bounds_m/size")?;
        for axis in 0..3 {
            if min_v[axis] > max_v[axis] {
                return Err(AssetError::schema_violation(
                    "/bounds_m",
                    format!(
                        "bounds_m min[{axis}] ({}) > max[{axis}] ({})",
                        min_v[axis], max_v[axis]
                    ),
                ));
            }
            if size_v[axis] < 0.0 {
                return Err(AssetError::schema_violation(
                    "/bounds_m/size",
                    "bounds_m size components must be >= 0",
                ));
            }
        }
    }

    if let Some(pivot_val) = obj.get("pivot") {
        let p = expect_str(pivot_val, "/pivot")?;
        validate_symbol_identifier(p)
            .map_err(|e| AssetError::schema_violation("/pivot", e.to_string()))?;
    }

    if let Some(lods_val) = obj.get("lods") {
        let arr = expect_array(lods_val, "/lods")?;
        if arr.len() > 4 {
            return Err(AssetError::schema_violation(
                "/lods",
                format!("lods array length ({}) exceeds maxItems 4", arr.len()),
            ));
        }
        for (i, item) in arr.iter().enumerate() {
            let path = format!("/lods/{i}");
            let l_obj = expect_object(item, &path)?;
            check_allowed_keys(l_obj, &["level", "triangles"], &path)?;
            check_required_keys(l_obj, &["level", "triangles"], &path)?;
            expect_u64_range(&l_obj["level"], 0, 3, &format!("{path}/level"))?;
            expect_u64_range(
                &l_obj["triangles"],
                0,
                u64::from(u32::MAX),
                &format!("{path}/triangles"),
            )?;
        }
    }

    if let Some(col_val) = obj.get("collider") {
        let c_obj = expect_object(col_val, "/collider")?;
        check_allowed_keys(
            c_obj,
            &[
                "mode",
                "shape",
                "triangles",
                "vertices",
                "hull_count",
                "volumetric_error_ratio",
                "half_extents_m",
                "radius_m",
                "half_height_m",
                "center_m",
            ],
            "/collider",
        )?;
        check_required_keys(c_obj, &["mode"], "/collider")?;
        expect_enum_str(
            &c_obj["mode"],
            &[
                "trimesh_static",
                "convex_hull",
                "compound_vhacd",
                "primitive_fit",
                "none",
            ],
            "/collider/mode",
        )?;
        if let Some(sh) = c_obj.get("shape") {
            let s = expect_str(sh, "/collider/shape")?;
            validate_symbol_identifier(s)
                .map_err(|e| AssetError::schema_violation("/collider/shape", e.to_string()))?;
        }
        if let Some(tri) = c_obj.get("triangles") {
            expect_u64_range(tri, 0, u64::from(u32::MAX), "/collider/triangles")?;
        }
        if let Some(v) = c_obj.get("vertices") {
            expect_u64_range(v, 0, u64::from(u32::MAX), "/collider/vertices")?;
        }
        if let Some(hc) = c_obj.get("hull_count") {
            expect_u64_range(hc, 1, u64::from(u32::MAX), "/collider/hull_count")?;
        }
        if let Some(err_r) = c_obj.get("volumetric_error_ratio") {
            let r = expect_finite_f64(err_r, "/collider/volumetric_error_ratio")?;
            if r < 0.0 {
                return Err(AssetError::schema_violation(
                    "/collider/volumetric_error_ratio",
                    "volumetric_error_ratio must be >= 0",
                ));
            }
        }
        if let Some(he) = c_obj.get("half_extents_m") {
            let extents = expect_vec3(he, "/collider/half_extents_m")?;
            if extents.iter().any(|&x| x <= 0.0) {
                return Err(AssetError::schema_violation(
                    "/collider/half_extents_m",
                    "half_extents_m components must be > 0",
                ));
            }
        }
        if let Some(rad) = c_obj.get("radius_m") {
            let r = expect_finite_f64(rad, "/collider/radius_m")?;
            if r <= 0.0 {
                return Err(AssetError::schema_violation(
                    "/collider/radius_m",
                    "radius_m must be > 0",
                ));
            }
        }
        if let Some(hh) = c_obj.get("half_height_m") {
            let h = expect_finite_f64(hh, "/collider/half_height_m")?;
            if h < 0.0 {
                return Err(AssetError::schema_violation(
                    "/collider/half_height_m",
                    "half_height_m must be >= 0",
                ));
            }
        }
        if let Some(center) = c_obj.get("center_m") {
            let _ = expect_vec3(center, "/collider/center_m")?;
        }
    }

    if let Some(mats_val) = obj.get("materials") {
        let arr = expect_array(mats_val, "/materials")?;
        for (i, item) in arr.iter().enumerate() {
            let path = format!("/materials/{i}");
            let s = expect_str(item, &path)?;
            validate_symbol_identifier(s)
                .map_err(|e| AssetError::schema_violation(&path, e.to_string()))?;
        }
    }

    if let Some(skel_val) = obj.get("skeleton") {
        let s_obj = expect_object(skel_val, "/skeleton")?;
        check_allowed_keys(
            s_obj,
            &["bone_count", "bones", "sockets", "hierarchy_compact"],
            "/skeleton",
        )?;
        check_required_keys(s_obj, &["bone_count", "hierarchy_compact"], "/skeleton")?;
        expect_u64_range(
            &s_obj["bone_count"],
            1,
            u64::from(u32::MAX),
            "/skeleton/bone_count",
        )?;
        let hc = expect_str(&s_obj["hierarchy_compact"], "/skeleton/hierarchy_compact")?;
        if hc.is_empty() {
            return Err(AssetError::schema_violation(
                "/skeleton/hierarchy_compact",
                "hierarchy_compact must not be empty",
            ));
        }
        if let Some(bones_val) = s_obj.get("bones") {
            let arr = expect_array(bones_val, "/skeleton/bones")?;
            for (i, b) in arr.iter().enumerate() {
                let path = format!("/skeleton/bones/{i}");
                let s = expect_str(b, &path)?;
                validate_symbol_identifier(s)
                    .map_err(|e| AssetError::schema_violation(&path, e.to_string()))?;
            }
        }
        if let Some(socks_val) = s_obj.get("sockets") {
            let arr = expect_array(socks_val, "/skeleton/sockets")?;
            for (i, sock) in arr.iter().enumerate() {
                let path = format!("/skeleton/sockets/{i}");
                let s = expect_str(sock, &path)?;
                validate_symbol_identifier(s)
                    .map_err(|e| AssetError::schema_violation(&path, e.to_string()))?;
            }
        }
    }

    if let Some(anims_val) = obj.get("animations") {
        let arr = expect_array(anims_val, "/animations")?;
        for (i, item) in arr.iter().enumerate() {
            let path = format!("/animations/{i}");
            let a_obj = expect_object(item, &path)?;
            check_allowed_keys(
                a_obj,
                &["name", "duration_s", "ticks_60hz", "loop", "markers"],
                &path,
            )?;
            check_required_keys(a_obj, &["name", "duration_s", "ticks_60hz", "loop"], &path)?;
            let name = expect_str(&a_obj["name"], &format!("{path}/name"))?;
            validate_symbol_identifier(name)
                .map_err(|e| AssetError::schema_violation(format!("{path}/name"), e.to_string()))?;
            let dur = expect_finite_f64(&a_obj["duration_s"], &format!("{path}/duration_s"))?;
            if dur < 0.0 {
                return Err(AssetError::schema_violation(
                    format!("{path}/duration_s"),
                    "duration_s must be >= 0",
                ));
            }
            expect_u64_range(
                &a_obj["ticks_60hz"],
                0,
                u64::from(u32::MAX),
                &format!("{path}/ticks_60hz"),
            )?;
            expect_bool(&a_obj["loop"], &format!("{path}/loop"))?;
            if let Some(markers_val) = a_obj.get("markers") {
                let m_arr = expect_array(markers_val, &format!("{path}/markers"))?;
                for (mi, m_item) in m_arr.iter().enumerate() {
                    let m_path = format!("{path}/markers/{mi}");
                    let m_obj = expect_object(m_item, &m_path)?;
                    check_allowed_keys(m_obj, &["name", "tick"], &m_path)?;
                    check_required_keys(m_obj, &["name", "tick"], &m_path)?;
                    let m_name = expect_str(&m_obj["name"], &format!("{m_path}/name"))?;
                    validate_symbol_identifier(m_name).map_err(|e| {
                        AssetError::schema_violation(format!("{m_path}/name"), e.to_string())
                    })?;
                    expect_u64_range(
                        &m_obj["tick"],
                        0,
                        u64::from(u32::MAX),
                        &format!("{m_path}/tick"),
                    )?;
                }
            }
        }
    }

    if let Some(sprite_val) = obj.get("sprite") {
        let sp_obj = expect_object(sprite_val, "/sprite")?;
        check_allowed_keys(
            sp_obj,
            &["atlas_width", "atlas_height", "frames", "layers", "tags"],
            "/sprite",
        )?;
        check_required_keys(
            sp_obj,
            &["atlas_width", "atlas_height", "frames"],
            "/sprite",
        )?;
        expect_u64_range(
            &sp_obj["atlas_width"],
            1,
            u64::from(u32::MAX),
            "/sprite/atlas_width",
        )?;
        expect_u64_range(
            &sp_obj["atlas_height"],
            1,
            u64::from(u32::MAX),
            "/sprite/atlas_height",
        )?;
        expect_u64_range(&sp_obj["frames"], 1, u64::from(u32::MAX), "/sprite/frames")?;
        if let Some(layers_val) = sp_obj.get("layers") {
            let l_arr = expect_array(layers_val, "/sprite/layers")?;
            for (i, l_item) in l_arr.iter().enumerate() {
                let l_path = format!("/sprite/layers/{i}");
                let s = expect_str(l_item, &l_path)?;
                validate_symbol_identifier(s)
                    .map_err(|e| AssetError::schema_violation(&l_path, e.to_string()))?;
            }
        }
        if let Some(tags_val) = sp_obj.get("tags") {
            let t_arr = expect_array(tags_val, "/sprite/tags")?;
            for (i, t_item) in t_arr.iter().enumerate() {
                let t_path = format!("/sprite/tags/{i}");
                let t_obj = expect_object(t_item, &t_path)?;
                check_allowed_keys(t_obj, &["name", "frames", "duration_ms", "loop"], &t_path)?;
                check_required_keys(t_obj, &["name", "frames", "duration_ms", "loop"], &t_path)?;
                let name = expect_str(&t_obj["name"], &format!("{t_path}/name"))?;
                validate_symbol_identifier(name).map_err(|e| {
                    AssetError::schema_violation(format!("{t_path}/name"), e.to_string())
                })?;
                expect_u64_range(
                    &t_obj["frames"],
                    1,
                    u64::from(u32::MAX),
                    &format!("{t_path}/frames"),
                )?;
                expect_u64_range(
                    &t_obj["duration_ms"],
                    0,
                    u64::from(u32::MAX),
                    &format!("{t_path}/duration_ms"),
                )?;
                expect_bool(&t_obj["loop"], &format!("{t_path}/loop"))?;
            }
        }
    }

    if let Some(tex_val) = obj.get("texture") {
        let tx_obj = expect_object(tex_val, "/texture")?;
        check_allowed_keys(
            tx_obj,
            &[
                "width",
                "height",
                "color_space",
                "filter",
                "mip_levels",
                "supercompression",
            ],
            "/texture",
        )?;
        check_required_keys(
            tx_obj,
            &[
                "width",
                "height",
                "color_space",
                "filter",
                "mip_levels",
                "supercompression",
            ],
            "/texture",
        )?;
        expect_u64_range(&tx_obj["width"], 1, u64::from(u32::MAX), "/texture/width")?;
        expect_u64_range(&tx_obj["height"], 1, u64::from(u32::MAX), "/texture/height")?;
        expect_enum_str(
            &tx_obj["color_space"],
            &["srgb", "linear"],
            "/texture/color_space",
        )?;
        expect_enum_str(&tx_obj["filter"], &["linear", "nearest"], "/texture/filter")?;
        expect_u64_range(&tx_obj["mip_levels"], 1, 32, "/texture/mip_levels")?;
        expect_enum_str(
            &tx_obj["supercompression"],
            &["none", "zstd", "basis_lz"],
            "/texture/supercompression",
        )?;
    }

    if let Some(aud_val) = obj.get("audio") {
        let au_obj = expect_object(aud_val, "/audio")?;
        check_allowed_keys(
            au_obj,
            &[
                "sample_rate",
                "channels",
                "duration_s",
                "encoding",
                "loop_points",
            ],
            "/audio",
        )?;
        check_required_keys(
            au_obj,
            &["sample_rate", "channels", "duration_s", "encoding"],
            "/audio",
        )?;
        expect_u64_range(
            &au_obj["sample_rate"],
            1,
            u64::from(u32::MAX),
            "/audio/sample_rate",
        )?;
        expect_u64_range(&au_obj["channels"], 1, 8, "/audio/channels")?;
        let dur = expect_finite_f64(&au_obj["duration_s"], "/audio/duration_s")?;
        if dur < 0.0 {
            return Err(AssetError::schema_violation(
                "/audio/duration_s",
                "duration_s must be >= 0",
            ));
        }
        expect_enum_str(&au_obj["encoding"], &["pcm16", "qoa"], "/audio/encoding")?;
        if let Some(lp_val) = au_obj.get("loop_points") {
            let lp_arr = expect_array(lp_val, "/audio/loop_points")?;
            if lp_arr.len() != 2 {
                return Err(AssetError::schema_violation(
                    "/audio/loop_points",
                    "loop_points must be a 2-element [start_frame, end_frame] array",
                ));
            }
            let s = expect_u64_range(&lp_arr[0], 0, u64::MAX, "/audio/loop_points/0")?;
            let e = expect_u64_range(&lp_arr[1], 0, u64::MAX, "/audio/loop_points/1")?;
            if e <= s {
                return Err(AssetError::schema_violation(
                    "/audio/loop_points",
                    format!("loop_points end ({e}) must be > start ({s})"),
                ));
            }
        }
    }

    if let Some(art_val) = obj.get("cooked_artifacts") {
        let art_obj = expect_object(art_val, "/cooked_artifacts")?;
        for (role, path_val) in art_obj {
            let ptr = format!("/cooked_artifacts/{role}");
            validate_symbol_identifier(role)
                .map_err(|e| AssetError::schema_violation(&ptr, e.to_string()))?;
            let rel_path = expect_str(path_val, &ptr)?;
            let norm = normalize_and_validate_asset_path(rel_path)
                .map_err(|e| AssetError::schema_violation(&ptr, e.to_string()))?;
            if norm != rel_path {
                return Err(AssetError::schema_violation(
                    ptr,
                    format!("cooked artifact path '{rel_path}' must be canonical ('{norm}')"),
                ));
            }
        }
    }

    if let Some(warn_val) = obj.get("warnings") {
        let w_arr = expect_array(warn_val, "/warnings")?;
        for (i, item) in w_arr.iter().enumerate() {
            let w_path = format!("/warnings/{i}");
            let w_obj = expect_object(item, &w_path)?;
            check_allowed_keys(w_obj, &["code", "message"], &w_path)?;
            check_required_keys(w_obj, &["code", "message"], &w_path)?;
            expect_enum_str(
                &w_obj["code"],
                &[
                    "EXTREME_SCALE",
                    "OPEN_NON_MANIFOLD_WALL",
                    "MISSING_NORMAL_MAP_ON_HD2D_SPRITE",
                    "HIGH_TRIANGLE_DENSITY",
                ],
                &format!("{w_path}/code"),
            )?;
            let msg = expect_str(&w_obj["message"], &format!("{w_path}/message"))?;
            if msg.is_empty() {
                return Err(AssetError::schema_violation(
                    format!("{w_path}/message"),
                    "warning message must not be empty",
                ));
            }
        }
    }

    Ok(())
}

/// Checks whether `s` is a valid `"b3_<16..=64 lowercase hex>"` BLAKE3 digest tag.
pub fn is_valid_blake3_hash_tag(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("b3_") else {
        return false;
    };
    (16..=64).contains(&hex.len())
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn expect_object<'a>(val: &'a Value, json_path: &str) -> AssetResult<&'a Map<String, Value>> {
    val.as_object()
        .ok_or_else(|| AssetError::schema_violation(json_path, "expected JSON object"))
}

fn expect_array<'a>(val: &'a Value, json_path: &str) -> AssetResult<&'a Vec<Value>> {
    val.as_array()
        .ok_or_else(|| AssetError::schema_violation(json_path, "expected JSON array"))
}

fn expect_str<'a>(val: &'a Value, json_path: &str) -> AssetResult<&'a str> {
    val.as_str()
        .ok_or_else(|| AssetError::schema_violation(json_path, "expected JSON string"))
}

fn expect_bool(val: &Value, json_path: &str) -> AssetResult<bool> {
    val.as_bool()
        .ok_or_else(|| AssetError::schema_violation(json_path, "expected JSON boolean"))
}

fn expect_finite_f64(val: &Value, json_path: &str) -> AssetResult<f64> {
    let Some(f) = val.as_f64() else {
        return Err(AssetError::schema_violation(
            json_path,
            "expected finite JSON number",
        ));
    };
    if !f.is_finite() {
        return Err(AssetError::schema_violation(
            json_path,
            "number must be finite",
        ));
    }
    Ok(f)
}

fn expect_u64_range(val: &Value, min: u64, max: u64, json_path: &str) -> AssetResult<u64> {
    let u = if let Some(u) = val.as_u64() {
        u
    } else if let Some(i) = val.as_i64() {
        if i < 0 {
            return Err(AssetError::schema_violation(
                json_path,
                format!("integer {i} must be >= {min}"),
            ));
        }
        i as u64
    } else {
        return Err(AssetError::schema_violation(
            json_path,
            "expected JSON integer",
        ));
    };
    if u < min || u > max {
        return Err(AssetError::schema_violation(
            json_path,
            format!("integer {u} out of permitted range [{min}, {max}]"),
        ));
    }
    Ok(u)
}

fn expect_vec3(val: &Value, json_path: &str) -> AssetResult<[f64; 3]> {
    let arr = expect_array(val, json_path)?;
    if arr.len() != 3 {
        return Err(AssetError::schema_violation(
            json_path,
            format!("expected 3-element numeric array, got {} items", arr.len()),
        ));
    }
    Ok([
        expect_finite_f64(&arr[0], &format!("{json_path}/0"))?,
        expect_finite_f64(&arr[1], &format!("{json_path}/1"))?,
        expect_finite_f64(&arr[2], &format!("{json_path}/2"))?,
    ])
}

fn expect_enum_str<'a>(val: &'a Value, allowed: &[&str], json_path: &str) -> AssetResult<&'a str> {
    let s = expect_str(val, json_path)?;
    if !allowed.contains(&s) {
        return Err(AssetError::schema_violation(
            json_path,
            format!(
                "invalid value '{s}' (expected one of: {})",
                allowed.join(", ")
            ),
        ));
    }
    Ok(s)
}

fn check_allowed_keys(
    obj: &Map<String, Value>,
    allowed: &[&str],
    json_path: &str,
) -> AssetResult<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            let ptr = if json_path.is_empty() {
                format!("/{key}")
            } else {
                format!("{json_path}/{key}")
            };
            return Err(AssetError::schema_violation(
                ptr,
                format!("unexpected additional property '{key}'"),
            ));
        }
    }
    Ok(())
}

fn check_required_keys(
    obj: &Map<String, Value>,
    required: &[&str],
    json_path: &str,
) -> AssetResult<()> {
    for &req in required {
        if !obj.contains_key(req) {
            return Err(AssetError::schema_violation(
                json_path,
                format!("missing required property '{req}'"),
            ));
        }
    }
    Ok(())
}
