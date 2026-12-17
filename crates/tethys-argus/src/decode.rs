//! Deterministic POD-bytes-to-`serde_json::Value` decoder over [`ComponentCatalog`] and
//! [`ComponentLayout`].
//!
//! Decodes all 7 native `tethys-sim` POD components (`Transform3D`, `GlobalTransform3D`, `Parent`,
//! `RigidBody`, `Collider`, `CharacterController2D`, `CharacterController3D`) and custom gameplay
//! components (`schemas/components.json`), canonicalizing `-0.0 -> +0.0` on every float scalar and
//! vector component.

use std::collections::BTreeMap;

use serde_json::{Number, Value, json};
use tethys_core::math::canonicalize_zero_f32;
use tethys_ecs::{EntityId, World};
use tethys_script::{ComponentCatalog, ComponentLayout, FieldLayout, PodFieldType};

#[inline]
fn canonicalize_zero_f64(raw: f64) -> f64 {
    if raw == 0.0 { 0.0 } else { raw }
}

#[inline]
fn f32_to_json_value(raw: f32) -> Value {
    let clean = canonicalize_zero_f32(raw);
    if !clean.is_finite() {
        return Value::Null;
    }
    Number::from_f64(f64::from(clean)).map_or(Value::Null, Value::Number)
}

#[inline]
fn f64_to_json_value(raw: f64) -> Value {
    let clean = canonicalize_zero_f64(raw);
    if !clean.is_finite() {
        return Value::Null;
    }
    Number::from_f64(clean).map_or(Value::Null, Value::Number)
}

#[inline]
fn read_f32_le(bytes: &[u8]) -> Option<f32> {
    let arr: [u8; 4] = bytes.get(0..4)?.try_into().ok()?;
    Some(canonicalize_zero_f32(f32::from_le_bytes(arr)))
}

#[inline]
fn read_f64_le(bytes: &[u8]) -> Option<f64> {
    let arr: [u8; 8] = bytes.get(0..8)?.try_into().ok()?;
    Some(canonicalize_zero_f64(f64::from_le_bytes(arr)))
}

/// Decodes a single POD field slice (`field_bytes.len() == field_type.size()`) into a canonical
/// [`serde_json::Value`].
///
/// - Floating-point scalars (`F32`, `F64`) and vector/quaternion elements (`Vec2`, `Vec3`, `Vec4`,
///   `Quat`) normalize `-0.0` to `+0.0` (and map non-finite bit patterns to `Value::Null`).
/// - `Entity` decodes to `Value::Null` when `generation == 0` ([`EntityId::INVALID`] / zeroed), or
///   `{"index": u32, "generation": u32}` when valid.
/// - `Handle` decodes its packed 32-bit `u32` representation to a JSON integer.
/// - `Bool` decodes `0 -> false`, non-zero `-> true`.
pub fn decode_pod_field(field_bytes: &[u8], field_type: PodFieldType) -> Option<Value> {
    if field_bytes.len() < field_type.size() {
        return None;
    }
    match field_type {
        PodFieldType::F32 => Some(f32_to_json_value(read_f32_le(field_bytes)?)),
        PodFieldType::F64 => Some(f64_to_json_value(read_f64_le(field_bytes)?)),
        PodFieldType::I8 => Some(Value::from(i8::from_le_bytes([field_bytes[0]]))),
        PodFieldType::U8 => Some(Value::from(field_bytes[0])),
        PodFieldType::I16 => {
            let arr: [u8; 2] = field_bytes[0..2].try_into().ok()?;
            Some(Value::from(i16::from_le_bytes(arr)))
        }
        PodFieldType::U16 => {
            let arr: [u8; 2] = field_bytes[0..2].try_into().ok()?;
            Some(Value::from(u16::from_le_bytes(arr)))
        }
        PodFieldType::I32 => {
            let arr: [u8; 4] = field_bytes[0..4].try_into().ok()?;
            Some(Value::from(i32::from_le_bytes(arr)))
        }
        PodFieldType::U32 | PodFieldType::Handle => {
            let arr: [u8; 4] = field_bytes[0..4].try_into().ok()?;
            Some(Value::from(u32::from_le_bytes(arr)))
        }
        PodFieldType::I64 => {
            let arr: [u8; 8] = field_bytes[0..8].try_into().ok()?;
            Some(Value::from(i64::from_le_bytes(arr)))
        }
        PodFieldType::U64 => {
            let arr: [u8; 8] = field_bytes[0..8].try_into().ok()?;
            Some(Value::from(u64::from_le_bytes(arr)))
        }
        PodFieldType::Bool => Some(Value::Bool(field_bytes[0] != 0)),
        PodFieldType::Vec2 => {
            let x = f32_to_json_value(read_f32_le(&field_bytes[0..4])?);
            let y = f32_to_json_value(read_f32_le(&field_bytes[4..8])?);
            Some(Value::Array(vec![x, y]))
        }
        PodFieldType::Vec3 => {
            let x = f32_to_json_value(read_f32_le(&field_bytes[0..4])?);
            let y = f32_to_json_value(read_f32_le(&field_bytes[4..8])?);
            let z = f32_to_json_value(read_f32_le(&field_bytes[8..12])?);
            Some(Value::Array(vec![x, y, z]))
        }
        PodFieldType::Vec4 | PodFieldType::Quat => {
            let x = f32_to_json_value(read_f32_le(&field_bytes[0..4])?);
            let y = f32_to_json_value(read_f32_le(&field_bytes[4..8])?);
            let z = f32_to_json_value(read_f32_le(&field_bytes[8..12])?);
            let w = f32_to_json_value(read_f32_le(&field_bytes[12..16])?);
            Some(Value::Array(vec![x, y, z, w]))
        }
        PodFieldType::Entity => {
            let index = u32::from_le_bytes(field_bytes[0..4].try_into().ok()?);
            let generation = u32::from_le_bytes(field_bytes[4..8].try_into().ok()?);
            let entity = EntityId { index, generation };
            if entity.is_valid() {
                Some(json!({
                    "index": entity.index,
                    "generation": entity.generation,
                }))
            } else {
                Some(Value::Null)
            }
        }
    }
}

fn decode_field_layout(row_bytes: &[u8], field: &FieldLayout) -> Option<Value> {
    let end = field.offset.checked_add(field.size)?;
    let slice = row_bytes.get(field.offset..end)?;
    decode_pod_field(slice, field.field_type)
}

/// Decodes a single named field (or vector/entity subfield such as `"pos.x"`, `"pos.0"`,
/// `"rot.w"`, or `"entity.index"`) from a raw POD component row `bytes` described by `layout`.
///
/// Returns `None` if `bytes.len() < layout.size` or `field_name` does not match any field on
/// `layout`.
pub fn decode_component_field(
    bytes: &[u8],
    layout: &ComponentLayout,
    field_name: &str,
) -> Option<Value> {
    if bytes.len() < layout.size {
        return None;
    }
    if let Some(field) = layout.field(field_name) {
        return decode_field_layout(bytes, field);
    }

    let (base_name, sub_key) = field_name.split_once('.')?;
    let field = layout.field(base_name)?;
    let end = field.offset.checked_add(field.size)?;
    let slice = bytes.get(field.offset..end)?;

    match field.field_type {
        PodFieldType::Vec2 => {
            let lane = match sub_key {
                "x" | "0" => 0,
                "y" | "1" => 1,
                _ => return None,
            };
            Some(f32_to_json_value(read_f32_le(
                &slice[lane * 4..(lane + 1) * 4],
            )?))
        }
        PodFieldType::Vec3 => {
            let lane = match sub_key {
                "x" | "0" => 0,
                "y" | "1" => 1,
                "z" | "2" => 2,
                _ => return None,
            };
            Some(f32_to_json_value(read_f32_le(
                &slice[lane * 4..(lane + 1) * 4],
            )?))
        }
        PodFieldType::Vec4 | PodFieldType::Quat => {
            let lane = match sub_key {
                "x" | "0" => 0,
                "y" | "1" => 1,
                "z" | "2" => 2,
                "w" | "3" => 3,
                _ => return None,
            };
            Some(f32_to_json_value(read_f32_le(
                &slice[lane * 4..(lane + 1) * 4],
            )?))
        }
        PodFieldType::Entity => {
            let index = u32::from_le_bytes(slice[0..4].try_into().ok()?);
            let generation = u32::from_le_bytes(slice[4..8].try_into().ok()?);
            let entity = EntityId { index, generation };
            if !entity.is_valid() {
                return Some(Value::Null);
            }
            match sub_key {
                "index" => Some(Value::from(entity.index)),
                "generation" => Some(Value::from(entity.generation)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Decodes all fields of a single POD component row `bytes` described by `layout` into a
/// deterministic `field_name -> Value` [`BTreeMap`].
pub fn decode_component_row(
    bytes: &[u8],
    layout: &ComponentLayout,
) -> Option<BTreeMap<String, Value>> {
    if bytes.len() < layout.size {
        return None;
    }
    let mut map = BTreeMap::new();
    for field in &layout.fields {
        let val = decode_field_layout(bytes, field)?;
        map.insert(field.name.clone(), val);
    }
    Some(map)
}

/// Decodes every catalog-registered POD component attached to a live `entity` in `world` into a
/// deterministic `component_name -> (field_name -> Value)` [`BTreeMap`].
///
/// Returns an empty map if `entity` is dead or has no catalog-registered components.
pub fn decode_entity_components(
    world: &World,
    entity: EntityId,
    catalog: &ComponentCatalog,
) -> BTreeMap<String, BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    if !world.is_alive(entity) {
        return out;
    }
    for layout in catalog.iter() {
        if let Ok(Some(raw_bytes)) = world.get_raw(entity, layout.id)
            && let Some(fields) = decode_component_row(raw_bytes, layout)
        {
            out.insert(layout.name.clone(), fields);
        }
    }
    out
}
