//! Deterministic canonical JSON value normalization and formatting for `tethys-scene`.
//!
//! Guarantees byte-identical output across platforms and runs:
//! - Lexicographically sorted object keys (UTF-8 byte / `BTreeMap` order) at every nesting depth.
//! - 2-space indentation for multi-line objects and arrays.
//! - Single-line inline formatting (`[a, b, c]`) for numeric arrays of length `1..=4`.
//! - Single-line inline formatting for empty arrays (`[]`) and empty objects (`{}`).
//! - Floating-point hygiene (`-0.0 -> 0.0`) and rejection of non-finite floats (`NaN`, `+/-Inf`)
//!   with [`SceneErrorCode::ErrNonFiniteNumber`] and exact RFC 6901 `json_path`.
//! - Single trailing newline (`\n`) and strict parse/format idempotence.

use core::fmt;
use std::collections::BTreeMap;

use serde::ser::{
    Error as SerError, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};
use serde_json::{Map, Number, Value};
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{
    SceneError, SceneErrorCode, SceneResult, join_json_pointer, join_json_pointer_index,
};

/// Normalizes a [`serde_json::Value`] recursively:
/// - Converts `-0.0` floating-point numbers to `0.0`.
/// - Rejects any non-finite number with [`SceneErrorCode::ErrNonFiniteNumber`] at `json_path`.
/// - Rebuilds all JSON objects with keys inserted in deterministic UTF-8 lexicographic order.
pub fn canonicalize_json_value(value: &Value, json_path: &str) -> SceneResult<Value> {
    match value {
        Value::Null => Ok(Value::Null),
        Value::Bool(b) => Ok(Value::Bool(*b)),
        Value::String(s) => Ok(Value::String(s.clone())),
        Value::Number(num) => Ok(Value::Number(canonicalize_json_number(num, json_path)?)),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let item_path = join_json_pointer_index(json_path, idx);
                out.push(canonicalize_json_value(item, &item_path)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(obj) => {
            // Collect into BTreeMap first so key iteration and insertion order is strictly
            // UTF-8 byte lexicographic even if `serde_json/preserve_order` is unified.
            let sorted: BTreeMap<&str, &Value> = obj.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let mut out = Map::with_capacity(sorted.len());
            for (key, val) in sorted {
                let child_path = join_json_pointer(json_path, key);
                let clean_val = canonicalize_json_value(val, &child_path)?;
                out.insert(key.to_owned(), clean_val);
            }
            Ok(Value::Object(out))
        }
    }
}

/// Formats a [`serde_json::Value`] into deterministic canonical JSON text ending with `'\n'`.
///
/// Rules:
/// - Sorts object keys in UTF-8 byte (`BTreeMap`) order at every nesting depth.
/// - Uses 2-space indentation for multi-line objects and arrays.
/// - Formats arrays of length `1..=4` whose elements are all finite JSON numbers inline on 1 line
///   (`"[x, y, z]"`).
/// - Formats empty arrays (`"[]"`) and empty objects (`"{}"`) inline on 1 line.
/// - Normalizes `-0.0 -> 0.0` and rejects non-finite numbers with
///   [`SceneErrorCode::ErrNonFiniteNumber`].
/// - Appends a single trailing `'\n'`.
pub fn format_canonical_json(value: &Value) -> SceneResult<String> {
    let clean = canonicalize_json_value(value, "")?;
    let mut out = String::with_capacity(256);
    write_canonical_value(&clean, 0, &mut out);
    out.push('\n');
    Ok(out)
}

/// Serializes any [`serde::Serialize`] value into deterministic canonical JSON text ending with
/// `'\n'`.
///
/// Preserves exact `f32` decimal representations (avoiding `f32 -> f64` precision noise such as
/// `0.05 -> 0.05000000074505806`), normalizes `-0.0 -> 0.0`, and rejects any non-finite `f32` or
/// `f64` scalar with [`SceneErrorCode::ErrNonFiniteNumber`] and its exact RFC 6901 `json_path`
/// rather than coercing non-finite floats to `null`.
pub fn format_canonical_serializable<T: serde::Serialize + ?Sized>(
    value: &T,
) -> SceneResult<String> {
    let json_val = to_canonical_value(value)?;
    format_canonical_json(&json_val)
}

/// Serializes `value` into a normalized [`serde_json::Value`] while preserving short `f32`
/// formatting and reporting non-finite floats with exact RFC 6901 `json_path`.
pub(crate) fn to_canonical_value<T: serde::Serialize + ?Sized>(value: &T) -> SceneResult<Value> {
    value
        .serialize(CanonicalValueSerializer {
            path: String::new(),
        })
        .map_err(SerializerError::into_scene_error)
}

fn canonicalize_json_number(num: &Number, json_path: &str) -> SceneResult<Number> {
    if let Some(i) = num.as_i64() {
        return Ok(Number::from(i));
    }
    if let Some(u) = num.as_u64() {
        return Ok(Number::from(u));
    }
    if let Some(f) = num.as_f64() {
        if !f.is_finite() {
            return Err(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                json_path,
                "non-finite floating-point number in JSON",
            ));
        }
        let clean = if f == 0.0 { 0.0 } else { f };
        return Number::from_f64(clean).ok_or_else(|| {
            SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                json_path,
                "non-finite floating-point number in JSON",
            )
        });
    }
    Err(SceneError::new(
        SceneErrorCode::ErrNonFiniteNumber,
        json_path,
        "non-finite number in JSON",
    ))
}

fn is_inline_numeric_vector(items: &[Value]) -> bool {
    (1..=4).contains(&items.len()) && items.iter().all(Value::is_number)
}

fn push_indent(indent: usize, out: &mut String) {
    for _ in 0..indent {
        out.push(' ');
    }
}

fn write_json_string_escaped(s: &str, out: &mut String) {
    let encoded = serde_json::to_string(s).expect("UTF-8 Rust string always serializes to JSON");
    out.push_str(&encoded);
}

fn write_canonical_value(value: &Value, indent: usize, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(num) => out.push_str(&num.to_string()),
        Value::String(s) => write_json_string_escaped(s, out),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            if is_inline_numeric_vector(items) {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    let Value::Number(num) = item else {
                        unreachable!("checked all elements are Value::Number");
                    };
                    out.push_str(&num.to_string());
                }
                out.push(']');
                return;
            }

            let child_indent = indent + 2;
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(",\n");
                }
                push_indent(child_indent, out);
                write_canonical_value(item, child_indent, out);
            }
            out.push('\n');
            push_indent(indent, out);
            out.push(']');
        }
        Value::Object(obj) => {
            if obj.is_empty() {
                out.push_str("{}");
                return;
            }
            let sorted: BTreeMap<&str, &Value> = obj.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let child_indent = indent + 2;
            out.push_str("{\n");
            for (idx, (key, val)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push_str(",\n");
                }
                push_indent(child_indent, out);
                write_json_string_escaped(key, out);
                out.push_str(": ");
                write_canonical_value(val, child_indent, out);
            }
            out.push('\n');
            push_indent(indent, out);
            out.push('}');
        }
    }
}

// -----------------------------------------------------------------------------
// Custom `serde::Serializer` -> canonical `serde_json::Value`
// -----------------------------------------------------------------------------

#[derive(Debug)]
enum SerializerError {
    Scene(SceneError),
    Custom(String),
}

impl SerializerError {
    fn into_scene_error(self) -> SceneError {
        match self {
            Self::Scene(err) => err,
            Self::Custom(msg) => SceneError::new(SceneErrorCode::ErrJsonParse, "", msg),
        }
    }
}

impl fmt::Display for SerializerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scene(err) => fmt::Display::fmt(err, f),
            Self::Custom(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for SerializerError {}

impl SerError for SerializerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Custom(msg.to_string())
    }
}

struct CanonicalValueSerializer {
    path: String,
}

impl serde::Serializer for CanonicalValueSerializer {
    type Ok = Value;
    type Error = SerializerError;

    type SerializeSeq = SeqBuilder;
    type SerializeTuple = SeqBuilder;
    type SerializeTupleStruct = SeqBuilder;
    type SerializeTupleVariant = TupleVariantBuilder;
    type SerializeMap = MapBuilder;
    type SerializeStruct = StructBuilder;
    type SerializeStructVariant = StructVariantBuilder;

    fn serialize_bool(self, v: bool) -> Result<Value, Self::Error> {
        Ok(Value::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Value, Self::Error> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i16(self, v: i16) -> Result<Value, Self::Error> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i32(self, v: i32) -> Result<Value, Self::Error> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i64(self, v: i64) -> Result<Value, Self::Error> {
        Ok(Value::Number(Number::from(v)))
    }

    fn serialize_i128(self, v: i128) -> Result<Value, Self::Error> {
        if let Ok(i) = i64::try_from(v) {
            Ok(Value::Number(Number::from(i)))
        } else if let Ok(u) = u64::try_from(v) {
            Ok(Value::Number(Number::from(u)))
        } else {
            Err(SerializerError::Scene(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                self.path,
                format!("integer {v} exceeds 64-bit JSON integer bounds"),
            )))
        }
    }

    fn serialize_u8(self, v: u8) -> Result<Value, Self::Error> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u16(self, v: u16) -> Result<Value, Self::Error> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u32(self, v: u32) -> Result<Value, Self::Error> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u64(self, v: u64) -> Result<Value, Self::Error> {
        Ok(Value::Number(Number::from(v)))
    }

    fn serialize_u128(self, v: u128) -> Result<Value, Self::Error> {
        let u = u64::try_from(v).map_err(|_| {
            SerializerError::Scene(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                self.path,
                format!("unsigned integer {v} exceeds 64-bit JSON integer bounds"),
            ))
        })?;
        Ok(Value::Number(Number::from(u)))
    }

    fn serialize_f32(self, v: f32) -> Result<Value, Self::Error> {
        if !v.is_finite() {
            return Err(SerializerError::Scene(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                self.path,
                format!("non-finite f32 value '{v}' cannot be serialized to JSON"),
            )));
        }
        let clean = canonicalize_zero_f32(v);
        let text = serde_json::to_string(&clean).expect("finite f32 serializes to JSON number");
        let num: Number =
            serde_json::from_str(&text).expect("serialized f32 parses back as JSON number");
        Ok(Value::Number(num))
    }

    fn serialize_f64(self, v: f64) -> Result<Value, Self::Error> {
        if !v.is_finite() {
            return Err(SerializerError::Scene(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                self.path,
                format!("non-finite f64 value '{v}' cannot be serialized to JSON"),
            )));
        }
        let clean = if v == 0.0 { 0.0 } else { v };
        let num = Number::from_f64(clean).ok_or_else(|| {
            SerializerError::Scene(SceneError::new(
                SceneErrorCode::ErrNonFiniteNumber,
                self.path,
                format!("non-finite f64 value '{v}' cannot be serialized to JSON"),
            ))
        })?;
        Ok(Value::Number(num))
    }

    fn serialize_char(self, v: char) -> Result<Value, Self::Error> {
        Ok(Value::String(v.to_string()))
    }

    fn serialize_str(self, v: &str) -> Result<Value, Self::Error> {
        Ok(Value::String(v.to_owned()))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Value, Self::Error> {
        Ok(Value::Array(
            v.iter().map(|&b| Value::Number(Number::from(b))).collect(),
        ))
    }

    fn serialize_none(self) -> Result<Value, Self::Error> {
        Ok(Value::Null)
    }

    fn serialize_some<T: ?Sized + serde::Serialize>(self, value: &T) -> Result<Value, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Value, Self::Error> {
        Ok(Value::Null)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Value, Self::Error> {
        Ok(Value::Null)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Value, Self::Error> {
        Ok(Value::String(variant.to_owned()))
    }

    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Value, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Value, Self::Error> {
        let child_path = join_json_pointer(&self.path, variant);
        let val = value.serialize(CanonicalValueSerializer { path: child_path })?;
        let mut map = Map::with_capacity(1);
        map.insert(variant.to_owned(), val);
        Ok(Value::Object(map))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(SeqBuilder {
            path: self.path,
            items: Vec::with_capacity(len.unwrap_or(0)),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        let variant_path = join_json_pointer(&self.path, variant);
        Ok(TupleVariantBuilder {
            variant: variant.to_owned(),
            path: variant_path,
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(MapBuilder {
            path: self.path,
            entries: BTreeMap::new(),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(StructBuilder {
            path: self.path,
            entries: BTreeMap::new(),
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        let variant_path = join_json_pointer(&self.path, variant);
        Ok(StructVariantBuilder {
            variant: variant.to_owned(),
            path: variant_path,
            entries: BTreeMap::new(),
        })
    }
}

struct SeqBuilder {
    path: String,
    items: Vec<Value>,
}

impl SerializeSeq for SeqBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_element<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        let elem_path = join_json_pointer_index(&self.path, self.items.len());
        let val = value.serialize(CanonicalValueSerializer { path: elem_path })?;
        self.items.push(val);
        Ok(())
    }

    fn end(self) -> Result<Value, Self::Error> {
        Ok(Value::Array(self.items))
    }
}

impl SerializeTuple for SeqBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_element<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Value, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for SeqBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Value, Self::Error> {
        SerializeSeq::end(self)
    }
}

struct TupleVariantBuilder {
    variant: String,
    path: String,
    items: Vec<Value>,
}

impl SerializeTupleVariant for TupleVariantBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        let elem_path = join_json_pointer_index(&self.path, self.items.len());
        let val = value.serialize(CanonicalValueSerializer { path: elem_path })?;
        self.items.push(val);
        Ok(())
    }

    fn end(self) -> Result<Value, Self::Error> {
        let mut map = Map::with_capacity(1);
        map.insert(self.variant, Value::Array(self.items));
        Ok(Value::Object(map))
    }
}

struct MapKeySerializer {
    path: String,
}

impl serde::Serializer for MapKeySerializer {
    type Ok = String;
    type Error = SerializerError;

    type SerializeSeq = serde::ser::Impossible<String, SerializerError>;
    type SerializeTuple = serde::ser::Impossible<String, SerializerError>;
    type SerializeTupleStruct = serde::ser::Impossible<String, SerializerError>;
    type SerializeTupleVariant = serde::ser::Impossible<String, SerializerError>;
    type SerializeMap = serde::ser::Impossible<String, SerializerError>;
    type SerializeStruct = serde::ser::Impossible<String, SerializerError>;
    type SerializeStructVariant = serde::ser::Impossible<String, SerializerError>;

    fn serialize_str(self, v: &str) -> Result<String, Self::Error> {
        Ok(v.to_owned())
    }

    fn serialize_char(self, v: char) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<String, Self::Error> {
        Ok(variant.to_owned())
    }

    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<String, Self::Error> {
        value.serialize(self)
    }

    fn serialize_bool(self, v: bool) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i8(self, v: i8) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i16(self, v: i16) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i32(self, v: i32) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i64(self, v: i64) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i128(self, v: i128) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u8(self, v: u8) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u16(self, v: u16) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u32(self, v: u32) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u64(self, v: u64) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u128(self, v: u128) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_f32(self, _v: f32) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key cannot be a floating-point number",
        )))
    }

    fn serialize_f64(self, _v: f64) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key cannot be a floating-point number",
        )))
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_none(self) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_some<T: ?Sized + serde::Serialize>(
        self,
        value: &T,
    ) -> Result<String, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<String, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(SerializerError::Scene(SceneError::new(
            SceneErrorCode::ErrJsonParse,
            self.path,
            "JSON object map key must be a string",
        )))
    }
}

struct MapBuilder {
    path: String,
    entries: BTreeMap<String, Value>,
    next_key: Option<String>,
}

impl SerializeMap for MapBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_key<T: ?Sized + serde::Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        let key_str = key.serialize(MapKeySerializer {
            path: self.path.clone(),
        })?;
        self.next_key = Some(key_str);
        Ok(())
    }

    fn serialize_value<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        let key = self
            .next_key
            .take()
            .expect("serialize_value called after serialize_key");
        let child_path = join_json_pointer(&self.path, &key);
        let val = value.serialize(CanonicalValueSerializer { path: child_path })?;
        self.entries.insert(key, val);
        Ok(())
    }

    fn end(self) -> Result<Value, Self::Error> {
        let mut map = Map::with_capacity(self.entries.len());
        for (k, v) in self.entries {
            map.insert(k, v);
        }
        Ok(Value::Object(map))
    }
}

struct StructBuilder {
    path: String,
    entries: BTreeMap<String, Value>,
}

impl SerializeStruct for StructBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let child_path = join_json_pointer(&self.path, key);
        let val = value.serialize(CanonicalValueSerializer { path: child_path })?;
        self.entries.insert(key.to_owned(), val);
        Ok(())
    }

    fn end(self) -> Result<Value, Self::Error> {
        let mut map = Map::with_capacity(self.entries.len());
        for (k, v) in self.entries {
            map.insert(k, v);
        }
        Ok(Value::Object(map))
    }
}

struct StructVariantBuilder {
    variant: String,
    path: String,
    entries: BTreeMap<String, Value>,
}

impl SerializeStructVariant for StructVariantBuilder {
    type Ok = Value;
    type Error = SerializerError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let child_path = join_json_pointer(&self.path, key);
        let val = value.serialize(CanonicalValueSerializer { path: child_path })?;
        self.entries.insert(key.to_owned(), val);
        Ok(())
    }

    fn end(self) -> Result<Value, Self::Error> {
        let mut inner = Map::with_capacity(self.entries.len());
        for (k, v) in self.entries {
            inner.insert(k, v);
        }
        let mut outer = Map::with_capacity(1);
        outer.insert(self.variant, Value::Object(inner));
        Ok(Value::Object(outer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CameraSpec, EnvironmentSpec};
    use crate::schema::parse_json_no_duplicate_keys;
    use serde::Serialize;
    use serde_json::json;

    #[test]
    fn sorts_keys_alphabetically_at_all_nesting_levels_with_two_space_indent() {
        let input = parse_json_no_duplicate_keys(
            r#"{
                "zeta": 1,
                "alpha": {
                    "d": "hello",
                    "B": true,
                    "a": null
                },
                "Beta": {}
            }"#,
        )
        .unwrap();

        let formatted = format_canonical_json(&input).unwrap();
        let expected = "\
{
  \"Beta\": {},
  \"alpha\": {
    \"B\": true,
    \"a\": null,
    \"d\": \"hello\"
  },
  \"zeta\": 1
}
";
        assert_eq!(formatted, expected);
    }

    #[test]
    fn formats_short_numeric_vectors_and_empty_containers_inline() {
        let val = json!({
            "empty_arr": [],
            "empty_obj": {},
            "len1": [42],
            "len2": [1.5, -2.5],
            "len3": [0.0, 1.0, 2.0],
            "len4": [0.0, 0.0, 0.0, 1.0],
            "len5": [1, 2, 3, 4, 5],
            "mixed_short": [1, "two"],
            "nested_short": [[1.0, 2.0], [3.0, 4.0]]
        });

        let formatted = format_canonical_json(&val).unwrap();
        let expected = "\
{
  \"empty_arr\": [],
  \"empty_obj\": {},
  \"len1\": [42],
  \"len2\": [1.5, -2.5],
  \"len3\": [0.0, 1.0, 2.0],
  \"len4\": [0.0, 0.0, 0.0, 1.0],
  \"len5\": [
    1,
    2,
    3,
    4,
    5
  ],
  \"mixed_short\": [
    1,
    \"two\"
  ],
  \"nested_short\": [
    [1.0, 2.0],
    [3.0, 4.0]
  ]
}
";
        assert_eq!(formatted, expected);
    }

    #[test]
    fn normalizes_negative_zero_in_values_and_serializables() {
        let raw =
            parse_json_no_duplicate_keys(r#"{"pos": [-0.0, 1.25, -0], "scalar": -0.0}"#).unwrap();
        let formatted = format_canonical_json(&raw).unwrap();
        assert!(!formatted.contains("-0"), "unexpected -0 in:\n{formatted}");
        assert_eq!(
            formatted,
            "{\n  \"pos\": [0.0, 1.25, 0.0],\n  \"scalar\": 0.0\n}\n"
        );

        let env = EnvironmentSpec {
            ambient_color: [-0.0, 1.0, -0.0],
            ambient_intensity: -0.0,
            clear_color: [0.05, -0.0, 0.08, 1.0],
            fog_enabled: false,
        };
        let env_json = format_canonical_serializable(&env).unwrap();
        assert!(!env_json.contains("-0"), "unexpected -0 in:\n{env_json}");
        // Verify short f32 representation (0.05, NOT 0.05000000074505806).
        assert!(
            env_json.contains("[0.05, 0.0, 0.08, 1.0]"),
            "expected exact f32 decimal formatting, got:\n{env_json}"
        );
    }

    #[test]
    fn rejects_non_finite_floats_with_exact_rfc6901_json_path() {
        #[derive(Serialize)]
        struct BadPayload {
            nested: BadInner,
        }
        #[derive(Serialize)]
        struct BadInner {
            vec: [f32; 3],
            wide: f64,
        }

        let nan_payload = BadPayload {
            nested: BadInner {
                vec: [1.0, f32::NAN, 3.0],
                wide: 0.0,
            },
        };
        let err = format_canonical_serializable(&nan_payload).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrNonFiniteNumber);
        assert_eq!(err.json_path, "/nested/vec/1");

        let inf_payload = BadPayload {
            nested: BadInner {
                vec: [1.0, 2.0, 3.0],
                wide: f64::NEG_INFINITY,
            },
        };
        let err = format_canonical_serializable(&inf_payload).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrNonFiniteNumber);
        assert_eq!(err.json_path, "/nested/wide");

        let mut bad_cam = CameraSpec::default();
        bad_cam.pos[2] = f32::INFINITY;
        let err = format_canonical_serializable(&bad_cam).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrNonFiniteNumber);
        assert_eq!(err.json_path, "/pos/2");
    }

    #[test]
    fn format_parse_format_is_strictly_idempotent() {
        let samples = [
            json!(null),
            json!(true),
            json!(42),
            json!(-9_007_199_254_740_991_i64),
            json!(18_446_744_073_709_551_615_u64),
            json!([1.0, 2.0, 3.0]),
            json!({
                "z/key~1": { "empty": {}, "arr": [], "vec4": [-0.0, 0.25, 0.5, 1.0] },
                "a": [
                    { "id": "first", "tags": ["x", "y", "z"] },
                    { "id": "second", "nums": [1, 2, 3, 4, 5, 6] }
                ]
            }),
        ];

        for sample in &samples {
            let pass1 = format_canonical_json(sample).unwrap();
            assert!(pass1.ends_with('\n'));
            assert!(!pass1.ends_with("\n\n"));
            let reparsed = parse_json_no_duplicate_keys(&pass1).unwrap();
            let pass2 = format_canonical_json(&reparsed).unwrap();
            assert_eq!(pass1, pass2, "idempotence failed for {sample:?}");
        }
    }
}
