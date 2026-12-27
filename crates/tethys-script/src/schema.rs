//! Dynamic POD component schema loading, layout computation, and float/padding canonicalization.
//!
//! [`ComponentSchemaFile`] parses and validates `schemas/components.json` files into deterministic
//! C-style plain-old-data layouts for gameplay components (`ComponentId >= 1024`).
//! [`ComponentCatalog`] combines exact `offset_of!`-verified layouts for all 14 native `tethys-sim`
//! components with sealed gameplay component layouts, exposing zero-`unsafe` float canonicalization
//! (`-0.0 -> +0.0`, canonical `NaN`) and padding zeroing.

use core::mem::{align_of, offset_of, size_of};
use core::ops::Range;
use std::collections::{BTreeMap, BTreeSet, btree_map};

use serde::{Deserialize, Serialize};
use tethys_core::Handle;
use tethys_ecs::{
    ComponentId, EcsError, EntityId, GAMEPLAY_COMPONENT_ID_MIN, MAX_COMPONENT_ALIGN,
    MAX_COMPONENT_SIZE, SimComponent, World, validate_component_layout,
};
use tethys_sim::{
    AnimPlayer, Camera3D, CharacterController2D, CharacterController3D, Collider, FlipbookState,
    GlobalTransform3D, NavAgent, Parent, PointLight, RigidBody, SkeletalAnimState, SocketAttach,
    Transform3D,
};

use crate::error::{ScriptError, ScriptResult};

/// Supported `schemas/components.json` schema format version.
pub const COMPONENT_SCHEMA_VERSION: u32 = 1;

/// Canonical IEEE 754 quiet `NaN` bit pattern for `f32`.
pub const CANONICAL_F32_NAN_BITS: u32 = 0x7fc0_0000;

/// Canonical IEEE 754 quiet `NaN` bit pattern for `f64`.
pub const CANONICAL_F64_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

const _: () = {
    assert!(CANONICAL_F32_NAN_BITS == tethys_core::math::CANONICAL_F32_NAN_BITS);
    assert!(CANONICAL_F64_NAN_BITS == tethys_core::math::CANONICAL_F64_NAN_BITS);
    assert!(size_of::<EntityId>() == 8);
    assert!(align_of::<EntityId>() == 4);
    assert!(size_of::<Handle<()>>() == 4);
    assert!(align_of::<Handle<()>>() == 4);
};

/// Reserved native `tethys-sim` component names that gameplay schemas may not redefine.
const NATIVE_SIM_COMPONENT_NAMES: &[&str] = &[
    Transform3D::NAME,
    GlobalTransform3D::NAME,
    Parent::NAME,
    RigidBody::NAME,
    Collider::NAME,
    CharacterController2D::NAME,
    CharacterController3D::NAME,
    FlipbookState::NAME,
    Camera3D::NAME,
    SkeletalAnimState::NAME,
    PointLight::NAME,
    AnimPlayer::NAME,
    SocketAttach::NAME,
    NavAgent::NAME,
];

/// Supported plain-old-data field types for gameplay and native component schemas.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PodFieldType {
    /// 32-bit IEEE 754 floating-point scalar (`4` bytes, align `4`).
    F32,
    /// 64-bit IEEE 754 floating-point scalar (`8` bytes, align `8`).
    F64,
    /// Signed 32-bit integer (`4` bytes, align `4`).
    I32,
    /// Unsigned 32-bit integer (`4` bytes, align `4`).
    U32,
    /// Signed 64-bit integer (`8` bytes, align `8`).
    I64,
    /// Unsigned 64-bit integer (`8` bytes, align `8`).
    U64,
    /// Signed 16-bit integer (`2` bytes, align `2`).
    I16,
    /// Unsigned 16-bit integer (`2` bytes, align `2`).
    U16,
    /// Signed 8-bit integer (`1` byte, align `1`).
    I8,
    /// Unsigned 8-bit integer (`1` byte, align `1`).
    U8,
    /// Boolean byte (`0` or `1`, `1` byte, align `1`).
    Bool,
    /// Two-component `f32` vector (`[f32; 2]`, `8` bytes, align `4`).
    Vec2,
    /// Three-component `f32` vector (`[f32; 3]`, `12` bytes, align `4`).
    Vec3,
    /// Four-component `f32` vector (`[f32; 4]`, `16` bytes, align `4`).
    Vec4,
    /// Unit quaternion `[x, y, z, w]` (`[f32; 4]`, `16` bytes, align `4`).
    Quat,
    /// Generational ECS [`EntityId`] (`8` bytes, align `4`).
    Entity,
    /// Generational 32-bit [`Handle`] (`4` bytes, align `4`).
    Handle,
}

impl PodFieldType {
    /// Returns the exact POD byte size of this field type.
    pub const fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 | Self::Handle => 4,
            Self::F64 | Self::I64 | Self::U64 | Self::Vec2 | Self::Entity => 8,
            Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::Vec3 => 12,
            Self::Vec4 | Self::Quat => 16,
        }
    }

    /// Returns the exact POD byte alignment of this field type.
    pub const fn align(self) -> usize {
        match self {
            Self::F32
            | Self::I32
            | Self::U32
            | Self::Vec2
            | Self::Vec3
            | Self::Vec4
            | Self::Quat
            | Self::Entity
            | Self::Handle => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    fn push_float_offsets(self, base_offset: usize, out: &mut Vec<FloatFieldOffset>) {
        match self {
            Self::F32 => out.push(FloatFieldOffset {
                offset: base_offset,
                kind: FloatKind::F32,
            }),
            Self::F64 => out.push(FloatFieldOffset {
                offset: base_offset,
                kind: FloatKind::F64,
            }),
            Self::Vec2 => {
                for i in 0..2 {
                    out.push(FloatFieldOffset {
                        offset: base_offset + i * 4,
                        kind: FloatKind::F32,
                    });
                }
            }
            Self::Vec3 => {
                for i in 0..3 {
                    out.push(FloatFieldOffset {
                        offset: base_offset + i * 4,
                        kind: FloatKind::F32,
                    });
                }
            }
            Self::Vec4 | Self::Quat => {
                for i in 0..4 {
                    out.push(FloatFieldOffset {
                        offset: base_offset + i * 4,
                        kind: FloatKind::F32,
                    });
                }
            }
            Self::I32
            | Self::U32
            | Self::I64
            | Self::U64
            | Self::I16
            | Self::U16
            | Self::I8
            | Self::U8
            | Self::Bool
            | Self::Entity
            | Self::Handle => {}
        }
    }
}

/// Floating-point scalar width tracked for byte-level canonicalization.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum FloatKind {
    /// 32-bit IEEE 754 float (`4` bytes).
    F32,
    /// 64-bit IEEE 754 float (`8` bytes).
    F64,
}

/// Byte offset and scalar width of a single floating-point value inside a POD component row.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FloatFieldOffset {
    /// Byte offset from the start of the component row.
    pub offset: usize,
    /// Width of the floating-point scalar at `offset`.
    pub kind: FloatKind,
}

/// Computed layout metadata for a single named field inside a [`ComponentLayout`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FieldLayout {
    /// Canonical ASCII field identifier.
    pub name: String,
    /// POD type of this field.
    pub field_type: PodFieldType,
    /// Byte offset from the start of the component row.
    pub offset: usize,
    /// Byte size of this field (`== field_type.size()`).
    pub size: usize,
}

/// JSON schema definition of a single field within a gameplay component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldSchemaDef {
    /// Canonical ASCII field identifier.
    pub name: String,
    /// POD field type (`"f32"`, `"vec3"`, `"entity"`, etc.).
    #[serde(rename = "type")]
    pub field_type: PodFieldType,
    /// Optional JSON default value matching `field_type`.
    #[serde(default)]
    pub default: Option<serde_json::Value>,
}

/// JSON schema definition of a single gameplay POD component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentSchemaDef {
    /// Ordered POD field list determining the exact C-style byte layout.
    #[serde(default)]
    pub fields: Vec<FieldSchemaDef>,
}

/// Root document structure for `schemas/components.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentSchemaFile {
    /// Schema format version (must equal [`COMPONENT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Deterministic map of gameplay component names to their POD schema definitions.
    #[serde(deserialize_with = "deserialize_components_no_duplicates")]
    pub components: BTreeMap<String, ComponentSchemaDef>,
}

fn deserialize_components_no_duplicates<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, ComponentSchemaDef>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct UniqueComponentsVisitor;

    impl<'de> serde::de::Visitor<'de> for UniqueComponentsVisitor {
        type Value = BTreeMap<String, ComponentSchemaDef>;

        fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            formatter
                .write_str("a JSON object mapping unique component names to schema definitions")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut components = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, ComponentSchemaDef>()? {
                if components.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate component definition '{key}'"
                    )));
                }
                components.insert(key, value);
            }
            Ok(components)
        }
    }

    deserializer.deserialize_map(UniqueComponentsVisitor)
}

struct ComputedPodLayout {
    size: usize,
    align: usize,
    fields: Vec<FieldLayout>,
    float_offsets: Vec<FloatFieldOffset>,
    bool_offsets: Vec<usize>,
    padding_ranges: Vec<Range<usize>>,
    default_bytes: Vec<u8>,
}

impl ComponentSchemaFile {
    /// Parses and strictly validates a `schemas/components.json` document from a JSON string.
    pub fn from_json_str(json: &str) -> ScriptResult<Self> {
        let parsed: Self = serde_json::from_str(json)
            .map_err(|err| ScriptError::SchemaError(format!("invalid components JSON: {err}")))?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validates schema version, identifiers, native collisions, POD layout bounds, and defaults.
    pub fn validate(&self) -> ScriptResult<()> {
        if self.schema_version != COMPONENT_SCHEMA_VERSION {
            return Err(ScriptError::SchemaError(format!(
                "unsupported schema_version {} (expected {COMPONENT_SCHEMA_VERSION})",
                self.schema_version
            )));
        }

        for (name, def) in &self.components {
            if !is_valid_ascii_ident(name) {
                return Err(ScriptError::SchemaError(format!(
                    "invalid component identifier '{name}'"
                )));
            }
            if NATIVE_SIM_COMPONENT_NAMES.contains(&name.as_str()) {
                return Err(ScriptError::SchemaError(format!(
                    "gameplay component '{name}' collides with reserved native tethys-sim component"
                )));
            }
            let _ = compute_schema_component_layout(name, def)?;
        }

        Ok(())
    }

    /// Stages all gameplay components from this schema into an unsealed [`World`].
    ///
    /// Call [`World::seal`] afterward to assign deterministic lexicographic `ComponentId >= 1024`
    /// identifiers before building a [`ComponentCatalog`].
    pub fn stage_into_world(&self, world: &mut World) -> ScriptResult<()> {
        self.validate()?;
        for (name, def) in &self.components {
            let layout = compute_schema_component_layout(name, def)?;
            world.stage_gameplay_component(name.as_str(), layout.size, layout.align)?;
        }
        Ok(())
    }
}

/// Complete byte layout, float-offset map, padding map, and default bytes for a registered component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComponentLayout {
    /// Sealed ECS [`ComponentId`].
    pub id: ComponentId,
    /// Canonical component name.
    pub name: String,
    /// Total byte size of one component row.
    pub size: usize,
    /// Required byte alignment of one component row.
    pub align: usize,
    /// `true` for native engine components (`0..=1023`), `false` for gameplay schema components (`1024..`).
    pub is_native: bool,
    /// Ordered field layouts covering the accessible POD fields.
    pub fields: Vec<FieldLayout>,
    /// Exact byte offsets of every `f32` and `f64` scalar inside the component row.
    pub float_offsets: Vec<FloatFieldOffset>,
    /// Exact byte offsets of every `bool` scalar inside the component row.
    pub bool_offsets: Vec<usize>,
    /// Explicit internal and tail padding byte ranges to be zeroed during canonicalization.
    pub padding_ranges: Vec<Range<usize>>,
    /// Canonical default byte representation of length `size`.
    pub default_bytes: Vec<u8>,
}

impl ComponentLayout {
    /// Looks up a [`FieldLayout`] by field name.
    pub fn field(&self, name: &str) -> Option<&FieldLayout> {
        self.fields.iter().find(|field| field.name == name)
    }

    /// Returns `true` if this layout contains any padding bytes, `bool` fields, or float scalars
    /// requiring byte-level canonicalization on writeback.
    #[inline]
    pub(crate) fn needs_canonicalization(&self) -> bool {
        !self.padding_ranges.is_empty()
            || !self.bool_offsets.is_empty()
            || !self.float_offsets.is_empty()
    }

    /// Returns `true` if every 4-byte word in this component row is an `f32` scalar with zero
    /// padding, `bool`, `f64`, or integer fields.
    #[inline]
    pub(crate) fn is_dense_f32_only(&self) -> bool {
        self.size > 0
            && self.padding_ranges.is_empty()
            && self.bool_offsets.is_empty()
            && self.float_offsets.len() * 4 == self.size
    }

    /// Canonicalizes a contiguous batch byte slice of a dense `f32`-only component in place.
    #[inline]
    pub(crate) fn canonicalize_dense_f32_batch_unchecked(&self, batch_bytes: &mut [u8]) {
        debug_assert!(self.is_dense_f32_only());
        canonicalize_f32_slice_in_place(batch_bytes);
    }

    /// Canonicalizes a single component row of known exact length `self.size` in place without
    /// repeating length checks.
    #[inline]
    pub(crate) fn canonicalize_row_bytes_unchecked(&self, row_bytes: &mut [u8]) {
        debug_assert_eq!(row_bytes.len(), self.size);
        if self.is_dense_f32_only() {
            canonicalize_f32_slice_in_place(row_bytes);
            return;
        }
        for range in &self.padding_ranges {
            row_bytes[range.clone()].fill(0);
        }
        for &offset in &self.bool_offsets {
            if row_bytes[offset] != 0 {
                row_bytes[offset] = 1;
            }
        }
        for float_field in &self.float_offsets {
            match float_field.kind {
                FloatKind::F32 => {
                    let slice = &mut row_bytes[float_field.offset..float_field.offset + 4];
                    let bits = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                    let canonical = canonicalize_f32_bits(bits);
                    if canonical != bits {
                        slice.copy_from_slice(&canonical.to_le_bytes());
                    }
                }
                FloatKind::F64 => {
                    let slice = &mut row_bytes[float_field.offset..float_field.offset + 8];
                    let bits = u64::from_le_bytes([
                        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6],
                        slice[7],
                    ]);
                    let canonical = canonicalize_f64_bits(bits);
                    if canonical != bits {
                        slice.copy_from_slice(&canonical.to_le_bytes());
                    }
                }
            }
        }
    }

    /// Canonicalizes a single component row in place: zeroes all padding bytes, clamps every
    /// `bool` byte (`b != 0 -> 1`), and normalizes every float scalar (`-0.0 -> +0.0`, any `NaN`
    /// -> canonical quiet `NaN`).
    pub fn canonicalize_row_bytes(&self, row_bytes: &mut [u8]) -> ScriptResult<()> {
        if row_bytes.len() != self.size {
            return Err(ScriptError::InvalidFieldLayout(format!(
                "component '{}' expects {} bytes per row, got {}",
                self.name,
                self.size,
                row_bytes.len()
            )));
        }
        if self.needs_canonicalization() {
            self.canonicalize_row_bytes_unchecked(row_bytes);
        }
        Ok(())
    }
}

/// Sealed runtime catalog mapping native and gameplay components to their exact POD layouts.
#[derive(Clone, Debug, Default)]
pub struct ComponentCatalog {
    by_id: BTreeMap<ComponentId, ComponentLayout>,
    by_name: BTreeMap<String, ComponentId>,
}

impl ComponentCatalog {
    /// Builds a [`ComponentCatalog`] from a sealed [`World`] and optional gameplay schema file.
    ///
    /// Populates `offset_of!`-verified layouts for all registered native `tethys-sim` components
    /// (`Transform3D`, `GlobalTransform3D`, `Parent`, `RigidBody`, `Collider`,
    /// `CharacterController2D`, `CharacterController3D`, `FlipbookState`, `Camera3D`,
    /// `SkeletalAnimState`, `PointLight`, `AnimPlayer`, `SocketAttach`, `NavAgent`) and resolves all gameplay schema
    /// components (`ComponentId >= 1024`), verifying every layout against the world's registry.
    pub fn from_sealed_world(
        world: &World,
        schema: Option<&ComponentSchemaFile>,
    ) -> ScriptResult<Self> {
        if !world.is_sealed() {
            return Err(ScriptError::Ecs(EcsError::RegistryNotSealed));
        }

        let mut catalog = Self::default();
        let registry = world.component_registry();

        for native in native_sim_layouts() {
            if let Some(desc) = registry.get(native.id) {
                if desc.name == native.name {
                    registry.verify_layout(native.id, native.size, native.align)?;
                    catalog.insert_layout(native)?;
                }
            }
        }

        if let Some(schema_file) = schema {
            schema_file.validate()?;
            for (name, def) in &schema_file.components {
                let computed = compute_schema_component_layout(name, def)?;
                let id = registry
                    .id_by_name(name)
                    .ok_or_else(|| ScriptError::UnknownComponent(name.clone()))?;
                if id.0 < GAMEPLAY_COMPONENT_ID_MIN {
                    return Err(ScriptError::SchemaError(format!(
                        "gameplay component '{name}' resolved to native ComponentId({})",
                        id.0
                    )));
                }
                registry.verify_layout(id, computed.size, computed.align)?;
                let layout = ComponentLayout {
                    id,
                    name: name.clone(),
                    size: computed.size,
                    align: computed.align,
                    is_native: false,
                    fields: computed.fields,
                    float_offsets: computed.float_offsets,
                    bool_offsets: computed.bool_offsets,
                    padding_ranges: computed.padding_ranges,
                    default_bytes: computed.default_bytes,
                };
                catalog.insert_layout(layout)?;
            }
        }

        Ok(catalog)
    }

    fn insert_layout(&mut self, layout: ComponentLayout) -> ScriptResult<()> {
        if self.by_id.contains_key(&layout.id) || self.by_name.contains_key(&layout.name) {
            return Err(ScriptError::SchemaError(format!(
                "duplicate component catalog entry '{}' (ComponentId({}))",
                layout.name, layout.id.0
            )));
        }
        let id = layout.id;
        let name = layout.name.clone();
        self.by_id.insert(id, layout);
        self.by_name.insert(name, id);
        Ok(())
    }

    /// Looks up a [`ComponentLayout`] by canonical component name.
    pub fn by_name(&self, name: &str) -> Option<&ComponentLayout> {
        let id = self.by_name.get(name)?;
        self.by_id.get(id)
    }

    /// Looks up a [`ComponentLayout`] by sealed [`ComponentId`].
    pub fn by_id(&self, id: ComponentId) -> Option<&ComponentLayout> {
        self.by_id.get(&id)
    }

    /// Iterates over all cataloged [`ComponentLayout`] entries in ascending [`ComponentId`] order.
    pub fn iter(&self) -> btree_map::Values<'_, ComponentId, ComponentLayout> {
        self.by_id.values()
    }

    /// Returns the number of components in the catalog.
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Returns `true` if the catalog contains no components.
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// Canonicalizes a single row of component `id` in place (`-0.0 -> +0.0`, canonical `NaN`,
    /// and zeroed padding ranges).
    pub fn canonicalize_component_bytes(
        &self,
        id: ComponentId,
        row_bytes: &mut [u8],
    ) -> ScriptResult<()> {
        let layout = self
            .by_id
            .get(&id)
            .ok_or_else(|| ScriptError::UnknownComponent(format!("ComponentId({})", id.0)))?;
        layout.canonicalize_row_bytes(row_bytes)
    }

    /// Canonicalizes a tightly packed batch of rows for component `id` in place.
    pub fn canonicalize_component_batch_bytes(
        &self,
        id: ComponentId,
        batch_bytes: &mut [u8],
    ) -> ScriptResult<()> {
        let layout = self
            .by_id
            .get(&id)
            .ok_or_else(|| ScriptError::UnknownComponent(format!("ComponentId({})", id.0)))?;
        if layout.size == 0 {
            if !batch_bytes.is_empty() {
                return Err(ScriptError::InvalidFieldLayout(format!(
                    "zero-sized component '{}' expects 0 batch bytes, got {}",
                    layout.name,
                    batch_bytes.len()
                )));
            }
            return Ok(());
        }
        if batch_bytes.len() % layout.size != 0 {
            return Err(ScriptError::InvalidFieldLayout(format!(
                "component '{}' batch length {} is not a multiple of stride {}",
                layout.name,
                batch_bytes.len(),
                layout.size
            )));
        }
        if !layout.needs_canonicalization() || batch_bytes.is_empty() {
            return Ok(());
        }
        if layout.is_dense_f32_only() {
            canonicalize_f32_slice_in_place(batch_bytes);
            return Ok(());
        }
        for row in batch_bytes.chunks_exact_mut(layout.size) {
            layout.canonicalize_row_bytes_unchecked(row);
        }
        Ok(())
    }

    /// Applies typed JSON field overrides onto `row_bytes` atomically and canonicalizes the row.
    ///
    /// If any field name is unknown or any JSON value fails type/range validation, `row_bytes`
    /// is left completely unmodified.
    pub fn encode_field_overrides(
        &self,
        id: ComponentId,
        row_bytes: &mut [u8],
        overrides: &BTreeMap<String, serde_json::Value>,
    ) -> ScriptResult<()> {
        let layout = self
            .by_id
            .get(&id)
            .ok_or_else(|| ScriptError::UnknownComponent(format!("ComponentId({})", id.0)))?;
        if row_bytes.len() != layout.size {
            return Err(ScriptError::InvalidFieldLayout(format!(
                "component '{}' expects {} bytes per row, got {}",
                layout.name,
                layout.size,
                row_bytes.len()
            )));
        }

        let mut staged = row_bytes.to_vec();
        for (field_name, value) in overrides {
            let field = layout.field(field_name).ok_or_else(|| {
                ScriptError::InvalidFieldLayout(format!(
                    "component '{}' has no field '{field_name}'",
                    layout.name
                ))
            })?;
            encode_json_value_into(
                &layout.name,
                &field.name,
                field.field_type,
                value,
                &mut staged[field.offset..field.offset + field.size],
            )?;
        }
        layout.canonicalize_row_bytes(&mut staged)?;
        row_bytes.copy_from_slice(&staged);
        Ok(())
    }
}

#[inline]
fn canonicalize_f32_slice_in_place(bytes: &mut [u8]) {
    for chunk in bytes.chunks_exact_mut(4) {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if bits == 0x8000_0000 {
            chunk.copy_from_slice(&0u32.to_le_bytes());
        } else if (bits & 0x7fff_ffff) > 0x7f80_0000 && bits != CANONICAL_F32_NAN_BITS {
            chunk.copy_from_slice(&CANONICAL_F32_NAN_BITS.to_le_bytes());
        }
    }
}

#[inline]
fn canonicalize_f32_bits(bits: u32) -> u32 {
    if bits == 0x8000_0000 {
        0u32
    } else if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        CANONICAL_F32_NAN_BITS
    } else {
        bits
    }
}

#[inline]
fn canonicalize_f64_bits(bits: u64) -> u64 {
    if bits == 0x8000_0000_0000_0000 {
        0u64
    } else if (bits & 0x7fff_ffff_ffff_ffff) > 0x7ff0_0000_0000_0000 {
        CANONICAL_F64_NAN_BITS
    } else {
        bits
    }
}

fn is_valid_ascii_ident(ident: &str) -> bool {
    let mut bytes = ident.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn round_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

fn compute_schema_component_layout(
    comp_name: &str,
    def: &ComponentSchemaDef,
) -> ScriptResult<ComputedPodLayout> {
    let mut seen_fields = BTreeSet::new();
    let mut fields = Vec::with_capacity(def.fields.len());
    let mut float_offsets = Vec::new();
    let mut bool_offsets = Vec::new();
    let mut padding_ranges = Vec::new();

    let mut cursor = 0usize;
    let mut max_align = 1usize;

    for field in &def.fields {
        if !is_valid_ascii_ident(&field.name) {
            return Err(ScriptError::SchemaError(format!(
                "component '{comp_name}' contains invalid field identifier '{}'",
                field.name
            )));
        }
        if !seen_fields.insert(field.name.as_str()) {
            return Err(ScriptError::SchemaError(format!(
                "component '{comp_name}' contains duplicate field '{}'",
                field.name
            )));
        }

        let f_size = field.field_type.size();
        let f_align = field.field_type.align();
        max_align = max_align.max(f_align);

        let aligned_offset = round_up(cursor, f_align).ok_or_else(|| {
            ScriptError::InvalidFieldLayout(format!(
                "component '{comp_name}' layout offset overflow at field '{}'",
                field.name
            ))
        })?;
        if aligned_offset > cursor {
            padding_ranges.push(cursor..aligned_offset);
        }

        let end = aligned_offset.checked_add(f_size).ok_or_else(|| {
            ScriptError::InvalidFieldLayout(format!(
                "component '{comp_name}' layout size overflow at field '{}'",
                field.name
            ))
        })?;
        if end > MAX_COMPONENT_SIZE {
            return Err(ScriptError::InvalidFieldLayout(format!(
                "component '{comp_name}' size ({end}) exceeds MAX_COMPONENT_SIZE ({MAX_COMPONENT_SIZE})"
            )));
        }

        fields.push(FieldLayout {
            name: field.name.clone(),
            field_type: field.field_type,
            offset: aligned_offset,
            size: f_size,
        });
        field
            .field_type
            .push_float_offsets(aligned_offset, &mut float_offsets);
        if field.field_type == PodFieldType::Bool {
            bool_offsets.push(aligned_offset);
        }
        cursor = end;
    }

    if max_align > MAX_COMPONENT_ALIGN {
        return Err(ScriptError::InvalidFieldLayout(format!(
            "component '{comp_name}' alignment ({max_align}) exceeds MAX_COMPONENT_ALIGN ({MAX_COMPONENT_ALIGN})"
        )));
    }

    let total_size = round_up(cursor, max_align).ok_or_else(|| {
        ScriptError::InvalidFieldLayout(format!("component '{comp_name}' tail-padding overflow"))
    })?;
    if total_size > MAX_COMPONENT_SIZE {
        return Err(ScriptError::InvalidFieldLayout(format!(
            "component '{comp_name}' padded size ({total_size}) exceeds MAX_COMPONENT_SIZE ({MAX_COMPONENT_SIZE})"
        )));
    }
    if total_size > cursor {
        padding_ranges.push(cursor..total_size);
    }

    validate_component_layout(comp_name, total_size, max_align)?;

    let mut default_bytes = vec![0u8; total_size];
    for (field_def, field_layout) in def.fields.iter().zip(fields.iter()) {
        let dst = &mut default_bytes[field_layout.offset..field_layout.offset + field_layout.size];
        if let Some(default_val) = &field_def.default {
            encode_json_value_into(
                comp_name,
                &field_def.name,
                field_def.field_type,
                default_val,
                dst,
            )?;
        } else if field_def.field_type == PodFieldType::Quat {
            // Identity quaternion `[0.0, 0.0, 0.0, 1.0]`.
            dst[0..4].copy_from_slice(&0.0_f32.to_le_bytes());
            dst[4..8].copy_from_slice(&0.0_f32.to_le_bytes());
            dst[8..12].copy_from_slice(&0.0_f32.to_le_bytes());
            dst[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
        } else if field_def.field_type == PodFieldType::Entity {
            // Canonical invalid sentinel (`EntityId::INVALID`).
            dst[0..4].copy_from_slice(&EntityId::INVALID.index.to_le_bytes());
            dst[4..8].copy_from_slice(&EntityId::INVALID.generation.to_le_bytes());
        }
    }

    // Canonicalize default bytes (padding already zero, ensures `-0.0 -> +0.0` / canonical NaN).
    for range in &padding_ranges {
        default_bytes[range.clone()].fill(0);
    }
    for float_field in &float_offsets {
        match float_field.kind {
            FloatKind::F32 => {
                let slice = &mut default_bytes[float_field.offset..float_field.offset + 4];
                let bits = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                slice.copy_from_slice(&canonicalize_f32_bits(bits).to_le_bytes());
            }
            FloatKind::F64 => {
                let slice = &mut default_bytes[float_field.offset..float_field.offset + 8];
                let bits = u64::from_le_bytes([
                    slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
                ]);
                slice.copy_from_slice(&canonicalize_f64_bits(bits).to_le_bytes());
            }
        }
    }

    Ok(ComputedPodLayout {
        size: total_size,
        align: max_align,
        fields,
        float_offsets,
        bool_offsets,
        padding_ranges,
        default_bytes,
    })
}

fn json_to_f32(comp: &str, field: &str, value: &serde_json::Value) -> ScriptResult<f32> {
    let raw = value.as_f64().ok_or_else(|| {
        ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' expected finite f32 number"
        ))
    })?;
    let v = raw as f32;
    if !v.is_finite() {
        return Err(ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' value {raw} is out of finite f32 range"
        )));
    }
    Ok(f32::from_bits(canonicalize_f32_bits(v.to_bits())))
}

fn json_to_f64(comp: &str, field: &str, value: &serde_json::Value) -> ScriptResult<f64> {
    let v = value.as_f64().ok_or_else(|| {
        ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' expected finite f64 number"
        ))
    })?;
    if !v.is_finite() {
        return Err(ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' value is not finite"
        )));
    }
    Ok(f64::from_bits(canonicalize_f64_bits(v.to_bits())))
}

fn json_to_i64(comp: &str, field: &str, value: &serde_json::Value) -> ScriptResult<i64> {
    value.as_i64().ok_or_else(|| {
        ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' expected signed integer"
        ))
    })
}

fn json_to_u64(comp: &str, field: &str, value: &serde_json::Value) -> ScriptResult<u64> {
    value.as_u64().ok_or_else(|| {
        ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' expected unsigned integer"
        ))
    })
}

fn json_to_f32_array<const N: usize>(
    comp: &str,
    field: &str,
    value: &serde_json::Value,
) -> ScriptResult<[f32; N]> {
    let arr = value.as_array().ok_or_else(|| {
        ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' expected array of {N} numbers"
        ))
    })?;
    if arr.len() != N {
        return Err(ScriptError::SchemaError(format!(
            "component '{comp}' field '{field}' expected {N} elements, got {}",
            arr.len()
        )));
    }
    let mut out = [0.0_f32; N];
    for (slot, item) in out.iter_mut().zip(arr.iter()) {
        *slot = json_to_f32(comp, field, item)?;
    }
    Ok(out)
}

fn encode_json_value_into(
    comp: &str,
    field: &str,
    field_type: PodFieldType,
    value: &serde_json::Value,
    dst: &mut [u8],
) -> ScriptResult<()> {
    debug_assert_eq!(dst.len(), field_type.size());
    match field_type {
        PodFieldType::F32 => {
            let v = json_to_f32(comp, field, value)?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::F64 => {
            let v = json_to_f64(comp, field, value)?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::I8 => {
            let raw = json_to_i64(comp, field, value)?;
            let v = i8::try_from(raw).map_err(|_| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' value {raw} out of i8 range"
                ))
            })?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::U8 => {
            let raw = json_to_u64(comp, field, value)?;
            let v = u8::try_from(raw).map_err(|_| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' value {raw} out of u8 range"
                ))
            })?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::I16 => {
            let raw = json_to_i64(comp, field, value)?;
            let v = i16::try_from(raw).map_err(|_| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' value {raw} out of i16 range"
                ))
            })?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::U16 => {
            let raw = json_to_u64(comp, field, value)?;
            let v = u16::try_from(raw).map_err(|_| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' value {raw} out of u16 range"
                ))
            })?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::I32 => {
            let raw = json_to_i64(comp, field, value)?;
            let v = i32::try_from(raw).map_err(|_| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' value {raw} out of i32 range"
                ))
            })?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::U32 => {
            let raw = json_to_u64(comp, field, value)?;
            let v = u32::try_from(raw).map_err(|_| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' value {raw} out of u32 range"
                ))
            })?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::I64 => {
            let v = json_to_i64(comp, field, value)?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::U64 => {
            let v = json_to_u64(comp, field, value)?;
            dst.copy_from_slice(&v.to_le_bytes());
        }
        PodFieldType::Bool => {
            let v = value.as_bool().ok_or_else(|| {
                ScriptError::SchemaError(format!(
                    "component '{comp}' field '{field}' expected boolean"
                ))
            })?;
            dst[0] = u8::from(v);
        }
        PodFieldType::Vec2 => {
            let arr = json_to_f32_array::<2>(comp, field, value)?;
            for (i, item) in arr.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&item.to_le_bytes());
            }
        }
        PodFieldType::Vec3 => {
            let arr = json_to_f32_array::<3>(comp, field, value)?;
            for (i, item) in arr.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&item.to_le_bytes());
            }
        }
        PodFieldType::Vec4 | PodFieldType::Quat => {
            let arr = json_to_f32_array::<4>(comp, field, value)?;
            for (i, item) in arr.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&item.to_le_bytes());
            }
        }
        PodFieldType::Entity => {
            let entity = match value {
                serde_json::Value::Null => EntityId::INVALID,
                serde_json::Value::Array(arr) if arr.len() == 2 => {
                    let index =
                        u32::try_from(json_to_u64(comp, field, &arr[0])?).map_err(|_| {
                            ScriptError::SchemaError(format!(
                                "component '{comp}' field '{field}' entity index out of u32 range"
                            ))
                        })?;
                    let generation =
                        u32::try_from(json_to_u64(comp, field, &arr[1])?).map_err(|_| {
                            ScriptError::SchemaError(format!(
                                "component '{comp}' field '{field}' entity generation out of u32 range"
                            ))
                        })?;
                    EntityId { index, generation }
                }
                serde_json::Value::Object(map) => {
                    if map.len() != 2
                        || !map.contains_key("index")
                        || !map.contains_key("generation")
                    {
                        return Err(ScriptError::SchemaError(format!(
                            "component '{comp}' field '{field}' entity object must contain exactly 'index' and 'generation'"
                        )));
                    }
                    let index =
                        u32::try_from(json_to_u64(comp, field, &map["index"])?).map_err(|_| {
                            ScriptError::SchemaError(format!(
                                "component '{comp}' field '{field}' entity index out of u32 range"
                            ))
                        })?;
                    let generation = u32::try_from(json_to_u64(comp, field, &map["generation"])?)
                        .map_err(|_| {
                        ScriptError::SchemaError(format!(
                            "component '{comp}' field '{field}' entity generation out of u32 range"
                        ))
                    })?;
                    EntityId { index, generation }
                }
                _ => {
                    return Err(ScriptError::SchemaError(format!(
                        "component '{comp}' field '{field}' expected null, [index, generation], or {{index, generation}}"
                    )));
                }
            };
            dst[0..4].copy_from_slice(&entity.index.to_le_bytes());
            dst[4..8].copy_from_slice(&entity.generation.to_le_bytes());
        }
        PodFieldType::Handle => {
            let raw = match value {
                serde_json::Value::Null => 0u32,
                other => u32::try_from(json_to_u64(comp, field, other)?).map_err(|_| {
                    ScriptError::SchemaError(format!(
                        "component '{comp}' field '{field}' handle raw value out of u32 range"
                    ))
                })?,
            };
            dst.copy_from_slice(&raw.to_le_bytes());
        }
    }
    Ok(())
}

fn build_native_layout<T: SimComponent + Default>(
    fields: Vec<FieldLayout>,
    padding_ranges: Vec<Range<usize>>,
) -> ComponentLayout {
    let total_size = size_of::<T>();
    let mut covered = vec![false; total_size];
    let mut total_covered = 0usize;
    let mut float_offsets = Vec::new();
    let mut bool_offsets = Vec::new();
    for field in &fields {
        assert_eq!(
            field.size,
            field.field_type.size(),
            "native component '{}' field '{}' size mismatch",
            T::NAME,
            field.name
        );
        let end = field
            .offset
            .checked_add(field.size)
            .expect("native component field offset overflow");
        assert!(
            end <= total_size,
            "native component '{}' field '{}' ({}..{end}) exceeds size_of::<T>() ({total_size})",
            T::NAME,
            field.name,
            field.offset
        );
        for slot in &mut covered[field.offset..end] {
            assert!(
                !*slot,
                "native component '{}' field '{}' overlaps another declared byte range",
                T::NAME,
                field.name
            );
            *slot = true;
        }
        total_covered += field.size;
        field
            .field_type
            .push_float_offsets(field.offset, &mut float_offsets);
        if field.field_type == PodFieldType::Bool {
            bool_offsets.push(field.offset);
        }
    }
    for range in &padding_ranges {
        assert!(
            range.start <= range.end && range.end <= total_size,
            "native component '{}' padding range {:?} out of bounds 0..{total_size}",
            T::NAME,
            range
        );
        for slot in &mut covered[range.clone()] {
            assert!(
                !*slot,
                "native component '{}' padding range {:?} overlaps another declared byte range",
                T::NAME,
                range
            );
            *slot = true;
        }
        total_covered += range.end - range.start;
    }
    assert_eq!(
        total_covered,
        total_size,
        "native component '{}' declared fields + padding ({total_covered}) != size_of::<T>() ({total_size})",
        T::NAME
    );
    assert!(
        covered.iter().all(|&b| b),
        "native component '{}' layout does not cover every byte 0..{total_size}",
        T::NAME
    );

    let default_val = T::default();
    let mut default_bytes = bytemuck::bytes_of(&default_val).to_vec();
    let layout = ComponentLayout {
        id: T::COMPONENT_ID,
        name: T::NAME.to_owned(),
        size: total_size,
        align: align_of::<T>(),
        is_native: true,
        fields,
        float_offsets,
        bool_offsets,
        padding_ranges,
        default_bytes: Vec::new(),
    };
    layout
        .canonicalize_row_bytes(&mut default_bytes)
        .expect("native default_bytes length matches size_of::<T>()");
    ComponentLayout {
        default_bytes,
        ..layout
    }
}

fn native_field(name: &str, field_type: PodFieldType, offset: usize) -> FieldLayout {
    FieldLayout {
        name: name.to_owned(),
        field_type,
        offset,
        size: field_type.size(),
    }
}

fn native_sim_layouts() -> [ComponentLayout; 14] {
    let transform = build_native_layout::<Transform3D>(
        vec![
            native_field("pos", PodFieldType::Vec3, offset_of!(Transform3D, pos)),
            native_field("rot", PodFieldType::Quat, offset_of!(Transform3D, rot)),
            native_field("scale", PodFieldType::Vec3, offset_of!(Transform3D, scale)),
        ],
        Vec::new(),
    );

    let cols_base = offset_of!(GlobalTransform3D, cols);
    let global_transform = build_native_layout::<GlobalTransform3D>(
        vec![
            native_field("col0", PodFieldType::Vec4, cols_base),
            native_field("col1", PodFieldType::Vec4, cols_base + 16),
            native_field("col2", PodFieldType::Vec4, cols_base + 32),
            native_field("col3", PodFieldType::Vec4, cols_base + 48),
        ],
        Vec::new(),
    );

    let parent = build_native_layout::<Parent>(
        vec![native_field(
            "entity",
            PodFieldType::Entity,
            offset_of!(Parent, entity),
        )],
        Vec::new(),
    );

    let rb_pad_start = offset_of!(RigidBody, _pad);
    let rigid_body = build_native_layout::<RigidBody>(
        vec![
            native_field(
                "body_type",
                PodFieldType::U8,
                offset_of!(RigidBody, body_type),
            ),
            native_field("flags", PodFieldType::U8, offset_of!(RigidBody, flags)),
            native_field(
                "linear_damping",
                PodFieldType::F32,
                offset_of!(RigidBody, linear_damping),
            ),
            native_field(
                "angular_damping",
                PodFieldType::F32,
                offset_of!(RigidBody, angular_damping),
            ),
            native_field(
                "gravity_scale",
                PodFieldType::F32,
                offset_of!(RigidBody, gravity_scale),
            ),
            native_field(
                "linear_velocity",
                PodFieldType::Vec3,
                offset_of!(RigidBody, linear_velocity),
            ),
            native_field(
                "angular_velocity",
                PodFieldType::Vec3,
                offset_of!(RigidBody, angular_velocity),
            ),
        ],
        core::iter::once(rb_pad_start..rb_pad_start + 2).collect(),
    );

    let col_pad_start = offset_of!(Collider, _pad);
    let collider = build_native_layout::<Collider>(
        vec![
            native_field(
                "shape_kind",
                PodFieldType::U8,
                offset_of!(Collider, shape_kind),
            ),
            native_field("flags", PodFieldType::U8, offset_of!(Collider, flags)),
            native_field(
                "half_extents",
                PodFieldType::Vec3,
                offset_of!(Collider, half_extents),
            ),
            native_field("offset", PodFieldType::Vec3, offset_of!(Collider, offset)),
            native_field(
                "friction",
                PodFieldType::F32,
                offset_of!(Collider, friction),
            ),
            native_field(
                "restitution",
                PodFieldType::F32,
                offset_of!(Collider, restitution),
            ),
            native_field("density", PodFieldType::F32, offset_of!(Collider, density)),
            native_field(
                "collision_groups",
                PodFieldType::U32,
                offset_of!(Collider, collision_groups),
            ),
            native_field(
                "collision_mask",
                PodFieldType::U32,
                offset_of!(Collider, collision_mask),
            ),
        ],
        core::iter::once(col_pad_start..col_pad_start + 2).collect(),
    );

    let cc2d = build_native_layout::<CharacterController2D>(
        vec![
            native_field(
                "desired_translation",
                PodFieldType::Vec2,
                offset_of!(CharacterController2D, desired_translation),
            ),
            native_field(
                "velocity",
                PodFieldType::Vec2,
                offset_of!(CharacterController2D, velocity),
            ),
            native_field(
                "max_slope_climb_cos",
                PodFieldType::F32,
                offset_of!(CharacterController2D, max_slope_climb_cos),
            ),
            native_field(
                "min_slope_slide_cos",
                PodFieldType::F32,
                offset_of!(CharacterController2D, min_slope_slide_cos),
            ),
            native_field(
                "snap_to_ground_dist",
                PodFieldType::F32,
                offset_of!(CharacterController2D, snap_to_ground_dist),
            ),
            native_field(
                "autostep_max_height",
                PodFieldType::F32,
                offset_of!(CharacterController2D, autostep_max_height),
            ),
            native_field(
                "autostep_min_width",
                PodFieldType::F32,
                offset_of!(CharacterController2D, autostep_min_width),
            ),
            native_field(
                "contact_skin",
                PodFieldType::F32,
                offset_of!(CharacterController2D, contact_skin),
            ),
            native_field(
                "ground_normal",
                PodFieldType::Vec2,
                offset_of!(CharacterController2D, ground_normal),
            ),
            native_field(
                "coyote_max_ticks",
                PodFieldType::U16,
                offset_of!(CharacterController2D, coyote_max_ticks),
            ),
            native_field(
                "coyote_remaining_ticks",
                PodFieldType::U16,
                offset_of!(CharacterController2D, coyote_remaining_ticks),
            ),
            native_field(
                "jump_buffer_max_ticks",
                PodFieldType::U16,
                offset_of!(CharacterController2D, jump_buffer_max_ticks),
            ),
            native_field(
                "jump_buffer_remaining_ticks",
                PodFieldType::U16,
                offset_of!(CharacterController2D, jump_buffer_remaining_ticks),
            ),
            native_field(
                "flags",
                PodFieldType::U32,
                offset_of!(CharacterController2D, flags),
            ),
        ],
        Vec::new(),
    );

    let cc3d = build_native_layout::<CharacterController3D>(
        vec![
            native_field(
                "desired_translation",
                PodFieldType::Vec3,
                offset_of!(CharacterController3D, desired_translation),
            ),
            native_field(
                "velocity",
                PodFieldType::Vec3,
                offset_of!(CharacterController3D, velocity),
            ),
            native_field(
                "max_slope_climb_cos",
                PodFieldType::F32,
                offset_of!(CharacterController3D, max_slope_climb_cos),
            ),
            native_field(
                "min_slope_slide_cos",
                PodFieldType::F32,
                offset_of!(CharacterController3D, min_slope_slide_cos),
            ),
            native_field(
                "step_height",
                PodFieldType::F32,
                offset_of!(CharacterController3D, step_height),
            ),
            native_field(
                "step_min_width",
                PodFieldType::F32,
                offset_of!(CharacterController3D, step_min_width),
            ),
            native_field(
                "snap_to_ground_dist",
                PodFieldType::F32,
                offset_of!(CharacterController3D, snap_to_ground_dist),
            ),
            native_field(
                "contact_skin",
                PodFieldType::F32,
                offset_of!(CharacterController3D, contact_skin),
            ),
            native_field(
                "ground_normal",
                PodFieldType::Vec3,
                offset_of!(CharacterController3D, ground_normal),
            ),
            native_field(
                "flags",
                PodFieldType::U32,
                offset_of!(CharacterController3D, flags),
            ),
        ],
        Vec::new(),
    );

    let flipbook_state = build_native_layout::<FlipbookState>(
        vec![
            native_field(
                "start_tick",
                PodFieldType::U64,
                offset_of!(FlipbookState, start_tick),
            ),
            native_field(
                "clip_hash",
                PodFieldType::U32,
                offset_of!(FlipbookState, clip_hash),
            ),
            native_field("flags", PodFieldType::U32, offset_of!(FlipbookState, flags)),
        ],
        Vec::new(),
    );

    let camera_3d = build_native_layout::<Camera3D>(
        vec![
            native_field("target", PodFieldType::Vec3, offset_of!(Camera3D, target)),
            native_field("up", PodFieldType::Vec3, offset_of!(Camera3D, up)),
            native_field("fov_deg", PodFieldType::F32, offset_of!(Camera3D, fov_deg)),
            native_field("near", PodFieldType::F32, offset_of!(Camera3D, near)),
            native_field("far", PodFieldType::F32, offset_of!(Camera3D, far)),
            native_field("flags", PodFieldType::U32, offset_of!(Camera3D, flags)),
        ],
        Vec::new(),
    );

    let skeletal_anim_state = build_native_layout::<SkeletalAnimState>(
        vec![
            native_field(
                "start_tick",
                PodFieldType::U64,
                offset_of!(SkeletalAnimState, start_tick),
            ),
            native_field(
                "clip_hash",
                PodFieldType::U32,
                offset_of!(SkeletalAnimState, clip_hash),
            ),
            native_field(
                "flags",
                PodFieldType::U32,
                offset_of!(SkeletalAnimState, flags),
            ),
        ],
        Vec::new(),
    );

    let point_light = build_native_layout::<PointLight>(
        vec![
            native_field("color", PodFieldType::Vec3, offset_of!(PointLight, color)),
            native_field(
                "intensity",
                PodFieldType::F32,
                offset_of!(PointLight, intensity),
            ),
            native_field("range", PodFieldType::F32, offset_of!(PointLight, range)),
            native_field("flags", PodFieldType::U32, offset_of!(PointLight, flags)),
        ],
        Vec::new(),
    );

    let anim_player = build_native_layout::<AnimPlayer>(
        vec![
            native_field(
                "clip_handle",
                PodFieldType::U32,
                offset_of!(AnimPlayer, clip_handle),
            ),
            native_field(
                "time_ticks",
                PodFieldType::U32,
                offset_of!(AnimPlayer, time_ticks),
            ),
            native_field("speed", PodFieldType::F32, offset_of!(AnimPlayer, speed)),
            native_field(
                "sub_tick_q16",
                PodFieldType::U32,
                offset_of!(AnimPlayer, sub_tick_q16),
            ),
            native_field("flags", PodFieldType::U32, offset_of!(AnimPlayer, flags)),
        ],
        Vec::new(),
    );

    let socket_attach = build_native_layout::<SocketAttach>(
        vec![
            native_field(
                "target_entity",
                PodFieldType::Entity,
                offset_of!(SocketAttach, target_entity),
            ),
            native_field(
                "socket_id",
                PodFieldType::U32,
                offset_of!(SocketAttach, socket_id),
            ),
            native_field("flags", PodFieldType::U32, offset_of!(SocketAttach, flags)),
        ],
        Vec::new(),
    );

    let nav_agent = build_native_layout::<NavAgent>(
        vec![
            native_field("target", PodFieldType::Vec3, offset_of!(NavAgent, target)),
            native_field(
                "desired_velocity",
                PodFieldType::Vec3,
                offset_of!(NavAgent, desired_velocity),
            ),
            native_field(
                "max_speed",
                PodFieldType::F32,
                offset_of!(NavAgent, max_speed),
            ),
            native_field(
                "arrival_radius",
                PodFieldType::F32,
                offset_of!(NavAgent, arrival_radius),
            ),
            native_field(
                "repath_interval_ticks",
                PodFieldType::U16,
                offset_of!(NavAgent, repath_interval_ticks),
            ),
            native_field(
                "ticks_until_repath",
                PodFieldType::U16,
                offset_of!(NavAgent, ticks_until_repath),
            ),
            native_field("flags", PodFieldType::U32, offset_of!(NavAgent, flags)),
        ],
        Vec::new(),
    );

    [
        transform,
        global_transform,
        parent,
        rigid_body,
        collider,
        cc2d,
        cc3d,
        flipbook_state,
        camera_3d,
        skeletal_anim_state,
        point_light,
        anim_player,
        socket_attach,
        nav_agent,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tethys_sim::{SimClock, WorldProfileConfig, register_sim_defaults};

    const SAMPLE_SCHEMA_JSON: &str = r#"{
        "schema_version": 1,
        "components": {
            "ZetaStats": {
                "fields": [
                    { "name": "active", "type": "bool", "default": true },
                    { "name": "score", "type": "f64", "default": -0.0 },
                    { "name": "hp", "type": "f32", "default": 100.0 },
                    { "name": "tag_byte", "type": "u8", "default": 7 }
                ]
            },
            "AlphaMarker": {
                "fields": []
            },
            "MidTarget": {
                "fields": [
                    { "name": "target", "type": "entity", "default": [5, 2] },
                    { "name": "asset", "type": "handle", "default": 12345 },
                    { "name": "offset", "type": "vec3", "default": [-0.0, 2.5, 3.0] },
                    { "name": "orient", "type": "quat" }
                ]
            }
        }
    }"#;

    #[test]
    fn schema_parses_stages_lexicographically_and_computes_c_layout() {
        let schema = ComponentSchemaFile::from_json_str(SAMPLE_SCHEMA_JSON).unwrap();

        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        schema.stage_into_world(&mut world).unwrap();

        // Must fail before seal.
        assert_eq!(
            ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap_err(),
            ScriptError::Ecs(EcsError::RegistryNotSealed)
        );

        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();

        // 14 native + 3 gameplay = 17 catalog entries.
        assert_eq!(catalog.len(), 17);
        assert!(!catalog.is_empty());

        // Lexicographical gameplay ComponentId >= 1024 assignment.
        let alpha = catalog.by_name("AlphaMarker").unwrap();
        let mid = catalog.by_name("MidTarget").unwrap();
        let zeta = catalog.by_name("ZetaStats").unwrap();
        assert_eq!(alpha.id, ComponentId(1024));
        assert_eq!(mid.id, ComponentId(1025));
        assert_eq!(zeta.id, ComponentId(1026));
        assert!(!alpha.is_native);
        assert_eq!(alpha.size, 0);
        assert_eq!(alpha.align, 1);

        // ZetaStats C-style layout:
        // active (bool): offset 0 (1B), pad 1..8 (7B)
        // score (f64):   offset 8 (8B)
        // hp (f32):      offset 16 (4B)
        // tag_byte (u8): offset 20 (1B), tail pad 21..24 (3B)
        assert_eq!(zeta.size, 24);
        assert_eq!(zeta.align, 8);
        assert_eq!(zeta.padding_ranges, vec![1..8, 21..24]);
        assert_eq!(
            zeta.float_offsets,
            vec![
                FloatFieldOffset {
                    offset: 8,
                    kind: FloatKind::F64
                },
                FloatFieldOffset {
                    offset: 16,
                    kind: FloatKind::F32
                },
            ]
        );
        // Default bytes canonicalized (-0.0 -> +0.0) and padding zeroed.
        assert_eq!(zeta.default_bytes[0], 1);
        assert_eq!(&zeta.default_bytes[1..8], &[0u8; 7]);
        assert_eq!(
            u64::from_le_bytes(zeta.default_bytes[8..16].try_into().unwrap()),
            0u64
        );
        assert_eq!(
            f32::from_le_bytes(zeta.default_bytes[16..20].try_into().unwrap()),
            100.0_f32
        );
        assert_eq!(zeta.default_bytes[20], 7);
        assert_eq!(&zeta.default_bytes[21..24], &[0u8; 3]);

        // MidTarget: entity(8) + handle(4) + vec3(12) + quat(16) = 40B, align 4, quat default = identity.
        assert_eq!(mid.size, 40);
        assert_eq!(mid.align, 4);
        assert!(mid.padding_ranges.is_empty());
        assert_eq!(
            u32::from_le_bytes(mid.default_bytes[0..4].try_into().unwrap()),
            5
        );
        assert_eq!(
            u32::from_le_bytes(mid.default_bytes[4..8].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(mid.default_bytes[8..12].try_into().unwrap()),
            12345
        );
        // -0.0 in offset.x normalized to +0.0.
        assert_eq!(
            u32::from_le_bytes(mid.default_bytes[12..16].try_into().unwrap()),
            0u32
        );
        // Omitted quat default is [0, 0, 0, 1].
        assert_eq!(
            f32::from_le_bytes(mid.default_bytes[36..40].try_into().unwrap()),
            1.0_f32
        );
    }

    #[test]
    fn schema_rejects_invalid_inputs() {
        // Wrong schema_version.
        assert!(matches!(
            ComponentSchemaFile::from_json_str(r#"{"schema_version": 2, "components": {}}"#),
            Err(ScriptError::SchemaError(_))
        ));

        // Unknown top-level or field keys (`deny_unknown_fields`).
        assert!(matches!(
            ComponentSchemaFile::from_json_str(
                r#"{"schema_version": 1, "extra": 1, "components": {}}"#
            ),
            Err(ScriptError::SchemaError(_))
        ));
        assert!(matches!(
            ComponentSchemaFile::from_json_str(
                r#"{"schema_version": 1, "components": {"A": {"fields": [{"name": "x", "type": "f32", "bogus": 1}]}}}"#
            ),
            Err(ScriptError::SchemaError(_))
        ));

        // Native component name collision.
        assert!(matches!(
            ComponentSchemaFile::from_json_str(
                r#"{"schema_version": 1, "components": {"Transform3D": {"fields": []}}}"#
            ),
            Err(ScriptError::SchemaError(_))
        ));

        // Duplicate field names.
        assert!(matches!(
            ComponentSchemaFile::from_json_str(
                r#"{"schema_version": 1, "components": {"Dup": {"fields": [{"name": "x", "type": "f32"}, {"name": "x", "type": "i32"}]}}}"#
            ),
            Err(ScriptError::SchemaError(_))
        ));

        // Invalid identifier.
        assert!(matches!(
            ComponentSchemaFile::from_json_str(
                r#"{"schema_version": 1, "components": {"1Bad": {"fields": []}}}"#
            ),
            Err(ScriptError::SchemaError(_))
        ));

        // Invalid default type / out-of-range integer.
        assert!(matches!(
            ComponentSchemaFile::from_json_str(
                r#"{"schema_version": 1, "components": {"BadDef": {"fields": [{"name": "b", "type": "u8", "default": 300}]}}}"#
            ),
            Err(ScriptError::SchemaError(_))
        ));

        // Oversize component (> 4096 bytes).
        let mut huge_fields = Vec::new();
        for i in 0..257 {
            huge_fields.push(FieldSchemaDef {
                name: format!("v{i}"),
                field_type: PodFieldType::Vec4,
                default: None,
            });
        }
        let mut comps = BTreeMap::new();
        comps.insert(
            "TooBig".to_owned(),
            ComponentSchemaDef {
                fields: huge_fields,
            },
        );
        let huge_schema = ComponentSchemaFile {
            schema_version: 1,
            components: comps,
        };
        assert!(matches!(
            huge_schema.validate(),
            Err(ScriptError::InvalidFieldLayout(_))
        ));
    }

    #[test]
    fn canonicalization_normalizes_native_and_dynamic_floats_and_zeroes_padding() {
        let schema = ComponentSchemaFile::from_json_str(SAMPLE_SCHEMA_JSON).unwrap();
        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();

        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();

        // 1. Native RigidBody: _pad bytes 2..4 + f32 fields (-0.0 and signaling NaN).
        let rb_layout = catalog.by_name("RigidBody").unwrap();
        assert!(rb_layout.is_native);
        assert_eq!(rb_layout.id, RigidBody::COMPONENT_ID);
        assert_eq!(
            rb_layout.padding_ranges.as_slice(),
            core::slice::from_ref(&(2..4))
        );
        assert_eq!(rb_layout.float_offsets.len(), 9);

        let dirty_rb = RigidBody {
            body_type: 1,
            flags: 3,
            _pad: [0xAA, 0xBB],
            linear_damping: -0.0,
            angular_damping: f32::from_bits(0x7fa0_0001),
            gravity_scale: 1.0,
            linear_velocity: [-0.0, f32::from_bits(0xffc0_1234), 2.0],
            angular_velocity: [0.5, -0.0, -0.0],
        };
        let mut rb_bytes = bytemuck::bytes_of(&dirty_rb).to_vec();
        catalog
            .canonicalize_component_bytes(RigidBody::COMPONENT_ID, &mut rb_bytes)
            .unwrap();
        let clean_rb: &RigidBody = bytemuck::from_bytes(&rb_bytes);
        assert_eq!(clean_rb.body_type, 1);
        assert_eq!(clean_rb.flags, 3);
        assert_eq!(clean_rb._pad, [0, 0]);
        assert_eq!(clean_rb.linear_damping.to_bits(), 0);
        assert_eq!(clean_rb.angular_damping.to_bits(), CANONICAL_F32_NAN_BITS);
        assert_eq!(clean_rb.linear_velocity[0].to_bits(), 0);
        assert_eq!(
            clean_rb.linear_velocity[1].to_bits(),
            CANONICAL_F32_NAN_BITS
        );
        assert_eq!(clean_rb.angular_velocity[1].to_bits(), 0);
        assert_eq!(clean_rb.angular_velocity[2].to_bits(), 0);

        // 2. Native GlobalTransform3D: all 16 f32 entries canonicalized.
        let gt_layout = catalog.by_name("GlobalTransform3D").unwrap();
        assert_eq!(gt_layout.float_offsets.len(), 16);
        let mut gt_bytes = vec![0u8; 64];
        for i in 0..16 {
            let bits = if i % 2 == 0 {
                (-0.0_f32).to_bits()
            } else {
                0x7f80_0001_u32 + (i as u32)
            };
            gt_bytes[i * 4..(i + 1) * 4].copy_from_slice(&bits.to_le_bytes());
        }
        catalog
            .canonicalize_component_bytes(GlobalTransform3D::COMPONENT_ID, &mut gt_bytes)
            .unwrap();
        for i in 0..16 {
            let bits = u32::from_le_bytes(gt_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            let expected = if i % 2 == 0 {
                0u32
            } else {
                CANONICAL_F32_NAN_BITS
            };
            assert_eq!(bits, expected);
        }

        // 3. Dynamic ZetaStats batch canonicalization (2 rows with f64 + f32 + padding garbage).
        let zeta = catalog.by_name("ZetaStats").unwrap();
        let mut batch = vec![0xFFu8; zeta.size * 2];
        for row_idx in 0..2 {
            let row = &mut batch[row_idx * zeta.size..(row_idx + 1) * zeta.size];
            row[0] = 1;
            row[8..16].copy_from_slice(&0x7ff0_0000_0000_0042_u64.to_le_bytes());
            row[16..20].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
            row[20] = 9;
        }
        catalog
            .canonicalize_component_batch_bytes(zeta.id, &mut batch)
            .unwrap();
        for row_idx in 0..2 {
            let row = &batch[row_idx * zeta.size..(row_idx + 1) * zeta.size];
            assert_eq!(row[0], 1);
            assert_eq!(&row[1..8], &[0u8; 7]);
            assert_eq!(
                u64::from_le_bytes(row[8..16].try_into().unwrap()),
                CANONICAL_F64_NAN_BITS
            );
            assert_eq!(u32::from_le_bytes(row[16..20].try_into().unwrap()), 0u32);
            assert_eq!(row[20], 9);
            assert_eq!(&row[21..24], &[0u8; 3]);
        }

        // 4. encode_field_overrides updates valid fields & rejects bad overrides atomically.
        let mut row = zeta.default_bytes.clone();
        let mut overrides = BTreeMap::new();
        overrides.insert("hp".to_owned(), serde_json::json!(42.5));
        overrides.insert("score".to_owned(), serde_json::json!(-0.0));
        catalog
            .encode_field_overrides(zeta.id, &mut row, &overrides)
            .unwrap();
        assert_eq!(
            f32::from_le_bytes(row[16..20].try_into().unwrap()),
            42.5_f32
        );
        assert_eq!(u64::from_le_bytes(row[8..16].try_into().unwrap()), 0u64);

        let snapshot_before = row.clone();
        let mut bad_overrides = BTreeMap::new();
        bad_overrides.insert("hp".to_owned(), serde_json::json!(1.0));
        bad_overrides.insert("nonexistent".to_owned(), serde_json::json!(5));
        assert!(matches!(
            catalog.encode_field_overrides(zeta.id, &mut row, &bad_overrides),
            Err(ScriptError::InvalidFieldLayout(_))
        ));
        assert_eq!(row, snapshot_before, "failed override must be atomic");
    }

    #[test]
    fn all_fourteen_native_components_match_exact_sizes_and_float_counts() {
        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        world.seal().unwrap();

        let catalog = ComponentCatalog::from_sealed_world(&world, None).unwrap();
        assert_eq!(catalog.len(), 14);

        let expected: &[(&str, ComponentId, usize, usize, usize, usize)] = &[
            ("Transform3D", Transform3D::COMPONENT_ID, 40, 4, 10, 0),
            (
                "GlobalTransform3D",
                GlobalTransform3D::COMPONENT_ID,
                64,
                4,
                16,
                0,
            ),
            ("Parent", Parent::COMPONENT_ID, 8, 4, 0, 0),
            ("RigidBody", RigidBody::COMPONENT_ID, 40, 4, 9, 1),
            ("Collider", Collider::COMPONENT_ID, 48, 4, 9, 1),
            (
                "CharacterController2D",
                CharacterController2D::COMPONENT_ID,
                60,
                4,
                12,
                0,
            ),
            (
                "CharacterController3D",
                CharacterController3D::COMPONENT_ID,
                64,
                4,
                15,
                0,
            ),
            ("FlipbookState", FlipbookState::COMPONENT_ID, 16, 8, 0, 0),
            ("Camera3D", Camera3D::COMPONENT_ID, 40, 4, 9, 0),
            (
                "SkeletalAnimState",
                SkeletalAnimState::COMPONENT_ID,
                16,
                8,
                0,
                0,
            ),
            ("PointLight", PointLight::COMPONENT_ID, 24, 4, 5, 0),
            ("AnimPlayer", AnimPlayer::COMPONENT_ID, 20, 4, 1, 0),
            ("SocketAttach", SocketAttach::COMPONENT_ID, 16, 4, 0, 0),
            ("NavAgent", NavAgent::COMPONENT_ID, 40, 4, 8, 0),
        ];

        for &(name, id, size, align, float_count, pad_count) in expected {
            let layout = catalog.by_name(name).unwrap();
            assert_eq!(catalog.by_id(id), Some(layout));
            assert!(layout.is_native);
            assert_eq!(layout.size, size, "size mismatch for {name}");
            assert_eq!(layout.align, align, "align mismatch for {name}");
            assert_eq!(
                layout.float_offsets.len(),
                float_count,
                "float offset count mismatch for {name}"
            );
            assert_eq!(
                layout.padding_ranges.len(),
                pad_count,
                "padding range count mismatch for {name}"
            );
            assert_eq!(layout.default_bytes.len(), size);
        }
    }

    #[test]
    fn entity_defaults_encode_canonical_invalid_for_omitted_and_null() {
        let json = r#"{
            "schema_version": 1,
            "components": {
                "EntityLinks": {
                    "fields": [
                        { "name": "omitted_target", "type": "entity" },
                        { "name": "null_target", "type": "entity", "default": null }
                    ]
                }
            }
        }"#;
        let schema = ComponentSchemaFile::from_json_str(json).unwrap();
        let mut world = World::new();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();

        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();
        let layout = catalog.by_name("EntityLinks").unwrap();
        let expected_invalid = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0];
        assert_eq!(&layout.default_bytes[0..8], &expected_invalid);
        assert_eq!(&layout.default_bytes[8..16], &expected_invalid);

        // Explicit JSON null override also encodes EntityId::INVALID.
        let mut row = vec![0x11u8; layout.size];
        let mut overrides = BTreeMap::new();
        overrides.insert("omitted_target".to_owned(), serde_json::Value::Null);
        overrides.insert("null_target".to_owned(), serde_json::Value::Null);
        catalog
            .encode_field_overrides(layout.id, &mut row, &overrides)
            .unwrap();
        assert_eq!(&row[0..8], &expected_invalid);
        assert_eq!(&row[8..16], &expected_invalid);
    }

    #[test]
    fn schema_rejects_duplicate_component_keys() {
        let dup_json = r#"{
            "schema_version": 1,
            "components": {
                "Health": { "fields": [{ "name": "hp", "type": "f32" }] },
                "Health": { "fields": [{ "name": "hp", "type": "i32" }] }
            }
        }"#;
        let err = ComponentSchemaFile::from_json_str(dup_json).unwrap_err();
        assert!(
            matches!(err, ScriptError::SchemaError(ref msg) if msg.contains("duplicate component definition 'Health'")),
            "expected duplicate component error, got {err:?}"
        );
    }

    #[test]
    fn canonicalize_row_bytes_clamps_nonzero_bool_and_validates_length() {
        let schema = ComponentSchemaFile::from_json_str(SAMPLE_SCHEMA_JSON).unwrap();
        let mut world = World::new();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();

        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();
        let zeta = catalog.by_name("ZetaStats").unwrap();
        assert_eq!(zeta.bool_offsets, vec![0]);

        // Raw non-zero bool byte (e.g. Luau buffer.writeu8(buf, 0, 42)) clamps to 1.
        let mut row = zeta.default_bytes.clone();
        row[0] = 42;
        zeta.canonicalize_row_bytes(&mut row).unwrap();
        assert_eq!(row[0], 1);

        // Zero bool byte remains 0.
        row[0] = 0;
        zeta.canonicalize_row_bytes(&mut row).unwrap();
        assert_eq!(row[0], 0);

        // Wrong row length returns InvalidFieldLayout error instead of panicking.
        let mut short = vec![0u8; zeta.size - 1];
        assert!(matches!(
            zeta.canonicalize_row_bytes(&mut short),
            Err(ScriptError::InvalidFieldLayout(_))
        ));
    }
}
