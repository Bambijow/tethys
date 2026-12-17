//! Structured, machine-parseable `ERR_ASSET_*` diagnostics for `tethys-assets`.

use serde::{Deserialize, Serialize};

/// Stable `SCREAMING_SNAKE_CASE` error classification codes for `tethys-assets`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AssetErrorCode {
    /// Unsafe, non-relative, or malformed asset path (`"ERR_ASSET_INVALID_PATH"`).
    ErrAssetInvalidPath,
    /// Invalid symbol, bone, socket, animation clip, or material slot identifier (`"ERR_ASSET_INVALID_IDENTIFIER"`).
    ErrAssetInvalidIdentifier,
    /// Filesystem I/O failure (`"ERR_ASSET_IO"`).
    ErrAssetIo,
    /// Source asset parse or structural decoding error (`"ERR_ASSET_PARSE"`).
    ErrAssetParse,
    /// Unsupported asset format, extension, or unimplemented stub (`"ERR_ASSET_UNSUPPORTED_FORMAT"`).
    ErrAssetUnsupportedFormat,
    /// Zero, non-finite, or non-uniform collider/import scale (`"ERR_ASSET_INVALID_SCALE"`).
    ErrAssetInvalidScale,
    /// Empty, degenerate, or `None` collider geometry (`"ERR_ASSET_INVALID_COLLIDER"`).
    ErrAssetInvalidCollider,
    /// JSON Schema Draft 2020-12 or manifest/options invariant violation (`"ERR_ASSET_SCHEMA_VIOLATION"`).
    ErrAssetSchemaViolation,
    /// Payload or header exceeds configured memory safety bound (`"ERR_ASSET_MEMORY_LIMIT"`).
    ErrAssetMemoryLimit,
    /// Magic mismatch, unsupported version, truncated buffer, or non-finite value in cooked binary (`"ERR_ASSET_CORRUPT_COOKED"`).
    ErrAssetCorruptCooked,
    /// Corrupted or unreadable cache metadata entry (`"ERR_ASSET_CACHE_CORRUPT"`).
    ErrAssetCacheCorrupt,
    /// Referenced asset or cooked artifact was not found (`"ERR_ASSET_NOT_FOUND"`).
    ErrAssetNotFound,
}

impl AssetErrorCode {
    /// Returns the canonical `ERR_ASSET_*` string representation of this error code.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ErrAssetInvalidPath => "ERR_ASSET_INVALID_PATH",
            Self::ErrAssetInvalidIdentifier => "ERR_ASSET_INVALID_IDENTIFIER",
            Self::ErrAssetIo => "ERR_ASSET_IO",
            Self::ErrAssetParse => "ERR_ASSET_PARSE",
            Self::ErrAssetUnsupportedFormat => "ERR_ASSET_UNSUPPORTED_FORMAT",
            Self::ErrAssetInvalidScale => "ERR_ASSET_INVALID_SCALE",
            Self::ErrAssetInvalidCollider => "ERR_ASSET_INVALID_COLLIDER",
            Self::ErrAssetSchemaViolation => "ERR_ASSET_SCHEMA_VIOLATION",
            Self::ErrAssetMemoryLimit => "ERR_ASSET_MEMORY_LIMIT",
            Self::ErrAssetCorruptCooked => "ERR_ASSET_CORRUPT_COOKED",
            Self::ErrAssetCacheCorrupt => "ERR_ASSET_CACHE_CORRUPT",
            Self::ErrAssetNotFound => "ERR_ASSET_NOT_FOUND",
        }
    }
}

impl core::fmt::Display for AssetErrorCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured error type returned across `tethys-assets` ingestion, cache, cooked binary codecs,
/// schema validation, and runtime catalog lookups.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AssetError {
    /// Unsafe or malformed workspace-relative asset path.
    #[error("[ERR_ASSET_INVALID_PATH] invalid asset path '{path}': {reason}")]
    InvalidPath {
        /// Offending raw path string.
        path: String,
        /// Human-readable rejection reason.
        reason: String,
    },

    /// Malformed bone, socket, animation clip, tag, or material slot identifier.
    #[error("[ERR_ASSET_INVALID_IDENTIFIER] invalid identifier '{identifier}': {reason}")]
    InvalidIdentifier {
        /// Offending raw identifier string.
        identifier: String,
        /// Human-readable rejection reason.
        reason: String,
    },

    /// Filesystem read, stat, or atomic write error.
    #[error("[ERR_ASSET_IO] I/O error{}: {reason}", path.as_deref().map(|p| format!(" at '{p}'")).unwrap_or_default())]
    Io {
        /// Optional path associated with the I/O failure.
        path: Option<String>,
        /// Underlying OS or filesystem error message.
        reason: String,
    },

    /// Source asset format parsing error.
    #[error("[ERR_ASSET_PARSE] failed to parse {format}: {reason}")]
    Parse {
        /// Source format name (e.g. `"gltf"`, `"aseprite"`, `"png"`, `"ktx2"`, `"wav"`, `"ogg"`).
        format: String,
        /// Detailed failure explanation.
        reason: String,
    },

    /// Unsupported asset format, feature, or unimplemented ingestion stub.
    #[error("[ERR_ASSET_UNSUPPORTED_FORMAT] unsupported format ({format}): {reason}")]
    UnsupportedFormat {
        /// Format or subsystem identifier.
        format: String,
        /// Explanation of what is unsupported.
        reason: String,
    },

    /// Zero, non-finite, or shape-incompatible world/import scale.
    #[error("[ERR_ASSET_INVALID_SCALE] invalid scale: {reason}")]
    InvalidScale {
        /// Detailed explanation of the scale violation.
        reason: String,
    },

    /// Empty, degenerate, or `CookedColliderShape::None` collider failure.
    #[error("[ERR_ASSET_INVALID_COLLIDER] invalid collider: {reason}")]
    InvalidCollider {
        /// Detailed explanation of the collider failure.
        reason: String,
    },

    /// JSON Schema Draft 2020-12 or manifest/import-options contract violation.
    #[error("[ERR_ASSET_SCHEMA_VIOLATION] schema violation at '{json_path}': {reason}")]
    SchemaViolation {
        /// RFC 6901 JSON Pointer (`""` for root).
        json_path: String,
        /// Detailed validation message.
        reason: String,
    },

    /// Input file or cooked binary payload exceeds memory bounds.
    #[error(
        "[ERR_ASSET_MEMORY_LIMIT] {context} size ({actual_bytes} bytes) exceeds limit ({limit_bytes} bytes)"
    )]
    MemoryLimit {
        /// Subsystem or artifact description.
        context: String,
        /// Observed or declared byte size.
        actual_bytes: u64,
        /// Maximum permitted byte size.
        limit_bytes: u64,
    },

    /// Magic mismatch, bad format version, out-of-bounds index, or non-finite float in cooked binary.
    #[error("[ERR_ASSET_CORRUPT_COOKED] corrupt cooked {artifact}: {reason}")]
    CorruptCooked {
        /// Artifact kind or extension (e.g. `".tmesh"`, `".tcol"`, `"KTX2"`).
        artifact: String,
        /// Detailed corruption diagnostic.
        reason: String,
    },

    /// Corrupted cache index or cache record JSON.
    #[error("[ERR_ASSET_CACHE_CORRUPT] corrupt cache{}: {reason}", path.as_deref().map(|p| format!(" at '{p}'")).unwrap_or_default())]
    CacheCorrupt {
        /// Optional path to the corrupt cache file.
        path: Option<String>,
        /// Detailed failure explanation.
        reason: String,
    },

    /// Asset ID, content hash, or cooked file was not found.
    #[error("[ERR_ASSET_NOT_FOUND] asset not found: '{asset_id}'")]
    NotFound {
        /// Missing asset path, hash, or artifact path.
        asset_id: String,
    },
}

impl AssetError {
    /// Returns the typed [`AssetErrorCode`] discriminant for this error.
    #[inline]
    pub const fn error_code(&self) -> AssetErrorCode {
        match self {
            Self::InvalidPath { .. } => AssetErrorCode::ErrAssetInvalidPath,
            Self::InvalidIdentifier { .. } => AssetErrorCode::ErrAssetInvalidIdentifier,
            Self::Io { .. } => AssetErrorCode::ErrAssetIo,
            Self::Parse { .. } => AssetErrorCode::ErrAssetParse,
            Self::UnsupportedFormat { .. } => AssetErrorCode::ErrAssetUnsupportedFormat,
            Self::InvalidScale { .. } => AssetErrorCode::ErrAssetInvalidScale,
            Self::InvalidCollider { .. } => AssetErrorCode::ErrAssetInvalidCollider,
            Self::SchemaViolation { .. } => AssetErrorCode::ErrAssetSchemaViolation,
            Self::MemoryLimit { .. } => AssetErrorCode::ErrAssetMemoryLimit,
            Self::CorruptCooked { .. } => AssetErrorCode::ErrAssetCorruptCooked,
            Self::CacheCorrupt { .. } => AssetErrorCode::ErrAssetCacheCorrupt,
            Self::NotFound { .. } => AssetErrorCode::ErrAssetNotFound,
        }
    }

    /// Returns the stable machine-readable `ERR_ASSET_*` code string.
    #[inline]
    pub const fn code(&self) -> &'static str {
        self.error_code().as_str()
    }

    /// Constructs an [`AssetError::InvalidPath`] (`ERR_ASSET_INVALID_PATH`).
    pub fn invalid_path(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidPath {
            path: path.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::InvalidIdentifier`] (`ERR_ASSET_INVALID_IDENTIFIER`).
    pub fn invalid_identifier(identifier: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidIdentifier {
            identifier: identifier.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::Io`] (`ERR_ASSET_IO`) with an associated path.
    pub fn io(path: impl Into<String>, err: impl core::fmt::Display) -> Self {
        Self::Io {
            path: Some(path.into()),
            reason: err.to_string(),
        }
    }

    /// Constructs an [`AssetError::Parse`] (`ERR_ASSET_PARSE`).
    pub fn parse(format: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::Parse {
            format: format.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::UnsupportedFormat`] (`ERR_ASSET_UNSUPPORTED_FORMAT`).
    pub fn unsupported(reason: impl Into<String>) -> Self {
        Self::UnsupportedFormat {
            format: "ingest".to_owned(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::UnsupportedFormat`] (`ERR_ASSET_UNSUPPORTED_FORMAT`) for a named format.
    pub fn unsupported_format(format: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::UnsupportedFormat {
            format: format.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::InvalidScale`] (`ERR_ASSET_INVALID_SCALE`).
    pub fn invalid_scale(reason: impl Into<String>) -> Self {
        Self::InvalidScale {
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::InvalidCollider`] (`ERR_ASSET_INVALID_COLLIDER`).
    pub fn invalid_collider(reason: impl Into<String>) -> Self {
        Self::InvalidCollider {
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::SchemaViolation`] (`ERR_ASSET_SCHEMA_VIOLATION`).
    pub fn schema_violation(json_path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::SchemaViolation {
            json_path: json_path.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::MemoryLimit`] (`ERR_ASSET_MEMORY_LIMIT`).
    pub fn memory_limit(context: impl Into<String>, actual_bytes: u64, limit_bytes: u64) -> Self {
        Self::MemoryLimit {
            context: context.into(),
            actual_bytes,
            limit_bytes,
        }
    }

    /// Constructs an [`AssetError::CorruptCooked`] (`ERR_ASSET_CORRUPT_COOKED`).
    pub fn corrupt_cooked(artifact: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::CorruptCooked {
            artifact: artifact.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::CacheCorrupt`] (`ERR_ASSET_CACHE_CORRUPT`).
    pub fn cache_corrupt(path: Option<String>, reason: impl Into<String>) -> Self {
        Self::CacheCorrupt {
            path,
            reason: reason.into(),
        }
    }

    /// Constructs an [`AssetError::NotFound`] (`ERR_ASSET_NOT_FOUND`).
    pub fn not_found(asset_id: impl Into<String>) -> Self {
        Self::NotFound {
            asset_id: asset_id.into(),
        }
    }
}

impl From<std::io::Error> for AssetError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            path: None,
            reason: err.to_string(),
        }
    }
}

/// Convenience result alias for `tethys-assets`.
pub type AssetResult<T> = Result<T, AssetError>;
