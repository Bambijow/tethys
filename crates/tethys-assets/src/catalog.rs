//! Fast in-memory [`AssetCatalog`] with `< 1 ms` `BTreeMap` lookups and `(content_hash,
//! quantized_world_scale)` `Arc<SharedShape>` collider memoization.
//!
//! Available in standalone runtime builds (`--no-default-features`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use glam::Vec3;
use rapier3d::geometry::SharedShape;

use crate::cooked::{
    CookedCollider, CookedMeshSdf, MIN_COLLIDER_AXIS_SCALE, UNIFORM_COLLIDER_SCALE_TOLERANCE,
    verify_no_symlink_under_root,
};
use crate::error::{AssetError, AssetResult};
use crate::manifest::{AssetKind, AssetManifest};
use crate::options::normalize_and_validate_asset_path;

/// Quantization multiplier (`1e4` = `0.1 mm` scale resolution) for memoizing scaled [`SharedShape`]
/// instances in [`AssetCatalog`].
pub const SCALE_QUANTIZATION_FACTOR: f64 = 10_000.0;

/// Maximum absolute world scale axis (`100_000.0`) accepted by `(s * 1e4).round() as i32` without
/// `i32` overflow.
pub const MAX_CATALOG_AXIS_SCALE: f32 = 100_000.0;

/// Quantizes `world_scale` canonically into `[i32; 3]` (`(s * 1e4).round() as i32` after rejecting
/// non-finite, near-zero `< 1e-6`, or out-of-range axes).
pub fn quantize_world_scale(world_scale: Vec3) -> AssetResult<[i32; 3]> {
    let mut out = [0_i32; 3];
    for (i, s) in [world_scale.x, world_scale.y, world_scale.z]
        .into_iter()
        .enumerate()
    {
        if !s.is_finite() {
            return Err(AssetError::invalid_scale(format!(
                "world_scale axis {i} ({s}) is non-finite"
            )));
        }
        if s.abs() < MIN_COLLIDER_AXIS_SCALE {
            return Err(AssetError::invalid_scale(format!(
                "world_scale axis {i} ({s}) has magnitude < {MIN_COLLIDER_AXIS_SCALE}"
            )));
        }
        if s.abs() > MAX_CATALOG_AXIS_SCALE {
            return Err(AssetError::invalid_scale(format!(
                "world_scale axis {i} ({s}) exceeds maximum ({MAX_CATALOG_AXIS_SCALE})"
            )));
        }
        let q = (f64::from(s) * SCALE_QUANTIZATION_FACTOR).round() as i32;
        if q == 0 {
            // Preserve sign for valid small scales in `[1e-6, 5e-5)` so `1e-5` and `-1e-5` remain
            // non-zero and sign-distinct.
            out[i] = if s.is_sign_negative() { -1 } else { 1 };
        } else {
            out[i] = q;
        }
    }
    Ok(out)
}

/// Pre-indexed entry stored inside [`AssetCatalog`].
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogEntry {
    /// Semantic asset manifest.
    pub manifest: AssetManifest,
    /// Searchable tags (explicit tags, flipbook tags, and path directory segments).
    pub tags: BTreeSet<String>,
    materials_set: BTreeSet<String>,
    bones_and_sockets_set: BTreeSet<String>,
    anim_clips_set: BTreeSet<String>,
    flipbook_tags_set: BTreeSet<String>,
}

impl CatalogEntry {
    /// Builds a pre-indexed [`CatalogEntry`] from a validated [`AssetManifest`].
    pub fn from_manifest(manifest: AssetManifest) -> Self {
        let materials_set: BTreeSet<String> = manifest.materials.iter().cloned().collect();
        let bones_and_sockets_set = manifest
            .skeleton
            .as_ref()
            .map(|s| s.all_bones_and_sockets())
            .unwrap_or_default();
        let anim_clips_set: BTreeSet<String> =
            manifest.animations.iter().map(|a| a.name.clone()).collect();
        let flipbook_tags_set: BTreeSet<String> = manifest
            .sprite
            .as_ref()
            .map(|sp| sp.tags.iter().map(|t| t.name.clone()).collect())
            .unwrap_or_default();

        let mut tags = BTreeSet::new();
        tags.insert(manifest.kind.as_str().to_owned());
        for seg in manifest.asset_id.split('/') {
            if !seg.is_empty() && !seg.contains('.') {
                tags.insert(seg.to_ascii_lowercase());
            }
        }
        for ft in &flipbook_tags_set {
            tags.insert(ft.clone());
        }

        Self {
            manifest,
            tags,
            materials_set,
            bones_and_sockets_set,
            anim_clips_set,
            flipbook_tags_set,
        }
    }

    /// Adds custom semantic search tags to this entry.
    pub fn with_tags<I, S>(mut self, extra_tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for t in extra_tags {
            self.tags.insert(t.into());
        }
        self
    }
}

type ShapeCacheKey = (String, [i32; 3]);

#[derive(Clone, Debug)]
struct CachedColliderShape {
    shape: SharedShape,
    requires_uniform_scale: bool,
}

/// Immutable-friendly in-memory index of ingested assets with `(content_hash, quantized_scale)`
/// `Arc<SharedShape>` memoization.
///
/// Cloning [`AssetCatalog`] across `SimSession` forks or `workspace_rev` bumps shares the internal
/// `Arc<Mutex<...>>` Rapier shape cache so static/prop BVHs (`parry3d::Qbvh`) are never rebuilt
/// unless an asset's `content_hash` or an entity's `world_scale` actually changes.
#[derive(Clone, Debug)]
pub struct AssetCatalog {
    project_root: Option<PathBuf>,
    catalog_rev: u64,
    assets: BTreeMap<String, CatalogEntry>,
    by_hash: BTreeMap<String, BTreeSet<String>>,
    in_memory_colliders: BTreeMap<String, CookedCollider>,
    in_memory_sdfs: BTreeMap<String, CookedMeshSdf>,
    shape_cache: Arc<Mutex<BTreeMap<ShapeCacheKey, CachedColliderShape>>>,
}

impl Default for AssetCatalog {
    fn default() -> Self {
        Self::new(None)
    }
}

impl AssetCatalog {
    /// Creates an empty [`AssetCatalog`] optionally rooted at `project_root` on disk.
    pub fn new(project_root: Option<PathBuf>) -> Self {
        Self {
            project_root,
            catalog_rev: 0,
            assets: BTreeMap::new(),
            by_hash: BTreeMap::new(),
            in_memory_colliders: BTreeMap::new(),
            in_memory_sdfs: BTreeMap::new(),
            shape_cache: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Scans `<project_root>/.tethys` (both `manifests/` and `cooked/`) for `*.manifest.json` files
    /// and populates an [`AssetCatalog`].
    pub fn load_from_project_root(project_root: impl Into<PathBuf>) -> AssetResult<Self> {
        let root = project_root.into();
        let mut catalog = Self::new(Some(root.clone()));
        let tethys_dir = root.join(".tethys");
        if tethys_dir.is_dir() {
            let mut manifest_paths = Vec::new();
            collect_manifest_files_recursive(&tethys_dir, &mut manifest_paths)?;
            manifest_paths.sort();
            for path in manifest_paths {
                let text = std::fs::read_to_string(&path)
                    .map_err(|err| AssetError::io(path.display().to_string(), err))?;
                let val: serde_json::Value = serde_json::from_str(&text)
                    .map_err(|err| AssetError::parse("manifest.json", err.to_string()))?;
                crate::schema::validate_manifest_json(&val)?;
                let manifest: AssetManifest = serde_json::from_value(val)
                    .map_err(|err| AssetError::parse("manifest.json", err.to_string()))?;
                catalog.upsert(manifest)?;
            }
        }
        Ok(catalog)
    }

    /// Returns the optional project workspace root directory.
    #[inline]
    pub fn project_root(&self) -> Option<&Path> {
        self.project_root.as_deref()
    }

    /// Returns the monotonically increasing catalog revision counter.
    #[inline]
    pub const fn catalog_rev(&self) -> u64 {
        self.catalog_rev
    }

    /// Bumps `catalog_rev` (e.g. on a scene/workspace revision transition) while keeping all
    /// memoized `(content_hash, quantized_scale)` Rapier shapes live in memory.
    pub fn bump_revision(&mut self) -> u64 {
        self.catalog_rev = self.catalog_rev.saturating_add(1);
        self.catalog_rev
    }

    /// Returns the number of indexed assets.
    #[inline]
    pub fn len(&self) -> usize {
        self.assets.len()
    }

    /// Returns `true` if no assets are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// Returns a read-only view of all indexed [`CatalogEntry`] records keyed by `asset_id`.
    #[inline]
    pub fn entries(&self) -> &BTreeMap<String, CatalogEntry> {
        &self.assets
    }

    /// Returns a read-only view of the `content_hash -> sorted set of asset_ids` index.
    #[inline]
    pub fn by_hash(&self) -> &BTreeMap<String, BTreeSet<String>> {
        &self.by_hash
    }

    /// Returns the current number of memoized `(content_hash, quantized_scale)` Rapier shapes.
    pub fn cached_shape_count(&self) -> usize {
        self.shape_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Inserts or updates a validated [`AssetManifest`], incrementing `catalog_rev`.
    pub fn upsert(&mut self, manifest: AssetManifest) -> AssetResult<()> {
        self.upsert_entry(CatalogEntry::from_manifest(manifest))
    }

    /// Inserts or updates a pre-built [`CatalogEntry`], incrementing `catalog_rev`.
    pub fn upsert_entry(&mut self, entry: CatalogEntry) -> AssetResult<()> {
        entry.manifest.validate()?;
        let asset_id = entry.manifest.asset_id.clone();
        let new_hash = entry.manifest.content_hash.clone();

        if let Some(prev) = self.assets.remove(&asset_id)
            && prev.manifest.content_hash != new_hash
        {
            self.remove_hash_mapping(&prev.manifest.content_hash, &asset_id);
        }

        self.by_hash
            .entry(new_hash)
            .or_default()
            .insert(asset_id.clone());
        self.assets.insert(asset_id, entry);
        self.catalog_rev = self.catalog_rev.saturating_add(1);
        Ok(())
    }

    /// Registers an in-memory [`CookedCollider`] keyed by `content_hash` (useful for pure
    /// in-memory headless tests when `project_root` is `None`).
    pub fn register_in_memory_collider(
        &mut self,
        content_hash: impl Into<String>,
        collider: CookedCollider,
    ) {
        self.in_memory_colliders
            .insert(content_hash.into(), collider);
    }

    /// Registers an in-memory [`CookedMeshSdf`] keyed by `content_hash` (useful for pure
    /// in-memory headless tests when `project_root` is `None`).
    pub fn insert_in_memory_sdf(&mut self, content_hash: impl Into<String>, sdf: CookedMeshSdf) {
        self.in_memory_sdfs.insert(content_hash.into(), sdf);
    }

    /// Loads a [`CookedMeshSdf`] (`*.tsdf`) by asset ID, `"b3_..."` content hash, or direct
    /// relative `.tsdf` path under `project_root`.
    ///
    /// Checks in-memory overrides registered via [`Self::insert_in_memory_sdf`] first, then
    /// resolves `manifest.cooked_artifacts["sdf"]` (or a direct `.tsdf` relative path) against
    /// `project_root`.
    pub fn load_cooked_sdf(&self, handle_or_path: &str) -> AssetResult<CookedMeshSdf> {
        if let Some(entry) = self.get_entry(handle_or_path) {
            if let Some(mem_sdf) = self.in_memory_sdfs.get(&entry.manifest.content_hash) {
                return Ok(mem_sdf.clone());
            }
            let rel_tsdf = entry.manifest.cooked_artifacts.get("sdf").ok_or_else(|| {
                AssetError::not_found(format!(
                    "asset '{}' manifest has no 'sdf' entry in cooked_artifacts",
                    entry.manifest.asset_id
                ))
            })?;
            let norm_tsdf = normalize_and_validate_asset_path(rel_tsdf)?;
            let root = self.project_root.as_ref().ok_or_else(|| {
                AssetError::not_found(format!(
                    "cannot load '{norm_tsdf}' because AssetCatalog has no project_root"
                ))
            })?;
            let full = verify_no_symlink_under_root(root, &norm_tsdf)?;
            return CookedMeshSdf::read_from_file(&full);
        }

        if let Some(mem_sdf) = self.in_memory_sdfs.get(handle_or_path) {
            return Ok(mem_sdf.clone());
        }

        if handle_or_path.ends_with(".tsdf") {
            let norm_tsdf = normalize_and_validate_asset_path(handle_or_path)?;
            let root = self.project_root.as_ref().ok_or_else(|| {
                AssetError::not_found(format!(
                    "cannot load '{norm_tsdf}' because AssetCatalog has no project_root"
                ))
            })?;
            let full = verify_no_symlink_under_root(root, &norm_tsdf)?;
            return CookedMeshSdf::read_from_file(&full);
        }

        Err(AssetError::not_found(handle_or_path))
    }

    /// Removes an asset by path or `"b3_..."` hash, incrementing `catalog_rev`.
    ///
    /// When multiple byte-identical assets share the same `content_hash`, removing one asset only
    /// removes its own `asset_id` from the hash bucket without affecting sibling assets.
    pub fn remove(&mut self, handle_or_path: &str) -> Option<CatalogEntry> {
        let key = self.resolve_asset_id(handle_or_path)?;
        let removed = self.assets.remove(&key)?;
        self.remove_hash_mapping(&removed.manifest.content_hash, &key);
        self.catalog_rev = self.catalog_rev.saturating_add(1);
        Some(removed)
    }

    /// Looks up a [`CatalogEntry`] in `< 1 ms` (`O(log N)`) by canonical relative path,
    /// unnormalized relative path (`./...`, `\`), or `"b3_..."` content hash (resolving
    /// deterministically to the first lexicographic `asset_id` when multiple assets share a hash).
    pub fn get_entry(&self, handle_or_path: &str) -> Option<&CatalogEntry> {
        if let Some(entry) = self.assets.get(handle_or_path) {
            return Some(entry);
        }
        if handle_or_path.starts_with("b3_")
            && let Some(asset_id) = self.by_hash.get(handle_or_path).and_then(BTreeSet::first)
        {
            return self.assets.get(asset_id);
        }
        if let Ok(norm) = normalize_and_validate_asset_path(handle_or_path) {
            return self.assets.get(&norm);
        }
        None
    }

    /// Looks up an [`AssetManifest`] by path or `"b3_..."` content hash.
    #[inline]
    pub fn get(&self, handle_or_path: &str) -> Option<&AssetManifest> {
        self.get_entry(handle_or_path).map(|e| &e.manifest)
    }

    /// Deterministically searches the catalog by optional `kind`, exact `tag`, and case-insensitive
    /// substring `query` (matching `asset_id`, materials, animation names, bone/socket names, or
    /// tags).
    pub fn search(
        &self,
        kind: Option<AssetKind>,
        tag: Option<&str>,
        query: Option<&str>,
    ) -> Vec<&AssetManifest> {
        let q_lower = query
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .map(str::to_ascii_lowercase);
        let tag_lower = tag.map(str::trim).filter(|t| !t.is_empty());

        let mut results = Vec::new();
        for entry in self.assets.values() {
            if let Some(expected_kind) = kind
                && entry.manifest.kind != expected_kind
            {
                continue;
            }
            if let Some(req_tag) = tag_lower
                && !entry.tags.contains(req_tag)
                && !entry.tags.iter().any(|t| t.eq_ignore_ascii_case(req_tag))
            {
                continue;
            }
            if let Some(ref q) = q_lower {
                let matches_query = entry.manifest.asset_id.to_ascii_lowercase().contains(q)
                    || entry
                        .materials_set
                        .iter()
                        .any(|m| m.to_ascii_lowercase().contains(q))
                    || entry
                        .anim_clips_set
                        .iter()
                        .any(|a| a.to_ascii_lowercase().contains(q))
                    || entry
                        .bones_and_sockets_set
                        .iter()
                        .any(|b| b.to_ascii_lowercase().contains(q))
                    || entry
                        .tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(q));
                if !matches_query {
                    continue;
                }
            }
            results.push(&entry.manifest);
        }
        results
    }

    /// Returns `true` if `asset_id` exists and exposes material slot `mat`.
    pub fn has_material(&self, asset_id: &str, mat: &str) -> bool {
        self.get_entry(asset_id)
            .is_some_and(|e| e.materials_set.contains(mat))
    }

    /// Returns `true` if `asset_id` exists and exposes bone or socket `name`.
    pub fn has_bone_or_socket(&self, asset_id: &str, name: &str) -> bool {
        self.get_entry(asset_id)
            .is_some_and(|e| e.bones_and_sockets_set.contains(name))
    }

    /// Returns `true` if `asset_id` exists and exposes 3D animation clip `name`.
    pub fn has_anim_clip(&self, asset_id: &str, name: &str) -> bool {
        self.get_entry(asset_id)
            .is_some_and(|e| e.anim_clips_set.contains(name))
    }

    /// Returns `true` if `asset_id` exists and exposes sprite flipbook tag `tag`.
    pub fn has_flipbook_tag(&self, asset_id: &str, tag: &str) -> bool {
        self.get_entry(asset_id)
            .is_some_and(|e| e.flipbook_tags_set.contains(tag))
    }

    /// Formats an actionable diagnostic hint listing valid material slots on `asset_id`.
    pub fn valid_materials_hint(&self, asset_id: &str) -> Option<String> {
        let entry = self.get_entry(asset_id)?;
        Some(format_set_hint("valid materials", &entry.materials_set))
    }

    /// Formats an actionable diagnostic hint listing valid bones and sockets on `asset_id`.
    pub fn valid_bones_hint(&self, asset_id: &str) -> Option<String> {
        let entry = self.get_entry(asset_id)?;
        Some(format_set_hint(
            "valid bones/sockets",
            &entry.bones_and_sockets_set,
        ))
    }

    /// Formats an actionable diagnostic hint listing valid animation clips on `asset_id`.
    pub fn valid_anims_hint(&self, asset_id: &str) -> Option<String> {
        let entry = self.get_entry(asset_id)?;
        Some(format_set_hint(
            "valid animation clips",
            &entry.anim_clips_set,
        ))
    }

    /// Formats an actionable diagnostic hint listing valid flipbook tags on `asset_id`.
    pub fn valid_flipbook_tags_hint(&self, asset_id: &str) -> Option<String> {
        let entry = self.get_entry(asset_id)?;
        Some(format_set_hint(
            "valid flipbook tags",
            &entry.flipbook_tags_set,
        ))
    }

    /// Hydrates or returns a memoized `Arc`-backed Rapier [`SharedShape`] for `(asset_id,
    /// world_scale)`.
    ///
    /// - Quantizes `world_scale` canonically via [`quantize_world_scale`].
    /// - Checks the in-memory `Mutex<BTreeMap<(content_hash, quantized_scale), SharedShape>>` cache.
    /// - On hit, clones the `Arc`-backed [`SharedShape`] in microseconds with zero disk I/O and
    ///   zero `parry3d` `Qbvh` rebuild.
    /// - On miss, loads `.tcol` from disk (or `in_memory_colliders`), bakes `world_scale` (with
    ///   mirrored triangle winding inversion when `det < 0`), caches, and returns the shape.
    pub fn get_or_hydrate_collider(
        &self,
        asset_id: &str,
        world_scale: Vec3,
    ) -> AssetResult<SharedShape> {
        let quantized = quantize_world_scale(world_scale)?;
        let entry = self
            .get_entry(asset_id)
            .ok_or_else(|| AssetError::not_found(asset_id))?;
        let cache_key = (entry.manifest.content_hash.clone(), quantized);

        {
            let guard = self
                .shape_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = guard.get(&cache_key) {
                // ALWAYS enforce exact Sphere/CapsuleY uniform scale compatibility BEFORE
                // returning a cached shape (preventing small-scale quantization buckets from
                // bypassing non-uniform scale rejection!).
                check_cached_scale_compatibility(world_scale, existing.requires_uniform_scale)?;
                return Ok(existing.shape.clone());
            }
        }

        let cooked = self.load_cooked_collider_uncached(entry)?;
        let quantized_vec = Vec3::new(
            (quantized[0] as f32) / (SCALE_QUANTIZATION_FACTOR as f32),
            (quantized[1] as f32) / (SCALE_QUANTIZATION_FACTOR as f32),
            (quantized[2] as f32) / (SCALE_QUANTIZATION_FACTOR as f32),
        );
        // Validate exact caller scale compatibility first (e.g. uniform Sphere/Capsule check),
        // then build at the canonical quantized scale so hit/miss geometry is bit-identical.
        cooked.check_scale_compatibility(world_scale)?;
        let requires_uniform_scale = cooked.requires_uniform_scale();
        let built = cooked.to_rapier_shared_shape(quantized_vec)?;

        let mut guard = self
            .shape_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let shared = guard
            .entry(cache_key)
            .or_insert_with(|| CachedColliderShape {
                shape: built,
                requires_uniform_scale,
            })
            .shape
            .clone();
        Ok(shared)
    }

    fn remove_hash_mapping(&mut self, content_hash: &str, asset_id: &str) {
        if let Some(ids) = self.by_hash.get_mut(content_hash) {
            ids.remove(asset_id);
            if ids.is_empty() {
                self.by_hash.remove(content_hash);
            }
        }
    }

    fn resolve_asset_id(&self, handle_or_path: &str) -> Option<String> {
        if self.assets.contains_key(handle_or_path) {
            return Some(handle_or_path.to_owned());
        }
        if handle_or_path.starts_with("b3_")
            && let Some(id) = self.by_hash.get(handle_or_path).and_then(BTreeSet::first)
        {
            return Some(id.clone());
        }
        let norm = normalize_and_validate_asset_path(handle_or_path).ok()?;
        self.assets.contains_key(&norm).then_some(norm)
    }

    fn load_cooked_collider_uncached(&self, entry: &CatalogEntry) -> AssetResult<CookedCollider> {
        if let Some(mem_col) = self.in_memory_colliders.get(&entry.manifest.content_hash) {
            return Ok(mem_col.clone());
        }
        let rel_tcol = entry
            .manifest
            .cooked_artifacts
            .get("collider")
            .ok_or_else(|| {
                AssetError::invalid_collider(format!(
                    "asset '{}' manifest has no 'collider' entry in cooked_artifacts",
                    entry.manifest.asset_id
                ))
            })?;
        let norm_tcol = normalize_and_validate_asset_path(rel_tcol)?;
        let root = self.project_root.as_ref().ok_or_else(|| {
            AssetError::not_found(format!(
                "cannot load '{norm_tcol}' because AssetCatalog has no project_root"
            ))
        })?;
        let full = verify_no_symlink_under_root(root, &norm_tcol)?;
        CookedCollider::read_from_file(&full)
    }
}

fn check_cached_scale_compatibility(
    world_scale: Vec3,
    requires_uniform_scale: bool,
) -> AssetResult<()> {
    if !world_scale.x.is_finite() || !world_scale.y.is_finite() || !world_scale.z.is_finite() {
        return Err(AssetError::invalid_scale(format!(
            "world_scale [{}, {}, {}] contains non-finite component(s)",
            world_scale.x, world_scale.y, world_scale.z
        )));
    }
    let ax = world_scale.x.abs();
    let ay = world_scale.y.abs();
    let az = world_scale.z.abs();
    if ax < MIN_COLLIDER_AXIS_SCALE || ay < MIN_COLLIDER_AXIS_SCALE || az < MIN_COLLIDER_AXIS_SCALE
    {
        return Err(AssetError::invalid_scale(format!(
            "world_scale [{}, {}, {}] has near-zero axis (< {MIN_COLLIDER_AXIS_SCALE})",
            world_scale.x, world_scale.y, world_scale.z
        )));
    }
    if requires_uniform_scale
        && ((ax - ay).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE
            || (ax - az).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE
            || (ay - az).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE)
    {
        return Err(AssetError::invalid_scale(format!(
            "Sphere/CapsuleY collider requires uniform |world_scale| within {UNIFORM_COLLIDER_SCALE_TOLERANCE}, got [{}, {}, {}]",
            world_scale.x, world_scale.y, world_scale.z
        )));
    }
    Ok(())
}

fn format_set_hint(prefix: &str, items: &BTreeSet<String>) -> String {
    if items.is_empty() {
        format!("{prefix}: (none)")
    } else {
        let joined: Vec<&str> = items.iter().take(16).map(String::as_str).collect();
        let suffix = if items.len() > 16 { ", ..." } else { "" };
        format!("{prefix}: [{}{suffix}]", joined.join(", "))
    }
}

fn collect_manifest_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> AssetResult<()> {
    let entries =
        std::fs::read_dir(dir).map_err(|err| AssetError::io(dir.display().to_string(), err))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|err| AssetError::io(dir.display().to_string(), err))?;
        let ft = entry
            .file_type()
            .map_err(|err| AssetError::io(entry.path().display().to_string(), err))?;
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            // Skip `.tethys/cache/` records (which wrap manifests inside `CachedAssetRecord`).
            if path.file_name().and_then(|n| n.to_str()) == Some("cache") {
                continue;
            }
            collect_manifest_files_recursive(&path, out)?;
        } else if ft.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.ends_with(".manifest.json"))
        {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod symlink_tests {
    use super::*;
    use std::os::unix::fs::symlink;

    use crate::error::AssetErrorCode;
    use crate::manifest::{AssetManifest, CookQuality};

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_minimal_sdf() -> CookedMeshSdf {
        CookedMeshSdf {
            dims: [2, 2, 2],
            bounds_min: [-1.0, -1.0, -1.0],
            bounds_max: [1.0, 1.0, 1.0],
            max_distance_m: 2.0,
            is_closed_manifold: true,
            voxels_i16: vec![0; 8],
        }
    }

    fn make_sdf_manifest(asset_id: &str, sdf_rel: &str) -> AssetManifest {
        let mut cooked_artifacts = BTreeMap::new();
        cooked_artifacts.insert("sdf".to_owned(), sdf_rel.to_owned());
        AssetManifest {
            asset_id: asset_id.to_owned(),
            content_hash: "b3_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: CookQuality::Final,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn load_cooked_sdf_rejects_symlinked_file_and_symlinked_parent_dir() {
        let base = std::env::temp_dir().join(format!(
            "tethys_catalog_sdf_symlink_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let _guard = TempDirGuard(base.clone());

        let outside_dir = base.join("outside");
        let project_root = base.join("project");
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::create_dir_all(project_root.join(".tethys/cooked/sym_file")).unwrap();

        let outside_sdf = outside_dir.join("secret.tsdf");
        make_minimal_sdf().write_to_file(&outside_sdf).unwrap();

        // 1. Symlinked leaf file `.tethys/cooked/sym_file/sdf.tsdf` -> `outside/secret.tsdf`.
        let sym_file_rel = ".tethys/cooked/sym_file/sdf.tsdf";
        symlink(&outside_sdf, project_root.join(sym_file_rel)).unwrap();

        // 2. Symlinked parent directory `.tethys/cooked/sym_dir` -> `outside`.
        let sym_dir_rel = ".tethys/cooked/sym_dir/secret.tsdf";
        symlink(&outside_dir, project_root.join(".tethys/cooked/sym_dir")).unwrap();

        let mut catalog = AssetCatalog::new(Some(project_root));
        catalog
            .upsert(make_sdf_manifest("assets/sym_file.glb", sym_file_rel))
            .unwrap();
        catalog
            .upsert(make_sdf_manifest("assets/sym_dir.glb", sym_dir_rel))
            .unwrap();

        // Both manifest-resolved and direct-path loads must reject the symlinked leaf file.
        let err_manifest_file = catalog.load_cooked_sdf("assets/sym_file.glb").unwrap_err();
        assert_eq!(
            err_manifest_file.error_code(),
            AssetErrorCode::ErrAssetInvalidPath
        );
        let err_direct_file = catalog.load_cooked_sdf(sym_file_rel).unwrap_err();
        assert_eq!(
            err_direct_file.error_code(),
            AssetErrorCode::ErrAssetInvalidPath
        );

        // Both manifest-resolved and direct-path loads must reject the symlinked parent directory.
        let err_manifest_dir = catalog.load_cooked_sdf("assets/sym_dir.glb").unwrap_err();
        assert_eq!(
            err_manifest_dir.error_code(),
            AssetErrorCode::ErrAssetInvalidPath
        );
        let err_direct_dir = catalog.load_cooked_sdf(sym_dir_rel).unwrap_err();
        assert_eq!(
            err_direct_dir.error_code(),
            AssetErrorCode::ErrAssetInvalidPath
        );
    }
}
