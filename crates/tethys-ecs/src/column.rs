//! 4 KiB sparse-set paged component columns with full 64-bit generational validation.

use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;

use crate::component::{ComponentDescriptor, ComponentId, validate_component_layout};
use crate::entity::EntityId;
use crate::error::{EcsError, EcsResult};
use crate::paged::{DirtyPageSet, PAGE_SIZE, Page4K, PagedBuffer, PagedByteBuffer};
use crate::resource::CanonicalHasher;

/// Number of `u32` dense-index slots in a single 4 KiB sparse page (`1024 * 4 = 4096` bytes).
pub const SPARSE_PAGE_LEN: usize = 1024;

/// Canonical empty sentinel stored in unoccupied sparse-page slots.
pub const SPARSE_EMPTY: u32 = u32::MAX;

const _: () = {
    assert!(core::mem::size_of::<[u32; SPARSE_PAGE_LEN]>() == PAGE_SIZE);
};

/// 4 KiB sparse-set paged storage column for a single component type.
///
/// Maps generational [`EntityId`]s through 4 KiB sparse pages (`Box<[u32; 1024]>`, empty slots
/// initialized to [`SPARSE_EMPTY`]) into tightly packed 4 KiB entity pages ([`PagedBuffer<EntityId>`])
/// and type-erased 4 KiB component data pages ([`PagedByteBuffer`]).
///
/// Every lookup and mutation validates the full 64-bit [`EntityId`] (both `index` and
/// `generation`) against `dense_entities`, ensuring stale generations can never access or
/// corrupt live component rows.
pub struct ComponentColumn {
    component_id: ComponentId,
    sparse_pages: Vec<Option<Box<[u32; SPARSE_PAGE_LEN]>>>,
    dense_entities: PagedBuffer<EntityId>,
    dense_data: PagedByteBuffer,
    dirty_sparse_pages: DirtyPageSet,
    len_dirty: bool,
}

impl fmt::Debug for ComponentColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComponentColumn")
            .field("component_id", &self.component_id)
            .field("len", &self.len())
            .field("stride", &self.stride())
            .field("align", &self.align())
            .field("sparse_page_count", &self.sparse_pages.len())
            .finish()
    }
}

impl ComponentColumn {
    /// Creates a new empty [`ComponentColumn`] with the given identifier, byte `stride`, and `align`.
    pub fn new(component_id: ComponentId, stride: usize, align: usize) -> EcsResult<Self> {
        let dense_data = PagedByteBuffer::new(stride, align)?;
        let dense_entities = PagedBuffer::<EntityId>::new()?;
        Ok(Self {
            component_id,
            sparse_pages: Vec::new(),
            dense_entities,
            dense_data,
            dirty_sparse_pages: DirtyPageSet::new(),
            len_dirty: false,
        })
    }

    /// Creates a new empty [`ComponentColumn`] from a registered [`ComponentDescriptor`].
    pub fn from_descriptor(desc: &ComponentDescriptor) -> EcsResult<Self> {
        validate_component_layout(&desc.name, desc.size, desc.align)?;
        Self::new(desc.id, desc.size, desc.align)
    }

    /// Returns the [`ComponentId`] stored in this column.
    pub fn component_id(&self) -> ComponentId {
        self.component_id
    }

    /// Returns the number of live component rows in this column.
    pub fn len(&self) -> u32 {
        u32::try_from(self.dense_entities.len()).expect("component column length overflowed u32")
    }

    /// Returns `true` if this column contains zero component rows.
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }

    /// Returns the byte stride of each component stored in this column.
    pub fn stride(&self) -> usize {
        self.dense_data.stride()
    }

    /// Returns the required byte alignment of each component stored in this column.
    pub fn align(&self) -> usize {
        self.dense_data.align()
    }

    /// Returns the dirty-page bitset for component data pages.
    pub fn dirty_data_pages(&self) -> &DirtyPageSet {
        self.dense_data.dirty_pages()
    }

    /// Returns the dirty-page bitset for dense [`EntityId`] pages.
    pub fn dirty_entity_pages(&self) -> &DirtyPageSet {
        self.dense_entities.dirty_pages()
    }

    /// Returns the dirty-page bitset for sparse index pages.
    pub fn dirty_sparse_pages(&self) -> &DirtyPageSet {
        &self.dirty_sparse_pages
    }

    /// Returns `true` if column length or any data, entity, or sparse page is currently marked dirty.
    pub fn has_dirty_pages(&self) -> bool {
        self.len_dirty
            || self.dense_data.dirty_pages().any()
            || self.dense_entities.dirty_pages().any()
            || self.dirty_sparse_pages.any()
    }

    /// Returns `true` if this column has any pending dirty state (length, data, entity, or sparse pages).
    pub fn is_dirty(&self) -> bool {
        self.has_dirty_pages()
    }

    /// Clears all length, data, entity, and sparse dirty bits in `O(pages / 64)`.
    pub fn clear_dirty_bits(&mut self) {
        self.len_dirty = false;
        self.dense_data.clear_dirty_bits();
        self.dense_entities.clear_dirty_bits();
        self.dirty_sparse_pages.clear();
    }

    /// Returns a shared view of the dense [`EntityId`] paged buffer.
    pub fn dense_entities(&self) -> &PagedBuffer<EntityId> {
        &self.dense_entities
    }

    /// Returns a shared view of the dense component byte buffer.
    pub fn dense_data(&self) -> &PagedByteBuffer {
        &self.dense_data
    }

    /// Returns the number of sparse page slots currently tracked (including unallocated `None` holes).
    pub fn sparse_page_count(&self) -> usize {
        self.sparse_pages.len()
    }

    /// Returns a shared view of sparse page `page_idx`, if allocated.
    pub fn sparse_page(&self, page_idx: usize) -> Option<&[u32; SPARSE_PAGE_LEN]> {
        self.sparse_pages.get(page_idx).and_then(Option::as_deref)
    }

    #[inline]
    fn check_type_layout<T>(&self) -> EcsResult<()> {
        let actual_size = core::mem::size_of::<T>();
        let actual_align = core::mem::align_of::<T>();
        if actual_size != self.stride() || actual_align != self.align() {
            return Err(EcsError::ComponentLayoutMismatch {
                id: self.component_id.0,
                expected_size: self.stride(),
                expected_align: self.align(),
                actual_size,
                actual_align,
            });
        }
        Ok(())
    }

    /// Resolves `entity` to its dense row index, validating both `index` and `generation`.
    ///
    /// Returns `None` if `entity` is invalid, absent, or carries a stale generation.
    pub fn dense_index_of(&self, entity: EntityId) -> Option<usize> {
        if !entity.is_valid() {
            return None;
        }
        let idx = entity.index as usize;
        let sparse_page_idx = idx / SPARSE_PAGE_LEN;
        let sparse_slot = idx % SPARSE_PAGE_LEN;
        let dense_idx = self.sparse_pages.get(sparse_page_idx)?.as_deref()?[sparse_slot];
        if dense_idx == SPARSE_EMPTY {
            return None;
        }
        let dense_idx = dense_idx as usize;
        if self.dense_entities.get(dense_idx) == Some(entity) {
            Some(dense_idx)
        } else {
            None
        }
    }

    /// Returns `true` if `entity` (with matching generation) currently has a row in this column.
    pub fn contains(&self, entity: EntityId) -> bool {
        self.dense_index_of(entity).is_some()
    }

    /// Inserts or updates raw component bytes for `entity`.
    ///
    /// Returns `Ok(true)` if a new row was inserted (or a stale-generation occupant at the same
    /// index was replaced) and `Ok(false)` if an existing row with the exact same [`EntityId`]
    /// was overwritten in place.
    pub fn insert_raw(&mut self, entity: EntityId, bytes: &[u8]) -> EcsResult<bool> {
        if !entity.is_valid() {
            return Err(EcsError::StaleEntity {
                index: entity.index,
                generation: entity.generation,
            });
        }
        if bytes.len() != self.stride() {
            return Err(EcsError::ComponentLayoutMismatch {
                id: self.component_id.0,
                expected_size: self.stride(),
                expected_align: self.align(),
                actual_size: bytes.len(),
                actual_align: self.align(),
            });
        }

        let idx = entity.index as usize;
        let sparse_page_idx = idx / SPARSE_PAGE_LEN;
        let sparse_slot = idx % SPARSE_PAGE_LEN;

        let existing_sparse = self
            .sparse_pages
            .get(sparse_page_idx)
            .and_then(Option::as_deref)
            .map_or(SPARSE_EMPTY, |page| page[sparse_slot]);

        if existing_sparse != SPARSE_EMPTY {
            let dense_idx = existing_sparse as usize;
            if self.dense_entities.get(dense_idx) == Some(entity) {
                self.dense_data.write_raw(dense_idx, bytes);
                return Ok(false);
            }
            // The sparse slot held a stale generation for this entity index (possible when
            // `ComponentColumn` is used standalone without prior removal). Replace the
            // occupant in place so `sparse_pages` remains strictly 1-to-1 with `dense_entities`.
            self.dense_entities.set(dense_idx, entity);
            self.dense_data.write_raw(dense_idx, bytes);
            return Ok(true);
        }

        let new_dense_idx = self.dense_entities.len();
        assert!(
            new_dense_idx < SPARSE_EMPTY as usize,
            "component column dense index collided with SPARSE_EMPTY"
        );

        if sparse_page_idx >= self.sparse_pages.len() {
            self.sparse_pages.resize_with(sparse_page_idx + 1, || None);
        }
        let sparse_page = self.sparse_pages[sparse_page_idx]
            .get_or_insert_with(|| Box::new([SPARSE_EMPTY; SPARSE_PAGE_LEN]));
        sparse_page[sparse_slot] = new_dense_idx as u32;
        self.dirty_sparse_pages.mark(sparse_page_idx);

        let entity_dense_idx = self.dense_entities.push(entity);
        let data_dense_idx = self.dense_data.push_raw(bytes);
        debug_assert_eq!(entity_dense_idx, new_dense_idx);
        debug_assert_eq!(data_dense_idx, new_dense_idx);
        self.len_dirty = true;
        Ok(true)
    }

    /// Inserts or updates a typed `Pod` component value for `entity`.
    ///
    /// Returns `Ok(true)` if inserted new and `Ok(false)` if updated in place.
    pub fn insert<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &mut self,
        entity: EntityId,
        value: T,
    ) -> EcsResult<bool> {
        self.check_type_layout::<T>()?;
        if core::mem::size_of::<T>() == 0 {
            self.insert_raw(entity, &[])
        } else {
            self.insert_raw(entity, bytemuck::bytes_of(&value))
        }
    }

    /// Returns a shared raw byte slice for `entity`, or `None` if absent or stale.
    pub fn get_raw(&self, entity: EntityId) -> Option<&[u8]> {
        let dense_idx = self.dense_index_of(entity)?;
        self.dense_data.get_raw(dense_idx)
    }

    /// Returns a mutable raw byte slice for `entity`, marking only its data page dirty when
    /// `stride > 0`.
    pub fn get_raw_mut(&mut self, entity: EntityId) -> Option<&mut [u8]> {
        let dense_idx = self.dense_index_of(entity)?;
        self.dense_data.get_raw_mut(dense_idx)
    }

    /// Returns a shared typed reference to `entity`'s component, validating layout and full
    /// 64-bit [`EntityId`].
    pub fn get<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &self,
        entity: EntityId,
    ) -> EcsResult<Option<&T>> {
        self.check_type_layout::<T>()?;
        let Some(dense_idx) = self.dense_index_of(entity) else {
            return Ok(None);
        };
        if core::mem::size_of::<T>() == 0 {
            #[allow(unsafe_code)]
            // SAFETY: `T` is a zero-sized `Pod` type; `NonNull::dangling()` is non-null and
            // properly aligned for zero-sized reads with no backing memory.
            unsafe {
                return Ok(Some(NonNull::<T>::dangling().as_ref()));
            }
        }
        Ok(self
            .dense_data
            .get_raw(dense_idx)
            .map(bytemuck::from_bytes::<T>))
    }

    /// Returns a mutable typed reference to `entity`'s component, marking only its data page dirty
    /// when `Some` and `size_of::<T>() > 0`.
    pub fn get_mut<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &mut self,
        entity: EntityId,
    ) -> EcsResult<Option<&mut T>> {
        self.check_type_layout::<T>()?;
        let Some(dense_idx) = self.dense_index_of(entity) else {
            return Ok(None);
        };
        if core::mem::size_of::<T>() == 0 {
            #[allow(unsafe_code)]
            // SAFETY: `T` is a zero-sized `Pod` type; `NonNull::dangling()` is non-null and
            // properly aligned for zero-sized mutable references with no aliasing memory.
            unsafe {
                return Ok(Some(NonNull::<T>::dangling().as_mut()));
            }
        }
        Ok(self
            .dense_data
            .get_raw_mut(dense_idx)
            .map(bytemuck::from_bytes_mut::<T>))
    }

    /// Removes `entity`'s component row via swap-remove, returning `true` if removed.
    ///
    /// Vacated trailing slots in `dense_entities` and `dense_data` are zeroed while retaining
    /// allocated 4 KiB page capacity, and at most 2 pages per modified buffer are marked dirty.
    pub fn remove_raw(&mut self, entity: EntityId) -> bool {
        let Some(removed_idx) = self.dense_index_of(entity) else {
            return false;
        };
        let last_idx = self.dense_entities.len() - 1;

        let removed_sparse_page = (entity.index as usize) / SPARSE_PAGE_LEN;
        let removed_sparse_slot = (entity.index as usize) % SPARSE_PAGE_LEN;
        let page = self.sparse_pages[removed_sparse_page]
            .as_deref_mut()
            .expect("sparse page for present entity must be allocated");
        page[removed_sparse_slot] = SPARSE_EMPTY;
        self.dirty_sparse_pages.mark(removed_sparse_page);

        if removed_idx != last_idx {
            let moved_entity = self
                .dense_entities
                .get(last_idx)
                .expect("last dense entity index must be in bounds");
            let moved_sparse_page = (moved_entity.index as usize) / SPARSE_PAGE_LEN;
            let moved_sparse_slot = (moved_entity.index as usize) % SPARSE_PAGE_LEN;
            let moved_page = self.sparse_pages[moved_sparse_page]
                .as_deref_mut()
                .expect("sparse page for moved entity must be allocated");
            moved_page[moved_sparse_slot] = removed_idx as u32;
            self.dirty_sparse_pages.mark(moved_sparse_page);
        }

        self.dense_entities.swap_remove(removed_idx);
        self.dense_data.swap_remove_raw(removed_idx);
        self.len_dirty = true;
        true
    }

    /// Removes and returns `entity`'s typed component value via swap-remove, validating layout
    /// and full 64-bit [`EntityId`].
    pub fn remove<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &mut self,
        entity: EntityId,
    ) -> EcsResult<Option<T>> {
        self.check_type_layout::<T>()?;
        let Some(removed_idx) = self.dense_index_of(entity) else {
            return Ok(None);
        };
        let value = if core::mem::size_of::<T>() == 0 {
            T::zeroed()
        } else {
            let bytes = self
                .dense_data
                .get_raw(removed_idx)
                .expect("dense_idx must be in bounds");
            *bytemuck::from_bytes::<T>(bytes)
        };
        let removed = self.remove_raw(entity);
        debug_assert!(removed);
        Ok(Some(value))
    }

    /// Iterates over all `(EntityId, &T)` rows in deterministic dense order `0..len`.
    pub fn iter<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &self,
    ) -> EcsResult<ColumnIter<'_, T>> {
        self.check_type_layout::<T>()?;
        Ok(ColumnIter {
            query: self.split_query_ref(),
            next_idx: 0,
            _marker: PhantomData,
        })
    }

    /// Iterates over all `(EntityId, &mut T)` rows in deterministic dense order `0..len`.
    ///
    /// Uses raw `NonNull<Page4K>` page pointers and split dirty-page tracking so callers can
    /// collect all `&mut T` references simultaneously (including across entities sharing a page)
    /// cleanly under Miri, and only yielded pages are marked dirty (zero dirty bits for ZSTs).
    pub fn iter_mut<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &mut self,
    ) -> EcsResult<ColumnIterMut<'_, T>> {
        self.check_type_layout::<T>()?;
        Ok(ColumnIterMut {
            query: self.split_query_mut(),
            next_idx: 0,
            _marker: PhantomData,
        })
    }

    /// Writes a full 4 KiB component data page directly without marking dirty.
    #[allow(dead_code)]
    pub(crate) fn write_data_page_bytes(&mut self, page_idx: usize, src: &[u8; PAGE_SIZE]) {
        self.dense_data.write_page_bytes(page_idx, src);
    }

    /// Writes a full 4 KiB dense entity page directly without marking dirty.
    #[allow(dead_code)]
    pub(crate) fn write_entity_page_bytes(&mut self, page_idx: usize, src: &[u8; PAGE_SIZE]) {
        self.dense_entities.write_page_bytes(page_idx, src);
    }

    /// Restores sparse page `page_idx` in-place, reusing any existing `Box<[u32; 1024]>` without
    /// marking dirty.
    #[allow(dead_code)]
    pub(crate) fn restore_sparse_page(&mut self, page_idx: usize, slots: &[u32; SPARSE_PAGE_LEN]) {
        if page_idx >= self.sparse_pages.len() {
            self.sparse_pages.resize_with(page_idx + 1, || None);
        }
        let page = self.sparse_pages[page_idx]
            .get_or_insert_with(|| Box::new([SPARSE_EMPTY; SPARSE_PAGE_LEN]));
        page.copy_from_slice(slots);
    }

    /// Resets an allocated sparse page to all [`SPARSE_EMPTY`] without dropping its `Box` or
    /// marking dirty.
    #[allow(dead_code)]
    pub(crate) fn clear_sparse_page_retaining_capacity(&mut self, page_idx: usize) {
        if let Some(Some(page)) = self.sparse_pages.get_mut(page_idx) {
            page.fill(SPARSE_EMPTY);
        }
    }

    /// Finalizes column length after snapshot/delta page restoration, zeroing partial-page tail
    /// slack and vacated full dense pages, clearing allocated sparse pages at
    /// `active_sparse_pages..`, and clearing all dirty bits without freeing capacity.
    #[allow(dead_code)]
    pub(crate) fn set_len_after_restore(&mut self, new_len: usize, active_sparse_pages: usize) {
        self.dense_entities.restore_len_and_zero_trailing(new_len);
        self.dense_data.restore_len_and_zero_trailing(new_len);
        for page in self
            .sparse_pages
            .iter_mut()
            .skip(active_sparse_pages)
            .flatten()
        {
            page.fill(SPARSE_EMPTY);
        }
        self.clear_dirty_bits();
    }

    /// Resets this column to `len == 0` while retaining all allocated dense and sparse page
    /// capacity, zeroing live dense pages, filling allocated sparse pages with [`SPARSE_EMPTY`],
    /// and clearing dirty bits.
    #[allow(dead_code)]
    pub(crate) fn reset_empty_retaining_capacity(&mut self) {
        self.dense_entities.clear_retaining_capacity();
        self.dense_data.clear_retaining_capacity();
        for page in self.sparse_pages.iter_mut().flatten() {
            page.fill(SPARSE_EMPTY);
        }
        self.clear_dirty_bits();
    }

    /// Feeds this column's canonical active dense state (LE `(index, generation)` pairs for
    /// `0..len` followed by active component data bytes) into `hasher` without allocation.
    pub(crate) fn hash_active_state(&self, hasher: &mut CanonicalHasher) {
        let len = self.dense_entities.len();
        for i in 0..len {
            let entity = self
                .dense_entities
                .get(i)
                .expect("dense_entities index must be in bounds");
            hasher.update_u32(entity.index);
            hasher.update_u32(entity.generation);
        }
        self.dense_data
            .hash_active_bytes(hasher)
            .expect("CanonicalHasher sink write cannot fail");
    }

    /// Splits shared read access for zero-allocation query iteration.
    pub(crate) fn split_query_ref(&self) -> ColumnQueryRef<'_> {
        ColumnQueryRef {
            sparse_pages: &self.sparse_pages,
            dense_entities: &self.dense_entities,
            page_ptrs: self.dense_data.page_ptrs(),
            stride: self.dense_data.stride(),
            slots_per_page: self.dense_data.slots_per_page(),
            len: self.len(),
        }
    }

    /// Splits disjoint mutable access for zero-allocation, Miri-clean query iteration.
    pub(crate) fn split_query_mut(&mut self) -> ColumnQueryMut<'_> {
        let len = self.len();
        let (page_ptrs, dirty_data_pages, stride, slots_per_page) =
            self.dense_data.split_query_mut();
        ColumnQueryMut {
            sparse_pages: &self.sparse_pages,
            dense_entities: &self.dense_entities,
            page_ptrs,
            dirty_data_pages,
            stride,
            slots_per_page,
            len,
        }
    }
}

/// Internal `Copy` shared view of a [`ComponentColumn`] used by column and multi-component queries.
#[derive(Copy, Clone)]
pub(crate) struct ColumnQueryRef<'a> {
    pub(crate) sparse_pages: &'a [Option<Box<[u32; SPARSE_PAGE_LEN]>>],
    pub(crate) dense_entities: &'a PagedBuffer<EntityId>,
    pub(crate) page_ptrs: &'a [NonNull<Page4K>],
    pub(crate) stride: usize,
    pub(crate) slots_per_page: usize,
    pub(crate) len: u32,
}

impl<'a> ColumnQueryRef<'a> {
    /// Resolves `entity` to its dense index with full 64-bit generational validation.
    #[inline]
    pub(crate) fn dense_index_of(&self, entity: EntityId) -> Option<usize> {
        if !entity.is_valid() {
            return None;
        }
        let idx = entity.index as usize;
        let sparse_page_idx = idx / SPARSE_PAGE_LEN;
        let sparse_slot = idx % SPARSE_PAGE_LEN;
        let dense_idx = self.sparse_pages.get(sparse_page_idx)?.as_deref()?[sparse_slot];
        if dense_idx == SPARSE_EMPTY {
            return None;
        }
        let dense_idx = dense_idx as usize;
        if self.dense_entities.get(dense_idx) == Some(entity) {
            Some(dense_idx)
        } else {
            None
        }
    }

    /// Reads a shared reference to the element at `dense_idx`.
    ///
    /// # Safety
    /// Caller must ensure `dense_idx < self.len as usize` and `(size_of::<T>(), align_of::<T>())`
    /// matches the column's validated layout.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn get_typed_at<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static>(
        &self,
        dense_idx: usize,
    ) -> &'a T {
        debug_assert!(dense_idx < self.len as usize);
        debug_assert_eq!(core::mem::size_of::<T>(), self.stride);
        if core::mem::size_of::<T>() == 0 {
            // SAFETY: `T` is a zero-sized `Pod` type; `NonNull::dangling()` is non-null and
            // properly aligned for zero-sized reads with no backing memory.
            return unsafe { &*NonNull::<T>::dangling().as_ptr() };
        }
        let page_idx = dense_idx / self.slots_per_page;
        let offset = (dense_idx % self.slots_per_page) * self.stride;
        let ptr = self.page_ptrs[page_idx].as_ptr().cast::<u8>();
        // SAFETY: Caller guarantees `dense_idx < self.len` and layout matches `T`.
        // `offset + size_of::<T>() <= PAGE_SIZE` and `Page4K` is 16-byte aligned with
        // `stride % align_of::<T>() == 0`. Shared borrow `'a` prevents concurrent mutation.
        unsafe {
            let elem_ptr = ptr.add(offset).cast::<T>();
            debug_assert!(elem_ptr.is_aligned());
            &*elem_ptr
        }
    }
}

/// Internal split mutable view of a [`ComponentColumn`] used by column and multi-component queries.
pub(crate) struct ColumnQueryMut<'a> {
    pub(crate) sparse_pages: &'a [Option<Box<[u32; SPARSE_PAGE_LEN]>>],
    pub(crate) dense_entities: &'a PagedBuffer<EntityId>,
    pub(crate) page_ptrs: &'a [NonNull<Page4K>],
    pub(crate) dirty_data_pages: &'a mut DirtyPageSet,
    pub(crate) stride: usize,
    pub(crate) slots_per_page: usize,
    pub(crate) len: u32,
}

impl<'a> ColumnQueryMut<'a> {
    /// Resolves `entity` to its dense index with full 64-bit generational validation.
    #[inline]
    pub(crate) fn dense_index_of(&self, entity: EntityId) -> Option<usize> {
        if !entity.is_valid() {
            return None;
        }
        let idx = entity.index as usize;
        let sparse_page_idx = idx / SPARSE_PAGE_LEN;
        let sparse_slot = idx % SPARSE_PAGE_LEN;
        let dense_idx = self.sparse_pages.get(sparse_page_idx)?.as_deref()?[sparse_slot];
        if dense_idx == SPARSE_EMPTY {
            return None;
        }
        let dense_idx = dense_idx as usize;
        if self.dense_entities.get(dense_idx) == Some(entity) {
            Some(dense_idx)
        } else {
            None
        }
    }

    /// Returns a mutable reference to the element at `dense_idx`, marking its data page dirty
    /// when `size_of::<T>() > 0`.
    ///
    /// # Safety
    /// Caller must ensure `dense_idx < self.len as usize`, `(size_of::<T>(), align_of::<T>())`
    /// matches the column's validated layout, and each `dense_idx` is accessed at most once for
    /// the lifetime `'a` so no two returned `&'a mut T` references ever alias.
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn get_typed_mut_at<
        T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static,
    >(
        &mut self,
        dense_idx: usize,
    ) -> &'a mut T {
        debug_assert!(dense_idx < self.len as usize);
        debug_assert_eq!(core::mem::size_of::<T>(), self.stride);
        if core::mem::size_of::<T>() == 0 {
            // SAFETY: `T` is a zero-sized `Pod` type; `NonNull::dangling()` is non-null and
            // properly aligned for zero-sized mutable references with no backing memory.
            return unsafe { &mut *NonNull::<T>::dangling().as_ptr() };
        }
        let page_idx = dense_idx / self.slots_per_page;
        let offset = (dense_idx % self.slots_per_page) * self.stride;
        self.dirty_data_pages.mark(page_idx);
        let ptr = self.page_ptrs[page_idx].as_ptr().cast::<u8>();
        // SAFETY: Caller guarantees `dense_idx < self.len`, layout matches `T`, and `dense_idx`
        // is never visited twice during `'a`. Each `Page4K` pointer retains `SharedReadWrite`
        // provenance from `Box::into_raw`, so disjoint slot ranges yield non-aliasing `&'a mut T`
        // references cleanly under Miri Stacked/Tree Borrows.
        unsafe {
            let elem_ptr = ptr.add(offset).cast::<T>();
            debug_assert!(elem_ptr.is_aligned());
            &mut *elem_ptr
        }
    }
}

/// Iterator yielding `(EntityId, &T)` rows from a [`ComponentColumn`] in deterministic dense order.
pub struct ColumnIter<'a, T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> {
    query: ColumnQueryRef<'a>,
    next_idx: usize,
    _marker: PhantomData<&'a T>,
}

impl<'a, T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> Iterator for ColumnIter<'a, T> {
    type Item = (EntityId, &'a T);

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.next_idx;
        if idx >= self.query.len as usize {
            return None;
        }
        self.next_idx = idx + 1;
        let entity = self
            .query
            .dense_entities
            .get(idx)
            .expect("dense_entities length must match column len");
        #[allow(unsafe_code)]
        // SAFETY: `ComponentColumn::iter` validated `T`'s layout and `idx < self.query.len`.
        let value = unsafe { self.query.get_typed_at::<T>(idx) };
        Some((entity, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.query.len as usize).saturating_sub(self.next_idx);
        (remaining, Some(remaining))
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> ExactSizeIterator
    for ColumnIter<'_, T>
{
}

/// Iterator yielding `(EntityId, &mut T)` rows from a [`ComponentColumn`] in deterministic dense order.
pub struct ColumnIterMut<'a, T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> {
    query: ColumnQueryMut<'a>,
    next_idx: usize,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> Iterator for ColumnIterMut<'a, T> {
    type Item = (EntityId, &'a mut T);

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.next_idx;
        if idx >= self.query.len as usize {
            return None;
        }
        self.next_idx = idx + 1;
        let entity = self
            .query
            .dense_entities
            .get(idx)
            .expect("dense_entities length must match column len");
        #[allow(unsafe_code)]
        // SAFETY: `ComponentColumn::iter_mut` validated `T`'s layout, `idx < self.query.len`,
        // and `self.next_idx` strictly increases so each dense slot is yielded at most once.
        let value = unsafe { self.query.get_typed_mut_at::<T>(idx) };
        Some((entity, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.query.len as usize).saturating_sub(self.next_idx);
        (remaining, Some(remaining))
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> ExactSizeIterator
    for ColumnIterMut<'_, T>
{
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Vec3I64 {
        x: i64,
        y: i64,
        z: i64,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct ZstMarker;

    fn make_entity(index: u32, generation: u32) -> EntityId {
        EntityId { index, generation }
    }

    #[test]
    fn insert_update_get_remove_and_exact_dirty_pages_24_byte_stride() {
        // 24-byte stride -> 170 slots per 4 KiB data page.
        let desc = ComponentDescriptor {
            id: ComponentId(1),
            name: "Vec3I64".to_owned(),
            size: core::mem::size_of::<Vec3I64>(),
            align: core::mem::align_of::<Vec3I64>(),
        };
        let mut col = ComponentColumn::from_descriptor(&desc).unwrap();
        assert_eq!(col.component_id(), ComponentId(1));
        assert_eq!(col.stride(), 24);
        assert_eq!(col.align(), 8);
        assert!(col.is_empty());
        assert!(!col.has_dirty_pages());

        // Insert 350 entities across 3 data pages (0, 1, 2) and 1 entity page (512 entities/page)
        // and 1 sparse page (1024 indices/page).
        for i in 0..350_u32 {
            let e = make_entity(i, 1);
            let v = Vec3I64 {
                x: i64::from(i),
                y: i64::from(i) * 2,
                z: i64::from(i) * 3,
            };
            assert!(col.insert(e, v).unwrap());
        }
        assert_eq!(col.len(), 350);
        assert_eq!(col.sparse_page_count(), 1);
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            col.dirty_entity_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0]
        );
        assert_eq!(
            col.dirty_sparse_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0]
        );
        assert!(col.has_dirty_pages());

        // Canonical SPARSE_EMPTY sentinel for unoccupied slots in sparse page 0.
        let sp0 = col.sparse_page(0).unwrap();
        assert_eq!(sp0[0], 0);
        assert_eq!(sp0[349], 349);
        assert_eq!(sp0[350], SPARSE_EMPTY);
        assert_eq!(sp0[SPARSE_PAGE_LEN - 1], SPARSE_EMPTY);

        // Clear dirty bits and update an existing entity on data page 1 (dense_idx = 170).
        col.clear_dirty_bits();
        assert!(!col.has_dirty_pages());
        let e170 = make_entity(170, 1);
        let updated = Vec3I64 {
            x: 777,
            y: 888,
            z: 999,
        };
        assert!(!col.insert(e170, updated).unwrap());
        assert_eq!(col.get::<Vec3I64>(e170).unwrap(), Some(&updated));
        // Only data page 1 should be dirty; sparse & entity dirty sets stay clean.
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![1]
        );
        assert!(!col.dirty_entity_pages().any());
        assert!(!col.dirty_sparse_pages().any());

        // `get_mut` on dense_idx 345 (data page 2) marks ONLY data page 2.
        col.clear_dirty_bits();
        let e345 = make_entity(345, 1);
        col.get_mut::<Vec3I64>(e345).unwrap().unwrap().x = -42;
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![2]
        );
        assert!(!col.dirty_entity_pages().any());
        assert!(!col.dirty_sparse_pages().any());

        // Insert an entity in sparse page 2 (index = 2500) so sparse page 1 remains a None hole.
        col.clear_dirty_bits();
        let e_far = make_entity(2500, 1);
        let v_far = Vec3I64 {
            x: 10,
            y: 20,
            z: 30,
        };
        assert!(col.insert(e_far, v_far).unwrap());
        assert_eq!(col.sparse_page_count(), 3);
        assert!(col.sparse_page(1).is_none());
        assert_eq!(col.sparse_page(2).unwrap()[2500 % SPARSE_PAGE_LEN], 350);
        assert_eq!(
            col.dirty_sparse_pages().iter_dirty().collect::<Vec<_>>(),
            vec![2]
        );
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![2]
        );
        assert_eq!(
            col.dirty_entity_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0]
        );

        // Swap-remove entity at index 5 (data page 0, sparse page 0) -> moves e_far (data page 2,
        // sparse page 2) into dense_idx 5.
        col.clear_dirty_bits();
        let removed = col.remove::<Vec3I64>(make_entity(5, 1)).unwrap();
        assert_eq!(removed, Some(Vec3I64 { x: 5, y: 10, z: 15 }));
        assert!(!col.contains(make_entity(5, 1)));
        assert_eq!(col.sparse_page(0).unwrap()[5], SPARSE_EMPTY);
        assert_eq!(col.sparse_page(2).unwrap()[2500 % SPARSE_PAGE_LEN], 5);
        assert_eq!(col.dense_index_of(e_far), Some(5));
        assert_eq!(col.get::<Vec3I64>(e_far).unwrap(), Some(&v_far));
        assert_eq!(
            col.dirty_sparse_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert_eq!(
            col.dirty_entity_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0]
        );
    }

    #[test]
    fn full_64_bit_entity_id_validation_rejects_stale_and_invalid_generations() {
        let mut col = ComponentColumn::new(ComponentId(2), 4, 4).unwrap();
        let e1 = make_entity(7, 1);
        let e1_stale = make_entity(7, 2);
        let e1_zero_gen = make_entity(7, 0);

        assert!(col.insert(e1, 100_u32).unwrap());
        col.clear_dirty_bits();

        // Stale & invalid generations must be rejected on every read/mutate/remove path.
        assert!(!col.contains(e1_stale));
        assert!(!col.contains(e1_zero_gen));
        assert!(!col.contains(EntityId::INVALID));
        assert_eq!(col.dense_index_of(e1_stale), None);
        assert_eq!(col.get::<u32>(e1_stale).unwrap(), None);
        assert_eq!(col.get_mut::<u32>(e1_stale).unwrap(), None);
        assert_eq!(col.get_raw(e1_stale), None);
        assert_eq!(col.get_raw_mut(e1_stale), None);
        assert!(!col.remove_raw(e1_stale));
        assert_eq!(col.remove::<u32>(e1_stale).unwrap(), None);
        // None of those rejected operations may mark any page dirty.
        assert!(!col.has_dirty_pages());

        // Inserting an invalid entity returns StaleEntity.
        assert_eq!(
            col.insert(EntityId::INVALID, 1_u32).unwrap_err(),
            EcsError::StaleEntity {
                index: u32::MAX,
                generation: 0,
            }
        );

        // Standalone reuse of slot 7 with new generation cleanly replaces the stale occupant
        // without creating orphaned dense entries.
        assert!(col.insert(e1_stale, 200_u32).unwrap());
        assert_eq!(col.len(), 1);
        assert!(!col.contains(e1));
        assert_eq!(col.get::<u32>(e1_stale).unwrap(), Some(&200_u32));
        assert_eq!(col.dense_index_of(e1_stale), Some(0));
    }

    #[test]
    fn zst_column_allocates_zero_data_pages_and_zero_data_dirty_bits() {
        let mut col = ComponentColumn::new(ComponentId(3), 0, 1).unwrap();
        let e0 = make_entity(0, 1);
        let e1 = make_entity(1, 1);

        assert!(col.insert(e0, ZstMarker).unwrap());
        assert!(col.insert(e1, ZstMarker).unwrap());
        assert_eq!(col.len(), 2);
        assert_eq!(col.dense_data().allocated_pages(), 0);
        assert_eq!(col.dense_data().live_pages(), 0);
        assert!(!col.dirty_data_pages().any());
        assert!(col.dirty_entity_pages().any());
        assert!(col.dirty_sparse_pages().any());

        col.clear_dirty_bits();
        assert_eq!(col.get::<ZstMarker>(e0).unwrap(), Some(&ZstMarker));
        assert!(col.get_mut::<ZstMarker>(e1).unwrap().is_some());
        assert!(!col.has_dirty_pages());

        let all_mut: Vec<(EntityId, &mut ZstMarker)> =
            col.iter_mut::<ZstMarker>().unwrap().collect();
        assert_eq!(all_mut.len(), 2);
        assert!(!col.dirty_data_pages().any());

        assert_eq!(col.remove::<ZstMarker>(e0).unwrap(), Some(ZstMarker));
        assert_eq!(col.len(), 1);
        assert!(!col.contains(e0));
        assert!(col.contains(e1));
        assert!(!col.dirty_data_pages().any());
    }

    #[test]
    fn iter_mut_collect_across_same_page_is_miri_clean_and_marks_only_yielded_pages() {
        let mut col = ComponentColumn::new(ComponentId(4), 24, 8).unwrap();
        // 180 items: 170 on page 0, 10 on page 1.
        for i in 0..180_u32 {
            col.insert(
                make_entity(i, 1),
                Vec3I64 {
                    x: i64::from(i),
                    y: 0,
                    z: 0,
                },
            )
            .unwrap();
        }
        col.clear_dirty_bits();

        // Take only 3 items (all on page 0); page 1 must remain clean.
        {
            let mut first_three: Vec<(EntityId, &mut Vec3I64)> =
                col.iter_mut::<Vec3I64>().unwrap().take(3).collect();
            for (idx, (_, val)) in first_three.iter_mut().enumerate() {
                val.y = (idx as i64) + 100;
            }
        }
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0]
        );

        // Now collect ALL 180 mutable references simultaneously and mutate in reverse.
        col.clear_dirty_bits();
        {
            let mut all: Vec<(EntityId, &mut Vec3I64)> =
                col.iter_mut::<Vec3I64>().unwrap().collect();
            assert_eq!(all.len(), 180);
            for (_, val) in all.iter_mut().rev() {
                val.z = val.x + 1;
            }
        }
        assert_eq!(
            col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0, 1]
        );

        let collected: Vec<(EntityId, Vec3I64)> = col
            .iter::<Vec3I64>()
            .unwrap()
            .map(|(e, v)| (e, *v))
            .collect();
        assert_eq!(collected.len(), 180);
        assert_eq!(collected[0].1.y, 100);
        assert_eq!(collected[179].1.z, 180);
    }

    #[test]
    fn layout_mismatch_errors_leave_column_untouched() {
        let mut col = ComponentColumn::new(ComponentId(5), 8, 4).unwrap();
        let e0 = make_entity(0, 1);
        assert!(col.insert(e0, [1_u32, 2_u32]).unwrap());
        col.clear_dirty_bits();

        assert_eq!(
            col.insert(e0, 42_u32).unwrap_err(),
            EcsError::ComponentLayoutMismatch {
                id: 5,
                expected_size: 8,
                expected_align: 4,
                actual_size: 4,
                actual_align: 4,
            }
        );
        assert!(col.get::<u32>(e0).is_err());
        assert!(col.get_mut::<u32>(e0).is_err());
        assert!(col.remove::<u32>(e0).is_err());
        assert!(col.iter::<u32>().is_err());
        assert!(col.iter_mut::<u32>().is_err());
        assert!(col.insert_raw(e0, &[0u8; 3]).is_err());
        assert!(!col.has_dirty_pages());
    }

    #[test]
    fn same_sparse_page_swap_remove_marks_single_sparse_page_and_leaves_others_clean() {
        let mut col = ComponentColumn::new(ComponentId(6), 8, 4).unwrap();
        let e_page2 = make_entity(2050, 1); // sparse page 2
        let e_page3 = make_entity(3075, 1); // sparse page 3
        let e_a = make_entity(10, 1); // sparse page 0, dense_idx 2
        let e_b = make_entity(20, 1); // sparse page 0, dense_idx 3
        let e_c = make_entity(30, 1); // sparse page 0, dense_idx 4 (last)

        assert!(col.insert(e_page2, [20_u32, 21]).unwrap());
        assert!(col.insert(e_page3, [30_u32, 31]).unwrap());
        assert!(col.insert(e_a, [1_u32, 2]).unwrap());
        assert!(col.insert(e_b, [3_u32, 4]).unwrap());
        assert!(col.insert(e_c, [5_u32, 6]).unwrap());
        assert_eq!(col.sparse_page_count(), 4);
        assert!(col.sparse_page(1).is_none());

        col.clear_dirty_bits();
        assert!(!col.has_dirty_pages());

        // Swap-removing `e_a` moves `e_c` (same sparse page 0) into dense_idx 2.
        let removed = col.remove::<[u32; 2]>(e_a).unwrap();
        assert_eq!(removed, Some([1_u32, 2]));
        assert!(!col.contains(e_a));
        assert_eq!(col.sparse_page(0).unwrap()[10], SPARSE_EMPTY);
        assert_eq!(col.sparse_page(0).unwrap()[30], 2);
        assert_eq!(col.dense_index_of(e_c), Some(2));
        assert_eq!(col.len(), 4);

        // Only sparse page 0 is marked dirty (once); sparse pages 2 and 3 remain clean.
        assert_eq!(
            col.dirty_sparse_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0]
        );
        assert!(!col.dirty_sparse_pages().is_dirty(2));
        assert!(!col.dirty_sparse_pages().is_dirty(3));

        // Remaining entities across all sparse pages are intact.
        assert_eq!(col.get::<[u32; 2]>(e_page2).unwrap(), Some(&[20_u32, 21]));
        assert_eq!(col.get::<[u32; 2]>(e_page3).unwrap(), Some(&[30_u32, 31]));
        assert_eq!(col.get::<[u32; 2]>(e_b).unwrap(), Some(&[3_u32, 4]));
        assert_eq!(col.get::<[u32; 2]>(e_c).unwrap(), Some(&[5_u32, 6]));
    }

    #[test]
    fn shrink_to_zero_and_emptied_sparse_page_dirty_tracking_and_restore_helpers() {
        let mut col = ComponentColumn::new(ComponentId(7), 24, 8).unwrap();
        let e_high = make_entity((4 * SPARSE_PAGE_LEN + 7) as u32, 1);

        assert!(
            col.insert(
                e_high,
                Vec3I64 {
                    x: 11,
                    y: 22,
                    z: 33,
                },
            )
            .unwrap()
        );
        assert_eq!(col.len(), 1);
        assert!(col.is_dirty());
        col.clear_dirty_bits();
        assert!(!col.is_dirty());
        assert!(!col.has_dirty_pages());

        // Shrink N -> 0 (new_live_pages == 0) and empty sparse page 4 completely.
        assert!(col.remove_raw(e_high));
        assert_eq!(col.len(), 0);
        assert_eq!(col.dense_data().live_pages(), 0);
        assert!(col.is_dirty());
        assert!(col.has_dirty_pages());
        assert!(col.dirty_sparse_pages().is_dirty(4));
        assert!(
            col.sparse_page(4)
                .unwrap()
                .iter()
                .all(|&slot| slot == SPARSE_EMPTY)
        );

        // ZST column shrink 1 -> 0 also marks column dirty via `len_dirty`.
        let mut zst_col = ComponentColumn::new(ComponentId(8), 0, 1).unwrap();
        let e0 = make_entity(0, 1);
        zst_col.insert(e0, ZstMarker).unwrap();
        zst_col.clear_dirty_bits();
        assert!(!zst_col.is_dirty());
        assert!(zst_col.remove_raw(e0));
        assert_eq!(zst_col.len(), 0);
        assert!(zst_col.is_dirty());
        assert!(zst_col.has_dirty_pages());

        // Restore helpers reuse sparse Box and clear dirty bits without dropping capacity.
        let mut sparse_slots = [SPARSE_EMPTY; SPARSE_PAGE_LEN];
        sparse_slots[7] = 0;
        let mut entity_page = [0u8; PAGE_SIZE];
        entity_page[0..8].copy_from_slice(bytemuck::bytes_of(&e_high));
        let mut data_page = [0xCCu8; PAGE_SIZE];
        let val = Vec3I64 {
            x: 101,
            y: 202,
            z: 303,
        };
        data_page[0..24].copy_from_slice(bytemuck::bytes_of(&val));

        let sparse_ptr_before = col.sparse_page(4).unwrap().as_ptr();
        col.write_entity_page_bytes(0, &entity_page);
        col.write_data_page_bytes(0, &data_page);
        col.restore_sparse_page(4, &sparse_slots);
        col.set_len_after_restore(1, 5);

        assert!(!col.is_dirty());
        assert_eq!(col.sparse_page(4).unwrap().as_ptr(), sparse_ptr_before);
        assert_eq!(col.get::<Vec3I64>(e_high).unwrap(), Some(&val));
        assert!(
            col.dense_data().page_bytes(0).unwrap()[24..]
                .iter()
                .all(|&b| b == 0)
        );

        col.reset_empty_retaining_capacity();
        assert_eq!(col.len(), 0);
        assert!(!col.is_dirty());
        assert_eq!(col.sparse_page(4).unwrap().as_ptr(), sparse_ptr_before);
        assert!(
            col.sparse_page(4)
                .unwrap()
                .iter()
                .all(|&slot| slot == SPARSE_EMPTY)
        );
    }
}
