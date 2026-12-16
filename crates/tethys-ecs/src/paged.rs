//! 4 KiB slot-paged storage with dirty-page bitset tracking and canonical dead-slot zeroing.

use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;

use crate::component::validate_component_layout;
use crate::error::EcsResult;
use crate::resource::ByteSink;

/// Fixed byte size of a single storage page (4 KiB).
pub const PAGE_SIZE: usize = 4096;

/// A 16-byte-aligned 4 KiB storage page.
///
/// Alignment of 16 bytes ensures any component with `align <= 16` stored at a multiple of
/// its stride inside a page is naturally aligned.
#[repr(C, align(16))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page4K(pub [u8; PAGE_SIZE]);

const _: () = {
    assert!(core::mem::size_of::<Page4K>() == PAGE_SIZE);
    assert!(core::mem::align_of::<Page4K>() == 16);
};

impl Page4K {
    /// Creates a zero-initialized 4 KiB page.
    pub const fn zeroed() -> Self {
        Self([0u8; PAGE_SIZE])
    }

    /// Returns a shared reference to the underlying 4 KiB byte array.
    pub const fn as_bytes(&self) -> &[u8; PAGE_SIZE] {
        &self.0
    }

    /// Returns a mutable reference to the underlying 4 KiB byte array.
    pub fn as_bytes_mut(&mut self) -> &mut [u8; PAGE_SIZE] {
        &mut self.0
    }
}

/// Bitset tracking which 4 KiB pages have been modified since the last clear.
///
/// Backed by `Vec<u64>` for deterministic ascending iteration and `O(pages / 64)` clearing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtyPageSet {
    words: Vec<u64>,
}

impl DirtyPageSet {
    /// Creates a new empty [`DirtyPageSet`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks `page_idx` as dirty, growing the underlying bitset if necessary.
    pub fn mark(&mut self, page_idx: usize) {
        let word_idx = page_idx / 64;
        let bit_idx = page_idx % 64;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        self.words[word_idx] |= 1u64 << bit_idx;
    }

    /// Returns `true` if `page_idx` is currently marked dirty.
    pub fn is_dirty(&self, page_idx: usize) -> bool {
        let word_idx = page_idx / 64;
        let bit_idx = page_idx % 64;
        self.words
            .get(word_idx)
            .is_some_and(|&word| (word & (1u64 << bit_idx)) != 0)
    }

    /// Clears all dirty bits in `O(pages / 64)` without releasing backing capacity.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Returns `true` if at least one page is marked dirty.
    pub fn any(&self) -> bool {
        self.words.iter().any(|&word| word != 0)
    }

    /// Returns the total number of dirty pages.
    pub fn count(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Iterates over all dirty page indices in deterministic ascending order.
    pub fn iter_dirty(&self) -> DirtyPageIter<'_> {
        DirtyPageIter {
            words: &self.words,
            word_idx: 0,
            current_word: self.words.first().copied().unwrap_or(0),
        }
    }

    /// Returns the raw backing `u64` bitset words.
    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

/// Iterator over dirty page indices in deterministic ascending order.
#[derive(Clone, Debug)]
pub struct DirtyPageIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current_word: u64,
}

impl Iterator for DirtyPageIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        while self.current_word == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current_word = self.words[self.word_idx];
        }

        let bit = self.current_word.trailing_zeros() as usize;
        self.current_word &= self.current_word - 1;
        Some(self.word_idx * 64 + bit)
    }
}

/// Type-erased, 4 KiB slot-paged byte buffer backed by `Vec<NonNull<Page4K>>`.
///
/// Elements are never split across page boundaries: element `i` lives at
/// `(page_idx = i / slots_per_page, offset = (i % slots_per_page) * stride)`.
/// Vacated slots on [`Self::pop_raw`] and [`Self::swap_remove_raw`] are explicitly zeroed
/// while retaining allocated pages so page hashes remain canonical and steady-state churn
/// performs zero heap allocations.
pub struct PagedByteBuffer {
    pages: Vec<NonNull<Page4K>>,
    dirty_pages: DirtyPageSet,
    len: usize,
    stride: usize,
    align: usize,
    slots_per_page: usize,
}

#[allow(unsafe_code)]
// SAFETY: `PagedByteBuffer` uniquely owns every `Page4K` allocation in `self.pages`,
// and `Page4K` is plain `u8` bytes (`Send`). No raw pointers escape to other threads
// without borrowing `&self`/`&mut self`. `Sync` is intentionally not implemented.
unsafe impl Send for PagedByteBuffer {}

impl fmt::Debug for PagedByteBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedByteBuffer")
            .field("len", &self.len)
            .field("stride", &self.stride)
            .field("align", &self.align)
            .field("slots_per_page", &self.slots_per_page)
            .field("live_pages", &self.live_pages())
            .field("allocated_pages", &self.allocated_pages())
            .finish()
    }
}

impl Drop for PagedByteBuffer {
    fn drop(&mut self) {
        for ptr in self.pages.drain(..) {
            #[allow(unsafe_code)]
            // SAFETY: Each pointer in `self.pages` was created via
            // `Box::into_raw(Box::new(Page4K::zeroed()))` and is uniquely owned by this
            // `PagedByteBuffer`, with no outstanding references at drop time.
            unsafe {
                drop(Box::from_raw(ptr.as_ptr()));
            }
        }
    }
}

impl PagedByteBuffer {
    /// Creates a new empty [`PagedByteBuffer`] for elements with the given `stride` and `align`.
    ///
    /// Validates `align.is_power_of_two() && align <= 16 && stride <= 4096 && (stride == 0 || stride % align == 0)`.
    pub fn new(stride: usize, align: usize) -> EcsResult<Self> {
        validate_component_layout("PagedByteBuffer", stride, align)?;
        let slots_per_page = PAGE_SIZE.checked_div(stride).unwrap_or(usize::MAX);
        Ok(Self {
            pages: Vec::new(),
            dirty_pages: DirtyPageSet::new(),
            len: 0,
            stride,
            align,
            slots_per_page,
        })
    }

    fn alloc_zeroed_page() -> NonNull<Page4K> {
        let raw = Box::into_raw(Box::new(Page4K::zeroed()));
        #[allow(unsafe_code)]
        // SAFETY: `Box::into_raw` always returns a non-null, 16-byte-aligned pointer
        // to a uniquely owned heap `Page4K` with `SharedReadWrite` provenance.
        unsafe {
            NonNull::new_unchecked(raw)
        }
    }

    #[inline]
    fn slot_location(&self, index: usize) -> (usize, usize) {
        debug_assert!(self.stride > 0);
        let page_idx = index / self.slots_per_page;
        let offset = (index % self.slots_per_page) * self.stride;
        (page_idx, offset)
    }

    /// Appends one element's raw bytes, returning its new slot index.
    ///
    /// Panics if `bytes.len() != self.stride()`.
    pub fn push_raw(&mut self, bytes: &[u8]) -> usize {
        assert_eq!(
            bytes.len(),
            self.stride,
            "push_raw byte slice length must equal stride"
        );
        let index = self.len;
        if self.stride == 0 {
            self.len += 1;
            return index;
        }

        let (page_idx, offset) = self.slot_location(index);
        while self.pages.len() <= page_idx {
            self.pages.push(Self::alloc_zeroed_page());
        }

        let dst_page = self.pages[page_idx].as_ptr().cast::<u8>();
        #[allow(unsafe_code)]
        // SAFETY: `offset + self.stride <= PAGE_SIZE` because `offset = (index % slots_per_page) * stride`
        // and `slots_per_page = PAGE_SIZE / stride`. `dst_page` points to a uniquely owned `Page4K`
        // and `bytes` is a separate slice of length `self.stride`.
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_page.add(offset), self.stride);
        }

        self.dirty_pages.mark(page_idx);
        self.len += 1;
        index
    }

    /// Returns a shared byte slice for the element at `index`, or `None` if out of bounds.
    pub fn get_raw(&self, index: usize) -> Option<&[u8]> {
        if index >= self.len {
            return None;
        }
        if self.stride == 0 {
            return Some(&[]);
        }

        let (page_idx, offset) = self.slot_location(index);
        let page_ptr = self.pages[page_idx].as_ptr().cast::<u8>();
        #[allow(unsafe_code)]
        // SAFETY: `index < self.len` guarantees `page_idx < self.pages.len()` and
        // `offset + self.stride <= PAGE_SIZE`. `&self` prevents concurrent mutable access.
        unsafe {
            Some(core::slice::from_raw_parts(
                page_ptr.add(offset),
                self.stride,
            ))
        }
    }

    /// Returns a mutable byte slice for the element at `index`, marking its page dirty when `stride > 0`.
    pub fn get_raw_mut(&mut self, index: usize) -> Option<&mut [u8]> {
        if index >= self.len {
            return None;
        }
        if self.stride == 0 {
            return Some(&mut []);
        }

        let (page_idx, offset) = self.slot_location(index);
        self.dirty_pages.mark(page_idx);
        let page_ptr = self.pages[page_idx].as_ptr().cast::<u8>();
        #[allow(unsafe_code)]
        // SAFETY: `index < self.len` guarantees `page_idx < self.pages.len()` and
        // `offset + self.stride <= PAGE_SIZE`. `&mut self` guarantees exclusive access.
        unsafe {
            Some(core::slice::from_raw_parts_mut(
                page_ptr.add(offset),
                self.stride,
            ))
        }
    }

    /// Overwrites the element at `index` with `bytes`, marking its page dirty when `stride > 0`.
    ///
    /// Panics if `index >= self.len()` or `bytes.len() != self.stride()`.
    pub fn write_raw(&mut self, index: usize, bytes: &[u8]) {
        assert!(index < self.len, "write_raw index out of bounds");
        assert_eq!(
            bytes.len(),
            self.stride,
            "write_raw byte slice length must equal stride"
        );
        if self.stride == 0 {
            return;
        }

        let (page_idx, offset) = self.slot_location(index);
        let dst_page = self.pages[page_idx].as_ptr().cast::<u8>();
        #[allow(unsafe_code)]
        // SAFETY: `index < self.len` guarantees `page_idx < self.pages.len()` and
        // `offset + self.stride <= PAGE_SIZE`. `bytes` cannot overlap `dst_page` because `&mut self`
        // has exclusive access to `self.pages`.
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_page.add(offset), self.stride);
        }
        self.dirty_pages.mark(page_idx);
    }

    /// Removes the last element, zeroing its vacated slot bytes without freeing trailing pages.
    ///
    /// Returns `true` if an element was removed, or `false` if the buffer was empty.
    pub fn pop_raw(&mut self) -> bool {
        if self.len == 0 {
            return false;
        }
        let last = self.len - 1;
        if self.stride > 0 {
            let (last_page, last_offset) = self.slot_location(last);
            let page_ptr = self.pages[last_page].as_ptr().cast::<u8>();
            #[allow(unsafe_code)]
            // SAFETY: `last < self.len` guarantees `last_page < self.pages.len()` and
            // `last_offset + self.stride <= PAGE_SIZE`.
            unsafe {
                core::ptr::write_bytes(page_ptr.add(last_offset), 0, self.stride);
            }
            self.dirty_pages.mark(last_page);
        }
        self.len = last;
        true
    }

    /// Removes the element at `index` by swapping in the last element and zeroing the vacated
    /// trailing slot without freeing trailing pages.
    ///
    /// Panics if `index >= self.len()`.
    pub fn swap_remove_raw(&mut self, index: usize) {
        assert!(index < self.len, "swap_remove_raw index out of bounds");
        let last = self.len - 1;
        if self.stride > 0 {
            let (last_page, last_offset) = self.slot_location(last);
            let last_page_ptr = self.pages[last_page].as_ptr().cast::<u8>();

            if index != last {
                let (idx_page, idx_offset) = self.slot_location(index);
                let idx_page_ptr = self.pages[idx_page].as_ptr().cast::<u8>();
                #[allow(unsafe_code)]
                // SAFETY: `index < last < self.len`, so `(idx_page, idx_offset)` and
                // `(last_page, last_offset)` are distinct non-overlapping `self.stride`-byte
                // regions within their respective `Page4K` allocations.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        last_page_ptr.add(last_offset),
                        idx_page_ptr.add(idx_offset),
                        self.stride,
                    );
                }
                self.dirty_pages.mark(idx_page);
            }

            #[allow(unsafe_code)]
            // SAFETY: `last_offset + self.stride <= PAGE_SIZE` inside `last_page_ptr`.
            unsafe {
                core::ptr::write_bytes(last_page_ptr.add(last_offset), 0, self.stride);
            }
            self.dirty_pages.mark(last_page);
        }
        self.len = last;
    }

    /// Returns a shared view of the raw 4 KiB page at `page_idx`, if allocated.
    pub fn page_bytes(&self, page_idx: usize) -> Option<&[u8; PAGE_SIZE]> {
        let ptr = *self.pages.get(page_idx)?;
        #[allow(unsafe_code)]
        // SAFETY: `ptr` points to a live, uniquely owned `Page4K` allocation, and `&self`
        // prevents any concurrent mutable access for the lifetime of the returned reference.
        unsafe {
            Some(&(*ptr.as_ptr()).0)
        }
    }

    /// Returns the number of live elements currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer contains zero live elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the byte stride of each element.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Returns the required byte alignment of each element.
    pub fn align(&self) -> usize {
        self.align
    }

    /// Returns the number of elements that fit in a single 4 KiB page (`usize::MAX` for ZSTs).
    pub fn slots_per_page(&self) -> usize {
        self.slots_per_page
    }

    /// Returns the number of pages containing at least one live element.
    pub fn live_pages(&self) -> usize {
        if self.stride == 0 || self.len == 0 {
            0
        } else {
            self.len.div_ceil(self.slots_per_page)
        }
    }

    /// Returns the total number of heap-allocated 4 KiB pages (including retained empty pages).
    pub fn allocated_pages(&self) -> usize {
        self.pages.len()
    }

    /// Returns the dirty-page bitset for this buffer.
    pub fn dirty_pages(&self) -> &DirtyPageSet {
        &self.dirty_pages
    }

    /// Clears all dirty-page bits.
    pub fn clear_dirty_bits(&mut self) {
        self.dirty_pages.clear();
    }

    /// Writes a full 4 KiB page directly into `page_idx` without marking dirty, allocating
    /// zeroed pages only if `page_idx >= self.pages.len()`.
    #[allow(dead_code)]
    pub(crate) fn write_page_bytes(&mut self, page_idx: usize, src: &[u8; PAGE_SIZE]) {
        while self.pages.len() <= page_idx {
            self.pages.push(Self::alloc_zeroed_page());
        }
        let dst_page = self.pages[page_idx].as_ptr().cast::<u8>();
        #[allow(unsafe_code)]
        // SAFETY: `page_idx < self.pages.len()` guarantees `dst_page` points to a uniquely owned
        // 4 KiB `Page4K` with `SharedReadWrite` provenance; `src` is a separate `&[u8; PAGE_SIZE]`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst_page, PAGE_SIZE);
        }
    }

    /// Updates `self.len` after snapshot/delta page writes and zeroes all trailing inactive bytes
    /// on the last partial live page as well as any previously live pages beyond `new_live_pages`,
    /// without freeing allocated pages or marking dirty.
    #[allow(dead_code)]
    pub(crate) fn restore_len_and_zero_trailing(&mut self, new_len: usize) {
        let old_live = self.live_pages();
        self.len = new_len;
        let new_live = self.live_pages();

        if self.stride == 0 {
            return;
        }

        assert!(
            new_live <= self.pages.len(),
            "restore_len_and_zero_trailing requires allocated pages for new_len"
        );

        if new_live > 0 {
            let rem = new_len % self.slots_per_page;
            let items_on_last_page = if rem == 0 { self.slots_per_page } else { rem };
            let active_bytes = items_on_last_page * self.stride;
            if active_bytes < PAGE_SIZE {
                let last_page = self.pages[new_live - 1].as_ptr().cast::<u8>();
                #[allow(unsafe_code)]
                // SAFETY: `new_live - 1 < self.pages.len()` and `active_bytes < PAGE_SIZE`, so
                // `[active_bytes .. PAGE_SIZE]` lies strictly inside this uniquely owned `Page4K`.
                unsafe {
                    core::ptr::write_bytes(
                        last_page.add(active_bytes),
                        0,
                        PAGE_SIZE - active_bytes,
                    );
                }
            }
        }

        let zero_end = old_live.min(self.pages.len());
        if new_live < zero_end {
            for &page in &self.pages[new_live..zero_end] {
                let dst_page = page.as_ptr().cast::<u8>();
                #[allow(unsafe_code)]
                // SAFETY: Every pointer in `self.pages` points to a uniquely owned 4 KiB `Page4K`.
                unsafe {
                    core::ptr::write_bytes(dst_page, 0, PAGE_SIZE);
                }
            }
        }
    }

    /// Zeroes all currently live pages, resets `len` to `0`, and clears dirty bits without
    /// freeing allocated pages.
    #[allow(dead_code)]
    pub(crate) fn clear_retaining_capacity(&mut self) {
        if self.stride > 0 {
            let live = self.live_pages().min(self.pages.len());
            for &page in &self.pages[..live] {
                let dst_page = page.as_ptr().cast::<u8>();
                #[allow(unsafe_code)]
                // SAFETY: Every pointer in `self.pages` points to a uniquely owned 4 KiB `Page4K`.
                unsafe {
                    core::ptr::write_bytes(dst_page, 0, PAGE_SIZE);
                }
            }
        }
        self.len = 0;
        self.dirty_pages.clear();
    }

    /// Streams exact active element bytes (`&page[..items_on_page * stride]`) across all live
    /// pages into `sink` without allocation or tail-slack leakage.
    pub(crate) fn hash_active_bytes(&self, sink: &mut dyn ByteSink) -> EcsResult<()> {
        if self.stride == 0 || self.len == 0 {
            return Ok(());
        }
        let live = self.live_pages();
        for page_idx in 0..live {
            let items_on_page = if page_idx + 1 < live {
                self.slots_per_page
            } else {
                let rem = self.len % self.slots_per_page;
                if rem == 0 { self.slots_per_page } else { rem }
            };
            let active_len = items_on_page * self.stride;
            let page = self
                .page_bytes(page_idx)
                .expect("live page must be allocated");
            sink.write_bytes(&page[..active_len])?;
        }
        Ok(())
    }

    /// Exposes the raw page pointer slice for internal query iteration.
    #[allow(dead_code)]
    pub(crate) fn page_ptrs(&self) -> &[NonNull<Page4K>] {
        &self.pages
    }

    /// Splits mutable access into `(page_ptrs, dirty_pages, stride, slots_per_page)` for
    /// zero-allocation, Miri-clean internal query iteration.
    #[allow(dead_code)]
    pub(crate) fn split_query_mut(
        &mut self,
    ) -> (&[NonNull<Page4K>], &mut DirtyPageSet, usize, usize) {
        (
            &self.pages,
            &mut self.dirty_pages,
            self.stride,
            self.slots_per_page,
        )
    }
}

/// Thin statically typed wrapper over [`PagedByteBuffer`] for `Copy + Pod + Zeroable` values.
pub struct PagedBuffer<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> {
    inner: PagedByteBuffer,
    _marker: PhantomData<T>,
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> fmt::Debug for PagedBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedBuffer")
            .field("inner", &self.inner)
            .finish()
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> PagedBuffer<T> {
    /// Creates a new empty [`PagedBuffer<T>`], validating `size_of::<T>() <= 4096` and
    /// `align_of::<T>() <= 16`.
    pub fn new() -> EcsResult<Self> {
        let inner = PagedByteBuffer::new(core::mem::size_of::<T>(), core::mem::align_of::<T>())?;
        Ok(Self {
            inner,
            _marker: PhantomData,
        })
    }

    /// Appends `value` to the buffer and returns its index.
    pub fn push(&mut self, value: T) -> usize {
        if core::mem::size_of::<T>() == 0 {
            self.inner.push_raw(&[])
        } else {
            self.inner.push_raw(bytemuck::bytes_of(&value))
        }
    }

    /// Returns a copy of the element at `index`, or `None` if out of bounds.
    pub fn get(&self, index: usize) -> Option<T> {
        if index >= self.inner.len() {
            return None;
        }
        if core::mem::size_of::<T>() == 0 {
            return Some(T::zeroed());
        }
        self.inner
            .get_raw(index)
            .map(|bytes| *bytemuck::from_bytes::<T>(bytes))
    }

    /// Returns a shared reference to the element at `index`, or `None` if out of bounds.
    pub fn get_ref(&self, index: usize) -> Option<&T> {
        if index >= self.inner.len() {
            return None;
        }
        if core::mem::size_of::<T>() == 0 {
            #[allow(unsafe_code)]
            // SAFETY: `T` is a zero-sized `Pod` type; `NonNull::dangling()` is non-null and
            // properly aligned for zero-sized reads with no backing memory.
            unsafe {
                return Some(NonNull::<T>::dangling().as_ref());
            }
        }
        self.inner.get_raw(index).map(bytemuck::from_bytes::<T>)
    }

    /// Returns a mutable reference to the element at `index`, marking its page dirty when `size_of::<T>() > 0`.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index >= self.inner.len() {
            return None;
        }
        if core::mem::size_of::<T>() == 0 {
            #[allow(unsafe_code)]
            // SAFETY: `T` is a zero-sized `Pod` type; `NonNull::dangling()` is non-null and
            // properly aligned for zero-sized mutable references with no aliasing memory.
            unsafe {
                return Some(NonNull::<T>::dangling().as_mut());
            }
        }
        self.inner
            .get_raw_mut(index)
            .map(bytemuck::from_bytes_mut::<T>)
    }

    /// Overwrites the element at `index` with `value`, marking its page dirty when `size_of::<T>() > 0`.
    ///
    /// Panics if `index >= self.len()`.
    pub fn set(&mut self, index: usize, value: T) {
        if core::mem::size_of::<T>() == 0 {
            assert!(index < self.inner.len(), "set index out of bounds");
        } else {
            self.inner.write_raw(index, bytemuck::bytes_of(&value));
        }
    }

    /// Removes and returns the last element, zeroing its vacated slot without freeing pages.
    pub fn pop(&mut self) -> Option<T> {
        if self.inner.is_empty() {
            return None;
        }
        let value = self.get(self.inner.len() - 1)?;
        self.inner.pop_raw();
        Some(value)
    }

    /// Removes and returns the element at `index` by swapping in the last element and zeroing
    /// the vacated trailing slot without freeing pages.
    ///
    /// Panics if `index >= self.len()`.
    pub fn swap_remove(&mut self, index: usize) -> T {
        let value = self.get(index).expect("swap_remove index out of bounds");
        self.inner.swap_remove_raw(index);
        value
    }

    /// Returns the number of live elements currently stored.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if the buffer contains zero live elements.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns the number of pages containing at least one live element.
    pub fn live_pages(&self) -> usize {
        self.inner.live_pages()
    }

    /// Returns the total number of heap-allocated 4 KiB pages.
    pub fn allocated_pages(&self) -> usize {
        self.inner.allocated_pages()
    }

    /// Returns a shared view of the raw 4 KiB page at `page_idx`, if allocated.
    pub fn page_bytes(&self, page_idx: usize) -> Option<&[u8; PAGE_SIZE]> {
        self.inner.page_bytes(page_idx)
    }

    /// Returns the dirty-page bitset for this buffer.
    pub fn dirty_pages(&self) -> &DirtyPageSet {
        self.inner.dirty_pages()
    }

    /// Clears all dirty-page bits.
    pub fn clear_dirty_bits(&mut self) {
        self.inner.clear_dirty_bits();
    }

    /// Writes a full 4 KiB page directly into `page_idx` without marking dirty.
    #[allow(dead_code)]
    pub(crate) fn write_page_bytes(&mut self, page_idx: usize, src: &[u8; PAGE_SIZE]) {
        self.inner.write_page_bytes(page_idx, src);
    }

    /// Updates `len` after restore and zeroes partial-page tail slack and vacated full pages.
    #[allow(dead_code)]
    pub(crate) fn restore_len_and_zero_trailing(&mut self, new_len: usize) {
        self.inner.restore_len_and_zero_trailing(new_len);
    }

    /// Zeroes live pages, resets `len` to `0`, and clears dirty bits while retaining capacity.
    #[allow(dead_code)]
    pub(crate) fn clear_retaining_capacity(&mut self) {
        self.inner.clear_retaining_capacity();
    }

    /// Streams exact active element bytes into `sink`.
    #[allow(dead_code)]
    pub(crate) fn hash_active_bytes(&self, sink: &mut dyn ByteSink) -> EcsResult<()> {
        self.inner.hash_active_bytes(sink)
    }

    /// Iterates over all live elements in deterministic ascending index order.
    pub fn iter(&self) -> PagedBufferIter<'_, T> {
        PagedBufferIter {
            buffer: self,
            next_idx: 0,
        }
    }
}

/// Iterator yielding shared references to elements of a [`PagedBuffer<T>`] in ascending order.
pub struct PagedBufferIter<'a, T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> {
    buffer: &'a PagedBuffer<T>,
    next_idx: usize,
}

impl<'a, T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> Iterator
    for PagedBufferIter<'a, T>
{
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.buffer.get_ref(self.next_idx)?;
        self.next_idx += 1;
        Some(item)
    }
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
    struct ZeroSizedTag;

    #[test]
    fn non_power_of_two_24_byte_stride_crosses_page_boundary_cleanly() {
        assert_eq!(core::mem::size_of::<Vec3I64>(), 24);
        assert_eq!(core::mem::align_of::<Vec3I64>(), 8);

        let mut buf = PagedBuffer::<Vec3I64>::new().unwrap();
        assert_eq!(buf.inner.slots_per_page(), 170); // 4096 / 24 == 170 (16 bytes tail padding)

        for i in 0..350_i64 {
            buf.push(Vec3I64 {
                x: i,
                y: i * 10,
                z: i * 100,
            });
        }

        assert_eq!(buf.len(), 350);
        // 170 on page 0, 170 on page 1 (340), 10 on page 2 -> 3 live pages.
        assert_eq!(buf.live_pages(), 3);
        assert_eq!(buf.allocated_pages(), 3);
        assert_eq!(
            buf.dirty_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        for i in 0..350_usize {
            let expected = Vec3I64 {
                x: i as i64,
                y: (i as i64) * 10,
                z: (i as i64) * 100,
            };
            assert_eq!(buf.get(i), Some(expected));
            assert_eq!(buf.get_ref(i), Some(&expected));
        }

        // Verify mutating an element on page 1 marks only page 1 after clearing.
        buf.clear_dirty_bits();
        assert!(!buf.dirty_pages().any());
        buf.get_mut(170).unwrap().x = 9999;
        assert_eq!(buf.dirty_pages().iter_dirty().collect::<Vec<_>>(), vec![1]);
        assert_eq!(buf.get(170).unwrap().x, 9999);
    }

    #[test]
    fn capacity_retention_and_canonical_dead_slot_zeroing_hash_match() {
        // Fresh buffer with 170 elements (fills page 0 completely).
        let mut fresh = PagedBuffer::<Vec3I64>::new().unwrap();
        for i in 0..170_i64 {
            fresh.push(Vec3I64 {
                x: i,
                y: i + 1,
                z: i + 2,
            });
        }

        // Churned buffer: push 200 elements (2 pages), swap_remove and pop down to same 170 elements.
        let mut churned = PagedBuffer::<Vec3I64>::new().unwrap();
        for i in 0..200_i64 {
            churned.push(Vec3I64 {
                x: i,
                y: i + 1,
                z: i + 2,
            });
        }
        assert_eq!(churned.live_pages(), 2);
        assert_eq!(churned.allocated_pages(), 2);

        // Pop 30 elements so page 1 is completely vacated.
        for _ in 0..30 {
            churned.pop().unwrap();
        }
        assert_eq!(churned.len(), 170);
        assert_eq!(churned.live_pages(), 1);
        // Capacity is retained (page 1 is NOT deallocated).
        assert_eq!(churned.allocated_pages(), 2);

        // Page 0 hashes must be bit-identical between fresh and churned.
        let h_fresh_0 = blake3::hash(fresh.page_bytes(0).unwrap());
        let h_churned_0 = blake3::hash(churned.page_bytes(0).unwrap());
        assert_eq!(h_fresh_0, h_churned_0);

        // Vacated page 1 must be canonically all-zeroes.
        let h_zero = blake3::hash(&[0u8; PAGE_SIZE]);
        let h_churned_1 = blake3::hash(churned.page_bytes(1).unwrap());
        assert_eq!(h_churned_1, h_zero);

        // Now test swap_remove across page boundary: marks at most 2 distinct pages and zeros last.
        churned.push(Vec3I64 {
            x: 777,
            y: 888,
            z: 999,
        });
        assert_eq!(churned.live_pages(), 2);
        churned.clear_dirty_bits();

        let removed = churned.swap_remove(5);
        assert_eq!(removed, Vec3I64 { x: 5, y: 6, z: 7 });
        assert_eq!(
            churned.get(5),
            Some(Vec3I64 {
                x: 777,
                y: 888,
                z: 999
            })
        );
        assert_eq!(churned.live_pages(), 1);
        assert_eq!(churned.allocated_pages(), 2);
        assert_eq!(
            churned.dirty_pages().iter_dirty().collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(blake3::hash(churned.page_bytes(1).unwrap()), h_zero);

        // Compare against a fresh buffer with the same element at index 5.
        fresh.set(
            5,
            Vec3I64 {
                x: 777,
                y: 888,
                z: 999,
            },
        );
        assert_eq!(
            blake3::hash(fresh.page_bytes(0).unwrap()),
            blake3::hash(churned.page_bytes(0).unwrap())
        );
    }

    #[test]
    fn zst_buffer_allocates_zero_pages_and_sets_zero_dirty_bits() {
        let mut zst = PagedBuffer::<ZeroSizedTag>::new().unwrap();
        for _ in 0..10 {
            zst.push(ZeroSizedTag);
        }
        assert_eq!(zst.len(), 10);
        assert_eq!(zst.live_pages(), 0);
        assert_eq!(zst.allocated_pages(), 0);
        assert!(!zst.dirty_pages().any());
        assert_eq!(zst.get(0), Some(ZeroSizedTag));
        assert_eq!(zst.get_ref(9), Some(&ZeroSizedTag));
        assert!(zst.get_mut(5).is_some());
        assert!(!zst.dirty_pages().any());

        zst.set(3, ZeroSizedTag);
        assert_eq!(zst.swap_remove(2), ZeroSizedTag);
        assert_eq!(zst.pop(), Some(ZeroSizedTag));
        assert_eq!(zst.len(), 8);
        assert_eq!(zst.allocated_pages(), 0);
        assert!(!zst.dirty_pages().any());
        assert_eq!(zst.iter().count(), 8);
    }

    #[test]
    fn dirty_page_set_ascending_iteration_and_clear() {
        let mut set = DirtyPageSet::new();
        assert!(!set.any());
        assert_eq!(set.count(), 0);

        set.mark(130);
        set.mark(0);
        set.mark(64);
        set.mark(63);
        set.mark(64); // idempotent duplicate mark

        assert!(set.any());
        assert_eq!(set.count(), 4);
        assert!(set.is_dirty(0));
        assert!(set.is_dirty(63));
        assert!(set.is_dirty(64));
        assert!(set.is_dirty(130));
        assert!(!set.is_dirty(1));
        assert!(!set.is_dirty(500));

        assert_eq!(set.iter_dirty().collect::<Vec<_>>(), vec![0, 63, 64, 130]);

        let words_len = set.words().len();
        set.clear();
        assert!(!set.any());
        assert_eq!(set.count(), 0);
        assert_eq!(set.words().len(), words_len);
        assert!(set.iter_dirty().next().is_none());
    }

    #[test]
    fn restore_len_and_zero_trailing_zeroes_partial_tail_slack_and_vacated_pages() {
        let mut buf = PagedByteBuffer::new(24, 8).unwrap();
        assert_eq!(buf.slots_per_page(), 170);

        // Write two dirty pages filled with 0xAB (including tail slack bytes).
        let filled = [0xABu8; PAGE_SIZE];
        buf.write_page_bytes(0, &filled);
        buf.write_page_bytes(1, &filled);
        assert!(!buf.dirty_pages().any());
        assert_eq!(buf.allocated_pages(), 2);

        // Restore len = 200 -> page 0 full (170 items), page 1 partial (30 items).
        buf.restore_len_and_zero_trailing(200);
        assert_eq!(buf.len(), 200);
        assert_eq!(buf.live_pages(), 2);
        assert!(!buf.dirty_pages().any());
        let p1 = buf.page_bytes(1).unwrap();
        assert!(p1[..30 * 24].iter().all(|&b| b == 0xAB));
        assert!(p1[30 * 24..].iter().all(|&b| b == 0));

        // Shrink to len = 5 -> page 0 tail [5*24..4096] AND vacated page 1 [0..4096] are zeroed,
        // while allocated page capacity (2) is retained.
        buf.restore_len_and_zero_trailing(5);
        assert_eq!(buf.len(), 5);
        assert_eq!(buf.live_pages(), 1);
        assert_eq!(buf.allocated_pages(), 2);
        let p0 = buf.page_bytes(0).unwrap();
        assert!(p0[..5 * 24].iter().all(|&b| b == 0xAB));
        assert!(p0[5 * 24..].iter().all(|&b| b == 0));
        assert!(buf.page_bytes(1).unwrap().iter().all(|&b| b == 0));

        // Clear retaining capacity zeroes live page 0 and preserves allocated_pages == 2.
        buf.clear_retaining_capacity();
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.live_pages(), 0);
        assert_eq!(buf.allocated_pages(), 2);
        assert!(buf.page_bytes(0).unwrap().iter().all(|&b| b == 0));
        assert!(!buf.dirty_pages().any());
    }
}
