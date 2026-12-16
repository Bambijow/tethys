//! Zero-allocation, Miri-clean, deterministic multi-component queries.

use core::fmt;
use std::collections::BTreeMap;

use crate::column::{ColumnQueryMut, ColumnQueryRef, ComponentColumn};
use crate::component::{ComponentId, ComponentRegistry, SimComponent};
use crate::entity::{AliveEntitiesIter, EntityAllocator, EntityId};
use crate::error::{EcsError, EcsResult};
use crate::paged::PagedBuffer;

/// Maximum number of component terms supported in a single stack-allocated query.
const MAX_QUERY_TERMS: usize = 6;

#[derive(Copy, Clone, Debug)]
struct TermSpec {
    id: ComponentId,
    is_mut: bool,
    is_required: bool,
}

/// Stack-allocated buffer recording component borrow descriptors during query setup.
#[doc(hidden)]
pub struct TermSpecBuffer {
    terms: [Option<TermSpec>; MAX_QUERY_TERMS],
    len: usize,
}

impl TermSpecBuffer {
    fn new() -> Self {
        Self {
            terms: [None; MAX_QUERY_TERMS],
            len: 0,
        }
    }

    fn push(&mut self, id: ComponentId, is_mut: bool, is_required: bool) -> EcsResult<()> {
        if self.len >= MAX_QUERY_TERMS {
            return Err(EcsError::InvalidComponentLayout {
                name: "WorldQuery".into(),
                size: MAX_QUERY_TERMS,
                align: 1,
                reason: "query exceeds maximum of 6 flattened component terms",
            });
        }
        self.terms[self.len] = Some(TermSpec {
            id,
            is_mut,
            is_required,
        });
        self.len += 1;
        Ok(())
    }

    fn as_slice(&self) -> &[Option<TermSpec>] {
        &self.terms[..self.len]
    }

    fn check_aliasing(&self) -> EcsResult<()> {
        let terms = self.as_slice();
        for (i, slot_a) in terms.iter().enumerate() {
            let a = slot_a.expect("term index in bounds");
            for slot_b in &terms[(i + 1)..] {
                let b = slot_b.expect("term index in bounds");
                if a.id == b.id && (a.is_mut || b.is_mut) {
                    return Err(EcsError::AliasedComponentBorrow { id: a.id.0 });
                }
            }
        }
        Ok(())
    }
}

/// Opaque shared-column query state held inside [`QueryIter`].
#[doc(hidden)]
pub struct QueryRefState<'w>(Option<ColumnQueryRef<'w>>);

/// Opaque mutable-column query state held inside [`QueryIter`].
#[doc(hidden)]
pub struct QueryMutState<'w>(Option<ColumnQueryMut<'w>>);

enum ColumnBorrowInner<'w> {
    None,
    Ref(ColumnQueryRef<'w>),
    Mut(ColumnQueryMut<'w>),
}

/// Disjoint per-slot column borrow extracted during zero-allocation query setup.
#[doc(hidden)]
pub struct ColumnBorrow<'w>(ColumnBorrowInner<'w>);

impl<'w> ColumnBorrow<'w> {
    const EMPTY: Self = Self(ColumnBorrowInner::None);
}

mod sealed {
    pub trait Sealed {}
}

/// A deterministic, borrow-checked query specification over ECS storage.
///
/// Implemented for [`EntityId`], `&'w T`, `&'w mut T`, `Option<&'w T>`, `Option<&'w mut T>`
/// (where `T: SimComponent`), and tuples of arity 1 through 6.
///
/// This trait is sealed to prevent external implementations from violating aliasing or layout
/// invariants.
pub trait WorldQuery<'w>: sealed::Sealed + Sized {
    /// The item yielded for each matching entity.
    type Item;

    /// Internal cursor state held by [`QueryIter`].
    #[doc(hidden)]
    type State: 'w;

    /// Validates that every referenced component is registered with a matching `(size, align)`.
    #[doc(hidden)]
    fn validate(registry: &ComponentRegistry) -> EcsResult<()>;

    /// Appends every referenced component's access descriptor into `out`.
    #[doc(hidden)]
    fn collect_terms(out: &mut TermSpecBuffer) -> EcsResult<()>;

    /// Consumes extracted disjoint column borrows from `slots` starting at `*cursor`.
    #[doc(hidden)]
    fn build_state(slots: &mut [ColumnBorrow<'w>], cursor: &mut usize) -> Self::State;

    /// Returns `true` if `entity` satisfies every required component term without mutating
    /// any dirty-page state.
    #[doc(hidden)]
    fn matches(state: &Self::State, entity: EntityId) -> bool;

    /// Fetches the query item for `entity`, marking dirty bits only for yielded mutable slots.
    ///
    /// # Safety
    /// Caller must ensure `entity` is never passed more than once to `fetch` on the same
    /// `state` instance so returned `&'w mut T` references never alias.
    #[doc(hidden)]
    #[allow(unsafe_code)]
    unsafe fn fetch(state: &mut Self::State, entity: EntityId) -> Option<Self::Item>;
}

impl sealed::Sealed for EntityId {}

impl<'w> WorldQuery<'w> for EntityId {
    type Item = EntityId;
    type State = ();

    fn validate(_registry: &ComponentRegistry) -> EcsResult<()> {
        Ok(())
    }

    fn collect_terms(_out: &mut TermSpecBuffer) -> EcsResult<()> {
        Ok(())
    }

    fn build_state(_slots: &mut [ColumnBorrow<'w>], _cursor: &mut usize) -> Self::State {}

    #[inline]
    fn matches(_state: &Self::State, _entity: EntityId) -> bool {
        true
    }

    #[inline]
    #[allow(unsafe_code)]
    unsafe fn fetch(_state: &mut Self::State, entity: EntityId) -> Option<Self::Item> {
        Some(entity)
    }
}

impl<T: SimComponent> sealed::Sealed for &T {}

impl<'w, T: SimComponent> WorldQuery<'w> for &'w T {
    type Item = &'w T;
    type State = QueryRefState<'w>;

    fn validate(registry: &ComponentRegistry) -> EcsResult<()> {
        registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )
    }

    fn collect_terms(out: &mut TermSpecBuffer) -> EcsResult<()> {
        out.push(T::COMPONENT_ID, false, true)
    }

    fn build_state(slots: &mut [ColumnBorrow<'w>], cursor: &mut usize) -> Self::State {
        let slot = core::mem::replace(&mut slots[*cursor], ColumnBorrow::EMPTY);
        *cursor += 1;
        match slot.0 {
            ColumnBorrowInner::Ref(col) => QueryRefState(Some(col)),
            ColumnBorrowInner::None => QueryRefState(None),
            ColumnBorrowInner::Mut(_) => unreachable!("shared term received mutable borrow"),
        }
    }

    #[inline]
    fn matches(state: &Self::State, entity: EntityId) -> bool {
        state
            .0
            .as_ref()
            .is_some_and(|col| col.dense_index_of(entity).is_some())
    }

    #[inline]
    #[allow(unsafe_code)]
    unsafe fn fetch(state: &mut Self::State, entity: EntityId) -> Option<Self::Item> {
        let col = state.0.as_ref()?;
        let dense_idx = col.dense_index_of(entity)?;
        // SAFETY: `execute_query` validated both `T`'s layout against the sealed registry and
        // the backing `ComponentColumn`'s `(component_id, stride, align)` at runtime, and
        // `dense_index_of` verified `dense_idx < len`.
        Some(unsafe { col.get_typed_at::<T>(dense_idx) })
    }
}

impl<T: SimComponent> sealed::Sealed for &mut T {}

impl<'w, T: SimComponent> WorldQuery<'w> for &'w mut T {
    type Item = &'w mut T;
    type State = QueryMutState<'w>;

    fn validate(registry: &ComponentRegistry) -> EcsResult<()> {
        registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )
    }

    fn collect_terms(out: &mut TermSpecBuffer) -> EcsResult<()> {
        out.push(T::COMPONENT_ID, true, true)
    }

    fn build_state(slots: &mut [ColumnBorrow<'w>], cursor: &mut usize) -> Self::State {
        let slot = core::mem::replace(&mut slots[*cursor], ColumnBorrow::EMPTY);
        *cursor += 1;
        match slot.0 {
            ColumnBorrowInner::Mut(col) => QueryMutState(Some(col)),
            ColumnBorrowInner::None => QueryMutState(None),
            ColumnBorrowInner::Ref(_) => unreachable!("mutable term received shared borrow"),
        }
    }

    #[inline]
    fn matches(state: &Self::State, entity: EntityId) -> bool {
        state
            .0
            .as_ref()
            .is_some_and(|col| col.dense_index_of(entity).is_some())
    }

    #[inline]
    #[allow(unsafe_code)]
    unsafe fn fetch(state: &mut Self::State, entity: EntityId) -> Option<Self::Item> {
        let col = state.0.as_mut()?;
        let dense_idx = col.dense_index_of(entity)?;
        // SAFETY: `execute_query` validated both `T`'s layout against the sealed registry and
        // the backing `ComponentColumn`'s `(component_id, stride, align)` at runtime,
        // `dense_index_of` verified `dense_idx < len`, aliasing checks guaranteed exclusive
        // access to this column, and caller guarantees `entity` is never fetched twice (thus
        // `dense_idx` is visited at most once).
        Some(unsafe { col.get_typed_mut_at::<T>(dense_idx) })
    }
}

impl<T: SimComponent> sealed::Sealed for Option<&T> {}

impl<'w, T: SimComponent> WorldQuery<'w> for Option<&'w T> {
    type Item = Option<&'w T>;
    type State = QueryRefState<'w>;

    fn validate(registry: &ComponentRegistry) -> EcsResult<()> {
        registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )
    }

    fn collect_terms(out: &mut TermSpecBuffer) -> EcsResult<()> {
        out.push(T::COMPONENT_ID, false, false)
    }

    fn build_state(slots: &mut [ColumnBorrow<'w>], cursor: &mut usize) -> Self::State {
        let slot = core::mem::replace(&mut slots[*cursor], ColumnBorrow::EMPTY);
        *cursor += 1;
        match slot.0 {
            ColumnBorrowInner::Ref(col) => QueryRefState(Some(col)),
            ColumnBorrowInner::None => QueryRefState(None),
            ColumnBorrowInner::Mut(_) => {
                unreachable!("optional shared term received mutable borrow")
            }
        }
    }

    #[inline]
    fn matches(_state: &Self::State, _entity: EntityId) -> bool {
        true
    }

    #[inline]
    #[allow(unsafe_code)]
    unsafe fn fetch(state: &mut Self::State, entity: EntityId) -> Option<Self::Item> {
        let item = state.0.as_ref().and_then(|col| {
            let dense_idx = col.dense_index_of(entity)?;
            // SAFETY: `execute_query` validated both `T`'s layout against the sealed registry
            // and the backing `ComponentColumn`'s `(component_id, stride, align)` at runtime,
            // and `dense_index_of` verified `dense_idx < len`.
            Some(unsafe { col.get_typed_at::<T>(dense_idx) })
        });
        Some(item)
    }
}

impl<T: SimComponent> sealed::Sealed for Option<&mut T> {}

impl<'w, T: SimComponent> WorldQuery<'w> for Option<&'w mut T> {
    type Item = Option<&'w mut T>;
    type State = QueryMutState<'w>;

    fn validate(registry: &ComponentRegistry) -> EcsResult<()> {
        registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )
    }

    fn collect_terms(out: &mut TermSpecBuffer) -> EcsResult<()> {
        out.push(T::COMPONENT_ID, true, false)
    }

    fn build_state(slots: &mut [ColumnBorrow<'w>], cursor: &mut usize) -> Self::State {
        let slot = core::mem::replace(&mut slots[*cursor], ColumnBorrow::EMPTY);
        *cursor += 1;
        match slot.0 {
            ColumnBorrowInner::Mut(col) => QueryMutState(Some(col)),
            ColumnBorrowInner::None => QueryMutState(None),
            ColumnBorrowInner::Ref(_) => {
                unreachable!("optional mutable term received shared borrow")
            }
        }
    }

    #[inline]
    fn matches(_state: &Self::State, _entity: EntityId) -> bool {
        true
    }

    #[inline]
    #[allow(unsafe_code)]
    unsafe fn fetch(state: &mut Self::State, entity: EntityId) -> Option<Self::Item> {
        let item = state.0.as_mut().and_then(|col| {
            let dense_idx = col.dense_index_of(entity)?;
            // SAFETY: `execute_query` validated both `T`'s layout against the sealed registry
            // and the backing `ComponentColumn`'s `(component_id, stride, align)` at runtime,
            // `dense_index_of` verified `dense_idx < len`, aliasing checks guaranteed
            // exclusive access to this column, and caller guarantees `entity` is never fetched
            // twice. Dirty bits are only marked inside `get_typed_mut_at` when `Some` and
            // `size_of::<T>() > 0`.
            Some(unsafe { col.get_typed_mut_at::<T>(dense_idx) })
        });
        Some(item)
    }
}

macro_rules! impl_world_query_tuple {
    ($(($name:ident, $idx:tt)),+ $(,)?) => {
        impl<$($name: sealed::Sealed),+> sealed::Sealed for ($($name,)+) {}

        impl<'w, $($name: WorldQuery<'w>),+> WorldQuery<'w> for ($($name,)+) {
            type Item = ($($name::Item,)+);
            type State = ($($name::State,)+);

            fn validate(registry: &ComponentRegistry) -> EcsResult<()> {
                $($name::validate(registry)?;)+
                Ok(())
            }

            fn collect_terms(out: &mut TermSpecBuffer) -> EcsResult<()> {
                $($name::collect_terms(out)?;)+
                Ok(())
            }

            fn build_state(slots: &mut [ColumnBorrow<'w>], cursor: &mut usize) -> Self::State {
                ($($name::build_state(slots, cursor),)+)
            }

            #[inline]
            fn matches(state: &Self::State, entity: EntityId) -> bool {
                $($name::matches(&state.$idx, entity))&&+
            }

            #[inline]
            #[allow(unsafe_code)]
            unsafe fn fetch(state: &mut Self::State, entity: EntityId) -> Option<Self::Item> {
                // SAFETY: Caller guarantees `entity` is never passed more than once on `state`,
                // and each tuple element operates on its own disjoint state slot.
                Some(($((unsafe { $name::fetch(&mut state.$idx, entity) })?,)+))
            }
        }
    };
}

impl_world_query_tuple!((A, 0));
impl_world_query_tuple!((A, 0), (B, 1));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3), (E, 4));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3), (E, 4), (F, 5));

enum QueryDriver<'w> {
    Empty,
    Column {
        dense_entities: &'w PagedBuffer<EntityId>,
        len: u32,
        next_idx: usize,
    },
    Alive(AliveEntitiesIter<'w>),
}

impl QueryDriver<'_> {
    #[inline]
    fn next_entity(&mut self) -> Option<EntityId> {
        match self {
            Self::Empty => None,
            Self::Column {
                dense_entities,
                len,
                next_idx,
            } => {
                let idx = *next_idx;
                if idx >= *len as usize {
                    return None;
                }
                *next_idx = idx + 1;
                dense_entities.get(idx)
            }
            Self::Alive(iter) => iter.next(),
        }
    }
}

/// Deterministic, zero-allocation iterator yielding matching [`WorldQuery`] items.
pub struct QueryIter<'w, Q: WorldQuery<'w>> {
    driver: QueryDriver<'w>,
    state: Q::State,
}

impl<'w, Q: WorldQuery<'w>> fmt::Debug for QueryIter<'w, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let driver_kind = match &self.driver {
            QueryDriver::Empty => "Empty",
            QueryDriver::Column { .. } => "Column",
            QueryDriver::Alive(_) => "Alive",
        };
        f.debug_struct("QueryIter")
            .field("driver", &driver_kind)
            .finish()
    }
}

impl<'w, Q: WorldQuery<'w>> Iterator for QueryIter<'w, Q> {
    type Item = Q::Item;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let entity = self.driver.next_entity()?;
            // Two-phase match before fetch guarantees mutable terms (both `&mut T` and
            // `Option<&mut T>`) never mark dirty bits for entities that fail another required term.
            if !Q::matches(&self.state, entity) {
                continue;
            }
            #[allow(unsafe_code)]
            // SAFETY: Every `QueryDriver` yields strictly unique `EntityId`s:
            // - `Column` iterates `0..len` over `dense_entities`, which is 1-to-1 with sparse
            //   entity indices.
            // - `Alive` iterates `AliveEntitiesIter` in strictly ascending slot-index order.
            // Combined with the upfront aliasing check, no two yielded items can ever produce
            // aliased `&'w mut T` references.
            if let Some(item) = unsafe { Q::fetch(&mut self.state, entity) } {
                return Some(item);
            }
        }
    }
}

fn validate_column_against_registry(
    col_id: ComponentId,
    col: &ComponentColumn,
    registry: &ComponentRegistry,
) -> EcsResult<()> {
    let desc = registry
        .get(col_id)
        .ok_or(EcsError::UnregisteredComponent { id: col_id.0 })?;
    if col.component_id() != col_id || col.stride() != desc.size || col.align() != desc.align {
        return Err(EcsError::ComponentLayoutMismatch {
            id: col_id.0,
            expected_size: desc.size,
            expected_align: desc.align,
            actual_size: col.stride(),
            actual_align: col.align(),
        });
    }
    Ok(())
}

/// Validates and executes a deterministic, zero-allocation [`WorldQuery`] over ECS storage.
///
/// Preconditions checked in exact order:
/// 1. `registry` must be sealed.
/// 2. Every component term (required and `Option<...>`) must be registered with exact `(size, align)`.
/// 3. Flattened component terms must not exceed 6, and no two terms may reference the same
///    [`ComponentId`] if either borrow is mutable (multiple shared borrows of the same
///    [`ComponentId`] are permitted).
/// 4. Every present referenced [`ComponentColumn`] in `columns` must match the registered
///    `(component_id, size, align)` (including empty columns before the fast-path return).
///
/// Iteration is driven by the required component column with minimum `(len, ComponentId)`, or by
/// `allocator.iter_alive()` in ascending slot-index order when `Q` has zero required component terms.
pub fn execute_query<'w, Q: WorldQuery<'w>>(
    registry: &'w ComponentRegistry,
    allocator: &'w EntityAllocator,
    columns: &'w mut BTreeMap<ComponentId, ComponentColumn>,
) -> EcsResult<QueryIter<'w, Q>> {
    // 1. Require sealed registry.
    if !registry.is_sealed() {
        return Err(EcsError::InvalidComponentLayout {
            name: "ComponentRegistry".into(),
            size: 0,
            align: 1,
            reason: "component registry must be sealed before querying",
        });
    }

    // 2. Validate every component term (both required and optional) against the registry.
    Q::validate(registry)?;

    // 3. Collect stack-only term metadata and enforce disjoint mutable borrowing.
    let mut spec_buf = TermSpecBuffer::new();
    Q::collect_terms(&mut spec_buf)?;
    spec_buf.check_aliasing()?;

    // 4. Validate every present referenced column against the registry (including empty columns
    //    before the empty fast path) and select the driving column from required terms only,
    //    minimizing `(col_len, id)`.
    let mut has_required_component = false;
    let mut best_driver: Option<(u32, ComponentId)> = None;
    for slot in spec_buf.as_slice() {
        let term = slot.expect("term index in bounds");
        let existing_col = columns.get(&term.id);
        if let Some(col) = existing_col {
            validate_column_against_registry(term.id, col, registry)?;
        }
        if !term.is_required {
            continue;
        }
        has_required_component = true;
        let col_len = existing_col.map_or(0, ComponentColumn::len);
        let candidate = (col_len, term.id);
        if best_driver.is_none_or(|best| candidate < best) {
            best_driver = Some(candidate);
        }
    }

    let mut slots: [ColumnBorrow<'w>; MAX_QUERY_TERMS] =
        [const { ColumnBorrow::EMPTY }; MAX_QUERY_TERMS];

    // Fast path: at least one required component has zero live rows.
    if has_required_component && best_driver.is_some_and(|(len, _)| len == 0) {
        let mut cursor = 0;
        let state = Q::build_state(&mut slots, &mut cursor);
        debug_assert_eq!(cursor, spec_buf.len);
        return Ok(QueryIter {
            driver: QueryDriver::Empty,
            state,
        });
    }

    let driver_col_id = best_driver.map(|(_, id)| id);
    let mut driver_column: Option<(&'w PagedBuffer<EntityId>, u32)> = None;

    // 5. Single stack-only pass over `columns.iter_mut()` extracting disjoint column views.
    if spec_buf.len > 0 {
        for (&col_id, col) in columns.iter_mut() {
            let mut matched_any = false;
            let mut mutable_slot: Option<usize> = None;
            for (i, slot) in spec_buf.as_slice().iter().enumerate() {
                let term = slot.expect("term index in bounds");
                if term.id == col_id {
                    matched_any = true;
                    if term.is_mut {
                        debug_assert!(
                            mutable_slot.is_none(),
                            "aliasing check must prevent duplicate mutable borrows"
                        );
                        mutable_slot = Some(i);
                    }
                }
            }
            if !matched_any {
                continue;
            }

            // Re-verify runtime `(component_id, stride, align)` parity before splitting any view.
            validate_column_against_registry(col_id, col, registry)?;

            if let Some(slot_idx) = mutable_slot {
                let qm = col.split_query_mut();
                if driver_col_id == Some(col_id) {
                    driver_column = Some((qm.dense_entities, qm.len));
                }
                slots[slot_idx] = ColumnBorrow(ColumnBorrowInner::Mut(qm));
            } else {
                let col_ref: &'w ComponentColumn = &*col;
                let qr = col_ref.split_query_ref();
                if driver_col_id == Some(col_id) {
                    driver_column = Some((qr.dense_entities, qr.len));
                }
                for (i, slot) in spec_buf.as_slice().iter().enumerate() {
                    if slot.expect("term index in bounds").id == col_id {
                        slots[i] = ColumnBorrow(ColumnBorrowInner::Ref(qr));
                    }
                }
            }
        }
    }

    let driver = if !has_required_component {
        QueryDriver::Alive(allocator.iter_alive())
    } else if let Some((dense_entities, len)) = driver_column {
        QueryDriver::Column {
            dense_entities,
            len,
            next_idx: 0,
        }
    } else {
        QueryDriver::Empty
    };

    let mut cursor = 0;
    let state = Q::build_state(&mut slots, &mut cursor);
    debug_assert_eq!(cursor, spec_buf.len);

    Ok(QueryIter { driver, state })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pos {
        x: i32,
        y: i32,
    }

    impl SimComponent for Pos {
        const COMPONENT_ID: ComponentId = ComponentId(0);
        const NAME: &'static str = "Pos";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Vel {
        dx: i32,
        dy: i32,
    }

    impl SimComponent for Vel {
        const COMPONENT_ID: ComponentId = ComponentId(1);
        const NAME: &'static str = "Vel";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Health {
        hp: i32,
    }

    impl SimComponent for Health {
        const COMPONENT_ID: ComponentId = ComponentId(2);
        const NAME: &'static str = "Health";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct ZstTag;

    impl SimComponent for ZstTag {
        const COMPONENT_ID: ComponentId = ComponentId(3);
        const NAME: &'static str = "ZstTag";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct UnregisteredComp {
        v: u32,
    }

    impl SimComponent for UnregisteredComp {
        const COMPONENT_ID: ComponentId = ComponentId(99);
        const NAME: &'static str = "UnregisteredComp";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct WrongLayoutPos {
        x: i64,
        y: i64,
    }

    impl SimComponent for WrongLayoutPos {
        const COMPONENT_ID: ComponentId = ComponentId(0);
        const NAME: &'static str = "WrongLayoutPos";
    }

    fn setup_registry() -> ComponentRegistry {
        let mut reg = ComponentRegistry::new();
        reg.register_native::<Pos>().unwrap();
        reg.register_native::<Vel>().unwrap();
        reg.register_native::<Health>().unwrap();
        reg.register_native::<ZstTag>().unwrap();
        reg.seal().unwrap();
        reg
    }

    fn insert_comp<T: SimComponent>(
        columns: &mut BTreeMap<ComponentId, ComponentColumn>,
        entity: EntityId,
        val: T,
    ) {
        let col = columns.entry(T::COMPONENT_ID).or_insert_with(|| {
            ComponentColumn::new(
                T::COMPONENT_ID,
                core::mem::size_of::<T>(),
                core::mem::align_of::<T>(),
            )
            .unwrap()
        });
        col.insert(entity, val).unwrap();
    }

    #[test]
    fn unsealed_registry_is_rejected() {
        let mut reg = ComponentRegistry::new();
        reg.register_native::<Pos>().unwrap();
        let alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let err = execute_query::<&Pos>(&reg, &alloc, &mut cols).unwrap_err();
        assert_eq!(err.code(), "ECS_INVALID_COMPONENT_LAYOUT");
    }

    #[test]
    fn deterministic_multi_component_ordering_and_driver_tie_breaking() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();

        // Insert into Pos (id 0) in order [e2, e0, e1], and into Vel (id 1) in order [e1, e2, e0].
        // Equal lengths (3 == 3): driver tie-break MUST pick minimum ComponentId (Pos, id 0)
        // regardless of query tuple order `(&Vel, &Pos)` vs `(&Pos, &Vel)`.
        insert_comp(&mut cols, e2, Pos { x: 2, y: 0 });
        insert_comp(&mut cols, e0, Pos { x: 0, y: 0 });
        insert_comp(&mut cols, e1, Pos { x: 1, y: 0 });

        insert_comp(&mut cols, e1, Vel { dx: 10, dy: 0 });
        insert_comp(&mut cols, e2, Vel { dx: 20, dy: 0 });
        insert_comp(&mut cols, e0, Vel { dx: 30, dy: 0 });

        let order_a: Vec<EntityId> =
            execute_query::<(EntityId, &Pos, &Vel)>(&reg, &alloc, &mut cols)
                .unwrap()
                .map(|(e, _, _)| e)
                .collect();
        let order_b: Vec<EntityId> =
            execute_query::<(EntityId, &Vel, &Pos)>(&reg, &alloc, &mut cols)
                .unwrap()
                .map(|(e, _, _)| e)
                .collect();
        assert_eq!(order_a, vec![e2, e0, e1]);
        assert_eq!(order_b, vec![e2, e0, e1]);

        // Now add a 4th entity to Pos so Vel (len 3) < Pos (len 4): driver switches to Vel!
        let e3 = alloc.spawn();
        insert_comp(&mut cols, e3, Pos { x: 3, y: 0 });
        let order_c: Vec<EntityId> =
            execute_query::<(EntityId, &Pos, &Vel)>(&reg, &alloc, &mut cols)
                .unwrap()
                .map(|(e, _, _)| e)
                .collect();
        assert_eq!(order_c, vec![e1, e2, e0]);
    }

    #[test]
    fn required_with_optional_drives_from_required_not_smaller_optional() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let entities: Vec<EntityId> = (0..5).map(|_| alloc.spawn()).collect();
        for (i, &e) in entities.iter().enumerate() {
            insert_comp(&mut cols, e, Pos { x: i as i32, y: 0 });
        }
        // Only entity 2 has Health (smaller column, but optional!).
        insert_comp(&mut cols, entities[2], Health { hp: 50 });

        let rows: Vec<(EntityId, i32, Option<i32>)> =
            execute_query::<(EntityId, &Pos, Option<&Health>)>(&reg, &alloc, &mut cols)
                .unwrap()
                .map(|(e, p, h)| (e, p.x, h.map(|h| h.hp)))
                .collect();

        assert_eq!(
            rows,
            vec![
                (entities[0], 0, None),
                (entities[1], 1, None),
                (entities[2], 2, Some(50)),
                (entities[3], 3, None),
                (entities[4], 4, None),
            ]
        );
    }

    #[test]
    fn zero_required_terms_drives_from_alive_entities_and_option_mut_dirty_tracking() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();
        alloc.despawn(e1).unwrap();

        // Query<EntityId> yields alive entities in ascending slot order.
        let alive: Vec<EntityId> = execute_query::<EntityId>(&reg, &alloc, &mut cols)
            .unwrap()
            .collect();
        assert_eq!(alive, vec![e0, e2]);

        // Add Health ONLY to e2 (page 0) and a far-away entity e_far (page 1? Let's test None leaving page clean).
        insert_comp(&mut cols, e2, Health { hp: 100 });
        cols.get_mut(&Health::COMPONENT_ID)
            .unwrap()
            .clear_dirty_bits();

        // Query<(EntityId, Option<&mut Health>)> taking only e0 (which returns None) must leave
        // Health's dirty_data_pages completely clean!
        {
            let first = execute_query::<(EntityId, Option<&mut Health>)>(&reg, &alloc, &mut cols)
                .unwrap()
                .next()
                .unwrap();
            assert_eq!(first.0, e0);
            assert!(first.1.is_none());
        }
        assert!(
            !cols
                .get(&Health::COMPONENT_ID)
                .unwrap()
                .dirty_data_pages()
                .any()
        );

        // Iterating all alive entities yields Some(&mut Health) for e2 and marks page 0 dirty.
        let mut seen = Vec::new();
        for (e, hp) in
            execute_query::<(EntityId, Option<&mut Health>)>(&reg, &alloc, &mut cols).unwrap()
        {
            if let Some(h) = hp {
                h.hp += 25;
                seen.push((e, Some(h.hp)));
            } else {
                seen.push((e, None));
            }
        }
        assert_eq!(seen, vec![(e0, None), (e2, Some(125))]);
        assert_eq!(
            cols.get(&Health::COMPONENT_ID)
                .unwrap()
                .dirty_data_pages()
                .iter_dirty()
                .collect::<Vec<_>>(),
            vec![0]
        );
    }

    #[test]
    fn skipped_entity_on_multi_term_query_does_not_dirty_earlier_mut_term() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();

        // Health has 1 row (e0) -> Health drives `(&mut Health, &Pos)`.
        // Pos has 2 rows (e1, e2), neither is e0.
        insert_comp(&mut cols, e0, Health { hp: 10 });
        insert_comp(&mut cols, e1, Pos { x: 1, y: 1 });
        insert_comp(&mut cols, e2, Pos { x: 2, y: 2 });
        cols.get_mut(&Health::COMPONENT_ID)
            .unwrap()
            .clear_dirty_bits();

        let count = execute_query::<(&mut Health, &Pos)>(&reg, &alloc, &mut cols)
            .unwrap()
            .count();
        assert_eq!(count, 0);
        // Because e0 failed `&Pos`, Health's data page must NOT be marked dirty!
        assert!(
            !cols
                .get(&Health::COMPONENT_ID)
                .unwrap()
                .dirty_data_pages()
                .any()
        );
    }

    #[test]
    fn aliasing_rules_reject_conflicting_borrows_and_allow_multiple_shared_reads() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();
        let e0 = alloc.spawn();
        insert_comp(&mut cols, e0, Pos { x: 7, y: 9 });

        assert_eq!(
            execute_query::<(&mut Pos, &mut Pos)>(&reg, &alloc, &mut cols).unwrap_err(),
            EcsError::AliasedComponentBorrow { id: 0 }
        );
        assert_eq!(
            execute_query::<(&Pos, &mut Pos)>(&reg, &alloc, &mut cols).unwrap_err(),
            EcsError::AliasedComponentBorrow { id: 0 }
        );
        assert_eq!(
            execute_query::<(&mut Pos, Option<&Pos>)>(&reg, &alloc, &mut cols).unwrap_err(),
            EcsError::AliasedComponentBorrow { id: 0 }
        );
        assert_eq!(
            execute_query::<(Option<&Pos>, Option<&mut Pos>)>(&reg, &alloc, &mut cols).unwrap_err(),
            EcsError::AliasedComponentBorrow { id: 0 }
        );

        // Multiple shared reads on the same ComponentId succeed cleanly.
        let pairs: Vec<(Pos, Pos)> = execute_query::<(&Pos, &Pos)>(&reg, &alloc, &mut cols)
            .unwrap()
            .map(|(a, b)| (*a, *b))
            .collect();
        assert_eq!(pairs, vec![(Pos { x: 7, y: 9 }, Pos { x: 7, y: 9 })]);

        let shared_opt: Vec<(Pos, Option<Pos>)> =
            execute_query::<(&Pos, Option<&Pos>)>(&reg, &alloc, &mut cols)
                .unwrap()
                .map(|(a, b)| (*a, b.copied()))
                .collect();
        assert_eq!(
            shared_opt,
            vec![(Pos { x: 7, y: 9 }, Some(Pos { x: 7, y: 9 }))]
        );
    }

    #[test]
    fn distinguishes_unregistered_component_layout_mismatch_and_registered_empty_column() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();
        let e0 = alloc.spawn();
        insert_comp(&mut cols, e0, Pos { x: 1, y: 2 });

        // Unregistered component (required and optional) returns UnregisteredComponent.
        assert_eq!(
            execute_query::<&UnregisteredComp>(&reg, &alloc, &mut cols).unwrap_err(),
            EcsError::UnregisteredComponent { id: 99 }
        );
        assert_eq!(
            execute_query::<(&Pos, Option<&UnregisteredComp>)>(&reg, &alloc, &mut cols)
                .unwrap_err(),
            EcsError::UnregisteredComponent { id: 99 }
        );

        // Layout mismatch returns ComponentLayoutMismatch.
        assert_eq!(
            execute_query::<&WrongLayoutPos>(&reg, &alloc, &mut cols).unwrap_err(),
            EcsError::ComponentLayoutMismatch {
                id: 0,
                expected_size: 8,
                expected_align: 4,
                actual_size: 16,
                actual_align: 8,
            }
        );

        // Registered component with NO column allocated yet yields an empty iterator (Ok, 0 rows).
        let empty_count = execute_query::<(&Pos, &Vel)>(&reg, &alloc, &mut cols)
            .unwrap()
            .count();
        assert_eq!(empty_count, 0);
    }

    #[test]
    fn zst_queries_work_without_touching_data_pages_or_dirty_bits() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        insert_comp(&mut cols, e0, ZstTag);
        insert_comp(&mut cols, e1, ZstTag);
        insert_comp(&mut cols, e0, Health { hp: 10 });
        insert_comp(&mut cols, e1, Health { hp: 20 });

        cols.get_mut(&ZstTag::COMPONENT_ID)
            .unwrap()
            .clear_dirty_bits();
        cols.get_mut(&Health::COMPONENT_ID)
            .unwrap()
            .clear_dirty_bits();

        for (_tag, hp) in execute_query::<(&ZstTag, &mut Health)>(&reg, &alloc, &mut cols).unwrap()
        {
            hp.hp += 5;
        }
        assert!(!cols.get(&ZstTag::COMPONENT_ID).unwrap().has_dirty_pages());
        assert_eq!(
            cols.get(&Health::COMPONENT_ID)
                .unwrap()
                .dirty_data_pages()
                .iter_dirty()
                .collect::<Vec<_>>(),
            vec![0]
        );

        // Mutable ZST query collects cleanly under Miri and leaves ZST data pages clean.
        let zst_refs: Vec<&mut ZstTag> = execute_query::<&mut ZstTag>(&reg, &alloc, &mut cols)
            .unwrap()
            .collect();
        assert_eq!(zst_refs.len(), 2);
        assert!(
            !cols
                .get(&ZstTag::COMPONENT_ID)
                .unwrap()
                .dirty_data_pages()
                .any()
        );
    }

    #[test]
    fn collect_mut_refs_sharing_page_zero_is_miri_clean() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let mut entities = Vec::new();
        for i in 0..16_i32 {
            let e = alloc.spawn();
            entities.push(e);
            insert_comp(&mut cols, e, Health { hp: i * 10 });
        }

        // Collect all `&mut Health` on Page 0 simultaneously and mutate through every reference.
        {
            let mut refs: Vec<&mut Health> = execute_query::<&mut Health>(&reg, &alloc, &mut cols)
                .unwrap()
                .collect();
            assert_eq!(refs.len(), 16);
            for (idx, h) in refs.iter_mut().enumerate() {
                h.hp += (idx as i32) + 1;
            }
            // Touch again in reverse order to stress Stacked/Tree Borrows provenance.
            for h in refs.iter_mut().rev() {
                h.hp *= 2;
            }
        }

        let health_col = cols.get(&Health::COMPONENT_ID).unwrap();
        for (idx, &e) in entities.iter().enumerate() {
            let expected = ((idx as i32) * 10 + (idx as i32) + 1) * 2;
            assert_eq!(
                health_col.get::<Health>(e).unwrap(),
                Some(&Health { hp: expected })
            );
        }
    }

    #[test]
    fn six_arity_tuple_query_compiles_and_executes() {
        let reg = setup_registry();
        let mut alloc = EntityAllocator::new();
        let mut cols = BTreeMap::new();

        let e0 = alloc.spawn();
        insert_comp(&mut cols, e0, Pos { x: 1, y: 2 });
        insert_comp(&mut cols, e0, Vel { dx: 3, dy: 4 });
        insert_comp(&mut cols, e0, Health { hp: 50 });
        insert_comp(&mut cols, e0, ZstTag);

        type SixRow = (EntityId, Pos, Vel, Health, Option<ZstTag>, Option<Pos>);
        let rows: Vec<SixRow> = execute_query::<(
            EntityId,
            &Pos,
            &mut Vel,
            &mut Health,
            Option<&ZstTag>,
            Option<&Pos>,
        )>(&reg, &alloc, &mut cols)
        .unwrap()
        .map(|(e, p, v, h, t, p2)| {
            v.dx += 1;
            h.hp += 10;
            (e, *p, *v, *h, t.copied(), p2.copied())
        })
        .collect();

        assert_eq!(
            rows,
            vec![(
                e0,
                Pos { x: 1, y: 2 },
                Vel { dx: 4, dy: 4 },
                Health { hp: 60 },
                Some(ZstTag),
                Some(Pos { x: 1, y: 2 }),
            )]
        );
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Aligned8 {
        v: i64,
    }

    impl SimComponent for Aligned8 {
        const COMPONENT_ID: ComponentId = ComponentId(4);
        const NAME: &'static str = "Aligned8";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct CompE(u32);

    impl SimComponent for CompE {
        const COMPONENT_ID: ComponentId = ComponentId(5);
        const NAME: &'static str = "CompE";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct CompF(u32);

    impl SimComponent for CompF {
        const COMPONENT_ID: ComponentId = ComponentId(6);
        const NAME: &'static str = "CompF";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct CompG(u32);

    impl SimComponent for CompG {
        const COMPONENT_ID: ComponentId = ComponentId(7);
        const NAME: &'static str = "CompG";
    }

    #[test]
    fn mismatched_runtime_column_layout_or_id_is_rejected_including_when_empty() {
        let mut reg = ComponentRegistry::new();
        reg.register_native::<Pos>().unwrap();
        reg.register_native::<Vel>().unwrap();
        reg.register_native::<Health>().unwrap();
        reg.register_native::<ZstTag>().unwrap();
        reg.register_native::<Aligned8>().unwrap();
        reg.seal().unwrap();

        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();

        // 1. Wrong stride for non-ZST `Pos` (expected 8/4, actual 16/4), both empty and non-empty.
        {
            let mut cols = BTreeMap::new();
            let mut bad = ComponentColumn::new(Pos::COMPONENT_ID, 16, 4).unwrap();
            cols.insert(Pos::COMPONENT_ID, bad);

            let expected = EcsError::ComponentLayoutMismatch {
                id: Pos::COMPONENT_ID.0,
                expected_size: 8,
                expected_align: 4,
                actual_size: 16,
                actual_align: 4,
            };
            assert_eq!(
                execute_query::<&Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
            assert_eq!(
                execute_query::<&mut Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );

            bad = cols.remove(&Pos::COMPONENT_ID).unwrap();
            bad.insert_raw(e0, &[0u8; 16]).unwrap();
            cols.insert(Pos::COMPONENT_ID, bad);
            assert_eq!(
                execute_query::<&Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
            assert_eq!(
                execute_query::<&mut Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
        }

        // 2. Wrong align: over-aligned `Pos` (expected 8/4, actual 8/8) and under-aligned
        //    `Aligned8` (expected 8/8, actual 8/4), both empty and non-empty.
        {
            let mut cols = BTreeMap::new();
            cols.insert(
                Pos::COMPONENT_ID,
                ComponentColumn::new(Pos::COMPONENT_ID, 8, 8).unwrap(),
            );
            let expected_pos = EcsError::ComponentLayoutMismatch {
                id: Pos::COMPONENT_ID.0,
                expected_size: 8,
                expected_align: 4,
                actual_size: 8,
                actual_align: 8,
            };
            assert_eq!(
                execute_query::<&Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected_pos
            );
            cols.get_mut(&Pos::COMPONENT_ID)
                .unwrap()
                .insert_raw(e0, &[0u8; 8])
                .unwrap();
            assert_eq!(
                execute_query::<&mut Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected_pos
            );

            cols.clear();
            cols.insert(
                Aligned8::COMPONENT_ID,
                ComponentColumn::new(Aligned8::COMPONENT_ID, 8, 4).unwrap(),
            );
            let expected_a8 = EcsError::ComponentLayoutMismatch {
                id: Aligned8::COMPONENT_ID.0,
                expected_size: 8,
                expected_align: 8,
                actual_size: 8,
                actual_align: 4,
            };
            assert_eq!(
                execute_query::<&Aligned8>(&reg, &alloc, &mut cols).unwrap_err(),
                expected_a8
            );
            cols.get_mut(&Aligned8::COMPONENT_ID)
                .unwrap()
                .insert_raw(e0, &[0u8; 8])
                .unwrap();
            assert_eq!(
                execute_query::<&mut Aligned8>(&reg, &alloc, &mut cols).unwrap_err(),
                expected_a8
            );
        }

        // 3. `stride == 0` for non-ZST `Pos` (expected 8/4, actual 0/1), both empty and non-empty.
        {
            let mut cols = BTreeMap::new();
            cols.insert(
                Pos::COMPONENT_ID,
                ComponentColumn::new(Pos::COMPONENT_ID, 0, 1).unwrap(),
            );
            let expected = EcsError::ComponentLayoutMismatch {
                id: Pos::COMPONENT_ID.0,
                expected_size: 8,
                expected_align: 4,
                actual_size: 0,
                actual_align: 1,
            };
            assert_eq!(
                execute_query::<&Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
            cols.get_mut(&Pos::COMPONENT_ID)
                .unwrap()
                .insert_raw(e0, &[])
                .unwrap();
            assert_eq!(
                execute_query::<&mut Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
        }

        // 4. `stride > 0` for ZST `ZstTag` (expected 0/1, actual 4/4), both empty and non-empty.
        {
            let mut cols = BTreeMap::new();
            cols.insert(
                ZstTag::COMPONENT_ID,
                ComponentColumn::new(ZstTag::COMPONENT_ID, 4, 4).unwrap(),
            );
            let expected = EcsError::ComponentLayoutMismatch {
                id: ZstTag::COMPONENT_ID.0,
                expected_size: 0,
                expected_align: 1,
                actual_size: 4,
                actual_align: 4,
            };
            assert_eq!(
                execute_query::<&ZstTag>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
            cols.get_mut(&ZstTag::COMPONENT_ID)
                .unwrap()
                .insert_raw(e0, &[0u8; 4])
                .unwrap();
            assert_eq!(
                execute_query::<&mut ZstTag>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
        }

        // 5. Wrong `col.component_id()` stored under `Pos::COMPONENT_ID`, both empty and non-empty.
        {
            let mut cols = BTreeMap::new();
            cols.insert(
                Pos::COMPONENT_ID,
                ComponentColumn::new(Vel::COMPONENT_ID, 8, 4).unwrap(),
            );
            let expected = EcsError::ComponentLayoutMismatch {
                id: Pos::COMPONENT_ID.0,
                expected_size: 8,
                expected_align: 4,
                actual_size: 8,
                actual_align: 4,
            };
            assert_eq!(
                execute_query::<&Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
            cols.get_mut(&Pos::COMPONENT_ID)
                .unwrap()
                .insert_raw(e0, &[0u8; 8])
                .unwrap();
            assert_eq!(
                execute_query::<&mut Pos>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
        }

        // 6. Optional mismatched column is still rejected when required term is empty/absent.
        {
            let mut cols = BTreeMap::new();
            cols.insert(
                Health::COMPONENT_ID,
                ComponentColumn::new(Health::COMPONENT_ID, 8, 4).unwrap(),
            );
            let expected = EcsError::ComponentLayoutMismatch {
                id: Health::COMPONENT_ID.0,
                expected_size: 4,
                expected_align: 4,
                actual_size: 8,
                actual_align: 4,
            };
            assert_eq!(
                execute_query::<(&Pos, Option<&Health>)>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
            cols.get_mut(&Health::COMPONENT_ID)
                .unwrap()
                .insert_raw(e0, &[0u8; 8])
                .unwrap();
            assert_eq!(
                execute_query::<(&Pos, Option<&mut Health>)>(&reg, &alloc, &mut cols).unwrap_err(),
                expected
            );
        }
    }

    #[test]
    fn nested_tuple_exceeding_max_terms_returns_error_instead_of_panicking() {
        let mut reg = ComponentRegistry::new();
        reg.register_native::<Pos>().unwrap();
        reg.register_native::<Vel>().unwrap();
        reg.register_native::<Health>().unwrap();
        reg.register_native::<ZstTag>().unwrap();
        reg.register_native::<CompE>().unwrap();
        reg.register_native::<CompF>().unwrap();
        reg.register_native::<CompG>().unwrap();
        reg.seal().unwrap();

        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();
        let mut cols = BTreeMap::new();
        insert_comp(&mut cols, e0, Pos { x: 1, y: 2 });
        insert_comp(&mut cols, e0, Vel { dx: 3, dy: 4 });
        insert_comp(&mut cols, e0, Health { hp: 50 });
        insert_comp(&mut cols, e0, ZstTag);
        insert_comp(&mut cols, e0, CompE(5));
        insert_comp(&mut cols, e0, CompF(6));
        insert_comp(&mut cols, e0, CompG(7));

        // 7 flattened component terms via nested tuples must return Err instead of panicking.
        let err = execute_query::<((&Pos, &Vel, &Health), (&ZstTag, &CompE, &CompF), &CompG)>(
            &reg, &alloc, &mut cols,
        )
        .unwrap_err();
        assert_eq!(
            err,
            EcsError::InvalidComponentLayout {
                name: "WorldQuery".into(),
                size: MAX_QUERY_TERMS,
                align: 1,
                reason: "query exceeds maximum of 6 flattened component terms",
            }
        );

        // Nested tuple with exactly 6 flattened component terms + EntityId succeeds cleanly.
        let rows: Vec<(EntityId, i32, u32)> =
            execute_query::<((EntityId, &Pos, &Vel), (&Health, &ZstTag), (&CompE, &CompF))>(
                &reg, &alloc, &mut cols,
            )
            .unwrap()
            .map(|((e, p, _v), (h, _t), (ce, cf))| (e, p.x + h.hp, ce.0 + cf.0))
            .collect();
        assert_eq!(rows, vec![(e0, 51, 11)]);
    }
}
