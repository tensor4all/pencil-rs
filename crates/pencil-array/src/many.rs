use std::sync::Arc;

use thiserror::Error;

use crate::{
    ArrayError, ExtraShape, GeometryError, Pencil, PencilArrayView, PencilArrayViewMut,
    array_control_kernel::{self, LayoutState, ManyKernelError},
    checked::{check_storage_len, pencil_storage_len, try_array_vec},
};

#[derive(Debug, Error)]
/// An error from a transactional [`ManyPencilArray::overwrite_with`] operation.
pub enum OverwriteError<E> {
    /// The target layout or array state was invalid.
    #[error(transparent)]
    Array(#[from] ArrayError),

    /// The writer returned its own error after the array had been poisoned.
    #[error("overwrite closure failed")]
    Writer(E),
}

#[derive(Debug)]
/// Shared buffer registered for several compatible layouts; only the active
/// layout is observable (updated via [`Self::overwrite_with`]).
pub struct ManyPencilArray<T, const N: usize, const M: usize> {
    pencils: Box<[Arc<Pencil<N, M>>]>,
    extra_shape: ExtraShape,
    storage: Vec<T>,
    state: LayoutState,
}

impl<T, const N: usize, const M: usize> ManyPencilArray<T, N, M> {
    /// Takes ownership of a buffer sized for the largest registered layout
    /// (nonempty distinct layouts sharing topology/global shape, containing `active`).
    pub fn from_vec(
        pencils: impl Into<Box<[Arc<Pencil<N, M>>]>>,
        active: usize,
        extra_shape: ExtraShape,
        storage: Vec<T>,
    ) -> Result<Self, ArrayError> {
        Self::from_vec_preserving(pencils, active, extra_shape, storage)
            .map_err(|(error, _storage)| error)
    }

    /// Like [`Self::from_vec`], returning `storage` alongside the error on failure.
    pub fn from_vec_preserving(
        pencils: impl Into<Box<[Arc<Pencil<N, M>>]>>,
        active: usize,
        extra_shape: ExtraShape,
        storage: Vec<T>,
    ) -> Result<Self, (ArrayError, Vec<T>)> {
        let pencils = pencils.into();
        let Err(error) = validate_registry(&pencils, active, &extra_shape)
            .and_then(|required| check_storage_len(required, storage.len()))
        else {
            return Ok(Self::from_validated(pencils, active, extra_shape, storage));
        };
        Err((error, storage))
    }

    /// Allocates the largest registered local layout and fills it with `value`.
    pub fn from_elem(
        pencils: impl Into<Box<[Arc<Pencil<N, M>>]>>,
        active: usize,
        extra_shape: ExtraShape,
        value: T,
    ) -> Result<Self, ArrayError>
    where
        T: Clone,
    {
        let pencils = pencils.into();
        let required = validate_registry(&pencils, active, &extra_shape)?;
        let mut storage = try_array_vec(required)?;
        storage.resize(required, value);
        Ok(Self::from_validated(pencils, active, extra_shape, storage))
    }

    fn from_validated(
        pencils: Box<[Arc<Pencil<N, M>>]>,
        active: usize,
        extra_shape: ExtraShape,
        storage: Vec<T>,
    ) -> Self {
        Self {
            pencils,
            extra_shape,
            storage,
            state: LayoutState::Valid(active),
        }
    }

    /// Returns every registered pencil in registration order.
    pub fn pencils(&self) -> &[Arc<Pencil<N, M>>] {
        &self.pencils
    }

    /// Returns the initialized backing storage length in elements.
    pub fn storage_len(&self) -> usize {
        self.storage.len()
    }

    /// Returns the backing storage capacity in elements.
    pub fn storage_capacity(&self) -> usize {
        self.storage.capacity()
    }

    /// Consumes the array and returns its full backing storage (capacity preserved).
    pub fn into_storage(self) -> Vec<T> {
        self.storage
    }

    /// Decomposes a non-poisoned array into `(pencils, active, extra_shape, storage)`.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> Result<(Box<[Arc<Pencil<N, M>>]>, usize, ExtraShape, Vec<T>), ArrayError> {
        self.into_parts_preserving()
            .map_err(|(error, _array)| error)
    }

    /// Like [`Self::into_parts`], returning `self` alongside the error if poisoned.
    #[allow(clippy::type_complexity)]
    pub fn into_parts_preserving(
        self,
    ) -> Result<(Box<[Arc<Pencil<N, M>>]>, usize, ExtraShape, Vec<T>), (ArrayError, Self)> {
        let active = match self.active_index() {
            Ok(active) => active,
            Err(error) => return Err((error, self)),
        };
        let Self {
            pencils,
            extra_shape,
            storage,
            state: _,
        } = self;
        Ok((pencils, active, extra_shape, storage))
    }

    /// Returns the active pencil, or [`ArrayError::Poisoned`] after an incomplete write.
    pub fn active_pencil(&self) -> Result<&Pencil<N, M>, ArrayError> {
        Ok(self.pencils[self.active_index()?].as_ref())
    }

    /// Returns the extra shape shared by every registered layout.
    pub fn extra_shape(&self) -> &ExtraShape {
        &self.extra_shape
    }

    /// Returns a read-only view of the active layout's buffer prefix.
    pub fn active_view(&self) -> Result<PencilArrayView<'_, T, N, M>, ArrayError> {
        let index = self.active_index()?;
        let used_len = self.layout_len(index)?;
        PencilArrayView::new(
            self.pencils[index].as_ref(),
            &self.extra_shape,
            &self.storage[..used_len],
        )
    }

    /// Returns an exclusive view of the active layout's buffer prefix.
    pub fn active_view_mut(&mut self) -> Result<PencilArrayViewMut<'_, T, N, M>, ArrayError> {
        let index = self.active_index()?;
        self.view_mut_at(index)
    }

    fn view_mut_at(&mut self, index: usize) -> Result<PencilArrayViewMut<'_, T, N, M>, ArrayError> {
        let used_len = self.layout_len(index)?;
        PencilArrayViewMut::new(
            self.pencils[index].as_ref(),
            &self.extra_shape,
            &mut self.storage[..used_len],
        )
    }

    /// Overwrites the registered `target` layout view and activates it (no redistribution).
    ///
    /// Marks `self` poisoned before `write` runs; `Err` or unwind leaves it
    /// poisoned (recoverable via a later complete `overwrite_with`). `write`
    /// must initialize **every** target element before returning `Ok` (coverage
    /// is unchecked at runtime, so an incomplete `Ok` exposes stale data).
    pub fn overwrite_with<F, E>(
        &mut self,
        target: &Pencil<N, M>,
        write: F,
    ) -> Result<(), OverwriteError<E>>
    where
        F: FnOnce(PencilArrayViewMut<'_, T, N, M>) -> Result<(), E>,
    {
        let target_index = self
            .find_layout(target)
            .ok_or(ArrayError::IncompatiblePencils)?;
        let guard = LayoutWriteGuard::new(self);
        write(guard.array.view_mut_at(target_index)?).map_err(OverwriteError::Writer)?;
        guard.commit(target_index)?;
        Ok(())
    }

    pub(crate) fn active_index(&self) -> Result<usize, ArrayError> {
        array_control_kernel::active_layout(self.state, self.pencils.len()).map_err(many_error)
    }

    pub(crate) fn find_layout(&self, pencil: &Pencil<N, M>) -> Option<usize> {
        self.pencils
            .iter()
            .position(|registered| registered.same_layout(pencil))
    }

    pub(crate) fn begin_in_place_write(
        &mut self,
    ) -> Result<LayoutWriteGuard<'_, T, N, M>, ArrayError> {
        self.state = array_control_kernel::begin_write(self.state, self.pencils.len())
            .map_err(many_error)?;
        Ok(LayoutWriteGuard { array: self })
    }

    fn layout_len(&self, index: usize) -> Result<usize, ArrayError> {
        let index = array_control_kernel::check_layout_index(index, self.pencils.len())
            .map_err(many_error)?;
        pencil_storage_len(&self.pencils[index], &self.extra_shape)
    }
}

#[derive(Debug)]
pub(crate) struct LayoutWriteGuard<'a, T, const N: usize, const M: usize> {
    array: &'a mut ManyPencilArray<T, N, M>,
}

impl<'a, T, const N: usize, const M: usize> LayoutWriteGuard<'a, T, N, M> {
    fn new(array: &'a mut ManyPencilArray<T, N, M>) -> Self {
        array.state = LayoutState::Poisoned;
        Self { array }
    }

    pub(crate) fn storage_mut(&mut self) -> &mut [T] {
        &mut self.array.storage
    }

    pub(crate) fn commit(self, index: usize) -> Result<(), ArrayError> {
        self.array.state = array_control_kernel::commit_layout(index, self.array.pencils.len())
            .map_err(many_error)?;
        Ok(())
    }
}

#[inline]
pub(crate) fn many_error(error: ManyKernelError) -> ArrayError {
    match error {
        ManyKernelError::IncompatiblePencils => ArrayError::IncompatiblePencils,
        ManyKernelError::InvalidActiveLayout {
            index,
            layout_count,
        } => ArrayError::InvalidActiveLayout {
            index,
            layout_count,
        },
        ManyKernelError::Poisoned => ArrayError::Poisoned,
        ManyKernelError::SizeOverflow => GeometryError::SizeOverflow.into(),
        ManyKernelError::StorageLengthMismatch { required, actual } => {
            ArrayError::StorageLengthMismatch { required, actual }
        }
        ManyKernelError::LengthMismatch => unreachable!("every registry row has its width"),
    }
}

fn validate_registry<const N: usize, const M: usize>(
    pencils: &[Arc<Pencil<N, M>>],
    active: usize,
    extra_shape: &ExtraShape,
) -> Result<usize, ArrayError> {
    // One row per pencil in three tables: [topology address, global shape], [decomposition,
    // logical_to_memory], [local_len]; `Arc::ptr_eq` compares the topology addresses.
    let (shared_len, layouts_len) = (pencils.len() * (N + 1), pencils.len() * (M + N));
    let words = shared_len + layouts_len + pencils.len();
    // Typical registries fit on the stack; larger ones take an infallible heap allocation.
    let mut stack = [0; 128];
    let mut heap = Vec::new();
    let tables = if words <= stack.len() {
        &mut stack[..words]
    } else {
        heap.resize(words, 0);
        &mut heap[..]
    };
    let (shared, rest) = tables.split_at_mut(shared_len);
    let (layouts, local_lens) = rest.split_at_mut(layouts_len);
    for (index, pencil) in pencils.iter().enumerate() {
        let row = &mut shared[index * (N + 1)..][..N + 1];
        row[0] = Arc::as_ptr(pencil.topology()) as usize;
        row[1..].copy_from_slice(pencil.global_shape());
        let row = &mut layouts[index * (M + N)..][..M + N];
        for (word, axis) in row[..M].iter_mut().zip(pencil.decomposition()) {
            *word = axis.index();
        }
        row[M..].copy_from_slice(pencil.permutation().logical_to_memory());
        local_lens[index] = pencil.local_len();
    }
    array_control_kernel::registry_storage_len(
        shared,
        N + 1,
        layouts,
        M + N,
        local_lens,
        active,
        extra_shape.element_count(),
    )
    .map_err(many_error)
}
