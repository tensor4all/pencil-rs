use std::sync::Arc;

use crate::{
    ArrayError, ExtraShape, LocalGrid, LocalGridError, Pencil, PencilArrayView, PencilArrayViewMut,
    checked::{allocate_array_with, check_storage_len, pencil_storage_len},
    view::LocalArrayLayout,
};

#[derive(Debug)]
/// An owning local buffer associated with one immutable [`Pencil`] layout.
pub struct PencilArray<T, const N: usize, const M: usize> {
    pencil: Arc<Pencil<N, M>>,
    extra_shape: ExtraShape,
    storage: Vec<T>,
}

impl<T, const N: usize, const M: usize> PencilArray<T, N, M> {
    /// Takes ownership of `storage` after validating its exact required length.
    pub fn from_vec(
        pencil: Arc<Pencil<N, M>>,
        extra_shape: ExtraShape,
        storage: Vec<T>,
    ) -> Result<Self, ArrayError> {
        check_storage_len(pencil_storage_len(&pencil, &extra_shape)?, storage.len())?;
        Ok(Self {
            pencil,
            extra_shape,
            storage,
        })
    }

    /// Allocates the local buffer and fills every element with a clone of `value`.
    pub fn from_elem(
        pencil: Arc<Pencil<N, M>>,
        extra_shape: ExtraShape,
        value: T,
    ) -> Result<Self, ArrayError>
    where
        T: Clone,
    {
        Self::from_fn(pencil, extra_shape, || value.clone())
    }

    /// Allocates the local buffer and initializes its elements in column-major physical order.
    pub fn from_fn(
        pencil: Arc<Pencil<N, M>>,
        extra_shape: ExtraShape,
        f: impl FnMut() -> T,
    ) -> Result<Self, ArrayError> {
        let storage = allocate_array_with(pencil_storage_len(&pencil, &extra_shape)?, f)?;
        Ok(Self {
            pencil,
            extra_shape,
            storage,
        })
    }

    /// Returns the complete local column-major buffer.
    pub fn as_slice(&self) -> &[T] {
        LocalArrayLayout::as_slice(self)
    }

    /// Returns the array's shared pencil layout.
    pub fn pencil(&self) -> &Arc<Pencil<N, M>> {
        &self.pencil
    }

    crate::view::impl_layout_shared!();
    crate::view::impl_layout_mut_shared!();

    /// Borrows the array as a read-only view tied to this owner.
    pub fn view(&self) -> PencilArrayView<'_, T, N, M> {
        PencilArrayView::new(&self.pencil, &self.extra_shape, &self.storage)
            .expect("PencilArray storage length was validated at construction")
    }

    /// Borrows the array as an exclusive view tied to this owner.
    pub fn view_mut(&mut self) -> PencilArrayViewMut<'_, T, N, M> {
        PencilArrayViewMut::new(&self.pencil, &self.extra_shape, &mut self.storage)
            .expect("PencilArray storage length was validated at construction")
    }
}

impl<T, const N: usize, const M: usize> LocalArrayLayout<T, N, M> for PencilArray<T, N, M> {
    fn pencil(&self) -> &Pencil<N, M> {
        &self.pencil
    }

    fn extra_shape(&self) -> &ExtraShape {
        &self.extra_shape
    }

    fn as_slice(&self) -> &[T] {
        &self.storage
    }
}
