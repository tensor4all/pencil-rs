use crate::{
    ArrayError, ExtraShape, GeometryError, LocalGrid, LocalGridError, Pencil,
    checked::{check_storage_len, pencil_storage_len},
    geometry::column_major_offset,
};

pub(crate) trait LocalArrayLayout<T, const N: usize, const M: usize> {
    fn pencil(&self) -> &Pencil<N, M>;
    fn extra_shape(&self) -> &ExtraShape;
    fn as_slice(&self) -> &[T];

    fn local_spatial_shape(&self) -> [usize; N] {
        self.pencil().local_shape_logical()
    }

    fn local_spatial_memory_shape(&self) -> [usize; N] {
        self.pencil().local_shape_memory()
    }

    fn logical_shape(&self) -> Vec<usize> {
        [
            &self.local_spatial_shape()[..],
            self.extra_shape().dimensions(),
        ]
        .concat()
    }

    fn memory_shape(&self) -> Vec<usize> {
        [
            &self.local_spatial_memory_shape()[..],
            self.extra_shape().dimensions(),
        ]
        .concat()
    }

    fn local_offset(
        &self,
        extra_indices: &[usize],
        spatial_indices: [usize; N],
    ) -> Result<usize, ArrayError> {
        let extra_rank = self.extra_shape().dimensions().len();
        if extra_indices.len() != extra_rank {
            return Err(ArrayError::ExtraIndexRankMismatch {
                required: extra_rank,
                actual: extra_indices.len(),
            });
        }

        let extra_offset = column_major_offset(self.extra_shape().dimensions(), extra_indices)?;
        let memory_shape = self.pencil().local_shape_memory();
        let memory_indices = self.pencil().permutation().permute(spatial_indices);
        let spatial_offset = column_major_offset(&memory_shape, &memory_indices)?;
        extra_offset
            .checked_mul(self.pencil().local_len())
            .and_then(|base| base.checked_add(spatial_offset))
            .ok_or_else(|| GeometryError::SizeOverflow.into())
    }

    fn global_offset(
        &self,
        extra_indices: &[usize],
        global_spatial_indices: [usize; N],
    ) -> Option<usize> {
        let mut local_spatial_indices = [0; N];
        for axis in 0..N {
            let range = &self.pencil().local_ranges()[axis];
            if !range.contains(&global_spatial_indices[axis]) {
                return None;
            }
            local_spatial_indices[axis] = global_spatial_indices[axis] - range.start;
        }
        self.local_offset(extra_indices, local_spatial_indices).ok()
    }

    fn get_local(&self, extra_indices: &[usize], spatial_indices: [usize; N]) -> Option<&T> {
        let offset = self.local_offset(extra_indices, spatial_indices).ok()?;
        self.as_slice().get(offset)
    }

    fn get_global(
        &self,
        extra_indices: &[usize],
        global_spatial_indices: [usize; N],
    ) -> Option<&T> {
        let offset = self.global_offset(extra_indices, global_spatial_indices)?;
        self.as_slice().get(offset)
    }
}

macro_rules! impl_layout_shared {
    () => {
        /// Returns the undistributed extra dimensions following the spatial dimensions.
        pub fn extra_shape(&self) -> &ExtraShape {
            $crate::view::LocalArrayLayout::extra_shape(self)
        }

        /// Returns the local spatial shape in logical-axis order.
        pub fn local_spatial_shape(&self) -> [usize; N] {
            $crate::view::LocalArrayLayout::local_spatial_shape(self)
        }

        /// Returns the local spatial shape in memory-axis order.
        pub fn local_spatial_memory_shape(&self) -> [usize; N] {
            $crate::view::LocalArrayLayout::local_spatial_memory_shape(self)
        }

        /// Returns `[spatial..., extra...]` in logical-axis order.
        pub fn logical_shape(&self) -> Vec<usize> {
            $crate::view::LocalArrayLayout::logical_shape(self)
        }

        /// Returns `[permuted spatial..., extra...]` in column-major memory order.
        pub fn memory_shape(&self) -> Vec<usize> {
            $crate::view::LocalArrayLayout::memory_shape(self)
        }

        /// Returns the number of elements in the local buffer.
        pub fn len(&self) -> usize {
            self.storage.len()
        }

        /// Returns whether the local buffer has no elements.
        pub fn is_empty(&self) -> bool {
            self.storage.is_empty()
        }

        /// Returns a shared reference at local logical indices, or `None` if invalid.
        pub fn get_local(
            &self,
            extra_indices: &[usize],
            spatial_indices: [usize; N],
        ) -> Option<&T> {
            $crate::view::LocalArrayLayout::get_local(self, extra_indices, spatial_indices)
        }

        /// Returns a local-only shared reference at global spatial indices (`None` if off-rank or out of bounds).
        pub fn get_global(
            &self,
            extra_indices: &[usize],
            global_spatial_indices: [usize; N],
        ) -> Option<&T> {
            $crate::view::LocalArrayLayout::get_global(self, extra_indices, global_spatial_indices)
        }

        /// Borrows caller-provided global coordinate axes for this local grid.
        pub fn local_grid<'c, C>(
            &self,
            coordinates: [&'c [C]; N],
        ) -> Result<LocalGrid<'c, C, N>, LocalGridError> {
            $crate::view::LocalArrayLayout::pencil(self).local_grid(coordinates)
        }
    };
}
pub(crate) use impl_layout_shared;

macro_rules! impl_layout_mut_shared {
    () => {
        /// Returns an exclusive borrow of the local column-major buffer.
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            &mut self.storage[..]
        }

        /// Returns a mutable reference at local logical indices, or `None` if invalid.
        pub fn get_local_mut(
            &mut self,
            extra_indices: &[usize],
            spatial_indices: [usize; N],
        ) -> Option<&mut T> {
            let offset =
                $crate::view::LocalArrayLayout::local_offset(self, extra_indices, spatial_indices)
                    .ok()?;
            self.storage.get_mut(offset)
        }

        /// Returns a local-only mutable reference at global spatial indices (`None` if off-rank or out of bounds).
        pub fn get_global_mut(
            &mut self,
            extra_indices: &[usize],
            global_spatial_indices: [usize; N],
        ) -> Option<&mut T> {
            let offset = $crate::view::LocalArrayLayout::global_offset(
                self,
                extra_indices,
                global_spatial_indices,
            )?;
            self.storage.get_mut(offset)
        }
    };
}
pub(crate) use impl_layout_mut_shared;

macro_rules! impl_view_shared {
    ($view:ident) => {
        impl<'a, T, const N: usize, const M: usize> $view<'a, T, N, M> {
            /// Returns the view's pencil layout.
            pub fn pencil(&self) -> &Pencil<N, M> {
                LocalArrayLayout::pencil(self)
            }

            /// Returns a shared borrow of the column-major buffer.
            pub fn as_slice(&self) -> &[T] {
                LocalArrayLayout::as_slice(self)
            }

            impl_layout_shared!();
        }

        impl<T, const N: usize, const M: usize> LocalArrayLayout<T, N, M> for $view<'_, T, N, M> {
            fn pencil(&self) -> &Pencil<N, M> {
                self.pencil
            }

            fn extra_shape(&self) -> &ExtraShape {
                self.extra_shape
            }

            fn as_slice(&self) -> &[T] {
                self.storage
            }
        }
    };
}

#[derive(Debug)]
/// A read-only local array view borrowing its layout metadata and storage.
pub struct PencilArrayView<'a, T, const N: usize, const M: usize> {
    pencil: &'a Pencil<N, M>,
    extra_shape: &'a ExtraShape,
    pub(crate) storage: &'a [T],
}

impl<'a, T, const N: usize, const M: usize> PencilArrayView<'a, T, N, M> {
    /// Locally borrows compact column-major storage `[permuted spatial..., extra...]`
    /// without copying or allocating (`storage.len()` must equal
    /// `extra_shape.element_count() * pencil.local_len()`; returns
    /// [`ArrayError::Geometry`] on `usize` size overflow or
    /// [`ArrayError::StorageLengthMismatch`] on a wrong length).
    pub fn from_slice(
        pencil: &'a Pencil<N, M>,
        extra_shape: &'a ExtraShape,
        storage: &'a [T],
    ) -> Result<Self, ArrayError> {
        Self::new(pencil, extra_shape, storage)
    }

    pub(crate) fn new(
        pencil: &'a Pencil<N, M>,
        extra_shape: &'a ExtraShape,
        storage: &'a [T],
    ) -> Result<Self, ArrayError> {
        check_storage_len(pencil_storage_len(pencil, extra_shape)?, storage.len())?;
        Ok(Self {
            pencil,
            extra_shape,
            storage,
        })
    }
}

impl_view_shared!(PencilArrayView);

#[derive(Debug)]
/// An exclusive local array view borrowing its layout metadata and storage.
pub struct PencilArrayViewMut<'a, T, const N: usize, const M: usize> {
    pencil: &'a Pencil<N, M>,
    extra_shape: &'a ExtraShape,
    storage: &'a mut [T],
}

impl<'a, T, const N: usize, const M: usize> PencilArrayViewMut<'a, T, N, M> {
    /// Exclusively borrows compact column-major storage `[permuted spatial..., extra...]`
    /// locally without copying or allocating (`storage.len()` must equal
    /// `extra_shape.element_count() * pencil.local_len()`; returns
    /// [`ArrayError::Geometry`] on `usize` size overflow or
    /// [`ArrayError::StorageLengthMismatch`] on a wrong length).
    pub fn from_slice_mut(
        pencil: &'a Pencil<N, M>,
        extra_shape: &'a ExtraShape,
        storage: &'a mut [T],
    ) -> Result<Self, ArrayError> {
        Self::new(pencil, extra_shape, storage)
    }

    pub(crate) fn new(
        pencil: &'a Pencil<N, M>,
        extra_shape: &'a ExtraShape,
        storage: &'a mut [T],
    ) -> Result<Self, ArrayError> {
        check_storage_len(pencil_storage_len(pencil, extra_shape)?, storage.len())?;
        Ok(Self {
            pencil,
            extra_shape,
            storage,
        })
    }

    /// Reborrows this view immutably, wrapping the existing fields.
    pub(crate) fn as_view(&self) -> PencilArrayView<'_, T, N, M> {
        PencilArrayView {
            pencil: self.pencil,
            extra_shape: self.extra_shape,
            storage: &*self.storage,
        }
    }

    impl_layout_mut_shared!();
}

impl_view_shared!(PencilArrayViewMut);

#[cfg(test)]
#[path = "tests/view.rs"]
mod tests;
