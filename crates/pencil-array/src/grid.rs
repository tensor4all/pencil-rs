use std::{iter::FusedIterator, ops::Range};

use crate::{LocalGridError, Pencil, checked::checked_product, layout_kernel};

/// Borrowed global coordinate axes for one pencil's local spatial domain.
///
/// `LocalGrid` borrows the supplied coordinate slices, not the [`Pencil`] or
/// any MPI resource. Each supplied slice must describe one complete global
/// spatial axis. The stored axis slices are restricted to this rank's local
/// ranges and remain in logical-axis order.
///
/// The grid contains spatial coordinates only. Extra array dimensions are not
/// transformed; repeat the grid for each extra batch when pairing it with an
/// array's [`crate::PencilArray::as_slice`] storage.
///
/// Ranks that do not own a coordinate in a decomposed range, including ranks
/// with an empty local range, produce no grid points. Global indices owned by
/// another rank are not represented by this grid.
#[derive(Clone, Debug)]
pub struct LocalGrid<'a, C, const N: usize> {
    axes: [&'a [C]; N],
    logical_shape: [usize; N],
    memory_shape: [usize; N],
    logical_to_memory: [usize; N],
    len: usize,
}

impl<'a, C, const N: usize> LocalGrid<'a, C, N> {
    pub(crate) fn from_pencil<const M: usize>(
        pencil: &Pencil<N, M>,
        coordinates: [&'a [C]; N],
    ) -> Result<Self, LocalGridError> {
        let expected = pencil.global_shape();
        let actual = coordinates.map(<[C]>::len);
        match layout_kernel::first_length_mismatch(expected, &actual) {
            Ok(None) => {}
            Ok(Some(axis)) => {
                return Err(LocalGridError::AxisLengthMismatch {
                    axis,
                    expected: expected[axis],
                    actual: actual[axis],
                });
            }
            Err(_) => unreachable!("expected and actual both have N axes"),
        }

        let logical_shape = pencil.local_shape_logical();
        let memory_shape = pencil.local_shape_memory();
        // `LocalGridIter` relies on `remaining` starting at the product of `memory_shape`.
        let len = checked_product(&memory_shape).expect("the pencil's local length fits usize");

        let axes = std::array::from_fn(|axis| {
            let range: Range<usize> = pencil.local_ranges()[axis].clone();
            coordinates[axis]
                .get(range)
                .expect("validated global coordinate axes cover the pencil ranges")
        });
        let logical_to_memory = *pencil.permutation().logical_to_memory();

        Ok(Self {
            axes,
            logical_shape,
            memory_shape,
            logical_to_memory,
            len,
        })
    }

    /// Returns the local global-coordinate slice for a logical spatial axis.
    ///
    /// An invalid axis returns `None`. The returned slice is borrowed from the
    /// coordinate slice supplied to [`Pencil::local_grid`].
    pub fn axis(&self, axis: usize) -> Option<&'a [C]> {
        self.axes.get(axis).copied()
    }

    /// Returns the global-coordinate tuple at logical local indices.
    ///
    /// The indices use logical spatial-axis order and are zero-based within
    /// this rank's local ranges. Invalid indices return `None`.
    pub fn get_local(&self, local_indices: [usize; N]) -> Option<[&'a C; N]> {
        if local_indices
            .iter()
            .enumerate()
            .any(|(axis, &index)| index >= self.logical_shape[axis])
        {
            return None;
        }

        Some(std::array::from_fn(|axis| {
            &self.axes[axis][local_indices[axis]]
        }))
    }

    /// Iterates local global-coordinate tuples in physical spatial memory order.
    ///
    /// The tuple itself remains in logical-axis order. The order matches the
    /// spatial block of the array's column-major [`crate::PencilArray::as_slice`]
    /// buffer, so one grid iteration can be paired with one extra batch of
    /// spatial values. The iterator performs no allocation and requires no MPI
    /// operation.
    pub fn iter(&self) -> LocalGridIter<'a, C, N> {
        LocalGridIter {
            axes: self.axes,
            memory_shape: self.memory_shape,
            logical_to_memory: self.logical_to_memory,
            memory_indices: [0; N],
            remaining: self.len,
        }
    }
}

/// The allocation-free iterator returned by [`LocalGrid::iter`].
#[derive(Debug)]
pub struct LocalGridIter<'a, C, const N: usize> {
    axes: [&'a [C]; N],
    memory_shape: [usize; N],
    logical_to_memory: [usize; N],
    memory_indices: [usize; N],
    remaining: usize,
}

impl<'a, C, const N: usize> Iterator for LocalGridIter<'a, C, N> {
    type Item = [&'a C; N];

    // Without the hint LLVM can outline `next` once the kernel step is inlined, a call per item.
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (left, advance) = layout_kernel::grid_step(self.remaining)?;
        let item = std::array::from_fn(|logical_axis| {
            &self.axes[logical_axis][self.memory_indices[self.logical_to_memory[logical_axis]]]
        });
        self.remaining = left;
        if advance {
            self.advance_memory_indices();
        }
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<C, const N: usize> ExactSizeIterator for LocalGridIter<'_, C, N> {
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<C, const N: usize> FusedIterator for LocalGridIter<'_, C, N> {}

impl<'a, C, const N: usize> LocalGridIter<'a, C, N> {
    fn advance_memory_indices(&mut self) {
        let Ok(wrapped) =
            layout_kernel::advance_memory_indices(&self.memory_shape, &mut self.memory_indices)
        else {
            unreachable!("a non-empty grid keeps every memory index inside a positive extent")
        };
        if wrapped {
            debug_assert_eq!(self.remaining, 0);
        }
    }
}

impl<'coords, C, const N: usize> IntoIterator for &LocalGrid<'coords, C, N> {
    type Item = [&'coords C; N];
    type IntoIter = LocalGridIter<'coords, C, N>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
