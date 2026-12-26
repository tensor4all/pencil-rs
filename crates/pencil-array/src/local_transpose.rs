use std::sync::Arc;

use thiserror::Error;

use crate::{
    ArrayError, ManyPencilArray, Pencil, PencilArrayView, PencilArrayViewMut,
    checked::{check_storage_len, local_storage_len},
    transpose::{Strided2d, TransposeWorkspace, copy_2d_oblivious_clone},
};

#[derive(Debug, Error)]
/// Errors returned by a local transpose operation.
pub enum LocalTransposeError {
    /// The source and destination pencils do not share one distribution.
    #[error("source and destination distributions are incompatible")]
    IncompatibleDistribution,

    /// The supplied source view does not match the plan's source layout.
    #[error("source view or active layout does not match the plan")]
    SourceLayoutMismatch,

    /// The supplied destination view does not match the plan's destination layout.
    #[error("destination view or registered layout does not match the plan")]
    DestinationLayoutMismatch,

    /// The source and destination have different extra dimensions.
    #[error("source and destination extra shapes differ")]
    ExtraShapeMismatch,

    /// The supplied scratch storage is too small for an in-place operation.
    #[error("scratch storage length or capacity {actual} is less than required {required}")]
    ScratchTooSmall {
        /// The number of elements required by the operation.
        required: usize,
        /// The old `Vec` API reports capacity; the workspace adapter reports
        /// initialized length.
        actual: usize,
    },

    /// An array layout or checked-arithmetic validation failed.
    #[error(transparent)]
    Array(#[from] ArrayError),
}

/// Precomputed, allocation-free axis-fused plan for permuting one local spatial block.
#[derive(Clone, Copy, Debug)]
struct FusedPlan<const N: usize> {
    local_len: usize,
    rank: usize,
    extents: [usize; N],
    src_strides: [usize; N],
    dst_strides: [usize; N],
    src_unit_axis: Option<usize>,
}

impl<const N: usize> FusedPlan<N> {
    fn new<const M: usize>(source: &Pencil<N, M>, destination: &Pencil<N, M>) -> Self {
        let src_perm = source.permutation().axes().map(crate::SpatialAxis::index);
        let dst_perm = destination
            .permutation()
            .axes()
            .map(crate::SpatialAxis::index);
        Self::from_parts(
            source.local_len(),
            source.local_shape_logical(),
            source.local_shape_memory(),
            src_perm,
            destination.local_shape_memory(),
            dst_perm,
        )
    }

    fn from_parts(
        local_len: usize,
        logical_shape: [usize; N],
        src_mem_shape: [usize; N],
        src_perm: [usize; N],
        dst_mem_shape: [usize; N],
        dst_perm: [usize; N],
    ) -> Self {
        let mut src_logical_strides = [0usize; N];
        let mut dst_logical_strides = [0usize; N];
        let mut extents = [1usize; N];
        let mut src_strides = [0usize; N];
        let mut dst_strides = [0usize; N];
        let Ok(summary) = crate::transpose_kernel::build_fused_transpose_plan(
            local_len,
            &logical_shape,
            &src_mem_shape,
            &src_perm,
            &dst_mem_shape,
            &dst_perm,
            &mut src_logical_strides,
            &mut dst_logical_strides,
            &mut extents,
            &mut src_strides,
            &mut dst_strides,
        ) else {
            unreachable!("validated pencil layouts produce a representable fused transpose plan");
        };
        Self {
            local_len,
            rank: summary.rank,
            extents,
            src_strides,
            dst_strides,
            src_unit_axis: summary.src_unit_axis,
        }
    }

    fn copy<T: Clone>(&self, src: &[T], dst: &mut [T], required: usize) {
        if required == 0 || self.local_len == 0 {
            return;
        }
        let src = &src[..required];
        let dst = &mut dst[..required];
        if self.rank <= 1 {
            dst.clone_from_slice(src);
            return;
        }
        for (s_blk, d_blk) in src
            .chunks_exact(self.local_len)
            .zip(dst.chunks_exact_mut(self.local_len))
        {
            self.copy_single(s_blk, d_blk);
        }
    }

    fn copy_single<T: Clone>(&self, src: &[T], dst: &mut [T]) {
        if self.rank == 2 && self.dst_strides[0] == 1 && self.src_strides[1] == 1 {
            let desc = Strided2d {
                src_base: 0,
                dst_base: 0,
                src_col_stride: self.src_strides[0],
                dst_row_stride: self.extents[0],
            };
            copy_2d_oblivious_clone(src, dst, desc, 0..self.extents[1], 0..self.extents[0]);
        } else if self.dst_strides[0] == 1 && self.src_strides[0] == 1 {
            self.copy_leading_contiguous(src, dst, self.extents[0]);
        } else {
            let Some(src_unit) = self.src_unit_axis else {
                unreachable!("every non-empty dense permutation has a unit-stride source axis");
            };
            self.copy_tiled_general(src, dst, src_unit);
        }
    }

    fn copy_with_exec<T: Clone + Send + Sync>(
        &self,
        src: &[T],
        dst: &mut [T],
        required: usize,
        exec: threadteam::Exec<'_>,
    ) {
        if required == 0 || self.rank <= 1 || exec.is_serial() {
            return self.copy(src, dst, required);
        }
        let dst = &mut dst[..required];
        if required > self.local_len {
            crate::transpose::for_each_slab(
                exec,
                dst,
                self.local_len,
                |first_extra, destination| {
                    let source_start = first_extra * self.local_len;
                    self.copy(&src[source_start..], destination, destination.len());
                },
            );
            return;
        }

        let outer = self.rank - 1;
        let slab_len = self.dst_strides[outer];
        crate::transpose::for_each_slab(exec, dst, slab_len, |first_slab, destination| {
            let source_start = first_slab * self.src_strides[outer];
            let mut slab_plan = *self;
            slab_plan.extents[outer] = destination.len() / slab_len;
            slab_plan.copy_single(&src[source_start..], destination);
        });
    }

    #[inline]
    fn advance_odometer(
        &self,
        counter: &mut [usize; N],
        s_off: &mut usize,
        d_off: &mut usize,
        skip: Option<usize>,
    ) -> bool {
        for axis in 1..self.rank {
            if skip == Some(axis) {
                continue;
            }
            if counter[axis] + 1 < self.extents[axis] {
                counter[axis] += 1;
                *s_off += self.src_strides[axis];
                *d_off += self.dst_strides[axis];
                return true;
            }
            *s_off -= counter[axis] * self.src_strides[axis];
            *d_off -= counter[axis] * self.dst_strides[axis];
            counter[axis] = 0;
        }
        false
    }

    fn copy_leading_contiguous<T: Clone>(&self, src: &[T], dst: &mut [T], run: usize) {
        let mut counter = [0usize; N];
        let mut s_off = 0usize;
        let mut d_off = 0usize;
        loop {
            dst[d_off..d_off + run].clone_from_slice(&src[s_off..s_off + run]);
            if !self.advance_odometer(&mut counter, &mut s_off, &mut d_off, None) {
                break;
            }
        }
    }

    fn copy_tiled_general<T: Clone>(&self, src: &[T], dst: &mut [T], src_unit: usize) {
        let (cols, s_col_stride) = (self.extents[0], self.src_strides[0]);
        let (rows, d_row_stride) = (self.extents[src_unit], self.dst_strides[src_unit]);
        let (mut counter, mut s_base, mut d_base) = ([0usize; N], 0usize, 0usize);
        loop {
            let desc = Strided2d {
                src_base: s_base,
                dst_base: d_base,
                src_col_stride: s_col_stride,
                dst_row_stride: d_row_stride,
            };
            copy_2d_oblivious_clone(src, dst, desc, 0..rows, 0..cols);
            if !self.advance_odometer(&mut counter, &mut s_base, &mut d_base, Some(src_unit)) {
                break;
            }
        }
    }
}

#[derive(Debug)]
/// A process-local permutation between two compatible pencil layouts.
pub struct LocalTransposePlan<const N: usize, const M: usize> {
    source: Arc<Pencil<N, M>>,
    destination: Arc<Pencil<N, M>>,
    plan: FusedPlan<N>,
}

impl<const N: usize, const M: usize> LocalTransposePlan<N, M> {
    /// Creates a process-local plan for two layouts sharing topology, global
    /// shape, and ordered decomposition (permutations may differ).
    pub fn new(
        source: Arc<Pencil<N, M>>,
        destination: Arc<Pencil<N, M>>,
    ) -> Result<Self, LocalTransposeError> {
        if !source.same_distribution(destination.as_ref()) {
            return Err(LocalTransposeError::IncompatibleDistribution);
        }

        let plan = FusedPlan::new(source.as_ref(), destination.as_ref());
        Ok(Self {
            source,
            destination,
            plan,
        })
    }

    /// Copies logical values from `source` into destination memory order (process-local).
    ///
    /// Requires matching plan layouts and equal [`crate::ExtraShape`]s.
    /// Ordinary validation completes before writing `destination`; a
    /// `T::clone`/`clone_from` panic preserves `source` and may partially write `destination`.
    pub fn execute_views<T: Clone>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        destination: PencilArrayViewMut<'_, T, N, M>,
    ) -> Result<(), LocalTransposeError> {
        self.execute_views_impl(source, destination, FusedPlan::copy)
    }

    /// Like [`Self::execute_views`], with caller-provided workers for large permutations.
    /// Element cloning may run on workers and must not call MPI.
    ///
    /// # Examples
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{AxisPermutation, ExtraShape, LocalTransposePlan, MpiTopology,
    ///     Pencil, PencilArray, threadteam::Exec};
    /// let mpi = mpi::initialize().unwrap();
    /// let world = mpi.world();
    /// let n = world.size() as usize;
    /// let topology = MpiTopology::new(&world, [n]).unwrap();
    /// let src = Pencil::new_default(topology, [2, 3 * n]).unwrap();
    /// let dst = src.with_permutation(AxisPermutation::new([1, 0]).unwrap()).unwrap();
    /// let plan = LocalTransposePlan::new(src.clone(), dst.clone()).unwrap();
    /// let x = PencilArray::from_vec(src, ExtraShape::scalar(), vec![0, 1, 2, 3, 4, 5]).unwrap();
    /// let mut y = PencilArray::from_elem(dst, ExtraShape::scalar(), 0).unwrap();
    /// plan.execute_views_with_exec(x.view(), y.view_mut(), Exec::serial()).unwrap();
    /// assert_eq!(y.as_slice(), &[0, 2, 4, 1, 3, 5]);
    /// ```
    ///
    /// # Errors
    /// Returns the same layout and storage errors as [`Self::execute_views`].
    pub fn execute_views_with_exec<T: Clone + Send + Sync>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        destination: PencilArrayViewMut<'_, T, N, M>,
        exec: crate::threadteam::Exec<'_>,
    ) -> Result<(), LocalTransposeError> {
        self.execute_views_impl(source, destination, |plan, src, dst, required| {
            plan.copy_with_exec(src, dst, required, exec);
        })
    }

    fn execute_views_impl<T: Clone>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        mut destination: PencilArrayViewMut<'_, T, N, M>,
        copy: impl FnOnce(&FusedPlan<N>, &[T], &mut [T], usize),
    ) -> Result<(), LocalTransposeError> {
        if !source.pencil().same_layout(self.source.as_ref()) {
            return Err(LocalTransposeError::SourceLayoutMismatch);
        }
        if !destination.pencil().same_layout(self.destination.as_ref()) {
            return Err(LocalTransposeError::DestinationLayoutMismatch);
        }
        if source.extra_shape() != destination.extra_shape() {
            return Err(LocalTransposeError::ExtraShapeMismatch);
        }

        let required = self.required_len(source.extra_shape().element_count())?;
        check_storage_len(required, source.len())?;
        check_storage_len(required, destination.len())?;

        copy(
            &self.plan,
            source.as_slice(),
            destination.as_mut_slice(),
            required,
        );

        Ok(())
    }

    /// Permutes the active layout in place using `scratch` (process-local).
    ///
    /// `array`'s active layout must match source and register destination;
    /// `scratch.capacity()` must be at least `source.local_len() * extra_count`
    /// (reused without reallocating, cleared, and filled with source order).
    /// Ordinary validation errors preserve `array` and `scratch`. Panics during
    /// `scratch.clear()` or staging preserve `array` (leaving `scratch` partial);
    /// panics after write entry leave `array` poisoned (recover via `overwrite_with`).
    pub fn execute_in_place<T: Clone>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        scratch: &mut Vec<T>,
    ) -> Result<(), LocalTransposeError> {
        let (destination_index, required) = self.validate_in_place(array)?;
        require_scratch(required, scratch.capacity())?;

        {
            let source = array.active_view()?;
            check_storage_len(required, source.len())?;
            scratch.clear();
            scratch.extend_from_slice(source.as_slice());
        }

        self.write_staged_in_place(
            array,
            destination_index,
            required,
            &scratch[..required],
            FusedPlan::copy,
        )
    }

    /// Like [`Self::execute_in_place_with_transpose_workspace`], joining workers before commit.
    /// Element cloning may run on workers and must not call MPI.
    ///
    /// # Errors
    /// Returns the same layout and scratch errors as [`Self::execute_in_place_with_transpose_workspace`].
    pub fn execute_in_place_with_exec<T: Clone + Send + Sync>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        exec: crate::threadteam::Exec<'_>,
    ) -> Result<(), LocalTransposeError> {
        self.execute_in_place_with_workspace_impl(array, workspace, |plan, src, dst, required| {
            plan.copy_with_exec(src, dst, required, exec);
        })
    }

    /// Process-local in-place adapter using `workspace.send_len()` (never
    /// alters send vector length, capacity, or tail; validation/panic boundaries
    /// match [`Self::execute_in_place`]).
    pub fn execute_in_place_with_transpose_workspace<T: Clone>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
    ) -> Result<(), LocalTransposeError> {
        self.execute_in_place_with_workspace_impl(array, workspace, FusedPlan::copy)
    }

    fn execute_in_place_with_workspace_impl<T: Clone>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        copy: impl FnOnce(&FusedPlan<N>, &[T], &mut [T], usize),
    ) -> Result<(), LocalTransposeError> {
        let (destination_index, required) = self.validate_in_place(array)?;
        require_scratch(required, workspace.send_buffer.len())?;

        {
            let source = array.active_view()?;
            check_storage_len(required, source.len())?;
            workspace.send_buffer[..required].clone_from_slice(source.as_slice());
        }

        self.write_staged_in_place(
            array,
            destination_index,
            required,
            &workspace.send_buffer[..required],
            copy,
        )
    }

    /// Poisons `array`, copies `staged[..required]` in destination order, and commits.
    fn write_staged_in_place<T: Clone>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        destination_index: usize,
        required: usize,
        staged: &[T],
        copy: impl FnOnce(&FusedPlan<N>, &[T], &mut [T], usize),
    ) -> Result<(), LocalTransposeError> {
        let mut guard = array.begin_in_place_write()?;
        let storage = guard.storage_mut();
        copy(&self.plan, staged, storage, required);
        guard.commit(destination_index)?;
        Ok(())
    }

    fn validate_in_place<T>(
        &self,
        array: &ManyPencilArray<T, N, M>,
    ) -> Result<(usize, usize), LocalTransposeError> {
        let source_index = array.active_index()?;
        if !array.pencils()[source_index].same_layout(self.source.as_ref()) {
            return Err(LocalTransposeError::SourceLayoutMismatch);
        }
        let destination_index = array
            .find_layout(self.destination.as_ref())
            .ok_or(LocalTransposeError::DestinationLayoutMismatch)?;
        let required = self.required_len(array.extra_shape().element_count())?;
        Ok((destination_index, required))
    }

    fn required_len(&self, extra_count: usize) -> Result<usize, LocalTransposeError> {
        Ok(local_storage_len(self.source.local_len(), extra_count).map_err(ArrayError::from)?)
    }
}

fn require_scratch(required: usize, actual: usize) -> Result<(), LocalTransposeError> {
    if actual < required {
        return Err(LocalTransposeError::ScratchTooSmall { required, actual });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transpose_kernel;

    fn assert_matches_kernel<const N: usize>(
        logical_shape: [usize; N],
        src_perm: [usize; N],
        dst_perm: [usize; N],
        extra_count: usize,
    ) {
        let local_len: usize = logical_shape.iter().product();
        let required = local_len * extra_count;
        let src: Vec<usize> = (0..required).map(|i| i * 3 + 7).collect();
        let mut expected = vec![usize::MAX; required];
        let src_mem_shape: [usize; N] = std::array::from_fn(|p| logical_shape[src_perm[p]]);
        let dst_mem_shape: [usize; N] = std::array::from_fn(|p| logical_shape[dst_perm[p]]);
        let mut scratch = [0usize; N];
        for linear in 0..required {
            let Ok((s_off, d_off)) = transpose_kernel::local_transpose_offsets(
                linear,
                local_len,
                &logical_shape,
                &src_perm,
                &dst_perm,
                &src_mem_shape,
                &dst_mem_shape,
                &mut scratch,
            ) else {
                panic!("valid kernel offsets");
            };
            expected[d_off] = src[s_off];
        }

        let plan = FusedPlan::from_parts(
            local_len,
            logical_shape,
            src_mem_shape,
            src_perm,
            dst_mem_shape,
            dst_perm,
        );
        let mut actual = vec![usize::MAX; required];
        plan.copy(&src, &mut actual, required);
        assert_eq!(
            actual, expected,
            "mismatch for shape={logical_shape:?} src_perm={src_perm:?} dst_perm={dst_perm:?} extra={extra_count}"
        );
    }

    #[test]
    fn fused_plan_matches_kernel_across_3d_permutations_and_shapes() {
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for shape in [[5, 7, 3], [33, 35, 3], [1, 5, 1], [5, 1, 7], [0, 4, 3]] {
            for &src_perm in &perms {
                for &dst_perm in &perms {
                    for extra in [0, 1, 3] {
                        assert_matches_kernel(shape, src_perm, dst_perm, extra);
                    }
                }
            }
        }
    }

    #[test]
    fn fused_plan_matches_kernel_across_4d_permutations() {
        for (src_perm, dst_perm) in [
            ([0, 1, 2, 3], [2, 0, 3, 1]),
            ([0, 1, 2, 3], [0, 3, 1, 2]),
            ([1, 3, 0, 2], [3, 2, 1, 0]),
            ([0, 1, 2, 3], [0, 1, 2, 3]),
        ] {
            for extra in [0, 1, 2] {
                assert_matches_kernel([3, 4, 5, 2], src_perm, dst_perm, extra);
            }
        }
    }

    #[test]
    fn fused_plan_matches_kernel_across_degenerate_and_low_rank_shapes() {
        for extra in [0, 1, 3] {
            assert_matches_kernel([], [], [], extra);
            for shape in [[0], [1], [7], [35]] {
                assert_matches_kernel(shape, [0], [0], extra);
            }
            assert_matches_kernel([1, 1, 1], [0, 1, 2], [2, 0, 1], extra);
            assert_matches_kernel([1, 1, 1, 1], [3, 1, 0, 2], [1, 2, 3, 0], extra);
        }

        // Large non-zero extent paired with a zero extent has local_len == 0 and
        // must build cleanly without overflow or touching storage.
        let giant_zero_shape = [usize::MAX / 2, 0, 17];
        let src_perm = [0, 1, 2];
        let dst_perm = [2, 0, 1];
        let src_mem = std::array::from_fn(|p| giant_zero_shape[src_perm[p]]);
        let dst_mem = std::array::from_fn(|p| giant_zero_shape[dst_perm[p]]);
        let plan = FusedPlan::from_parts(0, giant_zero_shape, src_mem, src_perm, dst_mem, dst_perm);
        assert_eq!(plan.rank, 0);
        assert_eq!(plan.src_unit_axis, None);
        let mut dst: [usize; 0] = [];
        plan.copy(&[], &mut dst, 0);
    }
}
