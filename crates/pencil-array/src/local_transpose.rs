use std::sync::Arc;

use thiserror::Error;

use crate::{
    ArrayError, ManyPencilArray, Pencil, PencilArrayView, PencilArrayViewMut,
    checked::{check_storage_len, local_storage_len},
    transpose::TransposeWorkspace,
};

// Recursion cutoff for the cache-oblivious 2D transpose; amortizes call
// overhead without encoding any hardware-specific cache size.
const RECURSION_BASE: usize = 16;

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
#[derive(Debug)]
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
        if local_len == 0 {
            return Self {
                local_len: 0,
                rank: 0,
                extents: [1; N],
                src_strides: [0; N],
                dst_strides: [0; N],
                src_unit_axis: None,
            };
        }

        let mut src_logical_strides = [0usize; N];
        let mut stride = 1usize;
        for pos in 0..N {
            src_logical_strides[src_perm[pos]] = stride;
            stride *= src_mem_shape[pos];
        }

        let mut dst_logical_strides = [0usize; N];
        let mut stride = 1usize;
        for pos in 0..N {
            dst_logical_strides[dst_perm[pos]] = stride;
            stride *= dst_mem_shape[pos];
        }

        let mut extents = [1usize; N];
        let mut src_strides = [0usize; N];
        let mut dst_strides = [0usize; N];
        let mut rank = 0usize;

        for axis in dst_perm {
            let ext = logical_shape[axis];
            if ext == 1 {
                continue;
            }
            let ss = src_logical_strides[axis];
            let ds = dst_logical_strides[axis];
            if rank > 0
                && ss == src_strides[rank - 1] * extents[rank - 1]
                && ds == dst_strides[rank - 1] * extents[rank - 1]
            {
                extents[rank - 1] *= ext;
            } else {
                extents[rank] = ext;
                src_strides[rank] = ss;
                dst_strides[rank] = ds;
                rank += 1;
            }
        }

        let src_unit_axis = (0..rank).find(|&k| src_strides[k] == 1);
        Self {
            local_len,
            rank,
            extents,
            src_strides,
            dst_strides,
            src_unit_axis,
        }
    }

    fn copy<T: Clone>(&self, src: &[T], dst: &mut [T], required: usize) {
        if required == 0 || self.local_len == 0 {
            return;
        }
        let src = &src[..required];
        let dst = &mut dst[..required];

        if self.rank == 0
            || (self.rank == 1 && self.src_strides[0] == 1 && self.dst_strides[0] == 1)
        {
            dst.clone_from_slice(src);
            return;
        }

        if self.rank == 2 && self.dst_strides[0] == 1 && self.src_strides[1] == 1 {
            let cols = self.extents[0];
            let rows = self.extents[1];
            let desc = Strided2d {
                s_base: 0,
                d_base: 0,
                s_col_stride: rows,
                d_row_stride: cols,
            };
            for (s_blk, d_blk) in src
                .chunks_exact(self.local_len)
                .zip(dst.chunks_exact_mut(self.local_len))
            {
                transpose_2d_oblivious(s_blk, d_blk, desc, 0..rows, 0..cols);
            }
            return;
        }

        if self.dst_strides[0] == 1 && self.src_strides[0] == 1 {
            let run = self.extents[0];
            for (s_blk, d_blk) in src
                .chunks_exact(self.local_len)
                .zip(dst.chunks_exact_mut(self.local_len))
            {
                self.copy_leading_contiguous(s_blk, d_blk, run);
            }
            return;
        }

        if self.dst_strides[0] == 1
            && let Some(src_unit) = self.src_unit_axis
            && src_unit > 0
        {
            for (s_blk, d_blk) in src
                .chunks_exact(self.local_len)
                .zip(dst.chunks_exact_mut(self.local_len))
            {
                self.copy_tiled_general(s_blk, d_blk, src_unit);
            }
            return;
        }

        for (s_blk, d_blk) in src
            .chunks_exact(self.local_len)
            .zip(dst.chunks_exact_mut(self.local_len))
        {
            self.copy_odometer(s_blk, d_blk);
        }
    }

    fn copy_leading_contiguous<T: Clone>(&self, src: &[T], dst: &mut [T], run: usize) {
        let mut counter = [0usize; N];
        let mut s_off = 0usize;
        let mut d_off = 0usize;
        loop {
            dst[d_off..d_off + run].clone_from_slice(&src[s_off..s_off + run]);
            let mut advanced = false;
            for axis in 1..self.rank {
                if counter[axis] + 1 < self.extents[axis] {
                    counter[axis] += 1;
                    s_off += self.src_strides[axis];
                    d_off += self.dst_strides[axis];
                    advanced = true;
                    break;
                }
                s_off -= counter[axis] * self.src_strides[axis];
                d_off -= counter[axis] * self.dst_strides[axis];
                counter[axis] = 0;
            }
            if !advanced {
                break;
            }
        }
    }

    fn copy_tiled_general<T: Clone>(&self, src: &[T], dst: &mut [T], src_unit: usize) {
        let cols = self.extents[0];
        let s_col_stride = self.src_strides[0];
        let rows = self.extents[src_unit];
        let d_row_stride = self.dst_strides[src_unit];

        let mut counter = [0usize; N];
        let mut s_base = 0usize;
        let mut d_base = 0usize;
        loop {
            let desc = Strided2d {
                s_base,
                d_base,
                s_col_stride,
                d_row_stride,
            };
            transpose_2d_oblivious(src, dst, desc, 0..rows, 0..cols);

            let mut advanced = false;
            for axis in 1..self.rank {
                if axis == src_unit {
                    continue;
                }
                if counter[axis] + 1 < self.extents[axis] {
                    counter[axis] += 1;
                    s_base += self.src_strides[axis];
                    d_base += self.dst_strides[axis];
                    advanced = true;
                    break;
                }
                s_base -= counter[axis] * self.src_strides[axis];
                d_base -= counter[axis] * self.dst_strides[axis];
                counter[axis] = 0;
            }
            if !advanced {
                break;
            }
        }
    }

    fn copy_odometer<T: Clone>(&self, src: &[T], dst: &mut [T]) {
        let mut counter = [0usize; N];
        let mut s_off = 0usize;
        let mut d_off = 0usize;
        loop {
            dst[d_off].clone_from(&src[s_off]);
            let mut advanced = false;
            for axis in 0..self.rank {
                if counter[axis] + 1 < self.extents[axis] {
                    counter[axis] += 1;
                    s_off += self.src_strides[axis];
                    d_off += self.dst_strides[axis];
                    advanced = true;
                    break;
                }
                s_off -= counter[axis] * self.src_strides[axis];
                d_off -= counter[axis] * self.dst_strides[axis];
                counter[axis] = 0;
            }
            if !advanced {
                break;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Strided2d {
    s_base: usize,
    d_base: usize,
    s_col_stride: usize,
    d_row_stride: usize,
}

fn transpose_2d_oblivious<T: Clone>(
    src: &[T],
    dst: &mut [T],
    desc: Strided2d,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) {
    let dr = rows.end - rows.start;
    let dc = cols.end - cols.start;
    if dr <= RECURSION_BASE && dc <= RECURSION_BASE {
        for r in rows {
            let d_row = desc.d_base + r * desc.d_row_stride;
            let s_r = desc.s_base + r;
            for c in cols.clone() {
                dst[d_row + c].clone_from(&src[s_r + c * desc.s_col_stride]);
            }
        }
        return;
    }
    if dr >= dc {
        let mid = rows.start + dr / 2;
        transpose_2d_oblivious(src, dst, desc, rows.start..mid, cols.clone());
        transpose_2d_oblivious(src, dst, desc, mid..rows.end, cols);
    } else {
        let mid = cols.start + dc / 2;
        transpose_2d_oblivious(src, dst, desc, rows.clone(), cols.start..mid);
        transpose_2d_oblivious(src, dst, desc, rows, mid..cols.end);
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
    /// Creates a plan for two layouts with the same topology, shape, and
    /// ordered decomposition.
    ///
    /// The permutations may differ. Construction and execution are
    /// process-local and noncollective; the topology itself still has its
    /// existing collective-construction contract.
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

    /// Copies logical values from `source` into the destination memory order.
    ///
    /// The arguments must be views whose pencils match the plan's source and
    /// destination layouts, and their [`crate::ExtraShape`] values must be exactly
    /// equal. The view constructors validate their storage lengths. All
    /// ordinary validation completes before the first destination write and
    /// returns a [`LocalTransposeError`] on failure.
    ///
    /// This operation is process-local and noncollective: it does not
    /// communicate with or require any other MPI rank. A panic from `T::clone`
    /// or `T::clone_from` leaves `source` unchanged, but may leave the separate
    /// destination partially written.
    pub fn execute_views<T: Clone>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        mut destination: PencilArrayViewMut<'_, T, N, M>,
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

        self.plan
            .copy(source.as_slice(), destination.as_mut_slice(), required);

        Ok(())
    }

    /// Permutes the active layout in the array's existing storage.
    ///
    /// This operation is process-local and noncollective: it does not
    /// communicate with or require any other MPI rank. The array's active
    /// layout must match the plan source, and the destination must be
    /// registered. Public [`ManyPencilArray`] constructors validate the
    /// checked storage length, so an array with an overflowing required size
    /// cannot be passed here.
    ///
    /// The required scratch length is
    /// `source.local_len() * array.extra_shape().element_count()` with checked
    /// arithmetic. `scratch.capacity()` must be at least that value. The
    /// existing allocation is reused without growing it: `scratch` is cleared
    /// before staging and, on success, contains the source's physical storage
    /// order with length `required`.
    ///
    /// Ordinary validation errors occur before the array or scratch is
    /// changed. Source values are cloned into scratch before the array is
    /// poisoned. A panic from `scratch.clear()` (including `T::drop`) or from
    /// staging leaves the source layout valid and its data unchanged. After a
    /// clear panic scratch may be partially cleared; after a staging panic it
    /// may contain a partial staging result. Once writing begins the
    /// array is poisoned, and any panic from `clone_from` or dropping its old
    /// values leaves it poisoned for recovery by `overwrite_with`.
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

        self.write_staged_in_place(array, destination_index, required, &scratch[..required])
    }

    /// Permutes the active layout using the initialized prefix of a shared
    /// transpose workspace.
    ///
    /// Unlike [`Self::execute_in_place`], this adapter checks
    /// `workspace.send_len()` rather than vector capacity and never changes
    /// the send vector's length, capacity, or tail. It is process-local and
    /// noncollective. Ordinary validation errors leave both the array and
    /// workspace unchanged; clone panics have the same staging boundary as the
    /// existing `Vec` API.
    pub fn execute_in_place_with_transpose_workspace<T: Clone>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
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
        )
    }

    /// Writes the staged source values back in destination memory order.
    ///
    /// Shared by both in-place adapters after staging, so they poison, write,
    /// and commit in the same order. The caller supplies exactly `required`
    /// staged values in source physical order.
    fn write_staged_in_place<T: Clone>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        destination_index: usize,
        required: usize,
        staged: &[T],
    ) -> Result<(), LocalTransposeError> {
        let mut guard = array.begin_in_place_write()?;
        let storage = guard.storage_mut();
        self.plan.copy(staged, storage, required);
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
}
