//! Pure, dependency-free transpose kernels for `pencil-array`: axis and
//! permutation validation, decomposition completion, peer-region arithmetic,
//! MPI count checks, the region walk and its odometer, and the local transpose
//! offsets.
//!
//! This module is intentionally standalone (no external crates, no `#[cfg]`
//! divergence) so Charon and Aeneas can extract it directly into
//! `spec/lean/PencilSpec/Impl/TransposeKernel.lean`. The column-major offset
//! and zero-first product duplicate `layout_kernel.rs` on purpose: each kernel
//! file is extracted and refined on its own.
//!
//! Pinned Aeneas allows one loop per function and rejects a loop's early
//! returns when an earlier check shares its function, so every loop is its own
//! helper.

/// A half-open `start..end` range on one axis.
#[derive(Clone, Copy)]
pub struct AxisRange {
    pub start: usize,
    pub end: usize,
}

/// The scalar part of a region walk; strides and extents go to output slices.
#[derive(Clone, Copy)]
pub struct RegionWalkSummary {
    pub start: usize,
    pub outer_len: usize,
    pub run_len: usize,
    pub run_stride: usize,
    pub max_offset: usize,
}

/// Summary of an axis-fused local transpose plan; fused extents and strides
/// go to the caller's output slices.
#[derive(Clone, Copy)]
pub struct FusedPlanSummary {
    pub rank: usize,
    pub src_unit_axis: Option<usize>,
}

/// Failure modes shared by every transpose kernel.
#[derive(Clone, Copy)]
pub enum TransposeKernelError {
    /// An axis index is not below the dimension count.
    OutOfBounds { axis: usize },
    /// An axis index appears twice.
    Duplicate { axis: usize },
    /// The topology rank is zero or exceeds the spatial rank.
    InvalidDecompositionRank,
    /// An MPI count, displacement or scaled length does not fit.
    CountOverflow,
    /// Region, offset or walk arithmetic failed its checks.
    PreparationFailed,
    /// Slices that must have equal lengths differ.
    LengthMismatch,
}

/// Checks that `axes` are distinct and below `dimensions`, using `seen` as
/// scratch. Reports the first offending axis in scan order.
pub fn validate_axes(
    dimensions: usize,
    axes: &[usize],
    seen: &mut [bool],
) -> Result<(), TransposeKernelError> {
    if seen.len() != dimensions {
        return Err(TransposeKernelError::LengthMismatch);
    }
    clear_flags(seen);
    mark_axes(axes, seen)
}

fn clear_flags(seen: &mut [bool]) {
    let mut i = 0usize;
    while i < seen.len() {
        seen[i] = false;
        i += 1;
    }
}

fn mark_axes(axes: &[usize], seen: &mut [bool]) -> Result<(), TransposeKernelError> {
    let mut i = 0usize;
    while i < axes.len() {
        let axis = axes[i];
        if axis >= seen.len() {
            return Err(TransposeKernelError::OutOfBounds { axis });
        }
        if seen[axis] {
            return Err(TransposeKernelError::Duplicate { axis });
        }
        seen[axis] = true;
        i += 1;
    }
    Ok(())
}

/// Validates `axes` as a permutation of `0..axes.len()` and writes its inverse
/// (`inverse[axes[pos]] = pos`).
pub fn invert_permutation(
    axes: &[usize],
    seen: &mut [bool],
    inverse: &mut [usize],
) -> Result<(), TransposeKernelError> {
    if seen.len() != axes.len() || inverse.len() != axes.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    validate_axes(axes.len(), axes, seen)?;
    write_inverse(axes, inverse);
    Ok(())
}

fn write_inverse(axes: &[usize], inverse: &mut [usize]) {
    let mut pos = 0usize;
    while pos < axes.len() {
        let axis = axes[pos];
        if axis < inverse.len() {
            inverse[axis] = pos;
        }
        pos += 1;
    }
}

/// A decomposition distributes between one and `spatial_dimensions` axes.
pub fn validate_decomposition_rank(
    spatial_dimensions: usize,
    topology_dimensions: usize,
) -> Result<(), TransposeKernelError> {
    if topology_dimensions == 0 || topology_dimensions > spatial_dimensions {
        return Err(TransposeKernelError::InvalidDecompositionRank);
    }
    Ok(())
}

/// Fills `out` with `default`, then writes `out[axes[i]] = values[i]`. Every
/// check runs before `out` is touched.
pub fn complete_axes(
    axes: &[usize],
    values: &[usize],
    default: usize,
    out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    if axes.len() != values.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    axes_below(axes, out.len())?;
    fill(out, default);
    scatter(axes, values, out);
    Ok(())
}

fn axes_below(axes: &[usize], bound: usize) -> Result<(), TransposeKernelError> {
    let mut i = 0usize;
    while i < axes.len() {
        let axis = axes[i];
        if axis >= bound {
            return Err(TransposeKernelError::OutOfBounds { axis });
        }
        i += 1;
    }
    Ok(())
}

fn fill(out: &mut [usize], value: usize) {
    let mut i = 0usize;
    while i < out.len() {
        out[i] = value;
        i += 1;
    }
}

fn scatter(axes: &[usize], values: &[usize], out: &mut [usize]) {
    let mut i = 0usize;
    while i < axes.len() && i < values.len() {
        let axis = axes[i];
        if axis < out.len() {
            out[axis] = values[i];
        }
        i += 1;
    }
}

/// The single index where the decompositions differ, or `None` when none or
/// several do.
pub fn single_changed_axis(
    source_decomp: &[usize],
    dest_decomp: &[usize],
) -> Result<Option<usize>, TransposeKernelError> {
    if source_decomp.len() != dest_decomp.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    Ok(find_single_change(source_decomp, dest_decomp))
}

fn find_single_change(source: &[usize], dest: &[usize]) -> Option<usize> {
    let mut changed: Option<usize> = None;
    let mut axis = 0usize;
    while axis < source.len() {
        if source[axis] != dest[axis] {
            if changed.is_some() {
                return None;
            }
            changed = Some(axis);
        }
        axis += 1;
    }
    changed
}

/// Per-axis intersection; an empty intersection becomes `start..start`.
pub fn intersect_ranges(
    left: &[AxisRange],
    right: &[AxisRange],
    out: &mut [AxisRange],
) -> Result<(), TransposeKernelError> {
    if left.len() != right.len() || out.len() != left.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    write_intersections(left, right, out);
    Ok(())
}

fn write_intersections(left: &[AxisRange], right: &[AxisRange], out: &mut [AxisRange]) {
    let mut axis = 0usize;
    while axis < left.len() {
        let start = left[axis].start.max(right[axis].start);
        let end = left[axis].end.min(right[axis].end);
        out[axis] = if start < end {
            AxisRange { start, end }
        } else {
            AxisRange { start, end: start }
        };
        axis += 1;
    }
}

/// Number of coordinates in `region`. An inverted range fails even after a
/// zero-length axis; a zero-length axis then wins over product overflow.
pub fn region_spatial_len(region: &[AxisRange]) -> Result<usize, TransposeKernelError> {
    match region_has_zero(region) {
        Ok(true) => return Ok(0),
        Ok(false) => {}
        Err(err) => return Err(err),
    }
    region_product(region)
}

fn region_has_zero(region: &[AxisRange]) -> Result<bool, TransposeKernelError> {
    let mut has_zero = false;
    let mut axis = 0usize;
    while axis < region.len() {
        let range = region[axis];
        if range.end < range.start {
            return Err(TransposeKernelError::PreparationFailed);
        }
        if range.end == range.start {
            has_zero = true;
        }
        axis += 1;
    }
    Ok(has_zero)
}

fn region_product(region: &[AxisRange]) -> Result<usize, TransposeKernelError> {
    let mut product = 1usize;
    let mut axis = 0usize;
    while axis < region.len() {
        let range = region[axis];
        let length = match range.end.checked_sub(range.start) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        product = match product.checked_mul(length) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        axis += 1;
    }
    Ok(product)
}

/// Scales a peer's spatial lengths and displacements by the batch size.
pub fn peer_scaled(
    send_spatial_len: usize,
    receive_spatial_len: usize,
    send_spatial_displacement: usize,
    receive_spatial_displacement: usize,
    batch: usize,
) -> Result<(usize, usize, usize, usize), TransposeKernelError> {
    let send_count = match send_spatial_len.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let receive_count = match receive_spatial_len.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let send_displacement = match send_spatial_displacement.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let receive_displacement = match receive_spatial_displacement.checked_mul(batch) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    Ok((
        send_count,
        receive_count,
        send_displacement,
        receive_displacement,
    ))
}

/// Checks that `count` (and the displacement, when MPI receives it) fits the
/// MPI count type whose maximum is `count_max`, and that their sum fits `usize`.
pub fn checked_mpi_count(
    count: usize,
    displacement: usize,
    check_displacement: bool,
    count_max: usize,
) -> Result<usize, TransposeKernelError> {
    if count > count_max {
        return Err(TransposeKernelError::CountOverflow);
    }
    if check_displacement && displacement > count_max {
        return Err(TransposeKernelError::CountOverflow);
    }
    match count.checked_add(displacement) {
        Some(_) => Ok(count),
        None => Err(TransposeKernelError::CountOverflow),
    }
}

/// `checked_mpi_count`, plus the partition `displacement..displacement + count`
/// must end inside `total`.
pub fn checked_partition_count(
    count: usize,
    displacement: usize,
    total: usize,
    check_displacement: bool,
    count_max: usize,
) -> Result<usize, TransposeKernelError> {
    let checked = checked_mpi_count(count, displacement, check_displacement, count_max)?;
    let end = match count.checked_add(displacement) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    if end > total {
        return Err(TransposeKernelError::PreparationFailed);
    }
    Ok(checked)
}

/// Word count of a plan descriptor: six header words, four per topology axis
/// and four per spatial axis.
pub fn plan_descriptor_len(n: usize, m: usize) -> Result<usize, TransposeKernelError> {
    let topology_words = match m.checked_mul(4) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let spatial_words = match n.checked_mul(4) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    let header = match 6usize.checked_add(topology_words) {
        Some(value) => value,
        None => return Err(TransposeKernelError::CountOverflow),
    };
    match header.checked_add(spatial_words) {
        Some(value) => Ok(value),
        None => Err(TransposeKernelError::CountOverflow),
    }
}

/// Bounds a region's storage offsets with metadata only: the last corner of a
/// nonempty in-box region must lie inside the local block and the last extra
/// block inside `storage_len`.
pub fn validate_region_offsets(
    local_ranges: &[AxisRange],
    local_shape_memory: &[usize],
    perm_axes: &[usize],
    local_len: usize,
    storage_len: usize,
    region: &[AxisRange],
    extra_count: usize,
) -> Result<(), TransposeKernelError> {
    let n = region.len();
    if local_ranges.len() != n || local_shape_memory.len() != n || perm_axes.len() != n {
        return Err(TransposeKernelError::LengthMismatch);
    }
    if extra_count == 0 {
        return Ok(());
    }
    match region_spatial_len(region) {
        Ok(0) => return Ok(()),
        Ok(_) => {}
        Err(err) => return Err(err),
    }
    region_inside(local_ranges, region)?;
    let max_spatial = last_corner_offset(local_ranges, local_shape_memory, perm_axes, region)?;
    if max_spatial >= local_len {
        return Err(TransposeKernelError::PreparationFailed);
    }
    let extra_offset = match (extra_count - 1).checked_mul(local_len) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    let max_offset = match extra_offset.checked_add(max_spatial) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    if max_offset >= storage_len {
        return Err(TransposeKernelError::PreparationFailed);
    }
    Ok(())
}

fn region_inside(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
) -> Result<(), TransposeKernelError> {
    let mut axis = 0usize;
    while axis < region.len() {
        let local = local_ranges[axis];
        let requested = region[axis];
        if requested.start < local.start || requested.end > local.end {
            return Err(TransposeKernelError::PreparationFailed);
        }
        axis += 1;
    }
    Ok(())
}

// Column-major offset of the region's last corner, permuted into memory order.
fn last_corner_offset(
    local_ranges: &[AxisRange],
    local_shape_memory: &[usize],
    perm_axes: &[usize],
    region: &[AxisRange],
) -> Result<usize, TransposeKernelError> {
    let mut offset = 0usize;
    let mut stride = 1usize;
    let mut pos = 0usize;
    while pos < perm_axes.len() {
        let axis = perm_axes[pos];
        if axis >= region.len() {
            return Err(TransposeKernelError::PreparationFailed);
        }
        let last = match region[axis].end.checked_sub(1) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        let index = match last.checked_sub(local_ranges[axis].start) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        let extent = local_shape_memory[pos];
        if index >= extent {
            return Err(TransposeKernelError::PreparationFailed);
        }
        let term = match index.checked_mul(stride) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset = match offset.checked_add(term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        if pos + 1 < perm_axes.len() {
            stride = match stride.checked_mul(extent) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(offset)
}

/// Builds the walk of a nonempty in-box `region`: per-axis strides and
/// extents into the output slices, and the scalar summary.
pub fn build_region_walk(
    local_ranges: &[AxisRange],
    shape_memory: &[usize],
    perm_axes: &[usize],
    region: &[AxisRange],
    stride_out: &mut [usize],
    extent_out: &mut [usize],
) -> Result<RegionWalkSummary, TransposeKernelError> {
    let n = region.len();
    if local_ranges.len() != n
        || shape_memory.len() != n
        || perm_axes.len() != n
        || stride_out.len() != n
        || extent_out.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    region_nonempty_inside(local_ranges, region)?;
    match axes_below(perm_axes, n) {
        Ok(()) => {}
        Err(_) => return Err(TransposeKernelError::PreparationFailed),
    }
    fill(stride_out, 0);
    write_walk_strides(shape_memory, perm_axes, stride_out)?;
    walk_summary(local_ranges, region, stride_out, extent_out)
}

fn region_nonempty_inside(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
) -> Result<(), TransposeKernelError> {
    let mut axis = 0usize;
    while axis < region.len() {
        let local = local_ranges[axis];
        let requested = region[axis];
        if requested.start < local.start
            || requested.start >= requested.end
            || requested.end > local.end
        {
            return Err(TransposeKernelError::PreparationFailed);
        }
        axis += 1;
    }
    Ok(())
}

fn write_walk_strides(
    shape_memory: &[usize],
    perm_axes: &[usize],
    stride_out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    let mut running = 1usize;
    let mut pos = 0usize;
    while pos < perm_axes.len() {
        let axis = perm_axes[pos];
        if axis < stride_out.len() {
            stride_out[axis] = running;
        }
        if pos + 1 < perm_axes.len() {
            running = match running.checked_mul(shape_memory[pos]) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(())
}

fn walk_summary(
    local_ranges: &[AxisRange],
    region: &[AxisRange],
    stride: &[usize],
    extent_out: &mut [usize],
) -> Result<RegionWalkSummary, TransposeKernelError> {
    let mut start = 0usize;
    let mut offset_span = 0usize;
    let mut outer_len = 1usize;
    let mut run_len = 0usize;
    let mut run_stride = 0usize;
    let mut axis = 0usize;
    while axis < region.len() {
        let requested = region[axis];
        let length = match requested.end.checked_sub(requested.start) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        let first = match requested.start.checked_sub(local_ranges[axis].start) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        let last = match length.checked_sub(1) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        extent_out[axis] = length;
        let start_term = match first.checked_mul(stride[axis]) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        start = match start.checked_add(start_term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        let span_term = match last.checked_mul(stride[axis]) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset_span = match offset_span.checked_add(span_term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        if axis == 0 {
            run_len = length;
            run_stride = stride[axis];
        } else {
            outer_len = match outer_len.checked_mul(length) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        axis += 1;
    }
    let max_offset = match start.checked_add(offset_span) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    Ok(RegionWalkSummary {
        start,
        outer_len,
        run_len,
        run_stride,
        max_offset,
    })
}

/// Advances the odometer over axes `1..` and returns the next run's storage
/// offset. A wrapping axis first gives back `counter * stride` and only then
/// carries, so a length-1 axis whose stride exceeds the remaining range cannot
/// overflow. Every outer axis wrapping returns `offset` unchanged.
#[inline]
pub fn advance_region_outer(
    extent: &[usize],
    stride: &[usize],
    counter: &mut [usize],
    offset: usize,
) -> Result<usize, TransposeKernelError> {
    if stride.len() != extent.len() || counter.len() != extent.len() {
        return Err(TransposeKernelError::LengthMismatch);
    }
    // The first outer axis steps on almost every call; peel it off the loop.
    if extent.len() > 1 {
        let next = match counter[1].checked_add(1) {
            Some(value) => value,
            None => extent[1],
        };
        if next < extent[1] {
            let advanced = match offset.checked_add(stride[1]) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
            counter[1] = next;
            return Ok(advanced);
        }
    }
    carry_outer(extent, stride, counter, offset)
}

#[inline]
fn carry_outer(
    extent: &[usize],
    stride: &[usize],
    counter: &mut [usize],
    offset: usize,
) -> Result<usize, TransposeKernelError> {
    let mut offset = offset;
    let mut axis = 1usize;
    while axis < extent.len() {
        let current = counter[axis];
        // `usize::MAX` cannot step, so it wraps like a counter at its extent.
        let next = match current.checked_add(1) {
            Some(value) => value,
            None => extent[axis],
        };
        if next < extent[axis] {
            let advanced = match offset.checked_add(stride[axis]) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
            counter[axis] = next;
            return Ok(advanced);
        }
        let delta = match current.checked_mul(stride[axis]) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset = match offset.checked_sub(delta) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        counter[axis] = 0;
        axis += 1;
    }
    Ok(offset)
}

/// Source and destination storage offsets of local transpose element
/// `linear`: decode `linear % local_len` over `logical_shape` (axis 0 fastest)
/// into `scratch_logical`, then take each layout's permuted column-major
/// offset inside extra block `linear / local_len`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn local_transpose_offsets(
    linear: usize,
    local_len: usize,
    logical_shape: &[usize],
    source_perm: &[usize],
    dest_perm: &[usize],
    source_shape_memory: &[usize],
    dest_shape_memory: &[usize],
    scratch_logical: &mut [usize],
) -> Result<(usize, usize), TransposeKernelError> {
    let n = logical_shape.len();
    if source_perm.len() != n
        || dest_perm.len() != n
        || source_shape_memory.len() != n
        || dest_shape_memory.len() != n
        || scratch_logical.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    if local_len == 0 {
        return Err(TransposeKernelError::PreparationFailed);
    }
    local_shape_valid(logical_shape, source_perm, dest_perm)?;
    decode_logical(linear % local_len, logical_shape, scratch_logical);
    let source_offset = permuted_offset(source_shape_memory, source_perm, scratch_logical)?;
    let dest_offset = permuted_offset(dest_shape_memory, dest_perm, scratch_logical)?;
    let block = match (linear / local_len).checked_mul(local_len) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    let source_index = match block.checked_add(source_offset) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    let dest_index = match block.checked_add(dest_offset) {
        Some(value) => value,
        None => return Err(TransposeKernelError::PreparationFailed),
    };
    Ok((source_index, dest_index))
}

#[inline]
fn local_shape_valid(
    logical_shape: &[usize],
    source_perm: &[usize],
    dest_perm: &[usize],
) -> Result<(), TransposeKernelError> {
    let n = logical_shape.len();
    let mut i = 0usize;
    while i < n {
        if logical_shape[i] == 0 || source_perm[i] >= n || dest_perm[i] >= n {
            return Err(TransposeKernelError::PreparationFailed);
        }
        i += 1;
    }
    Ok(())
}

#[inline]
fn decode_logical(spatial: usize, logical_shape: &[usize], out: &mut [usize]) {
    let mut remainder = spatial;
    let mut axis = 0usize;
    while axis < logical_shape.len() {
        let extent = logical_shape[axis];
        if extent != 0 {
            out[axis] = remainder % extent;
            remainder /= extent;
        }
        axis += 1;
    }
}

// Column-major offset of `logical` read through `perm` in memory order.
#[inline]
fn permuted_offset(
    shape_memory: &[usize],
    perm: &[usize],
    logical: &[usize],
) -> Result<usize, TransposeKernelError> {
    let mut offset = 0usize;
    let mut stride = 1usize;
    let mut pos = 0usize;
    while pos < perm.len() {
        let index = logical[perm[pos]];
        let extent = shape_memory[pos];
        if index >= extent {
            return Err(TransposeKernelError::PreparationFailed);
        }
        let term = match index.checked_mul(stride) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        offset = match offset.checked_add(term) {
            Some(value) => value,
            None => return Err(TransposeKernelError::PreparationFailed),
        };
        if pos + 1 < perm.len() {
            stride = match stride.checked_mul(extent) {
                Some(value) => value,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(offset)
}

/// Computes the axis-fused local transpose plan from validated layout shapes
/// and permutations.
///
/// Writes `rank` fused entries into `extents[..rank]`, `src_strides[..rank]`,
/// and `dst_strides[..rank]`. Skips extent-1 axes and merges adjacent axes
/// whose source and destination strides both match `prev_stride * prev_extent`.
#[allow(clippy::too_many_arguments)]
pub fn build_fused_transpose_plan(
    local_len: usize,
    logical_shape: &[usize],
    src_mem_shape: &[usize],
    src_perm: &[usize],
    dst_mem_shape: &[usize],
    dst_perm: &[usize],
    src_logical_strides: &mut [usize],
    dst_logical_strides: &mut [usize],
    extents: &mut [usize],
    src_strides: &mut [usize],
    dst_strides: &mut [usize],
) -> Result<FusedPlanSummary, TransposeKernelError> {
    let n = logical_shape.len();
    if src_mem_shape.len() != n
        || src_perm.len() != n
        || dst_mem_shape.len() != n
        || dst_perm.len() != n
        || src_logical_strides.len() != n
        || dst_logical_strides.len() != n
        || extents.len() != n
        || src_strides.len() != n
        || dst_strides.len() != n
    {
        return Err(TransposeKernelError::LengthMismatch);
    }
    if local_len == 0 {
        return Ok(FusedPlanSummary {
            rank: 0,
            src_unit_axis: None,
        });
    }
    write_logical_strides(src_mem_shape, src_perm, src_logical_strides)?;
    write_logical_strides(dst_mem_shape, dst_perm, dst_logical_strides)?;
    let rank = fuse_transpose_axes(
        logical_shape,
        dst_perm,
        src_logical_strides,
        dst_logical_strides,
        extents,
        src_strides,
        dst_strides,
    )?;
    let src_unit_axis = find_unit_stride(src_strides, rank);
    Ok(FusedPlanSummary {
        rank,
        src_unit_axis,
    })
}

fn write_logical_strides(
    mem_shape: &[usize],
    perm: &[usize],
    out: &mut [usize],
) -> Result<(), TransposeKernelError> {
    let n = perm.len();
    let mut stride = 1usize;
    let mut pos = 0usize;
    while pos < n {
        let axis = perm[pos];
        if axis >= n {
            return Err(TransposeKernelError::PreparationFailed);
        }
        out[axis] = stride;
        if pos + 1 < n {
            stride = match stride.checked_mul(mem_shape[pos]) {
                Some(next) => next,
                None => return Err(TransposeKernelError::PreparationFailed),
            };
        }
        pos += 1;
    }
    Ok(())
}

fn fuse_transpose_axes(
    logical_shape: &[usize],
    dst_perm: &[usize],
    src_logical_strides: &[usize],
    dst_logical_strides: &[usize],
    extents: &mut [usize],
    src_strides: &mut [usize],
    dst_strides: &mut [usize],
) -> Result<usize, TransposeKernelError> {
    let n = dst_perm.len();
    let mut rank = 0usize;
    let mut pos = 0usize;
    while pos < n {
        let axis = dst_perm[pos];
        if axis >= n {
            return Err(TransposeKernelError::PreparationFailed);
        }
        let ext = logical_shape[axis];
        if ext == 0 {
            return Err(TransposeKernelError::PreparationFailed);
        }
        if ext > 1 {
            let ss = src_logical_strides[axis];
            let ds = dst_logical_strides[axis];
            if rank > 0 {
                let prev = rank - 1;
                let prev_ext = extents[prev];
                let expected_ss = match src_strides[prev].checked_mul(prev_ext) {
                    Some(v) => v,
                    None => return Err(TransposeKernelError::PreparationFailed),
                };
                let expected_ds = match dst_strides[prev].checked_mul(prev_ext) {
                    Some(v) => v,
                    None => return Err(TransposeKernelError::PreparationFailed),
                };
                if ss == expected_ss && ds == expected_ds {
                    extents[prev] = match prev_ext.checked_mul(ext) {
                        Some(v) => v,
                        None => return Err(TransposeKernelError::PreparationFailed),
                    };
                } else {
                    extents[rank] = ext;
                    src_strides[rank] = ss;
                    dst_strides[rank] = ds;
                    rank += 1;
                }
            } else {
                extents[rank] = ext;
                src_strides[rank] = ss;
                dst_strides[rank] = ds;
                rank += 1;
            }
        }
        pos += 1;
    }
    Ok(rank)
}

fn find_unit_stride(strides: &[usize], rank: usize) -> Option<usize> {
    let mut k = 0usize;
    while k < rank && k < strides.len() {
        if strides[k] == 1 {
            return Some(k);
        }
        k += 1;
    }
    None
}
