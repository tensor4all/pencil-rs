//! Standalone layout, stride, broadcast, odometer and view access kernels
//! (`PencilSpec.Impl.LayoutKernel`).

use std::ops::Range;

pub enum LayoutKernelError {
    RankMismatch {
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        axis: usize,
        index: usize,
        extent: usize,
    },
    ExtentMismatch {
        axis: usize,
        output: usize,
        input: usize,
    },
    ZeroExtent,
    SizeOverflow,
    LengthMismatch,
    LayoutMismatch,
}

/// Product of `values`; any zero makes it zero even if a prefix would overflow.
pub fn checked_product(values: &[usize]) -> Result<usize, LayoutKernelError> {
    if contains_zero(values) {
        return Ok(0);
    }
    let mut product = 1usize;
    let mut i = 0usize;
    while i < values.len() {
        product = match product.checked_mul(values[i]) {
            Some(value) => value,
            None => return Err(LayoutKernelError::SizeOverflow),
        };
        i += 1;
    }
    Ok(product)
}

/// One rank's gather block: the product of its local spatial extents and that product times
/// `extra_count`.
pub fn block_count(
    local_shape: &[usize],
    extra_count: usize,
) -> Result<(usize, usize), LayoutKernelError> {
    let spatial = checked_product(local_shape)?;
    match spatial.checked_mul(extra_count) {
        Some(count) => Ok((spatial, count)),
        None => Err(LayoutKernelError::SizeOverflow),
    }
}

// Early-returning loop kept separate for Aeneas extraction.
fn contains_zero(values: &[usize]) -> bool {
    let mut i = 0usize;
    while i < values.len() {
        if values[i] == 0 {
            return true;
        }
        i += 1;
    }
    false
}

/// Column-major (first axis fastest) flat offset of `indices` in `shape`.
pub fn column_major_offset(shape: &[usize], indices: &[usize]) -> Result<usize, LayoutKernelError> {
    if shape.len() != indices.len() {
        return Err(LayoutKernelError::RankMismatch {
            expected: shape.len(),
            actual: indices.len(),
        });
    }
    let mut offset = 0usize;
    let mut stride = 1usize;
    let mut axis = 0usize;
    while axis < shape.len() {
        let extent = shape[axis];
        let index = indices[axis];
        if index >= extent {
            return Err(LayoutKernelError::IndexOutOfBounds {
                axis,
                index,
                extent,
            });
        }
        let term = match index.checked_mul(stride) {
            Some(value) => value,
            None => return Err(LayoutKernelError::SizeOverflow),
        };
        offset = match offset.checked_add(term) {
            Some(value) => value,
            None => return Err(LayoutKernelError::SizeOverflow),
        };
        if axis + 1 < shape.len() {
            stride = match stride.checked_mul(extent) {
                Some(value) => value,
                None => return Err(LayoutKernelError::SizeOverflow),
            };
        }
        axis += 1;
    }
    Ok(offset)
}

/// `AxisPermutation::permute`: `memory[position] = logical[axes[position]]`.
#[inline]
pub fn permute_values<T: Copy>(axes: &[usize], logical: &[T], memory: &mut [T]) {
    let mut position = 0usize;
    while position < memory.len() {
        memory[position] = logical[axes[position]];
        position += 1;
    }
}

/// A view's `local_offset`: the column-major offset of the extra indices scales the local length,
/// then the spatial offset of the memory-order indices is added.
#[inline]
pub fn local_offset(
    extra_shape: &[usize],
    extra_indices: &[usize],
    memory_shape: &[usize],
    memory_indices: &[usize],
    local_len: usize,
) -> Result<usize, LayoutKernelError> {
    let extra_offset = column_major_offset(extra_shape, extra_indices)?;
    let spatial_offset = column_major_offset(memory_shape, memory_indices)?;
    let base = match extra_offset.checked_mul(local_len) {
        Some(value) => value,
        None => return Err(LayoutKernelError::SizeOverflow),
    };
    match base.checked_add(spatial_offset) {
        Some(value) => Ok(value),
        None => Err(LayoutKernelError::SizeOverflow),
    }
}

/// A view's `global_offset` box check: `false` at the first global index outside its range;
/// otherwise `local[axis] = global[axis] - ranges[axis].start` for every axis.
#[inline]
pub fn local_indices(ranges: &[Range<usize>], global: &[usize], local: &mut [usize]) -> bool {
    let mut axis = 0usize;
    while axis < local.len() {
        let index = global[axis];
        let range = &ranges[axis];
        if index < range.start || index >= range.end {
            return false;
        }
        local[axis] = index - range.start;
        axis += 1;
    }
    true
}

/// Writes the column-major strides of `dims` into `out`. The final product is checked too, so
/// success means the whole product fits `usize`.
pub fn write_strides(dims: &[usize], out: &mut [usize]) -> Result<(), LayoutKernelError> {
    if dims.len() != out.len() {
        return Err(LayoutKernelError::LengthMismatch);
    }
    let mut stride = 1usize;
    let mut i = 0usize;
    while i < dims.len() {
        out[i] = stride;
        stride = match stride.checked_mul(dims[i]) {
            Some(value) => value,
            None => return Err(LayoutKernelError::SizeOverflow),
        };
        i += 1;
    }
    Ok(())
}

/// Checks that every `input` extent equals the `output` extent or is `1`.
pub fn validate_extents(input: &[usize], output: &[usize]) -> Result<(), LayoutKernelError> {
    if input.len() != output.len() {
        return Err(LayoutKernelError::RankMismatch {
            expected: output.len(),
            actual: input.len(),
        });
    }
    let mut axis = 0usize;
    while axis < input.len() {
        let extent = input[axis];
        let output_extent = output[axis];
        if extent != output_extent && extent != 1 {
            return Err(LayoutKernelError::ExtentMismatch {
                axis,
                output: output_extent,
                input: extent,
            });
        }
        axis += 1;
    }
    Ok(())
}

/// One input of a pointwise plan: its layout, then its extents against the output's.
pub fn input_error(
    layout_matches: bool,
    input: &[usize],
    output: &[usize],
) -> Result<(), LayoutKernelError> {
    if !layout_matches {
        return Err(LayoutKernelError::LayoutMismatch);
    }
    validate_extents(input, output)
}

/// Two pointwise inputs: the left layout against the right and the output, then the left and the
/// right extents.
pub fn two_input_error(
    left_right: bool,
    left_output: bool,
    left: &[usize],
    right: &[usize],
    output: &[usize],
) -> Result<(), LayoutKernelError> {
    if !left_right || !left_output {
        return Err(LayoutKernelError::LayoutMismatch);
    }
    validate_extents(left, output)?;
    validate_extents(right, output)
}

/// Broadcasts `shape` with `dims` in place: an axis keeps its extent when the two agree or `dims`
/// has `1`, and takes the `dims` extent when `shape` has `1`. `false` on unequal lengths or on
/// conflicting extents, after which `shape` is unspecified.
pub fn broadcast_shape_into(shape: &mut [usize], dims: &[usize]) -> bool {
    if shape.len() != dims.len() {
        return false;
    }
    let mut axis = 0usize;
    while axis < dims.len() {
        let extent = shape[axis];
        let other = dims[axis];
        if extent == 1 {
            shape[axis] = other;
        } else if extent != other && other != 1 {
            return false;
        }
        axis += 1;
    }
    true
}

/// The global element count of a broadcast plan with `extra` extra elements: the local count
/// `spatial * extra` must fit too.
pub fn plan_counts(
    extra: usize,
    spatial: usize,
    global_len: usize,
) -> Result<usize, LayoutKernelError> {
    match spatial.checked_mul(extra) {
        Some(_) => match global_len.checked_mul(extra) {
            Some(count) => Ok(count),
            None => Err(LayoutKernelError::SizeOverflow),
        },
        None => Err(LayoutKernelError::SizeOverflow),
    }
}

/// Whether input `index` of a mapped reduction has the first input's layout and a communicator
/// that the reduction's communicator accepts.
pub trait InputAlignment {
    fn aligned(&self, index: usize) -> bool;
}

/// Whether every one of `count` inputs is aligned.
pub fn all_aligned<A: InputAlignment>(inputs: &A, count: usize) -> bool {
    let mut index = 0usize;
    while index < count {
        if !inputs.aligned(index) {
            return false;
        }
        index += 1;
    }
    true
}

/// The extra dimensions and stride table of each input of a broadcast loop.
pub trait BroadcastInputs {
    fn dims(&self, input: usize) -> &[usize];
    fn strides(&self, input: usize) -> &[usize];
}

/// Writes the first storage slot that output block `out` reads from each input into `bases`: the
/// input's broadcast linear index (as `broadcast_linear_index`) times `spatial`. The output axes are
/// visited from the last, whose stride is the largest: one division by the axis's output stride
/// gives its coordinate and leaves the remainder for the earlier axes, and each coordinate is
/// computed once for all inputs. A validated plan is required: `output_strides` are the column-major
/// strides of `output_dims`, every input's dimensions and strides have the output's rank, the output
/// extents are positive, `out` is in range, and every base fits.
#[inline]
pub fn block_bases<I: BroadcastInputs>(
    out: usize,
    spatial: usize,
    output_dims: &[usize],
    output_strides: &[usize],
    inputs: &I,
    bases: &mut [usize],
) {
    zero_prefix(bases, bases.len());
    let mut rest = out;
    let mut axis = output_dims.len();
    while axis > 0 {
        axis -= 1;
        let stride = output_strides[axis];
        add_axis_terms(rest / stride, axis, spatial, inputs, bases);
        rest %= stride;
    }
}

#[inline]
fn add_axis_terms<I: BroadcastInputs>(
    index: usize,
    axis: usize,
    spatial: usize,
    inputs: &I,
    bases: &mut [usize],
) {
    let mut input = 0usize;
    while input < bases.len() {
        if inputs.dims(input)[axis] != 1 {
            bases[input] += index * inputs.strides(input)[axis] * spatial;
        }
        input += 1;
    }
}

/// Maps the output extra index `out` to the broadcast input's linear index.
#[inline]
pub fn broadcast_linear_index(
    out: usize,
    output_dims: &[usize],
    dims: &[usize],
    strides: &[usize],
    output_strides: &[usize],
) -> Result<usize, LayoutKernelError> {
    let rank = output_dims.len();
    if dims.len() != rank || strides.len() != rank || output_strides.len() != rank {
        return Err(LayoutKernelError::LengthMismatch);
    }
    broadcast_linear_sum(out, output_dims, dims, strides, output_strides)
}

// Pinned Aeneas rejects this loop's early returns when the length check above
// shares its function, so the loop is separate.
#[inline]
fn broadcast_linear_sum(
    out: usize,
    output_dims: &[usize],
    dims: &[usize],
    strides: &[usize],
    output_strides: &[usize],
) -> Result<usize, LayoutKernelError> {
    let mut linear = 0usize;
    let mut axis = 0usize;
    while axis < output_dims.len() {
        let extent = output_dims[axis];
        let output_stride = output_strides[axis];
        if extent == 0 || output_stride == 0 {
            return Err(LayoutKernelError::ZeroExtent);
        }
        let index = (out / output_stride) % extent;
        let coordinate = if dims[axis] == 1 { 0 } else { index };
        let term = match coordinate.checked_mul(strides[axis]) {
            Some(value) => value,
            None => return Err(LayoutKernelError::SizeOverflow),
        };
        linear = match linear.checked_add(term) {
            Some(value) => value,
            None => return Err(LayoutKernelError::SizeOverflow),
        };
        axis += 1;
    }
    Ok(linear)
}

/// `LocalGridIter::next` decision: `None` once exhausted, else the count left after this item and
/// whether the odometer must advance (not after the last item).
#[inline]
pub fn grid_step(remaining: usize) -> Option<(usize, bool)> {
    if remaining == 0 {
        return None;
    }
    let left = remaining - 1;
    Some((left, left != 0))
}

/// Steps the first-axis-fastest odometer `memory_indices` within `memory_shape` (`Ok(true)` on
/// wrap; validates visited axes before the first write so `Err` preserves `memory_indices`).
#[inline]
pub fn advance_memory_indices(
    memory_shape: &[usize],
    memory_indices: &mut [usize],
) -> Result<bool, LayoutKernelError> {
    if memory_shape.len() != memory_indices.len() {
        return Err(LayoutKernelError::LengthMismatch);
    }
    if step_first_axis(memory_shape, memory_indices) {
        return Ok(false);
    }
    let position = carry_position(memory_shape, memory_indices)?;
    if position < memory_shape.len() {
        memory_indices[position] += 1;
    }
    zero_prefix(memory_indices, position);
    Ok(position == memory_shape.len())
}

/// Steps axis 0 when it can grow without a carry: the common case, kept straight-line. Gives
/// the same result as the scan below would.
#[inline]
fn step_first_axis(memory_shape: &[usize], memory_indices: &mut [usize]) -> bool {
    if memory_shape.is_empty() {
        return false;
    }
    let extent = memory_shape[0];
    if extent != 0 && memory_indices[0] < extent - 1 {
        memory_indices[0] += 1;
        return true;
    }
    false
}

/// The first axis whose index can still grow, or `memory_shape.len()` when all sit at their
/// last value. Checks each axis it visits.
#[inline]
fn carry_position(
    memory_shape: &[usize],
    memory_indices: &[usize],
) -> Result<usize, LayoutKernelError> {
    let mut axis = 0usize;
    while axis < memory_shape.len() {
        let extent = memory_shape[axis];
        let index = memory_indices[axis];
        if extent == 0 {
            return Err(LayoutKernelError::ZeroExtent);
        }
        if index >= extent {
            return Err(LayoutKernelError::IndexOutOfBounds {
                axis,
                index,
                extent,
            });
        }
        if index < extent - 1 {
            return Ok(axis);
        }
        axis += 1;
    }
    Ok(axis)
}

#[inline]
fn zero_prefix(memory_indices: &mut [usize], end: usize) {
    let mut axis = 0usize;
    while axis < end {
        memory_indices[axis] = 0;
        axis += 1;
    }
}

/// The first axis whose `actual` length differs from its `expected` length, or `None`.
pub fn first_length_mismatch(
    expected: &[usize],
    actual: &[usize],
) -> Result<Option<usize>, LayoutKernelError> {
    if expected.len() != actual.len() {
        return Err(LayoutKernelError::LengthMismatch);
    }
    let mut axis = 0usize;
    while axis < expected.len() {
        if expected[axis] != actual[axis] {
            return Ok(Some(axis));
        }
        axis += 1;
    }
    Ok(None)
}

/// Steps `coordinates` to the next process coordinate with the last axis fastest, wrapping each
/// full axis to zero. `false` when every axis wrapped.
pub fn advance_last_axis_first(
    coordinates: &mut [usize],
    grid: &[usize],
) -> Result<bool, LayoutKernelError> {
    if coordinates.len() != grid.len() {
        return Err(LayoutKernelError::LengthMismatch);
    }
    let mut axis = coordinates.len();
    while axis > 0 {
        axis -= 1;
        // `grid[axis] > 1` keeps the test free of overflow: `coordinates[axis] + 1 < grid[axis]`.
        if grid[axis] > 1 && coordinates[axis] < grid[axis] - 1 {
            coordinates[axis] += 1;
            return Ok(true);
        }
        coordinates[axis] = 0;
    }
    Ok(false)
}

/// Copies one gather block into the root buffer. Entry `k` of `physical` goes to the column-major
/// offset in `global_shape` of its global coordinates, plus its extra block times the global
/// spatial length. Memory axis `m` (the first fastest) holds logical axis `axes[m]`, whose
/// `extents[axes[m]]` entries start at `starts[axes[m]]`. A run along the first memory axis is
/// contiguous in `physical` and one global stride of that axis apart in `destination`; `coords`
/// holds the global coordinates of the current run's first entry.
pub fn unpack_block<T: Copy>(
    destination: &mut [T],
    physical: &[T],
    starts: &[usize],
    extents: &[usize],
    axes: &[usize],
    global_shape: &[usize],
    coords: &mut [usize],
) -> Result<(), LayoutKernelError> {
    if physical.is_empty() {
        return Ok(());
    }
    let run = extents[axes[0]];
    let step = stride_before(global_shape, axes[0]);
    let global_spatial = stride_before(global_shape, global_shape.len());
    copy_coords(starts, coords);
    let mut extra_base = 0usize;
    let mut first = 0usize;
    while first < physical.len() {
        let base = column_major_offset(global_shape, coords)? + extra_base;
        copy_run(destination, &physical[first..first + run], base, step);
        if next_run(coords, starts, extents, axes) {
            extra_base += global_spatial;
        }
        first += run;
    }
    Ok(())
}

/// Steps `coords` to the first entry of the next run of a gather block: the memory axes after
/// the first, the second fastest, each wrapping to its start. `true` when every one wrapped, so
/// the next run starts the next extra block.
pub fn next_run(coords: &mut [usize], starts: &[usize], extents: &[usize], axes: &[usize]) -> bool {
    let mut memory_axis = 1usize;
    while memory_axis < axes.len() {
        let axis = axes[memory_axis];
        if coords[axis] + 1 < starts[axis] + extents[axis] {
            coords[axis] += 1;
            return false;
        }
        coords[axis] = starts[axis];
        memory_axis += 1;
    }
    true
}

fn copy_coords(starts: &[usize], coords: &mut [usize]) {
    let mut axis = 0usize;
    while axis < starts.len() {
        coords[axis] = starts[axis];
        axis += 1;
    }
}

/// The product of the first `axis` entries of `shape`.
fn stride_before(shape: &[usize], axis: usize) -> usize {
    let mut stride = 1usize;
    let mut before = 0usize;
    while before < axis {
        stride *= shape[before];
        before += 1;
    }
    stride
}

fn copy_run<T: Copy>(destination: &mut [T], run: &[T], base: usize, step: usize) {
    let mut j = 0usize;
    while j < run.len() {
        destination[base + j * step] = run[j];
        j += 1;
    }
}
