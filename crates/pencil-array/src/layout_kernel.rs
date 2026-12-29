//! Standalone layout, stride, broadcast, and odometer kernels (`PencilSpec.Impl.LayoutKernel`).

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

/// Maps the output extra index `out` to the broadcast input's linear index.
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
