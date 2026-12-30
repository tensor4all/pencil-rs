//! Standalone partition, local box, default decomposition, periodic affine coordinate and
//! checked integer sum kernels
//! (`PencilSpec.Impl.ScalarKernel`).

use std::ops::Range;

pub enum PartitionKernelError {
    ZeroPartitions,
    CoordinateOutOfBounds,
}

pub enum AffineKernelError {
    InvalidExtent,
    InvalidSign,
    LengthMismatch,
}

/// Computes the half-open floor-rule range `(start, end)` owned by `coordinate` when
/// partitioning `0..length` across `parts` ranks.
pub fn partition_range_bounds(
    length: usize,
    parts: usize,
    coordinate: usize,
) -> Result<(usize, usize), PartitionKernelError> {
    if parts == 0 {
        return Err(PartitionKernelError::ZeroPartitions);
    }
    if coordinate >= parts {
        return Err(PartitionKernelError::CoordinateOutOfBounds);
    }

    // Supported Rust pointer widths are at most 64 bits, so both products fit
    // u128, each quotient is <= length and fits usize, and coordinate + 1 fits
    // usize because coordinate < parts.
    let start = ((length as u128 * coordinate as u128) / parts as u128) as usize;
    let end = ((length as u128 * (coordinate + 1) as u128) / parts as u128) as usize;
    Ok((start, end))
}

/// `local_ranges_for`: every axis starts as `0..global_shape[axis]`, then topology axis `t`
/// cuts spatial axis `axes[t]` to part `process_coords[t]` of `process_grid[t]` (floor rule).
/// `shape[axis]` is the length of `ranges[axis]`. `ranges` and `shape` have the global shape's
/// length; every axis is below it.
#[inline]
pub fn local_ranges(
    global_shape: &[usize],
    process_grid: &[usize],
    process_coords: &[usize],
    axes: &[usize],
    ranges: &mut [Range<usize>],
    shape: &mut [usize],
) -> Result<(), PartitionKernelError> {
    let mut axis = 0;
    while axis < global_shape.len() {
        ranges[axis] = 0..global_shape[axis];
        shape[axis] = global_shape[axis];
        axis += 1;
    }
    let mut t = 0;
    while t < axes.len() {
        let spatial = axes[t];
        let (start, end) =
            partition_range_bounds(global_shape[spatial], process_grid[t], process_coords[t])?;
        ranges[spatial] = start..end;
        shape[spatial] = end - start;
        t += 1;
    }
    Ok(())
}

/// `Pencil::new_default`'s decomposition: the trailing `axes.len()` of `spatial_rank` axes, or
/// the leading ones when there are more topology axes than spatial axes.
#[inline]
pub fn default_axes(spatial_rank: usize, axes: &mut [usize]) {
    let first = if axes.len() < spatial_rank {
        spatial_rank - axes.len()
    } else {
        0
    };
    let mut t = 0;
    while t < axes.len() {
        axes[t] = first + t;
        t += 1;
    }
}

/// Computes `value.rem_euclid(modulus)` for `modulus > 0` using primitive `%` and `+` so Aeneas
/// extracts it without unmodeled stdlib axioms. Returns `Err(AffineKernelError::InvalidExtent)`
/// when `modulus <= 0`, making the helper total and panic-free across all `(i128, i128)` pairs
/// (including `(i128::MIN, -1)` and `modulus == 0`).
pub fn rem_euclid_pos(value: i128, modulus: i128) -> Result<i128, AffineKernelError> {
    if modulus <= 0 {
        return Err(AffineKernelError::InvalidExtent);
    }
    let rem = value % modulus;
    if rem < 0 { Ok(rem + modulus) } else { Ok(rem) }
}

/// Maps one destination coordinate to its periodic affine source coordinate `(sign *
/// destination + offset) mod extent` for `extent > 0` and `sign in {-1, 1}`.
pub fn affine_coordinate_axis(
    destination: usize,
    extent: usize,
    sign: i8,
    offset: i128,
) -> Result<usize, AffineKernelError> {
    if extent == 0 {
        return Err(AffineKernelError::InvalidExtent);
    }
    let (e, d) = (extent as i128, destination as i128);
    let signed = if sign == 1 {
        d
    } else if sign == -1 {
        -d
    } else {
        return Err(AffineKernelError::InvalidSign);
    };
    Ok(rem_euclid_pos(signed + rem_euclid_pos(offset, e)?, e)? as usize)
}

/// Maps every axis of `destination` with [`affine_coordinate_axis`] into `source`, stopping at
/// the first failing axis. All five slices must have the same length.
pub fn affine_coordinate(
    destination: &[usize],
    shape: &[usize],
    signs: &[i8],
    offsets: &[i128],
    source: &mut [usize],
) -> Result<(), AffineKernelError> {
    let len = source.len();
    if destination.len() != len || shape.len() != len || signs.len() != len || offsets.len() != len
    {
        return Err(AffineKernelError::LengthMismatch);
    }
    let mut axis = 0;
    while axis < len {
        source[axis] =
            affine_coordinate_axis(destination[axis], shape[axis], signs[axis], offsets[axis])?;
        axis += 1;
    }
    Ok(())
}

/// Finds the unique partition coordinate in `0..parts` whose floor-rule range contains `index`,
/// using binary search over [`partition_range_bounds`].
pub fn partition_owner(
    index: usize,
    extent: usize,
    parts: usize,
) -> Result<usize, PartitionKernelError> {
    if parts == 0 {
        return Err(PartitionKernelError::ZeroPartitions);
    }
    if extent == 0 || index >= extent {
        return Err(PartitionKernelError::CoordinateOutOfBounds);
    }
    let mut low = 0usize;
    let mut high = parts;
    while low < high {
        let middle = low + (high - low) / 2;
        let (start, end) = partition_range_bounds(extent, parts, middle)?;
        if index < start {
            high = middle;
        } else if index >= end {
            low = middle + 1;
        } else {
            return Ok(middle);
        }
    }
    Err(PartitionKernelError::CoordinateOutOfBounds)
}

/// Writes into `out[t]` the [`partition_owner`] of `global[decomposition[t]]` along topology axis
/// `t` (that axis's global extent split into `grid[t]` parts), stopping at the first failing axis.
/// `decomposition` and `grid` need `out.len()` entries, `global_shape` one per `global` entry.
pub fn owner_coordinates(
    global: &[usize],
    global_shape: &[usize],
    decomposition: &[usize],
    grid: &[usize],
    out: &mut [usize],
) -> Result<(), PartitionKernelError> {
    let len = out.len();
    if decomposition.len() != len || grid.len() != len || global_shape.len() != global.len() {
        return Err(PartitionKernelError::CoordinateOutOfBounds);
    }
    let mut axis = 0;
    while axis < len {
        out[axis] = axis_owner(global, global_shape, decomposition[axis], grid[axis])?;
        axis += 1;
    }
    Ok(())
}

fn axis_owner(
    global: &[usize],
    global_shape: &[usize],
    spatial: usize,
    parts: usize,
) -> Result<usize, PartitionKernelError> {
    if spatial >= global.len() {
        return Err(PartitionKernelError::CoordinateOutOfBounds);
    }
    partition_owner(global[spatial], global_shape[spatial], parts)
}

/// `acc + value`, or `None` when the `i32` sum overflows.
#[inline]
pub fn checked_add_i32(acc: i32, value: i32) -> Option<i32> {
    acc.checked_add(value)
}

/// `acc + value`, or `None` when the `i64` sum overflows.
#[inline]
pub fn checked_add_i64(acc: i64, value: i64) -> Option<i64> {
    acc.checked_add(value)
}

/// Sums `values` from zero in order with [`checked_add_i32`]; `None` at the first overflowing
/// step, even when the full sum would fit.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
#[inline]
pub fn checked_sum_i32(values: &[i32]) -> Option<i32> {
    let mut sum = 0i32;
    let mut i = 0;
    while i < values.len() {
        sum = match checked_add_i32(sum, values[i]) {
            Some(next) => next,
            None => return None,
        };
        i += 1;
    }
    Some(sum)
}

/// Sums `values` from zero in order with [`checked_add_i64`]; `None` at the first overflowing
/// step, even when the full sum would fit.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
#[inline]
pub fn checked_sum_i64(values: &[i64]) -> Option<i64> {
    let mut sum = 0i64;
    let mut i = 0;
    while i < values.len() {
        sum = match checked_add_i64(sum, values[i]) {
            Some(next) => next,
            None => return None,
        };
        i += 1;
    }
    Some(sum)
}
