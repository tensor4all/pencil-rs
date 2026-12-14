//! Pure, dependency-free scalar and index kernels for `pencil-array`.
//!
//! This module is intentionally standalone (no external crates, no `#[cfg]`
//! divergence) so Charon and Aeneas can extract it directly into
//! `spec/lean/PencilSpec/Impl/ScalarKernel.lean`.

/// Failure modes for [`partition_range_bounds`] and [`partition_owner`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PartitionKernelError {
    /// The partition count `parts` was zero.
    ZeroPartitions,
    /// The queried coordinate or global index was out of bounds (or `extent == 0`).
    CoordinateOutOfBounds,
}

/// Failure modes for [`affine_coordinate_axis`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AffineKernelError {
    /// The axis extent was zero.
    InvalidExtent,
    /// The affine sign was neither `-1` nor `1`.
    InvalidSign,
    /// Checked intermediate arithmetic overflowed `i128`.
    SizeOverflow,
}

/// Computes the half-open floor-rule range `(start, end)` owned by `coordinate`
/// when partitioning `0..length` across `parts` ranks.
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

/// Computes `value.rem_euclid(modulus)` for `modulus > 0` using primitive `%`
/// and `+` so Aeneas extracts it without unmodeled stdlib axioms.
///
/// Returns `Err(AffineKernelError::InvalidExtent)` when `modulus <= 0`, making
/// the helper total and panic-free across all `(i128, i128)` pairs (including
/// `(i128::MIN, -1)` and `modulus == 0`).
pub fn rem_euclid_pos(value: i128, modulus: i128) -> Result<i128, AffineKernelError> {
    if modulus <= 0 {
        return Err(AffineKernelError::InvalidExtent);
    }
    let rem = value % modulus;
    if rem < 0 { Ok(rem + modulus) } else { Ok(rem) }
}

/// Maps one destination coordinate to its periodic affine source coordinate
/// `(sign * destination + offset) mod extent` for `extent > 0` and `sign in {-1, 1}`.
pub fn affine_coordinate_axis(
    destination: usize,
    extent: usize,
    sign: i8,
    offset: i128,
) -> Result<usize, AffineKernelError> {
    if extent == 0 {
        return Err(AffineKernelError::InvalidExtent);
    }
    let extent_i128 = extent as i128;
    let destination_i128 = destination as i128;
    let signed = if sign == 1 {
        destination_i128
    } else if sign == -1 {
        -destination_i128
    } else {
        return Err(AffineKernelError::InvalidSign);
    };
    let reduced_offset = rem_euclid_pos(offset, extent_i128)?;
    let translated = match signed.checked_add(reduced_offset) {
        Some(value) => value,
        None => return Err(AffineKernelError::SizeOverflow),
    };
    let source = rem_euclid_pos(translated, extent_i128)?;
    Ok(source as usize)
}

/// Finds the unique partition coordinate in `0..parts` whose floor-rule range
/// contains `index`, using binary search over [`partition_range_bounds`].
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
