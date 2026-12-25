//! Standalone partition and periodic affine coordinate kernels (`PencilSpec.Impl.ScalarKernel`).

pub enum PartitionKernelError {
    ZeroPartitions,
    CoordinateOutOfBounds,
}

pub enum AffineKernelError {
    InvalidExtent,
    InvalidSign,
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
