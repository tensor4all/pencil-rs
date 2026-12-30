use std::ops::Range;

use crate::{
    GeometryError,
    layout_kernel::{self, LayoutKernelError},
    scalar_kernel::{PartitionKernelError, partition_range_bounds},
};

/// Partitions `0..length` into `[floor(length * coordinate / parts), floor(length * (coordinate + 1) / parts))` (may be empty).
pub fn partition_range(
    length: usize,
    parts: usize,
    coordinate: usize,
) -> Result<Range<usize>, GeometryError> {
    match partition_range_bounds(length, parts, coordinate) {
        Ok((start, end)) => Ok(start..end),
        Err(PartitionKernelError::ZeroPartitions) => Err(GeometryError::ZeroPartitions),
        Err(PartitionKernelError::CoordinateOutOfBounds) => {
            Err(GeometryError::ProcessCoordinateOutOfBounds {
                axis: 0,
                coordinate,
                extent: parts,
            })
        }
    }
}

pub(crate) fn column_major_offset(
    shape: &[usize],
    indices: &[usize],
) -> Result<usize, GeometryError> {
    match layout_kernel::column_major_offset(shape, indices) {
        Ok(offset) => Ok(offset),
        Err(LayoutKernelError::RankMismatch { expected, actual }) => {
            Err(GeometryError::RankMismatch {
                shape_rank: expected,
                index_rank: actual,
            })
        }
        Err(LayoutKernelError::IndexOutOfBounds {
            axis,
            index,
            extent,
        }) => Err(GeometryError::LocalIndexOutOfBounds {
            axis,
            index,
            extent,
        }),
        Err(LayoutKernelError::SizeOverflow) => Err(GeometryError::SizeOverflow),
        Err(_) => unreachable!("column_major_offset reports only rank, bounds and overflow errors"),
    }
}

#[cfg(test)]
#[path = "tests/geometry.rs"]
mod tests;
