use std::ops::Range;

use crate::{
    GeometryError, SpatialAxis,
    layout_kernel::{self, LayoutKernelError},
    scalar_kernel::{PartitionKernelError, partition_range_bounds},
};

/// Partitions `0..length` using the floor rule, allowing empty local ranges.
///
/// Rank `coordinate` owns `floor(length * coordinate / parts)` through
/// `floor(length * (coordinate + 1) / parts)`, with an exclusive end.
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

/// Computes ranges for an already validated ordered spatial decomposition.
pub(crate) fn local_ranges_for<const N: usize, const M: usize>(
    global_shape: [usize; N],
    process_grid: [usize; M],
    process_coords: [usize; M],
    decomposition: [SpatialAxis; M],
) -> Result<[Range<usize>; N], GeometryError> {
    let mut ranges = std::array::from_fn(|axis| 0..global_shape[axis]);
    for topology_axis in 0..M {
        let extent = process_grid[topology_axis];
        let coordinate = process_coords[topology_axis];
        if extent == 0 {
            return Err(GeometryError::ZeroProcessExtent {
                axis: topology_axis,
            });
        }
        if coordinate >= extent {
            return Err(GeometryError::ProcessCoordinateOutOfBounds {
                axis: topology_axis,
                coordinate,
                extent,
            });
        }
        let spatial_axis = decomposition[topology_axis].index();
        ranges[spatial_axis] = partition_range(global_shape[spatial_axis], extent, coordinate)?;
    }
    Ok(ranges)
}

pub(crate) fn shape_from_ranges<const N: usize>(ranges: &[Range<usize>; N]) -> [usize; N] {
    std::array::from_fn(|axis| ranges[axis].len())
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
