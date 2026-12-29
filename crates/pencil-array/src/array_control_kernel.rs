//! Standalone topology validation, non-finite flag and collective decision kernels
//! (`PencilSpec.Impl.ArrayControlKernel`).

pub enum ArrayControlKernelError {
    ZeroExtent {
        axis: usize,
    },
    CountOverflow,
    CommunicatorSizeMismatch {
        grid_size: usize,
        communicator_size: usize,
    },
    CoordinateOutOfBounds {
        axis: usize,
        coordinate: usize,
        extent: usize,
    },
    AxisOutOfBounds {
        axis: usize,
        dimensions: usize,
    },
    LengthMismatch,
}

/// How a floating-point sum component resolves its global non-finite flags.
pub enum SumNonFiniteOutcome {
    UseReduced,
    PosInf,
    NegInf,
    Nan,
}

/// How `ExtremeState::finish` resolves a reduced minimum or maximum.
pub enum ExtremeOutcome {
    Empty,
    Nan,
    UseReduced,
}

/// Rejects the first zero process-grid extent.
pub fn validate_grid_nonzero(process_grid: &[usize]) -> Result<(), ArrayControlKernelError> {
    let mut axis = 0;
    while axis < process_grid.len() {
        if process_grid[axis] == 0 {
            return Err(ArrayControlKernelError::ZeroExtent { axis });
        }
        axis += 1;
    }
    Ok(())
}

fn check_grid_extents_i32(process_grid: &[usize]) -> Result<(), ArrayControlKernelError> {
    let mut axis = 0;
    while axis < process_grid.len() {
        if process_grid[axis] > i32::MAX as usize {
            return Err(ArrayControlKernelError::CountOverflow);
        }
        axis += 1;
    }
    Ok(())
}

/// Checks `grid_size` (the process-grid product) against the communicator size and writes the
/// MPI extents. `out_dims` is unchanged on every error.
pub fn validate_grid_dims_against_comm(
    process_grid: &[usize],
    grid_size: usize,
    communicator_size: i32,
    out_dims: &mut [i32],
) -> Result<(), ArrayControlKernelError> {
    if process_grid.len() != out_dims.len() {
        return Err(ArrayControlKernelError::LengthMismatch);
    }
    if communicator_size < 0 {
        return Err(ArrayControlKernelError::CountOverflow);
    }
    let communicator_size = communicator_size as usize;
    if grid_size != communicator_size {
        return Err(ArrayControlKernelError::CommunicatorSizeMismatch {
            grid_size,
            communicator_size,
        });
    }
    check_grid_extents_i32(process_grid)?;
    let mut axis = 0;
    while axis < process_grid.len() {
        out_dims[axis] = process_grid[axis] as i32;
        axis += 1;
    }
    Ok(())
}

fn check_rank_coords_valid(
    process_grid: &[usize],
    coords: &[usize],
) -> Result<(), ArrayControlKernelError> {
    let mut axis = 0;
    while axis < coords.len() && axis < process_grid.len() {
        let coordinate = coords[axis];
        let extent = process_grid[axis];
        if coordinate >= extent {
            return Err(ArrayControlKernelError::CoordinateOutOfBounds {
                axis,
                coordinate,
                extent,
            });
        }
        if coordinate > i32::MAX as usize {
            return Err(ArrayControlKernelError::CountOverflow);
        }
        axis += 1;
    }
    Ok(())
}

/// Checks Cartesian coordinates against the process grid and writes their MPI form.
/// `out_mpi_coords` is unchanged on every error.
pub fn validate_rank_coords(
    process_grid: &[usize],
    coords: &[usize],
    out_mpi_coords: &mut [i32],
) -> Result<(), ArrayControlKernelError> {
    if coords.len() != process_grid.len() || out_mpi_coords.len() != coords.len() {
        return Err(ArrayControlKernelError::LengthMismatch);
    }
    check_rank_coords_valid(process_grid, coords)?;
    let mut axis = 0;
    while axis < coords.len() {
        out_mpi_coords[axis] = coords[axis] as i32;
        axis += 1;
    }
    Ok(())
}

/// Rejects a topology axis outside `0..dimensions`.
pub fn validate_subcomm_axis(
    topology_axis: usize,
    dimensions: usize,
) -> Result<(), ArrayControlKernelError> {
    if topology_axis >= dimensions {
        return Err(ArrayControlKernelError::AxisOutOfBounds {
            axis: topology_axis,
            dimensions,
        });
    }
    Ok(())
}

/// Elementwise maximum of two non-finite flag sets.
#[inline]
pub fn merge_nonfinite_flags(mut left: [u32; 6], right: [u32; 6]) -> [u32; 6] {
    let mut index = 0;
    while index < 6 {
        left[index] = if left[index] >= right[index] {
            left[index]
        } else {
            right[index]
        };
        index += 1;
    }
    left
}

/// Resolves one sum component from its global NaN, `+Inf` and `-Inf` flags.
#[inline]
pub fn resolve_sum_nonfinite(nan: u32, positive: u32, negative: u32) -> SumNonFiniteOutcome {
    if nan != 0 || (positive != 0 && negative != 0) {
        SumNonFiniteOutcome::Nan
    } else if positive != 0 {
        SumNonFiniteOutcome::PosInf
    } else if negative != 0 {
        SumNonFiniteOutcome::NegInf
    } else {
        SumNonFiniteOutcome::UseReduced
    }
}

/// Resolves a reduced minimum or maximum: no global element gives no result, then a global NaN
/// flag gives NaN, else the reduced value.
#[inline]
pub fn extreme_outcome(global_count: usize, nan: u32) -> ExtremeOutcome {
    if global_count == 0 {
        ExtremeOutcome::Empty
    } else if nan != 0 {
        ExtremeOutcome::Nan
    } else {
        ExtremeOutcome::UseReduced
    }
}

/// This rank's candidate for the first nonempty gather block: its rank, or `size` when its block
/// is empty, so the MIN over all ranks is `size` only when every block is empty.
#[inline]
pub fn local_first(count: usize, rank: usize, size: usize) -> usize {
    if count == 0 { size } else { rank }
}
