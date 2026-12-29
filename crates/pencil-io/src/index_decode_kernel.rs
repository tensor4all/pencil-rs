//! Standalone logical-dimension and column-major flat-index decoding kernels
//! (`PencilSpec.Impl.IndexDecodeKernel`).

pub const MAX_LOGICAL_RANK: usize = 1024;

pub enum IndexDecodeKernelError {
    LengthMismatch,
    ZeroExtent,
    RankLimit,
}

/// The rank of `[first..., second...]`, rejecting an overflowing, zero or above-1024 rank.
pub fn logical_rank(first_len: usize, second_len: usize) -> Result<usize, IndexDecodeKernelError> {
    match first_len.checked_add(second_len) {
        Some(rank) => {
            if rank == 0 || rank > MAX_LOGICAL_RANK {
                Err(IndexDecodeKernelError::RankLimit)
            } else {
                Ok(rank)
            }
        }
        None => Err(IndexDecodeKernelError::RankLimit),
    }
}

/// Writes `[first..., second...]` to `out`, which must have exactly that length; `Err` leaves
/// `out` unchanged.
pub fn concat_dims(
    first: &[usize],
    second: &[usize],
    out: &mut [usize],
) -> Result<(), IndexDecodeKernelError> {
    if first.len() > out.len() || out.len() - first.len() != second.len() {
        return Err(IndexDecodeKernelError::LengthMismatch);
    }
    let mut i = 0;
    while i < first.len() {
        out[i] = first[i];
        i += 1;
    }
    let mut j = 0;
    while j < second.len() {
        out[first.len() + j] = second[j];
        j += 1;
    }
    Ok(())
}

/// Writes column-major coordinates of `flat` in `dims` to `indices`, checking length and
/// nonzero extents before the first write so `Err` preserves `indices`.
pub fn set_indices_column_major(
    flat: usize,
    dims: &[usize],
    indices: &mut [usize],
) -> Result<(), IndexDecodeKernelError> {
    if dims.len() != indices.len() {
        return Err(IndexDecodeKernelError::LengthMismatch);
    }
    let mut axis = 0;
    while axis < dims.len() {
        if dims[axis] == 0 {
            return Err(IndexDecodeKernelError::ZeroExtent);
        }
        axis += 1;
    }
    let mut remaining = flat;
    let mut axis = 0;
    while axis < dims.len() {
        indices[axis] = remaining % dims[axis];
        remaining /= dims[axis];
        axis += 1;
    }
    Ok(())
}
