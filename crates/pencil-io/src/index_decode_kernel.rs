//! Standalone column-major flat-index decoding kernel (`PencilSpec.Impl.IndexDecodeKernel`).

pub enum IndexDecodeKernelError {
    LengthMismatch,
    ZeroExtent,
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
