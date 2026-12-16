//! Column-major flat-index decoding for `pencil-io` payload packing.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/IndexDecodeKernel.lean`.

/// Failure modes of [`set_indices_column_major`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IndexDecodeKernelError {
    /// `dims` and `indices` differ in length.
    LengthMismatch,
    /// Some extent is zero.
    ZeroExtent,
}

/// Writes the column-major coordinates of `flat` in `dims` to `indices`.
///
/// Validates every precondition before the first write, so `indices` is
/// unchanged on `Err`.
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
