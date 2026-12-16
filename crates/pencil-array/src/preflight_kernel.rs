//! Pure, dependency-free word kernels behind the complemented-MAX preflight.
//!
//! This module is intentionally standalone (no external crates, no `#[cfg]`
//! divergence) so Charon and Aeneas can extract it directly into
//! `spec/lean/PencilSpec/Impl/PreflightKernel.lean`.

/// Failure mode for [`expand_for_max`] and [`split_min_max`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PreflightKernelError {
    /// The paired buffer is not exactly twice the length of the word buffers.
    LengthMismatch,
}

/// Writes `[values, !values]` into `paired`, which must hold exactly
/// `2 * values.len()` words.
pub fn expand_for_max(values: &[u64], paired: &mut [u64]) -> Result<(), PreflightKernelError> {
    let len = values.len();
    // The first test keeps `len * 2` from overflowing on any `usize` width.
    if len > usize::MAX / 2 || paired.len() != len * 2 {
        return Err(PreflightKernelError::LengthMismatch);
    }
    let mut i = 0;
    while i < len {
        paired[i] = values[i];
        paired[len + i] = !values[i];
        i += 1;
    }
    Ok(())
}

/// Splits a max-reduced `[values, !values]` buffer into `maximum` (first half)
/// and `minimum` (complemented second half). Both outputs must have the same
/// length and `reduced` exactly twice that length.
pub fn split_min_max(
    reduced: &[u64],
    minimum: &mut [u64],
    maximum: &mut [u64],
) -> Result<(), PreflightKernelError> {
    let len = minimum.len();
    if maximum.len() != len || len > usize::MAX / 2 || reduced.len() != len * 2 {
        return Err(PreflightKernelError::LengthMismatch);
    }
    let mut i = 0;
    while i < len {
        maximum[i] = reduced[i];
        minimum[i] = !reduced[len + i];
        i += 1;
    }
    Ok(())
}
