//! Standalone complemented-MAX preflight word kernels (`PencilSpec.Impl.PreflightKernel`).

pub enum PreflightKernelError {
    LengthMismatch,
}

/// Writes `[values, !values]` into `paired`, which must hold exactly `2 * values.len()` words.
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

/// Splits a max-reduced `[values, !values]` buffer into `maximum` (first half) and `minimum`
/// (complemented second half). Both outputs must have the same length and `reduced` exactly
/// twice that length.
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

/// True when each of the first `pairs` words of `reduced` is the complement of its paired word at
/// `pairs + i`, i.e. every rank's maximum and complemented minimum agree. `reduced` must hold
/// exactly `2 * pairs` words.
pub fn paired_max_agrees(reduced: &[u64], pairs: usize) -> Result<bool, PreflightKernelError> {
    if pairs > usize::MAX / 2 || reduced.len() != pairs * 2 {
        return Err(PreflightKernelError::LengthMismatch);
    }
    let mut i = 0;
    while i < pairs {
        if reduced[i] != !reduced[pairs + i] {
            return Ok(false);
        }
        i += 1;
    }
    Ok(true)
}
