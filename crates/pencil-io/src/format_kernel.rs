//! Shape-product, axis-permutation and retired-scalar predicates shared by the
//! MPI and HDF5 readers and writers of `pencil-io`.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/FormatKernel.lean`.

/// MPI counts and HDF5 dimensions use this conservative protocol rank limit.
pub const MAX_PROTOCOL_RANK: usize = 1024;

/// Failure mode of [`element_count`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FormatKernelError {
    /// A nonzero product overflowed `usize`.
    SizeOverflow,
}

/// The zero-first `usize` element count: zero when any extent is zero, so an
/// empty payload is accepted even when an earlier partial product overflows.
pub fn element_count(dims: &[usize]) -> Result<usize, FormatKernelError> {
    if contains_zero(dims) {
        return Ok(0);
    }
    let mut product = 1usize;
    let mut axis = 0;
    while axis < dims.len() {
        product = match product.checked_mul(dims[axis]) {
            Some(next) => next,
            None => return Err(FormatKernelError::SizeOverflow),
        };
        axis += 1;
    }
    Ok(product)
}

// Pinned Aeneas cannot extract two early-returning loops in one function.
fn contains_zero(dims: &[usize]) -> bool {
    let mut axis = 0;
    while axis < dims.len() {
        if dims[axis] == 0 {
            return true;
        }
        axis += 1;
    }
    false
}

fn contains_zero_u64(values: &[u64]) -> bool {
    let mut axis = 0;
    while axis < values.len() {
        if values[axis] == 0 {
            return true;
        }
        axis += 1;
    }
    false
}

// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn checked_product_u64(start: u64, values: &[u64]) -> Option<u64> {
    let mut product = start;
    let mut axis = 0;
    while axis < values.len() {
        product = match product.checked_mul(values[axis]) {
            Some(next) => next,
            None => return None,
        };
        axis += 1;
    }
    Some(product)
}

/// The zero-first `u64` element count of `first` followed by `second`.
pub fn element_count_u64_two(first: &[u64], second: &[u64]) -> Option<u64> {
    if contains_zero_u64(first) || contains_zero_u64(second) {
        return Some(0);
    }
    match checked_product_u64(1, first) {
        Some(product) => checked_product_u64(product, second),
        None => None,
    }
}

/// Non-empty shape whose zero-first `u64` product exists.
pub fn valid_shape(values: &[u64]) -> bool {
    !values.is_empty() && element_count_u64_two(values, &[]).is_some()
}

/// True when `values` is a permutation of `0..n` with `n <= MAX_PROTOCOL_RANK`.
pub fn is_permutation(values: &[u64], n: usize) -> bool {
    if n > MAX_PROTOCOL_RANK || values.len() != n {
        return false;
    }
    let mut seen = [false; MAX_PROTOCOL_RANK];
    let mut axis = 0;
    while axis < values.len() {
        // Compare in `u64` first so a 32-bit `as usize` cannot truncate.
        if values[axis] >= n as u64 {
            return false;
        }
        let index = values[axis] as usize;
        if seen[index] {
            return false;
        }
        seen[index] = true;
        axis += 1;
    }
    true
}

/// The width a retired scalar `code` was stored with, or `None`.
pub fn retired_scalar_width(code: u64) -> Option<usize> {
    match code {
        1 => Some(1),
        2 => Some(1),
        3 => Some(2),
        4 => Some(2),
        6 => Some(4),
        8 => Some(8),
        _ => None,
    }
}
