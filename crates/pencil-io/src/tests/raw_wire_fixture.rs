//! Shared headerless raw fixture for the MPI preflight tests.
//!
//! The v4 raw wire layout is logical column-major `[spatial..., extra...]`, so
//! spatial axis 0 varies fastest. This helper keeps the established value tag
//! `base + (x * 1000 + y)` and changes only the supply order to y-outer/x-inner.

pub(super) fn raw_global_bytes(shape: [usize; 2], base: f64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(shape[0] * shape[1] * std::mem::size_of::<f64>());
    for y in 0..shape[1] {
        for x in 0..shape[0] {
            bytes.extend_from_slice(&(base + (x * 1000 + y) as f64).to_le_bytes());
        }
    }
    bytes
}
