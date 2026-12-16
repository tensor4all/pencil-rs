//! The supported scalar code/width table for `pencil-io`.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/ScalarCodeKernel.lean`.

/// The canonical width of a supported on-disk scalar `code`, or `None`.
pub const fn scalar_width(code: u64) -> Option<usize> {
    match code {
        5 => Some(4),
        7 => Some(8),
        9 => Some(4),
        10 => Some(8),
        11 => Some(8),
        12 => Some(16),
        _ => None,
    }
}
