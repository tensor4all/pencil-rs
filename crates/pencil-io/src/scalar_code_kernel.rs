//! Standalone on-disk scalar code/width table (`PencilSpec.Impl.ScalarCodeKernel`).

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
