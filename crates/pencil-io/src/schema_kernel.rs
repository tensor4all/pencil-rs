//! Commit-marker, rank-bound, extent and writer-grid predicates, and the
//! reversed logical-axis mapping, shared by the MPI and HDF5 backends of
//! `pencil-io`.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/SchemaKernel.lean`.

/// The on-file format version used by both backends.
pub const FORMAT_VERSION: u64 = 4;

/// Commit marker written only after payload and flush success.
pub const COMMIT_MARKER: u64 = 0x434f_4d4d_4954_5445;

/// Initial marker value. It is deliberately not accepted by readers.
pub const INCOMPLETE_MARKER: u64 = 0x494e_434f_4d50_4c45;

/// MPI counts and HDF5 dimensions use this conservative protocol rank limit.
pub const MAX_PROTOCOL_RANK: usize = 1024;

/// Classification of a stored commit word.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CommitStateKernel {
    Complete,
    Incomplete,
    Invalid,
}

/// Failure mode of [`check_writer_grid`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WriterGridError {
    /// A left-to-right partial product overflowed `u64`.
    Overflow,
    /// The grid is empty, longer than the spatial rank, or has a zero extent.
    Invalid,
}

/// Where a native (C-order) axis comes from in the logical
/// `[spatial..., extra...]` axis list.
#[derive(Clone, Copy)]
pub enum NativeAxisSlot {
    Spatial { axis: usize },
    Extra { axis: usize },
}

pub fn commit_state(value: u64) -> CommitStateKernel {
    if value == COMMIT_MARKER {
        CommitStateKernel::Complete
    } else if value == INCOMPLETE_MARKER {
        CommitStateKernel::Incomplete
    } else {
        CommitStateKernel::Invalid
    }
}

pub fn rank_in_range(rank: u64) -> bool {
    rank <= MAX_PROTOCOL_RANK as u64
}

/// True when `rank + extra_rank` neither overflows `u64` nor exceeds the
/// protocol rank limit.
pub fn combined_rank_in_range(rank: u64, extra_rank: u64) -> bool {
    match rank.checked_add(extra_rank) {
        Some(total) => rank_in_range(total),
        None => false,
    }
}

/// True when stored `u64` extents equal the expected `usize` extents.
pub fn same_extents(stored: &[u64], expected: &[usize]) -> bool {
    if stored.len() != expected.len() {
        return false;
    }
    let mut axis = 0;
    while axis < stored.len() {
        if stored[axis] != expected[axis] as u64 {
            return false;
        }
        axis += 1;
    }
    true
}

// Pinned Aeneas cannot extract two early-returning loops in one function.
fn left_product_fits(values: &[u64]) -> bool {
    let mut product = 1u64;
    let mut axis = 0;
    while axis < values.len() {
        product = match product.checked_mul(values[axis]) {
            Some(next) => next,
            None => return false,
        };
        axis += 1;
    }
    true
}

fn all_positive(values: &[u64]) -> bool {
    let mut axis = 0;
    while axis < values.len() {
        if values[axis] == 0 {
            return false;
        }
        axis += 1;
    }
    true
}

/// Checks a writer process grid: overflow of the left-to-right product first,
/// then a non-empty, rank-bounded, positive grid.
pub fn check_writer_grid(writer_grid: &[u64], spatial_rank: usize) -> Result<(), WriterGridError> {
    if !left_product_fits(writer_grid) {
        return Err(WriterGridError::Overflow);
    }
    if writer_grid.is_empty() || writer_grid.len() > spatial_rank || !all_positive(writer_grid) {
        return Err(WriterGridError::Invalid);
    }
    Ok(())
}

/// The logical axis at native position `native_pos`: the column-major payload
/// varies logical axis 0 fastest, while MPI subarrays and HDF5 dataspaces list
/// the fastest axis last, so native order is the reversed logical order.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn native_axis_slot(
    spatial_rank: usize,
    extra_rank: usize,
    native_pos: usize,
) -> Option<NativeAxisSlot> {
    let total = match spatial_rank.checked_add(extra_rank) {
        Some(total) => total,
        None => return None,
    };
    if native_pos >= total {
        return None;
    }
    let logical = total - 1 - native_pos;
    if logical < spatial_rank {
        Some(NativeAxisSlot::Spatial { axis: logical })
    } else {
        Some(NativeAxisSlot::Extra {
            axis: logical - spatial_rank,
        })
    }
}
