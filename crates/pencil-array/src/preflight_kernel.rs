//! Standalone preflight word kernels (`PencilSpec.Impl.PreflightKernel`): complemented-MAX
//! agreement and the collective layout descriptors.

pub enum PreflightKernelError {
    LengthMismatch,
}

/// How a transpose finishes its fused descriptor and preflight agreement.
pub enum PreflightOutcome {
    DescriptorMismatch,
    PreflightFailed,
    PeerReservationFailed,
    LocalReservationFailed,
    Proceed,
}

/// Decides the fused agreement from the descriptor comparison and the MAX-reduced failure bits.
/// A mismatch wins over a preflight failure, which wins over a reservation failure; this rank's
/// own reservation result picks which reservation error it reports. Alltoallv passes no
/// reservation bit (`0`).
pub fn preflight_outcome(
    descriptors_equal: bool,
    preflight_failed: u64,
    reservation_failed: u64,
    local_reservation_ok: bool,
) -> PreflightOutcome {
    if !descriptors_equal {
        PreflightOutcome::DescriptorMismatch
    } else if preflight_failed != 0 {
        PreflightOutcome::PreflightFailed
    } else if reservation_failed != 0 {
        if local_reservation_ok {
            PreflightOutcome::PeerReservationFailed
        } else {
            PreflightOutcome::LocalReservationFailed
        }
    } else {
        PreflightOutcome::Proceed
    }
}

/// How one rank leaves a MIN gate: the gate passes on every rank or fails on every rank, and a
/// failing rank reports either its own error or its peer's.
pub enum GateOutcome {
    Proceed,
    LocalFailed,
    PeerFailed,
}

/// The `i32` word a rank contributes to a MIN gate: `1` when its local check passed.
pub fn gate_word(local_ok: bool) -> i32 {
    local_ok as i32
}

/// Decides a MIN gate from this rank's local check and the reduced word: a zero minimum means
/// some rank failed, which this rank reports as its own failure or as its peer's.
pub fn gate_outcome(local_ok: bool, reduced: i32) -> GateOutcome {
    if reduced != 0 {
        GateOutcome::Proceed
    } else if local_ok {
        GateOutcome::PeerFailed
    } else {
        GateOutcome::LocalFailed
    }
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

/// The first word of every array-collective descriptor and header.
pub const COLLECTIVE_SCHEMA: u64 = 4;
const LAYOUT_COLUMN_MAJOR: u64 = 0x434d_0001;
/// The largest element count of an MPI call (`mpi::Count` is `i32`).
pub const COUNT_MAX: usize = 0x7fff_ffff;

/// The low and high `u32` halves in which a descriptor word is sent.
pub fn word_halves(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

// Requires `at + 2 <= out.len()`.
fn put_word(out: &mut [u32], at: usize, value: u64) -> usize {
    let halves = word_halves(value);
    out[at] = halves[0];
    out[at + 1] = halves[1];
    at + 2
}

// Requires `at + 2 * values.len() <= out.len()`.
fn put_words(values: &[u64], out: &mut [u32], at: usize) -> usize {
    let mut next = at;
    let mut i = 0;
    while i < values.len() {
        next = put_word(out, next, values[i]);
        i += 1;
    }
    next
}

// Requires `at + 2 * values.len() <= out.len()`.
fn put_usizes(values: &[usize], out: &mut [u32], at: usize) -> usize {
    let mut next = at;
    let mut i = 0;
    while i < values.len() {
        next = put_word(out, next, values[i] as u64);
        i += 1;
    }
    next
}

// Requires `at + 2 * (name.len() + 1) <= out.len()`.
fn put_name(name: &[u8], out: &mut [u32], at: usize) -> usize {
    let mut next = put_word(out, at, name.len() as u64);
    let mut i = 0;
    while i < name.len() {
        next = put_word(out, next, name[i] as u64);
        i += 1;
    }
    next
}

/// The length in `u32` halves of a layout descriptor whose fields have the given lengths: two
/// halves per word of `fill_layout_descriptor`, or `None` when it exceeds `usize::MAX`.
pub fn layout_descriptor_len(
    shape: usize,
    decomposition: usize,
    permutation: usize,
    extra: usize,
    grid: usize,
    names: [usize; 3],
) -> Option<usize> {
    let words = 14
        + shape as u128
        + decomposition as u128
        + permutation as u128
        + extra as u128
        + grid as u128
        + names[0] as u128
        + names[1] as u128
        + names[2] as u128;
    if 2 * words > usize::MAX as u128 {
        None
    } else {
        Some((2 * words) as usize)
    }
}

/// Writes the halves of a layout descriptor to `out`: the schema, layout and operation words, the
/// shape and decomposition ranks, the shape, decomposition, permutation, extra rank, extra extents
/// and process grid, the root word, the element and result sizes and alignments, then each type
/// name's length and bytes. `out` must hold exactly two halves per word; it is unchanged on `Err`.
/// Every `usize` fits a `u64` on supported targets.
#[allow(clippy::too_many_arguments)]
pub fn fill_layout_descriptor(
    shape: &[usize],
    decomposition: &[usize],
    permutation: &[usize],
    extra: &[usize],
    grid: &[usize],
    operation: u64,
    root: u64,
    layouts: [usize; 4],
    element_name: &[u8],
    result_name: &[u8],
    callback_name: &[u8],
    out: &mut [u32],
) -> Result<(), PreflightKernelError> {
    let words = 14
        + shape.len() as u128
        + decomposition.len() as u128
        + permutation.len() as u128
        + extra.len() as u128
        + grid.len() as u128
        + element_name.len() as u128
        + result_name.len() as u128
        + callback_name.len() as u128;
    if out.len() as u128 != 2 * words {
        return Err(PreflightKernelError::LengthMismatch);
    }
    let head = [
        COLLECTIVE_SCHEMA,
        LAYOUT_COLUMN_MAJOR,
        operation,
        shape.len() as u64,
        decomposition.len() as u64,
    ];
    let at = put_words(&head, out, 0);
    let at = put_usizes(shape, out, at);
    let at = put_usizes(decomposition, out, at);
    let at = put_usizes(permutation, out, at);
    let at = put_word(out, at, extra.len() as u64);
    let at = put_usizes(extra, out, at);
    let at = put_usizes(grid, out, at);
    let at = put_word(out, at, root);
    let at = put_usizes(&layouts, out, at);
    let at = put_name(element_name, out, at);
    let at = put_name(result_name, out, at);
    put_name(callback_name, out, at);
    Ok(())
}

/// The five header words of a layout descriptor: the schema, the operation, `N`, `M` and the
/// descriptor length, `u64::MAX` when the length overflowed.
pub fn descriptor_header(operation: u64, n: usize, m: usize, expected: Option<usize>) -> [u64; 5] {
    let length = match expected {
        Some(len) => len as u64,
        None => u64::MAX,
    };
    [COLLECTIVE_SCHEMA, operation, n as u64, m as u64, length]
}

/// Whether a built descriptor of `words` halves can be agreed: the length is known, the descriptor
/// has it, and MPI can count it.
pub fn descriptor_ready(words: usize, expected: Option<usize>) -> bool {
    match expected {
        Some(len) => words == len && len <= COUNT_MAX,
        None => false,
    }
}

/// The length in halves of a combined descriptor: two per neutral byte, then each input's length,
/// or `None` on overflow.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn descriptor_total(neutral_bytes: usize, lengths: &[usize]) -> Option<usize> {
    let mut total = match neutral_bytes.checked_mul(2) {
        Some(total) => total,
        None => return None,
    };
    let mut i = 0;
    while i < lengths.len() {
        total = match total.checked_add(lengths[i]) {
            Some(total) => total,
            None => return None,
        };
        i += 1;
    }
    Some(total)
}

/// The global element count `extra_count * global_len`, or `None` on overflow.
pub fn global_count(extra_count: usize, global_len: usize) -> Option<usize> {
    extra_count.checked_mul(global_len)
}

/// True when `left` and `right` have the same length and equal `i32` lanes.
#[inline]
pub fn slices_equal_i32(left: &[i32], right: &[i32]) -> bool {
    left == right
}

/// True when `left` and `right` have the same length and equal `u32` lanes.
#[inline]
pub fn slices_equal_u32(left: &[u32], right: &[u32]) -> bool {
    left == right
}

/// How `prepare_map_reduce_many` resolves its four-word `[ok, expected]` MAX reduction.
pub enum ManyLengthOutcome {
    Proceed,
    LocalFailed,
    PeerFailed,
    LengthMismatch,
}

/// The `[ok, expected]` pair a rank sends to `prepare_map_reduce_many`'s four-word MAX.
#[inline]
pub fn many_length_words(expected: Option<usize>) -> [u64; 2] {
    match expected {
        Some(len) => [1, len as u64],
        None => [0, 0],
    }
}

/// Decides `prepare_map_reduce_many`'s combined success and descriptor-length reduction.
#[inline]
pub fn many_length_outcome(local_ok: bool, min: [u64; 2], max: [u64; 2]) -> ManyLengthOutcome {
    if min[0] == 0 {
        if local_ok {
            ManyLengthOutcome::PeerFailed
        } else {
            ManyLengthOutcome::LocalFailed
        }
    } else if min[1] != max[1] {
        ManyLengthOutcome::LengthMismatch
    } else {
        ManyLengthOutcome::Proceed
    }
}

/// Number of `chunk_size`-word chunks covering `len` words (`0` when `len == 0` or `chunk_size == 0`).
#[inline]
pub fn word_chunk_count(len: usize, chunk_size: usize) -> usize {
    if len == 0 || chunk_size == 0 {
        0
    } else {
        (len - 1) / chunk_size + 1
    }
}

/// Inclusive start and exclusive end of `chunk` in `len` words split into `chunk_size`-word groups.
#[inline]
pub fn word_chunk_bounds(len: usize, chunk_size: usize, chunk: usize) -> (usize, usize) {
    let start = chunk * chunk_size;
    let remaining = len - start;
    let width = if remaining < chunk_size {
        remaining
    } else {
        chunk_size
    };
    (start, start + width)
}

/// True when `minimum` and `maximum` hold the same words.
#[inline]
pub fn words_equal(minimum: &[u64], maximum: &[u64]) -> bool {
    minimum == maximum
}
