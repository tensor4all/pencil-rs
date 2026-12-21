//! Small collective-preflight helpers for callers coordinating local work.

use mpi::collective::{CommunicatorCollectives, SystemOperation};

use crate::{MpiTopology, preflight_kernel, transpose::collective_valid};

/// Words in the fixed header agreed before any variable-length metadata.
pub(crate) const HEADER_WORDS: usize = 5;

/// Words per exchange for descriptor and sign agreement.
pub(crate) const WORD_CHUNK: usize = 64;

/// Writes `[values, !values]` into `paired` for one max all-reduce.
/// `paired` holds exactly `2 * values.len()` words.
pub(crate) fn expand_for_max(values: &[u64], paired: &mut [u64]) {
    let Ok(()) = preflight_kernel::expand_for_max(values, paired) else {
        unreachable!("validated preflight buffer lengths")
    };
}

/// Splits a max-reduced `[values, !values]` buffer into global min and max.
///
/// Each complemented word's maximum is the complement of the original word's
/// minimum, so the second half recovers the minimum exactly. `minimum` and
/// `maximum` have equal length and `reduced` exactly twice that.
pub(crate) fn split_min_max(reduced: &[u64], minimum: &mut [u64], maximum: &mut [u64]) {
    let Ok(()) = preflight_kernel::split_min_max(reduced, minimum, maximum) else {
        unreachable!("validated preflight buffer lengths")
    };
}

/// Agrees one fixed five-word header across `comm`.
///
/// This fixed exchange is shared by the crate's transpose, spatial-remap, and
/// reduction protocols. Do not turn it into per-word scalar reductions: a rank
/// may be entering a different checked API, and the MPI collective count and
/// order must still match while that mismatch is reported. It is one max
/// reduction over `[header, !header]`; `pencil-fft` keeps its own identical copy
/// of this protocol.
pub(crate) fn agree_header<C: CommunicatorCollectives>(
    comm: &C,
    header: [u64; HEADER_WORDS],
) -> bool {
    let mut paired = [0u64; 2 * HEADER_WORDS];
    let mut reduced = [0u64; 2 * HEADER_WORDS];
    expand_for_max(&header, &mut paired);
    comm.all_reduce_into(&paired[..], &mut reduced[..], SystemOperation::max());
    let mut minimum = [0u64; HEADER_WORDS];
    let mut maximum = [0u64; HEADER_WORDS];
    split_min_max(&reduced, &mut minimum, &mut maximum);
    minimum == maximum
}

/// Agrees `words` across `comm` with one MIN and one MAX all-reduce per
/// `CHUNK`-word group. Returns whether every word matched on every rank.
///
/// The grouping is explicit so each caller keeps its established collective
/// sequence. Descriptors and signs use [`WORD_CHUNK`]; scalar and fixed-size
/// metadata agree their whole slice in one group. This deliberately keeps the
/// original spatial-remap MIN-then-MAX protocol: replacing a pair by one
/// `[words, !words]` MAX exchange would halve the reduction count.
pub(crate) fn agree_words<C: CommunicatorCollectives, const CHUNK: usize>(
    comm: &C,
    words: &[u64],
) -> bool {
    debug_assert!(CHUNK > 0);
    let mut equal = true;
    for chunk in words.chunks(CHUNK) {
        let mut minimum = [0u64; CHUNK];
        let mut maximum = [0u64; CHUNK];
        comm.all_reduce_into(chunk, &mut minimum[..chunk.len()], SystemOperation::min());
        comm.all_reduce_into(chunk, &mut maximum[..chunk.len()], SystemOperation::max());
        equal &= minimum[..chunk.len()] == maximum[..chunk.len()];
    }
    equal
}

/// Agrees only success, preserving a local error or returning `peer_error`.
/// Call after descriptor agreement and local preparation, before payload writes.
pub(crate) fn agree_preflight<C: CommunicatorCollectives, T, E>(
    comm: &C,
    local: Result<T, E>,
    peer_error: E,
) -> Result<T, E> {
    if collective_valid(comm, local.is_ok()) {
        local
    } else {
        Err(local.err().unwrap_or(peer_error))
    }
}

/// Returns whether every rank supplied the same `words`, with one MAX over
/// `[chunk, !chunk]` per `WORD_CHUNK` words. Every rank must supply the same
/// word count, agreed by a fixed header first; a mismatch never shortens the
/// collective sequence.
pub(crate) fn agree_descriptor_words<C: CommunicatorCollectives>(
    comm: &C,
    mut words: impl Iterator<Item = u64>,
) -> bool {
    let mut equal = true;
    loop {
        let mut chunk = [0u64; WORD_CHUNK];
        let mut len = 0;
        for word in words.by_ref().take(WORD_CHUNK) {
            chunk[len] = word;
            len += 1;
        }
        if len == 0 {
            return equal;
        }
        let mut paired = [0u64; 2 * WORD_CHUNK];
        let mut reduced = [0u64; 2 * WORD_CHUNK];
        expand_for_max(&chunk[..len], &mut paired[..2 * len]);
        comm.all_reduce_into(
            &paired[..2 * len],
            &mut reduced[..2 * len],
            SystemOperation::max(),
        );
        // The second half is the complement of the global minimum.
        let (maximum, complemented_minimum) = reduced[..2 * len].split_at(len);
        equal &= maximum
            .iter()
            .zip(complemented_minimum)
            .all(|(&maximum, &complemented_minimum)| maximum == !complemented_minimum);
    }
}

/// Holds the agreed prefix verdict and final stack-buffered descriptor chunk so
/// the last chunk can be fused with local preflight failure bits in one MAX.
pub(crate) struct DescriptorAgreement {
    prefix_equal: bool,
    tail: [u64; WORD_CHUNK],
    len: usize,
}

impl DescriptorAgreement {
    /// Agrees all prefix chunks of a non-empty descriptor of length `len` and
    /// retains the final non-empty chunk (1..=`WORD_CHUNK` words) for fusion.
    pub(crate) fn begin<C: CommunicatorCollectives>(
        comm: &C,
        len: usize,
        mut words: impl Iterator<Item = u64>,
    ) -> Self {
        debug_assert!(len > 0);
        // Leave one complete chunk pending even for an exact multiple of 64.
        let prefix = (len - 1) / WORD_CHUNK * WORD_CHUNK;
        let prefix_equal = agree_descriptor_words(comm, words.by_ref().take(prefix));
        let mut tail = [0u64; WORD_CHUNK];
        for (slot, word) in tail.iter_mut().zip(words) {
            *slot = word;
        }
        Self {
            prefix_equal,
            tail,
            len: len - prefix,
        }
    }

    pub(crate) fn prefix_equal(&self) -> bool {
        self.prefix_equal
    }

    pub(crate) fn tail(&self) -> &[u64] {
        &self.tail[..self.len]
    }
}

/// Compares the final descriptor chunk and reduces one preflight failure bit in
/// the same MAX all-reduce.
///
/// Descriptor mismatch always wins over preflight failure, and a local
/// preflight error wins locally over `peer_error`.
pub(crate) fn agree_descriptor_and_preflight<C: CommunicatorCollectives, T, E>(
    comm: &C,
    agreement: &DescriptorAgreement,
    local: Result<T, E>,
    mismatch_error: E,
    peer_error: E,
) -> Result<T, E> {
    let tail = agreement.tail();
    let len = tail.len();
    let count = 2 * len + 1;
    let mut wire = [0u64; 2 * WORD_CHUNK + 1];
    let mut result = [0u64; 2 * WORD_CHUNK + 1];
    wire[0] = u64::from(local.is_err());
    expand_for_max(tail, &mut wire[1..count]);
    comm.all_reduce_into(&wire[..count], &mut result[..count], SystemOperation::max());
    let (max, inverted_min) = result[1..count].split_at(len);
    if !agreement.prefix_equal() || max.iter().zip(inverted_min).any(|(&a, &b)| a != !b) {
        return Err(mismatch_error);
    }
    if result[0] != 0 {
        return Err(local.err().unwrap_or(peer_error));
    }
    local
}

/// Returns whether every rank accepted its local precondition.
///
/// This performs one reduction on the topology's Cartesian communicator. Every
/// rank must call it in the same order. A `false` result does not identify the
/// rank that rejected its precondition.
pub fn all_ranks_succeeded<const M: usize>(topology: &MpiTopology<M>, local_success: bool) -> bool {
    collective_valid(topology.communicator(), local_success)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complemented_max_reduction_recovers_min_and_max() {
        let left = [7u64, 1, u64::MAX, 0, 42];
        let right = [3u64, 9, u64::MAX - 1, 0, 7];
        let mut maximum = [0u64; HEADER_WORDS];
        let mut complemented_minimum = [0u64; HEADER_WORDS];
        for index in 0..HEADER_WORDS {
            maximum[index] = left[index].max(right[index]);
            complemented_minimum[index] = (!left[index]).max(!right[index]);
        }
        let mut reduced = [0u64; 2 * HEADER_WORDS];
        reduced[..HEADER_WORDS].copy_from_slice(&maximum);
        reduced[HEADER_WORDS..].copy_from_slice(&complemented_minimum);

        let mut minimum = [0u64; HEADER_WORDS];
        let mut maximum = [0u64; HEADER_WORDS];
        split_min_max(&reduced, &mut minimum, &mut maximum);
        for index in 0..HEADER_WORDS {
            assert_eq!(minimum[index], left[index].min(right[index]));
            assert_eq!(maximum[index], left[index].max(right[index]));
        }
    }

    #[test]
    fn expanded_buffer_holds_each_word_and_its_complement() {
        let header = [1u64, 2, 3, 4, 5];
        let mut paired = [0u64; 2 * HEADER_WORDS];
        expand_for_max(&header, &mut paired);
        assert_eq!(&paired[..HEADER_WORDS], &header);
        for index in 0..HEADER_WORDS {
            assert_eq!(paired[HEADER_WORDS + index], !header[index]);
        }
    }
}
