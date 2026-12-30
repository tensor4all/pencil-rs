//! Small collective-preflight helpers for callers coordinating local work.

use mpi::collective::{CommunicatorCollectives, SystemOperation};

use crate::{
    MpiTopology,
    preflight_kernel::{self, GateOutcome, PreflightOutcome},
    transpose::collective_valid,
};

#[cfg(test)]
thread_local! {
    static WIRE_TRACE: std::cell::RefCell<Vec<(&'static str, &'static str, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Records the operator, element type and count of an `Allreduce` this module issues.
#[cfg(test)]
fn record_wire<T>(op: SystemOperation, words: &[T]) {
    use mpi::raw::AsRaw;
    let name = if op.as_raw() == SystemOperation::max().as_raw() {
        "MAX"
    } else if op.as_raw() == SystemOperation::min().as_raw() {
        "MIN"
    } else {
        "other"
    };
    let entry = (name, std::any::type_name::<T>(), words.len());
    WIRE_TRACE.with(|trace| trace.borrow_mut().push(entry));
}

/// Words in the fixed header agreed before any variable-length metadata.
pub(crate) const HEADER_WORDS: usize = 5;

/// Words per exchange for descriptor and sign agreement.
pub(crate) const WORD_CHUNK: usize = 64;

/// Writes `[values, !values]` into `paired` (`2 * values.len()` words).
pub(crate) fn expand_for_max(values: &[u64], paired: &mut [u64]) {
    let Ok(()) = preflight_kernel::expand_for_max(values, paired) else {
        unreachable!("validated preflight buffer lengths")
    };
}

/// Splits a max-reduced `[values, !values]` slice (`2 * minimum.len()` words) into
/// global `minimum` and `maximum` via `min(x) == !max(!x)`.
pub(crate) fn split_min_max(reduced: &[u64], minimum: &mut [u64], maximum: &mut [u64]) {
    let Ok(()) = preflight_kernel::split_min_max(reduced, minimum, maximum) else {
        unreachable!("validated preflight buffer lengths")
    };
}

fn reduce_max_with_prefix<C: CommunicatorCollectives, const CAP: usize>(
    comm: &C,
    prefix: &[u64],
    values: &[u64],
    result: &mut [u64; CAP],
) -> bool {
    let count = prefix.len() + 2 * values.len();
    let mut wire = [0u64; CAP];
    wire[..prefix.len()].copy_from_slice(prefix);
    expand_for_max(values, &mut wire[prefix.len()..count]);
    let op = SystemOperation::max();
    #[cfg(test)]
    record_wire(op, &wire[..count]);
    comm.all_reduce_into(&wire[..count], &mut result[..count], op);
    let Ok(agrees) =
        preflight_kernel::paired_max_agrees(&result[prefix.len()..count], values.len())
    else {
        unreachable!("validated preflight buffer lengths")
    };
    agrees
}

/// Agrees one fixed five-word header via a single MAX over `[header, !header]`.
///
/// Shared by transpose, spatial-remap, and reduction protocols (`pencil-fft`
/// duplicates it). Never split into per-word reductions: ranks entering
/// different checked APIs must execute matching collective counts and order.
pub(crate) fn agree_header<C: CommunicatorCollectives>(
    comm: &C,
    header: [u64; HEADER_WORDS],
) -> bool {
    reduce_max_with_prefix(comm, &[], &header, &mut [0u64; 2 * HEADER_WORDS])
}

/// Agrees `words` via one MIN and one MAX all-reduce per `CHUNK`-word group.
///
/// Descriptors/signs use [`WORD_CHUNK`]; fixed metadata agrees in one group.
/// Keeps spatial-remap's two-reduction MIN-then-MAX protocol instead of a
/// single `[words, !words]` MAX so collective counts stay unchanged.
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
    match gate(comm, local.is_ok()) {
        GateOutcome::PeerFailed => Err(peer_error),
        GateOutcome::Proceed | GateOutcome::LocalFailed => local,
    }
}

/// One MIN all-reduce over every rank's `gate_word(local_ok)`.
pub(crate) fn gate<C: CommunicatorCollectives>(comm: &C, local_ok: bool) -> GateOutcome {
    let word = preflight_kernel::gate_word(local_ok);
    let mut reduced = 0i32;
    let op = SystemOperation::min();
    #[cfg(test)]
    record_wire(op, std::slice::from_ref(&word));
    comm.all_reduce_into(&word, &mut reduced, op);
    preflight_kernel::gate_outcome(local_ok, reduced)
}

/// Agrees `words` via one MAX over `[chunk, !chunk]` per [`WORD_CHUNK`] words.
/// Ranks must supply an equal word count (agreed via header first) so mismatches
/// never shorten the collective sequence.
pub(crate) fn agree_descriptor_words<C: CommunicatorCollectives>(
    comm: &C,
    mut words: impl Iterator<Item = u64>,
) -> bool {
    let mut equal = true;
    loop {
        let mut chunk = [0u64; WORD_CHUNK];
        let len = chunk
            .iter_mut()
            .zip(words.by_ref())
            .fold(0, |n, (slot, w)| {
                *slot = w;
                n + 1
            });
        if len == 0 {
            return equal;
        }
        equal &= reduce_max_with_prefix(comm, &[], &chunk[..len], &mut [0u64; 2 * WORD_CHUNK]);
    }
}

/// Buffers the final descriptor chunk for fusion with preflight bits in one MAX.
pub(crate) struct DescriptorAgreement {
    prefix_equal: bool,
    tail: [u64; WORD_CHUNK],
    len: usize,
}

impl DescriptorAgreement {
    /// Agrees prefix chunks of a `len`-word descriptor (`len > 0`), buffering the final `1..=WORD_CHUNK` words.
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

pub(crate) fn agree_descriptor_and_bits<C: CommunicatorCollectives, const BITS: usize>(
    comm: &C,
    agreement: &DescriptorAgreement,
    bits: [u64; BITS],
) -> Option<[u64; BITS]> {
    debug_assert!(BITS <= 2);
    let mut result = [0u64; 2 * WORD_CHUNK + 2];
    let tail_equal = reduce_max_with_prefix(comm, &bits, agreement.tail(), &mut result);
    (agreement.prefix_equal() && tail_equal).then(|| std::array::from_fn(|i| result[i]))
}

/// Fuses final descriptor chunk comparison and one preflight failure bit in one MAX.
/// Descriptor mismatch wins over preflight failure; local error wins over `peer_error`.
pub(crate) fn agree_descriptor_and_preflight<C: CommunicatorCollectives, T, E>(
    comm: &C,
    agreement: &DescriptorAgreement,
    local: Result<T, E>,
    mismatch_error: E,
    peer_error: E,
) -> Result<T, E> {
    let reduced = agree_descriptor_and_bits(comm, agreement, [u64::from(local.is_err())]);
    let [failed] = reduced.unwrap_or_default();
    match preflight_kernel::preflight_outcome(reduced.is_some(), failed, 0, true) {
        PreflightOutcome::DescriptorMismatch => Err(mismatch_error),
        PreflightOutcome::PreflightFailed => Err(local.err().unwrap_or(peer_error)),
        // Without a reservation bit only `Proceed` remains.
        _ => local,
    }
}

/// Performs one Cartesian-communicator reduction returning whether all ranks
/// accepted `local_success` (same call order required; `false` hides which rank failed).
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

    /// `agree_preflight` keeps a local error, reports a peer's failure and passes when every rank
    /// passes; the gate and header `Allreduce` calls match `CollectiveProtocol.Plan.gate` (`MIN`,
    /// `i32`, 1 word) and `Plan.header` (`MAX`, `u64`, 10 words).
    #[test]
    #[ignore = "run in an isolated MPI test process"]
    fn header_and_gate_wire_calls_match_the_plan() {
        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let rank0 = mpi::topology::Communicator::rank(&world) == 0;
        let size = usize::try_from(mpi::topology::Communicator::size(&world)).unwrap();
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let cart = topology.cartesian();
        WIRE_TRACE.with(|trace| trace.borrow_mut().clear());

        assert_eq!(agree_preflight(cart, Ok::<u8, u8>(5), 9), Ok(5));
        let local = if rank0 { Err(3) } else { Ok(5) };
        let expected = if rank0 { Err(3) } else { Err(9) };
        assert_eq!(agree_preflight(cart, local, 9), expected);
        assert!(agree_header(cart, [4, 1, 2, 1, 9]));
        assert_eq!(
            agree_header(cart, [4, u64::from(rank0), 2, 1, 9]),
            size == 1
        );
        assert!(collective_valid(cart, true));

        let gate = ("MIN", "i32", 1);
        let header = ("MAX", "u64", 2 * HEADER_WORDS);
        let trace = WIRE_TRACE.with(|trace| trace.take());
        assert_eq!(trace, [gate, gate, header, header, gate]);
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
