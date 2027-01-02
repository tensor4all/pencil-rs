//! Small collective-preflight helpers for callers coordinating local work.

use mpi::{
    collective::{CommunicatorCollectives, SystemOperation},
    datatype::Equivalence,
};

use crate::{
    MpiTopology,
    preflight_kernel::{self, GateOutcome, PreflightOutcome},
    transpose::collective_valid,
};

#[cfg(test)]
pub(crate) type WireCall = (&'static str, &'static str, usize, mpi::ffi::MPI_Comm);

#[cfg(test)]
pub(crate) type ProtocolWireCall = (
    &'static str,
    &'static str,
    &'static str,
    Option<usize>,
    mpi::ffi::MPI_Comm,
);

#[cfg(test)]
thread_local! {
    static WIRE_TRACE: std::cell::RefCell<Vec<WireCall>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static PROTOCOL_TRACE: std::cell::RefCell<Vec<crate::alltoallv_transpose::AllToAllvStage>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static HEADER_KEYS: std::cell::RefCell<Vec<(u64, u64, mpi::ffi::MPI_Comm)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static FAIL_NEXT_COLLECTIVE_RESERVE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static FAIL_REMAP_RESERVE_STAGE: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_fail_next_collective_reserve(fail: bool) {
    FAIL_NEXT_COLLECTIVE_RESERVE.with(|flag| flag.set(fail));
}

#[cfg(test)]
pub(crate) fn take_fail_next_collective_reserve() -> bool {
    FAIL_NEXT_COLLECTIVE_RESERVE.with(|flag| flag.replace(false))
}

#[cfg(test)]
pub(crate) fn set_fail_remap_reserve_stage(stage: Option<&'static str>) {
    FAIL_REMAP_RESERVE_STAGE.with(|cell| cell.set(stage));
}

#[cfg(test)]
pub(crate) fn take_fail_remap_reserve_stage(stage: &'static str) -> bool {
    FAIL_REMAP_RESERVE_STAGE.with(|cell| {
        if cell.get() == Some(stage) {
            cell.set(None);
            true
        } else {
            false
        }
    })
}

#[cfg(test)]
pub(crate) fn record_protocol_wire_call(
    kind: &'static str,
    op: &'static str,
    dtype: &'static str,
    count: Option<usize>,
    comm: mpi::ffi::MPI_Comm,
) {
    record_protocol_stage(crate::alltoallv_transpose::AllToAllvStage::Wire((
        kind, op, dtype, count, comm,
    )));
}

#[cfg(test)]
pub(crate) fn record_protocol_stage(stage: crate::alltoallv_transpose::AllToAllvStage) {
    PROTOCOL_TRACE.with(|trace| trace.borrow_mut().push(stage));
}

#[cfg(test)]
pub(crate) fn take_protocol_trace() -> Vec<crate::alltoallv_transpose::AllToAllvStage> {
    PROTOCOL_TRACE.with(|trace| trace.take())
}

#[cfg(test)]
pub(crate) fn take_protocol_wire_trace() -> Vec<ProtocolWireCall> {
    use crate::alltoallv_transpose::AllToAllvStage;
    take_protocol_trace()
        .into_iter()
        .filter_map(|event| match event {
            AllToAllvStage::Wire(call) => Some(call),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn take_header_keys() -> Vec<(u64, u64, mpi::ffi::MPI_Comm)> {
    HEADER_KEYS.with(|keys| keys.take())
}

#[cfg(test)]
pub(crate) fn take_wire_trace() -> Vec<WireCall> {
    WIRE_TRACE.with(|trace| trace.take())
}

/// Issues every `Allreduce` routed through preflight; test builds record its operator, element
/// type, count and communicator at the call itself.
#[inline]
pub(crate) fn all_reduce<C: CommunicatorCollectives, T: Equivalence>(
    comm: &C,
    send: &[T],
    receive: &mut [T],
    op: SystemOperation,
) {
    #[cfg(test)]
    {
        use mpi::raw::AsRaw;
        let name = if op.as_raw() == SystemOperation::max().as_raw() {
            "MAX"
        } else if op.as_raw() == SystemOperation::min().as_raw() {
            "MIN"
        } else if op.as_raw() == SystemOperation::sum().as_raw() {
            "SUM"
        } else {
            "other"
        };
        let dtype = std::any::type_name::<T>();
        let call = (name, dtype, send.len(), comm.as_raw());
        WIRE_TRACE.with(|trace| trace.borrow_mut().push(call));
        record_protocol_wire_call("Allreduce", name, dtype, Some(send.len()), comm.as_raw());
    }
    comm.all_reduce_into(send, receive, op);
}

/// Issues an `Allgather` routed through preflight; test builds record the element type, total
/// receive-buffer length (`k * per_sender_count`, not MPI's per-sender receive count), and
/// communicator at the call itself.
#[inline]
pub(crate) fn all_gather<C: CommunicatorCollectives, T: Equivalence>(
    comm: &C,
    send: &T,
    receive: &mut [T],
) {
    #[cfg(test)]
    {
        let dtype = std::any::type_name::<T>();
        let call = ("ALLGATHER", dtype, receive.len(), comm.as_raw());
        WIRE_TRACE.with(|trace| trace.borrow_mut().push(call));
        record_protocol_wire_call("Allgather", "-", dtype, Some(1), comm.as_raw());
    }
    comm.all_gather_into(send, receive);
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
    all_reduce(
        comm,
        &wire[..count],
        &mut result[..count],
        SystemOperation::max(),
    );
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
    #[cfg(test)]
    {
        HEADER_KEYS.with(|keys| {
            keys.borrow_mut()
                .push((header[0], header[1], comm.as_raw()))
        });
    }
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
    let chunks = preflight_kernel::word_chunk_count(words.len(), CHUNK);
    let mut chunk_index = 0;
    while chunk_index < chunks {
        let (start, end) = preflight_kernel::word_chunk_bounds(words.len(), CHUNK, chunk_index);
        let chunk = &words[start..end];
        let mut minimum = [0u64; CHUNK];
        let mut maximum = [0u64; CHUNK];
        all_reduce(
            comm,
            chunk,
            &mut minimum[..chunk.len()],
            SystemOperation::min(),
        );
        all_reduce(
            comm,
            chunk,
            &mut maximum[..chunk.len()],
            SystemOperation::max(),
        );
        equal &= preflight_kernel::words_equal(&minimum[..chunk.len()], &maximum[..chunk.len()]);
        chunk_index += 1;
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
#[inline]
pub(crate) fn gate<C: CommunicatorCollectives>(comm: &C, local_ok: bool) -> GateOutcome {
    let word = [preflight_kernel::gate_word(local_ok)];
    let mut reduced = [0i32];
    all_reduce(comm, &word, &mut reduced, SystemOperation::min());
    preflight_kernel::gate_outcome(local_ok, reduced[0])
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

    const GATE: (&str, &str, usize) = ("MIN", "i32", 1);
    const HEADER: (&str, &str, usize) = ("MAX", "u64", 2 * HEADER_WORDS);

    fn take_trace() -> Vec<WireCall> {
        take_wire_trace()
    }

    fn on(call: (&'static str, &'static str, usize), comm: mpi::ffi::MPI_Comm) -> WireCall {
        (call.0, call.1, call.2, comm)
    }

    /// The `CollectiveProtocol.Plan.header` / `Plan.gate` subsequence of a recorded trace.
    fn header_and_gates(trace: Vec<WireCall>) -> Vec<WireCall> {
        trace
            .into_iter()
            .filter(|&(op, dtype, count, _)| [GATE, HEADER].contains(&(op, dtype, count)))
            .collect()
    }

    /// Production entries issue the header (`MAX`, `u64`, 10) and gate (`MIN`, `i32`, 1) calls of
    /// `CollectiveProtocol.Plan`, recorded where `all_reduce` calls MPI: `SpatialRemapPlan::prepare`
    /// and `global_sum` (`prepare_layout`) give the header/gate subsequence of `Plan.trace` for
    /// `.prepare` and `.sum` (integer path) on the Cartesian communicator, and only the header when
    /// it is rejected (`Plan.fails "header"`). `MpiTopology::collective_result` gates the
    /// communicator its caller passes, and `agree_preflight` keeps a local error, reports a peer's
    /// failure and passes when every rank passes.
    #[test]
    #[ignore = "run in an isolated MPI test process"]
    fn header_and_gate_wire_calls_match_the_plan() {
        use crate::{
            CollectiveError, ExtraShape, Pencil, PencilArray, SpatialRemapError, SpatialRemapPlan,
            TopologyError, global_max, global_sum,
        };
        use mpi::{raw::AsRaw, topology::Communicator};
        use std::sync::Arc;

        let source_text = include_str!("preflight.rs");
        assert_eq!(
            source_text.matches(concat!("all_reduce", "_into(")).count(),
            1
        );
        assert_eq!(
            source_text.matches(concat!("all_gather", "_into(")).count(),
            1
        );
        assert_eq!(
            include_str!("topology.rs")
                .matches(concat!("all_reduce", "_into("))
                .count(),
            0
        );

        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let size = usize::try_from(world.size()).unwrap();
        let rank0 = world.rank() == 0;
        let world_raw = world.as_raw();
        let world_gate = on(GATE, world_raw);
        let world_dim_min = ("MIN", "u64", 1, world_raw);
        let world_dim_max = ("MAX", "u64", 1, world_raw);
        let world_grid_min = ("MIN", "i32", 2, world_raw);
        let world_grid_max = ("MAX", "i32", 2, world_raw);

        take_trace();
        let topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
        let cart = topology.communicator().as_raw();
        let (header, gate) = (on(HEADER, cart), on(GATE, cart));
        assert_eq!(
            take_trace(),
            [
                world_dim_min,
                world_dim_max,
                world_gate,
                world_grid_min,
                world_grid_max,
                world_gate,
                gate,
                gate,
                gate,
                gate,
                gate,
            ]
        );
        let comm = topology.communicator();
        assert_eq!(agree_preflight(comm, Ok::<u8, u8>(5), 9), Ok(5));
        let local = if rank0 { Err(3) } else { Ok(5) };
        let expected = if rank0 { Err(3) } else { Err(9) };
        assert_eq!(agree_preflight(comm, local, 9), expected);
        assert_eq!(take_trace(), [gate, gate]);
        let grid = if rank0 { [0, size] } else { [1, size] };
        let rejected = MpiTopology::<2>::new(&world, grid).map(|_| ());
        let error = if rank0 {
            TopologyError::ZeroExtent { axis: 0 }
        } else {
            TopologyError::CollectivePreconditionFailed
        };
        assert_eq!(rejected, Err(error));
        assert_eq!(take_trace(), [world_dim_min, world_dim_max, world_gate]);

        let pencil = || Pencil::<3, 2>::new(Arc::clone(&topology), [4, 5, 6], [1, 2]).unwrap();
        let (source, destination) = (pencil(), pencil());
        let flat = Pencil::<2, 2>::new(Arc::clone(&topology), [5, 7], [0, 1]).unwrap();
        let ints = PencilArray::from_elem(Arc::clone(&flat), ExtraShape::scalar(), 1_i64).unwrap();
        let prepare3 = || {
            SpatialRemapPlan::<f64, 3, 2>::prepare(
                Arc::clone(&source),
                Arc::clone(&destination),
                ExtraShape::scalar(),
                [1; 3],
                [0; 3],
                0.0,
            )
        };
        take_trace();

        assert!(prepare3().is_ok());
        let mut plan = vec![header];
        plan.extend([gate; 16]);
        assert_eq!(header_and_gates(take_trace()), plan);
        assert_eq!(global_sum(&ints.view()), Ok(35));
        assert_eq!(
            header_and_gates(take_trace()),
            [header, gate, gate, gate, gate]
        );

        if size > 1 {
            if rank0 {
                let prepared = SpatialRemapPlan::<f64, 2, 2>::prepare(
                    Arc::clone(&flat),
                    Arc::clone(&flat),
                    ExtraShape::scalar(),
                    [1; 2],
                    [0; 2],
                    0.0,
                );
                assert!(matches!(
                    prepared,
                    Err(SpatialRemapError::CollectiveDescriptorMismatch)
                ));
                let sum = global_sum(&ints.view());
                assert_eq!(sum, Err(CollectiveError::CollectiveDescriptorMismatch));
            } else {
                assert!(matches!(
                    prepare3(),
                    Err(SpatialRemapError::CollectiveDescriptorMismatch)
                ));
                let max = global_max(&ints.view());
                assert_eq!(max, Err(CollectiveError::CollectiveDescriptorMismatch));
            }
            assert_eq!(take_trace(), [header, header]);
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
