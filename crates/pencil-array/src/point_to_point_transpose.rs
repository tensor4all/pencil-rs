use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

#[cfg(test)]
thread_local! {
    pub(crate) static POST_TRACE: std::cell::RefCell<Vec<(bool, i32)>> = const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static FAIL_RESERVATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EVENT_TRACE: std::cell::RefCell<Vec<&'static str>> =
        const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static SEND_TRACE: std::cell::RefCell<Vec<(i32, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static WAIT_TRACE: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn test_trace_start() {
    EVENT_TRACE.with(|trace| trace.borrow_mut().clear());
}

#[cfg(test)]
pub(crate) fn test_trace_event(event: &'static str) {
    EVENT_TRACE.with(|trace| trace.borrow_mut().push(event));
}

#[cfg(test)]
pub(crate) fn test_trace_finish() -> Vec<&'static str> {
    EVENT_TRACE.with(|trace| std::mem::take(&mut *trace.borrow_mut()))
}

use mpi::{collective::SystemOperation, datatype::Equivalence, request::scope, traits::*};

use crate::{
    ExtraShape, ManyPencilArray, Pencil, PencilArrayView, PencilArrayViewMut,
    preflight::{WORD_CHUNK, expand_for_max},
    transpose::{
        CommunicationMode, OverlapError, POINT_TO_POINT_RESERVED_TAG, PreparedExchange,
        TransposeError, TransposePlanCore, TransposeTiming, TransposeWorkspace,
        TransposeWorkspaceRequirements, agree_descriptor_words, checked_execute_words,
        copy_self_region, finish_in_place, pack_source, prepare_in_place, timed, timed_total,
        unpack_destination, unpack_in_place,
    },
};

/// A checked distributed transpose using nonblocking point-to-point messages.
///
/// [`Self::new`], [`Self::execute_views`], and [`Self::execute_in_place`] are
/// collective on the source topology's Cartesian communicator. Every rank must
/// use the same source communicator context, API, order, `T`, and correct
/// [`Equivalence`](mpi::datatype::Equivalence) implementation. The source and
/// destination pencils must share that topology object and global shape and
/// differ in exactly one ordered decomposition position. Descriptor checks
/// catch common mismatches, but cannot prove type identity, the correctness of
/// an unsafe `Equivalence` implementation, or communicator/collective-order
/// correctness.
///
/// [`Self::workspace_requirements`] and [`TransposeWorkspace::from_vecs`] are
/// noncollective local operations. Requirements and workspace checks use
/// initialized `len`, not capacity. Each peer message count must fit
/// `mpi::Count`. Displacements, segment ends, offsets, and total lengths use
/// checked `usize` arithmetic and need not fit `mpi::Count`. Execution validates
/// all segments and source/destination/workspace lengths before any payload
/// request is posted. Ordinary descriptor or preflight errors leave
/// the source, destination, and workspace unchanged. `execute_views` preserves
/// its source on success and writes the destination view from the received data.
/// `execute_in_place` replaces the active layout and its data on success; it
/// writes only the destination prefix, preserving any excess registered
/// storage tail. Its ordinary errors leave the array state, active data, and
/// workspace unchanged. Exact source/destination extra-shape agreement,
/// initialized workspace lengths, checked counts and offsets, and the
/// registered in-place layouts are required before payload communication.
///
/// Payloads use the changed-axis subcommunicator owned by the topology and the
/// fixed internal `POINT_TO_POINT_RESERVED_TAG` (`0x5054`). That context and
/// tag are not a per-operation namespace: callers must not overlap unfinished
/// transposes on the same context. Before packing, the implementation reserves
/// all request slots and agrees that reservation succeeded on every Cartesian
/// rank. It posts all nonzero remote receives before any send and completes
/// all requests before returning. Views copy the local segment directly.
/// In-place execution packs it before communication and unpacks it from the
/// send buffer, without posting either local request.
/// Ordinary and timed in-place calls mark the array `Poisoned` only after
/// the request scope ends. The callback variant does so after reservation
/// agreement, before packing, and commits only on collective success.
/// `mpi::request::scope` may abort the process if it exits with unfinished
/// requests, including while unwinding an arbitrary panic. MPI failures,
/// arbitrary panics, and process loss do not
/// guarantee that a `Result` is recovered or that storage remains unchanged.
///
#[derive(Debug)]
pub struct PointToPointTransposePlan<const N: usize, const M: usize> {
    core: TransposePlanCore<N, M>,
}

impl<const N: usize, const M: usize> PointToPointTransposePlan<N, M> {
    /// Collectively validates and constructs a point-to-point transpose plan.
    ///
    /// All ranks must call this method in the same order on the same source
    /// communicator context. It validates the same topology, global-shape, and
    /// exactly-one-decomposition-change contract as Alltoallv before returning.
    pub fn new(
        source: Arc<Pencil<N, M>>,
        destination: Arc<Pencil<N, M>>,
    ) -> Result<Self, TransposeError> {
        Ok(Self {
            core: TransposePlanCore::new(source, destination, CommunicationMode::PointToPoint)?,
        })
    }

    /// Returns the initialized workspace lengths required for `extra_shape`.
    ///
    /// This method is noncollective and does not call MPI or allocate storage.
    /// The result is local to the calling rank; use initialized workspace
    /// `len` values at least as large as the returned send and receive lengths.
    /// Each peer message count is checked against `mpi::Count`; segment ends and
    /// total lengths use checked `usize` arithmetic. The returned lengths may
    /// exceed `mpi::Count::MAX`.
    pub fn workspace_requirements(
        &self,
        extra_shape: &ExtraShape,
    ) -> Result<TransposeWorkspaceRequirements, TransposeError> {
        self.core.workspace_requirements(extra_shape)
    }

    /// Executes the transpose with all receives posted before all sends.
    ///
    /// Every rank must call this method in the same order on the same source
    /// communicator context, with the same `T` and a correct `Equivalence`
    /// implementation. The source is preserved and the destination receives the
    /// transposed physical buffer on success. Ordinary descriptor or preflight
    /// errors are returned on all ranks before packing or posting any request;
    /// the source, destination, and workspace are unchanged on those paths.
    /// Workspace vectors are used only through initialized prefixes and are
    /// never resized or reallocated. Each peer message count must fit
    /// `mpi::Count`. Displacements, segment ends, and total lengths use checked
    /// `usize` arithmetic, and every segment must lie within its required
    /// initialized prefix. These displacements, segment ends, and total lengths
    /// need not fit `mpi::Count`. The source and destination views must have
    /// exactly equal extra shapes. All requests
    /// are waited before this method returns; the fixed `0x5054` tag must not be
    /// used for another unfinished transpose on the same topology context.
    /// After a request is posted, MPI failure, arbitrary panic, or process loss
    /// does not guarantee a recovered `Result` or unchanged destination.
    pub fn execute_views<T>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        destination: PencilArrayViewMut<'_, T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
    ) -> Result<(), TransposeError>
    where
        T: Equivalence + Copy,
    {
        self.execute_views_impl(
            source,
            destination,
            workspace,
            CommunicationMode::PointToPoint.views_operation(),
            None,
        )
    }

    /// Executes `execute_views` and returns wall-clock timings for its local phases.
    pub fn execute_views_with_timing<T>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        destination: PencilArrayViewMut<'_, T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
    ) -> Result<TransposeTiming, TransposeError>
    where
        T: Equivalence + Copy,
    {
        timed_total(|timing| {
            self.execute_views_impl(
                source,
                destination,
                workspace,
                CommunicationMode::PointToPoint.timed_views_operation(),
                timing,
            )
        })
    }

    fn copy_self_and_unpack<T: Copy>(
        &self,
        source: &[T],
        destination: &mut [T],
        receive_buffer: &[T],
        extra_count: usize,
    ) {
        let self_peer = self.core.self_peer();
        copy_self_region(
            self_peer,
            self.core.source().as_ref(),
            source,
            self.core.destination().as_ref(),
            destination,
            extra_count,
        );
        unpack_destination(
            self.core.peers(),
            Some(self_peer.peer_coordinate),
            self.core.destination().as_ref(),
            destination,
            receive_buffer,
            extra_count,
        );
    }

    /// Execution body shared by [`Self::execute_views`] and its timed variant.
    /// The operation word keeps their operation IDs distinct; a `None` timing
    /// sink leaves every clock unread.
    fn execute_views_impl<T>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        mut destination: PencilArrayViewMut<'_, T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        operation: u64,
        mut timing: Option<&mut TransposeTiming>,
    ) -> Result<(), TransposeError>
    where
        T: Equivalence + Copy,
    {
        let agreement =
            self.begin_agreement::<T>(source.extra_shape(), destination.extra_shape(), operation)?;

        let extra_count = source.extra_shape().element_count();
        let prepared = execute_point_to_point_exchange(
            &self.core,
            source.as_slice(),
            self.core
                .prepare_execution(&source, &destination, workspace),
            workspace,
            &agreement,
            timing.as_deref_mut(),
            true,
        )?;

        timed(timing.as_mut().map(|t| &mut t.unpack), || {
            self.copy_self_and_unpack(
                source.as_slice(),
                destination.as_mut_slice(),
                &workspace.receive_buffer[..prepared.requirements.receive_len],
                extra_count,
            );
        });
        Ok(())
    }

    /// Runs a local callback after receive completion and unpacking, before send waits.
    /// Callback errors are agreed across the Cartesian communicator. Panics drain
    /// sends and are agreed before the origin resumes unwinding and peers return
    /// `OverlapError::PeerPanicked`. The callback must not call MPI.
    pub fn execute_views_with_callback<T, F, E>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        mut destination: PencilArrayViewMut<'_, T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        callback: F,
    ) -> Result<(), OverlapError<E>>
    where
        T: Equivalence + Copy,
        F: FnOnce(&mut [T]) -> Result<(), E>,
        E: std::fmt::Debug,
    {
        let agreement = self.begin_agreement::<T>(
            source.extra_shape(),
            destination.extra_shape(),
            CommunicationMode::PointToPoint.callback_operation(),
        )?;
        let extra_count = source.extra_shape().element_count();
        execute_point_to_point_exchange_callback(
            &self.core,
            self.core
                .prepare_execution(&source, &destination, workspace)
                .map_err(OverlapError::Transpose),
            workspace,
            &agreement,
            |prepared, send_buffer| {
                pack_source(
                    self.core.peers(),
                    Some(self.core.self_peer().peer_coordinate),
                    self.core.source().as_ref(),
                    source.as_slice(),
                    send_buffer,
                    prepared.requirements.send_len,
                    extra_count,
                );
            },
            |_, receive_buffer| {
                self.copy_self_and_unpack(
                    source.as_slice(),
                    destination.as_mut_slice(),
                    receive_buffer,
                    extra_count,
                );
                #[cfg(test)]
                test_trace_event("unpack");
                callback(destination.as_mut_slice())
            },
        )
    }

    /// Executes the in-place transpose, then runs a callback on the destination.
    ///
    /// The array is poisoned before the destination is unpacked. It is committed
    /// only when the callback succeeds on every rank; callback errors leave it
    /// poisoned and peers report `PeerCallbackFailed`. A callback panic drains
    /// sends before the origin resumes unwinding.
    pub fn execute_in_place_with_callback<T, F, E>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        callback: F,
    ) -> Result<(), OverlapError<E>>
    where
        T: Equivalence + Copy,
        F: FnOnce(&mut [T]) -> Result<(), E>,
        E: std::fmt::Debug,
    {
        let agreement = self.begin_agreement::<T>(
            array.extra_shape(),
            array.extra_shape(),
            CommunicationMode::PointToPoint.callback_in_place_operation(),
        )?;
        let extra_count = array.extra_shape().element_count();
        let (destination_index, exchange) = match prepare_in_place(&self.core, array, workspace) {
            Ok(prepared) => (Some(prepared.destination_index), Ok(prepared.exchange)),
            Err(error) => (None, Err(OverlapError::Transpose(error))),
        };
        // The transport reserves and agrees before invoking pack. Delay poisoning
        // until then so reservation failure is still an atomic preflight failure.
        let guard_cell = std::cell::RefCell::new(None);
        let result = execute_point_to_point_exchange_callback(
            &self.core,
            exchange,
            workspace,
            &agreement,
            |prepared, send_buffer| {
                let mut guard = array
                    .begin_in_place_write()
                    .expect("in-place callback preflight validated active state");
                pack_source(
                    self.core.peers(),
                    None,
                    self.core.source().as_ref(),
                    guard.storage_mut(),
                    send_buffer,
                    prepared.requirements.send_len,
                    extra_count,
                );
                *guard_cell.borrow_mut() = Some(guard);
            },
            |send_buffer, receive_buffer| {
                let mut guard = guard_cell.borrow_mut();
                let destination = &mut guard.as_mut().expect("packing created guard").storage_mut()
                    [..receive_buffer.len()];
                unpack_in_place(
                    &self.core,
                    destination,
                    send_buffer,
                    receive_buffer,
                    extra_count,
                );
                #[cfg(test)]
                test_trace_event("unpack");
                callback(destination)
            },
        );
        if result.is_ok() {
            let destination_index =
                destination_index.expect("agreed in-place preflight has a destination layout");
            guard_cell
                .into_inner()
                .expect("successful callback created guard")
                .commit(destination_index)
                .map_err(|error| OverlapError::Transpose(error.into()))?;
        }
        result
    }

    /// Executes the transpose by replacing the active layout in shared storage.
    ///
    /// The count and buffer limits of [`Self::execute_views`] also apply.
    ///
    /// Every rank must call this method in the same order on the same source
    /// communicator context with the same `T` and a correct `Equivalence`
    /// implementation. The active layout must match the plan's source, the
    /// destination must be registered in the array, and the extra shape must be
    /// identical on every rank. Descriptor and ordinary preflight errors are
    /// agreed before packing or posting any request, leaving the array state,
    /// active data, and workspace unchanged. On success, the source remains
    /// valid through packing and communication; after the request scope has
    /// ended, the array is marked `Poisoned`, the destination prefix is
    /// unpacked, and the destination layout is committed. Any unused storage
    /// tail is preserved. MPI failures, arbitrary panics, and process loss do
    /// not guarantee a recovered `Result` or unchanged storage.
    pub fn execute_in_place<T>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
    ) -> Result<(), TransposeError>
    where
        T: Equivalence + Copy,
    {
        self.execute_in_place_impl(
            array,
            workspace,
            CommunicationMode::PointToPoint.in_place_operation(),
            None,
        )
    }

    /// Executes the in-place transpose and reports local phase timings.
    pub fn execute_in_place_with_timing<T>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
    ) -> Result<TransposeTiming, TransposeError>
    where
        T: Equivalence + Copy,
    {
        timed_total(|timing| {
            self.execute_in_place_impl(
                array,
                workspace,
                CommunicationMode::PointToPoint.timed_in_place_operation(),
                timing,
            )
        })
    }

    /// Execution body shared by [`Self::execute_in_place`] and its timed
    /// variant. The operation word keeps their operation IDs distinct; a `None`
    /// timing sink leaves every clock unread.
    fn execute_in_place_impl<T>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        operation: u64,
        mut timing: Option<&mut TransposeTiming>,
    ) -> Result<(), TransposeError>
    where
        T: Equivalence + Copy,
    {
        let agreement =
            self.begin_agreement::<T>(array.extra_shape(), array.extra_shape(), operation)?;
        let extra_count = array.extra_shape().element_count();
        let (destination_index, exchange) = match prepare_in_place(&self.core, array, workspace) {
            Ok(prepared) => (Some(prepared.destination_index), Ok(prepared.exchange)),
            Err(error) => (None, Err(error)),
        };
        let exchange = match exchange {
            Ok(exchange) => {
                let source = array
                    .active_view()
                    .expect("collective in-place preflight validated the active source");
                execute_point_to_point_exchange(
                    &self.core,
                    source.as_slice(),
                    Ok(exchange),
                    workspace,
                    &agreement,
                    timing.as_deref_mut(),
                    false,
                )
            }
            // A failed preflight cannot pack; agreement returns before this
            // empty slice would be read.
            Err(error) => execute_point_to_point_exchange(
                &self.core,
                &[],
                Err(error),
                workspace,
                &agreement,
                timing.as_deref_mut(),
                false,
            ),
        }?;
        timed(timing.as_mut().map(|t| &mut t.unpack), || {
            finish_in_place(
                &self.core,
                array,
                destination_index.expect("agreed in-place preflight has a destination layout"),
                &exchange,
                workspace,
                extra_count,
            );
        });
        Ok(())
    }

    fn begin_agreement<T: Equivalence>(
        &self,
        source: &ExtraShape,
        destination: &ExtraShape,
        operation: u64,
    ) -> Result<Agreement, TransposeError> {
        let comm = self.core.source().topology().cartesian();
        let (len, words) =
            checked_execute_words::<_, T, N, M>(&self.core, comm, source, destination, operation)?;
        Ok(Agreement::begin(comm, source.element_count(), len, words))
    }
}

pub(crate) struct Agreement {
    pub(crate) extra_count: usize,
    prefix_equal: bool,
    tail: [u64; WORD_CHUNK],
    len: usize,
}

impl Agreement {
    pub(crate) fn begin<C: CommunicatorCollectives>(
        comm: &C,
        extra_count: usize,
        len: usize,
        mut words: impl Iterator<Item = u64>,
    ) -> Self {
        // Every execution descriptor starts with schema and operation words.
        // Leave one complete chunk pending even for an exact multiple of 64.
        let prefix = (len - 1) / WORD_CHUNK * WORD_CHUNK;
        let prefix_equal = agree_descriptor_words(comm, words.by_ref().take(prefix));
        let mut tail = [0; WORD_CHUNK];
        for (i, word) in words.enumerate() {
            tail[i] = word;
        }
        Self {
            extra_count,
            prefix_equal,
            tail,
            len: len - prefix,
        }
    }
}

/// Compare the last chunk and reduce two failure bits in the same MAX.
///
/// A descriptor mismatch always wins. Otherwise a local preflight error wins
/// locally and skips reservation. `peer_error` is returned when a
/// peer failed; `local_reservation_error` when this rank could not reserve.
pub(crate) fn agree_preflight_and_reservation<
    C: CommunicatorCollectives,
    T,
    E: From<TransposeError>,
>(
    comm: &C,
    agreement: &Agreement,
    local: Result<T, E>,
    reserved: bool,
    peer_error: E,
    local_reservation_error: E,
) -> Result<T, E> {
    let preflight_ok = local.is_ok();
    let reservation_ok = preflight_ok && reserved;
    let len = agreement.len;
    let count = 2 * len + 2;
    let mut wire = [0u64; 2 * WORD_CHUNK + 2];
    let mut result = [0u64; 2 * WORD_CHUNK + 2];
    wire[0] = u64::from(!preflight_ok);
    wire[1] = u64::from(!reservation_ok);
    expand_for_max(&agreement.tail[..len], &mut wire[2..count]);
    comm.all_reduce_into(&wire[..count], &mut result[..count], SystemOperation::max());
    let (max, inverted_min) = result[2..count].split_at(len);
    if !agreement.prefix_equal || max.iter().zip(inverted_min).any(|(&a, &b)| a != !b) {
        return Err(TransposeError::CollectiveDescriptorMismatch.into());
    }
    if result[0] != 0 {
        return Err(local.err().unwrap_or(peer_error));
    }
    if result[1] != 0 {
        return Err(if reservation_ok {
            peer_error
        } else {
            local_reservation_error
        });
    }
    local
}

#[allow(clippy::too_many_arguments)]
fn execute_point_to_point_exchange_core<'p, T, E, R, P, A, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    preflight: Result<PreparedExchange<'p>, E>,
    workspace: &mut TransposeWorkspace<T>,
    agreement: &Agreement,
    peer_error: E,
    local_reservation_error: E,
    pack: P,
    after_receive: A,
    mut timing: Option<&mut TransposeTiming>,
) -> Result<(PreparedExchange<'p>, R), E>
where
    T: Equivalence + Copy,
    P: FnOnce(&PreparedExchange<'p>, &mut [T]),
    A: FnOnce(&[T], &[T]) -> R,
    E: From<TransposeError>,
{
    let extra_count = agreement.extra_count;
    let local = plan.self_peer();
    let self_coordinate = local.peer_coordinate;
    scope(|send_scope| {
        let mut send_requests = Vec::new();
        let mut receive_requests = Vec::new();
        let (receive_slots, send_slots) = match preflight.as_ref() {
            Ok(prepared) => plan.request_counts(prepared),
            Err(_) => (0, 0),
        };
        // Reserve the actual request vectors before packing or posting.
        let reserved = if preflight.is_ok() {
            let receive_reserved = receive_requests.try_reserve(receive_slots).is_ok();
            let send_reserved = send_requests.try_reserve(send_slots).is_ok();
            receive_reserved && send_reserved
        } else {
            false
        };
        #[cfg(test)]
        let reserved = reserved && !FAIL_RESERVATION.replace(false);
        let prepared = agree_preflight_and_reservation(
            plan.source().topology().cartesian(),
            agreement,
            preflight,
            reserved,
            peer_error,
            local_reservation_error,
        )?;
        let send_len = prepared.requirements.send_len;
        let receive_len = prepared.requirements.receive_len;
        timed(timing.as_deref_mut().map(|t| &mut t.pack), || {
            pack(&prepared, &mut workspace.send_buffer[..send_len]);
        });
        scope(|receive_scope| {
            let mut receive_requests = receive_requests;
            let subcommunicator = timed(timing.as_deref_mut().map(|t| &mut t.post_receive), || {
                let subcommunicator = plan
                    .source()
                    .topology()
                    .subcommunicator(plan.changed_topology_axis());
                let mut receive_tail = &mut workspace.receive_buffer[..receive_len];
                for peer in plan.peers() {
                    let count = peer
                        .receive_spatial_len
                        .checked_mul(extra_count)
                        .expect("point-to-point preflight validated receive count");
                    if count == 0 {
                        continue;
                    }
                    let (segment, rest) = receive_tail.split_at_mut(count);
                    receive_tail = rest;
                    if peer.peer_coordinate == self_coordinate {
                        continue;
                    }
                    #[cfg(test)]
                    POST_TRACE.with_borrow_mut(|v| v.push((false, peer.peer_rank)));
                    receive_requests.push(
                        subcommunicator
                            .process_at_rank(peer.peer_rank)
                            .immediate_receive_into_with_tag(
                                receive_scope,
                                segment,
                                POINT_TO_POINT_RESERVED_TAG,
                            ),
                    );
                }
                subcommunicator
            });
            let send_buffer = &workspace.send_buffer[..send_len];
            // Peer metadata stays in subcommunicator rank order. Rotate only the posts.
            let (before, from_self) = plan.peers().split_at(local.peer_rank as usize);
            for peer in from_self.iter().chain(before) {
                let count = peer.send_spatial_len * extra_count;
                if count == 0 || peer.peer_coordinate == self_coordinate {
                    continue;
                }
                // INVARIANT: prepare_exchange_counts checked both scaled bounds in usize.
                let start = peer.send_spatial_displacement * extra_count;
                let segment = &send_buffer[start..start + count];
                #[cfg(test)]
                SEND_TRACE.with_borrow_mut(|v| v.push((peer.peer_rank, segment.as_ptr() as usize)));
                #[cfg(test)]
                POST_TRACE.with_borrow_mut(|v| v.push((true, peer.peer_rank)));
                send_requests.push(
                    subcommunicator
                        .process_at_rank(peer.peer_rank)
                        .immediate_send_with_tag(send_scope, segment, POINT_TO_POINT_RESERVED_TAG),
                );
            }
            timed(timing.as_deref_mut().map(|t| &mut t.receive_wait), || {
                for request in receive_requests.drain(..) {
                    request.wait_without_status();
                }
            });
            Ok::<(), E>(())
        })?;
        let result = after_receive(
            &workspace.send_buffer[..send_len],
            &workspace.receive_buffer[..receive_len],
        );
        timed(timing.map(|t| &mut t.send_wait), || {
            for request in send_requests.drain(..) {
                #[cfg(not(test))]
                request.wait_without_status();
                #[cfg(test)]
                {
                    let sent = request.wait_for_data();
                    WAIT_TRACE.with_borrow_mut(|v| v.push(sent.as_ptr() as usize));
                }
            }
        });
        Ok((prepared, result))
    })
}

fn execute_point_to_point_exchange_callback<'p, T, P, F, E, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    preflight: Result<PreparedExchange<'p>, OverlapError<E>>,
    workspace: &mut TransposeWorkspace<T>,
    agreement: &Agreement,
    pack: P,
    callback: F,
) -> Result<(), OverlapError<E>>
where
    T: Equivalence + Copy,
    P: FnOnce(&PreparedExchange<'p>, &mut [T]),
    F: FnOnce(&[T], &[T]) -> Result<(), E>,
    E: std::fmt::Debug,
{
    let (_, callback_result) = execute_point_to_point_exchange_core(
        plan,
        preflight,
        workspace,
        agreement,
        OverlapError::CollectivePreconditionFailed,
        OverlapError::CollectivePreconditionFailed,
        pack,
        |send_buffer, receive_buffer| {
            let result = catch_unwind(AssertUnwindSafe(|| callback(send_buffer, receive_buffer)));
            #[cfg(test)]
            test_trace_event("send_wait");
            result
        },
        None,
    )?;
    let local_status: i32 = match callback_result {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => 1,
        Err(_) => 2,
    };
    let mut status = 0i32;
    plan.source().topology().cartesian().all_reduce_into(
        &local_status,
        &mut status,
        mpi::collective::SystemOperation::max(),
    );
    match callback_result {
        Ok(Ok(())) if status == 0 => Ok(()),
        Ok(Err(error)) if status == 1 => Err(OverlapError::Callback(error)),
        Err(payload) => std::panic::resume_unwind(payload),
        _ if status == 2 => Err(OverlapError::PeerPanicked),
        _ => Err(OverlapError::PeerCallbackFailed),
    }
}

fn execute_point_to_point_exchange<'p, T, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    source_storage: &[T],
    preflight: Result<PreparedExchange<'p>, TransposeError>,
    workspace: &mut TransposeWorkspace<T>,
    agreement: &Agreement,
    timing: Option<&mut TransposeTiming>,
    skip_self_pack: bool,
) -> Result<PreparedExchange<'p>, TransposeError>
where
    T: Equivalence + Copy,
{
    let (prepared, ()) = execute_point_to_point_exchange_core(
        plan,
        preflight,
        workspace,
        agreement,
        TransposeError::CollectivePreconditionFailed,
        TransposeError::PreparationFailed,
        |prepared, send_buffer| {
            pack_source(
                plan.peers(),
                skip_self_pack.then_some(plan.self_peer().peer_coordinate),
                plan.source().as_ref(),
                source_storage,
                send_buffer,
                prepared.requirements.send_len,
                agreement.extra_count,
            );
        },
        |_, _| (),
        timing,
    )?;
    Ok(prepared)
}

#[cfg(test)]
#[path = "tests/p2p_agreement.rs"]
mod tests;
