use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum P2pTraceEvent {
    Pack,
    PostRecv {
        comm: mpi::ffi::MPI_Comm,
        rank: i32,
        ptr: usize,
        len: usize,
    },
    PostSend {
        comm: mpi::ffi::MPI_Comm,
        rank: i32,
        ptr: usize,
        len: usize,
    },
    WaitRecv {
        ptr: usize,
        len: usize,
    },
    WaitSend {
        ptr: usize,
        len: usize,
    },
    UnpackViews,
    FinishInPlace,
}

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
    pub(crate) static P2P_TRACE: std::cell::RefCell<Vec<P2pTraceEvent>> =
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

use mpi::{datatype::Equivalence, request::scope, traits::*};

use crate::{
    ExtraShape, ManyPencilArray, Pencil, PencilArrayView, PencilArrayViewMut,
    preflight::{DescriptorAgreement, agree_descriptor_and_bits},
    preflight_kernel::{PreflightOutcome, preflight_outcome},
    transpose::{
        CommunicationMode, OverlapError, POINT_TO_POINT_RESERVED_TAG, PreparedExchange, Timing,
        TransposeError, TransposePlanCore, TransposeTiming, TransposeWorkspace,
        TransposeWorkspaceRequirements, active_source_slice, impl_transpose_plan_api, timed,
        timed_total,
    },
    transpose_kernel,
};

/// Checked distributed transpose using nonblocking point-to-point messages.
///
/// [`Self::new`], [`Self::execute_views`], and [`Self::execute_in_place`] are
/// collective on the source topology's Cartesian communicator (requiring
/// matching communicator context, API, order, `T`, [`Equivalence`], shared
/// topology object and global shape, and one changed decomposition slot).
/// [`Self::workspace_requirements`] and [`TransposeWorkspace::from_vecs`] are
/// local (`Vec::len`-checked); peer counts must fit `mpi::Count` while
/// displacements/offsets/totals use checked `usize`. Ordinary preflight errors
/// return before payload requests are posted, leaving views/array state and
/// workspace unchanged; `execute_in_place` updates only the destination prefix
/// (preserving any excess storage tail).
///
/// Payloads use the topology's changed-axis subcommunicator and fixed internal
/// tag `0x5054` (do not overlap unfinished transposes on that context). Request
/// slots are reserved and agreed before packing; all nonzero remote receives
/// post before sends and complete before return (self segments copy directly
/// for views or unpack from `send_buffer` in place). Ordinary/timed in-place
/// calls mark `Poisoned` after the request scope; the callback variant marks
/// `Poisoned` after reservation agreement and commits only on collective
/// success. `mpi::request::scope` may abort on unfinished requests, and MPI
/// failures, panics, or rank loss have no global recovery guarantee.
#[derive(Debug)]
pub struct PointToPointTransposePlan<const N: usize, const M: usize> {
    core: TransposePlanCore<N, M>,
}

impl_transpose_plan_api!(PointToPointTransposePlan, CommunicationMode::PointToPoint);

impl<const N: usize, const M: usize> PointToPointTransposePlan<N, M> {
    fn execute_views_impl<T>(
        &self,
        source: PencilArrayView<'_, T, N, M>,
        mut destination: PencilArrayViewMut<'_, T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        operation: u64,
        mut timing: Option<&mut Timing>,
        unpack: impl crate::transpose::Unpack<T>,
    ) -> Result<(), TransposeError>
    where
        T: Equivalence + Copy,
    {
        let agreement = self.core.begin_execute_agreement::<T>(
            source.extra_shape(),
            destination.extra_shape(),
            operation,
        )?;
        let extra_count = source.extra_shape().element_count();
        let prepared = execute_point_to_point_exchange(
            &self.core,
            || source.as_slice(),
            self.core
                .prepare_execution(&source, &destination, workspace),
            workspace,
            (&agreement, extra_count),
            timing.as_deref_mut(),
            true,
        )?;
        self.core.timed_unpack_views(
            source.as_slice(),
            destination.as_mut_slice(),
            &workspace.receive_buffer[..prepared.requirements.receive_len],
            extra_count,
            timing,
            unpack,
        );
        #[cfg(test)]
        P2P_TRACE.with_borrow_mut(|v| v.push(P2pTraceEvent::UnpackViews));
        Ok(())
    }

    /// Runs local `callback` (no MPI calls) after receive completion/unpack and before send waits.
    /// Errors are agreed across the Cartesian communicator; panics drain sends and
    /// agree before unwinding locally (`OverlapError::PeerPanicked` on peers).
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
        let agreement = self.core.begin_execute_agreement::<T>(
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
            (&agreement, extra_count),
            |prepared, send_buffer| {
                self.core.pack_source(
                    true,
                    source.as_slice(),
                    send_buffer,
                    prepared.requirements.send_len,
                    extra_count,
                );
            },
            |_, receive_buffer| {
                self.core.unpack_views(
                    source.as_slice(),
                    destination.as_mut_slice(),
                    receive_buffer,
                    extra_count,
                    crate::transpose::Serial,
                );
                #[cfg(test)]
                test_trace_event("unpack");
                callback(destination.as_mut_slice())
            },
        )
        .map(|_| ())
    }

    /// In-place counterpart of [`Self::execute_views_with_callback`]: poisons
    /// before packing and commits only when `callback` succeeds on every rank
    /// (errors leave `array` poisoned with `PeerCallbackFailed` on peers; panics drain sends first).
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
        let agreement = self.core.begin_execute_agreement::<T>(
            array.extra_shape(),
            array.extra_shape(),
            CommunicationMode::PointToPoint.callback_in_place_operation(),
        )?;
        let extra_count = array.extra_shape().element_count();
        let preflight = self
            .core
            .prepare_in_place(array, workspace)
            .map_err(OverlapError::from);
        let pending = PendingInPlace(std::cell::RefCell::new(None));
        let prepared = execute_point_to_point_exchange_callback(
            &self.core,
            preflight,
            workspace,
            (&agreement, extra_count),
            |prepared, send_buffer| {
                let mut g = array
                    .begin_in_place_write()
                    .expect("in-place callback preflight validated active state");
                self.core.pack_source(
                    false,
                    g.storage_mut(),
                    send_buffer,
                    prepared.requirements.send_len,
                    extra_count,
                );
                *pending.0.borrow_mut() = Some(g);
            },
            |send_buffer, receive_buffer| {
                let mut g = pending.0.borrow_mut();
                let dst = &mut g.as_mut().expect("packing created guard").storage_mut()
                    [..receive_buffer.len()];
                self.core.unpack_in_place(
                    dst,
                    send_buffer,
                    receive_buffer,
                    extra_count,
                    crate::transpose::Serial,
                );
                #[cfg(test)]
                test_trace_event("unpack");
                callback(dst)
            },
        )?;
        pending
            .0
            .into_inner()
            .expect("successful callback created guard")
            .commit(prepared.destination_index)
            .map_err(|e| OverlapError::Transpose(e.into()))
    }

    fn execute_in_place_impl<T>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        workspace: &mut TransposeWorkspace<T>,
        operation: u64,
        mut timing: Option<&mut Timing>,
        unpack: impl crate::transpose::Unpack<T>,
    ) -> Result<(), TransposeError>
    where
        T: Equivalence + Copy,
    {
        let agreement = self.core.begin_execute_agreement::<T>(
            array.extra_shape(),
            array.extra_shape(),
            operation,
        )?;
        let extra_count = array.extra_shape().element_count();
        let preflight = self.core.prepare_in_place(array, workspace);
        let prepared = execute_point_to_point_exchange(
            &self.core,
            || active_source_slice(array),
            preflight,
            workspace,
            (&agreement, extra_count),
            timing.as_deref_mut(),
            false,
        )?;
        self.core
            .timed_finish_in_place(array, &prepared, workspace, timing, unpack);
        #[cfg(test)]
        P2P_TRACE.with_borrow_mut(|v| v.push(P2pTraceEvent::FinishInPlace));
        Ok(())
    }
}

struct PendingInPlace<'a, T, const N: usize, const M: usize>(
    std::cell::RefCell<Option<crate::many::LayoutWriteGuard<'a, T, N, M>>>,
);

#[cold]
#[inline(never)]
fn set_local_reservation_error<T, E>(local: &mut Result<T, E>, err: E) {
    *local = Err(err);
}

#[cold]
#[inline(never)]
fn peer_transfer_slice_unreachable(msg: &str) -> ! {
    unreachable!("{msg}")
}

/// Local reservation stage (`Preflight.p2pReservationResult`): keeps a local preflight error,
/// keeps `Ok` when request vectors were reserved, and otherwise replaces `local` with
/// `Err(local_reservation_error)`.
#[inline(always)]
fn local_reservation_stage<T, E>(
    local: &mut Result<T, E>,
    reserved: bool,
    local_reservation_error: E,
) {
    if transpose_kernel::local_reservation_failed(local.is_ok(), reserved) {
        set_local_reservation_error(local, local_reservation_error);
    }
}

/// Fuses final descriptor chunk comparison with preflight and reservation bits
/// (descriptor mismatch > local preflight > `peer_error` / `local_reservation_error`),
/// updating `local` in place to avoid moving large `Ok(T)` payloads across the call boundary.
fn agree_preflight_and_reservation<C: CommunicatorCollectives, T, E: From<TransposeError>>(
    comm: &C,
    agreement: &DescriptorAgreement,
    local: &mut Result<T, E>,
    reserved: bool,
    peer_error: E,
    local_reservation_error: E,
) {
    let preflight_ok = local.is_ok();
    local_reservation_stage(local, reserved, local_reservation_error);
    let reservation_ok = local.is_ok();
    let reduced = agree_descriptor_and_bits(
        comm,
        agreement,
        [u64::from(!preflight_ok), u64::from(!reservation_ok)],
    );
    let [preflight_failed, reservation_failed] = reduced.unwrap_or_default();
    match preflight_outcome(
        reduced.is_some(),
        preflight_failed,
        reservation_failed,
        reservation_ok,
    ) {
        PreflightOutcome::DescriptorMismatch => {
            set_local_reservation_error(local, TransposeError::CollectiveDescriptorMismatch.into());
        }
        PreflightOutcome::PreflightFailed => {
            if preflight_ok {
                set_local_reservation_error(local, peer_error);
            }
        }
        PreflightOutcome::PeerReservationFailed => {
            set_local_reservation_error(local, peer_error);
        }
        PreflightOutcome::LocalReservationFailed | PreflightOutcome::Proceed => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_point_to_point_exchange_core<'p, S, T, E, R, P, A, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    mut preflight: Result<S, E>,
    workspace: &mut TransposeWorkspace<T>,
    (descriptor, extra_count): (&DescriptorAgreement, usize),
    peer_error: E,
    local_reservation_error: E,
    pack: P,
    after_receive: A,
    mut timing: Option<&mut Timing>,
) -> Result<(S, R), E>
where
    S: AsRef<PreparedExchange<'p>>,
    T: Equivalence + Copy,
    P: FnOnce(&PreparedExchange<'p>, &mut [T]),
    A: FnOnce(&[T], &[T]) -> R,
    E: From<TransposeError>,
{
    let local = &plan.segments[plan.self_peer_index];
    let self_coordinate = local.coordinate;
    scope(|send_scope| {
        let mut send_requests = Vec::new();
        let mut receive_requests = Vec::new();
        let (receive_slots, send_slots) = match preflight.as_ref() {
            Ok(prepared) => plan.request_counts(prepared.as_ref()),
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
        agree_preflight_and_reservation(
            plan.source.topology().cartesian(),
            descriptor,
            &mut preflight,
            reserved,
            peer_error,
            local_reservation_error,
        );
        let prepared = preflight?;
        let send_len = prepared.as_ref().requirements.send_len;
        let receive_len = prepared.as_ref().requirements.receive_len;
        let [pack_step, post_receive, receive_wait, send_wait, _] =
            transpose_kernel::p2p_timing_steps();
        timed(timing.as_deref_mut(), pack_step, || {
            pack(prepared.as_ref(), &mut workspace.send_buffer[..send_len]);
        });
        #[cfg(test)]
        P2P_TRACE.with_borrow_mut(|v| v.push(P2pTraceEvent::Pack));
        scope(|receive_scope| {
            let mut receive_requests = receive_requests;
            let subcommunicator = timed(timing.as_deref_mut(), post_receive, || {
                let subcommunicator = plan
                    .source
                    .topology()
                    .subcommunicator(plan.changed_topology_axis);
                let mut receive_tail = &mut workspace.receive_buffer[..receive_len];
                for peer in &plan.segments {
                    let slice = match transpose_kernel::peer_transfer_slice(
                        *peer,
                        false,
                        None,
                        Some(self_coordinate),
                        extra_count,
                    ) {
                        Ok(Some(slice)) => slice,
                        Ok(None) => continue,
                        Err(_) => peer_transfer_slice_unreachable(
                            "point-to-point preflight validated receive count",
                        ),
                    };
                    let count = slice.segment_end - slice.segment_start;
                    let (segment, rest) = receive_tail.split_at_mut(count);
                    receive_tail = rest;
                    if slice.use_send_source {
                        continue;
                    }
                    let rank = peer.rank as mpi::Count;
                    #[cfg(test)]
                    POST_TRACE.with_borrow_mut(|v| v.push((false, rank)));
                    #[cfg(test)]
                    P2P_TRACE.with_borrow_mut(|v| {
                        v.push(P2pTraceEvent::PostRecv {
                            comm: mpi::raw::AsRaw::as_raw(subcommunicator),
                            rank,
                            ptr: segment.as_ptr() as usize,
                            len: segment.len(),
                        })
                    });
                    receive_requests.push(
                        subcommunicator
                            .process_at_rank(rank)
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
            let (before, from_self) = plan.segments.split_at(local.rank);
            for peer in from_self.iter().chain(before) {
                let slice = match transpose_kernel::peer_transfer_slice(
                    *peer,
                    true,
                    Some(self_coordinate),
                    None,
                    extra_count,
                ) {
                    Ok(Some(slice)) => slice,
                    Ok(None) => continue,
                    Err(_) => peer_transfer_slice_unreachable(
                        "point-to-point preflight validated send bounds",
                    ),
                };
                let segment = &send_buffer[slice.segment_start..slice.segment_end];
                let rank = peer.rank as mpi::Count;
                #[cfg(test)]
                SEND_TRACE.with_borrow_mut(|v| v.push((rank, segment.as_ptr() as usize)));
                #[cfg(test)]
                POST_TRACE.with_borrow_mut(|v| v.push((true, rank)));
                #[cfg(test)]
                P2P_TRACE.with_borrow_mut(|v| {
                    v.push(P2pTraceEvent::PostSend {
                        comm: mpi::raw::AsRaw::as_raw(subcommunicator),
                        rank,
                        ptr: segment.as_ptr() as usize,
                        len: segment.len(),
                    })
                });
                send_requests.push(
                    subcommunicator
                        .process_at_rank(rank)
                        .immediate_send_with_tag(send_scope, segment, POINT_TO_POINT_RESERVED_TAG),
                );
            }
            timed(timing.as_deref_mut(), receive_wait, || {
                for request in receive_requests.drain(..) {
                    #[cfg(not(test))]
                    request.wait_without_status();
                    #[cfg(test)]
                    {
                        let received = request.wait_for_data();
                        P2P_TRACE.with_borrow_mut(|v| {
                            v.push(P2pTraceEvent::WaitRecv {
                                ptr: received.as_ptr() as usize,
                                len: received.len(),
                            })
                        });
                    }
                }
            });
            Ok::<(), E>(())
        })?;
        let result = after_receive(
            &workspace.send_buffer[..send_len],
            &workspace.receive_buffer[..receive_len],
        );
        timed(timing, send_wait, || {
            for request in send_requests.drain(..) {
                #[cfg(not(test))]
                request.wait_without_status();
                #[cfg(test)]
                {
                    let sent = request.wait_for_data();
                    WAIT_TRACE.with_borrow_mut(|v| v.push(sent.as_ptr() as usize));
                    P2P_TRACE.with_borrow_mut(|v| {
                        v.push(P2pTraceEvent::WaitSend {
                            ptr: sent.as_ptr() as usize,
                            len: sent.len(),
                        })
                    });
                }
            }
        });
        Ok((prepared, result))
    })
}

fn execute_point_to_point_exchange_callback<'p, S, T, P, F, E, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    preflight: Result<S, OverlapError<E>>,
    workspace: &mut TransposeWorkspace<T>,
    agreement: (&DescriptorAgreement, usize),
    pack: P,
    callback: F,
) -> Result<S, OverlapError<E>>
where
    S: AsRef<PreparedExchange<'p>>,
    T: Equivalence + Copy,
    P: FnOnce(&PreparedExchange<'p>, &mut [T]),
    F: FnOnce(&[T], &[T]) -> Result<(), E>,
    E: std::fmt::Debug,
{
    let (prepared, callback_result) = execute_point_to_point_exchange_core(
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
    plan.source.topology().cartesian().all_reduce_into(
        &local_status,
        &mut status,
        mpi::collective::SystemOperation::max(),
    );
    match callback_result {
        Ok(Ok(())) if status == 0 => Ok(prepared),
        Ok(Err(error)) if status == 1 => Err(OverlapError::Callback(error)),
        Err(payload) => std::panic::resume_unwind(payload),
        _ if status == 2 => Err(OverlapError::PeerPanicked),
        _ => Err(OverlapError::PeerCallbackFailed),
    }
}

fn execute_point_to_point_exchange<'p, 'a, S, T, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    source_storage: impl FnOnce() -> &'a [T],
    preflight: Result<S, TransposeError>,
    workspace: &mut TransposeWorkspace<T>,
    agreement: (&DescriptorAgreement, usize),
    timing: Option<&mut Timing>,
    skip_self_pack: bool,
) -> Result<S, TransposeError>
where
    S: AsRef<PreparedExchange<'p>>,
    T: Equivalence + Copy + 'a,
{
    let extra_count = agreement.1;
    let (prepared, ()) = execute_point_to_point_exchange_core(
        plan,
        preflight,
        workspace,
        agreement,
        TransposeError::CollectivePreconditionFailed,
        TransposeError::PreparationFailed,
        |prepared, send_buffer| {
            plan.pack_source(
                skip_self_pack,
                source_storage(),
                send_buffer,
                prepared.requirements.send_len,
                extra_count,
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
