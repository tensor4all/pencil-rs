use std::sync::Arc;

use mpi::{
    collective::CommunicatorCollectives,
    datatype::{Equivalence, Partition, PartitionMut},
};

use crate::{
    ExtraShape, ManyPencilArray, Pencil, PencilArrayView, PencilArrayViewMut, TransposeTiming,
    checked_partition::{CheckedPartition, CheckedPartitionMut},
    transpose::{
        CommunicationMode, PreparedExchange, Timing, TransposeError, TransposePlanCore,
        TransposeWorkspace, TransposeWorkspaceRequirements, active_source_slice,
        impl_transpose_plan_api, timed, timed_total,
    },
    transpose_kernel::alltoallv_timing_steps,
};

#[cfg(test)]
use crate::preflight::record_protocol_stage as record_stage;

/// Checked distributed transpose using one `MPI_Alltoallv`.
///
/// [`Self::new`], [`Self::execute_views`], and [`Self::execute_in_place`] are
/// collective on the source topology's Cartesian communicator (requiring
/// matching communicator context, API, order, `T`, [`Equivalence`], shared
/// topology object and global shape, and one changed decomposition slot).
/// `workspace_requirements` and [`TransposeWorkspace::from_vecs`] are local
/// (`Vec::len`-checked); every peer count and displacement must fit
/// `mpi::Count` (segment ends and totals use checked `usize`). Ordinary
/// preflight errors return before payload communication, preserving source,
/// destination/active array state, and workspace (MPI failures, panics, and
/// rank loss have no global recovery guarantee).
#[derive(Debug)]
pub struct AllToAllvTransposePlan<const N: usize, const M: usize> {
    core: TransposePlanCore<N, M>,
}

impl_transpose_plan_api!(AllToAllvTransposePlan, CommunicationMode::AllToAllv);

impl<const N: usize, const M: usize> AllToAllvTransposePlan<N, M> {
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
        let prepared = self.core.agree_execute_preflight::<T, _>(
            source.extra_shape(),
            destination.extra_shape(),
            operation,
            || {
                self.core
                    .prepare_execution(&source, &destination, workspace)
            },
        )?;
        let extra_count = source.extra_shape().element_count();
        let send_len = prepared.requirements.send_len;
        #[cfg(test)]
        record_stage(AllToAllvStage::PreflightOk);
        let [pack, collective_wait, _] = alltoallv_timing_steps();
        timed(timing.as_deref_mut(), pack, || {
            #[cfg(test)]
            record_stage(AllToAllvStage::Pack {
                skip_self: true,
                send_len,
            });
            self.core.pack_source(
                true,
                source.as_slice(),
                &mut workspace.send_buffer[..send_len],
                send_len,
                extra_count,
            );
        });
        timed(timing.as_deref_mut(), collective_wait, || {
            execute_exchange(&self.core, &prepared, workspace);
        });
        #[cfg(test)]
        record_stage(AllToAllvStage::UnpackViews {
            receive_len: prepared.requirements.receive_len,
            destination_len: destination.as_slice().len(),
        });
        self.core.timed_unpack_views(
            source.as_slice(),
            destination.as_mut_slice(),
            &workspace.receive_buffer[..prepared.requirements.receive_len],
            extra_count,
            timing,
            unpack,
        );
        Ok(())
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
        let prepared = self.core.agree_execute_preflight::<T, _>(
            array.extra_shape(),
            array.extra_shape(),
            operation,
            || self.core.prepare_in_place(array, workspace),
        )?;
        let extra_count = array.extra_shape().element_count();
        let send_len = prepared.exchange.requirements.send_len;
        #[cfg(test)]
        record_stage(AllToAllvStage::PreflightOk);
        let [pack, collective_wait, _] = alltoallv_timing_steps();
        timed(timing.as_deref_mut(), pack, || {
            #[cfg(test)]
            record_stage(AllToAllvStage::Pack {
                skip_self: false,
                send_len,
            });
            self.core.pack_source(
                false,
                active_source_slice(array),
                &mut workspace.send_buffer[..send_len],
                send_len,
                extra_count,
            );
        });
        timed(timing.as_deref_mut(), collective_wait, || {
            execute_exchange(&self.core, &prepared.exchange, workspace);
        });
        self.core
            .timed_finish_in_place(array, &prepared, workspace, timing, unpack);
        Ok(())
    }
}

fn execute_exchange<T, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    prepared: &PreparedExchange<'_>,
    workspace: &mut TransposeWorkspace<T>,
) where
    T: Equivalence + Copy,
{
    let subcommunicator = plan
        .source
        .topology()
        .subcommunicator(plan.changed_topology_axis);
    let (send_len, receive_len) = (
        prepared.requirements.send_len,
        prepared.requirements.receive_len,
    );
    let counts = &prepared.counts;
    let (send_counts, send_displacements) = (
        counts.send_counts.as_slice(),
        counts.send_displacements.as_slice(),
    );
    let (receive_counts, receive_displacements) = (
        counts.receive_counts.as_slice(),
        counts.receive_displacements.as_slice(),
    );
    let send = &workspace.send_buffer[..send_len];
    let receive = &mut workspace.receive_buffer[..receive_len];
    #[cfg(test)]
    {
        use mpi::{raw::AsRaw, traits::Communicator};
        record_stage(AllToAllvStage::Exchange {
            comm: subcommunicator.as_raw(),
            cart: plan.source.topology().cartesian().as_raw(),
            axis: plan.changed_topology_axis,
            coords: plan.source.topology().local_coords().to_vec(),
            sub_rank: subcommunicator.rank(),
            dtype: std::any::type_name::<T>(),
            send_len: send.len(),
            receive_len: receive.len(),
            send_counts: send_counts.to_vec(),
            send_displacements: send_displacements.to_vec(),
            receive_counts: receive_counts.to_vec(),
            receive_displacements: receive_displacements.to_vec(),
        });
    }
    // An empty side needs a real buffer address: some MPI implementations
    // reject a dangling one, and an unallocated Vec<u8> points at address 1,
    // Open MPI's MPI_IN_PLACE. This dummy storage is never exposed as a T
    // value and is only used for the side whose counts are all zero.
    let send_dummy = [0i32; 1];
    let mut receive_dummy = [0i32; 1];
    match (send_len == 0, receive_len == 0) {
        (true, true) => subcommunicator.all_to_all_varcount_into(
            &Partition::new(&send_dummy[..], send_counts, send_displacements),
            &mut PartitionMut::new(
                &mut receive_dummy[..],
                receive_counts,
                receive_displacements,
            ),
        ),
        (true, false) => subcommunicator.all_to_all_varcount_into(
            &Partition::new(&send_dummy[..], send_counts, send_displacements),
            &mut CheckedPartitionMut::new(receive, receive_counts, receive_displacements),
        ),
        (false, true) => subcommunicator.all_to_all_varcount_into(
            &CheckedPartition::new(send, send_counts, send_displacements),
            &mut PartitionMut::new(
                &mut receive_dummy[..],
                receive_counts,
                receive_displacements,
            ),
        ),
        (false, false) => subcommunicator.all_to_all_varcount_into(
            &CheckedPartition::new(send, send_counts, send_displacements),
            &mut CheckedPartitionMut::new(receive, receive_counts, receive_displacements),
        ),
    }
}

#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) enum AllToAllvStage {
    Wire(crate::preflight::ProtocolWireCall),
    PreflightOk,
    Pack {
        skip_self: bool,
        send_len: usize,
    },
    Exchange {
        comm: mpi::ffi::MPI_Comm,
        cart: mpi::ffi::MPI_Comm,
        axis: usize,
        coords: Vec<usize>,
        sub_rank: mpi::Rank,
        dtype: &'static str,
        send_len: usize,
        receive_len: usize,
        send_counts: Vec<mpi::Count>,
        send_displacements: Vec<mpi::Count>,
        receive_counts: Vec<mpi::Count>,
        receive_displacements: Vec<mpi::Count>,
    },
    UnpackViews {
        receive_len: usize,
        destination_len: usize,
    },
    BeginWrite,
    UnpackInPlace {
        send_len: usize,
        receive_len: usize,
    },
    Commit(usize),
}

#[cfg(test)]
impl<const N: usize, const M: usize> AllToAllvTransposePlan<N, M> {
    pub(crate) fn validated_key(&self) -> Option<crate::transpose_kernel::ExchangeKey> {
        self.core.validated_key()
    }

    pub(crate) fn self_peer_segment(&self) -> crate::transpose_kernel::PeerSegment {
        self.core.self_peer_segment()
    }

    pub(crate) fn subcomm_raw(&self) -> mpi::ffi::MPI_Comm {
        use mpi::raw::AsRaw;
        self.core
            .source
            .topology()
            .subcommunicator(self.core.changed_topology_axis)
            .as_raw()
    }

    pub(crate) fn cart_comm_raw(&self) -> mpi::ffi::MPI_Comm {
        use mpi::raw::AsRaw;
        self.core.source.topology().cartesian().as_raw()
    }
}

#[cfg(test)]
#[path = "tests/alltoallv_protocol.rs"]
mod protocol_tests;
