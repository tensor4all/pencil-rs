use std::sync::Arc;

use mpi::{
    collective::CommunicatorCollectives,
    datatype::{Equivalence, Partition, PartitionMut},
};

use crate::{
    ExtraShape, ManyPencilArray, Pencil, PencilArrayView, PencilArrayViewMut, TransposeTiming,
    checked_partition::{CheckedPartition, CheckedPartitionMut},
    transpose::{
        CommunicationMode, PreparedExchange, TransposeError, TransposePlanCore, TransposeWorkspace,
        TransposeWorkspaceRequirements, active_source_slice, impl_transpose_plan_api, timed,
        timed_total,
    },
};

/// A checked distributed transpose using one `MPI_Alltoallv`.
///
/// [`Self::new`] and both execution methods are collective on the source
/// topology's Cartesian communicator. Every rank must call the same API in the
/// same order with the same source communicator context and matching
/// source-to-destination layouts. Both execution methods additionally require
/// every rank to use the same `T` with a correct
/// [`Equivalence`](mpi::datatype::Equivalence) implementation. These are API
/// contracts; descriptor checks can catch common mismatches but cannot prove
/// type identity, the correctness of an unsafe `Equivalence` implementation,
/// or communicator/collective-order correctness.
///
/// The source and destination pencils must share the same topology object,
/// global shape, and differ in exactly one ordered decomposition position.
/// `workspace_requirements` and [`TransposeWorkspace::from_vecs`] are local
/// operations and do not call MPI; requirements and workspace lengths are
/// checked using initialized `len`, not capacity. Each peer count and
/// displacement must fit `mpi::Count`. Segment ends and total lengths use
/// checked `usize` arithmetic and need not fit `mpi::Count`. Execution validates
/// every segment against its required initialized buffer prefix before payload
/// communication starts.
///
/// [`Self::execute_views`] is out-of-place: it preserves the source and leaves
/// the destination and workspace unchanged for ordinary descriptor or
/// preflight errors. [`Self::execute_in_place`] instead replaces the active
/// source layout on success; its ordinary descriptor or preflight errors leave
/// the array state, contents, and workspace unchanged. MPI failures, arbitrary
/// panics, and process loss do not guarantee that a `Result` is recovered or
/// that storage remains unchanged.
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
        mut timing: Option<&mut TransposeTiming>,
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
        timed(timing.as_mut().map(|t| &mut t.pack), || {
            self.core.pack_source(
                true,
                source.as_slice(),
                &mut workspace.send_buffer[..send_len],
                send_len,
                extra_count,
            );
        });
        timed(timing.as_mut().map(|t| &mut t.collective_wait), || {
            execute_exchange(&self.core, &prepared, workspace);
        });
        self.core.timed_unpack_views(
            source.as_slice(),
            destination.as_mut_slice(),
            &prepared,
            workspace,
            extra_count,
            timing,
        );
        Ok(())
    }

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
        let prepared = self.core.agree_execute_preflight::<T, _>(
            array.extra_shape(),
            array.extra_shape(),
            operation,
            || self.core.prepare_in_place(array, workspace),
        )?;
        let extra_count = array.extra_shape().element_count();
        let send_len = prepared.exchange.requirements.send_len;
        timed(timing.as_mut().map(|t| &mut t.pack), || {
            self.core.pack_source(
                false,
                active_source_slice(array),
                &mut workspace.send_buffer[..send_len],
                send_len,
                extra_count,
            );
        });
        timed(timing.as_mut().map(|t| &mut t.collective_wait), || {
            execute_exchange(&self.core, &prepared.exchange, workspace);
        });
        self.core
            .timed_finish_in_place(array, &prepared, workspace, timing);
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
