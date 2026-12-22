use std::{
    any::type_name,
    iter,
    mem::{align_of, size_of, take},
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use mpi::{
    Count,
    collective::{CommunicatorCollectives, SystemOperation},
    datatype::Equivalence,
    topology::Communicator,
};
use thiserror::Error;

use crate::{
    ArrayError, AxisPermutation, ExtraShape, ManyPencilArray, Pencil, PencilArrayView,
    PencilArrayViewMut, SpatialAxis,
    checked::local_storage_len,
    preflight::{
        DescriptorAgreement, agree_descriptor_and_preflight, agree_descriptor_words, agree_header,
    },
    transpose_kernel::{self, AxisRange, TransposeKernelError},
};

pub(crate) use crate::preflight::agree_preflight;

const DESCRIPTOR_SCHEMA: u64 = 2;
const LAYOUT_COLUMN_MAJOR: u64 = 0x434d_0001;
// The operation word combines transport and operation; keep these values
// stable because they are part of the collective preflight protocol.
const OPERATION_ALLTOALLV_NEW: u64 = 1;
const OPERATION_ALLTOALLV_VIEWS: u64 = 2;
pub(crate) const OPERATION_ALLTOALLV_IN_PLACE: u64 = 3;
const OPERATION_POINT_TO_POINT_NEW: u64 = 4;
const OPERATION_POINT_TO_POINT_VIEWS: u64 = 5;
const OPERATION_POINT_TO_POINT_IN_PLACE: u64 = 6;
// Keep additive array operations outside the FFT protocol's operation range.
const OPERATION_POINT_TO_POINT_CALLBACK: u64 = 0x10001;
const OPERATION_POINT_TO_POINT_TIMED_VIEWS: u64 = 0x10002;
const OPERATION_POINT_TO_POINT_TIMED_IN_PLACE: u64 = 0x10003;
const OPERATION_ALLTOALLV_TIMED_VIEWS: u64 = 0x10004;
const OPERATION_ALLTOALLV_TIMED_IN_PLACE: u64 = 0x10005;
const OPERATION_POINT_TO_POINT_CALLBACK_IN_PLACE: u64 = 0x10006;
const INVALID_AXIS: u64 = u64::MAX;
pub(crate) const POINT_TO_POINT_RESERVED_TAG: mpi::Tag = 0x5054;

#[cfg(test)]
crate::protocol_tests::pin_protocol! {
    2;
    OPERATION_ALLTOALLV_NEW = 1,
    OPERATION_ALLTOALLV_VIEWS = 2,
    OPERATION_ALLTOALLV_IN_PLACE = 3,
    OPERATION_POINT_TO_POINT_NEW = 4,
    OPERATION_POINT_TO_POINT_VIEWS = 5,
    OPERATION_POINT_TO_POINT_IN_PLACE = 6,
    OPERATION_POINT_TO_POINT_CALLBACK = 0x10001,
    OPERATION_POINT_TO_POINT_TIMED_VIEWS = 0x10002,
    OPERATION_POINT_TO_POINT_TIMED_IN_PLACE = 0x10003,
    OPERATION_ALLTOALLV_TIMED_VIEWS = 0x10004,
    OPERATION_ALLTOALLV_TIMED_IN_PLACE = 0x10005,
    OPERATION_POINT_TO_POINT_CALLBACK_IN_PLACE = 0x10006,
}

/// The private transport selection used by the checked transpose plans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommunicationMode {
    AllToAllv,
    PointToPoint,
}

impl CommunicationMode {
    pub(crate) fn new_operation(self) -> u64 {
        match self {
            Self::AllToAllv => OPERATION_ALLTOALLV_NEW,
            Self::PointToPoint => OPERATION_POINT_TO_POINT_NEW,
        }
    }

    pub(crate) fn views_operation(self) -> u64 {
        match self {
            Self::AllToAllv => OPERATION_ALLTOALLV_VIEWS,
            Self::PointToPoint => OPERATION_POINT_TO_POINT_VIEWS,
        }
    }

    pub(crate) fn in_place_operation(self) -> u64 {
        match self {
            Self::AllToAllv => OPERATION_ALLTOALLV_IN_PLACE,
            Self::PointToPoint => OPERATION_POINT_TO_POINT_IN_PLACE,
        }
    }

    pub(crate) fn timed_views_operation(self) -> u64 {
        match self {
            Self::PointToPoint => OPERATION_POINT_TO_POINT_TIMED_VIEWS,
            Self::AllToAllv => OPERATION_ALLTOALLV_TIMED_VIEWS,
        }
    }

    pub(crate) fn timed_in_place_operation(self) -> u64 {
        match self {
            Self::PointToPoint => OPERATION_POINT_TO_POINT_TIMED_IN_PLACE,
            Self::AllToAllv => OPERATION_ALLTOALLV_TIMED_IN_PLACE,
        }
    }

    pub(crate) fn callback_operation(self) -> u64 {
        match self {
            Self::PointToPoint => OPERATION_POINT_TO_POINT_CALLBACK,
            Self::AllToAllv => OPERATION_ALLTOALLV_VIEWS,
        }
    }

    pub(crate) fn callback_in_place_operation(self) -> u64 {
        match self {
            Self::PointToPoint => OPERATION_POINT_TO_POINT_CALLBACK_IN_PLACE,
            Self::AllToAllv => OPERATION_ALLTOALLV_IN_PLACE,
        }
    }
}

/// Errors returned by checked Alltoallv and point-to-point transpose operations.
///
/// Both distributed transports use this canonical error type and share
/// collective validation, ordinary preflight guarantees, and
/// initialized-workspace contracts. MPI count limits depend on the transport.
/// Normal preflight errors are agreed by the source topology before
/// either transport starts payload communication; MPI failures, arbitrary
/// panics, and process loss are outside the recovery guarantee.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TransposeError {
    /// The source and destination pencils do not share the same topology object.
    #[error("source and destination topologies are incompatible")]
    IncompatibleTopology,

    /// The source and destination pencils have different global shapes.
    #[error("source and destination global shapes differ")]
    IncompatibleGlobalShape,

    /// The decomposition is unchanged or differs at more than one topology position.
    #[error("source and destination decompositions do not differ at exactly one position")]
    UnsupportedDecompositionChange,

    /// The supplied source view or active array layout does not match the
    /// plan's source layout.
    #[error("source view does not match the transpose plan")]
    SourceLayoutMismatch,

    /// The supplied destination view or registered array layout does not match
    /// the plan's destination layout.
    #[error("destination view does not match the transpose plan")]
    DestinationLayoutMismatch,

    /// The source and destination extra shapes differ.
    #[error("source and destination extra shapes differ")]
    ExtraShapeMismatch,

    /// A workspace vector has fewer initialized elements than required.
    #[error(
        "workspace is too small: send requires {send_required} elements but has {send_len}, receive requires {receive_required} elements but has {receive_len}"
    )]
    WorkspaceTooSmall {
        /// The required initialized send length.
        send_required: usize,
        /// The supplied initialized send length.
        send_len: usize,
        /// The required initialized receive length.
        receive_required: usize,
        /// The supplied initialized receive length.
        receive_len: usize,
    },

    /// A required MPI value does not fit `mpi::Count`, or checked length
    /// arithmetic overflows.
    #[error("MPI count or displacement overflowed")]
    CountOverflow,

    /// Checked metadata or offset preparation failed.
    #[error("transpose metadata preparation failed")]
    PreparationFailed,

    /// Ranks supplied different fixed or variable collective descriptors.
    #[error("collective transpose descriptors differ between ranks")]
    CollectiveDescriptorMismatch,

    /// At least one rank rejected a collective precondition.
    #[error("a collective transpose precondition failed on another rank")]
    CollectivePreconditionFailed,

    /// A local array validation failed.
    #[error(transparent)]
    Array(#[from] ArrayError),
}

/// Error returned by the callback-based point-to-point overlap APIs.
#[derive(Debug, Error)]
pub enum OverlapError<E> {
    /// The local transpose failed before or during communication.
    #[error(transparent)]
    Transpose(#[from] TransposeError),
    /// The callback returned an error on this rank.
    #[error("the overlap callback failed")]
    Callback(E),
    /// Another rank's callback panicked. The origin resumes unwinding after agreement.
    #[error("the overlap callback panicked on another rank")]
    PeerPanicked,
    /// Another rank's callback returned an error.
    #[error("the overlap callback failed on another rank")]
    PeerCallbackFailed,
    /// A callback result could not be agreed by the full Cartesian communicator.
    #[error("the overlap callback result could not be agreed collectively")]
    CollectivePreconditionFailed,
}

/// Timing collected by a profiled distributed transpose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransposeTiming {
    /// Time spent packing local source data.
    pub pack: Duration,
    /// Time spent posting point-to-point receives.
    pub post_receive: Duration,
    /// Time spent waiting for point-to-point receives.
    pub receive_wait: Duration,
    /// Time spent in the Alltoallv collective.
    pub collective_wait: Duration,
    /// Time spent unpacking received data and copying the self region.
    pub unpack: Duration,
    /// Time spent waiting for point-to-point sends.
    pub send_wait: Duration,
    /// Total local wall-clock time, including preflight.
    pub total: Duration,
}

/// Initialized send and receive storage shared by Alltoallv and point-to-point
/// distributed transposes.
///
/// A workspace is local state: constructing it never calls MPI and is not
/// collective. Execution checks the vectors' initialized `len`, ignores excess
/// capacity, and uses only the required prefixes without resizing or
/// reallocating them. Ordinary preflight errors leave its vectors unchanged;
/// MPI failures or arbitrary panics after communication starts are not covered
/// by that guarantee.
#[derive(Debug)]
pub struct TransposeWorkspace<T> {
    pub(crate) send_buffer: Vec<T>,
    pub(crate) receive_buffer: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValidatedExchangeKey {
    extra_count: usize,
    source_len: usize,
    destination_len: usize,
    requirements: TransposeWorkspaceRequirements,
}

/// Per-peer counts, indexed by subcommunicator rank. Displacements are filled
/// only for Alltoallv; point-to-point uses `PeerMetadata`'s `usize` values.
#[derive(Debug, Default)]
pub(crate) struct ExchangeCounts {
    pub(crate) send_counts: Vec<Count>,
    pub(crate) send_displacements: Vec<Count>,
    pub(crate) receive_counts: Vec<Count>,
    pub(crate) receive_displacements: Vec<Count>,
    validated: Option<ValidatedExchangeKey>,
}

impl ExchangeCounts {
    /// Zeroes `peer_count` entries of each vector, allocating only when the
    /// capacity is short.
    fn reset(&mut self, peer_count: usize, mode: CommunicationMode) -> Result<(), TransposeError> {
        self.validated = None;
        let displacement_count = if mode == CommunicationMode::AllToAllv {
            peer_count
        } else {
            0
        };
        zero_fill(&mut self.send_counts, peer_count)?;
        zero_fill(&mut self.send_displacements, displacement_count)?;
        zero_fill(&mut self.receive_counts, peer_count)?;
        zero_fill(&mut self.receive_displacements, displacement_count)
    }
}

impl<T> TransposeWorkspace<T> {
    /// Creates a workspace from initialized vectors without calling MPI.
    ///
    /// This constructor is noncollective and performs no allocation of its own.
    /// Execution checks the vectors' initialized lengths, rather than their
    /// capacities, before communication. It uses only the required prefixes;
    /// neither vector is resized or reallocated.
    pub fn from_vecs(send: Vec<T>, receive: Vec<T>) -> Self {
        Self {
            send_buffer: send,
            receive_buffer: receive,
        }
    }

    /// Returns the initialized send-buffer length without exposing its storage.
    pub fn send_len(&self) -> usize {
        self.send_buffer.len()
    }

    /// Returns the initialized receive-buffer length without exposing its storage.
    pub fn receive_len(&self) -> usize {
        self.receive_buffer.len()
    }
}

/// The initialized send and receive lengths needed by either transport for one
/// transpose and one exact extra shape.
///
/// Requirements are computed locally and noncollectively. A caller must obtain
/// and satisfy the requirements independently on each rank. Lengths use checked
/// `usize` arithmetic; the selected plan checks the MPI values required by its
/// transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransposeWorkspaceRequirements {
    /// Number of initialized send elements required.
    pub send_len: usize,
    /// Number of initialized receive elements required.
    pub receive_len: usize,
}

/// Shared checked metadata and preflight state for distributed transpose
/// transports. It owns the source-to-destination layout metadata, while the
/// public transport wrappers own their communication protocol.
#[derive(Debug)]
pub(crate) struct TransposePlanCore<const N: usize, const M: usize> {
    source: Arc<Pencil<N, M>>,
    destination: Arc<Pencil<N, M>>,
    changed_topology_axis: usize,
    wire_perm: [usize; N],
    peers: Vec<PeerMetadata<N>>,
    self_peer_index: usize,
    // Sized for `peers` at construction. Each preflight moves the storage into
    // its `PreparedExchange`, which refills it and hands it back on drop, so
    // executions do not allocate and nothing stays locked while MPI runs user
    // datatype code. shortcut: an Alltoallv nested in that code finds the slot
    // empty and allocates; keep a second slot if nested calls become hot.
    counts: Mutex<ExchangeCounts>,
    descriptor: Vec<u64>,
    mode: CommunicationMode,
}

#[derive(Debug)]
pub(crate) struct PeerMetadata<const N: usize> {
    pub(crate) peer_rank: Count,
    pub(crate) peer_coordinate: usize,
    pub(crate) send_region: [Range<usize>; N],
    pub(crate) receive_region: [Range<usize>; N],
    pub(crate) send_spatial_len: usize,
    pub(crate) receive_spatial_len: usize,
    pub(crate) send_spatial_displacement: usize,
    pub(crate) receive_spatial_displacement: usize,
}

/// A successful execution preflight with its per-peer counts, borrowed from
/// the plan's storage and returned to it on drop.
#[derive(Debug)]
pub(crate) struct PreparedExchange<'a> {
    pub(crate) requirements: TransposeWorkspaceRequirements,
    pub(crate) counts: ExchangeCounts,
    home: &'a Mutex<ExchangeCounts>,
}

impl Drop for PreparedExchange<'_> {
    fn drop(&mut self) {
        *self.home.lock().unwrap_or_else(PoisonError::into_inner) = take(&mut self.counts);
    }
}

#[derive(Debug)]
pub(crate) struct PreparedInPlace<'a> {
    pub(crate) destination_index: usize,
    pub(crate) exchange: PreparedExchange<'a>,
}

impl<const N: usize, const M: usize> TransposePlanCore<N, M> {
    /// Collectively validates and constructs a distributed transpose plan.
    ///
    /// All ranks must call this method in the same order on the same source
    /// communicator context. It performs scalar header agreement and exact
    /// descriptor comparison before entering any changed-axis communicator.
    /// It rejects an unchanged decomposition rather than silently selecting
    /// the local transpose API. Header and descriptor preparation failures
    /// return before payload communication; no rank-local early return may
    /// skip the required collective protocol.
    pub(crate) fn new(
        source: Arc<Pencil<N, M>>,
        destination: Arc<Pencil<N, M>>,
        mode: CommunicationMode,
    ) -> Result<Self, TransposeError> {
        let communicator = source.topology().cartesian();
        let expected_len = plan_descriptor_len::<N, M>();
        let operation = mode.new_operation();
        let descriptor_result = expected_len
            .ok()
            .and_then(|_| build_plan_descriptor(&source, &destination, operation).ok());
        let descriptor_len_word = expected_len.map_or(INVALID_AXIS, |len| len as u64);
        let header = [
            DESCRIPTOR_SCHEMA,
            operation,
            N as u64,
            M as u64,
            descriptor_len_word,
        ];
        if !agree_header(communicator, header) {
            return Err(TransposeError::CollectiveDescriptorMismatch);
        }

        // Building the descriptor can fail to allocate, so agree that first.
        if !collective_valid(communicator, descriptor_result.is_some()) {
            return Err(TransposeError::PreparationFailed);
        }
        let descriptor = descriptor_result.expect("every rank built its descriptor");
        if !agree_descriptor_words(communicator, descriptor.iter().copied()) {
            return Err(TransposeError::CollectiveDescriptorMismatch);
        }

        let changed_topology_axis = agree_preflight(
            communicator,
            validate_plan_layout(&source, &destination),
            TransposeError::CollectivePreconditionFailed,
        )?;
        let (peers, self_peer_index, counts) = agree_preflight(
            communicator,
            build_peer_metadata(&source, &destination, changed_topology_axis).and_then(|peers| {
                let mut counts = ExchangeCounts::default();
                counts.reset(peers.len(), mode)?;
                let self_coordinate = source.topology().local_coords()[changed_topology_axis];
                let self_peer_index = peers
                    .iter()
                    .position(|peer| peer.peer_coordinate == self_coordinate)
                    .ok_or(TransposeError::PreparationFailed)?;
                Ok((peers, self_peer_index, counts))
            }),
            TransposeError::CollectivePreconditionFailed,
        )?;

        let wire_perm = choose_wire_permutation(source.permutation(), destination.permutation());
        Ok(Self {
            source,
            destination,
            changed_topology_axis,
            wire_perm,
            peers,
            self_peer_index,
            counts: Mutex::new(counts),
            descriptor,
            mode,
        })
    }

    pub(crate) fn source(&self) -> &Arc<Pencil<N, M>> {
        &self.source
    }

    pub(crate) fn destination(&self) -> &Arc<Pencil<N, M>> {
        &self.destination
    }

    pub(crate) fn peers(&self) -> &[PeerMetadata<N>] {
        &self.peers
    }

    pub(crate) fn wire_perm(&self) -> &[usize; N] {
        &self.wire_perm
    }

    pub(crate) fn self_peer(&self) -> &PeerMetadata<N> {
        &self.peers[self.self_peer_index]
    }

    pub(crate) fn changed_topology_axis(&self) -> usize {
        self.changed_topology_axis
    }

    pub(crate) fn request_counts(&self, prepared: &PreparedExchange<'_>) -> (usize, usize) {
        let counts = &prepared.counts;
        debug_assert_eq!(counts.receive_counts.len(), self.peers.len());
        debug_assert_eq!(counts.send_counts.len(), self.peers.len());
        let nonzero = |counts: &[Count]| counts.iter().filter(|&&count| count != 0).count();
        (
            nonzero(&counts.receive_counts),
            nonzero(&counts.send_counts),
        )
    }

    /// Returns the initialized workspace lengths required for `extra_shape`.
    ///
    /// This method is noncollective and does not allocate workspace storage.
    /// The returned lengths include all peer segments. Each count must fit
    /// `mpi::Count`; Alltoallv additionally checks each displacement against
    /// that type. Segment ends and total lengths use checked `usize` arithmetic.
    pub(crate) fn workspace_requirements(
        &self,
        extra_shape: &ExtraShape,
    ) -> Result<TransposeWorkspaceRequirements, TransposeError> {
        workspace_requirements_for_peers(&self.peers, extra_shape.element_count(), self.mode)
    }

    pub(crate) fn prepare_execution<T>(
        &self,
        source: &PencilArrayView<'_, T, N, M>,
        destination: &PencilArrayViewMut<'_, T, N, M>,
        workspace: &TransposeWorkspace<T>,
    ) -> Result<PreparedExchange<'_>, TransposeError>
    where
        T: Equivalence + Copy,
    {
        if !source.pencil().same_layout(self.source.as_ref()) {
            return Err(TransposeError::SourceLayoutMismatch);
        }
        if !destination.pencil().same_layout(self.destination.as_ref()) {
            return Err(TransposeError::DestinationLayoutMismatch);
        }
        if source.extra_shape() != destination.extra_shape() {
            return Err(TransposeError::ExtraShapeMismatch);
        }
        self.prepare_common(
            source.extra_shape(),
            source.len(),
            destination.len(),
            workspace,
        )
    }

    pub(crate) fn prepare_common<T>(
        &self,
        extra_shape: &ExtraShape,
        source_len: usize,
        destination_len: usize,
        workspace: &TransposeWorkspace<T>,
    ) -> Result<PreparedExchange<'_>, TransposeError> {
        let extra_count = extra_shape.element_count();
        let counts = take(&mut *self.counts.lock().unwrap_or_else(PoisonError::into_inner));
        if let Some(cached) = counts.validated
            && cached.extra_count == extra_count
            && cached.source_len == source_len
            && cached.destination_len == destination_len
        {
            let prepared = PreparedExchange {
                requirements: cached.requirements,
                counts,
                home: &self.counts,
            };
            if workspace.send_buffer.len() < cached.requirements.send_len
                || workspace.receive_buffer.len() < cached.requirements.receive_len
            {
                return Err(TransposeError::WorkspaceTooSmall {
                    send_required: cached.requirements.send_len,
                    send_len: workspace.send_buffer.len(),
                    receive_required: cached.requirements.receive_len,
                    receive_len: workspace.receive_buffer.len(),
                });
            }
            return Ok(prepared);
        }

        // An error return drops `prepared`, which hands the storage back.
        let mut prepared = PreparedExchange {
            requirements: TransposeWorkspaceRequirements {
                send_len: 0,
                receive_len: 0,
            },
            counts,
            home: &self.counts,
        };
        let requirements = self.workspace_requirements(extra_shape)?;
        if workspace.send_buffer.len() < requirements.send_len
            || workspace.receive_buffer.len() < requirements.receive_len
        {
            return Err(TransposeError::WorkspaceTooSmall {
                send_required: requirements.send_len,
                send_len: workspace.send_buffer.len(),
                receive_required: requirements.receive_len,
                receive_len: workspace.receive_buffer.len(),
            });
        }
        prepared.requirements = requirements;
        prepare_exchange_counts(
            &self.peers,
            extra_count,
            self.source.topology().process_grid()[self.changed_topology_axis],
            self.mode,
            &mut prepared.counts,
        )?;
        if requirements.send_len != source_len || requirements.receive_len != destination_len {
            return Err(TransposeError::PreparationFailed);
        }
        for (counts, expected_len) in [
            (prepared.counts.send_counts.as_slice(), source_len),
            (prepared.counts.receive_counts.as_slice(), destination_len),
        ] {
            let total = counts.iter().try_fold(0usize, |total, &count| {
                let count =
                    usize::try_from(count).map_err(|_| TransposeError::PreparationFailed)?;
                total
                    .checked_add(count)
                    .ok_or(TransposeError::PreparationFailed)
            })?;
            if total != expected_len {
                return Err(TransposeError::PreparationFailed);
            }
        }

        for peer in &self.peers {
            let send_len = region_spatial_len(&peer.send_region)?;
            let receive_len = region_spatial_len(&peer.receive_region)?;
            if send_len != peer.send_spatial_len || receive_len != peer.receive_spatial_len {
                return Err(TransposeError::PreparationFailed);
            }
            validate_region_offsets(
                self.source.local_ranges(),
                &self.source.local_shape_memory(),
                self.source.permutation(),
                self.source.local_len(),
                source_len,
                &peer.send_region,
                extra_count,
            )?;
            validate_region_offsets(
                self.destination.local_ranges(),
                &self.destination.local_shape_memory(),
                self.destination.permutation(),
                self.destination.local_len(),
                destination_len,
                &peer.receive_region,
                extra_count,
            )?;
        }
        if self.mode == CommunicationMode::AllToAllv {
            let self_rank = usize::try_from(self.self_peer().peer_rank)
                .map_err(|_| TransposeError::PreparationFailed)?;
            if self_rank >= prepared.counts.send_counts.len()
                || self_rank >= prepared.counts.receive_counts.len()
            {
                return Err(TransposeError::PreparationFailed);
            }
            // Self-peer data is copied locally (`copy_self_region` for views,
            // or unpacked directly from `send_buffer` for in-place) rather than
            // round-tripped through `MPI_Alltoallv`.
            prepared.counts.send_counts[self_rank] = 0;
            prepared.counts.receive_counts[self_rank] = 0;
        }
        prepared.counts.validated = Some(ValidatedExchangeKey {
            extra_count,
            source_len,
            destination_len,
            requirements,
        });
        Ok(prepared)
    }
}

pub(crate) fn prepare_in_place<'p, T, const N: usize, const M: usize>(
    plan: &'p TransposePlanCore<N, M>,
    array: &ManyPencilArray<T, N, M>,
    workspace: &TransposeWorkspace<T>,
) -> Result<PreparedInPlace<'p>, TransposeError>
where
    T: Equivalence + Copy,
{
    let source_index = array.active_index().map_err(TransposeError::from)?;
    let active_source = array
        .pencils()
        .get(source_index)
        .ok_or(TransposeError::SourceLayoutMismatch)?;
    if !active_source.same_layout(plan.source.as_ref()) {
        return Err(TransposeError::SourceLayoutMismatch);
    }
    let destination_index = array
        .find_layout(plan.destination.as_ref())
        .ok_or(TransposeError::DestinationLayoutMismatch)?;
    let extra_count = array.extra_shape().element_count();
    let source_len = local_storage_len(active_source.local_len(), extra_count)
        .map_err(|error| TransposeError::Array(ArrayError::from(error)))?;
    let destination_pencil = array
        .pencils()
        .get(destination_index)
        .ok_or(TransposeError::DestinationLayoutMismatch)?;
    let destination_len = local_storage_len(destination_pencil.local_len(), extra_count)
        .map_err(|error| TransposeError::Array(ArrayError::from(error)))?;
    let exchange =
        plan.prepare_common(array.extra_shape(), source_len, destination_len, workspace)?;
    Ok(PreparedInPlace {
        destination_index,
        exchange,
    })
}

pub(crate) fn finish_in_place<T: Copy, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    array: &mut ManyPencilArray<T, N, M>,
    destination_index: usize,
    exchange: &PreparedExchange<'_>,
    workspace: &TransposeWorkspace<T>,
    extra_count: usize,
) {
    let mut guard = array
        .begin_in_place_write()
        .expect("collective in-place preflight validated the active state");
    unpack_in_place(
        plan,
        &mut guard.storage_mut()[..exchange.requirements.receive_len],
        &workspace.send_buffer[..exchange.requirements.send_len],
        &workspace.receive_buffer[..exchange.requirements.receive_len],
        extra_count,
    );
    guard
        .commit(destination_index)
        .expect("collective in-place preflight validated the destination layout");
}

/// Runs one local execution phase, recording its wall-clock duration in `sink`.
/// Without a sink the clock is not read at all.
pub(crate) fn timed<R>(sink: Option<&mut Duration>, phase: impl FnOnce() -> R) -> R {
    let Some(sink) = sink else {
        return phase();
    };
    let started = Instant::now();
    let result = phase();
    *sink = started.elapsed();
    result
}

/// Runs a timed transpose body and fills `timing.total` across the full call.
pub(crate) fn timed_total(
    body: impl FnOnce(Option<&mut TransposeTiming>) -> Result<(), TransposeError>,
) -> Result<TransposeTiming, TransposeError> {
    let total = Instant::now();
    let mut timing = TransposeTiming::default();
    body(Some(&mut timing))?;
    timing.total = total.elapsed();
    Ok(timing)
}

fn single_changed_axis<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
) -> Option<usize> {
    let source_axes = source.decomposition().map(SpatialAxis::index);
    let destination_axes = destination.decomposition().map(SpatialAxis::index);
    let Ok(changed) = transpose_kernel::single_changed_axis(&source_axes, &destination_axes) else {
        unreachable!("both decompositions have M axes")
    };
    changed
}

fn validate_plan_layout<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
) -> Result<usize, TransposeError> {
    if !source.same_topology(destination) {
        return Err(TransposeError::IncompatibleTopology);
    }
    if source.global_shape() != destination.global_shape() {
        return Err(TransposeError::IncompatibleGlobalShape);
    }
    single_changed_axis(source, destination).ok_or(TransposeError::UnsupportedDecompositionChange)
}

fn build_peer_metadata<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    changed_topology_axis: usize,
) -> Result<Vec<PeerMetadata<N>>, TransposeError> {
    let subcommunicator = source.topology().subcommunicator(changed_topology_axis);
    let peer_count =
        usize::try_from(subcommunicator.size()).map_err(|_| TransposeError::PreparationFailed)?;
    let mut peers = Vec::new();
    peers
        .try_reserve_exact(peer_count)
        .map_err(|_| TransposeError::PreparationFailed)?;
    let mut send_displacement = 0usize;
    let mut receive_displacement = 0usize;
    let local_coords = *source.topology().local_coords();
    let mut one_axis_coordinate = [0i32; 1];

    for peer_index in 0..peer_count {
        let peer_rank =
            Count::try_from(peer_index).map_err(|_| TransposeError::PreparationFailed)?;
        subcommunicator.rank_to_coordinates_into(peer_rank, &mut one_axis_coordinate);
        let peer_coordinate = usize::try_from(one_axis_coordinate[0])
            .map_err(|_| TransposeError::PreparationFailed)?;
        let mut peer_coords = local_coords;
        peer_coords[changed_topology_axis] = peer_coordinate;

        let source_peer_ranges = source
            .ranges_at(peer_coords)
            .map_err(|_| TransposeError::PreparationFailed)?;
        let destination_peer_ranges = destination
            .ranges_at(peer_coords)
            .map_err(|_| TransposeError::PreparationFailed)?;
        let send_region = intersect_ranges(source.local_ranges(), &destination_peer_ranges);
        let receive_region = intersect_ranges(&source_peer_ranges, destination.local_ranges());
        let send_spatial_len = region_spatial_len(&send_region)?;
        let receive_spatial_len = region_spatial_len(&receive_region)?;
        let peer = PeerMetadata {
            peer_rank,
            peer_coordinate,
            send_region,
            receive_region,
            send_spatial_len,
            receive_spatial_len,
            send_spatial_displacement: send_displacement,
            receive_spatial_displacement: receive_displacement,
        };
        peers.push(peer);
        send_displacement = send_displacement
            .checked_add(send_spatial_len)
            .ok_or(TransposeError::PreparationFailed)?;
        receive_displacement = receive_displacement
            .checked_add(receive_spatial_len)
            .ok_or(TransposeError::PreparationFailed)?;
    }
    Ok(peers)
}

fn axis_ranges<const N: usize>(ranges: &[Range<usize>; N]) -> [AxisRange; N] {
    std::array::from_fn(|axis| AxisRange {
        start: ranges[axis].start,
        end: ranges[axis].end,
    })
}

fn kernel_error(error: TransposeKernelError) -> TransposeError {
    match error {
        TransposeKernelError::CountOverflow => TransposeError::CountOverflow,
        TransposeKernelError::PreparationFailed => TransposeError::PreparationFailed,
        TransposeKernelError::OutOfBounds { .. }
        | TransposeKernelError::Duplicate { .. }
        | TransposeKernelError::InvalidDecompositionRank
        | TransposeKernelError::LengthMismatch => {
            unreachable!("transpose wrappers pass N-axis slices and no axis lists")
        }
    }
}

fn intersect_ranges<const N: usize>(
    left: &[Range<usize>; N],
    right: &[Range<usize>; N],
) -> [Range<usize>; N] {
    let mut out = [AxisRange { start: 0, end: 0 }; N];
    let Ok(()) =
        transpose_kernel::intersect_ranges(&axis_ranges(left), &axis_ranges(right), &mut out)
    else {
        unreachable!("all three regions have N axes")
    };
    out.map(|range| range.start..range.end)
}

fn region_spatial_len<const N: usize>(region: &[Range<usize>; N]) -> Result<usize, TransposeError> {
    transpose_kernel::region_spatial_len(&axis_ranges(region)).map_err(kernel_error)
}

fn peer_scaled<const N: usize>(
    peer: &PeerMetadata<N>,
    batch: usize,
) -> Result<(usize, usize, usize, usize), TransposeError> {
    transpose_kernel::peer_scaled(
        peer.send_spatial_len,
        peer.receive_spatial_len,
        peer.send_spatial_displacement,
        peer.receive_spatial_displacement,
        batch,
    )
    .map_err(kernel_error)
}

fn workspace_requirements_for_peers<const N: usize>(
    peers: &[PeerMetadata<N>],
    batch: usize,
    mode: CommunicationMode,
) -> Result<TransposeWorkspaceRequirements, TransposeError> {
    let mut send_len = 0usize;
    let mut receive_len = 0usize;
    for peer in peers {
        let (send_count, receive_count, send_displacement, receive_displacement) =
            peer_scaled(peer, batch)?;
        checked_count(send_count, send_displacement, mode)?;
        checked_count(receive_count, receive_displacement, mode)?;
        send_len = send_len
            .checked_add(send_count)
            .ok_or(TransposeError::CountOverflow)?;
        receive_len = receive_len
            .checked_add(receive_count)
            .ok_or(TransposeError::CountOverflow)?;
    }
    Ok(TransposeWorkspaceRequirements {
        send_len,
        receive_len,
    })
}

fn prepare_exchange_counts<const N: usize>(
    peers: &[PeerMetadata<N>],
    batch: usize,
    coordinate_extent: usize,
    mode: CommunicationMode,
    counts: &mut ExchangeCounts,
) -> Result<(), TransposeError> {
    let requirements = workspace_requirements_for_peers(peers, batch, mode)?;
    let peer_count = peers.len();
    counts.reset(peer_count, mode)?;
    let ExchangeCounts {
        send_counts,
        send_displacements,
        receive_counts,
        receive_displacements,
        validated: _,
    } = counts;

    for peer in peers {
        let index =
            usize::try_from(peer.peer_rank).map_err(|_| TransposeError::PreparationFailed)?;
        if index >= peer_count || peer.peer_coordinate >= coordinate_extent {
            return Err(TransposeError::PreparationFailed);
        }
        let (send_count, receive_count, send_displacement, receive_displacement) =
            peer_scaled(peer, batch)?;

        send_counts[index] =
            checked_partition_count(send_count, send_displacement, requirements.send_len, mode)?;
        if mode == CommunicationMode::AllToAllv {
            send_displacements[index] =
                Count::try_from(send_displacement).map_err(|_| TransposeError::CountOverflow)?;
        }
        receive_counts[index] = checked_partition_count(
            receive_count,
            receive_displacement,
            requirements.receive_len,
            mode,
        )?;
        if mode == CommunicationMode::AllToAllv {
            receive_displacements[index] =
                Count::try_from(receive_displacement).map_err(|_| TransposeError::CountOverflow)?;
        }
    }
    Ok(())
}

fn checked_count(
    count: usize,
    displacement: usize,
    mode: CommunicationMode,
) -> Result<Count, TransposeError> {
    let count = transpose_kernel::checked_mpi_count(
        count,
        displacement,
        mode == CommunicationMode::AllToAllv,
        Count::MAX as usize,
    )
    .map_err(kernel_error)?;
    // The kernel bounded `count` by `Count::MAX`.
    Ok(count as Count)
}

fn checked_partition_count(
    count: usize,
    displacement: usize,
    total: usize,
    mode: CommunicationMode,
) -> Result<Count, TransposeError> {
    let count = transpose_kernel::checked_partition_count(
        count,
        displacement,
        total,
        mode == CommunicationMode::AllToAllv,
        Count::MAX as usize,
    )
    .map_err(kernel_error)?;
    // The kernel bounded `count` by `Count::MAX`.
    Ok(count as Count)
}

fn zero_fill(values: &mut Vec<Count>, len: usize) -> Result<(), TransposeError> {
    values.clear();
    values
        .try_reserve_exact(len)
        .map_err(|_| TransposeError::PreparationFailed)?;
    values.resize(len, 0);
    Ok(())
}

// Bounds the region with metadata only; the elementwise scan survives as the
// #[cfg(test)] reference implementation below, which this must match exactly.
fn validate_region_offsets<const N: usize>(
    local_ranges: &[Range<usize>; N],
    local_shape_memory: &[usize; N],
    permutation: &AxisPermutation<N>,
    local_len: usize,
    storage_len: usize,
    region: &[Range<usize>; N],
    extra_count: usize,
) -> Result<(), TransposeError> {
    transpose_kernel::validate_region_offsets(
        &axis_ranges(local_ranges),
        local_shape_memory,
        &permutation.axes().map(SpatialAxis::index),
        local_len,
        storage_len,
        &axis_ranges(region),
        extra_count,
    )
    .map_err(kernel_error)
}

// The pack and unpack walks no longer map elements individually; this unused
// test-only row-major helper is retained for its original isolated contract.
#[cfg(test)]
#[allow(dead_code)]
fn region_index<const N: usize>(
    region: &[Range<usize>; N],
    mut linear: usize,
) -> Result<[usize; N], TransposeError> {
    let mut shape = [0usize; N];
    for axis in 0..N {
        shape[axis] = region[axis]
            .end
            .checked_sub(region[axis].start)
            .ok_or(TransposeError::PreparationFailed)?;
    }
    let mut index = [0usize; N];
    for axis in (0..N).rev() {
        if shape[axis] == 0 {
            return Err(TransposeError::PreparationFailed);
        }
        index[axis] = region[axis].start + linear % shape[axis];
        linear /= shape[axis];
    }
    Ok(index)
}

/// The local pencil metadata that the region walk needs. It is a plain slice
/// of the pencil's published layout so that the walk can be compared against an
/// elementwise reference without an MPI topology.
struct LocalLayout<'a, const N: usize> {
    local_ranges: &'a [Range<usize>; N],
    shape_memory: [usize; N],
    permutation: &'a AxisPermutation<N>,
    local_len: usize,
}

impl<'a, const N: usize> LocalLayout<'a, N> {
    fn new<const M: usize>(pencil: &'a Pencil<N, M>) -> Self {
        Self {
            local_ranges: pencil.local_ranges(),
            shape_memory: pencil.local_shape_memory(),
            permutation: pencil.permutation(),
            local_len: pencil.local_len(),
        }
    }
}

/// Precomputed memory walk for one peer region in a chosen axis order.
///
/// The walk carries an odometer over axes 1..N of that order (logical order for
/// `region_walk`, wire order for `permuted_region_walk`) and copies axis 0 as a run.
struct RegionWalk<const N: usize> {
    /// Memory offset of the region's start corner inside one extra block.
    start: usize,
    /// Memory stride of each walk axis.
    stride: [usize; N],
    /// Region extent along each walk axis.
    extent: [usize; N],
    /// Number of odometer positions over walk axes 1..N.
    outer_len: usize,
    /// Number of elements along walk axis 0.
    run_len: usize,
    /// Memory stride of walk axis 0.
    run_stride: usize,
    /// Largest memory offset the walk reaches inside one extra block.
    max_offset: usize,
}

/// Selects the axis order of packed peer payloads from the agreed source and
/// destination permutations. Using `source` guarantees `run_stride == 1`
/// (contiguous `memcpy`) during packing; for 3D pairs where `destination`'s
/// contiguous axis is `source`'s outermost axis while `source`'s contiguous
/// axis is `destination`'s middle axis, using `destination` instead guarantees
/// contiguous `memcpy` during unpacking and steers packing onto the `stride[1] == 1`
/// cache-oblivious 2D transpose path rather than `stride[2] == 1`.
fn choose_wire_permutation<const N: usize>(
    source: &AxisPermutation<N>,
    destination: &AxisPermutation<N>,
) -> [usize; N] {
    let src = source.axes().map(SpatialAxis::index);
    let dst = destination.axes().map(SpatialAxis::index);
    if N == 3 && dst[0] == src[2] && src[0] == dst[1] {
        dst
    } else {
        src
    }
}

fn permuted_region_walk<const N: usize>(
    layout: &LocalLayout<'_, N>,
    region: &[Range<usize>; N],
    wire_perm: &[usize; N],
) -> Result<RegionWalk<N>, TransposeError> {
    let mut wire_inv = [0usize; N];
    for (wire_axis, &logical_axis) in wire_perm.iter().enumerate() {
        wire_inv[logical_axis] = wire_axis;
    }
    let local_ranges: [Range<usize>; N] =
        std::array::from_fn(|k| layout.local_ranges[wire_perm[k]].clone());
    let region_w: [Range<usize>; N] = std::array::from_fn(|k| region[wire_perm[k]].clone());
    let perm_w: [usize; N] =
        std::array::from_fn(|m| wire_inv[layout.permutation.axes()[m].index()]);
    let mut stride = [0usize; N];
    let mut extent = [0usize; N];
    let summary = transpose_kernel::build_region_walk(
        &axis_ranges(&local_ranges),
        &layout.shape_memory,
        &perm_w,
        &axis_ranges(&region_w),
        &mut stride,
        &mut extent,
    )
    .map_err(kernel_error)?;
    Ok(RegionWalk {
        start: summary.start,
        stride,
        extent,
        outer_len: summary.outer_len,
        run_len: summary.run_len,
        run_stride: summary.run_stride,
        max_offset: summary.max_offset,
    })
}

fn region_walk<const N: usize>(
    layout: &LocalLayout<'_, N>,
    region: &[Range<usize>; N],
) -> Result<RegionWalk<N>, TransposeError> {
    let mut stride = [0usize; N];
    let mut extent = [0usize; N];
    let summary = transpose_kernel::build_region_walk(
        &axis_ranges(layout.local_ranges),
        &layout.shape_memory,
        &layout.permutation.axes().map(SpatialAxis::index),
        &axis_ranges(region),
        &mut stride,
        &mut extent,
    )
    .map_err(kernel_error)?;
    Ok(RegionWalk {
        start: summary.start,
        stride,
        extent,
        outer_len: summary.outer_len,
        run_len: summary.run_len,
        run_stride: summary.run_stride,
        max_offset: summary.max_offset,
    })
}

/// Advances the odometer over the outer walk axes to the next payload
/// position. The payload order is column-major in the walk's axis order, so
/// only the storage offset needs carrying.
///
/// A wrapping axis first gives back the advance it already accumulated
/// (`counter * stride`) rather than adding its stride and subtracting the whole
/// extent afterwards. The stride of a length-1 axis is not bounded by
/// `max_offset` (that axis contributes `0 * stride` to the span), so the
/// add-first form can overflow `usize` even though every visited offset is
/// inside the region.
#[inline]
fn advance_region<const N: usize>(
    walk: &RegionWalk<N>,
    counter: &mut [usize; N],
    offset: &mut usize,
) {
    let Ok(next) =
        transpose_kernel::advance_region_outer(&walk.extent, &walk.stride, counter, *offset)
    else {
        unreachable!("region walk preflight bounds every visited offset")
    };
    *offset = next;
}

/// The `expect` messages of the shared send/receive region transfer.
struct RegionMessages {
    region: &'static str,
    offset: &'static str,
    displacement: &'static str,
    segment: &'static str,
    payload: &'static str,
    index: &'static str,
}

const SEND_REGION_MESSAGES: RegionMessages = RegionMessages {
    region: "checked exchange preflight validated send region",
    offset: "checked exchange preflight validated source offset",
    displacement: "checked exchange preflight validated send displacement",
    segment: "checked exchange preflight validated send segment",
    payload: "checked exchange preflight validated send payload",
    index: "checked exchange preflight validated send index",
};

const RECEIVE_REGION_MESSAGES: RegionMessages = RegionMessages {
    region: "checked exchange preflight validated receive region",
    offset: "checked exchange preflight validated destination offset",
    displacement: "checked exchange preflight validated receive displacement",
    segment: "checked exchange preflight validated receive segment",
    payload: "checked exchange preflight validated receive payload",
    index: "checked exchange preflight validated receive index",
};

#[inline]
fn copy_run<T: Copy>(
    destination: &mut [T],
    destination_stride: usize,
    source: &[T],
    source_stride: usize,
    len: usize,
) {
    if destination_stride == 1 && source_stride == 1 {
        destination[..len].copy_from_slice(&source[..len]);
    } else {
        for index in 0..len {
            destination[index * destination_stride] = source[index * source_stride];
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Strided2d {
    pub(crate) src_base: usize,
    pub(crate) dst_base: usize,
    pub(crate) src_col_stride: usize,
    pub(crate) dst_row_stride: usize,
}

/// Cache-oblivious recursive 2D transpose where `src` is contiguous along
/// `rows` and `dst` is contiguous along `cols`, writing each element via
/// `copy_elem`. Uses divide-and-conquer rather than architecture-specific cache
/// tile constants.
fn copy_2d_oblivious_with<T, F>(
    src: &[T],
    dst: &mut [T],
    desc: Strided2d,
    rows: Range<usize>,
    cols: Range<usize>,
    copy_elem: &mut F,
) where
    F: FnMut(&mut T, &T),
{
    // Amortizes recursive call overhead without encoding any hardware cache size.
    const RECURSION_BASE: usize = 16;
    let dr = rows.end - rows.start;
    let dc = cols.end - cols.start;
    if dr <= RECURSION_BASE && dc <= RECURSION_BASE {
        for r in rows {
            let d_row = desc.dst_base + r * desc.dst_row_stride;
            let s_r = desc.src_base + r;
            for c in cols.clone() {
                copy_elem(&mut dst[d_row + c], &src[s_r + c * desc.src_col_stride]);
            }
        }
        return;
    }
    if dr >= dc {
        let mid = rows.start + dr / 2;
        copy_2d_oblivious_with(src, dst, desc, rows.start..mid, cols.clone(), copy_elem);
        copy_2d_oblivious_with(src, dst, desc, mid..rows.end, cols, copy_elem);
    } else {
        let mid = cols.start + dc / 2;
        copy_2d_oblivious_with(src, dst, desc, rows.clone(), cols.start..mid, copy_elem);
        copy_2d_oblivious_with(src, dst, desc, rows, mid..cols.end, copy_elem);
    }
}

/// Cache-oblivious 2D transpose for `Copy` elements (distributed pack/unpack
/// and self-region transfer), preserving plain bitwise assignment without
/// invoking `Clone::clone_from`.
fn copy_2d_oblivious_copy<T: Copy>(
    src: &[T],
    dst: &mut [T],
    desc: Strided2d,
    rows: Range<usize>,
    cols: Range<usize>,
) {
    copy_2d_oblivious_with(src, dst, desc, rows, cols, &mut |dst_elem, src_elem| {
        *dst_elem = *src_elem;
    });
}

/// Cache-oblivious 2D transpose for `Clone` elements (process-local transpose).
pub(crate) fn copy_2d_oblivious_clone<T: Clone>(
    src: &[T],
    dst: &mut [T],
    desc: Strided2d,
    rows: Range<usize>,
    cols: Range<usize>,
) {
    copy_2d_oblivious_with(src, dst, desc, rows, cols, &mut |dst_elem, src_elem| {
        dst_elem.clone_from(src_elem);
    });
}

/// Copies one region between pencil storage and its contiguous payload form in
/// `walk`'s axis order (wire-permuted when constructed by `permuted_region_walk`
/// for `transfer_region_regions`, or logical column-major for `region_walk`).
///
/// The payload is a packed run per odometer position, so it needs no second
/// walk: its offset starts at zero and advances by `run_len`. The storage side
/// starts at `walk.start` inside the storage slice. `PAYLOAD_IS_DESTINATION`
/// selects packing (storage to payload) or unpacking (payload to storage) at
/// compile time, so the per-run direction test disappears from the loop.
fn copy_region_payload<T: Copy, const N: usize, const PAYLOAD_IS_DESTINATION: bool>(
    walk: &RegionWalk<N>,
    source: &[T],
    destination: &mut [T],
) {
    if walk.run_len == 0 {
        return;
    }
    if walk.run_stride > 1 {
        if N == 3 && walk.stride[1] == 1 {
            let nx = walk.run_len;
            let ny = walk.extent[1];
            let nz = walk.extent[2];
            let plane = nx * ny;
            for z in 0..nz {
                let p_base = z * plane;
                let s_base = walk.start + z * walk.stride[2];
                if PAYLOAD_IS_DESTINATION {
                    copy_2d_oblivious_copy(
                        source,
                        destination,
                        Strided2d {
                            src_base: s_base,
                            dst_base: p_base,
                            src_col_stride: walk.run_stride,
                            dst_row_stride: nx,
                        },
                        0..ny,
                        0..nx,
                    );
                } else {
                    copy_2d_oblivious_copy(
                        source,
                        destination,
                        Strided2d {
                            src_base: p_base,
                            dst_base: s_base,
                            src_col_stride: nx,
                            dst_row_stride: walk.run_stride,
                        },
                        0..nx,
                        0..ny,
                    );
                }
            }
            return;
        }
        if N == 3 && walk.stride[2] == 1 {
            let nx = walk.run_len;
            let ny = walk.extent[1];
            let nz = walk.extent[2];
            let plane = nx * ny;
            for y in 0..ny {
                let p_base = y * nx;
                let s_base = walk.start + y * walk.stride[1];
                if PAYLOAD_IS_DESTINATION {
                    copy_2d_oblivious_copy(
                        source,
                        destination,
                        Strided2d {
                            src_base: s_base,
                            dst_base: p_base,
                            src_col_stride: walk.run_stride,
                            dst_row_stride: plane,
                        },
                        0..nz,
                        0..nx,
                    );
                } else {
                    copy_2d_oblivious_copy(
                        source,
                        destination,
                        Strided2d {
                            src_base: p_base,
                            dst_base: s_base,
                            src_col_stride: plane,
                            dst_row_stride: walk.run_stride,
                        },
                        0..nx,
                        0..nz,
                    );
                }
            }
            return;
        }
        if N == 2 && walk.stride[1] == 1 {
            let nx = walk.run_len;
            let ny = walk.extent[1];
            if PAYLOAD_IS_DESTINATION {
                copy_2d_oblivious_copy(
                    source,
                    destination,
                    Strided2d {
                        src_base: walk.start,
                        dst_base: 0,
                        src_col_stride: walk.run_stride,
                        dst_row_stride: nx,
                    },
                    0..ny,
                    0..nx,
                );
            } else {
                copy_2d_oblivious_copy(
                    source,
                    destination,
                    Strided2d {
                        src_base: 0,
                        dst_base: walk.start,
                        src_col_stride: nx,
                        dst_row_stride: walk.run_stride,
                    },
                    0..nx,
                    0..ny,
                );
            }
            return;
        }
    }
    let mut counter = [0usize; N];
    let mut storage_offset = walk.start;
    let mut payload_offset = 0usize;
    for position in 0..walk.outer_len {
        let payload_end = payload_offset + walk.run_len;
        if PAYLOAD_IS_DESTINATION {
            copy_run(
                &mut destination[payload_offset..payload_end],
                1,
                &source[storage_offset..],
                walk.run_stride,
                walk.run_len,
            );
        } else {
            copy_run(
                &mut destination[storage_offset..],
                walk.run_stride,
                &source[payload_offset..payload_end],
                1,
                walk.run_len,
            );
        }
        payload_offset = payload_end;
        if position + 1 == walk.outer_len {
            break;
        }
        advance_region(walk, &mut counter, &mut storage_offset);
    }
}

/// Transfers one direction of a checked exchange, selecting the peer's send or
/// receive region and displacement. `PAYLOAD_IS_DESTINATION` selects packing
/// (storage to payload) or unpacking (payload to storage) at compile time.
#[allow(clippy::too_many_arguments)]
fn transfer_region_regions<T: Copy, const N: usize, const PAYLOAD_IS_DESTINATION: bool>(
    peers: &[PeerMetadata<N>],
    skip_peer_coordinate: Option<usize>,
    packed_self: Option<(usize, &[T])>,
    layout: &LocalLayout<'_, N>,
    wire_perm: &[usize; N],
    extra_count: usize,
    source: &[T],
    destination: &mut [T],
) {
    if extra_count == 0 {
        return;
    }
    for peer in peers {
        let (region, spatial_len, displacement, messages) = if PAYLOAD_IS_DESTINATION {
            (
                &peer.send_region,
                peer.send_spatial_len,
                peer.send_spatial_displacement,
                &SEND_REGION_MESSAGES,
            )
        } else {
            (
                &peer.receive_region,
                peer.receive_spatial_len,
                peer.receive_spatial_displacement,
                &RECEIVE_REGION_MESSAGES,
            )
        };
        if skip_peer_coordinate == Some(peer.peer_coordinate) || spatial_len == 0 {
            continue;
        }
        // The self intersection is the same rectangle on both sides, but the
        // two prefix sums need not agree. The receive hole has no payload.
        let (source, displacement) = match packed_self {
            Some((coord, send)) if coord == peer.peer_coordinate => {
                (send, peer.send_spatial_displacement)
            }
            _ => (source, displacement),
        };
        let storage_walk = permuted_region_walk(layout, region, wire_perm).expect(messages.region);
        debug_assert_eq!(storage_walk.outer_len * storage_walk.run_len, spatial_len);
        let max_offset = (extra_count - 1)
            .checked_mul(layout.local_len)
            .and_then(|extra_offset| extra_offset.checked_add(storage_walk.max_offset))
            .unwrap_or_else(|| panic!("{}", messages.offset));
        debug_assert!(max_offset < layout.local_len.saturating_mul(extra_count));
        let segment_start = displacement
            .checked_mul(extra_count)
            .unwrap_or_else(|| panic!("{}", messages.displacement));
        for extra_linear in 0..extra_count {
            let storage_offset = extra_linear
                .checked_mul(layout.local_len)
                .unwrap_or_else(|| panic!("{}", messages.offset));
            let payload_offset = segment_start
                .checked_add(
                    extra_linear
                        .checked_mul(spatial_len)
                        .unwrap_or_else(|| panic!("{}", messages.segment)),
                )
                .unwrap_or_else(|| panic!("{}", messages.payload));
            let payload_end = payload_offset
                .checked_add(spatial_len)
                .unwrap_or_else(|| panic!("{}", messages.index));
            if PAYLOAD_IS_DESTINATION {
                copy_region_payload::<T, N, true>(
                    &storage_walk,
                    &source[storage_offset..],
                    &mut destination[payload_offset..payload_end],
                );
            } else {
                copy_region_payload::<T, N, false>(
                    &storage_walk,
                    &source[payload_offset..payload_end],
                    &mut destination[storage_offset..],
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_source_regions_skipping<T: Copy, const N: usize>(
    peers: &[PeerMetadata<N>],
    skip_peer_coordinate: Option<usize>,
    layout: &LocalLayout<'_, N>,
    wire_perm: &[usize; N],
    source_storage: &[T],
    send_buffer: &mut [T],
    send_len: usize,
    extra_count: usize,
) {
    debug_assert_eq!(send_buffer.len(), send_len);
    transfer_region_regions::<T, N, true>(
        peers,
        skip_peer_coordinate,
        None,
        layout,
        wire_perm,
        extra_count,
        source_storage,
        send_buffer,
    );
}

#[cfg(test)]
fn pack_source_regions<T: Copy, const N: usize>(
    peers: &[PeerMetadata<N>],
    layout: &LocalLayout<'_, N>,
    source_storage: &[T],
    send_buffer: &mut [T],
    send_len: usize,
    extra_count: usize,
) {
    let identity = std::array::from_fn(|i| i);
    pack_source_regions_skipping(
        peers,
        None,
        layout,
        &identity,
        source_storage,
        send_buffer,
        send_len,
        extra_count,
    );
}

pub(crate) fn pack_source<T: Copy, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    skip_peer_coordinate: Option<usize>,
    source_storage: &[T],
    send_buffer: &mut [T],
    send_len: usize,
    extra_count: usize,
) {
    pack_source_regions_skipping(
        plan.peers(),
        skip_peer_coordinate,
        &LocalLayout::new(plan.source()),
        plan.wire_perm(),
        source_storage,
        send_buffer,
        send_len,
        extra_count,
    );
}

fn unpack_destination_regions_skipping<T: Copy, const N: usize>(
    peers: &[PeerMetadata<N>],
    skip_peer_coordinate: Option<usize>,
    layout: &LocalLayout<'_, N>,
    wire_perm: &[usize; N],
    destination_storage: &mut [T],
    receive_buffer: &[T],
    extra_count: usize,
) {
    transfer_region_regions::<T, N, false>(
        peers,
        skip_peer_coordinate,
        None,
        layout,
        wire_perm,
        extra_count,
        receive_buffer,
        destination_storage,
    );
}

#[cfg(test)]
fn unpack_destination_regions<T: Copy, const N: usize>(
    peers: &[PeerMetadata<N>],
    layout: &LocalLayout<'_, N>,
    destination_storage: &mut [T],
    receive_buffer: &[T],
    extra_count: usize,
) {
    let identity = std::array::from_fn(|i| i);
    unpack_destination_regions_skipping(
        peers,
        None,
        layout,
        &identity,
        destination_storage,
        receive_buffer,
        extra_count,
    );
}

pub(crate) fn unpack_destination<T: Copy, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    skip_peer_coordinate: Option<usize>,
    destination_storage: &mut [T],
    receive_buffer: &[T],
    extra_count: usize,
) {
    unpack_destination_regions_skipping(
        plan.peers(),
        skip_peer_coordinate,
        &LocalLayout::new(plan.destination()),
        plan.wire_perm(),
        destination_storage,
        receive_buffer,
        extra_count,
    );
}

pub(crate) fn unpack_in_place<T: Copy, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    destination: &mut [T],
    send: &[T],
    receive: &[T],
    extra_count: usize,
) {
    let packed_self = Some((plan.self_peer().peer_coordinate, send));
    transfer_region_regions::<T, N, false>(
        plan.peers(),
        None,
        packed_self,
        &LocalLayout::new(plan.destination()),
        plan.wire_perm(),
        extra_count,
        receive,
        destination,
    );
}

/// Copies one region between two pencil layouts in logical column-major order.
fn copy_region_between<T: Copy, const N: usize>(
    source_walk: &RegionWalk<N>,
    destination_walk: &RegionWalk<N>,
    source_storage: &[T],
    destination_storage: &mut [T],
) {
    if source_walk.run_len == 0 {
        return;
    }
    debug_assert_eq!(source_walk.outer_len, destination_walk.outer_len);
    debug_assert_eq!(source_walk.run_len, destination_walk.run_len);
    debug_assert_eq!(source_walk.extent, destination_walk.extent);
    if N == 3 && !(source_walk.run_stride == 1 && destination_walk.run_stride == 1) {
        let pair = if source_walk.run_stride == 1 && destination_walk.stride[1] == 1 {
            Some((0, 1))
        } else if destination_walk.run_stride == 1 && source_walk.stride[1] == 1 {
            Some((1, 0))
        } else if source_walk.run_stride == 1 && destination_walk.stride[2] == 1 {
            Some((0, 2))
        } else if destination_walk.run_stride == 1 && source_walk.stride[2] == 1 {
            Some((2, 0))
        } else if source_walk.stride[1] == 1 && destination_walk.stride[2] == 1 {
            Some((1, 2))
        } else if source_walk.stride[2] == 1 && destination_walk.stride[1] == 1 {
            Some((2, 1))
        } else {
            None
        };
        if let Some((s_axis, d_axis)) = pair {
            let o_axis = 3 - s_axis - d_axis;
            let o_extent = source_walk.extent[o_axis];
            let s_extent = source_walk.extent[s_axis];
            let d_extent = source_walk.extent[d_axis];
            let o_src_stride = source_walk.stride[o_axis];
            let o_dst_stride = destination_walk.stride[o_axis];
            let src_col_stride = source_walk.stride[d_axis];
            let dst_row_stride = destination_walk.stride[s_axis];
            for o in 0..o_extent {
                copy_2d_oblivious_copy(
                    source_storage,
                    destination_storage,
                    Strided2d {
                        src_base: source_walk.start + o * o_src_stride,
                        dst_base: destination_walk.start + o * o_dst_stride,
                        src_col_stride,
                        dst_row_stride,
                    },
                    0..s_extent,
                    0..d_extent,
                );
            }
            return;
        }
    }
    let mut source_counter = [0usize; N];
    let mut destination_counter = [0usize; N];
    let mut source_offset = source_walk.start;
    let mut destination_offset = destination_walk.start;
    for position in 0..source_walk.outer_len {
        copy_run(
            &mut destination_storage[destination_offset..],
            destination_walk.run_stride,
            &source_storage[source_offset..],
            source_walk.run_stride,
            source_walk.run_len,
        );
        if position + 1 == source_walk.outer_len {
            break;
        }
        advance_region(source_walk, &mut source_counter, &mut source_offset);
        advance_region(
            destination_walk,
            &mut destination_counter,
            &mut destination_offset,
        );
    }
}

fn copy_self_region_regions<T: Copy, const N: usize>(
    source_layout: &LocalLayout<'_, N>,
    source_region: &[Range<usize>; N],
    source_storage: &[T],
    destination_layout: &LocalLayout<'_, N>,
    destination_region: &[Range<usize>; N],
    destination_storage: &mut [T],
    extra_count: usize,
) {
    if extra_count == 0 {
        return;
    }
    let spatial_len = region_spatial_len(source_region)
        .expect("checked exchange preflight validated self send region");
    if spatial_len == 0 {
        return;
    }
    let source_walk = region_walk(source_layout, source_region)
        .expect("checked exchange preflight validated self send region");
    let destination_walk = region_walk(destination_layout, destination_region)
        .expect("checked exchange preflight validated self receive region");
    debug_assert_eq!(source_walk.outer_len * source_walk.run_len, spatial_len);
    debug_assert_eq!(
        destination_walk.outer_len * destination_walk.run_len,
        spatial_len
    );
    for extra_linear in 0..extra_count {
        let source_extra_offset = extra_linear
            .checked_mul(source_layout.local_len)
            .expect("checked exchange preflight validated source offset");
        let destination_extra_offset = extra_linear
            .checked_mul(destination_layout.local_len)
            .expect("checked exchange preflight validated destination offset");
        copy_region_between(
            &source_walk,
            &destination_walk,
            &source_storage[source_extra_offset..],
            &mut destination_storage[destination_extra_offset..],
        );
    }
}

pub(crate) fn copy_self_region<T: Copy, const N: usize, const M: usize>(
    peer: &PeerMetadata<N>,
    source_pencil: &Pencil<N, M>,
    source_storage: &[T],
    destination_pencil: &Pencil<N, M>,
    destination_storage: &mut [T],
    extra_count: usize,
) {
    copy_self_region_regions(
        &LocalLayout::new(source_pencil),
        &peer.send_region,
        source_storage,
        &LocalLayout::new(destination_pencil),
        &peer.receive_region,
        destination_storage,
        extra_count,
    );
}

fn plan_descriptor_len<const N: usize, const M: usize>() -> Result<usize, ()> {
    match transpose_kernel::plan_descriptor_len(N, M) {
        Ok(len) => Ok(len),
        Err(TransposeKernelError::CountOverflow) => Err(()),
        Err(_) => unreachable!("the descriptor length reports only count overflow"),
    }
}

fn build_plan_descriptor<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    operation: u64,
) -> Result<Vec<u64>, ()> {
    let len = plan_descriptor_len::<N, M>()?;
    let mut descriptor = Vec::new();
    descriptor.try_reserve_exact(len).map_err(|_| ())?;
    descriptor.push(DESCRIPTOR_SCHEMA);
    descriptor.push(LAYOUT_COLUMN_MAJOR);
    descriptor.push(operation);
    descriptor.push(N as u64);
    descriptor.push(M as u64);
    descriptor.push(changed_axis_sentinel(source, destination));
    append_usizes(&mut descriptor, source.topology().process_grid());
    append_usizes(&mut descriptor, destination.topology().process_grid());
    append_pencil_values(&mut descriptor, source);
    append_pencil_values(&mut descriptor, destination);
    if descriptor.len() != len {
        return Err(());
    }
    Ok(descriptor)
}

fn append_pencil_values<const N: usize, const M: usize>(
    descriptor: &mut Vec<u64>,
    pencil: &Pencil<N, M>,
) {
    append_usizes(descriptor, pencil.global_shape());
    descriptor.extend(
        pencil
            .decomposition()
            .iter()
            .map(|axis| axis.index() as u64),
    );
    descriptor.extend(
        pencil
            .permutation()
            .axes()
            .iter()
            .map(|axis| axis.index() as u64),
    );
}

fn changed_axis_sentinel<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
) -> u64 {
    single_changed_axis(source, destination).map_or(INVALID_AXIS, |axis| axis as u64)
}

fn append_usizes(descriptor: &mut Vec<u64>, values: &[usize]) {
    descriptor.extend(values.iter().copied().map(|value| value as u64));
}

/// Agrees the execution descriptor and local preflight result via the shared
/// chunked complemented-MAX agreement in `preflight.rs` (`DescriptorAgreement`
/// and `agree_descriptor_and_preflight`).
///
/// Descriptor mismatch always takes priority over preflight failure, and a
/// rank-local preflight error wins locally over `CollectivePreconditionFailed`.
pub(crate) fn agree_execute_descriptor_and_preflight<C, T, R, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    communicator: &C,
    source_extra_shape: &ExtraShape,
    destination_extra_shape: &ExtraShape,
    operation: u64,
    preflight: impl FnOnce() -> Result<R, TransposeError>,
) -> Result<R, TransposeError>
where
    C: CommunicatorCollectives,
    T: Equivalence,
{
    let (len, words) = checked_execute_words::<_, T, N, M>(
        plan,
        communicator,
        source_extra_shape,
        destination_extra_shape,
        operation,
    )?;
    let agreement = DescriptorAgreement::begin(communicator, len, words);
    agree_descriptor_and_preflight(
        communicator,
        &agreement,
        preflight(),
        TransposeError::CollectiveDescriptorMismatch,
        TransposeError::CollectivePreconditionFailed,
    )
}

/// Only a matching fixed header permits variable-sized reductions.
pub(crate) fn checked_execute_words<
    'a,
    C: CommunicatorCollectives,
    T: Equivalence,
    const N: usize,
    const M: usize,
>(
    plan: &'a TransposePlanCore<N, M>,
    communicator: &C,
    source_extra_shape: &'a ExtraShape,
    destination_extra_shape: &'a ExtraShape,
    operation: u64,
) -> Result<(usize, impl Iterator<Item = u64> + 'a), TransposeError> {
    let descriptor =
        execute_descriptor::<T, N, M>(plan, source_extra_shape, destination_extra_shape, operation);
    let len = execute_descriptor_len::<T, N, M>(plan, source_extra_shape, destination_extra_shape);
    debug_assert_eq!(len, descriptor.clone().count());
    let header = [DESCRIPTOR_SCHEMA, operation, N as u64, M as u64, len as u64];
    if !agree_header(communicator, header) {
        return Err(TransposeError::CollectiveDescriptorMismatch);
    }
    Ok((len, descriptor))
}

fn execute_descriptor_len<T: Equivalence, const N: usize, const M: usize>(
    plan: &TransposePlanCore<N, M>,
    source_extra_shape: &ExtraShape,
    destination_extra_shape: &ExtraShape,
) -> usize {
    4 + plan.descriptor.len()
        + (1 + source_extra_shape.dimensions().len())
        + (1 + destination_extra_shape.dimensions().len())
        + 2
        + (1 + type_name::<T>().len().div_ceil(8))
        + (1 + type_name::<<T as Equivalence>::Out>().len().div_ceil(8))
}

/// The execution descriptor words, generated without allocating.
fn execute_descriptor<'a, T: Equivalence, const N: usize, const M: usize>(
    plan: &'a TransposePlanCore<N, M>,
    source_extra_shape: &'a ExtraShape,
    destination_extra_shape: &'a ExtraShape,
    operation: u64,
) -> impl Iterator<Item = u64> + Clone + 'a {
    [DESCRIPTOR_SCHEMA, operation, N as u64, M as u64]
        .into_iter()
        .chain(plan.descriptor.iter().copied())
        .chain(shape_words(source_extra_shape))
        .chain(shape_words(destination_extra_shape))
        .chain([size_of::<T>() as u64, align_of::<T>() as u64])
        .chain(name_words(type_name::<T>()))
        .chain(name_words(type_name::<<T as Equivalence>::Out>()))
}

fn shape_words(shape: &ExtraShape) -> impl Iterator<Item = u64> + Clone + '_ {
    iter::once(shape.dimensions().len() as u64)
        .chain(shape.dimensions().iter().map(|&dimension| dimension as u64))
}

/// The byte length, then the bytes packed eight per little-endian word.
fn name_words(name: &'static str) -> impl Iterator<Item = u64> + Clone {
    iter::once(name.len() as u64).chain(name.as_bytes().chunks(8).map(|bytes| {
        let mut word = [0; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        u64::from_le_bytes(word)
    }))
}

/// Returns whether every rank reported `true` through one MIN all-reduce.
pub(crate) fn collective_valid<C: CommunicatorCollectives>(comm: &C, local_valid: bool) -> bool {
    let value = i32::from(local_valid);
    let mut result = 0i32;
    comm.all_reduce_into(&value, &mut result, SystemOperation::min());
    result != 0
}

#[cfg(test)]
#[path = "tests/transpose.rs"]
mod tests;
