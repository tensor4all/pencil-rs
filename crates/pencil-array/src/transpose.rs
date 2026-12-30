use std::{
    any::type_name,
    fmt,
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
    transpose_kernel::{
        self, AxisRange, DESCRIPTOR_SCHEMA, ExchangeKey, PeerSegment, TransposeKernelError,
    },
};

pub(crate) use crate::preflight::agree_preflight;

mod unpack;
use unpack::Region;
pub(crate) use unpack::{Serial, Unpack, for_each_slab};

const LAYOUT_COLUMN_MAJOR: u64 = 0x434d_0001;
/// The largest MPI element count, as a `usize` for the transpose kernels.
const COUNT_MAX: usize = Count::MAX as usize;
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
    const fn pick(self, alltoallv: u64, p2p: u64) -> u64 {
        match self {
            Self::AllToAllv => alltoallv,
            Self::PointToPoint => p2p,
        }
    }

    pub(crate) fn new_operation(self) -> u64 {
        self.pick(OPERATION_ALLTOALLV_NEW, OPERATION_POINT_TO_POINT_NEW)
    }

    pub(crate) fn views_operation(self) -> u64 {
        self.pick(OPERATION_ALLTOALLV_VIEWS, OPERATION_POINT_TO_POINT_VIEWS)
    }

    pub(crate) fn in_place_operation(self) -> u64 {
        self.pick(
            OPERATION_ALLTOALLV_IN_PLACE,
            OPERATION_POINT_TO_POINT_IN_PLACE,
        )
    }

    pub(crate) fn timed_views_operation(self) -> u64 {
        self.pick(
            OPERATION_ALLTOALLV_TIMED_VIEWS,
            OPERATION_POINT_TO_POINT_TIMED_VIEWS,
        )
    }

    pub(crate) fn timed_in_place_operation(self) -> u64 {
        self.pick(
            OPERATION_ALLTOALLV_TIMED_IN_PLACE,
            OPERATION_POINT_TO_POINT_TIMED_IN_PLACE,
        )
    }

    pub(crate) fn callback_operation(self) -> u64 {
        self.pick(OPERATION_ALLTOALLV_VIEWS, OPERATION_POINT_TO_POINT_CALLBACK)
    }

    pub(crate) fn callback_in_place_operation(self) -> u64 {
        self.pick(
            OPERATION_ALLTOALLV_IN_PLACE,
            OPERATION_POINT_TO_POINT_CALLBACK_IN_PLACE,
        )
    }
}

/// Errors returned by checked Alltoallv and point-to-point transposes.
///
/// Ordinary preflight errors are agreed across the source topology before
/// payload communication (MPI failures, panics, and rank loss have no global recovery guarantee).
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

/// Initialized send/receive storage shared by distributed transpose plans.
///
/// Local and noncollective: execution checks `Vec::len` (ignoring excess
/// capacity) and uses only required prefixes without resizing or reallocating.
/// Ordinary preflight errors preserve both vectors.
#[derive(Debug)]
pub struct TransposeWorkspace<T> {
    pub(crate) send_buffer: Vec<T>,
    pub(crate) receive_buffer: Vec<T>,
}

impl fmt::Debug for AxisRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

impl fmt::Debug for PeerSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerSegment")
            .field("rank", &self.rank)
            .field("coordinate", &self.coordinate)
            .field("send_len", &self.send_len)
            .field("receive_len", &self.receive_len)
            .field("send_displacement", &self.send_displacement)
            .field("receive_displacement", &self.receive_displacement)
            .finish()
    }
}

impl fmt::Debug for ExchangeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExchangeKey")
            .field("extra_count", &self.extra_count)
            .field("source_len", &self.source_len)
            .field("destination_len", &self.destination_len)
            .finish()
    }
}

impl PartialEq for ExchangeKey {
    fn eq(&self, other: &Self) -> bool {
        (self.extra_count, self.source_len, self.destination_len)
            == (other.extra_count, other.source_len, other.destination_len)
    }
}

/// Per-peer counts, indexed by subcommunicator rank. Displacements are filled
/// only for Alltoallv; point-to-point uses the `PeerSegment` `usize` values.
#[derive(Debug, Default)]
pub(crate) struct ExchangeCounts {
    pub(crate) send_counts: Vec<Count>,
    pub(crate) send_displacements: Vec<Count>,
    pub(crate) receive_counts: Vec<Count>,
    pub(crate) receive_displacements: Vec<Count>,
    validated: Option<ExchangeKey>,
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
    /// Wraps initialized `send` and `receive` vectors locally (`Vec::len`-checked, never resized).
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

/// Rank-local initialized send/receive lengths for one transpose and extra shape
/// (computed locally via checked `usize` arithmetic plus transport `mpi::Count` checks).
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
    pub(crate) source: Arc<Pencil<N, M>>,
    pub(crate) destination: Arc<Pencil<N, M>>,
    pub(crate) changed_topology_axis: usize,
    pub(crate) wire_perm: [usize; N],
    /// One entry per subcommunicator rank, in rank order.
    pub(crate) segments: Vec<PeerSegment>,
    /// The send regions of the peers, then their receive regions (`send_regions`,
    /// `receive_regions`).
    pub(crate) regions: Vec<[AxisRange; N]>,
    pub(crate) self_peer_index: usize,
    // Sized for `peers` at construction. Each preflight moves the storage into
    // its `PreparedExchange`, which refills it and hands it back on drop, so
    // executions do not allocate and nothing stays locked while MPI runs user
    // datatype code. shortcut: an Alltoallv nested in that code finds the slot
    // empty and allocates; keep a second slot if nested calls become hot.
    counts: Mutex<ExchangeCounts>,
    descriptor: Vec<u64>,
    mode: CommunicationMode,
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

impl<'a> AsRef<Self> for PreparedExchange<'a> {
    fn as_ref(&self) -> &Self {
        self
    }
}

#[derive(Debug)]
pub(crate) struct PreparedInPlace<'a> {
    pub(crate) destination_index: usize,
    pub(crate) exchange: PreparedExchange<'a>,
}

impl<'a> AsRef<PreparedExchange<'a>> for PreparedInPlace<'a> {
    fn as_ref(&self) -> &PreparedExchange<'a> {
        &self.exchange
    }
}

impl<const N: usize, const M: usize> TransposePlanCore<N, M> {
    /// Collectively validates and builds a distributed transpose plan on the source
    /// communicator (agrees header/descriptor first; rejects unchanged decompositions).
    pub(crate) fn new(
        source: Arc<Pencil<N, M>>,
        destination: Arc<Pencil<N, M>>,
        mode: CommunicationMode,
    ) -> Result<Self, TransposeError> {
        let communicator = source.topology().cartesian();
        let changed_axis = single_changed_axis(&source, &destination);
        let sentinel = changed_axis.map_or(INVALID_AXIS, |axis| axis as u64);
        let expected_len = plan_descriptor_len::<N, M>();
        let operation = mode.new_operation();
        let descriptor_result = expected_len.ok().and_then(|len| {
            build_plan_descriptor(len, &source, &destination, operation, sentinel).ok()
        });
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

        let layout = if !source.same_topology(&destination) {
            Err(TransposeError::IncompatibleTopology)
        } else if source.global_shape() != destination.global_shape() {
            Err(TransposeError::IncompatibleGlobalShape)
        } else {
            changed_axis.ok_or(TransposeError::UnsupportedDecompositionChange)
        };
        let changed_topology_axis = agree_preflight(
            communicator,
            layout,
            TransposeError::CollectivePreconditionFailed,
        )?;
        let (peers, self_peer_index, counts) = agree_preflight(
            communicator,
            build_peer_metadata(&source, &destination, changed_topology_axis).and_then(|peers| {
                let mut counts = ExchangeCounts::default();
                counts.reset(peers.segments.len(), mode)?;
                let self_coordinate = source.topology().local_coords()[changed_topology_axis];
                let self_peer_index = peers
                    .segments
                    .iter()
                    .position(|peer| peer.coordinate == self_coordinate)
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
            segments: peers.segments,
            regions: peers.regions,
            self_peer_index,
            counts: Mutex::new(counts),
            descriptor,
            mode,
        })
    }

    pub(crate) fn request_counts(&self, prepared: &PreparedExchange<'_>) -> (usize, usize) {
        let counts = &prepared.counts;
        debug_assert_eq!(counts.receive_counts.len(), self.segments.len());
        debug_assert_eq!(counts.send_counts.len(), self.segments.len());
        let nonzero = |counts: &[Count]| counts.iter().filter(|&&count| count != 0).count();
        (
            nonzero(&counts.receive_counts),
            nonzero(&counts.send_counts),
        )
    }

    /// Rank-local initialized workspace lengths for `extra_shape` (checked `usize` totals + transport `mpi::Count` limits).
    pub(crate) fn workspace_requirements(
        &self,
        extra_shape: &ExtraShape,
    ) -> Result<TransposeWorkspaceRequirements, TransposeError> {
        workspace_requirements_for_peers(&self.segments, extra_shape.element_count(), self.mode)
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
        transpose_kernel::views_gate(
            source.pencil().same_layout(self.source.as_ref()),
            destination.pencil().same_layout(self.destination.as_ref()),
            source.extra_shape().dimensions(),
            destination.extra_shape().dimensions(),
        )
        .map_err(kernel_error)?;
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
        let key = ExchangeKey {
            extra_count: extra_shape.element_count(),
            source_len,
            destination_len,
        };
        // An error return drops `prepared`, which hands the storage back.
        let mut prepared = PreparedExchange {
            requirements: TransposeWorkspaceRequirements {
                send_len: 0,
                receive_len: 0,
            },
            counts: take(&mut *self.counts.lock().unwrap_or_else(PoisonError::into_inner)),
            home: &self.counts,
        };
        if !transpose_kernel::cache_hit(prepared.counts.validated, key) {
            prepared.requirements = self.prepare_full(
                key,
                workspace.send_buffer.len(),
                workspace.receive_buffer.len(),
                &mut prepared.counts,
            )?;
            return Ok(prepared);
        }
        // A key that passed before needs only the workspace check of its storage lengths.
        transpose_kernel::ensure_workspace(
            source_len,
            workspace.send_buffer.len(),
            destination_len,
            workspace.receive_buffer.len(),
        )
        .map_err(kernel_error)?;
        prepared.requirements = TransposeWorkspaceRequirements {
            send_len: source_len,
            receive_len: destination_len,
        };
        Ok(prepared)
    }

    /// Every check of an exchange with `key`, ignoring the cached key: the requirements and their
    /// workspace check, then `counts` reset and filled, and the peer regions checked. A full pass
    /// stores `key` in `counts`.
    fn prepare_full(
        &self,
        key: ExchangeKey,
        workspace_send_len: usize,
        workspace_receive_len: usize,
        counts: &mut ExchangeCounts,
    ) -> Result<TransposeWorkspaceRequirements, TransposeError> {
        let requirements = transpose_kernel::exchange_requirements(
            key,
            &self.segments,
            self.mode == CommunicationMode::AllToAllv,
            COUNT_MAX,
            workspace_send_len,
            workspace_receive_len,
        )
        .map_err(kernel_error)?;
        let requirements = TransposeWorkspaceRequirements {
            send_len: requirements.send_len,
            receive_len: requirements.receive_len,
        };
        prepare_exchange_counts(
            &self.segments,
            key,
            self.source.topology().process_grid()[self.changed_topology_axis],
            self.mode,
            self.self_peer_index,
            requirements,
            counts,
        )?;
        let source = LocalLayout::new(&self.source);
        let destination = LocalLayout::new(&self.destination);
        transpose_kernel::check_peer_regions(
            &self.segments,
            self.send_regions().as_flattened(),
            self.receive_regions().as_flattened(),
            &axis_ranges(source.local_ranges),
            &source.shape_memory,
            &source.permutation.axes().map(SpatialAxis::index),
            source.local_len,
            key.source_len,
            &axis_ranges(destination.local_ranges),
            &destination.shape_memory,
            &destination.permutation.axes().map(SpatialAxis::index),
            destination.local_len,
            key.destination_len,
            key.extra_count,
        )
        .map_err(kernel_error)?;
        counts.validated = Some(key);
        Ok(requirements)
    }

    /// This rank's source box intersected with each peer's destination box.
    #[inline]
    pub(crate) fn send_regions(&self) -> &[[AxisRange; N]] {
        &self.regions[..self.segments.len()]
    }

    /// Each peer's source box intersected with this rank's destination box.
    #[inline]
    pub(crate) fn receive_regions(&self) -> &[[AxisRange; N]] {
        &self.regions[self.segments.len()..]
    }

    pub(crate) fn prepare_in_place<T>(
        &self,
        array: &ManyPencilArray<T, N, M>,
        workspace: &TransposeWorkspace<T>,
    ) -> Result<PreparedInPlace<'_>, TransposeError>
    where
        T: Equivalence + Copy,
    {
        let source_index = array.active_index().map_err(TransposeError::from)?;
        let active_source = array.pencils().get(source_index);
        let destination_index = array.find_layout(self.destination.as_ref());
        transpose_kernel::in_place_gate(
            active_source.is_some_and(|pencil| pencil.same_layout(self.source.as_ref())),
            destination_index.is_some(),
        )
        .map_err(kernel_error)?;
        let (Some(active_source), Some(destination_index)) = (active_source, destination_index)
        else {
            unreachable!("the in-place gate passed both layouts")
        };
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
            self.prepare_common(array.extra_shape(), source_len, destination_len, workspace)?;
        Ok(PreparedInPlace {
            destination_index,
            exchange,
        })
    }

    pub(crate) fn pack_source<T: Copy>(
        &self,
        skip_self: bool,
        source_storage: &[T],
        send_buffer: &mut [T],
        send_len: usize,
        extra_count: usize,
    ) {
        debug_assert_eq!(send_buffer.len(), send_len);
        transfer_region_regions::<T, N, true>(
            &self.segments,
            self.send_regions(),
            skip_self.then_some(self.segments[self.self_peer_index].coordinate),
            None,
            &LocalLayout::new(&self.source),
            &self.wire_perm,
            extra_count,
            source_storage,
            send_buffer,
            &mut Serial,
        );
    }

    pub(crate) fn unpack_views<T: Copy>(
        &self,
        source: &[T],
        destination: &mut [T],
        receive_buffer: &[T],
        extra_count: usize,
        mut unpack: impl Unpack<T>,
    ) {
        let self_index = self.self_peer_index;
        copy_self_region_regions(
            (
                &LocalLayout::new(&self.source),
                &self.send_regions()[self_index],
            ),
            source,
            (
                &LocalLayout::new(&self.destination),
                &self.receive_regions()[self_index],
            ),
            destination,
            extra_count,
            &mut unpack,
        );
        transfer_region_regions::<T, N, false>(
            &self.segments,
            self.receive_regions(),
            Some(self.segments[self_index].coordinate),
            None,
            &LocalLayout::new(&self.destination),
            &self.wire_perm,
            extra_count,
            receive_buffer,
            destination,
            &mut unpack,
        );
    }

    pub(crate) fn timed_unpack_views<T: Copy>(
        &self,
        source: &[T],
        destination: &mut [T],
        receive: &[T],
        extra_count: usize,
        timing: Option<&mut TransposeTiming>,
        unpack: impl Unpack<T>,
    ) {
        timed(timing.map(|t| &mut t.unpack), || {
            self.unpack_views(source, destination, receive, extra_count, unpack);
        });
    }

    pub(crate) fn unpack_in_place<T: Copy>(
        &self,
        destination: &mut [T],
        send: &[T],
        receive: &[T],
        extra_count: usize,
        mut unpack: impl Unpack<T>,
    ) {
        let packed_self = Some((self.segments[self.self_peer_index].coordinate, send));
        transfer_region_regions::<T, N, false>(
            &self.segments,
            self.receive_regions(),
            None,
            packed_self,
            &LocalLayout::new(&self.destination),
            &self.wire_perm,
            extra_count,
            receive,
            destination,
            &mut unpack,
        );
    }

    pub(crate) fn timed_finish_in_place<T: Copy>(
        &self,
        array: &mut ManyPencilArray<T, N, M>,
        prepared: &PreparedInPlace<'_>,
        workspace: &TransposeWorkspace<T>,
        timing: Option<&mut TransposeTiming>,
        unpack: impl Unpack<T>,
    ) {
        let extra_count = array.extra_shape().element_count();
        let req = prepared.exchange.requirements;
        timed(timing.map(|t| &mut t.unpack), || {
            let mut guard = array
                .begin_in_place_write()
                .expect("collective in-place preflight validated the active state");
            self.unpack_in_place(
                &mut guard.storage_mut()[..req.receive_len],
                &workspace.send_buffer[..req.send_len],
                &workspace.receive_buffer[..req.receive_len],
                extra_count,
                unpack,
            );
            guard
                .commit(prepared.destination_index)
                .expect("collective in-place preflight validated the destination layout");
        });
    }

    pub(crate) fn begin_execute_agreement<T: Equivalence>(
        &self,
        source_extra_shape: &ExtraShape,
        destination_extra_shape: &ExtraShape,
        operation: u64,
    ) -> Result<DescriptorAgreement, TransposeError> {
        let communicator = self.source.topology().cartesian();
        let (source_extra, destination_extra) = (
            source_extra_shape.dimensions(),
            destination_extra_shape.dimensions(),
        );
        let (element_name, output_name) = (
            type_name::<T>().as_bytes(),
            type_name::<<T as Equivalence>::Out>().as_bytes(),
        );
        let len = transpose_kernel::execute_descriptor_len(
            self.descriptor.len(),
            source_extra.len(),
            destination_extra.len(),
            element_name.len(),
            output_name.len(),
        );
        let header = transpose_kernel::execute_header(operation, N, M, len);
        if !agree_header(communicator, header) {
            return Err(TransposeError::CollectiveDescriptorMismatch);
        }
        // The agreed length word is the number of words every rank agrees next.
        let agreed_len = header[4] as usize;
        let words = (0..len).map(|index| {
            transpose_kernel::execute_descriptor_word(
                index,
                operation,
                N,
                M,
                &self.descriptor,
                source_extra,
                destination_extra,
                size_of::<T>(),
                align_of::<T>(),
                element_name,
                output_name,
            )
        });
        Ok(DescriptorAgreement::begin(communicator, agreed_len, words))
    }

    pub(crate) fn agree_execute_preflight<T: Equivalence, R>(
        &self,
        source_extra_shape: &ExtraShape,
        destination_extra_shape: &ExtraShape,
        operation: u64,
        preflight: impl FnOnce() -> Result<R, TransposeError>,
    ) -> Result<R, TransposeError> {
        let agreement = self.begin_execute_agreement::<T>(
            source_extra_shape,
            destination_extra_shape,
            operation,
        )?;
        agree_descriptor_and_preflight(
            self.source.topology().cartesian(),
            &agreement,
            preflight(),
            TransposeError::CollectiveDescriptorMismatch,
            TransposeError::CollectivePreconditionFailed,
        )
    }
}

pub(crate) fn active_source_slice<T, const N: usize, const M: usize>(
    array: &ManyPencilArray<T, N, M>,
) -> &[T] {
    array
        .active_view()
        .expect("collective in-place preflight validated the active source")
        .storage
}

macro_rules! impl_transpose_plan_api {
    ($plan:ident, $mode:expr) => {
        impl<const N: usize, const M: usize> $plan<N, M> {
            /// Collectively validates and constructs a distributed transpose plan
            /// on the source Cartesian communicator (agrees header/descriptor
            /// before subcommunicator entry; rejects unchanged decompositions).
            pub fn new(
                source: Arc<Pencil<N, M>>,
                destination: Arc<Pencil<N, M>>,
            ) -> Result<Self, TransposeError> {
                Ok(Self {
                    core: TransposePlanCore::new(source, destination, $mode)?,
                })
            }

            /// Rank-local initialized workspace lengths for `extra_shape` (noncollective;
            /// checks transport `mpi::Count` limits while totals use checked `usize`).
            pub fn workspace_requirements(
                &self,
                extra_shape: &ExtraShape,
            ) -> Result<TransposeWorkspaceRequirements, TransposeError> {
                self.core.workspace_requirements(extra_shape)
            }

            /// Executes the out-of-place transpose collectively on the source Cartesian communicator.
            ///
            /// Requires matching communicator context, call order, `T`, `Equivalence`,
            /// plan layouts, equal extra shapes, and `Vec::len`-initialized workspace
            /// (never resized). Preserves `source`; ordinary preflight errors return
            /// before payload communication and leave `destination` and `workspace` unchanged.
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
                    $mode.views_operation(),
                    None,
                    $crate::transpose::Serial,
                )
            }

            /// Executes [`Self::execute_views`] and returns local phase wall-clock timings.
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
                        $mode.timed_views_operation(),
                        timing,
                        $crate::transpose::Serial,
                    )
                })
            }

            /// Replaces the active layout in shared storage (`array` active layout must
            /// match source and register destination; count/collective rules match
            /// [`Self::execute_views`]). Ordinary preflight errors return before
            /// payload communication and preserve `array` and `workspace`; on success,
            /// marks `Poisoned` after payload communication, unpacks the destination
            /// prefix (preserving any excess storage tail), and commits.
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
                    $mode.in_place_operation(),
                    None,
                    $crate::transpose::Serial,
                )
            }

            /// Executes [`Self::execute_in_place`] and returns local phase wall-clock timings.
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
                        $mode.timed_in_place_operation(),
                        timing,
                        $crate::transpose::Serial,
                    )
                })
            }

            /// Like [`Self::execute_views`], using the caller's team for local unpacking only.
            ///
            /// # Errors
            /// Returns the same collective preflight errors as [`Self::execute_views`].
            pub fn execute_views_with_exec<T: Equivalence + Copy + Send + Sync>(
                &self,
                source: PencilArrayView<'_, T, N, M>,
                destination: PencilArrayViewMut<'_, T, N, M>,
                workspace: &mut TransposeWorkspace<T>,
                exec: threadteam::Exec<'_>,
            ) -> Result<(), TransposeError> {
                self.execute_views_impl(
                    source,
                    destination,
                    workspace,
                    $mode.views_operation(),
                    None,
                    exec,
                )
            }

            /// Times [`Self::execute_views_with_exec`], including all workers in `unpack`.
            ///
            /// # Errors
            /// Returns the same collective preflight errors as [`Self::execute_views`].
            pub fn execute_views_with_timing_and_exec<T: Equivalence + Copy + Send + Sync>(
                &self,
                source: PencilArrayView<'_, T, N, M>,
                destination: PencilArrayViewMut<'_, T, N, M>,
                workspace: &mut TransposeWorkspace<T>,
                exec: threadteam::Exec<'_>,
            ) -> Result<TransposeTiming, TransposeError> {
                timed_total(|timing| {
                    self.execute_views_impl(
                        source,
                        destination,
                        workspace,
                        $mode.timed_views_operation(),
                        timing,
                        exec,
                    )
                })
            }

            /// Like [`Self::execute_in_place`], joining the caller's workers before layout commit.
            ///
            /// # Errors
            /// Returns the same collective preflight errors as [`Self::execute_in_place`].
            pub fn execute_in_place_with_exec<T: Equivalence + Copy + Send + Sync>(
                &self,
                array: &mut ManyPencilArray<T, N, M>,
                workspace: &mut TransposeWorkspace<T>,
                exec: threadteam::Exec<'_>,
            ) -> Result<(), TransposeError> {
                self.execute_in_place_impl(array, workspace, $mode.in_place_operation(), None, exec)
            }

            /// Times [`Self::execute_in_place_with_exec`], including all workers in `unpack`.
            ///
            /// # Errors
            /// Returns the same collective preflight errors as [`Self::execute_in_place`].
            pub fn execute_in_place_with_timing_and_exec<T: Equivalence + Copy + Send + Sync>(
                &self,
                array: &mut ManyPencilArray<T, N, M>,
                workspace: &mut TransposeWorkspace<T>,
                exec: threadteam::Exec<'_>,
            ) -> Result<TransposeTiming, TransposeError> {
                timed_total(|timing| {
                    self.execute_in_place_impl(
                        array,
                        workspace,
                        $mode.timed_in_place_operation(),
                        timing,
                        exec,
                    )
                })
            }
        }
    };
}
pub(crate) use impl_transpose_plan_api;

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

/// The peer table of a plan: one segment per subcommunicator rank, and the send regions of the
/// peers followed by their receive regions.
struct PlanPeers<const N: usize> {
    segments: Vec<PeerSegment>,
    regions: Vec<[AxisRange; N]>,
}

fn try_with_capacity<T>(len: usize) -> Result<Vec<T>, TransposeError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| TransposeError::PreparationFailed)?;
    Ok(values)
}

fn build_peer_metadata<const N: usize, const M: usize>(
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    changed_topology_axis: usize,
) -> Result<PlanPeers<N>, TransposeError> {
    let subcommunicator = source.topology().subcommunicator(changed_topology_axis);
    let peer_count =
        usize::try_from(subcommunicator.size()).map_err(|_| TransposeError::PreparationFailed)?;
    // `peer_count` is an `i32` communicator size, so doubling it fits `usize`.
    let region_count = 2 * peer_count;
    let mut peers = PlanPeers {
        segments: try_with_capacity(peer_count)?,
        regions: try_with_capacity(region_count)?,
    };
    peers
        .regions
        .resize(region_count, [AxisRange { start: 0, end: 0 }; N]);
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
        peers.segments.push(PeerSegment {
            rank: peer_index,
            coordinate: peer_coordinate,
            send_len: send_spatial_len,
            receive_len: receive_spatial_len,
            send_displacement,
            receive_displacement,
        });
        peers.regions[peer_index] = send_region;
        peers.regions[peer_count + peer_index] = receive_region;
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
        TransposeKernelError::SourceLayoutMismatch => TransposeError::SourceLayoutMismatch,
        TransposeKernelError::DestinationLayoutMismatch => {
            TransposeError::DestinationLayoutMismatch
        }
        TransposeKernelError::ExtraShapeMismatch => TransposeError::ExtraShapeMismatch,
        TransposeKernelError::WorkspaceTooSmall {
            send_required,
            send_len,
            receive_required,
            receive_len,
        } => TransposeError::WorkspaceTooSmall {
            send_required,
            send_len,
            receive_required,
            receive_len,
        },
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
) -> [AxisRange; N] {
    let mut out = [AxisRange { start: 0, end: 0 }; N];
    let Ok(()) =
        transpose_kernel::intersect_ranges(&axis_ranges(left), &axis_ranges(right), &mut out)
    else {
        unreachable!("all three regions have N axes")
    };
    out
}

fn region_spatial_len<const N: usize>(region: &[AxisRange; N]) -> Result<usize, TransposeError> {
    transpose_kernel::region_spatial_len(region).map_err(kernel_error)
}

fn workspace_requirements_for_peers(
    segments: &[PeerSegment],
    batch: usize,
    mode: CommunicationMode,
) -> Result<TransposeWorkspaceRequirements, TransposeError> {
    let (send_len, receive_len) = transpose_kernel::workspace_requirements(
        segments,
        batch,
        mode == CommunicationMode::AllToAllv,
        COUNT_MAX,
    )
    .map_err(kernel_error)?;
    Ok(TransposeWorkspaceRequirements {
        send_len,
        receive_len,
    })
}

/// Resets `counts` for `segments` and fills them for the exchange of `key`, whose workspace
/// `requirements` passed.
fn prepare_exchange_counts(
    segments: &[PeerSegment],
    key: ExchangeKey,
    coordinate_extent: usize,
    mode: CommunicationMode,
    self_index: usize,
    requirements: TransposeWorkspaceRequirements,
    counts: &mut ExchangeCounts,
) -> Result<(), TransposeError> {
    counts.reset(segments.len(), mode)?;
    transpose_kernel::fill_exchange_counts(
        segments,
        key,
        coordinate_extent,
        mode == CommunicationMode::AllToAllv,
        COUNT_MAX,
        requirements.send_len,
        requirements.receive_len,
        self_index,
        &mut counts.send_counts,
        &mut counts.send_displacements,
        &mut counts.receive_counts,
        &mut counts.receive_displacements,
    )
    .map_err(kernel_error)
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
#[cfg(test)]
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
#[derive(Clone, Copy)]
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

fn build_walk<const N: usize>(
    local_ranges: &[AxisRange; N],
    shape_memory: &[usize; N],
    perm_indices: &[usize; N],
    region: &[AxisRange; N],
) -> Result<RegionWalk<N>, TransposeError> {
    let mut stride = [0usize; N];
    let mut extent = [0usize; N];
    let summary = transpose_kernel::build_region_walk(
        local_ranges,
        shape_memory,
        perm_indices,
        region,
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

fn permuted_region_walk<const N: usize>(
    layout: &LocalLayout<'_, N>,
    region: &[AxisRange; N],
    wire_perm: &[usize; N],
) -> Result<RegionWalk<N>, TransposeError> {
    let mut wire_inv = [0usize; N];
    for (wire_axis, &logical_axis) in wire_perm.iter().enumerate() {
        wire_inv[logical_axis] = wire_axis;
    }
    let local_ranges: [AxisRange; N] = std::array::from_fn(|k| {
        let range = &layout.local_ranges[wire_perm[k]];
        AxisRange {
            start: range.start,
            end: range.end,
        }
    });
    let region_w: [AxisRange; N] = std::array::from_fn(|k| region[wire_perm[k]]);
    let perm_w: [usize; N] =
        std::array::from_fn(|m| wire_inv[layout.permutation.axes()[m].index()]);
    build_walk(&local_ranges, &layout.shape_memory, &perm_w, &region_w)
}

fn region_walk<const N: usize>(
    layout: &LocalLayout<'_, N>,
    region: &[AxisRange; N],
) -> Result<RegionWalk<N>, TransposeError> {
    build_walk(
        &axis_ranges(layout.local_ranges),
        &layout.shape_memory,
        &layout.permutation.axes().map(SpatialAxis::index),
        region,
    )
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

fn copy_region_payload<T: Copy, const N: usize, const PAYLOAD_IS_DESTINATION: bool>(
    walk: &RegionWalk<N>,
    source: &[T],
    destination: &mut [T],
) {
    if PAYLOAD_IS_DESTINATION {
        copy_region::<T, N, false, true>(walk, walk, source, destination);
    } else {
        copy_region::<T, N, true, false>(walk, walk, source, destination);
    }
}

fn copy_region_between<T: Copy, const N: usize>(
    source_walk: &RegionWalk<N>,
    destination_walk: &RegionWalk<N>,
    source: &[T],
    destination: &mut [T],
) {
    copy_region::<T, N, false, false>(source_walk, destination_walk, source, destination);
}

fn copy_region<T: Copy, const N: usize, const SRC_PACKED: bool, const DST_PACKED: bool>(
    source_walk: &RegionWalk<N>,
    destination_walk: &RegionWalk<N>,
    source: &[T],
    destination: &mut [T],
) {
    if source_walk.run_len == 0 {
        return;
    }
    if !SRC_PACKED && !DST_PACKED {
        debug_assert_eq!(source_walk.outer_len, destination_walk.outer_len);
        debug_assert_eq!(source_walk.run_len, destination_walk.run_len);
        debug_assert_eq!(source_walk.extent, destination_walk.extent);
    }
    let run_len = source_walk.run_len;
    let src_run_stride = if SRC_PACKED {
        1
    } else {
        source_walk.run_stride
    };
    let dst_run_stride = if DST_PACKED {
        1
    } else {
        destination_walk.run_stride
    };
    if (N == 2 || N == 3) && !(src_run_stride == 1 && dst_run_stride == 1) {
        let e = source_walk.extent.as_slice();
        let ext = [e[0], e[1], if N == 3 { e[2] } else { 1 }];
        let strides = |w: &RegionWalk<N>, packed: bool| {
            if packed {
                [1, run_len, if N == 3 { run_len * e[1] } else { 0 }]
            } else {
                let s = w.stride.as_slice();
                [w.run_stride, s[1], if N == 3 { s[2] } else { 0 }]
            }
        };
        let s_strides = strides(source_walk, SRC_PACKED);
        let d_strides = strides(destination_walk, DST_PACKED);
        if let Some((s, d)) = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
            .into_iter()
            .find(|&(s, d)| s_strides[s] == 1 && d_strides[d] == 1)
        {
            let o = 3 - s - d;
            let s_start = if SRC_PACKED { 0 } else { source_walk.start };
            let d_start = if DST_PACKED {
                0
            } else {
                destination_walk.start
            };
            for idx in 0..ext[o] {
                copy_2d_oblivious_copy(
                    source,
                    destination,
                    Strided2d {
                        src_base: s_start + idx * s_strides[o],
                        dst_base: d_start + idx * d_strides[o],
                        src_col_stride: s_strides[d],
                        dst_row_stride: d_strides[s],
                    },
                    0..ext[s],
                    0..ext[d],
                );
            }
            return;
        }
    }
    let mut source_counter = [0usize; N];
    let mut destination_counter = [0usize; N];
    let mut source_offset = if SRC_PACKED { 0 } else { source_walk.start };
    let mut destination_offset = if DST_PACKED {
        0
    } else {
        destination_walk.start
    };
    for position in 0..source_walk.outer_len {
        copy_run(
            &mut destination[destination_offset..],
            dst_run_stride,
            &source[source_offset..],
            src_run_stride,
            run_len,
        );
        if position + 1 == source_walk.outer_len {
            break;
        }
        if SRC_PACKED {
            source_offset += run_len;
        } else {
            advance_region(source_walk, &mut source_counter, &mut source_offset);
        }
        if DST_PACKED {
            destination_offset += run_len;
        } else {
            advance_region(
                destination_walk,
                &mut destination_counter,
                &mut destination_offset,
            );
        }
    }
}

/// Transfers one direction of a checked exchange, selecting the peer's send or
/// receive region and displacement. `PAYLOAD_IS_DESTINATION` selects packing
/// (storage to payload) or unpacking (payload to storage) at compile time.
#[allow(clippy::too_many_arguments)]
fn transfer_region_regions<T: Copy, const N: usize, const PAYLOAD_IS_DESTINATION: bool>(
    segments: &[PeerSegment],
    regions: &[[AxisRange; N]],
    skip_peer_coordinate: Option<usize>,
    packed_self: Option<(usize, &[T])>,
    layout: &LocalLayout<'_, N>,
    wire_perm: &[usize; N],
    extra_count: usize,
    source: &[T],
    destination: &mut [T],
    unpack: &mut impl Unpack<T>,
) {
    if extra_count == 0 {
        return;
    }
    let msg = if PAYLOAD_IS_DESTINATION {
        "checked exchange preflight validated send transfer"
    } else {
        "checked exchange preflight validated receive transfer"
    };
    for (peer, region) in segments.iter().zip(regions) {
        let (spatial_len, displacement) = if PAYLOAD_IS_DESTINATION {
            (peer.send_len, peer.send_displacement)
        } else {
            (peer.receive_len, peer.receive_displacement)
        };
        if skip_peer_coordinate == Some(peer.coordinate) || spatial_len == 0 {
            continue;
        }
        // The self intersection is the same rectangle on both sides, but the
        // two prefix sums need not agree. The receive hole has no payload.
        let (source, displacement) = match packed_self {
            Some((coord, send)) if coord == peer.coordinate => (send, peer.send_displacement),
            _ => (source, displacement),
        };
        let storage_walk = permuted_region_walk(layout, region, wire_perm).expect(msg);
        debug_assert_eq!(storage_walk.outer_len * storage_walk.run_len, spatial_len);
        let max_offset = (extra_count - 1)
            .checked_mul(layout.local_len)
            .and_then(|extra_offset| extra_offset.checked_add(storage_walk.max_offset))
            .expect(msg);
        debug_assert!(max_offset < layout.local_len.saturating_mul(extra_count));
        let segment_start = displacement.checked_mul(extra_count).expect(msg);
        let segment_end = segment_start
            .checked_add(spatial_len.checked_mul(extra_count).expect(msg))
            .expect(msg);
        if PAYLOAD_IS_DESTINATION {
            for (src, dst) in source
                .chunks_exact(layout.local_len)
                .zip(destination[segment_start..segment_end].chunks_exact_mut(spatial_len))
            {
                copy_region_payload::<T, N, true>(&storage_walk, src, dst);
            }
        } else {
            unpack.copy(
                Region {
                    src: &source[segment_start..segment_end],
                    src_block: spatial_len,
                    dst_block: layout.local_len,
                    src_walk: None,
                    dst_walk: &storage_walk,
                },
                &mut destination[..layout.local_len * extra_count],
            );
        }
    }
}

fn copy_self_region_regions<T: Copy, const N: usize>(
    (source_layout, source_region): (&LocalLayout<'_, N>, &[AxisRange; N]),
    source_storage: &[T],
    (destination_layout, destination_region): (&LocalLayout<'_, N>, &[AxisRange; N]),
    destination_storage: &mut [T],
    extra_count: usize,
    unpack: &mut impl Unpack<T>,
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
    unpack.copy(
        Region {
            src: source_storage,
            src_block: source_layout.local_len,
            dst_block: destination_layout.local_len,
            src_walk: Some(&source_walk),
            dst_walk: &destination_walk,
        },
        &mut destination_storage[..destination_layout.local_len * extra_count],
    );
}

fn plan_descriptor_len<const N: usize, const M: usize>() -> Result<usize, ()> {
    transpose_kernel::plan_descriptor_len(N, M).map_err(|_| ())
}

fn build_plan_descriptor<const N: usize, const M: usize>(
    len: usize,
    source: &Pencil<N, M>,
    destination: &Pencil<N, M>,
    operation: u64,
    sentinel: u64,
) -> Result<Vec<u64>, ()> {
    let mut out = crate::checked::try_reserve_vec(len, |_| ())?;
    out.extend([
        DESCRIPTOR_SCHEMA,
        LAYOUT_COLUMN_MAJOR,
        operation,
        N as u64,
        M as u64,
        sentinel,
    ]);
    for grid in [
        source.topology().process_grid(),
        destination.topology().process_grid(),
    ] {
        out.extend(grid.iter().map(|&v| v as u64));
    }
    for p in [source, destination] {
        out.extend(p.global_shape().iter().map(|&v| v as u64));
        out.extend(p.decomposition().iter().map(|a| a.index() as u64));
        out.extend(p.permutation().axes().iter().map(|a| a.index() as u64));
    }
    (out.len() == len).then_some(out).ok_or(())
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
