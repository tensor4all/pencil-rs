//! Shared pencil routes, transport, rank agreement, and timing for distributed FFT plans.

#![allow(clippy::too_many_arguments)]

use std::{
    borrow::Borrow,
    sync::Arc,
    time::{Duration, Instant},
};

use mpi::{
    Count,
    collective::{CommunicatorCollectives, SystemOperation},
    datatype::Equivalence,
};
use pencil_array::{
    AllToAllvTransposePlan, ArrayError, AxisPermutation, ExtraShape, LocalTransposeError,
    LocalTransposePlan, ManyPencilArray, MpiTopology, OverlapError, OverwriteError, Pencil,
    PencilConfig, PencilError, PointToPointTransposePlan, SpatialAxis, TransposeError,
    TransposeWorkspace, TransposeWorkspaceRequirements,
};
use thiserror::Error;

use crate::BackendInitError;
#[cfg(feature = "fftw")]
use crate::PlanOptions;
use crate::{Complex, FftReal, LocalR2rError};

#[cfg(test)]
#[path = "distributed/tests/mod.rs"]
mod regression_tests;

#[derive(Clone, Copy, Debug)]
enum BackendChoice {
    RustFft,
    #[cfg(feature = "fftw")]
    Fftw(PlanOptions),
}

impl BackendChoice {
    fn kind(self) -> crate::BackendKind {
        match self {
            Self::RustFft => crate::BackendKind::RustFft,
            #[cfg(feature = "fftw")]
            Self::Fftw(_) => crate::BackendKind::Fftw,
        }
    }

    #[allow(clippy::extra_unused_type_parameters)]
    fn descriptor_words<R: FftReal>(self) -> [u64; BACKEND_DESCRIPTOR_WORDS] {
        match self {
            Self::RustFft => [0; BACKEND_DESCRIPTOR_WORDS],
            #[cfg(feature = "fftw")]
            Self::Fftw(options) => {
                let (present, secs, nanos) = options.time_limit().map_or((0, 0, 0), |limit| {
                    (1, limit.as_secs(), u64::from(limit.subsec_nanos()))
                });
                [
                    1,
                    std::mem::size_of::<R>() as u64,
                    options.rigor() as u64,
                    present,
                    secs,
                    nanos,
                    options.requested_threads() as u64,
                    u64::from(options.wisdom_only()) | (u64::from(options.conserve_memory()) << 1),
                ]
            }
        }
    }
}

const BACKEND_DESCRIPTOR_WORDS: usize = 8;

const DESCRIPTOR_SCHEMA: u64 = 5;
const OPERATION_R2R_PLAN: u64 = 18;
const OPERATION_R2R_FORWARD: u64 = 19;
const OPERATION_R2R_INVERSE: u64 = 20;
const OPERATION_R2R_BACKWARD: u64 = 21;
const OPERATION_R2R_FORWARD_IN_PLACE: u64 = 22;
const OPERATION_R2R_INVERSE_IN_PLACE: u64 = 23;
const OPERATION_R2R_BACKWARD_IN_PLACE: u64 = 24;
const OPERATION_DHT_PLAN: u64 = 28;
const OPERATION_DHT_FORWARD: u64 = 29;
const OPERATION_DHT_INVERSE: u64 = 30;
const OPERATION_DHT_BACKWARD: u64 = 31;
const OPERATION_DHT_FORWARD_IN_PLACE: u64 = 32;
const OPERATION_DHT_INVERSE_IN_PLACE: u64 = 33;
const OPERATION_DHT_BACKWARD_IN_PLACE: u64 = 34;
const INVALID_WORD: u64 = u64::MAX;
const METHOD_ALL_TO_ALLV: u64 = 0;
const METHOD_POINT_TO_POINT: u64 = 1;
const HEADER_WORDS: usize = 5;

/// Timing aggregated into one fixed route-stage slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTiming {
    /// Time spent in the local transform.
    pub fft: Duration,
    /// Sum of wall-clock times for route transitions assigned to this slot.
    /// Unified same-type plans include the initial transition in slot 0.
    /// Real endpoint redistributions are not assigned a slot.
    pub transpose: Duration,
    /// Number of local FFT phases included in `fft`.
    pub fft_calls: u64,
    /// Number of route transitions included in this slot.
    pub transition_calls: u64,
    /// Communication phases summed across this slot's route transitions.
    /// Unused phases (including phases of local-only transitions) are zero.
    pub communication: pencil_array::TransposeTiming,
    /// Sum of this slot's measured work (`fft + transpose`).
    pub total: Duration,
}

/// Timing entries for a distributed transform.
///
/// The active prefix is exposed through indexing, iteration, and `len`; the
/// fixed-size `map` method retains array-style access to all `N` slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageTimings<const N: usize> {
    entries: [StageTiming; N],
    len: usize,
}

impl<const N: usize> StageTimings<N> {
    /// Returns the number of executed route stages.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether no route stages were executed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maps all `N` storage slots, matching fixed-array `map` behavior.
    pub fn map<T>(self, f: impl FnMut(StageTiming) -> T) -> [T; N] {
        self.entries.map(f)
    }

    pub(crate) fn set_active_len(&mut self, len: usize) {
        assert!(len <= N, "active timing stage count exceeds capacity");
        self.len = len;
    }
}

impl<const N: usize> Default for StageTimings<N> {
    fn default() -> Self {
        Self {
            entries: [StageTiming::default(); N],
            len: N,
        }
    }
}

impl<const N: usize> std::ops::Deref for StageTimings<N> {
    type Target = [StageTiming];

    fn deref(&self) -> &Self::Target {
        &self.entries[..self.len]
    }
}

impl<const N: usize> std::ops::DerefMut for StageTimings<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.entries[..self.len]
    }
}

impl<const N: usize> IntoIterator for StageTimings<N> {
    type Item = StageTiming;
    type IntoIter = std::iter::Take<std::array::IntoIter<StageTiming, N>>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter().take(self.len)
    }
}

impl<'a, const N: usize> IntoIterator for &'a StageTimings<N> {
    type Item = &'a StageTiming;
    type IntoIter = std::slice::Iter<'a, StageTiming>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Timing returned by profiled distributed transforms.
///
/// Entries follow selected-axis order. A transition between route stages `i`
/// and `i + 1` is assigned to slot `i`. See [`StageTiming::transpose`] for
/// the initial transition and real endpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformTiming<const N: usize> {
    /// One entry for each executed route stage, in route order.
    pub stages: StageTimings<N>,
    /// Wall-clock duration of the complete call.
    pub total: Duration,
}

impl<const N: usize> Default for TransformTiming<N> {
    fn default() -> Self {
        Self {
            stages: StageTimings::default(),
            total: Duration::ZERO,
        }
    }
}

/// Completion state of a distributed R2R or Hartley in-place array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R2rState {
    /// The active buffer contains canonical spatial input data.
    Input,
    /// The active buffer contains the plan's output-layout spectral data.
    Output,
    /// An in-place execution started but did not complete.
    Poisoned,
}

/// Errors returned by the feature-gated distributed FFT APIs.
#[derive(Debug, Error)]
pub enum FftError {
    /// `N` must be at least two and `M` must satisfy `1 <= M < N`.
    #[error("distributed FFT requires N >= 2 and 1 <= M < N")]
    InvalidDimensions,

    /// The input pencil was not the default identity/trailing-decomposition layout.
    #[error("input pencil must use identity permutation and trailing decomposition [N-M..N)")]
    InvalidInputLayout,

    /// The supplied source array does not match the plan's input layout.
    #[error("source layout does not match the distributed FFT plan")]
    InputLayoutMismatch,

    /// The supplied destination array does not match the plan's output layout.
    #[error("destination layout does not match the distributed FFT plan")]
    OutputLayoutMismatch,

    /// An array's extra shape does not match the plan or its peer array.
    #[error("extra shape does not match the distributed FFT plan")]
    ExtraShapeMismatch,

    /// The workspace was created for another plan or has invalid registered layouts.
    #[error("workspace does not belong to this distributed FFT plan")]
    WorkspaceMismatch,

    /// A workspace prefix or native FFT scratch slice is too short.
    #[error("{kind} workspace length {actual} is less than required {required}")]
    WorkspaceTooSmall {
        /// The checked resource name.
        kind: &'static str,
        /// The required initialized length.
        required: usize,
        /// The supplied initialized length.
        actual: usize,
    },

    /// Fixed headers or exact descriptors differed between ranks.
    #[error("distributed FFT collective descriptors differ between ranks")]
    CollectiveDescriptorMismatch,

    /// At least one rank rejected a collective precondition.
    #[error("a distributed FFT collective precondition failed on another rank")]
    CollectivePreconditionFailed,

    /// Checked route or descriptor preparation failed.
    #[error("distributed FFT preparation failed")]
    PreparationFailed,

    /// A requested initialized allocation could not be made.
    #[error("failed to allocate {required} elements")]
    AllocationFailed {
        /// The requested element count.
        required: usize,
    },

    /// The array crate rejected a pencil construction or topology-derived layout.
    #[error(transparent)]
    Pencil(#[from] PencilError),

    /// The array crate rejected local storage or a shared-array state.
    #[error(transparent)]
    Array(#[from] ArrayError),

    /// The array crate rejected a distributed transpose transition.
    #[error(transparent)]
    Transpose(#[from] TransposeError),

    /// The array crate rejected a process-local transition.
    #[error(transparent)]
    LocalTranspose(#[from] LocalTransposeError),
}

/// Errors returned only by the out-of-place `*_with_overlap` APIs.
#[derive(Debug, Error)]
pub enum FftOverlapError<E: std::fmt::Debug> {
    /// The base transform operation failed validation or execution.
    #[error(transparent)]
    Operation(E),
    /// Alltoallv transitions do not support overlap.
    #[error("distributed FFT overlap does not support Alltoallv transpose")]
    UnsupportedTransport,
    /// A transpose or local callback failed, or a peer callback failed or panicked.
    #[error(transparent)]
    Overlap(OverlapError<E>),
}

impl<E: std::fmt::Debug> From<E> for FftOverlapError<E> {
    fn from(error: E) -> Self {
        Self::Operation(error)
    }
}

/// Errors returned by the distributed DCT/DST/DHT real-to-real APIs.
#[derive(Debug, Error)]
pub enum R2rError {
    /// An existing distributed FFT or array/transpose validation failed.
    #[error(transparent)]
    Fft(#[from] FftError),

    /// The local DCT/DST plan or operation rejected checked input.
    #[error(transparent)]
    LocalR2r(#[from] LocalR2rError),
}

impl From<FftError> for BackendInitError<R2rError> {
    fn from(error: FftError) -> Self {
        Self::Local(R2rError::Fft(error))
    }
}

pub mod collections;
pub use collections::CollectionError;
#[cfg(all(test, feature = "fftw"))]
pub(crate) mod fftw_tests;
mod r2r;
mod unified;

#[cfg(test)]
pub(crate) static MPI_TEST_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> =
    std::sync::OnceLock::new();

pub use r2r::{DhtPlan, R2rInPlaceArray, R2rInPlaceWorkspace, R2rPlan, R2rWorkspace};
pub use unified::{
    MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace,
};
// Re-exported so a caller of the unified plan needs no direct backend
// dependency. The backend's real-to-real kinds stay unexported because they
// collide with this crate's own kinds until the two are unified.
pub use tenferro_cpu::CpuEngine;
pub use tenferro_fft::{DhtnOptions, FftNorm, FftnOptions, R2rNorm, R2rnOptions};
#[cfg(feature = "fftw")]
pub use tenferro_fft::{Fftw, FftwPlanning};

/// Selects the checked transition transport used by distributed transform plans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransposeMethod {
    /// Use one checked `MPI_Alltoallv` for each distributed transition.
    AllToAllv,
    /// Use the checked receive-before-send point-to-point transport.
    PointToPoint,
}

impl TransposeMethod {
    fn descriptor_word(self) -> u64 {
        match self {
            Self::AllToAllv => METHOD_ALL_TO_ALLV,
            Self::PointToPoint => METHOD_POINT_TO_POINT,
        }
    }
}

/// The transport and memory-layout policy for a distributed transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributedLayout {
    /// The checked MPI transport used for distributed transitions.
    pub transpose_method: TransposeMethod,
    /// Whether each route stage moves its transform axis to the
    /// first memory dimension. `false` keeps every stage in identity memory
    /// order and uses strided local line kernels where required.
    pub permute_dims: bool,
}

impl Default for DistributedLayout {
    fn default() -> Self {
        Self {
            transpose_method: TransposeMethod::AllToAllv,
            permute_dims: true,
        }
    }
}

/// A validated set of spatial axes to transform.
///
/// The selection stores a private boolean mask. Indices supplied to
/// [`Self::from_indices`] are only validation input; the Hartley plan visits
/// selected logical axes in ascending order, not caller order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisSelection<const N: usize> {
    mask: [bool; N],
}

/// An invalid axis-selection index list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum AxisSelectionError {
    /// An index is outside `0..N`.
    #[error("selected axis {axis} is out of bounds for N={dimensions}")]
    OutOfBounds {
        /// The invalid axis index.
        axis: usize,
        /// The number of spatial axes.
        dimensions: usize,
    },
    /// An index occurs more than once.
    #[error("selected axis {axis} occurs more than once")]
    Duplicate {
        /// The repeated axis index.
        axis: usize,
    },
}

impl<const N: usize> AxisSelection<N> {
    /// Selects every spatial axis.
    pub fn all() -> Self {
        Self { mask: [true; N] }
    }

    /// Selects no spatial axes.
    pub fn empty() -> Self {
        Self { mask: [false; N] }
    }

    /// Validates and creates a selection from axis indices.
    ///
    /// Duplicate and out-of-bounds indices are rejected. The input order does
    /// not affect the resulting selection or transform route.
    pub fn from_indices<I>(indices: I) -> Result<Self, AxisSelectionError>
    where
        I: IntoIterator,
        I::Item: Borrow<usize>,
    {
        let mut mask = [false; N];
        for axis in indices {
            let axis = *axis.borrow();
            if axis >= N {
                return Err(AxisSelectionError::OutOfBounds {
                    axis,
                    dimensions: N,
                });
            }
            if mask[axis] {
                return Err(AxisSelectionError::Duplicate { axis });
            }
            mask[axis] = true;
        }
        Ok(Self { mask })
    }

    /// Returns whether `axis` is selected.
    pub fn contains(&self, axis: usize) -> bool {
        self.mask.get(axis).copied().unwrap_or(false)
    }

    /// Returns whether this selection is empty.
    pub fn is_empty(&self) -> bool {
        !self.mask.iter().any(|&selected| selected)
    }

    /// Returns the number of selected axes.
    pub fn len(&self) -> usize {
        self.mask.iter().filter(|&&selected| selected).count()
    }

    /// Returns whether this selection contains every spatial axis.
    pub fn is_all(&self) -> bool {
        self.mask.iter().all(|&selected| selected)
    }
}

#[derive(Debug)]
enum Transition<const N: usize, const M: usize> {
    /// The two adjacent stages already have the same registered layout.
    Identity,
    Local(LocalTransposePlan<N, M>),
    AllToAllv(AllToAllvTransposePlan<N, M>),
    PointToPoint(PointToPointTransposePlan<N, M>),
}

impl<const N: usize, const M: usize> Transition<N, M> {
    fn supports_overlap(&self) -> bool {
        !matches!(self, Self::AllToAllv(_))
    }
}

pub(super) struct R2rTransposeBuffers<T> {
    pub(super) send_buffer: Vec<T>,
    pub(super) receive_buffer: Vec<T>,
}

pub(super) struct R2rWorkspaceBuffers<T: crate::R2rScalar> {
    pub(super) transpose: R2rTransposeBuffers<T>,
    pub(super) embedding_line: Vec<Complex<T::Real>>,
    pub(super) fft_scratch: Vec<Complex<T::Real>>,
    pub(super) line_buffer: Vec<T>,
}

pub(super) fn allocate_r2r_workspace_buffers<T: crate::R2rScalar>(
    send_len: usize,
    receive_len: usize,
    embedding_len: usize,
    scratch_len: usize,
    line_len: usize,
) -> Result<R2rWorkspaceBuffers<T>, FftError> {
    Ok(R2rWorkspaceBuffers {
        transpose: R2rTransposeBuffers {
            send_buffer: initialized_vec(send_len, crate::r2r::r2r_zero::<T>())?,
            receive_buffer: initialized_vec(receive_len, crate::r2r::r2r_zero::<T>())?,
        },
        embedding_line: initialized_vec(embedding_len, zero_complex::<T::Real>())?,
        fft_scratch: initialized_vec(scratch_len, zero_complex::<T::Real>())?,
        line_buffer: initialized_vec(line_len, crate::r2r::r2r_zero::<T>())?,
    })
}

#[derive(Debug)]
struct StageTransition<const N: usize, const M: usize> {
    forward: Transition<N, M>,
    backward: Transition<N, M>,
}

impl<const N: usize, const M: usize> StageTransition<N, M> {
    fn supports_overlap(&self) -> bool {
        self.forward.supports_overlap() && self.backward.supports_overlap()
    }
}

#[derive(Debug)]
struct RouteStage<const N: usize, const M: usize> {
    axis: usize,
    source: Arc<Pencil<N, M>>,
    output: Arc<Pencil<N, M>>,
}

#[derive(Debug)]
struct RouteCandidate<const N: usize, const M: usize> {
    stages: Box<[RouteStage<N, M>]>,
    distributed: Box<[bool]>,
}

#[derive(Clone, Copy, Debug)]
enum Direction {
    Forward,
    Inverse,
    Backward,
}

fn registered_pencils<'a, const N: usize, const M: usize>(
    pencils: impl Iterator<Item = &'a Arc<Pencil<N, M>>>,
) -> Result<Box<[Arc<Pencil<N, M>>]>, FftError> {
    let (minimum, maximum) = pencils.size_hint();
    let required = maximum.unwrap_or(minimum);
    let mut registered = Vec::new();
    registered
        .try_reserve_exact(required)
        .map_err(|_| FftError::AllocationFailed { required })?;
    for pencil in pencils {
        if !registered
            .iter()
            .any(|other: &Arc<Pencil<N, M>>| other.same_layout(pencil))
        {
            registered.push(Arc::clone(pencil));
        }
    }
    Ok(registered.into_boxed_slice())
}

fn validate_route_input<const N: usize, const M: usize>(
    input: Result<Arc<Pencil<N, M>>, FftError>,
    topology: &Arc<MpiTopology<M>>,
    global_shape: [usize; N],
) -> Result<Arc<Pencil<N, M>>, FftError> {
    if N < 2 || M == 0 || M >= N {
        return Err(FftError::InvalidDimensions);
    }
    if let Some(axis) = global_shape.iter().position(|&extent| extent == 0) {
        return Err(FftError::Pencil(PencilError::ZeroGlobalExtent { axis }));
    }
    let input = input?;
    if !Arc::ptr_eq(input.topology(), topology) || input.global_shape() != &global_shape {
        return Err(FftError::PreparationFailed);
    }
    let identity = std::array::from_fn(|axis| axis);
    let default_decomposition = std::array::from_fn(|slot| N - M + slot);
    if input.permutation().axes().map(SpatialAxis::index) != identity
        || input.decomposition().map(SpatialAxis::index) != default_decomposition
    {
        return Err(FftError::InvalidInputLayout);
    }
    Ok(input)
}

fn build_route<const N: usize, const M: usize>(
    input: Result<Arc<Pencil<N, M>>, FftError>,
    topology: &Arc<MpiTopology<M>>,
    global_shape: [usize; N],
    selection: AxisSelection<N>,
    permute_dims: bool,
) -> Result<RouteCandidate<N, M>, FftError> {
    let mut axes = Vec::new();
    axes.try_reserve_exact(selection.len())
        .map_err(|_| FftError::AllocationFailed {
            required: selection.len(),
        })?;
    axes.extend((0..N).filter(|&axis| selection.contains(axis)));
    build_route_ordered(input, topology, global_shape, &axes, permute_dims)
}

fn build_route_ordered<const N: usize, const M: usize>(
    input: Result<Arc<Pencil<N, M>>, FftError>,
    topology: &Arc<MpiTopology<M>>,
    global_shape: [usize; N],
    axes: &[usize],
    permute_dims: bool,
) -> Result<RouteCandidate<N, M>, FftError> {
    let input = validate_route_input(input, topology, global_shape)?;
    let mut seen = [false; N];
    for &axis in axes {
        if axis >= N || std::mem::replace(&mut seen[axis], true) {
            return Err(FftError::PreparationFailed);
        }
    }
    let route_len = axes.len().max(1);
    let mut stages = Vec::new();
    stages
        .try_reserve_exact(route_len)
        .map_err(|_| FftError::AllocationFailed {
            required: route_len,
        })?;
    let mut distributed = Vec::new();
    distributed
        .try_reserve_exact(route_len)
        .map_err(|_| FftError::AllocationFailed {
            required: route_len,
        })?;

    let mut current = input;
    if axes.is_empty() {
        stages.push(RouteStage {
            axis: 0,
            source: Arc::clone(&current),
            output: Arc::clone(&current),
        });
        distributed.push(false);
    } else {
        for (index, &axis) in axes.iter().enumerate() {
            let source = Arc::clone(&current);
            let mut decomposition = current.decomposition().map(SpatialAxis::index);
            let is_distributed = if let Some(slot) = decomposition.iter().position(|&a| a == axis) {
                let previous_local = if index == 0 {
                    (0..N)
                        .find(|candidate| !decomposition.contains(candidate))
                        .ok_or(FftError::PreparationFailed)?
                } else {
                    axes[index - 1]
                };
                if decomposition.contains(&previous_local) {
                    return Err(FftError::PreparationFailed);
                }
                decomposition[slot] = previous_local;
                true
            } else {
                false
            };
            let permutation = if permute_dims {
                let mut next_axes = [0; N];
                next_axes[0] = axis;
                let mut position = 1;
                for old_axis in current.permutation().axes().map(SpatialAxis::index) {
                    if old_axis != axis {
                        next_axes[position] = old_axis;
                        position += 1;
                    }
                }
                AxisPermutation::new(next_axes)
                    .map_err(PencilError::InvalidPermutation)
                    .map_err(FftError::Pencil)?
            } else {
                AxisPermutation::identity()
            };
            let next = current
                .reconfigured(PencilConfig {
                    global_shape,
                    decomposition,
                    permutation,
                })
                .map_err(FftError::Pencil)?;
            stages.push(RouteStage {
                axis,
                source,
                output: Arc::clone(&next),
            });
            distributed.push(is_distributed);
            current = next;
        }
    }
    Ok(RouteCandidate {
        stages: stages.into_boxed_slice(),
        distributed: distributed.into_boxed_slice(),
    })
}

/// Copies the stage input and output pencils into the two transition columns.
///
/// Transition `index` runs from `outputs[index]` to `inputs[index + 1]`; the
/// two columns differ at the real/complex boundary that a single pencil column
/// cannot express.
#[allow(clippy::type_complexity)]
fn pencil_columns<'a, I, J, const N: usize, const M: usize>(
    inputs: I,
    outputs: J,
) -> Result<(Box<[Arc<Pencil<N, M>>]>, Box<[Arc<Pencil<N, M>>]>), FftError>
where
    I: ExactSizeIterator<Item = &'a Arc<Pencil<N, M>>>,
    J: ExactSizeIterator<Item = &'a Arc<Pencil<N, M>>>,
{
    let required = inputs.len();
    if outputs.len() != required {
        return Err(FftError::PreparationFailed);
    }
    let mut input_column = Vec::new();
    input_column
        .try_reserve_exact(required)
        .map_err(|_| FftError::AllocationFailed { required })?;
    input_column.extend(inputs.map(Arc::clone));
    let mut output_column = Vec::new();
    output_column
        .try_reserve_exact(required)
        .map_err(|_| FftError::AllocationFailed { required })?;
    output_column.extend(outputs.map(Arc::clone));
    Ok((
        input_column.into_boxed_slice(),
        output_column.into_boxed_slice(),
    ))
}

fn build_transitions<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    inputs: &[Arc<Pencil<N, M>>],
    outputs: &[Arc<Pencil<N, M>>],
    distributed: &[bool],
    extra_shape: &ExtraShape,
    method: TransposeMethod,
    real_transition_count: usize,
) -> Result<(Vec<StageTransition<N, M>>, usize, usize, usize, usize), FftError> {
    let required_columns = distributed
        .len()
        .checked_add(1)
        .ok_or(FftError::PreparationFailed)?;
    if inputs.len() < required_columns || outputs.len() < required_columns {
        return Err(FftError::PreparationFailed);
    }
    let mut transitions = Vec::new();
    agree_result(
        communicator,
        transitions
            .try_reserve_exact(distributed.len())
            .map_err(|_| FftError::AllocationFailed {
                required: distributed.len(),
            }),
    )?;

    let mut transpose_send_len = 0usize;
    let mut transpose_receive_len = 0usize;
    let mut real_transpose_send_len = 0usize;
    let mut real_transpose_receive_len = 0usize;
    let extra_count = extra_shape.element_count();

    for (index, &is_distributed) in distributed.iter().enumerate() {
        let source = Arc::clone(&outputs[index]);
        let destination = Arc::clone(&inputs[index + 1]);
        let is_real = index < real_transition_count;
        if is_distributed {
            let forward = agree_result(
                communicator,
                build_distributed_transition(Arc::clone(&source), Arc::clone(&destination), method),
            )?;
            let forward_requirements = agree_result(
                communicator,
                transition_workspace_requirements(&forward, extra_shape),
            )?;
            let backward = agree_result(
                communicator,
                build_distributed_transition(Arc::clone(&destination), Arc::clone(&source), method),
            )?;
            let backward_requirements = agree_result(
                communicator,
                transition_workspace_requirements(&backward, extra_shape),
            )?;
            let send_len = forward_requirements
                .send_len
                .max(backward_requirements.send_len);
            let receive_len = forward_requirements
                .receive_len
                .max(backward_requirements.receive_len);
            if is_real {
                real_transpose_send_len = real_transpose_send_len.max(send_len);
                real_transpose_receive_len = real_transpose_receive_len.max(receive_len);
            } else {
                transpose_send_len = transpose_send_len.max(send_len);
                transpose_receive_len = transpose_receive_len.max(receive_len);
            }
            transitions.push(StageTransition { forward, backward });
        } else if source.same_layout(destination.as_ref()) {
            transitions.push(StageTransition {
                forward: Transition::Identity,
                backward: Transition::Identity,
            });
            continue;
        } else {
            let local = (|| {
                let forward =
                    LocalTransposePlan::new(Arc::clone(&source), Arc::clone(&destination))?;
                let backward =
                    LocalTransposePlan::new(Arc::clone(&destination), Arc::clone(&source))?;
                let forward_send_len = source
                    .local_len()
                    .checked_mul(extra_count)
                    .ok_or(FftError::PreparationFailed)?;
                let backward_send_len = destination
                    .local_len()
                    .checked_mul(extra_count)
                    .ok_or(FftError::PreparationFailed)?;
                Ok::<_, FftError>((
                    StageTransition {
                        forward: Transition::Local(forward),
                        backward: Transition::Local(backward),
                    },
                    forward_send_len.max(backward_send_len),
                ))
            })();
            let (transition, send_len) = agree_result(communicator, local)?;
            if is_real {
                real_transpose_send_len = real_transpose_send_len.max(send_len);
            } else {
                transpose_send_len = transpose_send_len.max(send_len);
            }
            transitions.push(transition);
        }
    }

    Ok((
        transitions,
        transpose_send_len,
        transpose_receive_len,
        real_transpose_send_len,
        real_transpose_receive_len,
    ))
}

fn build_distributed_transition<const N: usize, const M: usize>(
    source: Arc<Pencil<N, M>>,
    destination: Arc<Pencil<N, M>>,
    method: TransposeMethod,
) -> Result<Transition<N, M>, FftError> {
    match method {
        TransposeMethod::AllToAllv => AllToAllvTransposePlan::new(source, destination)
            .map(Transition::AllToAllv)
            .map_err(FftError::Transpose),
        TransposeMethod::PointToPoint => PointToPointTransposePlan::new(source, destination)
            .map(Transition::PointToPoint)
            .map_err(FftError::Transpose),
    }
}

fn transition_workspace_requirements<const N: usize, const M: usize>(
    transition: &Transition<N, M>,
    extra_shape: &ExtraShape,
) -> Result<TransposeWorkspaceRequirements, FftError> {
    match transition {
        Transition::Identity => Ok(TransposeWorkspaceRequirements {
            send_len: 0,
            receive_len: 0,
        }),
        Transition::AllToAllv(plan) => plan
            .workspace_requirements(extra_shape)
            .map_err(FftError::Transpose),
        Transition::PointToPoint(plan) => plan
            .workspace_requirements(extra_shape)
            .map_err(FftError::Transpose),
        Transition::Local(_) => Err(FftError::PreparationFailed),
    }
}

fn memory_stride<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    axis: usize,
) -> Result<usize, FftError> {
    let position = pencil
        .permutation()
        .axes()
        .iter()
        .position(|value| value.index() == axis)
        .ok_or(FftError::PreparationFailed)?;
    let shape = pencil.local_shape_memory();
    let mut stride = 1usize;
    for &extent in &shape[..position] {
        stride = stride
            .checked_mul(extent)
            .ok_or(FftError::PreparationFailed)?;
    }
    Ok(if pencil.local_len() == 0 { 0 } else { stride })
}

fn strided_line_count<E: From<FftError> + From<LocalR2rError>>(
    data_len: usize,
    line_len: usize,
    stride: usize,
) -> Result<usize, E> {
    if stride == 0 {
        return if data_len == 0 {
            Ok(0)
        } else {
            Err(FftError::PreparationFailed.into())
        };
    }
    let block = line_len
        .checked_mul(stride)
        .ok_or(FftError::PreparationFailed)?;
    if !data_len.is_multiple_of(block) {
        return Err(LocalR2rError::NonIntegralBatch.into());
    }
    Ok(data_len / block)
}

/// Runs `transform` on each length-`line_len` strided line of `source` and writes
/// the transformed line back to the same strided position in `destination`.
///
/// The caller owns the fast paths: `line_buffer`, `count` (from
/// [`strided_line_count`]), the length checks, and the contiguous and empty
/// cases. Nothing is allocated here.
fn for_each_strided_line<T: Copy, E: From<FftError>>(
    source: &[T],
    destination: &mut [T],
    line_buffer: &mut [T],
    count: usize,
    line_len: usize,
    stride: usize,
    mut transform: impl FnMut(&mut [T]) -> Result<(), E>,
) -> Result<(), E> {
    let block = line_len
        .checked_mul(stride)
        .ok_or_else(|| E::from(FftError::PreparationFailed))?;
    for outer in 0..count {
        let base = outer
            .checked_mul(block)
            .ok_or_else(|| E::from(FftError::PreparationFailed))?;
        for inner in 0..stride {
            for k in 0..line_len {
                line_buffer[k] = source[base + k * stride + inner];
            }
            transform(&mut line_buffer[..line_len])?;
            for k in 0..line_len {
                destination[base + k * stride + inner] = line_buffer[k];
            }
        }
    }
    Ok(())
}

/// In-place variant of [`for_each_strided_line`]: the strided lines are gathered
/// from `data` and the transformed line is written back to `data`.
fn for_each_strided_line_in_place<T: Copy, E: From<FftError>>(
    data: &mut [T],
    line_buffer: &mut [T],
    count: usize,
    line_len: usize,
    stride: usize,
    mut transform: impl FnMut(&mut [T]) -> Result<(), E>,
) -> Result<(), E> {
    let block = line_len
        .checked_mul(stride)
        .ok_or_else(|| E::from(FftError::PreparationFailed))?;
    for outer in 0..count {
        let base = outer
            .checked_mul(block)
            .ok_or_else(|| E::from(FftError::PreparationFailed))?;
        for inner in 0..stride {
            for k in 0..line_len {
                line_buffer[k] = data[base + k * stride + inner];
            }
            transform(&mut line_buffer[..line_len])?;
            for k in 0..line_len {
                data[base + k * stride + inner] = line_buffer[k];
            }
        }
    }
    Ok(())
}

/// Repacks every `OverlapError` variant into a new callback error type.
fn map_overlap<E, F>(error: OverlapError<E>) -> FftOverlapError<F>
where
    E: Into<F>,
    F: std::fmt::Debug,
{
    FftOverlapError::Overlap(match error {
        OverlapError::Transpose(error) => OverlapError::Transpose(error),
        OverlapError::Callback(error) => OverlapError::Callback(error.into()),
        OverlapError::PeerPanicked => OverlapError::PeerPanicked,
        OverlapError::PeerCallbackFailed => OverlapError::PeerCallbackFailed,
        OverlapError::CollectivePreconditionFailed => OverlapError::CollectivePreconditionFailed,
    })
}

/// Maps an overwrite failure to any writer/array error pair reachable from the
/// caller, including the overlap wrapper whose array arm is an operation error.
fn map_overwrite<E, F>(error: OverwriteError<E>, array: impl FnOnce(ArrayError) -> F) -> F
where
    E: Into<F>,
{
    match error {
        OverwriteError::Array(error) => array(error),
        OverwriteError::Writer(error) => error.into(),
    }
}

fn record_fft_timing<const N: usize>(
    report: &mut Option<&mut TransformTiming<N>>,
    index: usize,
    started: Instant,
) {
    if let Some(timing) = report.as_deref_mut() {
        timing.stages[index].fft = started.elapsed();
        timing.stages[index].fft_calls += 1;
        timing.stages[index].total = timing.stages[index].fft + timing.stages[index].transpose;
    }
}

fn execute_transition<T: Equivalence + Copy + Clone, const N: usize, const M: usize>(
    transition: &Transition<N, M>,
    intermediate: &mut ManyPencilArray<T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
) -> Result<(), FftError> {
    execute_transition_timed(transition, intermediate, workspace, None, 0)
}

fn execute_transition_timed<T: Equivalence + Copy + Clone, const N: usize, const M: usize>(
    transition: &Transition<N, M>,
    intermediate: &mut ManyPencilArray<T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
    mut report: Option<&mut TransformTiming<N>>,
    stage_index: usize,
) -> Result<(), FftError> {
    let started = report.as_ref().map(|_| Instant::now());
    let result = match transition {
        Transition::Identity => Ok(None),
        Transition::Local(plan) => {
            plan.execute_in_place_with_transpose_workspace(intermediate, workspace)
                .expect("local transition was preflighted");
            Ok(None)
        }
        Transition::AllToAllv(plan) => {
            if report.is_some() {
                plan.execute_in_place_with_timing(intermediate, workspace)
                    .map(Some)
                    .map_err(FftError::Transpose)
            } else {
                plan.execute_in_place(intermediate, workspace)
                    .map(|_| None)
                    .map_err(FftError::Transpose)
            }
        }
        Transition::PointToPoint(plan) => {
            if report.is_some() {
                plan.execute_in_place_with_timing(intermediate, workspace)
                    .map(Some)
                    .map_err(FftError::Transpose)
            } else {
                plan.execute_in_place(intermediate, workspace)
                    .map(|_| None)
                    .map_err(FftError::Transpose)
            }
        }
    };
    if let (Some(timing), Ok(Some(phases))) = (report.as_deref_mut(), result.as_ref()) {
        timing.stages[stage_index].communication.pack += phases.pack;
        timing.stages[stage_index].communication.post_receive += phases.post_receive;
        timing.stages[stage_index].communication.receive_wait += phases.receive_wait;
        timing.stages[stage_index].communication.collective_wait += phases.collective_wait;
        timing.stages[stage_index].communication.unpack += phases.unpack;
        timing.stages[stage_index].communication.send_wait += phases.send_wait;
        timing.stages[stage_index].communication.total += phases.total;
    }
    let result = result.map(|_| ());
    if let (Some(timing), Some(started)) = (report, started) {
        timing.stages[stage_index].transpose += started.elapsed();
        timing.stages[stage_index].transition_calls += 1;
        timing.stages[stage_index].total =
            timing.stages[stage_index].fft + timing.stages[stage_index].transpose;
    }
    result
}

fn descriptor_len<const N: usize, const M: usize>(extra_shape: &ExtraShape) -> Option<usize> {
    N.checked_add(M)?
        .checked_add(3)?
        .checked_add(extra_shape.dimensions().len())?
        .checked_add(N)?
        .checked_add(2)
}

fn append_shape(descriptor: &mut Vec<u64>, shape: &ExtraShape) -> Result<(), ()> {
    append_usizes(descriptor, &[shape.dimensions().len()])?;
    append_usizes(descriptor, shape.dimensions())
}

fn append_usizes(descriptor: &mut Vec<u64>, values: &[usize]) -> Result<(), ()> {
    for &value in values {
        descriptor.push(u64::try_from(value).map_err(|_| ())?);
    }
    Ok(())
}

fn agree_header<C: CommunicatorCollectives>(comm: &C, header: [u64; HEADER_WORDS]) -> bool {
    let mut paired = [0u64; 2 * HEADER_WORDS];
    let mut reduced = [0u64; 2 * HEADER_WORDS];
    let (top, bottom) = paired.split_at_mut(HEADER_WORDS);
    top.copy_from_slice(&header);
    for (destination, &value) in bottom.iter_mut().zip(header.iter()) {
        *destination = !value;
    }
    comm.all_reduce_into(&paired[..], &mut reduced[..], SystemOperation::max());
    // The second half is the complement of the global minimum, so comparing it
    // with the maximum half is the same exact agreement as min == max.
    let (maximum, complemented_minimum) = reduced.split_at(HEADER_WORDS);
    maximum
        .iter()
        .zip(complemented_minimum)
        .all(|(&maximum, &complemented_minimum)| maximum == !complemented_minimum)
}

fn agree_execution_descriptor_ref<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    operation: u64,
    descriptor: &[u64],
) -> Result<(), FftError> {
    let header = [
        DESCRIPTOR_SCHEMA,
        operation,
        u64::try_from(N).unwrap_or(INVALID_WORD),
        u64::try_from(M).unwrap_or(INVALID_WORD),
        u64::try_from(descriptor.len()).unwrap_or(INVALID_WORD),
    ];
    if !agree_header(communicator, header) {
        return Err(FftError::CollectiveDescriptorMismatch);
    }
    collective_descriptor_ref(communicator, Some(descriptor), Some(descriptor.len()))
}

fn validate_workspace_lengths_values(
    fft_scratch_len: usize,
    required_fft_scratch_len: usize,
    transpose_send_len: usize,
    required_transpose_send_len: usize,
    transpose_receive_len: usize,
    required_transpose_receive_len: usize,
) -> Result<(), FftError> {
    for (actual, required, kind) in [
        (fft_scratch_len, required_fft_scratch_len, "FFT scratch"),
        (
            transpose_send_len,
            required_transpose_send_len,
            "transpose send",
        ),
        (
            transpose_receive_len,
            required_transpose_receive_len,
            "transpose receive",
        ),
    ] {
        if actual < required {
            return Err(FftError::WorkspaceTooSmall {
                kind,
                required,
                actual,
            });
        }
    }
    Ok(())
}

fn collective_valid<C: CommunicatorCollectives>(comm: &C, valid: bool) -> bool {
    let value = i32::from(valid);
    let mut result = 0i32;
    comm.all_reduce_into(&value, &mut result, SystemOperation::min());
    result != 0
}

fn agree_result<C: CommunicatorCollectives, T, E>(comm: &C, result: Result<T, E>) -> Result<T, E>
where
    E: From<FftError>,
{
    if !collective_valid(comm, result.is_ok()) {
        return Err(result
            .err()
            .unwrap_or_else(|| E::from(FftError::CollectivePreconditionFailed)));
    }
    result
}

fn collective_descriptor<C: CommunicatorCollectives>(
    comm: &C,
    descriptor: Option<Vec<u64>>,
    expected_len: Option<usize>,
) -> Result<Vec<u64>, FftError> {
    let descriptor_ref = descriptor.as_deref();
    collective_descriptor_ref(comm, descriptor_ref, expected_len)?;
    descriptor.ok_or(FftError::PreparationFailed)
}

fn collective_descriptor_ref<C: CommunicatorCollectives>(
    comm: &C,
    descriptor: Option<&[u64]>,
    expected_len: Option<usize>,
) -> Result<(), FftError> {
    let mut minimum = None;
    let mut maximum = None;
    let ready = match (descriptor, expected_len) {
        (Some(descriptor), Some(expected_len)) if descriptor.len() == expected_len => {
            if Count::try_from(expected_len).is_err() {
                false
            } else {
                let mut local_minimum = Vec::new();
                let mut local_maximum = Vec::new();
                let allocated = local_minimum.try_reserve_exact(expected_len).is_ok()
                    && local_maximum.try_reserve_exact(expected_len).is_ok();
                if allocated {
                    local_minimum.extend(std::iter::repeat_n(0u64, expected_len));
                    local_maximum.extend(std::iter::repeat_n(0u64, expected_len));
                    minimum = Some(local_minimum);
                    maximum = Some(local_maximum);
                }
                allocated
            }
        }
        _ => false,
    };
    if !collective_valid(comm, ready) {
        return Err(FftError::PreparationFailed);
    }
    let descriptor = descriptor.expect("collective descriptor readiness succeeded");
    let minimum = minimum
        .as_mut()
        .expect("collective descriptor minimum was allocated");
    let maximum = maximum
        .as_mut()
        .expect("collective descriptor maximum was allocated");
    comm.all_reduce_into(descriptor, minimum.as_mut_slice(), SystemOperation::min());
    comm.all_reduce_into(descriptor, maximum.as_mut_slice(), SystemOperation::max());
    if minimum != maximum {
        return Err(FftError::CollectiveDescriptorMismatch);
    }
    Ok(())
}

fn initialized_vec<T: Clone>(length: usize, value: T) -> Result<Vec<T>, FftError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| FftError::AllocationFailed { required: length })?;
    values.extend(std::iter::repeat_n(value, length));
    Ok(values)
}

fn map_array_allocation(error: ArrayError) -> FftError {
    match error {
        ArrayError::AllocationFailed { required } => FftError::AllocationFailed { required },
        other => FftError::Array(other),
    }
}

fn zero_complex<R: FftReal>() -> Complex<R> {
    Complex::new(R::zero(), R::zero())
}

#[cfg(test)]
#[path = "distributed/tests/layout_tests.rs"]
mod tests;
