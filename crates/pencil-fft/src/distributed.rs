//! Shared pencil routes, transport, rank agreement, and timing for distributed FFT plans.

#![allow(clippy::too_many_arguments)]

use std::{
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
    LocalTransposePlan, ManyPencilArray, MpiTopology, Pencil, PencilConfig, PencilError,
    PointToPointTransposePlan, SpatialAxis, TransposeError, TransposeWorkspace,
    TransposeWorkspaceRequirements,
};
use thiserror::Error;

use crate::{Complex, FftReal, route_kernel};

const DESCRIPTOR_SCHEMA: u64 = 5;
const INVALID_WORD: u64 = u64::MAX;
const METHOD_ALL_TO_ALLV: u64 = 0;
const METHOD_POINT_TO_POINT: u64 = 1;
const HEADER_WORDS: usize = 5;

#[cfg(test)]
const _: () = {
    assert!(DESCRIPTOR_SCHEMA == 5);
    assert!(HEADER_WORDS == 5);
};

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

mod collections;
pub use collections::CollectionError;
mod unified;

#[cfg(test)]
pub(crate) static MPI_TEST_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> =
    std::sync::OnceLock::new();

pub use tenferro_cpu::CpuEngine;
pub use tenferro_fft::{DhtnOptions, FftNorm, FftnOptions, R2rKind, R2rNorm, R2rnOptions};
#[cfg(feature = "fftw")]
pub use tenferro_fft::{Fftw, FftwPlanning};
pub use unified::{
    MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace,
};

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

#[derive(Debug)]
enum Transition<const N: usize, const M: usize> {
    /// The two adjacent stages already have the same registered layout.
    Identity,
    Local(LocalTransposePlan<N, M>),
    AllToAllv(AllToAllvTransposePlan<N, M>),
    PointToPoint(PointToPointTransposePlan<N, M>),
}

#[derive(Debug)]
struct StageTransition<const N: usize, const M: usize> {
    forward: Transition<N, M>,
    backward: Transition<N, M>,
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
            let previous = if index == 0 { 0 } else { axes[index - 1] };
            let is_distributed =
                match route_kernel::route_step_decomp(N, index, axis, previous, &mut decomposition)
                {
                    Ok(is_distributed) => is_distributed,
                    Err(_) => return Err(FftError::PreparationFailed),
                };
            let permutation = if permute_dims {
                let previous_axes = current.permutation().axes().map(SpatialAxis::index);
                let mut next_axes = [0; N];
                let Ok(()) = route_kernel::move_to_front_perm(&previous_axes, axis, &mut next_axes)
                else {
                    unreachable!("a stage axis below N occurs once in a permutation")
                };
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

/// Copies a sequence of stage pencils into one owned column for transition planning.
fn pencil_column<'a, I, const N: usize, const M: usize>(
    pencils: I,
) -> Result<Box<[Arc<Pencil<N, M>>]>, FftError>
where
    I: ExactSizeIterator<Item = &'a Arc<Pencil<N, M>>>,
{
    let required = pencils.len();
    let mut column = Vec::new();
    column
        .try_reserve_exact(required)
        .map_err(|_| FftError::AllocationFailed { required })?;
    column.extend(pencils.map(Arc::clone));
    Ok(column.into_boxed_slice())
}

fn build_transitions<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    pencils: &[Arc<Pencil<N, M>>],
    distributed: &[bool],
    extra_shape: &ExtraShape,
    method: TransposeMethod,
    real_transition_count: usize,
) -> Result<(Vec<StageTransition<N, M>>, usize, usize, usize, usize), FftError> {
    let required_columns = distributed
        .len()
        .checked_add(1)
        .ok_or(FftError::PreparationFailed)?;
    if pencils.len() < required_columns {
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
        let source = Arc::clone(&pencils[index]);
        let destination = Arc::clone(&pencils[index + 1]);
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

fn record_fft_timing<const N: usize>(
    report: Option<&mut TransformTiming<N>>,
    index: usize,
    started: Instant,
) {
    if let Some(timing) = report {
        let stage = &mut timing.stages[index];
        stage.fft = started.elapsed();
        stage.fft_calls += 1;
        stage.total = stage.fft + stage.transpose;
    }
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

fn execute_transition_views_timed<T: Equivalence + Copy + Clone, const N: usize, const M: usize>(
    transition: &Transition<N, M>,
    source: pencil_array::PencilArrayView<'_, T, N, M>,
    mut destination: pencil_array::PencilArrayViewMut<'_, T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
    mut report: Option<&mut TransformTiming<N>>,
    stage_index: usize,
) -> Result<(), FftError> {
    let started = report.as_ref().map(|_| Instant::now());
    let result = match transition {
        Transition::Identity => {
            destination
                .as_mut_slice()
                .copy_from_slice(source.as_slice());
            Ok(None)
        }
        Transition::Local(plan) => {
            plan.execute_views(source, destination)
                .expect("local transition was preflighted");
            Ok(None)
        }
        Transition::AllToAllv(plan) => {
            if report.is_some() {
                plan.execute_views_with_timing(source, destination, workspace)
                    .map(Some)
                    .map_err(FftError::Transpose)
            } else {
                plan.execute_views(source, destination, workspace)
                    .map(|_| None)
                    .map_err(FftError::Transpose)
            }
        }
        Transition::PointToPoint(plan) => {
            if report.is_some() {
                plan.execute_views_with_timing(source, destination, workspace)
                    .map(Some)
                    .map_err(FftError::Transpose)
            } else {
                plan.execute_views(source, destination, workspace)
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

fn agree_plan_header<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    operation: u64,
    expected_len: Option<usize>,
) -> Result<(), FftError> {
    let header = [
        DESCRIPTOR_SCHEMA,
        operation,
        u64::try_from(N).unwrap_or(INVALID_WORD),
        u64::try_from(M).unwrap_or(INVALID_WORD),
        expected_len
            .and_then(|length| u64::try_from(length).ok())
            .unwrap_or(INVALID_WORD),
    ];
    if !agree_header(communicator, header) {
        return Err(FftError::CollectiveDescriptorMismatch);
    }
    Ok(())
}

const WORD_CHUNK: usize = 64;

fn agree_descriptor_chunks<C: CommunicatorCollectives>(comm: &C, words: &[u64]) -> bool {
    let mut equal = true;
    for chunk in words.chunks(WORD_CHUNK) {
        let len = chunk.len();
        let mut paired = [0u64; 2 * WORD_CHUNK];
        let mut reduced = [0u64; 2 * WORD_CHUNK];
        let (top, bottom) = paired[..2 * len].split_at_mut(len);
        top.copy_from_slice(chunk);
        for (destination, &value) in bottom.iter_mut().zip(chunk.iter()) {
            *destination = !value;
        }
        comm.all_reduce_into(
            &paired[..2 * len],
            &mut reduced[..2 * len],
            SystemOperation::max(),
        );
        let (maximum, complemented_minimum) = reduced[..2 * len].split_at(len);
        equal &= maximum
            .iter()
            .zip(complemented_minimum)
            .all(|(&maximum, &complemented_minimum)| maximum == !complemented_minimum);
    }
    equal
}

fn agree_execution_descriptor_ref<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    operation: u64,
    descriptor: &[u64],
) -> Result<(), FftError> {
    agree_plan_header::<N, M>(communicator, operation, Some(descriptor.len()))?;
    if !agree_descriptor_chunks(communicator, descriptor) {
        return Err(FftError::CollectiveDescriptorMismatch);
    }
    Ok(())
}

/// Agrees the execution descriptor, validates run options, and agrees local
/// preflight while fusing the final descriptor chunk and preflight failure bit
/// into one stack-allocated MAX all-reduce.
///
/// Precedence is unchanged: descriptor mismatch wins over option validation,
/// which wins over local/peer preflight errors.
fn agree_execution_descriptor_and_preflight<E, const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    operation: u64,
    descriptor: &[u64],
    validate: impl FnOnce() -> Result<(), E>,
    preflight: impl FnOnce() -> Result<(), E>,
) -> Result<(), E>
where
    E: From<FftError>,
{
    agree_plan_header::<N, M>(communicator, operation, Some(descriptor.len()))?;
    if descriptor.is_empty() {
        validate()?;
        return agree_result(communicator, preflight());
    }
    let prefix = (descriptor.len() - 1) / WORD_CHUNK * WORD_CHUNK;
    let prefix_equal = agree_descriptor_chunks(communicator, &descriptor[..prefix]);
    let tail = &descriptor[prefix..];
    let tail_len = tail.len();

    let validated = validate();
    let local = if validated.is_ok() {
        preflight()
    } else {
        Ok(())
    };
    let count = 2 * tail_len + 1;
    let mut wire = [0u64; 2 * WORD_CHUNK + 1];
    let mut reduced = [0u64; 2 * WORD_CHUNK + 1];
    wire[0] = u64::from(local.is_err());
    let (top, bottom) = wire[1..count].split_at_mut(tail_len);
    top.copy_from_slice(tail);
    for (destination, &value) in bottom.iter_mut().zip(tail.iter()) {
        *destination = !value;
    }
    communicator.all_reduce_into(
        &wire[..count],
        &mut reduced[..count],
        SystemOperation::max(),
    );
    let (maximum, complemented_minimum) = reduced[1..count].split_at(tail_len);
    if !prefix_equal
        || maximum
            .iter()
            .zip(complemented_minimum)
            .any(|(&max_word, &comp_min)| max_word != !comp_min)
    {
        return Err(E::from(FftError::CollectiveDescriptorMismatch));
    }
    validated?;
    if reduced[0] != 0 {
        return Err(local
            .err()
            .unwrap_or_else(|| E::from(FftError::CollectivePreconditionFailed)));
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

fn zero_complex<R: FftReal>() -> Complex<R> {
    Complex::new(R::zero(), R::zero())
}

#[cfg(test)]
mod agreement_tests {
    use mpi::topology::Communicator;

    use super::*;

    #[test]
    #[ignore = "run in an isolated MPI test process with at least two ranks"]
    fn fft_fused_descriptor_chunk_boundaries_and_precedence() {
        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let ranks = world.size() as usize;
        assert!(ranks >= 2);
        let root = world.rank() == 0;
        let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
        let comm = topology.communicator();
        let op = 0x5445_5354_u64;

        // Empty descriptor falls back cleanly to validate + agree_result.
        assert!(agree_execution_descriptor_ref::<2, 1>(comm, op, &[]).is_ok());
        assert!(
            agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                comm,
                op,
                &[],
                || Ok(()),
                || Ok(()),
            )
            .is_ok()
        );
        assert!(matches!(
            agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                comm,
                op,
                &[],
                || Err(MpiFftError::Unsupported("bad")),
                || Err(FftError::WorkspaceMismatch.into()),
            ),
            Err(MpiFftError::Unsupported(_))
        ));
        assert!(matches!(
            agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                comm,
                op,
                &[],
                || Ok(()),
                || if root {
                    Err(FftError::WorkspaceMismatch.into())
                } else {
                    Ok(())
                },
            ),
            Err(MpiFftError::Fft(e)) if (root && matches!(e, FftError::WorkspaceMismatch))
                || (!root && matches!(e, FftError::CollectivePreconditionFailed))
        ));

        for len in [
            1usize,
            WORD_CHUNK - 1,
            WORD_CHUNK,
            WORD_CHUNK + 1,
            2 * WORD_CHUNK,
            2 * WORD_CHUNK + 1,
        ] {
            let make_words = |bad_word: Option<usize>| -> Vec<u64> {
                (0..len)
                    .map(|i| {
                        if root && Some(i) == bad_word {
                            0
                        } else {
                            u64::MAX - (i as u64)
                        }
                    })
                    .collect()
            };

            // Flipping word 0 (first chunk) and word len - 1 (exact tail, including
            // the 1-word tail at len = 65 and 129) must always report mismatch and
            // preempt both validate and preflight errors.
            for bad in [0usize, len - 1] {
                let words = make_words(Some(bad));
                assert!(matches!(
                    agree_execution_descriptor_ref::<2, 1>(comm, op, &words),
                    Err(FftError::CollectiveDescriptorMismatch)
                ));
                assert!(matches!(
                    agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                        comm,
                        op,
                        &words,
                        || Ok(()),
                        || Ok(()),
                    ),
                    Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
                ));
                assert!(matches!(
                    agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                        comm,
                        op,
                        &words,
                        || Err(MpiFftError::Unsupported("overlap")),
                        || Err(FftError::WorkspaceMismatch.into()),
                    ),
                    Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
                ));
                assert!(matches!(
                    agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                        comm,
                        op,
                        &words,
                        || Ok(()),
                        || if root {
                            Err(FftError::WorkspaceMismatch.into())
                        } else {
                            Ok(())
                        },
                    ),
                    Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
                ));
            }

            let matching = make_words(None);
            assert!(agree_execution_descriptor_ref::<2, 1>(comm, op, &matching).is_ok());

            // Agreed descriptor + validate error -> validate wins without invoking preflight.
            let mut preflight_called = false;
            assert!(matches!(
                agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                    comm,
                    op,
                    &matching,
                    || Err(MpiFftError::Unsupported("overlap")),
                    || {
                        preflight_called = true;
                        Err(FftError::WorkspaceMismatch.into())
                    },
                ),
                Err(MpiFftError::Unsupported(_))
            ));
            assert!(!preflight_called);

            // Agreed descriptor + asymmetric local preflight error -> local error vs peer error.
            let preflight_res = agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                comm,
                op,
                &matching,
                || Ok(()),
                || {
                    if root {
                        Err(FftError::WorkspaceMismatch.into())
                    } else {
                        Ok(())
                    }
                },
            );
            if root {
                assert!(matches!(
                    preflight_res,
                    Err(MpiFftError::Fft(FftError::WorkspaceMismatch))
                ));
            } else {
                assert!(matches!(
                    preflight_res,
                    Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
                ));
            }

            // Clean success.
            assert!(
                agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                    comm,
                    op,
                    &matching,
                    || Ok(()),
                    || Ok(()),
                )
                .is_ok()
            );
        }
    }
}
