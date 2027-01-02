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
use pencil_array::threadteam::Exec;
use pencil_array::{
    AllToAllvTransposePlan, ArrayError, AxisPermutation, ExtraShape, LocalTransposeError,
    LocalTransposePlan, ManyPencilArray, MpiTopology, Pencil, PencilConfig, PencilError,
    PointToPointTransposePlan, SpatialAxis, TransposeError, TransposeWorkspace,
    TransposeWorkspaceRequirements,
};
use thiserror::Error;

use crate::route_kernel::{self, TransitionKind};
use crate::{Complex, FftReal};

/// Timing aggregated into one fixed route-stage slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTiming {
    /// Local transform duration.
    pub fft: Duration,
    /// Wall-clock sum of route transitions in this slot (same-type initial transition lands in slot 0; real endpoint redistributions are unslotted).
    pub transpose: Duration,
    /// Local FFT phases counted in `fft`.
    pub fft_calls: u64,
    /// Route transitions counted in `transpose`.
    pub transition_calls: u64,
    /// Summed transport phases for this slot (unused/local phases are zero).
    pub communication: pencil_array::TransposeTiming,
    /// `fft + transpose`.
    pub total: Duration,
}

/// Route-stage timings exposing the active `len` prefix via slice deref/iteration while [`Self::map`] visits all `N` slots.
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

/// Profiled distributed transform timings (stages in selected-axis order; transition `i -> i + 1` in slot `i`; see [`StageTiming::transpose`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformTiming<const N: usize> {
    /// One entry for each executed route stage, in route order.
    pub stages: StageTimings<N>,
    /// Wall-clock duration of the complete call.
    pub total: Duration,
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

pub use unified::collections::CollectionError;
pub mod unified;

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
        route_kernel::method_word(self == Self::PointToPoint)
    }
}

/// The transport and memory-layout policy for a distributed transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributedLayout {
    /// The checked MPI transport used for distributed transitions.
    pub transpose_method: TransposeMethod,
    /// Whether each stage permutes its transform axis to memory axis 0 (`false` keeps identity memory order with strided line kernels).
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

fn try_vec<T>(required: usize) -> Result<Vec<T>, FftError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(required)
        .map_err(|_| FftError::AllocationFailed { required })?;
    Ok(values)
}

fn registered_pencils<'a, const N: usize, const M: usize>(
    pencils: impl Iterator<Item = &'a Arc<Pencil<N, M>>>,
) -> Result<Box<[Arc<Pencil<N, M>>]>, FftError> {
    let (minimum, maximum) = pencils.size_hint();
    let mut registered = try_vec(maximum.unwrap_or(minimum))?;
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

fn map_route_error(error: route_kernel::RouteKernelError) -> FftError {
    match error {
        route_kernel::RouteKernelError::InvalidDimensions => FftError::InvalidDimensions,
        route_kernel::RouteKernelError::ZeroGlobalExtent { axis } => {
            FftError::Pencil(PencilError::ZeroGlobalExtent { axis })
        }
        route_kernel::RouteKernelError::InvalidInputLayout => FftError::InvalidInputLayout,
        _ => FftError::PreparationFailed,
    }
}

/// Checks the input geometry, then plans one stage per axis in `axes` order (`route_kernel`)
/// and builds each stage's pencil from the previous one.
fn build_route_ordered<const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    topology: &Arc<MpiTopology<M>>,
    global_shape: [usize; N],
    axes: &[usize],
    permute_dims: bool,
) -> Result<RouteCandidate<N, M>, FftError> {
    let input_decomp = input.decomposition().map(SpatialAxis::index);
    let input_perm = input.permutation().axes().map(SpatialAxis::index);
    let same_input =
        Arc::ptr_eq(input.topology(), topology) && input.global_shape() == &global_shape;
    route_kernel::route_geometry(&global_shape, &input_decomp, &input_perm, same_input)
        .map_err(map_route_error)?;
    let mut seen = [false; N];
    let route_len = route_kernel::route_len(axes, &mut seen).map_err(map_route_error)?;
    let mut stages = try_vec(route_len)?;
    let mut distributed = try_vec(route_len)?;
    // One row per stage on the heap: `N` rows of `N` words overflow the stack for large `N`.
    let mut decomps = try_vec(route_len.saturating_mul(M))?;
    let mut perms = try_vec(route_len.saturating_mul(N))?;
    distributed.resize(route_len, false);
    decomps.resize(route_len * M, 0);
    perms.resize(route_len * N, 0);
    let mut decomp = [0; M];
    let mut perm = [0; N];
    let mut next = [0; N];
    route_kernel::route_plan(
        &input_decomp,
        &input_perm,
        axes,
        permute_dims,
        &mut decomp,
        &mut perm,
        &mut next,
        &mut decomps,
        &mut perms,
        &mut distributed,
    )
    .map_err(map_route_error)?;

    let mut current = input;
    for index in 0..route_len {
        let source = Arc::clone(&current);
        // With no axis the single stage keeps the input pencil itself.
        let (axis, next) = match axes.get(index) {
            None => (0, Arc::clone(&current)),
            Some(&axis) => {
                let permutation =
                    AxisPermutation::new(std::array::from_fn(|i| perms[index * N + i]))
                        .map_err(PencilError::InvalidPermutation)
                        .map_err(FftError::Pencil)?;
                let next = current
                    .reconfigured(PencilConfig {
                        global_shape,
                        decomposition: std::array::from_fn(|t| decomps[index * M + t]),
                        permutation,
                    })
                    .map_err(FftError::Pencil)?;
                (axis, next)
            }
        };
        stages.push(RouteStage {
            axis,
            source,
            output: Arc::clone(&next),
        });
        current = next;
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
    let mut column = try_vec(pencils.len())?;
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
    let mut transitions = agree_result(communicator, try_vec(distributed.len()))?;

    let mut transpose_send_len = 0usize;
    let mut transpose_receive_len = 0usize;
    let mut real_transpose_send_len = 0usize;
    let mut real_transpose_receive_len = 0usize;
    let extra_count = extra_shape.element_count();

    for (index, &is_distributed) in distributed.iter().enumerate() {
        let source = Arc::clone(&pencils[index]);
        let destination = Arc::clone(&pencils[index + 1]);
        let (send_slot, receive_slot) = if index < real_transition_count {
            (
                &mut real_transpose_send_len,
                &mut real_transpose_receive_len,
            )
        } else {
            (&mut transpose_send_len, &mut transpose_receive_len)
        };
        match route_kernel::transition_kind(
            is_distributed,
            source.same_layout(destination.as_ref()),
        ) {
            TransitionKind::Distributed => {
                #[cfg(test)]
                unified::tests::record_transition_protocol_step(
                    unified::tests::TransitionProtocolStep::Forward,
                );
                let (forward, fwd_req) = build_one_distributed(
                    communicator,
                    Arc::clone(&source),
                    Arc::clone(&destination),
                    extra_shape,
                    method,
                )?;
                #[cfg(test)]
                unified::tests::record_transition_protocol_step(
                    unified::tests::TransitionProtocolStep::Backward,
                );
                let (backward, bwd_req) =
                    build_one_distributed(communicator, destination, source, extra_shape, method)?;
                *send_slot = (*send_slot).max(fwd_req.send_len.max(bwd_req.send_len));
                *receive_slot = (*receive_slot).max(fwd_req.receive_len.max(bwd_req.receive_len));
                transitions.push(StageTransition { forward, backward });
            }
            TransitionKind::Identity => transitions.push(StageTransition {
                forward: Transition::Identity,
                backward: Transition::Identity,
            }),
            TransitionKind::Local => {
                let local = (|| {
                    let forward =
                        LocalTransposePlan::new(Arc::clone(&source), Arc::clone(&destination))?;
                    let backward =
                        LocalTransposePlan::new(Arc::clone(&destination), Arc::clone(&source))?;
                    let send_len = source
                        .local_len()
                        .max(destination.local_len())
                        .checked_mul(extra_count)
                        .ok_or(FftError::PreparationFailed)?;
                    Ok::<_, FftError>((
                        StageTransition {
                            forward: Transition::Local(forward),
                            backward: Transition::Local(backward),
                        },
                        send_len,
                    ))
                })();
                #[cfg(test)]
                unified::tests::record_transition_protocol_step(
                    unified::tests::TransitionProtocolStep::Local,
                );
                let (transition, send_len) = agree_result(communicator, local)?;
                *send_slot = (*send_slot).max(send_len);
                transitions.push(transition);
            }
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

fn build_one_distributed<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    source: Arc<Pencil<N, M>>,
    destination: Arc<Pencil<N, M>>,
    extra_shape: &ExtraShape,
    method: TransposeMethod,
) -> Result<(Transition<N, M>, TransposeWorkspaceRequirements), FftError> {
    #[cfg(test)]
    unified::tests::record_transition_protocol_step(unified::tests::TransitionProtocolStep::Plan);
    let plan = agree_result(
        communicator,
        match method {
            TransposeMethod::AllToAllv => AllToAllvTransposePlan::new(source, destination)
                .map(Transition::AllToAllv)
                .map_err(FftError::Transpose),
            TransposeMethod::PointToPoint => PointToPointTransposePlan::new(source, destination)
                .map(Transition::PointToPoint)
                .map_err(FftError::Transpose),
        },
    )?;
    #[cfg(test)]
    unified::tests::record_transition_protocol_step(
        unified::tests::TransitionProtocolStep::WorkspaceRequirements,
    );
    let requirements = agree_result(
        communicator,
        match &plan {
            Transition::AllToAllv(p) => p.workspace_requirements(extra_shape),
            Transition::PointToPoint(p) => p.workspace_requirements(extra_shape),
            Transition::Identity | Transition::Local(_) => unreachable!("distributed transition"),
        }
        .map_err(FftError::Transpose),
    )?;
    Ok((plan, requirements))
}

enum TransitionTarget<'a, T, const N: usize, const M: usize> {
    InPlace(&'a mut ManyPencilArray<T, N, M>),
    Views(
        pencil_array::PencilArrayView<'a, T, N, M>,
        pencil_array::PencilArrayViewMut<'a, T, N, M>,
    ),
}

fn execute_transition_timed<
    T: Equivalence + Copy + Clone + Send + Sync,
    const N: usize,
    const M: usize,
>(
    transition: &Transition<N, M>,
    target: TransitionTarget<'_, T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
    mut report: Option<&mut TransformTiming<N>>,
    stage_index: usize,
    exec: Exec<'_>,
) -> Result<(), FftError> {
    let started = report.as_ref().map(|_| Instant::now());
    let timed = report.is_some();
    macro_rules! run_distributed {
        ($plan:expr, $target:expr) => {
            match ($target, timed) {
                (TransitionTarget::InPlace(i), true) => $plan
                    .execute_in_place_with_timing_and_exec(i, workspace, exec)
                    .map(Some),
                (TransitionTarget::InPlace(i), false) => $plan
                    .execute_in_place_with_exec(i, workspace, exec)
                    .map(|_| None),
                (TransitionTarget::Views(s, d), true) => $plan
                    .execute_views_with_timing_and_exec(s, d, workspace, exec)
                    .map(Some),
                (TransitionTarget::Views(s, d), false) => $plan
                    .execute_views_with_exec(s, d, workspace, exec)
                    .map(|_| None),
            }
            .map_err(FftError::Transpose)
        };
    }
    let result = match (transition, target) {
        (Transition::Identity, TransitionTarget::InPlace(_)) => Ok(None),
        (Transition::Identity, TransitionTarget::Views(source, mut destination)) => {
            destination
                .as_mut_slice()
                .copy_from_slice(source.as_slice());
            Ok(None)
        }
        (Transition::Local(plan), TransitionTarget::InPlace(intermediate)) => {
            plan.execute_in_place_with_exec(intermediate, workspace, exec)
                .expect("local transition was preflighted");
            Ok(None)
        }
        (Transition::Local(plan), TransitionTarget::Views(source, destination)) => {
            plan.execute_views_with_exec(source, destination, exec)
                .expect("local transition was preflighted");
            Ok(None)
        }
        (Transition::AllToAllv(plan), target) => run_distributed!(plan, target),
        (Transition::PointToPoint(plan), target) => run_distributed!(plan, target),
    };
    if let (Some(timing), Ok(Some(phases))) = (report.as_deref_mut(), result.as_ref()) {
        let comm = &mut timing.stages[stage_index].communication;
        comm.pack += phases.pack;
        comm.post_receive += phases.post_receive;
        comm.receive_wait += phases.receive_wait;
        comm.collective_wait += phases.collective_wait;
        comm.unpack += phases.unpack;
        comm.send_wait += phases.send_wait;
        comm.total += phases.total;
    }
    let result = result.map(|_| ());
    if let (Some(timing), Some(started)) = (report, started) {
        let stage = &mut timing.stages[stage_index];
        stage.transpose += started.elapsed();
        stage.transition_calls += 1;
        stage.total = stage.fft + stage.transpose;
    }
    result
}

const WORD_CHUNK: usize = 64;

fn pair_complement(words: &[u64], paired: &mut [u64]) {
    let (top, bottom) = paired.split_at_mut(words.len());
    top.copy_from_slice(words);
    for (dst, &value) in bottom.iter_mut().zip(words) {
        *dst = !value;
    }
}

fn paired_equal(maxima: &[u64], complemented_minima: &[u64]) -> bool {
    assert_eq!(maxima.len(), complemented_minima.len());
    maxima
        .iter()
        .zip(complemented_minima)
        .all(|(&maximum, &complemented_minimum)| {
            route_kernel::paired_word_agrees(maximum, complemented_minimum)
        })
}

fn agree_words<C: CommunicatorCollectives>(comm: &C, words: &[u64]) -> bool {
    #[cfg(test)]
    unified::tests::record_agreed_words(words);
    let mut equal = true;
    for chunk in words.chunks(WORD_CHUNK) {
        let count = 2 * chunk.len();
        let mut paired = [0u64; 2 * WORD_CHUNK];
        let mut reduced = [0u64; 2 * WORD_CHUNK];
        pair_complement(chunk, &mut paired[..count]);
        comm.all_reduce_into(
            &paired[..count],
            &mut reduced[..count],
            SystemOperation::max(),
        );
        let (maxima, complemented_minima) = reduced[..count].split_at(chunk.len());
        equal &= paired_equal(maxima, complemented_minima);
    }
    equal
}

fn agree_plan_header<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    operation: u64,
    expected_len: Option<usize>,
) -> Result<(), FftError> {
    let header = route_kernel::plan_header_words(operation, N, M, expected_len);
    if !agree_words(communicator, &header) {
        return Err(FftError::CollectiveDescriptorMismatch);
    }
    Ok(())
}

fn agree_execution_descriptor_ref<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    operation: u64,
    descriptor: &[u64],
) -> Result<(), FftError> {
    agree_plan_header::<N, M>(communicator, operation, Some(descriptor.len()))?;
    if !agree_words(communicator, descriptor) {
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
    let prefix_equal = agree_words(communicator, &descriptor[..prefix]);
    let tail = &descriptor[prefix..];
    let validated = validate();
    let local = if validated.is_ok() {
        preflight()
    } else {
        Ok(())
    };
    let count = 2 * tail.len() + 1;
    let mut wire = [0u64; 2 * WORD_CHUNK + 1];
    let mut reduced = [0u64; 2 * WORD_CHUNK + 1];
    wire[0] = u64::from(local.is_err());
    pair_complement(tail, &mut wire[1..count]);
    communicator.all_reduce_into(
        &wire[..count],
        &mut reduced[..count],
        SystemOperation::max(),
    );
    let (maxima, complemented_minima) = reduced[1..count].split_at(tail.len());
    if !prefix_equal || !paired_equal(maxima, complemented_minima) {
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
    let value = route_kernel::plan_gate_word(valid);
    let mut result = 0i32;
    comm.all_reduce_into(&value, &mut result, SystemOperation::min());
    #[cfg(test)]
    unified::tests::record_gate_min(value, result);
    route_kernel::plan_gate_passed(result)
}

fn agree_result<C: CommunicatorCollectives, T, E>(comm: &C, result: Result<T, E>) -> Result<T, E>
where
    E: From<FftError>,
{
    #[cfg(test)]
    let result = if unified::tests::consume_reverse_plan_failure_for_test() {
        Err(E::from(FftError::PreparationFailed))
    } else {
        result
    };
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
    let ready = matches!(
        (descriptor.as_deref(), expected_len),
        (Some(words), Some(len)) if words.len() == len && Count::try_from(len).is_ok()
    );
    if !collective_valid(comm, ready) {
        return Err(FftError::PreparationFailed);
    }
    let descriptor = descriptor.expect("collective descriptor readiness succeeded");
    if !agree_words(comm, &descriptor) {
        return Err(FftError::CollectiveDescriptorMismatch);
    }
    Ok(descriptor)
}

fn initialized_vec<T: Clone>(length: usize, value: T) -> Result<Vec<T>, FftError> {
    let mut values = try_vec(length)?;
    values.extend(std::iter::repeat_n(value, length));
    Ok(values)
}

fn zero_complex<R: FftReal>() -> Complex<R> {
    Complex::new(R::zero(), R::zero())
}

#[cfg(test)]
mod agreement_entry_tests;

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
                let peer_ws = if root {
                    Err(FftError::WorkspaceMismatch.into())
                } else {
                    Ok(())
                };
                for (v, p) in [
                    (Ok(()), Ok(())),
                    (
                        Err(MpiFftError::Unsupported("overlap")),
                        Err(FftError::WorkspaceMismatch.into()),
                    ),
                    (Ok(()), peer_ws),
                ] {
                    assert!(matches!(
                        agree_execution_descriptor_and_preflight::<MpiFftError, 2, 1>(
                            comm,
                            op,
                            &words,
                            || v,
                            || p,
                        ),
                        Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
                    ));
                }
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
