//! The unified distributed plan: one plan type, one collective constructor,
//! one per-axis transform specification, and one backend choice.
//!
//! Only the complex-to-complex slice on the CPU backend is implemented. It
//! reuses the legacy route, the checked transitions, the agreement helpers and
//! the timing records unchanged, so the transport, the failure contract and
//! the collective behaviour are the ones the legacy plans already have. Every
//! local stage calls `tenferro-fft` on a compact column-major rank-3 fold of
//! the local buffer; the fold is built from the pencil permutation, so building
//! it allocates nothing and it stays inline when the logical rank exceeds the
//! backend metadata rank.
//!
//! Forward is unnormalized, backward is unnormalized with the positive sign,
//! and inverse divides by the product of the selected transform lengths. These
//! are the crate's conventions, mapped onto the backend's per-direction
//! normalization options.

use std::{
    marker::PhantomData,
    mem::size_of,
    sync::{Arc, Mutex},
};

use mpi::datatype::Equivalence;
use pencil_array::{
    ArrayError, ExtraShape, ManyPencilArray, MpiTopology, OverwriteError, Pencil, PencilArray,
    PencilArrayView, PencilArrayViewMut, SpatialAxis, TransposeWorkspace,
};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions};
use tenferro_tensor::{
    Dest, ErrorKind, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite,
};
use thiserror::Error;

use super::mixed::AxisTransform;
use super::{
    C2cStageTransition, C2cTransition, DistributedLayout, FftError, agree_execution_descriptor_ref,
    agree_header, agree_result, build_c2c_route_ordered, build_transitions, collective_descriptor,
    collective_valid, execute_transition_timed, initialized_vec, pencil_columns,
    registered_pencils, zero_complex,
};
use crate::{Complex, FftReal};

// Collective operation words. They start above the highest word the legacy
// plans use (132) so a mixed-API collective on one communicator is rejected by
// the five-word header instead of being misread.
const OPERATION_PLAN: u64 = 138;
const OPERATION_PREPARE: u64 = 139;
const OPERATION_FORWARD: u64 = 140;
const OPERATION_BACKWARD: u64 = 141;
const OPERATION_INVERSE: u64 = 142;
const OPERATION_FORWARD_IN_PLACE: u64 = 143;
const OPERATION_BACKWARD_IN_PLACE: u64 = 144;
const OPERATION_INVERSE_IN_PLACE: u64 = 145;

// Descriptor words for the value kinds and the backend choice. A complex
// value keeps the input length; a real value does not.
const VALUE_COMPLEX: u64 = 1;
const BACKEND_CPU: u64 = 0;

/// First 16 hexadecimal digits of the pinned tenferro-rs revision.
///
/// The pin is part of the collective descriptor, so ranks that resolve
/// different tenferro revisions reject each other instead of mixing plans.
const TENFERRO_REVISION_TAG: u64 = 0x7dda_5ce7_5f6d_b165;

// Every public item of the distributed API is defined in this file.

/// Collective construction options for a distributed FFT plan.
///
/// Every field is public and has a chainable by-value setter of the same name.
/// This slice has no installable backend choice: the local stages always run on
/// the plan's own serial CPU engine, and the type is `#[non_exhaustive]` so a
/// later slice can add one without breaking callers.
///
/// # Example
///
/// ```
/// use pencil_fft::{AxisTransform, DistributedLayout, MpiFftOptions, TransposeMethod};
///
/// let defaults = MpiFftOptions::<2>::default();
/// assert_eq!(defaults.axes, [AxisTransform::Fft; 2]);
/// assert_eq!(defaults.layout, DistributedLayout::default());
/// assert_eq!(defaults.n, None);
///
/// let chosen = MpiFftOptions::default()
///     .axes([AxisTransform::Fft, AxisTransform::None])
///     .layout(DistributedLayout {
///         transpose_method: TransposeMethod::PointToPoint,
///         permute_dims: false,
///     })
///     .n(Some(6));
/// assert_eq!(chosen.axes, [AxisTransform::Fft, AxisTransform::None]);
/// assert_eq!(chosen.layout.transpose_method, TransposeMethod::PointToPoint);
/// assert!(!chosen.layout.permute_dims);
/// assert_eq!(chosen.n, Some(6));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MpiFftOptions<const N: usize> {
    /// The transform of every logical spatial axis.
    ///
    /// [`AxisTransform::Fft`] on every axis is the default.
    pub axes: [AxisTransform; N],
    /// The transport and memory-layout policy.
    pub layout: DistributedLayout,
    /// The length of the real output along the reduced axis of a standalone
    /// real-to-complex-inverse plan, or `None`.
    ///
    /// A complex-to-complex plan takes no real length, so this slice rejects
    /// `Some(_)` with [`MpiFftError::Unsupported`].
    pub n: Option<usize>,
}

impl<const N: usize> Default for MpiFftOptions<N> {
    fn default() -> Self {
        Self {
            axes: [AxisTransform::Fft; N],
            layout: DistributedLayout::default(),
            n: None,
        }
    }
}

impl<const N: usize> MpiFftOptions<N> {
    /// Returns these options with the given per-axis transforms.
    pub fn axes(self, axes: [AxisTransform; N]) -> Self {
        Self { axes, ..self }
    }

    /// Returns these options with the given transport and memory-layout policy.
    pub fn layout(self, layout: DistributedLayout) -> Self {
        Self { layout, ..self }
    }

    /// Returns these options with the given real output length.
    pub fn n(self, n: Option<usize>) -> Self {
        Self { n, ..self }
    }
}

/// Per-call options of an out-of-place or in-place execution.
///
/// The options are agreed collectively with the plan descriptor before any
/// payload communication, so ranks that pass different options fail together
/// instead of hanging.
///
/// This slice rejects every non-default option.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MpiFftRunOptions {
    /// Collect a per-stage timing report into [`MpiFftRunReport::timing`].
    pub timing: bool,
    /// Overlap the next local stage with point-to-point communication.
    pub overlap: bool,
}

impl MpiFftRunOptions {
    fn descriptor_words(self) -> [u64; 2] {
        [u64::from(self.timing), u64::from(self.overlap)]
    }

    fn validate(self) -> Result<(), MpiFftError> {
        if self.timing {
            return Err(MpiFftError::Unsupported("MpiFftRunOptions::timing"));
        }
        if self.overlap {
            return Err(MpiFftError::Unsupported("MpiFftRunOptions::overlap"));
        }
        Ok(())
    }
}

/// What one execution reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MpiFftRunReport<const N: usize> {
    /// Per-stage timings. This slice rejects [`MpiFftRunOptions::timing`], so
    /// the field is always `None`.
    pub timing: Option<super::TransformTiming<N>>,
}

/// Errors returned by the distributed FFT plan, its workspaces and carriers.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MpiFftError {
    /// A shared distributed validation, transition, or agreement failure.
    #[error(transparent)]
    Fft(#[from] FftError),

    /// The requested transform is not implemented by this plan.
    #[error("{0} is not supported by the distributed plan yet")]
    Unsupported(&'static str),

    /// A logical axis cannot carry the requested transform in this layout.
    #[error("logical axis {axis} cannot be transformed by this plan")]
    InvalidAxes {
        /// The rejected logical axis.
        axis: usize,
    },

    /// The in-place carrier is poisoned, or holds the other endpoint layout.
    #[error("distributed in-place carrier is poisoned or has the wrong layout")]
    InvalidCarrierState,

    /// The local backend rejected the stage.
    #[error("distributed local backend failed ({kind}): {message}")]
    Backend {
        /// The backend error category.
        kind: &'static str,
        /// The backend message.
        message: String,
    },
}

fn backend_kind(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Validation(_) => "validation",
        ErrorKind::Unsupported => "unsupported",
        ErrorKind::NumericalFailure => "numerical",
        ErrorKind::BackendFailure => "backend",
        ErrorKind::Io => "io",
        ErrorKind::RuntimeState => "runtime-state",
        ErrorKind::Internal => "internal",
        _ => "unknown",
    }
}

fn map_backend(error: tenferro_tensor::Error) -> MpiFftError {
    MpiFftError::Backend {
        kind: backend_kind(error.kind()),
        message: error.to_string(),
    }
}

fn map_array(error: ArrayError) -> MpiFftError {
    MpiFftError::Fft(error.into())
}

/// The direction of one execution, including its normalization.
///
/// Every public execution method is a one-line wrapper over `execute_into` or
/// `execute_in_place` with one of these values, so the public method set and
/// its normalization conventions can be reshaped in this file alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunDirection {
    Forward,
    Backward,
    Inverse,
}

impl RunDirection {
    fn operation(self, in_place: bool) -> u64 {
        match (self, in_place) {
            (Self::Forward, false) => OPERATION_FORWARD,
            (Self::Backward, false) => OPERATION_BACKWARD,
            (Self::Inverse, false) => OPERATION_INVERSE,
            (Self::Forward, true) => OPERATION_FORWARD_IN_PLACE,
            (Self::Backward, true) => OPERATION_BACKWARD_IN_PLACE,
            (Self::Inverse, true) => OPERATION_INVERSE_IN_PLACE,
        }
    }

    /// The local backend options for this direction.
    ///
    /// Forward is the unnormalized negative-sign transform, backward the
    /// unnormalized positive-sign one, and inverse the positive-sign transform
    /// normalized by the line length.
    fn options(self) -> FftOptions {
        let norm = match self {
            Self::Forward | Self::Inverse => FftNorm::Backward,
            Self::Backward => FftNorm::Forward,
        };
        FftOptions::default().axis(1).norm(norm)
    }
}

/// Completion state of an in-place carrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CarrierState {
    Input,
    Output,
    Poisoned,
}

/// The compact column-major `[leading, line, trailing]` fold of one local stage.
///
/// `leading * line * trailing` is the local element count including the extra
/// batches, `line` is the transformed extent, and the strides are
/// `[1, leading, leading * line]`. The fold is compact for every stage, whether
/// or not the route moves the transformed axis to the first memory position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fold {
    dims: [usize; 3],
}

impl Fold {
    fn new<const N: usize, const M: usize>(
        pencil: &Pencil<N, M>,
        axis: usize,
        extra_count: usize,
    ) -> Result<Self, MpiFftError> {
        let invalid = || MpiFftError::InvalidAxes { axis };
        let spatial = SpatialAxis::new::<N>(axis).map_err(|_| invalid())?;
        let position = pencil
            .permutation()
            .inverse_position(spatial)
            .map_err(|_| invalid())?;
        let memory = pencil.local_shape_memory();
        let product = |extents: &[usize]| {
            extents
                .iter()
                .try_fold(1usize, |product, &extent| product.checked_mul(extent))
        };
        let leading = product(&memory[..position]).ok_or_else(invalid)?;
        let trailing = product(&memory[position + 1..])
            .and_then(|product| product.checked_mul(extra_count))
            .ok_or_else(invalid)?;
        Ok(Self {
            dims: [leading, memory[position], trailing],
        })
    }

    fn strides(self) -> Result<[isize; 3], MpiFftError> {
        let [leading, line, _] = self.dims;
        let leading = isize::try_from(leading).map_err(|_| FftError::PreparationFailed)?;
        let block = leading
            .checked_mul(isize::try_from(line).map_err(|_| FftError::PreparationFailed)?)
            .ok_or(FftError::PreparationFailed)?;
        Ok([1, leading, block])
    }

    fn len(self) -> Result<usize, MpiFftError> {
        self.dims
            .iter()
            .try_fold(1usize, |product, &extent| product.checked_mul(extent))
            .ok_or_else(|| FftError::PreparationFailed.into())
    }

    fn is_empty(self) -> bool {
        self.dims.contains(&0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageOp {
    Identity,
    C2c,
}

struct UnifiedStage<const N: usize, const M: usize> {
    op: StageOp,
    fold: Fold,
    input: Arc<Pencil<N, M>>,
    output: Arc<Pencil<N, M>>,
}

/// The plan-owned local backend: one serial engine and one executor.
///
/// The execution methods take `&self`, while the backend executor and engine
/// take `&mut self`, so both live behind one mutex. A poisoned mutex is
/// recovered instead of panicking: the backend holds no invariant that a panic
/// elsewhere could break.
struct LocalExec {
    inner: Mutex<LocalExecInner>,
}

struct LocalExecInner {
    executor: FftExecutor,
    engine: CpuEngine,
}

impl LocalExec {
    fn new() -> Self {
        Self {
            inner: Mutex::new(LocalExecInner {
                executor: FftExecutor::default(),
                engine: CpuEngine::serial(),
            }),
        }
    }

    fn with<T>(&self, run: impl FnOnce(&mut FftExecutor, &mut CpuEngine) -> T) -> T {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let LocalExecInner { executor, engine } = &mut *guard;
        run(executor, engine)
    }
}

struct UnifiedCore<const N: usize, const M: usize> {
    stages: Box<[UnifiedStage<N, M>]>,
    initial_transition: C2cStageTransition<N, M>,
    transitions: Box<[C2cStageTransition<N, M>]>,
    extra_shape: ExtraShape,
    axes: [AxisTransform; N],
    layout: DistributedLayout,
    descriptor: Box<[u64]>,
    transpose_send_len: usize,
    transpose_receive_len: usize,
    exec: LocalExec,
}

impl<const N: usize, const M: usize> UnifiedCore<N, M> {
    fn input_pencil(&self) -> &Arc<Pencil<N, M>> {
        &self.stages[0].input
    }

    fn output_pencil(&self) -> &Arc<Pencil<N, M>> {
        &self
            .stages
            .last()
            .expect("a distributed route has at least one stage")
            .output
    }

    fn selected_len(&self) -> usize {
        self.stages
            .iter()
            .filter(|stage| stage.op != StageOp::Identity)
            .count()
    }

    /// Every registered route layout, the canonical input first.
    fn pencils(&self) -> Result<Box<[Arc<Pencil<N, M>>]>, MpiFftError> {
        let required = 2 * self.stages.len();
        let mut all = Vec::new();
        all.try_reserve_exact(required)
            .map_err(|_| FftError::AllocationFailed { required })?;
        for stage in self.stages.iter() {
            all.push(&stage.input);
            all.push(&stage.output);
        }
        Ok(registered_pencils(all.into_iter())?)
    }
}

/// A collective distributed FFT plan over one per-axis transform specification.
///
/// Construction and execution are collective: every rank must pass the same
/// communicator context, global shape, extra shape, transform axes, plan
/// options and run options. Construction agrees the header and the full
/// descriptor first, then agrees the local preparation, so a rank-local
/// rejection fails on every rank instead of hanging.
///
/// The plan owns the route, the checked transitions, one serial CPU engine and
/// one local executor. Like the legacy plans it holds MPI communicator handles,
/// so it is neither `Send` nor `Sync`; execution mutates only the caller's
/// workspace, destination or carrier.
///
/// This slice implements `Tin = Tout = Complex<R>`.
///
/// # Example
///
/// ```
/// use mpi::traits::*;
/// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
/// use pencil_fft::{AxisTransform, Complex, MpiFftOptions, MpiFftPlan, MpiFftRunOptions};
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let universe = mpi::initialize().expect("MPI must not already be initialized");
///     let world = universe.world();
///     let result = {
///         let world_size = usize::try_from(world.size())?;
///         let topology = MpiTopology::<1>::new(&world, [world_size])?;
///         let input = Pencil::<2, 1>::new_default(topology, [4 * world_size, 4])?;
///         let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::new(
///             input,
///             ExtraShape::scalar(),
///             &MpiFftOptions::default(),
///         )?;
///         let mut source = PencilArray::from_elem(
///             plan.input_pencil().clone(),
///             ExtraShape::scalar(),
///             Complex::new(0.0, 0.0),
///         )?;
///         for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
///             *value = Complex::new(index as f64, 0.0);
///         }
///         let original = source.as_slice().to_vec();
///         let mut transformed = PencilArray::from_elem(
///             plan.output_pencil().clone(),
///             ExtraShape::scalar(),
///             Complex::new(0.0, 0.0),
///         )?;
///         let mut workspace = plan.allocate_workspace()?;
///         let run = MpiFftRunOptions::default();
///         plan.forward_into(&source, &mut transformed, &mut workspace, &run)?;
///         let mut restored = PencilArray::from_elem(
///             plan.input_pencil().clone(),
///             ExtraShape::scalar(),
///             Complex::new(0.0, 0.0),
///         )?;
///         plan.inverse_into(&transformed, &mut restored, &mut workspace, &run)?;
///         for (actual, expected) in restored.as_slice().iter().zip(&original) {
///             assert!((actual.re - expected.re).abs() < 1e-9);
///             assert!((actual.im - expected.im).abs() < 1e-9);
///         }
///         Ok::<(), Box<dyn std::error::Error>>(())
///     };
///     result
/// }
/// ```
pub struct MpiFftPlan<Tin, Tout, const N: usize, const M: usize> {
    core: Arc<UnifiedCore<N, M>>,
    values: PhantomData<fn(Tin) -> Tout>,
}

/// Reusable storage for out-of-place and in-place execution of one plan.
///
/// The workspace is private to the plan that allocated it and holds the
/// registered intermediate layouts plus the shared checked transpose buffers.
/// Constructing several workspaces from one plan is supported.
pub struct MpiFftWorkspace<T, const N: usize, const M: usize> {
    core: Arc<UnifiedCore<N, M>>,
    intermediate: ManyPencilArray<T, N, M>,
    transpose: TransposeWorkspace<T>,
}

/// An opaque max-stage-capacity carrier for in-place execution.
///
/// The active view is available while the carrier holds the plan's input or
/// output endpoint layout. An execution poisons the carrier before its first
/// write and commits the target state only after every local stage and
/// transition succeeds. A poisoned carrier is rejected during the collective
/// preflight, before any payload communication or write, so every rank fails
/// together instead of leaving its peers in a transition.
pub struct MpiFftInPlaceArray<T, const N: usize, const M: usize> {
    core: Arc<UnifiedCore<N, M>>,
    array: ManyPencilArray<T, N, M>,
    state: CarrierState,
}

impl<T, const N: usize, const M: usize> MpiFftInPlaceArray<T, N, M> {
    /// Borrows the active view while the carrier is in a valid state.
    ///
    /// This borrow is noncollective.
    pub fn view(&self) -> Result<PencilArrayView<'_, T, N, M>, MpiFftError> {
        self.ensure_viewable()?;
        self.array.active_view().map_err(map_array)
    }

    /// Borrows the active mutable view while the carrier is in a valid state.
    ///
    /// This borrow is noncollective.
    pub fn view_mut(&mut self) -> Result<PencilArrayViewMut<'_, T, N, M>, MpiFftError> {
        self.ensure_viewable()?;
        self.array.active_view_mut().map_err(map_array)
    }

    fn ensure_viewable(&self) -> Result<(), MpiFftError> {
        match self.state {
            CarrierState::Input | CarrierState::Output => Ok(()),
            CarrierState::Poisoned => Err(MpiFftError::InvalidCarrierState),
        }
    }
}

/// Builds the route selection from the transform specifications.
fn selected_axes<const N: usize>(axes: [AxisTransform; N]) -> Result<Vec<usize>, MpiFftError> {
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(N)
        .map_err(|_| FftError::AllocationFailed { required: N })?;
    for (axis, transform) in axes.iter().copied().enumerate() {
        match transform {
            AxisTransform::None => {}
            AxisTransform::Fft => selected.push(axis),
            AxisTransform::Rfft => {
                return Err(MpiFftError::Unsupported("a real-to-complex axis"));
            }
            AxisTransform::R2r(_) => {
                return Err(MpiFftError::Unsupported("a real-to-real transform axis"));
            }
        }
    }
    Ok(selected)
}

fn axis_word(transform: AxisTransform) -> u64 {
    match transform {
        AxisTransform::None => 0,
        AxisTransform::Fft => 1,
        AxisTransform::Rfft => 2,
        AxisTransform::R2r(_) => 4,
    }
}

fn descriptor_len<const N: usize, const M: usize>(extra_shape: &ExtraShape) -> Option<usize> {
    N.checked_add(M)?
        .checked_add(1 + extra_shape.dimensions().len())?
        .checked_add(N + 9)
}

/// Builds the agreed descriptor: shape, grid, extra shape, axes, value kinds,
/// scalar width, layout, real output length, backend word and backend revision.
fn build_descriptor<const N: usize, const M: usize>(
    topology: &MpiTopology<M>,
    global_shape: [usize; N],
    extra_shape: &ExtraShape,
    axes: [AxisTransform; N],
    layout: DistributedLayout,
    n: Option<usize>,
    scalar_width: usize,
) -> Result<Vec<u64>, MpiFftError> {
    let length = descriptor_len::<N, M>(extra_shape).ok_or(FftError::PreparationFailed)?;
    let mut descriptor = Vec::new();
    descriptor
        .try_reserve_exact(length)
        .map_err(|_| FftError::AllocationFailed { required: length })?;
    let extra_rank = extra_shape.dimensions().len();
    let extents = global_shape
        .iter()
        .chain(topology.process_grid().iter())
        .chain(std::iter::once(&extra_rank))
        .chain(extra_shape.dimensions().iter())
        .chain(std::iter::once(&scalar_width));
    for &extent in extents {
        descriptor.push(u64::try_from(extent).map_err(|_| FftError::PreparationFailed)?);
    }
    descriptor.extend(axes.iter().map(|&transform| axis_word(transform)));
    descriptor.push(VALUE_COMPLEX);
    descriptor.push(VALUE_COMPLEX);
    descriptor.push(layout.transpose_method.descriptor_word());
    descriptor.push(u64::from(layout.permute_dims));
    let (n_present, n_value) = match n {
        Some(n) => (
            1u64,
            u64::try_from(n).map_err(|_| FftError::PreparationFailed)?,
        ),
        None => (0, 0),
    };
    descriptor.push(n_present);
    descriptor.push(n_value);
    descriptor.push(BACKEND_CPU);
    descriptor.push(TENFERRO_REVISION_TAG);
    if descriptor.len() != length {
        return Err(FftError::PreparationFailed.into());
    }
    Ok(descriptor)
}

/// Runs one folded stage out of place on the plan's local backend.
fn stage_into<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stage: &UnifiedStage<N, M>,
    direction: RunDirection,
    source: &[Complex<R>],
    destination: &mut [Complex<R>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    if stage.op == StageOp::Identity {
        if source.len() != destination.len() {
            return Err(FftError::PreparationFailed.into());
        }
        destination.copy_from_slice(source);
        return Ok(());
    }
    let len = stage.fold.len()?;
    if len != source.len() || len != destination.len() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.is_empty() {
        return Ok(());
    }
    let options = direction.options();
    let view = TypedTensorView::from_slice(stage.fold.dims, stage.fold.strides()?, 0, source)
        .map_err(map_backend)?;
    let target =
        TypedTensorViewMut::from_slice(stage.fold.dims, stage.fold.strides()?, 0, destination)
            .map_err(map_backend)?;
    let write = Dest::overwrite(TypedTensorWrite::from_view(target).into_tensor_write());
    exec.with(|executor, engine| match direction {
        RunDirection::Forward => executor.fft_into(&view, &options, engine, write),
        RunDirection::Backward | RunDirection::Inverse => {
            executor.ifft_into(&view, &options, engine, write)
        }
    })
    .map_err(map_backend)
}

/// Runs one folded stage in place on the plan's local backend.
fn stage_in_place<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stage: &UnifiedStage<N, M>,
    direction: RunDirection,
    data: &mut [Complex<R>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    if stage.op == StageOp::Identity {
        return Ok(());
    }
    if stage.fold.len()? != data.len() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.is_empty() {
        return Ok(());
    }
    let options = direction.options();
    let view = TypedTensorViewMut::from_slice(stage.fold.dims, stage.fold.strides()?, 0, data)
        .map_err(map_backend)?;
    let write = TypedTensorWrite::from_view(view).into_tensor_write();
    exec.with(|executor, engine| match direction {
        RunDirection::Forward => executor.fft_in_place(write, &options, engine),
        RunDirection::Backward | RunDirection::Inverse => {
            executor.ifft_in_place(write, &options, engine)
        }
    })
    .map_err(map_backend)
}

/// Runs every stage once on plan-owned zero buffers with the exact shapes.
///
/// The backend caches schedules, plans and scratch slabs by operation, dtype,
/// shape and options, never by pointer or stride, so the caller's first
/// execution then allocates nothing in the local stages. Caller data is never
/// touched.
fn warm_stages<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stages: &[UnifiedStage<N, M>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    let mut required = 0usize;
    for stage in stages {
        required = required.max(stage.fold.len()?);
    }
    if required == 0 {
        return Ok(());
    }
    let mut buffer = initialized_vec(required, zero_complex::<R>())?;
    let mut destination = initialized_vec(required, zero_complex::<R>())?;
    for direction in [
        RunDirection::Forward,
        RunDirection::Backward,
        RunDirection::Inverse,
    ] {
        for stage in stages.iter().filter(|stage| stage.op == StageOp::C2c) {
            let len = stage.fold.len()?;
            stage_in_place(exec, stage, direction, &mut buffer[..len])?;
        }
    }
    // The last selected stage is the only `_into` call: forward writes the
    // destination from the intermediate, and backward/inverse write the
    // intermediate from the source. Both use this stage's fold and options.
    if let Some(stage) = stages.iter().rev().find(|stage| stage.op == StageOp::C2c) {
        let len = stage.fold.len()?;
        for direction in [
            RunDirection::Forward,
            RunDirection::Backward,
            RunDirection::Inverse,
        ] {
            stage_into(
                exec,
                stage,
                direction,
                &buffer[..len],
                &mut destination[..len],
            )?;
        }
    }
    Ok(())
}

/// Builds the stages and their folds, then warms them on internal buffers.
fn prepare_stages<R: FftReal, const N: usize, const M: usize>(
    route: &super::C2cRouteCandidate<N, M>,
    axes: [AxisTransform; N],
    extra_shape: &ExtraShape,
) -> Result<(Box<[UnifiedStage<N, M>]>, LocalExec), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    #[cfg(test)]
    if consume_prepare_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    let extra_count = extra_shape.element_count();
    let mut stages = Vec::new();
    stages
        .try_reserve_exact(route.stages.len())
        .map_err(|_| FftError::AllocationFailed {
            required: route.stages.len(),
        })?;
    for route_stage in route.stages.iter() {
        if route_stage
            .output
            .decomposition()
            .iter()
            .any(|distributed| distributed.index() == route_stage.axis)
            || route_stage.output.local_shape_logical()[route_stage.axis]
                != route_stage.output.global_shape()[route_stage.axis]
        {
            return Err(FftError::PreparationFailed.into());
        }
        let op = match axes[route_stage.axis] {
            AxisTransform::None => StageOp::Identity,
            AxisTransform::Fft => StageOp::C2c,
            _ => return Err(FftError::PreparationFailed.into()),
        };
        stages.push(UnifiedStage {
            op,
            fold: Fold::new(route_stage.output.as_ref(), route_stage.axis, extra_count)?,
            input: Arc::clone(&route_stage.source),
            output: Arc::clone(&route_stage.output),
        });
    }
    let stages = stages.into_boxed_slice();
    let exec = LocalExec::new();
    warm_stages::<R, N, M>(&exec, &stages)?;
    Ok((stages, exec))
}

impl<R: FftReal, const N: usize, const M: usize> MpiFftPlan<Complex<R>, Complex<R>, N, M>
where
    Complex<R>: Equivalence + TensorScalar,
{
    /// Collectively builds a plan over one per-axis transform specification.
    ///
    /// [`MpiFftOptions::axes`] names the transform of every logical spatial
    /// axis. Only [`AxisTransform::None`] and [`AxisTransform::Fft`] are
    /// accepted by this slice, and [`MpiFftOptions::n`] must stay `None`: the
    /// other variants and any real output length return
    /// [`MpiFftError::Unsupported`] on every rank, after the descriptor
    /// agreement and before any preparation.
    pub fn new(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &MpiFftOptions<N>,
    ) -> Result<Self, MpiFftError> {
        let topology = Arc::clone(input.topology());
        let global_shape = *input.global_shape();
        let communicator = topology.communicator();
        let layout = options.layout;
        let axes = options.axes;
        let n = options.n;

        let expected_len = descriptor_len::<N, M>(&extra);
        let descriptor = expected_len.and_then(|_| {
            build_descriptor::<N, M>(
                &topology,
                global_shape,
                &extra,
                axes,
                layout,
                n,
                size_of::<R>(),
            )
            .ok()
        });
        let header = [
            super::DESCRIPTOR_SCHEMA,
            OPERATION_PLAN,
            u64::try_from(N).unwrap_or(u64::MAX),
            u64::try_from(M).unwrap_or(u64::MAX),
            expected_len
                .and_then(|length| u64::try_from(length).ok())
                .unwrap_or(u64::MAX),
        ];
        if !agree_header(communicator, header) {
            return Err(FftError::CollectiveDescriptorMismatch.into());
        }
        // The axes, layout, backend and backend revision are identical on
        // every rank from here on, so a later local rejection without its own
        // collective is still collective by construction.
        let descriptor = collective_descriptor(communicator, descriptor, expected_len)?;
        if n.is_some() {
            return Err(MpiFftError::Unsupported("a real output length"));
        }
        let selected = selected_axes(axes)?;

        let route = agree_result(
            communicator,
            build_c2c_route_ordered(
                Ok(input),
                &topology,
                global_shape,
                &selected,
                layout.permute_dims,
            ),
        )?;

        // Phase two: a distinct operation word marks the local preparation
        // agreement, so a mixed-API collective cannot be mistaken for it.
        if !agree_header(
            communicator,
            [
                header[0],
                OPERATION_PREPARE,
                header[2],
                header[3],
                header[4],
            ],
        ) {
            return Err(FftError::CollectiveDescriptorMismatch.into());
        }
        let prepared = prepare_stages::<R, N, M>(&route, axes, &extra);
        if !collective_valid(communicator, prepared.is_ok()) {
            return Err(match prepared {
                Err(error) => error,
                Ok(_) => FftError::CollectivePreconditionFailed.into(),
            });
        }
        let (stages, exec) = prepared.expect("agreed stage preparation succeeded");

        let first = [
            Arc::clone(&route.stages[0].source),
            Arc::clone(&route.stages[0].output),
        ];
        let (initial_inputs, initial_outputs) =
            agree_result(communicator, pencil_columns(first.iter(), first.iter()))?;
        let (mut initial_transitions, initial_send, initial_receive, _, _) =
            build_transitions::<N, M>(
                communicator,
                &initial_inputs,
                &initial_outputs,
                &[route.distributed[0]],
                &extra,
                layout.transpose_method,
                0,
            )?;
        let initial_transition = initial_transitions
            .pop()
            .ok_or(FftError::PreparationFailed)?;

        let (transition_layouts, _) = agree_result(
            communicator,
            pencil_columns(
                route.stages.iter().map(|stage| &stage.output),
                route.stages.iter().map(|stage| &stage.output),
            ),
        )?;
        let (transitions, transpose_send_len, transpose_receive_len, _, _) =
            build_transitions::<N, M>(
                communicator,
                &transition_layouts,
                &transition_layouts,
                &route.distributed[1..],
                &extra,
                layout.transpose_method,
                0,
            )?;

        let core = UnifiedCore {
            stages,
            initial_transition,
            transitions: transitions.into_boxed_slice(),
            extra_shape: extra,
            axes,
            layout,
            descriptor: descriptor.into_boxed_slice(),
            transpose_send_len: transpose_send_len.max(initial_send),
            transpose_receive_len: transpose_receive_len.max(initial_receive),
            exec,
        };
        // The route holds MPI communicator handles, which are neither `Send`
        // nor `Sync`, exactly like the legacy plans and `pencil_array::Pencil`.
        #[allow(clippy::arc_with_non_send_sync)]
        let core = Arc::new(core);
        Ok(Self {
            core,
            values: PhantomData,
        })
    }

    /// Allocates a zero-initialized workspace for this plan.
    pub fn allocate_workspace(&self) -> Result<MpiFftWorkspace<Complex<R>, N, M>, MpiFftError> {
        let intermediate = ManyPencilArray::from_elem(
            self.core.pencils()?,
            0,
            self.core.extra_shape.clone(),
            zero_complex::<R>(),
        )
        .map_err(map_array)?;
        let transpose = TransposeWorkspace::from_vecs(
            initialized_vec(self.core.transpose_send_len, zero_complex::<R>())?,
            initialized_vec(self.core.transpose_receive_len, zero_complex::<R>())?,
        );
        Ok(MpiFftWorkspace {
            core: Arc::clone(&self.core),
            intermediate,
            transpose,
        })
    }

    /// Allocates a zero-initialized in-place carrier in the input state.
    pub fn allocate_in_place(&self) -> Result<MpiFftInPlaceArray<Complex<R>, N, M>, MpiFftError> {
        let array = ManyPencilArray::from_elem(
            self.core.pencils()?,
            0,
            self.core.extra_shape.clone(),
            zero_complex::<R>(),
        )
        .map_err(map_array)?;
        Ok(MpiFftInPlaceArray {
            core: Arc::clone(&self.core),
            array,
            state: CarrierState::Input,
        })
    }

    /// Runs the unnormalized negative-sign forward transform from `src` into `dst`.
    pub fn forward_into(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Forward, src, dst, ws, *run)
    }

    /// Runs the unnormalized positive-sign backward transform from `src` into `dst`.
    pub fn backward_into(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Backward, src, dst, ws, *run)
    }

    /// Runs the positive-sign transform normalized by the selected lengths.
    pub fn inverse_into(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Inverse, src, dst, ws, *run)
    }

    /// Runs the forward transform inside `carrier`.
    ///
    /// # Example
    ///
    /// ```
    /// use mpi::traits::*;
    /// use pencil_array::{ExtraShape, MpiTopology, Pencil};
    /// use pencil_fft::{AxisTransform, Complex, MpiFftOptions, MpiFftPlan, MpiFftRunOptions};
    ///
    /// fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let universe = mpi::initialize().expect("MPI must not already be initialized");
    ///     let world = universe.world();
    ///     let result = {
    ///         let world_size = usize::try_from(world.size())?;
    ///         let topology = MpiTopology::<1>::new(&world, [world_size])?;
    ///         let input = Pencil::<2, 1>::new_default(topology, [4 * world_size, 4])?;
    ///         let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::new(
    ///             input,
    ///             ExtraShape::scalar(),
    ///             &MpiFftOptions::default(),
    ///         )?;
    ///         let mut carrier = plan.allocate_in_place()?;
    ///         {
    ///             let mut view = carrier.view_mut()?;
    ///             for (index, value) in view.as_mut_slice().iter_mut().enumerate() {
    ///                 *value = Complex::new(index as f64 + 1.0, 0.0);
    ///             }
    ///         }
    ///         let original = carrier.view()?.as_slice().to_vec();
    ///         let mut workspace = plan.allocate_workspace()?;
    ///         let run = MpiFftRunOptions::default();
    ///         plan.forward_in_place(&mut carrier, &mut workspace, &run)?;
    ///         plan.inverse_in_place(&mut carrier, &mut workspace, &run)?;
    ///         for (actual, expected) in carrier.view()?.as_slice().iter().zip(&original) {
    ///             assert!((actual.re - expected.re).abs() < 1e-9);
    ///             assert!((actual.im - expected.im).abs() < 1e-9);
    ///         }
    ///         Ok::<(), Box<dyn std::error::Error>>(())
    ///     };
    ///     result
    /// }
    /// ```
    pub fn forward_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Forward, carrier, ws, *run)
    }

    /// Runs the unnormalized positive-sign backward transform inside `carrier`.
    pub fn backward_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Backward, carrier, ws, *run)
    }

    /// Runs the normalized positive-sign transform inside `carrier`.
    pub fn inverse_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Inverse, carrier, ws, *run)
    }

    fn execute_into(
        &self,
        direction: RunDirection,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        let communicator = self.core.input_pencil().topology().communicator();
        agree_run(communicator, &self.core, direction.operation(false), run)?;
        run.validate()?;
        let local = self.preflight_out_of_place(direction, src, dst, ws);
        if !collective_valid(communicator, local.is_ok()) {
            return Err(local
                .err()
                .unwrap_or(FftError::CollectivePreconditionFailed.into()));
        }

        if self.core.selected_len() == 0 {
            if src.as_slice().len() != dst.as_slice().len() {
                return Err(FftError::PreparationFailed.into());
            }
            dst.as_mut_slice().copy_from_slice(src.as_slice());
            return Ok(MpiFftRunReport::default());
        }
        match direction {
            RunDirection::Forward => self.execute_forward(src, dst, ws)?,
            RunDirection::Backward | RunDirection::Inverse => {
                self.execute_reverse(direction, src, dst, ws)?
            }
        }
        Ok(MpiFftRunReport::default())
    }

    fn execute_in_place(
        &self,
        direction: RunDirection,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        let communicator = self.core.input_pencil().topology().communicator();
        agree_run(communicator, &self.core, direction.operation(true), run)?;
        run.validate()?;
        let local = self.preflight_in_place(direction, carrier, ws);
        if !collective_valid(communicator, local.is_ok()) {
            return Err(local
                .err()
                .unwrap_or(FftError::CollectivePreconditionFailed.into()));
        }

        let target = match direction {
            RunDirection::Forward => CarrierState::Output,
            RunDirection::Backward | RunDirection::Inverse => CarrierState::Input,
        };
        if self.core.selected_len() == 0 {
            carrier.state = target;
            return Ok(MpiFftRunReport::default());
        }
        carrier.state = CarrierState::Poisoned;
        let result = match direction {
            RunDirection::Forward => self.run_forward_in_place(carrier, ws),
            RunDirection::Backward | RunDirection::Inverse => {
                self.run_reverse_in_place(direction, carrier, ws)
            }
        };
        if result.is_ok() {
            carrier.state = target;
        }
        result?;
        Ok(MpiFftRunReport::default())
    }

    fn execute_forward(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let source = src.as_slice();
        ws.intermediate
            .overwrite_with(core.stages[0].input.as_ref(), |mut target| {
                if target.as_mut_slice().len() != source.len() {
                    return Err(FftError::PreparationFailed);
                }
                target.as_mut_slice().copy_from_slice(source);
                Ok::<_, FftError>(())
            })
            .map_err(|error| match error {
                OverwriteError::Array(error) => map_array(error),
                OverwriteError::Writer(error) => MpiFftError::Fft(error),
            })?;

        if !matches!(core.initial_transition.forward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.forward,
                &mut ws.intermediate,
                &mut ws.transpose,
                None,
                0,
            )?;
        }
        self.stage_in_place(&core.stages[0], RunDirection::Forward, &mut ws.intermediate)?;

        let last = core.stages.len() - 1;
        for (index, transition) in core.transitions.iter().enumerate() {
            execute_transition_timed(
                &transition.forward,
                &mut ws.intermediate,
                &mut ws.transpose,
                None,
                index,
            )?;
            let stage = &core.stages[index + 1];
            if index + 1 == last {
                let active = ws.intermediate.active_view().map_err(map_array)?;
                stage_into(
                    &core.exec,
                    stage,
                    RunDirection::Forward,
                    active.as_slice(),
                    dst.as_mut_slice(),
                )?;
            } else {
                self.stage_in_place(stage, RunDirection::Forward, &mut ws.intermediate)?;
            }
        }
        if last == 0 {
            let active = ws.intermediate.active_view().map_err(map_array)?;
            if active.as_slice().len() != dst.as_slice().len() {
                return Err(FftError::PreparationFailed.into());
            }
            dst.as_mut_slice().copy_from_slice(active.as_slice());
        }
        Ok(())
    }

    fn execute_reverse(
        &self,
        direction: RunDirection,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let last = core.stages.len() - 1;
        let stage = &core.stages[last];
        let source = src.as_slice();
        ws.intermediate
            .overwrite_with(stage.output.as_ref(), |mut target| {
                stage_into(&core.exec, stage, direction, source, target.as_mut_slice())
            })
            .map_err(|error| match error {
                OverwriteError::Array(error) => map_array(error),
                OverwriteError::Writer(error) => error,
            })?;

        for index in (0..core.transitions.len()).rev() {
            execute_transition_timed(
                &core.transitions[index].backward,
                &mut ws.intermediate,
                &mut ws.transpose,
                None,
                index,
            )?;
            self.stage_in_place(&core.stages[index], direction, &mut ws.intermediate)?;
        }
        if !matches!(core.initial_transition.backward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.backward,
                &mut ws.intermediate,
                &mut ws.transpose,
                None,
                0,
            )?;
        }
        let active = ws.intermediate.active_view().map_err(map_array)?;
        if active.as_slice().len() != dst.as_slice().len() {
            return Err(FftError::PreparationFailed.into());
        }
        dst.as_mut_slice().copy_from_slice(active.as_slice());
        Ok(())
    }

    fn stage_in_place(
        &self,
        stage: &UnifiedStage<N, M>,
        direction: RunDirection,
        intermediate: &mut ManyPencilArray<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let mut active = intermediate.active_view_mut().map_err(map_array)?;
        stage_in_place(&self.core.exec, stage, direction, active.as_mut_slice())
    }

    fn run_forward_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        if !matches!(core.initial_transition.forward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.forward,
                &mut carrier.array,
                &mut ws.transpose,
                None,
                0,
            )?;
        }
        {
            let mut active = carrier.array.active_view_mut().map_err(map_array)?;
            stage_in_place(
                &core.exec,
                &core.stages[0],
                RunDirection::Forward,
                active.as_mut_slice(),
            )?;
        }
        #[cfg(test)]
        consume_in_place_failure()?;
        for (index, transition) in core.transitions.iter().enumerate() {
            execute_transition_timed(
                &transition.forward,
                &mut carrier.array,
                &mut ws.transpose,
                None,
                index,
            )?;
            let mut active = carrier.array.active_view_mut().map_err(map_array)?;
            stage_in_place(
                &core.exec,
                &core.stages[index + 1],
                RunDirection::Forward,
                active.as_mut_slice(),
            )?;
        }
        Ok(())
    }

    fn run_reverse_in_place(
        &self,
        direction: RunDirection,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let last = core.stages.len() - 1;
        {
            let mut active = carrier.array.active_view_mut().map_err(map_array)?;
            stage_in_place(
                &core.exec,
                &core.stages[last],
                direction,
                active.as_mut_slice(),
            )?;
        }
        for index in (0..core.transitions.len()).rev() {
            execute_transition_timed(
                &core.transitions[index].backward,
                &mut carrier.array,
                &mut ws.transpose,
                None,
                index,
            )?;
            let mut active = carrier.array.active_view_mut().map_err(map_array)?;
            stage_in_place(
                &core.exec,
                &core.stages[index],
                direction,
                active.as_mut_slice(),
            )?;
        }
        if !matches!(core.initial_transition.backward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.backward,
                &mut carrier.array,
                &mut ws.transpose,
                None,
                0,
            )?;
        }
        Ok(())
    }

    fn preflight_out_of_place(
        &self,
        direction: RunDirection,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &PencilArray<Complex<R>, N, M>,
        ws: &MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        if !Arc::ptr_eq(&ws.core, core) {
            return Err(FftError::WorkspaceMismatch.into());
        }
        let (expected_source, expected_destination) = match direction {
            RunDirection::Forward => (core.input_pencil(), core.output_pencil()),
            RunDirection::Backward | RunDirection::Inverse => {
                (core.output_pencil(), core.input_pencil())
            }
        };
        if !src.pencil().same_layout(expected_source.as_ref()) {
            return Err(FftError::InputLayoutMismatch.into());
        }
        if !dst.pencil().same_layout(expected_destination.as_ref()) {
            return Err(FftError::OutputLayoutMismatch.into());
        }
        if src.extra_shape() != &core.extra_shape || dst.extra_shape() != &core.extra_shape {
            return Err(FftError::ExtraShapeMismatch.into());
        }
        if ws.intermediate.extra_shape() != &core.extra_shape {
            return Err(FftError::WorkspaceMismatch.into());
        }
        validate_transpose_lengths(core, &ws.transpose)?;
        let active = ws.intermediate.active_pencil().map_err(map_array)?;
        if !core.stages.iter().any(|stage| {
            active.same_layout(stage.input.as_ref()) || active.same_layout(stage.output.as_ref())
        }) {
            return Err(FftError::WorkspaceMismatch.into());
        }
        Ok(())
    }

    fn preflight_in_place(
        &self,
        direction: RunDirection,
        carrier: &MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        if !Arc::ptr_eq(&carrier.core, core) || !Arc::ptr_eq(&ws.core, core) {
            return Err(FftError::WorkspaceMismatch.into());
        }
        let expected_state = match direction {
            RunDirection::Forward => CarrierState::Input,
            RunDirection::Backward | RunDirection::Inverse => CarrierState::Output,
        };
        if carrier.state != expected_state {
            return Err(MpiFftError::InvalidCarrierState);
        }
        if carrier.array.extra_shape() != &core.extra_shape {
            return Err(FftError::ExtraShapeMismatch.into());
        }
        let expected_pencil = match direction {
            RunDirection::Forward => core.input_pencil(),
            RunDirection::Backward | RunDirection::Inverse => core.output_pencil(),
        };
        let active = carrier.array.active_pencil().map_err(map_array)?;
        if !active.same_layout(expected_pencil.as_ref()) {
            return Err(MpiFftError::InvalidCarrierState);
        }
        validate_transpose_lengths(core, &ws.transpose)
    }
}

impl<Tin, Tout, const N: usize, const M: usize> MpiFftPlan<Tin, Tout, N, M> {
    /// Returns the canonical input pencil.
    pub fn input_pencil(&self) -> &Arc<Pencil<N, M>> {
        self.core.input_pencil()
    }

    /// Returns the derived output pencil.
    pub fn output_pencil(&self) -> &Arc<Pencil<N, M>> {
        self.core.output_pencil()
    }

    /// Returns the exact extra shape required by this plan.
    pub fn extra_shape(&self) -> &ExtraShape {
        &self.core.extra_shape
    }

    /// Returns the transport and memory-layout policy of this plan.
    pub fn layout(&self) -> DistributedLayout {
        self.core.layout
    }

    /// Returns the per-axis transform specification of this plan.
    pub fn axes(&self) -> [AxisTransform; N] {
        self.core.axes
    }
}

fn validate_transpose_lengths<T, const N: usize, const M: usize>(
    core: &UnifiedCore<N, M>,
    transpose: &TransposeWorkspace<T>,
) -> Result<(), MpiFftError> {
    for (actual, required, kind) in [
        (
            transpose.send_len(),
            core.transpose_send_len,
            "transpose send",
        ),
        (
            transpose.receive_len(),
            core.transpose_receive_len,
            "transpose receive",
        ),
    ] {
        if actual < required {
            return Err(FftError::WorkspaceTooSmall {
                kind,
                required,
                actual,
            }
            .into());
        }
    }
    Ok(())
}

/// Agrees the plan descriptor plus the run options before any write.
fn agree_run<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    core: &UnifiedCore<N, M>,
    operation: u64,
    run: MpiFftRunOptions,
) -> Result<(), MpiFftError> {
    let mut descriptor = Vec::new();
    descriptor
        .try_reserve_exact(core.descriptor.len() + 2)
        .map_err(|_| FftError::AllocationFailed {
            required: core.descriptor.len() + 2,
        })?;
    descriptor.extend_from_slice(&core.descriptor);
    descriptor.extend(run.descriptor_words());
    agree_execution_descriptor_ref::<N, M>(communicator, operation, &descriptor)?;
    Ok(())
}

#[cfg(test)]
thread_local! {
    static PREPARE_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static IN_PLACE_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes the next local stage preparation fail on this rank.
#[cfg(test)]
pub(crate) fn inject_prepare_failure() {
    PREPARE_FAILURE.with(|slot| slot.set(true));
}

/// Makes the next in-place execution fail after its first local stage.
#[cfg(test)]
pub(crate) fn inject_in_place_failure() {
    IN_PLACE_FAILURE.with(|slot| slot.set(true));
}

#[cfg(test)]
fn consume_prepare_failure() -> bool {
    PREPARE_FAILURE.with(|slot| slot.replace(false))
}

#[cfg(test)]
fn consume_in_place_failure() -> Result<(), MpiFftError> {
    if IN_PLACE_FAILURE.with(|slot| slot.replace(false)) {
        return Err(FftError::PreparationFailed.into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "unified/tests.rs"]
mod tests;
