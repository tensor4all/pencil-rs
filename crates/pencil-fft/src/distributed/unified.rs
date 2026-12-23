//! All plan families share a checked route, rank agreement and a tenferro executor.

use std::{
    convert::Infallible,
    marker::PhantomData,
    mem::size_of,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use mpi::datatype::Equivalence;
use pencil_array::{
    ArrayError, ExtraShape, ManyPencilArray, MpiTopology, OverlapError, OverwriteError, Pencil,
    PencilArray, PencilArrayView, PencilArrayViewMut, SpatialAxis, TransposeWorkspace,
};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions, R2rNorm};
#[cfg(feature = "fftw")]
use tenferro_fft::{Fftw, FftwPlanning};
use tenferro_tensor::{ErrorKind, TensorScalar, TypedTensorViewMut, TypedTensorWrite};
use thiserror::Error;

use super::{
    DistributedLayout, FftError, StageTransition, TransformTiming, Transition, TransitionTarget,
    TransposeMethod, agree_execution_descriptor_and_preflight, agree_plan_header, agree_result,
    build_route_ordered, build_transitions, collective_descriptor, execute_transition_timed,
    initialized_vec, pencil_column, registered_pencils, zero_complex,
};
use crate::route_kernel::{self, RouteKernelError};
use crate::{Complex, FftReal};

const OPERATION_PLAN: u64 = 138;
const OPERATION_PREPARE: u64 = 139;
const OPERATION_FORWARD: u32 = 140;
// 141 stays unused so no word is recycled after the forward/inverse-only surface.
const OPERATION_INVERSE: u32 = 142;
const OPERATION_FORWARD_IN_PLACE: u32 = 143;
// 144 stays unused for the same reason.
const OPERATION_INVERSE_IN_PLACE: u32 = 145;
// Distinct header words reject mixed single and collection calls.
const OPERATION_FORWARD_COLLECTION: u32 = 146;
const OPERATION_INVERSE_COLLECTION: u32 = 147;
const OPERATION_FORWARD_IN_PLACE_COLLECTION: u32 = 148;
const OPERATION_INVERSE_IN_PLACE_COLLECTION: u32 = 149;

// Descriptor words for the value kinds and the backend. A complex value keeps
// the input length; a real value does not.
const VALUE_COMPLEX: u64 = 1;
const VALUE_REAL: u64 = 2;
const R2R_REAL: u64 = 1;
const R2R_COMPLEX: u64 = 2;
const BACKEND_CPU: u64 = 0;
#[cfg(feature = "fftw")]
const BACKEND_FFTW: u64 = 1;

/// Which endpoint of a real plan is the caller's canonical input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Orientation {
    /// `rfftn`: the real input is canonical and the real axis is transformed
    /// first.
    R2c,
    /// `irfftn`: the complex input is canonical and the real axis is
    /// transformed last.
    C2r,
}

fn norm_word(norm: FftNorm) -> u64 {
    match norm {
        FftNorm::Backward => 0,
        FftNorm::Forward => 1,
        FftNorm::Ortho => 2,
    }
}

/// First 16 hexadecimal digits of the pinned tenferro-rs revision.
///
/// The pin is part of the collective descriptor, so ranks that resolve
/// different tenferro revisions reject each other instead of mixing plans.
const TENFERRO_REVISION_TAG: u64 = 0x094f_1b9b_f8bd_72d4;

/// Per-call options of an out-of-place or in-place execution.
///
/// The options are agreed collectively with the plan descriptor before any
/// payload communication, so ranks that pass different options fail together
/// instead of hanging.
///
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MpiFftRunOptions {
    /// Collect a per-stage timing report into [`MpiFftRunReport::timing`].
    ///
    /// One slot holds one route stage in forward route order, and the
    /// transition between stages `i` and `i + 1` lands in slot `i`. A same-type
    /// plan also reports its initial transition in slot 0. R2C and C2R leave
    /// endpoint redistributions out of the slots. The `transpose` duration
    /// includes the agreements made inside the transport call. The run total
    /// is this rank's wall-clock duration of the whole call. It includes the
    /// descriptor agreement, preflight, copies, and closing agreement. Timing
    /// is never reduced across ranks.
    ///
    /// With [`Self::overlap`], `transpose` excludes the callback's FFT time.
    /// That time goes in the FFT stage's slot. An overlapped transition adds
    /// no per-phase durations to `communication`.
    ///
    /// A run without timing reads no clock and reports `None`.
    pub timing: bool,
    /// Run the next local stage inside the point-to-point transition that
    /// precedes it: after the receive is unpacked and before the sends are
    /// waited for.
    ///
    /// Only out-of-place runs of point-to-point plans accept this option.
    /// Local transitions and transitions without a following FFT stay
    /// sequential. The complex-to-real boundary waits until after the
    /// collective spectrum check, so it does not overlap.
    /// Each callback exchange adds a final status all-reduce after the sends
    /// drain. For small messages its latency can outweigh the overlap benefit.
    pub overlap: bool,
}

impl MpiFftRunOptions {
    // Agree the flags in the header without copying the plan descriptor.
    fn operation_word(self, operation: u32) -> u64 {
        route_kernel::operation_word(operation, self.timing, self.overlap)
    }

    /// Rejects the run options this call cannot honour.
    ///
    /// Both the option and the transport method are agreed values, so every
    /// rank rejects or accepts together and no rank enters a collective alone.
    fn validate(self, in_place: bool, method: TransposeMethod) -> Result<(), MpiFftError> {
        if self.overlap {
            if in_place {
                return Err(MpiFftError::Unsupported(
                    "MpiFftRunOptions::overlap with an in-place run",
                ));
            }
            if method != TransposeMethod::PointToPoint {
                return Err(MpiFftError::Unsupported(
                    "MpiFftRunOptions::overlap without point-to-point transitions",
                ));
            }
        }
        Ok(())
    }
}

/// What one execution reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MpiFftRunReport<const N: usize> {
    /// Per-stage timings, present exactly when the run asked for them and
    /// succeeded. [`MpiFftRunOptions::timing`] documents the slots.
    pub timing: Option<TransformTiming<N>>,
}

/// Errors returned by the distributed FFT plan, its workspaces and carriers.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MpiFftError {
    /// A shared distributed validation, transition, or agreement failure.
    #[error(transparent)]
    Fft(#[from] FftError),

    /// A cosine or sine transform needs one kind or one kind per selected axis.
    #[error("R2rnOptions::kinds has {actual} entries; expected one or {axes}")]
    InvalidKinds {
        /// Number of selected spatial axes.
        axes: usize,
        /// Number of kinds supplied by the caller.
        actual: usize,
    },

    /// The requested transform, run option, engine or provider is not
    /// supported by this plan.
    #[error("{0} is not supported by the distributed plan yet")]
    Unsupported(&'static str),

    /// A logical axis cannot carry the requested transform in this layout.
    #[error("logical axis {axis} cannot be transformed by this plan")]
    InvalidAxes {
        /// The rejected axis index as given, before resolution.
        axis: isize,
    },

    /// The requested axis list repeats an axis.
    #[error("logical axis {axis} is selected more than once")]
    DuplicateAxes {
        /// The repeated axis index after resolution.
        axis: usize,
    },

    /// A standalone complex-to-real plan lacks the required output lengths,
    /// or a real-to-real axis has an invalid or unrepresentable logical length.
    #[error("invalid transform shape or logical transform length")]
    InvalidShape,

    /// A complex-to-real input has a constrained bin that is not finite or not
    /// real within the tolerance: the DC bin, or the Nyquist bin of an even
    /// real length, after the transverse inverse stages. Every rank returns it
    /// before the real output is written.
    #[error("the complex-to-real input has a non-finite or non-real DC or Nyquist bin")]
    InvalidSpectrum,

    /// The in-place carrier is poisoned, or holds the other endpoint layout.
    #[error("distributed in-place carrier is poisoned or has the wrong layout")]
    InvalidCarrierState,

    /// A local stage panicked on another rank inside an overlapped transition.
    ///
    /// The transport drains its sends before the panicking rank resumes
    /// unwinding, so its peers return this instead of entering the next
    /// collective. The workspace of such a run is not reusable.
    #[error("a local stage panicked on another rank during an overlapped transition")]
    PeerPanicked,

    /// The local backend rejected the stage.
    #[error("distributed local backend failed ({kind}): {message}")]
    Backend {
        /// The backend error category.
        kind: &'static str,
        /// The backend message.
        message: String,
        /// The backend's own error, available through [`Error::source`].
        ///
        /// [`Error::source`]: std::error::Error::source
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// This rank's FFTW provider failed to load.
    ///
    /// A caller that loads the provider itself passes the failure in as the
    /// engine argument, so [`std::error::Error::source`] stays the backend's
    /// own load error instead of a copy of its message.
    #[cfg(feature = "fftw")]
    #[error("FFTW provider setup failed: {0}")]
    Fftw(#[from] tenferro_fft::FftwError),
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
        source: Box::new(error),
    }
}

fn map_array(error: ArrayError) -> MpiFftError {
    MpiFftError::Fft(error.into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BackendSpec {
    kind: u64,
    planning: u64,
    threads: u64,
}

impl BackendSpec {
    const CPU: Self = Self {
        kind: BACKEND_CPU,
        planning: 0,
        threads: 0,
    };

    fn words(self) -> [u64; 3] {
        [self.kind, self.planning, self.threads]
    }
}

// Empty ranks must reject an unrecognized provider even though they do not
// enter the backend during warm-up.
fn classify_engine(engine: &CpuEngine) -> Result<BackendSpec, MpiFftError> {
    if engine.num_threads() != 1 {
        return Err(MpiFftError::Unsupported("a multi-threaded CpuEngine"));
    }
    if let Some(backend) = installed_backend(engine) {
        return Ok(backend);
    }
    if engine.fft_provider().is_some() {
        return Err(MpiFftError::Unsupported(
            "a CpuEngine carrying an FFT provider this build cannot identify",
        ));
    }
    Ok(BackendSpec::CPU)
}

#[cfg(feature = "fftw")]
fn installed_backend(engine: &CpuEngine) -> Option<BackendSpec> {
    let fftw = Fftw::installed(engine)?;
    let planning = match fftw.planning() {
        FftwPlanning::Estimate => 0,
        FftwPlanning::Measure => 1,
    };
    Some(BackendSpec {
        kind: BACKEND_FFTW,
        planning,
        threads: u64::try_from(fftw.threads().get()).unwrap_or(u64::MAX),
    })
}

#[cfg(not(feature = "fftw"))]
fn installed_backend(_engine: &CpuEngine) -> Option<BackendSpec> {
    None
}

/// The direction of one execution.
///
/// Every public execution method is a one-line wrapper over `execute_into` or
/// `execute_in_place` with one of these values, so the public method set can be
/// reshaped in this file alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunDirection {
    Forward,
    Inverse,
}

impl RunDirection {
    fn operation(self, in_place: bool) -> u32 {
        match (self, in_place) {
            (Self::Forward, false) => OPERATION_FORWARD,
            (Self::Inverse, false) => OPERATION_INVERSE,
            (Self::Forward, true) => OPERATION_FORWARD_IN_PLACE,
            (Self::Inverse, true) => OPERATION_INVERSE_IN_PLACE,
        }
    }

    /// The collection word of this direction. It is never a single-call word.
    fn collection_operation(self, in_place: bool) -> u32 {
        match (self, in_place) {
            (Self::Forward, false) => OPERATION_FORWARD_COLLECTION,
            (Self::Inverse, false) => OPERATION_INVERSE_COLLECTION,
            (Self::Forward, true) => OPERATION_FORWARD_IN_PLACE_COLLECTION,
            (Self::Inverse, true) => OPERATION_INVERSE_IN_PLACE_COLLECTION,
        }
    }
}

/// The local backend options of one stage: one axis of the folded view and the
/// plan's normalization.
///
/// Every stage takes the same normalization, and the backend applies it per
/// axis, so the sequence of stages yields the product of the per-axis factors.
fn stage_options(norm: FftNorm) -> FftOptions {
    FftOptions::default().axis(1).norm(norm)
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
        let invalid = || MpiFftError::InvalidAxes {
            axis: isize::try_from(axis).unwrap_or(isize::MAX),
        };
        let spatial = SpatialAxis::new::<N>(axis).map_err(|_| invalid())?;
        let position = pencil
            .permutation()
            .inverse_position(spatial)
            .map_err(|_| invalid())?;
        match route_kernel::fold_dims(&pencil.local_shape_memory(), position, extra_count) {
            Ok(dims) => Ok(Self { dims }),
            Err(_) => Err(invalid()),
        }
    }

    fn strides(self) -> Result<[isize; 3], MpiFftError> {
        match route_kernel::fold_strides(self.dims) {
            Ok(strides) => Ok(strides),
            Err(_) => Err(FftError::PreparationFailed.into()),
        }
    }

    fn len(self) -> Result<usize, MpiFftError> {
        match route_kernel::fold_len(self.dims) {
            Ok(len) => Ok(len),
            Err(_) => Err(FftError::PreparationFailed.into()),
        }
    }

    fn is_empty(self) -> bool {
        self.dims.contains(&0)
    }
}

struct UnifiedStage<const N: usize, const M: usize> {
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
    /// A local stage can exceed the 100 MiB default pool cap. Keep its scratch
    /// after warm-up so the next execution does not allocate it again.
    fn adopt(mut engine: CpuEngine) -> Self {
        engine.set_buffer_pool_limit_bytes(usize::MAX);
        Self {
            inner: Mutex::new(LocalExecInner {
                executor: FftExecutor::default(),
                engine,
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

/// The plan's route in construction order: the canonical input, the initial
/// transition, then one stage per transformed axis with a transition between
/// consecutive stages. `forward_into` walks it front to back and
/// `inverse_into` back to front.
///
/// A complex plan has only complex stages. A real plan has one boundary stage
/// that changes the element type, described by `real`: it is the first stage
/// of an R2C plan, whose initial transition then moves real data, and the last
/// stage of a standalone C2R plan, whose output endpoint is the real side of
/// the boundary. Every stage's `output` and fold describe its complex side, so
/// every transition between stages is complex.
struct UnifiedCore<const N: usize, const M: usize> {
    stages: Box<[UnifiedStage<N, M>]>,
    initial_transition: StageTransition<N, M>,
    transitions: Box<[StageTransition<N, M>]>,
    real: Option<RealBoundary<N, M>>,
    extra_shape: ExtraShape,
    exec: LocalExec,
    fft_norm: Option<FftNorm>,
    layout: DistributedLayout,
    descriptor: Box<[u64]>,
    transpose_send_len: usize,
    transpose_receive_len: usize,
}

/// The type-changing stage of a real plan.
struct RealBoundary<const N: usize, const M: usize> {
    orientation: Orientation,
    /// The real side of the boundary: the localized real layout of an R2C
    /// plan, and the output endpoint of a C2R plan.
    pencil: Arc<Pencil<N, M>>,
    /// `[leading, n, trailing]` on `pencil`. It equals the boundary stage's
    /// complex fold except for the line length.
    fold: Fold,
    /// The real length of the real axis.
    n: usize,
    /// The relative and absolute `InvalidSpectrum` tolerances.
    relative: f64,
    absolute: f64,
    /// The real transpose buffers of an R2C initial transition that moves the
    /// real data, and zero otherwise.
    transpose_send_len: usize,
    transpose_receive_len: usize,
}

impl<const N: usize, const M: usize> UnifiedCore<N, M> {
    fn fft_norm(&self) -> FftNorm {
        self.fft_norm
            .expect("Fourier plans have a Fourier normalization")
    }

    fn initial_slot(&self) -> Option<usize> {
        self.real.is_none().then_some(0)
    }

    fn input_pencil(&self) -> &Arc<Pencil<N, M>> {
        &self.stages[0].input
    }

    fn output_pencil(&self) -> &Arc<Pencil<N, M>> {
        match &self.real {
            Some(real) if real.orientation == Orientation::C2r => &real.pencil,
            _ => {
                &self
                    .stages
                    .last()
                    .expect("a distributed route has at least one stage")
                    .output
            }
        }
    }

    /// Every registered complex route layout, the canonical input first. The
    /// real input of an R2C plan is not complex, so it is left out.
    fn pencils(&self) -> Result<Box<[Arc<Pencil<N, M>>]>, MpiFftError> {
        let required = 2 * self.stages.len();
        let mut all = Vec::new();
        all.try_reserve_exact(required)
            .map_err(|_| FftError::AllocationFailed { required })?;
        let real_input = self
            .real
            .as_ref()
            .is_some_and(|real| real.orientation == Orientation::R2c);
        for (index, stage) in self.stages.iter().enumerate() {
            if index > 0 || !real_input {
                all.push(&stage.input);
            }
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
/// The plan owns the route, checked transitions, and local execution state.
/// FFT plans take over the serial CPU engine supplied to `*_with_engine`,
/// or create their own. A plan is neither `Send` nor `Sync` because it owns
/// MPI communicator handles. Out-of-place execution does not modify the source.
///
/// [`MpiFftPlan::fftn`], [`MpiFftPlan::r2rn`], and [`MpiFftPlan::dhtn`] keep
/// the element type and can run in place. [`MpiFftPlan::rfftn`] changes real
/// input to complex output and [`MpiFftPlan::irfftn`] changes complex input to
/// real output. The type-changing plans run out of place only.
///
/// # Example
///
/// ```
/// use mpi::traits::*;
/// use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
/// use pencil_fft::{Complex, DistributedLayout, FftnOptions, MpiFftPlan, MpiFftRunOptions};
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let universe = mpi::initialize().expect("MPI must not already be initialized");
///     let world = universe.world();
///     let result = {
///         let world_size = usize::try_from(world.size())?;
///         let topology = MpiTopology::<1>::new(&world, [world_size])?;
///         let input = Pencil::<2, 1>::new_default(topology, [4 * world_size, 4])?;
///         let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
///             input,
///             ExtraShape::scalar(),
///             &FftnOptions::default(),
///             DistributedLayout::default(),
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
    same_type: Option<Box<same_type::StageFn<Tin, N, M>>>,
}

/// Reusable storage for out-of-place and in-place execution of one plan.
///
/// The workspace is private to the plan that allocated it and holds the shared
/// checked transpose buffers. [`MpiFftPlan::allocate_workspace`] adds the
/// registered intermediate layouts that an out-of-place execution needs;
/// [`MpiFftPlan::allocate_in_place_workspace`] drops them, and either workspace
/// is accepted by the in-place methods. Constructing several workspaces from
/// one plan is supported.
///
/// For a same-type plan, `T` is the element type and `R` defaults to `T`.
/// A type-changing plan uses `MpiFftWorkspace<Complex<R>, N, M, R>`.
pub struct MpiFftWorkspace<T, const N: usize, const M: usize, R = T> {
    core: Arc<UnifiedCore<N, M>>,
    /// Present exactly when the workspace can run out of place.
    intermediate: Option<ManyPencilArray<T, N, M>>,
    transpose: TransposeWorkspace<T>,
    /// Present exactly when an R2C plan moves its real data before the
    /// boundary stage.
    staging: Option<RealStaging<R, N, M>>,
    /// The `InvalidSpectrum` statistics buffers of a real plan.
    spectrum: Option<spectrum::EndpointStatistics>,
}

/// The real layouts and transpose buffers of an R2C initial transition.
struct RealStaging<R, const N: usize, const M: usize> {
    intermediate: ManyPencilArray<R, N, M>,
    transpose: TransposeWorkspace<R>,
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
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidCarrierState`] while the carrier is
    /// poisoned.
    pub fn view(&self) -> Result<PencilArrayView<'_, T, N, M>, MpiFftError> {
        self.ensure_viewable()?;
        self.array.active_view().map_err(map_array)
    }

    /// Borrows the active mutable view while the carrier is in a valid state.
    ///
    /// This borrow is noncollective.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidCarrierState`] while the carrier is
    /// poisoned.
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

#[derive(Clone, Copy)]
struct RequestedBoundary {
    orientation: Orientation,
    axis: usize,
    n: usize,
}

enum Request<const N: usize> {
    Fft {
        mask: [bool; N],
        norm: FftNorm,
        boundary: Option<RequestedBoundary>,
    },
    RealSame {
        axes: [Option<r2r_stage::R2rOp>; N],
        norm: R2rNorm,
        complex: bool,
    },
}

impl<const N: usize> Request<N> {
    fn axis_mask(&self) -> [bool; N] {
        match self {
            Self::Fft { mask, .. } => *mask,
            Self::RealSame { axes, .. } => (*axes).map(|op| op.is_some()),
        }
    }

    fn boundary(&self) -> Option<RequestedBoundary> {
        match self {
            Self::Fft { boundary, .. } => *boundary,
            Self::RealSame { .. } => None,
        }
    }
}

/// Resolves the options of one family against the canonical input shape.
///
/// The axes resolve as in [`resolve_axes`], and the last listed axis is the
/// real axis of a real plan. A complex or R2C plan takes no `shape`. A
/// standalone C2R plan takes one output length per listed axis, in the listed
/// order: every transverse length equals its input extent, and the last one
/// is the real length `n` with `n / 2 + 1` equal to the input extent, because
/// no padding or cropping is supported.
fn resolve_request<const N: usize>(
    options: &FftnOptions,
    global_shape: [usize; N],
    orientation: Option<Orientation>,
) -> Result<Request<N>, MpiFftError> {
    let padded = || MpiFftError::Unsupported("a padded or cropped transform");
    if orientation != Some(Orientation::C2r) && options.shape.is_some() {
        return Err(padded());
    }
    let listed = resolve_axes::<N>(&options.axes)?;
    let mut mask = [false; N];
    for &axis in &listed {
        mask[axis] = true;
    }
    let Some(orientation) = orientation else {
        return Ok(Request::Fft {
            mask,
            norm: options.norm,
            boundary: None,
        });
    };
    let &axis = listed.last().ok_or(FftError::InvalidDimensions)?;
    let n = match orientation {
        Orientation::R2c => global_shape[axis],
        Orientation::C2r => {
            let shape = options.shape.as_deref().ok_or(MpiFftError::InvalidShape)?;
            let (&n, transverse) = shape.split_last().ok_or(MpiFftError::InvalidShape)?;
            if shape.len() != listed.len() || n == 0 {
                return Err(MpiFftError::InvalidShape);
            }
            if transverse
                .iter()
                .zip(&listed)
                .any(|(&length, &axis)| length != global_shape[axis])
                || route_kernel::half_spectrum_len(n) != global_shape[axis]
            {
                return Err(padded());
            }
            n
        }
    };
    Ok(Request::Fft {
        mask,
        norm: options.norm,
        boundary: Some(RequestedBoundary {
            orientation,
            axis,
            n,
        }),
    })
}

/// Resolves the caller's axes against the `N` logical spatial axes.
///
/// A negative index counts from `N`, an empty list selects every spatial axis
/// in ascending order, and extra axes are never selected because an index of
/// `N` or beyond is rejected. The result keeps the listed order.
fn resolve_axes<const N: usize>(axes: &[isize]) -> Result<Vec<usize>, MpiFftError> {
    let mut seen = [false; N];
    let mut listed = vec![0; if axes.is_empty() { N } else { axes.len() }];
    match route_kernel::resolve_axes_into(N, axes, &mut seen, &mut listed) {
        Ok(_) => Ok(listed),
        Err(RouteKernelError::InvalidAxis { axis }) => Err(MpiFftError::InvalidAxes { axis }),
        Err(RouteKernelError::DuplicateAxis { axis }) => Err(MpiFftError::DuplicateAxes { axis }),
        Err(
            RouteKernelError::PreparationFailed
            | RouteKernelError::LengthMismatch
            | RouteKernelError::InvalidKinds { .. }
            | RouteKernelError::InvalidAxisIndex,
        ) => {
            unreachable!("resolve_axes_into only rejects axes on sized buffers")
        }
    }
}

fn descriptor_len<const N: usize, const M: usize>(extra_shape: &ExtraShape) -> Option<usize> {
    N.checked_add(M)?
        .checked_add(1 + extra_shape.dimensions().len())?
        .checked_add(N + 12)
}

/// Include the real length because one half-spectrum extent admits two real lengths.
fn build_descriptor<const N: usize, const M: usize>(
    topology: &MpiTopology<M>,
    global_shape: [usize; N],
    extra_shape: &ExtraShape,
    request: &Request<N>,
    layout: DistributedLayout,
    scalar_width: usize,
    backend: BackendSpec,
) -> Result<Vec<u64>, MpiFftError> {
    let length = descriptor_len::<N, M>(extra_shape).ok_or(FftError::PreparationFailed)?;
    // A rank-local allocation failure here would return before the next
    // agreement and leave the peers inside it, so this allocates normally:
    // resource failures are not converted into rank-local errors.
    let to_word = |v: usize| -> Result<u64, MpiFftError> {
        u64::try_from(v).map_err(|_| FftError::PreparationFailed.into())
    };
    let mut descriptor = Vec::with_capacity(length);
    let extra_rank = extra_shape.dimensions().len();
    let extents = global_shape
        .iter()
        .chain(topology.process_grid().iter())
        .chain(std::iter::once(&extra_rank))
        .chain(extra_shape.dimensions().iter())
        .chain(std::iter::once(&scalar_width));
    for &extent in extents {
        descriptor.push(to_word(extent)?);
    }
    let (axes, values, norm_word) = match request {
        Request::Fft {
            mask,
            norm,
            boundary,
        } => {
            let values = match boundary.map(|boundary| boundary.orientation) {
                None => [VALUE_COMPLEX, VALUE_COMPLEX],
                Some(Orientation::R2c) => [VALUE_REAL, VALUE_COMPLEX],
                Some(Orientation::C2r) => [VALUE_COMPLEX, VALUE_REAL],
            };
            ((*mask).map(u64::from), values, norm_word(*norm))
        }
        Request::RealSame {
            axes,
            norm,
            complex,
        } => (
            (*axes).map(|op| match op {
                None => 0,
                Some(r2r_stage::R2rOp::R2r(kind)) => 2 + kind as u64,
                Some(r2r_stage::R2rOp::Dht) => 10,
            }),
            [if *complex { R2R_COMPLEX } else { R2R_REAL }; 2],
            u64::from(*norm == R2rNorm::Inverse),
        ),
    };
    descriptor.extend(axes);
    descriptor.extend(values);
    let (real_axis, real_len) = request.boundary().map_or((0, 0), |b| (b.axis, b.n));
    for word in [real_axis, real_len] {
        descriptor.push(to_word(word)?);
    }
    descriptor.push(norm_word);
    descriptor.push(layout.transpose_method.descriptor_word());
    descriptor.push(u64::from(layout.permute_dims));
    descriptor.extend(backend.words());
    descriptor.push(TENFERRO_REVISION_TAG);
    if descriptor.len() != length {
        return Err(FftError::PreparationFailed.into());
    }
    Ok(descriptor)
}

/// Runs the shared pre-check of one local stage: test failure hook, then exact
/// folded lengths of both buffers in caller order.
fn check_stage(a: Fold, a_len: usize, b: Fold, b_len: usize) -> Result<(), MpiFftError> {
    #[cfg(test)]
    if consume_stage_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    if a.len()? != a_len || b.len()? != b_len {
        return Err(FftError::PreparationFailed.into());
    }
    Ok(())
}

/// Runs one folded complex stage on the plan's local backend, copying from
/// `source` into `destination` first when given split buffers.
fn run_c2c_stage<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stage: &UnifiedStage<N, M>,
    direction: RunDirection,
    norm: FftNorm,
    buffers: same_type::StageBuffers<'_, Complex<R>>,
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    let data = match buffers {
        same_type::StageBuffers::Split(source, destination) => {
            check_stage(stage.fold, source.len(), stage.fold, destination.len())?;
            if stage.fold.is_empty() {
                return Ok(());
            }
            destination.copy_from_slice(source);
            destination
        }
        same_type::StageBuffers::InPlace(data) => {
            check_stage(stage.fold, data.len(), stage.fold, data.len())?;
            if stage.fold.is_empty() {
                return Ok(());
            }
            data
        }
    };
    let options = stage_options(norm);
    let view = TypedTensorViewMut::from_slice(stage.fold.dims, stage.fold.strides()?, 0, data)
        .map_err(map_backend)?;
    let write = TypedTensorWrite::from_view(view).into_tensor_write();
    exec.with(|executor, engine| match direction {
        RunDirection::Forward => executor.fft_in_place(write, &options, engine),
        RunDirection::Inverse => executor.ifft_in_place(write, &options, engine),
    })
    .map_err(map_backend)
}

/// Runs every complex stage (except an optional real-boundary stage) once on
/// plan-owned zero buffers with the exact shapes, returning the complex scratch
/// buffer (empty when no stage has nonzero length) for caller reuse.
///
/// The backend caches schedules, plans and scratch slabs by operation, dtype,
/// shape and options, never by pointer or stride, so the caller's first
/// execution then allocates nothing in the local stages. Caller data is never
/// touched.
fn warm_complex_stages<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stages: &[UnifiedStage<N, M>],
    boundary: Option<usize>,
    norm: FftNorm,
) -> Result<Vec<Complex<R>>, MpiFftError>
where
    Complex<R>: TensorScalar,
{
    let mut required = 0usize;
    for stage in stages {
        required = required.max(stage.fold.len()?);
    }
    if required == 0 {
        return Ok(Vec::new());
    }
    let mut buffer = initialized_vec(required, zero_complex::<R>())?;
    for direction in [RunDirection::Forward, RunDirection::Inverse] {
        for (index, stage) in stages.iter().enumerate() {
            if boundary != Some(index) {
                let len = stage.fold.len()?;
                run_c2c_stage(
                    exec,
                    stage,
                    direction,
                    norm,
                    same_type::StageBuffers::InPlace(&mut buffer[..len]),
                )?;
            }
        }
    }
    Ok(buffer)
}

impl<const N: usize, const M: usize> UnifiedCore<N, M> {
    fn empty_array<T: Clone>(&self, zero: T) -> Result<ManyPencilArray<T, N, M>, MpiFftError> {
        ManyPencilArray::from_elem(self.pencils()?, 0, self.extra_shape.clone(), zero)
            .map_err(map_array)
    }

    fn transpose_workspace<T: Clone>(&self, zero: T) -> Result<TransposeWorkspace<T>, MpiFftError> {
        Ok(TransposeWorkspace::from_vecs(
            initialized_vec(self.transpose_send_len, zero.clone())?,
            initialized_vec(self.transpose_receive_len, zero)?,
        ))
    }

    /// Runs the forward transition chain after stage 0, writing the final stage
    /// directly into `dst` whenever the final transition is not an overlapped
    /// point-to-point exchange.
    fn run_forward_tail<T: Equivalence + Copy>(
        &self,
        outcome: &mut StageOutcome<N>,
        intermediate: &mut ManyPencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        transpose: &mut TransposeWorkspace<T>,
        run_stage: impl Fn(usize, same_type::StageBuffers<'_, T>) -> Result<(), MpiFftError>,
    ) -> Result<(), MpiFftError> {
        let last = self.stages.len() - 1;
        for (index, step) in self.transitions.iter().enumerate() {
            let next = index + 1;
            let overlapped_p2p =
                outcome.overlap && matches!(step.forward, Transition::PointToPoint(_));
            if next == last && !overlapped_p2p {
                run_transition_into(
                    outcome,
                    &step.forward,
                    intermediate,
                    dst,
                    transpose,
                    Some(index),
                )?;
                outcome.stage(last, || {
                    run_stage(last, same_type::StageBuffers::InPlace(dst.as_mut_slice()))
                });
            } else {
                run_transition_and_stage(
                    outcome,
                    &step.forward,
                    intermediate,
                    transpose,
                    Some(index),
                    next,
                    |source| {
                        let buffers = if next == last {
                            same_type::StageBuffers::Split(source, dst.as_mut_slice())
                        } else {
                            same_type::StageBuffers::InPlace(source)
                        };
                        run_stage(next, buffers)
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Runs a reverse out-of-place pipeline from stage `last` back to `dst`,
    /// writing the final transition directly into `dst` when allowed.
    fn run_reverse_out_of_place<T: Equivalence + Copy>(
        &self,
        outcome: &mut StageOutcome<N>,
        intermediate: &mut ManyPencilArray<T, N, M>,
        dst: &mut PencilArray<T, N, M>,
        transpose: &mut TransposeWorkspace<T>,
        first_stage: impl Fn(&mut [T]) -> Result<(), MpiFftError>,
        rest_stage: impl Fn(usize, &mut [T]) -> Result<(), MpiFftError>,
    ) -> Result<(), MpiFftError> {
        let last = self.stages.len() - 1;
        let has_initial_backward =
            !matches!(self.initial_transition.backward, Transition::Identity);
        if last == 0 && !has_initial_backward {
            outcome.stage(0, || first_stage(dst.as_mut_slice()));
            return Ok(());
        }
        let stage = &self.stages[last];
        outcome.stage(last, || {
            write_stage_and_commit_layout(intermediate, &stage.output, &first_stage)
        });
        let mut wrote_dst = false;
        for index in (0..self.transitions.len()).rev() {
            let step = &self.transitions[index].backward;
            let overlapped_p2p = outcome.overlap && matches!(step, Transition::PointToPoint(_));
            if index == 0 && !has_initial_backward && !overlapped_p2p {
                run_transition_into(outcome, step, intermediate, dst, transpose, Some(index))?;
                outcome.stage(0, || rest_stage(0, dst.as_mut_slice()));
                wrote_dst = true;
            } else {
                run_transition_and_stage(
                    outcome,
                    step,
                    intermediate,
                    transpose,
                    Some(index),
                    index,
                    |data| rest_stage(index, data),
                )?;
            }
        }
        if has_initial_backward {
            run_transition_into(
                outcome,
                &self.initial_transition.backward,
                intermediate,
                dst,
                transpose,
                self.initial_slot(),
            )?;
            wrote_dst = true;
        }
        if !wrote_dst {
            outcome.local(|| copy_out(intermediate, dst.as_mut_slice()));
        }
        Ok(())
    }
}

/// The agreed route of one plan, before its local stages are prepared.
struct RouteParts<const N: usize, const M: usize> {
    /// The stages in construction order. Every `output` is the stage's
    /// complex layout; the `source` of stage 0 is the canonical input.
    route: super::RouteCandidate<N, M>,
    /// Where the initial transition moves the canonical input: the real side
    /// of the boundary for an R2C plan, and stage 0's layout otherwise.
    initial_target: Arc<Pencil<N, M>>,
    /// The real side of the boundary, for a real plan.
    real_pencil: Option<Arc<Pencil<N, M>>>,
}

/// Builds the ordered route of one family.
///
/// A complex plan visits the selected axes in ascending order. An R2C plan
/// localizes the real axis first on the real shape, then builds the same
/// route on the complex shape, whose first layout is the complex side of the
/// boundary: the two routes take the same decisions, because those depend
/// only on the axes, the decomposition and the permutation. A standalone C2R
/// plan visits the transverse axes in descending order on the canonical
/// complex input and the real axis last, and the real side of the boundary
/// keeps that last layout's decomposition and permutation on the real shape.
/// `inverse_into` walks each route in reverse.
fn build_route<const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    topology: &Arc<MpiTopology<M>>,
    global_shape: [usize; N],
    request: &Request<N>,
    permute_dims: bool,
) -> Result<RouteParts<N, M>, MpiFftError> {
    let mask = request.axis_mask();
    let transverse = |real_axis: Option<usize>| {
        (0..N).filter(move |&axis| mask[axis] && Some(axis) != real_axis)
    };
    let Some(RequestedBoundary {
        orientation,
        axis,
        n,
    }) = request.boundary()
    else {
        let axes: Vec<usize> = transverse(None).collect();
        let route = build_route_ordered(Ok(input), topology, global_shape, &axes, permute_dims)?;
        let initial_target = Arc::clone(&route.stages[0].output);
        return Ok(RouteParts {
            route,
            initial_target,
            real_pencil: None,
        });
    };
    match orientation {
        Orientation::R2c => {
            let axes: Vec<usize> = std::iter::once(axis)
                .chain(transverse(Some(axis)))
                .collect();
            let mut complex_shape = global_shape;
            complex_shape[axis] = route_kernel::half_spectrum_len(n);
            let real_route = build_route_ordered(
                Ok(Arc::clone(&input)),
                topology,
                global_shape,
                &axes,
                permute_dims,
            )?;
            let complex_input =
                Pencil::new_default(Arc::clone(topology), complex_shape).map_err(FftError::Pencil);
            let complex_route =
                build_route_ordered(complex_input, topology, complex_shape, &axes, permute_dims)?;
            // Stage 0 reads the real input after the real initial transition;
            // every later stage and transition is the complex route's.
            let mut stages = complex_route.stages.into_vec();
            stages[0].source = input;
            let mut distributed = complex_route.distributed.into_vec();
            distributed[0] = real_route.distributed[0];
            let real_pencil = Arc::clone(&real_route.stages[0].output);
            Ok(RouteParts {
                route: super::RouteCandidate {
                    stages: stages.into_boxed_slice(),
                    distributed: distributed.into_boxed_slice(),
                },
                initial_target: Arc::clone(&real_pencil),
                real_pencil: Some(real_pencil),
            })
        }
        Orientation::C2r => {
            let axes: Vec<usize> = transverse(Some(axis))
                .rev()
                .chain(std::iter::once(axis))
                .collect();
            let route =
                build_route_ordered(Ok(input), topology, global_shape, &axes, permute_dims)?;
            let boundary = &route.stages[route.stages.len() - 1].output;
            let mut real_shape = global_shape;
            real_shape[axis] = n;
            let real_pencil = Pencil::new_permuted(
                Arc::clone(topology),
                real_shape,
                boundary.decomposition().map(SpatialAxis::index),
                boundary.permutation().clone(),
            )
            .map_err(FftError::Pencil)?;
            let initial_target = Arc::clone(&route.stages[0].output);
            Ok(RouteParts {
                route,
                initial_target,
                real_pencil: Some(real_pencil),
            })
        }
    }
}

fn prepare_stages<const N: usize, const M: usize>(
    parts: &RouteParts<N, M>,
    extra_shape: &ExtraShape,
) -> Result<Box<[UnifiedStage<N, M>]>, MpiFftError> {
    #[cfg(test)]
    if consume_prepare_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    let route = &parts.route;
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
        stages.push(UnifiedStage {
            fold: Fold::new(route_stage.output.as_ref(), route_stage.axis, extra_count)?,
            input: Arc::clone(&route_stage.source),
            output: Arc::clone(&route_stage.output),
        });
    }
    Ok(stages.into_boxed_slice())
}

fn build_fft_core<R: FftReal, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    options: &FftnOptions,
    layout: DistributedLayout,
    orientation: Option<Orientation>,
    engine: Result<CpuEngine, MpiFftError>,
    warm: impl Fn(
        &LocalExec,
        &[UnifiedStage<N, M>],
        Option<&RealBoundary<N, M>>,
        FftNorm,
    ) -> Result<(), MpiFftError>,
) -> Result<UnifiedCore<N, M>, MpiFftError> {
    build_core::<R, N, M, _>(
        input,
        extra,
        layout,
        engine,
        |shape| resolve_request(options, shape, orientation),
        |_, _, stages, real, exec| warm(exec, stages, real, options.norm),
    )
    .map(|(core, ())| core)
}

/// Collectively builds the core of one family.
///
/// The header is agreed first, then the resolved options, the full
/// descriptor, the route, and the local preparation under its own operation
/// word, so a rank-local rejection fails on every rank instead of hanging.
fn build_core<R: FftReal, const N: usize, const M: usize, Local>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    layout: DistributedLayout,
    engine: Result<CpuEngine, MpiFftError>,
    resolve: impl FnOnce([usize; N]) -> Result<Request<N>, MpiFftError>,
    prepare: impl FnOnce(
        &Request<N>,
        &RouteParts<N, M>,
        &[UnifiedStage<N, M>],
        Option<&RealBoundary<N, M>>,
        &LocalExec,
    ) -> Result<Local, MpiFftError>,
) -> Result<(UnifiedCore<N, M>, Local), MpiFftError> {
    let topology = Arc::clone(input.topology());
    let global_shape = *input.global_shape();
    let communicator = topology.communicator();

    let expected_len = descriptor_len::<N, M>(&extra);
    agree_plan_header::<N, M>(communicator, OPERATION_PLAN, expected_len)?;

    // The caller's options and engine are validated before the descriptor can
    // be built, so a rank-local rejection is agreed here: the rejecting rank
    // keeps its own error, including a provider load failure, and the peers
    // return the shared precondition failure instead of entering a different
    // collective.
    let resolved = (|| {
        let request = resolve(global_shape)?;
        let engine = engine?;
        let backend = classify_engine(&engine)?;
        Ok::<_, MpiFftError>((request, engine, backend))
    })();
    let (request, engine, backend) = agree_result(communicator, resolved)?;

    let descriptor = expected_len.and_then(|_| {
        build_descriptor::<N, M>(
            &topology,
            global_shape,
            &extra,
            &request,
            layout,
            size_of::<R>(),
            backend,
        )
        .ok()
    });
    let descriptor = collective_descriptor(communicator, descriptor, expected_len)?;

    let parts = agree_result(
        communicator,
        build_route(
            input,
            &topology,
            global_shape,
            &request,
            layout.permute_dims,
        ),
    )?;

    // Phase two: a distinct operation word marks the local preparation
    // agreement, so a mixed-API collective cannot be mistaken for it.
    agree_plan_header::<N, M>(communicator, OPERATION_PREPARE, expected_len)?;
    let prepared = (|| {
        let stages = prepare_stages(&parts, &extra)?;
        let real = match &request {
            Request::Fft {
                mask,
                norm,
                boundary: Some(boundary),
            } => Some(real::prepare_boundary::<R, N, M>(
                &parts,
                *mask,
                *boundary,
                &stages,
                extra.element_count(),
                *norm,
            )?),
            _ => None,
        };
        let exec = LocalExec::adopt(engine);
        let local = prepare(&request, &parts, &stages, real.as_ref(), &exec)?;
        Ok::<_, MpiFftError>((stages, real, exec, local))
    })();
    let (stages, mut real, exec, local) = agree_result(communicator, prepared)?;

    // The initial transition of an R2C plan moves real data, so its buffers
    // are the real staging buffers instead of the complex transpose buffers.
    let route = &parts.route;
    let real_initial = request
        .boundary()
        .is_some_and(|b| b.orientation == Orientation::R2c);
    let first = [
        Arc::clone(&route.stages[0].source),
        Arc::clone(&parts.initial_target),
    ];
    let initial_layouts = agree_result(communicator, pencil_column(first.iter()))?;
    let (mut initial_transitions, initial_send, initial_receive, real_send, real_receive) =
        build_transitions::<N, M>(
            communicator,
            &initial_layouts,
            &[route.distributed[0]],
            &extra,
            layout.transpose_method,
            usize::from(real_initial),
        )?;
    let initial_transition = initial_transitions
        .pop()
        .ok_or(FftError::PreparationFailed)?;
    if let Some(real) = real.as_mut() {
        real.transpose_send_len = real_send;
        real.transpose_receive_len = real_receive;
    }

    let transition_layouts = agree_result(
        communicator,
        pencil_column(route.stages.iter().map(|stage| &stage.output)),
    )?;
    let (transitions, transpose_send_len, transpose_receive_len, _, _) = build_transitions::<N, M>(
        communicator,
        &transition_layouts,
        &route.distributed[1..],
        &extra,
        layout.transpose_method,
        0,
    )?;

    Ok((
        UnifiedCore {
            stages,
            initial_transition,
            transitions: transitions.into_boxed_slice(),
            real,
            extra_shape: extra,
            exec,
            fft_norm: match request {
                Request::Fft { norm, .. } => Some(norm),
                Request::RealSame { .. } => None,
            },
            layout,
            descriptor: descriptor.into_boxed_slice(),
            transpose_send_len: transpose_send_len.max(initial_send),
            transpose_receive_len: transpose_receive_len.max(initial_receive),
        },
        local,
    ))
}

impl<R: FftReal, const N: usize, const M: usize> MpiFftPlan<Complex<R>, Complex<R>, N, M>
where
    Complex<R>: Equivalence + TensorScalar,
{
    /// Collectively builds a plan from the backend's n-axis options.
    ///
    /// The local stages run on a serial CPU engine this plan owns.
    /// [`MpiFftPlan::fftn_with_engine`] builds the same plan on an engine the
    /// caller supplies, including one with an FFTW provider installed.
    ///
    /// [`FftnOptions::axes`] indexes the logical spatial axes `0..N`, where a
    /// negative value counts from `N` and an empty list means every spatial
    /// axis, as in the backend's NumPy default; extra axes are never
    /// transformed. A repeated or out-of-range axis returns
    /// [`MpiFftError::DuplicateAxes`] or [`MpiFftError::InvalidAxes`], and
    /// [`FftnOptions::shape`] must be `None` because no padding or cropping is
    /// supported. Every rejection is agreed, so it fails on all ranks after the
    /// header agreement and before any stage preparation.
    ///
    /// [`FftnOptions::norm`] selects the normalization applied to every stage
    /// axis, so the total is the product of the per-axis factors:
    /// [`FftNorm::Backward`] (the default) leaves the forward transform
    /// unnormalized and divides the inverse, [`FftNorm::Forward`] divides the
    /// forward transform and leaves the inverse unnormalized, and
    /// [`FftNorm::Ortho`] applies the reciprocal square root to both.
    ///
    /// The axes, the norm and the layout are part of the agreed descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Unsupported`] for a padded or cropped transform,
    /// [`MpiFftError::InvalidAxes`] or [`MpiFftError::DuplicateAxes`] for a
    /// rejected axis list, and the shared [`FftError`] variants for a
    /// descriptor mismatch, a rejected route or a failed local preparation.
    /// This call is collective: every rejection is agreed and returned on every
    /// rank.
    pub fn fftn(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &FftnOptions,
        layout: DistributedLayout,
    ) -> Result<Self, MpiFftError> {
        Self::fftn_with_engine(input, extra, options, layout, Ok(CpuEngine::serial()))
    }

    /// Collectively builds a complex plan on the caller's own CPU engine.
    ///
    /// The contract is [`MpiFftPlan::fftn`]'s, with the local stages' engine
    /// chosen by the caller. Pass an engine with tenferro's FFTW provider
    /// installed to run the stages on FFTW, or a plain
    /// [`CpuEngine::serial`] for the backend's own kernels. The usual shape of
    /// the call is
    /// `Fftw::load(planning, threads).map(|fftw| { let mut engine =
    /// CpuEngine::serial(); fftw.install(&mut engine); engine })
    /// .map_err(MpiFftError::from)`, and `Ok(engine)` for an engine that is
    /// already set up. The argument is a `Result` so that a rank whose provider
    /// fails to load cannot carry on as a CPU plan while its peers run FFTW.
    ///
    /// The plan takes the engine over: it becomes the plan's private local
    /// engine, its buffer retention is raised to the plan's unlimited setting
    /// so a warmed stage stays allocation free, and it is dropped with the
    /// plan. No other plan or caller may use it afterwards.
    ///
    /// The engine must be serial, so [`CpuEngine::num_threads`] must be 1: the
    /// route is rank-local, and the parallel width of a native backend comes
    /// from the provider's own thread count, not from the engine's pool. The
    /// provider kind, its planning mode and its thread count are part of the
    /// agreed descriptor, so ranks that pass differently configured engines
    /// reject each other with [`FftError::CollectiveDescriptorMismatch`]
    /// instead of running two backends in one collective.
    ///
    /// # Errors
    ///
    /// Returns the variants of [`MpiFftPlan::fftn`], the [`MpiFftError`]
    /// variant that carries this rank's provider load failure (available with
    /// the `fftw` feature), and [`MpiFftError::Unsupported`] for a non-serial
    /// engine or an FFT provider this build cannot identify. A rejected engine
    /// is agreed like a rejected option: the rejecting rank keeps its own error
    /// and the peers return [`FftError::CollectivePreconditionFailed`]. This
    /// call is collective.
    pub fn fftn_with_engine(
        input: Arc<Pencil<N, M>>,
        extra: ExtraShape,
        options: &FftnOptions,
        layout: DistributedLayout,
        engine: Result<CpuEngine, MpiFftError>,
    ) -> Result<Self, MpiFftError> {
        build_fft_core::<R, N, M>(
            input,
            extra,
            options,
            layout,
            None,
            engine,
            |exec, stages, _, norm| {
                warm_complex_stages::<R, N, M>(exec, stages, None, norm).map(|_| ())
            },
        )
        .map(|core| Self::from_core(core).with_stage(same_type::c2c::<R, N, M>))
    }
}

impl<Tin, Tout, const N: usize, const M: usize> MpiFftPlan<Tin, Tout, N, M> {
    fn from_core(core: UnifiedCore<N, M>) -> Self {
        // The route holds MPI communicator handles, which are neither `Send`
        // nor `Sync`, just like `pencil_array::Pencil`.
        #[allow(clippy::arc_with_non_send_sync)]
        let core = Arc::new(core);
        Self {
            core,
            values: PhantomData,
            same_type: None,
        }
    }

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
}

/// The out-of-place preflight shared by every family: the workspace belongs to
/// the plan, the endpoints have the plan's layouts and extra shape, and the
/// complex intermediate and transpose buffers fit the route.
fn preflight_out_of_place<A, B, T, S, const N: usize, const M: usize>(
    core: &Arc<UnifiedCore<N, M>>,
    direction: RunDirection,
    src: &PencilArray<A, N, M>,
    dst: &PencilArray<B, N, M>,
    ws: &MpiFftWorkspace<T, N, M, S>,
) -> Result<(), MpiFftError> {
    if !Arc::ptr_eq(&ws.core, core) {
        return Err(FftError::WorkspaceMismatch.into());
    }
    let (expected_source, expected_destination) = match direction {
        RunDirection::Forward => (core.input_pencil(), core.output_pencil()),
        RunDirection::Inverse => (core.output_pencil(), core.input_pencil()),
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
    // An in-place workspace has no intermediate, so it cannot run out of
    // place.
    let Some(intermediate) = ws.intermediate.as_ref() else {
        return Err(FftError::WorkspaceMismatch.into());
    };
    if intermediate.extra_shape() != &core.extra_shape {
        return Err(FftError::WorkspaceMismatch.into());
    }
    validate_transpose_lengths(
        &ws.transpose,
        core.transpose_send_len,
        core.transpose_receive_len,
    )?;
    let active = intermediate.active_pencil().map_err(map_array)?;
    if !core.stages.iter().any(|stage| {
        active.same_layout(stage.input.as_ref()) || active.same_layout(stage.output.as_ref())
    }) {
        return Err(FftError::WorkspaceMismatch.into());
    }
    Ok(())
}

fn validate_transpose_lengths<T>(
    transpose: &TransposeWorkspace<T>,
    send_len: usize,
    receive_len: usize,
) -> Result<(), MpiFftError> {
    for (actual, required, kind) in [
        (transpose.send_len(), send_len, "transpose send"),
        (transpose.receive_len(), receive_len, "transpose receive"),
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

/// Copies `source` into `intermediate` and makes `layout` its active layout.
fn copy_into<T: Copy, const N: usize, const M: usize>(
    intermediate: &mut ManyPencilArray<T, N, M>,
    layout: &Pencil<N, M>,
    source: &[T],
) -> Result<(), MpiFftError> {
    intermediate
        .overwrite_with(layout, |mut target| {
            if target.as_mut_slice().len() != source.len() {
                return Err(FftError::PreparationFailed);
            }
            target.as_mut_slice().copy_from_slice(source);
            Ok::<_, FftError>(())
        })
        .map_err(|error| match error {
            OverwriteError::Array(error) => map_array(error),
            OverwriteError::Writer(error) => MpiFftError::Fft(error),
        })
}

/// Commits the output layout even on stage error so every rank can enter the
/// next transition. Returns the local stage error for collective agreement.
fn write_stage_and_commit_layout<T, const N: usize, const M: usize>(
    intermediate: &mut ManyPencilArray<T, N, M>,
    layout: &Pencil<N, M>,
    stage: impl FnOnce(&mut [T]) -> Result<(), MpiFftError>,
) -> Result<(), MpiFftError> {
    let mut staged = Ok(());
    let committed = intermediate
        .overwrite_with(layout, |mut target| {
            staged = stage(target.as_mut_slice());
            Ok::<(), std::convert::Infallible>(())
        })
        .map_err(|error| match error {
            OverwriteError::Array(error) => map_array(error),
            OverwriteError::Writer(never) => match never {},
        });
    committed.and(staged)
}

/// Copies the active layout of `intermediate` into `destination`.
fn copy_out<T: Copy, const N: usize, const M: usize>(
    intermediate: &ManyPencilArray<T, N, M>,
    destination: &mut [T],
) -> Result<(), MpiFftError> {
    let active = intermediate.active_view().map_err(map_array)?;
    if active.as_slice().len() != destination.len() {
        return Err(FftError::PreparationFailed.into());
    }
    destination.copy_from_slice(active.as_slice());
    Ok(())
}

/// Agrees the plan descriptor, validates run options, and agrees local preflight.
fn begin_run<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    core: &UnifiedCore<N, M>,
    direction: RunDirection,
    in_place: bool,
    run: MpiFftRunOptions,
    preflight: impl FnOnce() -> Result<(), MpiFftError>,
) -> Result<(), MpiFftError> {
    agree_execution_descriptor_and_preflight::<MpiFftError, N, M>(
        communicator,
        run.operation_word(direction.operation(in_place)),
        &core.descriptor,
        || run.validate(in_place, core.layout.transpose_method),
        preflight,
    )
}

/// Collects the first local stage failure while every collective step still runs.
///
/// A local stage failure leaves this rank's payload unusable, but its peers are
/// already at the next transition. The run records the first error, skips its
/// remaining local stages, keeps executing every transition in the same layout
/// progression as its peers, and the caller makes one agreement before it
/// returns: the failing rank reports its own error and the peers report
/// [`FftError::CollectivePreconditionFailed`]. A transition error is agreed by
/// the transport itself, so every rank returns an error at once, though the
/// variant can differ between ranks. It takes priority over a saved stage
/// failure: the closing agreement runs only when every transition succeeded.
#[derive(Default)]
struct StageOutcome<const N: usize> {
    first_error: Option<MpiFftError>,
    /// Whether the run asked to overlap each transition with the local stage
    /// that follows it.
    overlap: bool,
    /// The start of the call and its per-slot timing, when `timing` was asked
    /// for. `None` reads no clock at all.
    timing: Option<(Instant, TransformTiming<N>)>,
}

impl<const N: usize> StageOutcome<N> {
    fn new(run: MpiFftRunOptions) -> Self {
        Self {
            first_error: None,
            overlap: run.overlap,
            timing: run
                .timing
                .then(|| (Instant::now(), TransformTiming::default())),
        }
    }

    /// Runs a local step unless an earlier step already failed.
    fn local(&mut self, step: impl FnOnce() -> Result<(), MpiFftError>) {
        if self.first_error.is_none() {
            self.record(step());
        }
    }

    /// Runs one local FFT stage into slot `index` unless an earlier step failed.
    fn stage(&mut self, index: usize, step: impl FnOnce() -> Result<(), MpiFftError>) {
        let started = self.timing.as_ref().map(|_| Instant::now());
        self.local(step);
        if let (Some(started), Some(timing)) = (started, self.timing()) {
            let stage = &mut timing.stages[index];
            stage.fft = started.elapsed();
            stage.fft_calls += 1;
            stage.total = stage.fft + stage.transpose;
        }
    }

    fn record(&mut self, result: Result<(), MpiFftError>) {
        if self.first_error.is_none() {
            self.first_error = result.err();
        }
    }

    fn timing(&mut self) -> Option<&mut TransformTiming<N>> {
        self.timing.as_mut().map(|(_, timing)| timing)
    }

    /// The duration slot `index` measured for its local stage, when timed.
    fn recorded_stage(&self, index: usize) -> Option<Duration> {
        self.timing
            .as_ref()
            .map(|(_, timing)| timing.stages[index].fft)
    }

    /// Agrees the run's outcome with the peers and returns the local error.
    ///
    /// The timing collection survives, so the checks that agree the run before
    /// it continues, like the complex-to-real spectrum check, do not drop it.
    fn agree(
        &mut self,
        communicator: &mpi::topology::CartesianCommunicator,
    ) -> Result<(), MpiFftError> {
        let local = match self.first_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        };
        agree_result(communicator, local)
    }

    /// The report of a successful run. The active slots are the route stages.
    fn report(mut self, stage_count: usize) -> MpiFftRunReport<N> {
        MpiFftRunReport {
            timing: self.timing.take().map(|(started, mut timing)| {
                timing.stages.set_active_len(stage_count);
                timing.total = started.elapsed();
                timing
            }),
        }
    }
}

/// Runs one route transition, recording it in `slot` when it has one.
fn run_transition<T: Equivalence + Copy + Clone, const N: usize, const M: usize>(
    outcome: &mut StageOutcome<N>,
    transition: &Transition<N, M>,
    intermediate: &mut ManyPencilArray<T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
    slot: Option<usize>,
) -> Result<(), MpiFftError> {
    let report = slot.and(outcome.timing());
    execute_transition_timed(
        transition,
        TransitionTarget::InPlace(intermediate),
        workspace,
        report,
        slot.unwrap_or(0),
    )
    .map_err(MpiFftError::from)
}

/// Runs one route transition directly from `intermediate` into `dst`, avoiding
/// an extra full-volume copy into or out of `intermediate` and enabling direct
/// self-region transfer on out-of-place endpoints.
fn run_transition_into<T: Equivalence + Copy + Clone, const N: usize, const M: usize>(
    outcome: &mut StageOutcome<N>,
    transition: &Transition<N, M>,
    intermediate: &ManyPencilArray<T, N, M>,
    dst: &mut PencilArray<T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
    slot: Option<usize>,
) -> Result<(), MpiFftError> {
    let source = intermediate.active_view().map_err(map_array)?;
    let report = slot.and(outcome.timing());
    execute_transition_timed(
        transition,
        TransitionTarget::Views(source, dst.view_mut()),
        workspace,
        report,
        slot.unwrap_or(0),
    )
    .map_err(MpiFftError::from)
}

/// Maps a transport failure of an overlapped transition.
///
/// The callback reports no local error of its own: a local stage failure is
/// recorded in the run and the callback still succeeds, so `Callback` is
/// uninhabited and `PeerCallbackFailed` cannot be agreed.
fn map_overlap(overlap: OverlapError<Infallible>) -> MpiFftError {
    match overlap {
        OverlapError::Transpose(error) => MpiFftError::Fft(FftError::Transpose(error)),
        OverlapError::Callback(never) => match never {},
        OverlapError::PeerPanicked => MpiFftError::PeerPanicked,
        OverlapError::PeerCallbackFailed | OverlapError::CollectivePreconditionFailed => {
            FftError::CollectivePreconditionFailed.into()
        }
    }
}

/// Runs one route transition and the local stage that follows it.
///
/// With [`MpiFftRunOptions::overlap`] and a point-to-point transition, `stage`
/// runs inside the transport's post-receive callback: after the payload is
/// unpacked into the destination layout and before the sends are waited for.
/// The callback always succeeds, so the intermediate commits the destination
/// layout on every rank even when the stage failed locally, and the run's
/// closing agreement still carries that rank's own error.
fn run_transition_and_stage<T, const N: usize, const M: usize>(
    outcome: &mut StageOutcome<N>,
    transition: &Transition<N, M>,
    intermediate: &mut ManyPencilArray<T, N, M>,
    workspace: &mut TransposeWorkspace<T>,
    transition_slot: Option<usize>,
    stage_slot: usize,
    stage: impl FnOnce(&mut [T]) -> Result<(), MpiFftError>,
) -> Result<(), MpiFftError>
where
    T: Equivalence + Copy + Clone,
{
    let overlapped = match (outcome.overlap, transition) {
        (true, Transition::PointToPoint(plan)) => Some(plan),
        _ => None,
    };
    let Some(plan) = overlapped else {
        run_transition(
            outcome,
            transition,
            intermediate,
            workspace,
            transition_slot,
        )?;
        outcome.stage(stage_slot, || {
            let mut active = intermediate.active_view_mut().map_err(map_array)?;
            stage(active.as_mut_slice())
        });
        return Ok(());
    };
    // The clock of an overlapped transition covers the whole transport call,
    // stage included, so it is read only when that slot is reported.
    let started = transition_slot
        .filter(|_| outcome.timing.is_some())
        .map(|_| Instant::now());
    plan.execute_in_place_with_callback(intermediate, workspace, |data: &mut [T]| {
        #[cfg(test)]
        if consume_overlap_panic() {
            panic!("injected overlap callback panic");
        }
        outcome.stage(stage_slot, || stage(data));
        Ok::<(), Infallible>(())
    })
    .map_err(map_overlap)?;
    if let (Some(started), Some(slot)) = (started, transition_slot) {
        let wall = started.elapsed();
        // Subtract the stage's own measurement so the two slots' work stays
        // disjoint. A stage skipped after an earlier error measured almost
        // nothing, so the whole wall time stays with the transition.
        let exclusive = wall.saturating_sub(outcome.recorded_stage(stage_slot).unwrap_or_default());
        if let Some(timing) = outcome.timing() {
            let entry = &mut timing.stages[slot];
            entry.transpose += exclusive;
            entry.transition_calls += 1;
            entry.total = entry.fft + entry.transpose;
        }
    }
    Ok(())
}

#[cfg(test)]
macro_rules! failure_hook {
    ($(#[$doc:meta])* $flag:ident, $inject:ident, $consume:ident) => {
        thread_local! {
            static $flag: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        $(#[$doc])*
        pub(crate) fn $inject() {
            $flag.with(|slot| slot.set(true));
        }

        fn $consume() -> bool {
            $flag.with(|slot| slot.replace(false))
        }
    };
}

#[cfg(test)]
failure_hook!(
    /// Makes the next local stage preparation fail on this rank.
    PREPARE_FAILURE,
    inject_prepare_failure,
    consume_prepare_failure
);

#[cfg(test)]
failure_hook!(
    /// Makes the next local stage fail on this rank, out of place or in place, in
    /// either direction. The hook sits in `check_stage`, so it reaches every
    /// local stage including the out-of-place inverse and real boundary stages.
    STAGE_FAILURE,
    inject_stage_failure,
    consume_stage_failure
);

#[cfg(test)]
failure_hook!(
    /// Makes the next local stage that runs inside an overlapped transition panic
    /// on this rank. A stage outside an overlap callback is untouched, so a run
    /// that never reaches the callback does not panic here.
    OVERLAP_PANIC,
    inject_overlap_panic,
    consume_overlap_panic
);

pub(super) mod collections;
mod r2r_stage;
mod real;
mod real_same;
mod same_type;
mod spectrum;

#[cfg(test)]
#[path = "unified/tests.rs"]
mod tests;
