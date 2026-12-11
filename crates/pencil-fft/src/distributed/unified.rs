//! The unified distributed plan: one plan type, one collective constructor per
//! transform family and one per-axis transform specification.
//!
//! Complex-to-complex, real-to-complex and standalone complex-to-real
//! transforms are implemented on a serial CPU engine the plan owns, which is
//! the caller's own engine when a `*_with_engine` constructor supplies one;
//! the real families live in the private `real` module. Every family reuses
//! the legacy route, the checked transitions and the
//! agreement helpers unchanged, so the transport, the failure contract and the
//! collective behaviour are the ones the legacy plans already have. Every
//! local stage calls `tenferro-fft` on a compact column-major rank-3 fold of
//! the local buffer; the fold is built from the pencil permutation, so building
//! it allocates nothing and it stays inline when the logical rank exceeds the
//! backend metadata rank.
//!
//! The plan takes the backend's n-axis options at construction. Their `axes`
//! index the logical spatial axes (`0..N`, negative from `N`, empty for all of
//! them) and their `norm` selects the normalization of every stage, so the
//! product of the per-stage factors is the total: `Backward` leaves the forward
//! transform unnormalized and divides the inverse by the transform lengths,
//! `Forward` divides the forward transform and leaves the inverse unnormalized,
//! and `Ortho` applies the reciprocal square root to both.
//! [`pencil_fft::FftNorm`](crate::FftNorm) and
//! [`pencil_fft::FftnOptions`](crate::FftnOptions) are re-exported, so a caller
//! needs no direct backend dependency.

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
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions};
#[cfg(feature = "fftw")]
use tenferro_fft::{Fftw, FftwPlanning};
use tenferro_tensor::{
    Dest, ErrorKind, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite,
};
use thiserror::Error;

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
// 141 stays unused so no word is recycled after the forward/inverse-only surface.
const OPERATION_INVERSE: u64 = 142;
const OPERATION_FORWARD_IN_PLACE: u64 = 143;
// 144 stays unused for the same reason.
const OPERATION_INVERSE_IN_PLACE: u64 = 145;

// Descriptor words for the value kinds and the backend. A complex value keeps
// the input length; a real value does not.
const VALUE_COMPLEX: u64 = 1;
const VALUE_REAL: u64 = 2;
// The local backend words: the provider kind, then the FFTW planning mode and
// thread count, which are zero on the CPU backend.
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
const TENFERRO_REVISION_TAG: u64 = 0x71a5_317c_bf79_b8ce;

// Every public item of the distributed API is defined in this file.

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

    /// [`FftnOptions::shape`] does not give the output lengths of a standalone
    /// complex-to-real plan: it is missing, it does not hold one length per
    /// selected axis, or the real length is zero.
    #[error("FftnOptions::shape must give one positive output length per selected axis")]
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
    #[error(transparent)]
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

/// The backend half of the agreed descriptor: the provider kind and, for FFTW,
/// the planning mode and the thread count the provider requests.
///
/// The words are fixed length, so ranks that pass engines with different
/// providers or different FFTW settings reject each other in the descriptor
/// agreement instead of running two backends inside one collective.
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

/// Classifies the caller's engine, rejecting the ones the plan cannot drive.
///
/// The route is rank-local, so a pooled engine is refused. A provider this
/// build cannot identify is refused too: the backend would ignore it and
/// silently run its own kernels, which is the fallback a rank that asked for
/// FFTW must not get.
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

/// Describes the FFTW provider installed on `engine`, if this build has one.
///
/// Without the `fftw` feature the plan has no FFTW backend at all, so an
/// installed provider is left to the presence check in [`classify_engine`].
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
    fn operation(self, in_place: bool) -> u64 {
        match (self, in_place) {
            (Self::Forward, false) => OPERATION_FORWARD,
            (Self::Inverse, false) => OPERATION_INVERSE,
            (Self::Forward, true) => OPERATION_FORWARD_IN_PLACE,
            (Self::Inverse, true) => OPERATION_INVERSE_IN_PLACE,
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
    /// Adopts the caller's engine as the plan's private local backend.
    ///
    /// The backend drops a released buffer above its retention cap and
    /// allocates it again on the next call, and its 100 MiB default is below
    /// what a large local stage asks for, so the cap starts at the unlimited
    /// value. The engine is private and serial and only ever sees this plan's
    /// shapes, so what it retains is bounded by the plan instead.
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
    initial_transition: C2cStageTransition<N, M>,
    transitions: Box<[C2cStageTransition<N, M>]>,
    real: Option<RealBoundary<N, M>>,
    extra_shape: ExtraShape,
    norm: FftNorm,
    layout: DistributedLayout,
    descriptor: Box<[u64]>,
    transpose_send_len: usize,
    transpose_receive_len: usize,
    exec: LocalExec,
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
/// The plan owns the route, the checked transitions, one serial CPU engine
/// (the caller's own, when it supplied one) and one local executor. Like the
/// legacy plans it holds MPI communicator handles,
/// so it is neither `Send` nor `Sync`; execution mutates only the caller's
/// workspace, destination or carrier.
///
/// Three families are implemented: [`MpiFftPlan::fftn`] builds the complex
/// plan `Tin = Tout = Complex<R>`, which also runs in place,
/// [`MpiFftPlan::rfftn`] the real-to-complex plan `Tin = R, Tout = Complex<R>`,
/// and [`MpiFftPlan::irfftn`] the standalone complex-to-real plan
/// `Tin = Complex<R>, Tout = R`. The real plans run out of place only.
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
/// `T` is the complex element type of the route. A real plan's workspace also
/// names its real element type `R`, so an R2C or standalone C2R plan returns
/// `MpiFftWorkspace<Complex<R>, N, M, R>`; for a complex plan `R` defaults to
/// `T`.
pub struct MpiFftWorkspace<T, const N: usize, const M: usize, R = T> {
    core: Arc<UnifiedCore<N, M>>,
    /// Present exactly when the workspace can run out of place.
    intermediate: Option<ManyPencilArray<T, N, M>>,
    transpose: TransposeWorkspace<T>,
    /// Present exactly when an R2C plan moves its real data before the
    /// boundary stage.
    staging: Option<RealStaging<R, N, M>>,
    /// The `InvalidSpectrum` statistics buffers of a real plan.
    spectrum: Option<super::EndpointStatistics>,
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

/// What one constructor's options resolve to before any route is built.
struct Request<const N: usize> {
    /// The selected logical axes.
    mask: [bool; N],
    /// The real axis and its real length `n`, for a real plan.
    real: Option<(usize, usize)>,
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
        return Ok(Request { mask, real: None });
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
                || n / 2 + 1 != global_shape[axis]
            {
                return Err(padded());
            }
            n
        }
    };
    Ok(Request {
        mask,
        real: Some((axis, n)),
    })
}

/// Resolves the caller's axes against the `N` logical spatial axes.
///
/// A negative index counts from `N`, an empty list selects every spatial axis
/// in ascending order, and extra axes are never selected because an index of
/// `N` or beyond is rejected. The result keeps the listed order.
fn resolve_axes<const N: usize>(axes: &[isize]) -> Result<Vec<usize>, MpiFftError> {
    if axes.is_empty() {
        return Ok((0..N).collect());
    }
    let mut mask = [false; N];
    let mut listed = Vec::with_capacity(axes.len());
    for &axis in axes {
        let resolved = if axis < 0 {
            isize::try_from(N)
                .ok()
                .and_then(|rank| rank.checked_add(axis))
                .filter(|&resolved| resolved >= 0)
                .and_then(|resolved| usize::try_from(resolved).ok())
        } else {
            usize::try_from(axis).ok()
        };
        let Some(resolved) = resolved.filter(|&resolved| resolved < N) else {
            return Err(MpiFftError::InvalidAxes { axis });
        };
        if std::mem::replace(&mut mask[resolved], true) {
            return Err(MpiFftError::DuplicateAxes { axis: resolved });
        }
        listed.push(resolved);
    }
    Ok(listed)
}

/// The agreed descriptor length: shape, grid, extra shape and scalar width,
/// then the resolved axis mask, value kinds, real axis and length, norm,
/// layout, and the three backend words with the backend revision.
fn descriptor_len<const N: usize, const M: usize>(extra_shape: &ExtraShape) -> Option<usize> {
    N.checked_add(M)?
        .checked_add(1 + extra_shape.dimensions().len())?
        .checked_add(N + 12)
}

/// Builds the agreed descriptor: shape, grid, extra shape, scalar width, the
/// resolved axis mask, value kinds, real axis and real length, norm, layout,
/// and the backend kind, its planning mode, its thread count and the backend
/// revision.
///
/// The real length tells apart the two real lengths of one half-spectrum
/// extent, and a complex plan writes zero for both real words.
fn build_descriptor<const N: usize, const M: usize>(
    topology: &MpiTopology<M>,
    global_shape: [usize; N],
    extra_shape: &ExtraShape,
    request: &Request<N>,
    orientation: Option<Orientation>,
    norm: FftNorm,
    layout: DistributedLayout,
    scalar_width: usize,
    backend: BackendSpec,
) -> Result<Vec<u64>, MpiFftError> {
    let length = descriptor_len::<N, M>(extra_shape).ok_or(FftError::PreparationFailed)?;
    // A rank-local allocation failure here would return before the next
    // agreement and leave the peers inside it, so this allocates normally:
    // resource failures are not converted into rank-local errors.
    let mut descriptor = Vec::with_capacity(length);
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
    descriptor.extend(request.mask.iter().map(|&selected| u64::from(selected)));
    let values = match orientation {
        None => [VALUE_COMPLEX, VALUE_COMPLEX],
        Some(Orientation::R2c) => [VALUE_REAL, VALUE_COMPLEX],
        Some(Orientation::C2r) => [VALUE_COMPLEX, VALUE_REAL],
    };
    descriptor.extend(values);
    let (real_axis, real_len) = request.real.unwrap_or((0, 0));
    for word in [real_axis, real_len] {
        descriptor.push(u64::try_from(word).map_err(|_| FftError::PreparationFailed)?);
    }
    descriptor.push(norm_word(norm));
    descriptor.push(layout.transpose_method.descriptor_word());
    descriptor.push(u64::from(layout.permute_dims));
    descriptor.extend(backend.words());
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
    norm: FftNorm,
    source: &[Complex<R>],
    destination: &mut [Complex<R>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    #[cfg(test)]
    if consume_stage_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    let len = stage.fold.len()?;
    if len != source.len() || len != destination.len() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.is_empty() {
        return Ok(());
    }
    let options = stage_options(norm);
    let view = TypedTensorView::from_slice(stage.fold.dims, stage.fold.strides()?, 0, source)
        .map_err(map_backend)?;
    let target =
        TypedTensorViewMut::from_slice(stage.fold.dims, stage.fold.strides()?, 0, destination)
            .map_err(map_backend)?;
    let write = Dest::overwrite(TypedTensorWrite::from_view(target).into_tensor_write());
    exec.with(|executor, engine| match direction {
        RunDirection::Forward => executor.fft_into(&view, &options, engine, write),
        RunDirection::Inverse => executor.ifft_into(&view, &options, engine, write),
    })
    .map_err(map_backend)
}

/// Runs one folded stage in place on the plan's local backend.
fn stage_in_place<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stage: &UnifiedStage<N, M>,
    direction: RunDirection,
    norm: FftNorm,
    data: &mut [Complex<R>],
) -> Result<(), MpiFftError>
where
    Complex<R>: TensorScalar,
{
    #[cfg(test)]
    if consume_stage_failure() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.len()? != data.len() {
        return Err(FftError::PreparationFailed.into());
    }
    if stage.fold.is_empty() {
        return Ok(());
    }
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

/// Runs every stage once on plan-owned zero buffers with the exact shapes.
///
/// The backend caches schedules, plans and scratch slabs by operation, dtype,
/// shape and options, never by pointer or stride, so the caller's first
/// execution then allocates nothing in the local stages. Caller data is never
/// touched.
fn warm_stages<R: FftReal, const N: usize, const M: usize>(
    exec: &LocalExec,
    stages: &[UnifiedStage<N, M>],
    norm: FftNorm,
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
    for direction in [RunDirection::Forward, RunDirection::Inverse] {
        for stage in stages {
            let len = stage.fold.len()?;
            stage_in_place(exec, stage, direction, norm, &mut buffer[..len])?;
        }
    }
    // The last stage is the only `_into` call: forward writes the destination
    // from the intermediate, and inverse writes the intermediate from the
    // source. Both use this stage's fold and options.
    if let Some(stage) = stages.last() {
        let len = stage.fold.len()?;
        for direction in [RunDirection::Forward, RunDirection::Inverse] {
            stage_into(
                exec,
                stage,
                direction,
                norm,
                &buffer[..len],
                &mut destination[..len],
            )?;
        }
    }
    Ok(())
}

/// The local preparation step that warms the stages on plan-owned buffers.
type Warm<'a, const N: usize, const M: usize> = &'a dyn Fn(
    &LocalExec,
    &[UnifiedStage<N, M>],
    Option<&RealBoundary<N, M>>,
    FftNorm,
) -> Result<(), MpiFftError>;

/// The agreed route of one plan, before its local stages are prepared.
struct RouteParts<const N: usize, const M: usize> {
    /// The stages in construction order. Every `output` is the stage's
    /// complex layout; the `source` of stage 0 is the canonical input.
    route: super::C2cRouteCandidate<N, M>,
    /// Where the initial transition moves the canonical input: the real side
    /// of the boundary for an R2C plan, and stage 0's layout otherwise.
    initial_target: Arc<Pencil<N, M>>,
    /// The real side of the boundary, for a real plan.
    real_pencil: Option<Arc<Pencil<N, M>>>,
}

/// Builds the route of one family with the legacy ordered route builder.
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
    orientation: Option<Orientation>,
    permute_dims: bool,
) -> Result<RouteParts<N, M>, MpiFftError> {
    let transverse = |real_axis: Option<usize>| {
        (0..N).filter(move |&axis| request.mask[axis] && Some(axis) != real_axis)
    };
    let (orientation, (axis, n)) = match (orientation, request.real) {
        (None, _) => {
            let axes: Vec<usize> = transverse(None).collect();
            let route =
                build_c2c_route_ordered(Ok(input), topology, global_shape, &axes, permute_dims)?;
            let initial_target = Arc::clone(&route.stages[0].output);
            return Ok(RouteParts {
                route,
                initial_target,
                real_pencil: None,
            });
        }
        (Some(orientation), Some(real)) => (orientation, real),
        (Some(_), None) => return Err(FftError::PreparationFailed.into()),
    };
    match orientation {
        Orientation::R2c => {
            let axes: Vec<usize> = std::iter::once(axis)
                .chain(transverse(Some(axis)))
                .collect();
            let mut complex_shape = global_shape;
            complex_shape[axis] = n / 2 + 1;
            let real_route = build_c2c_route_ordered(
                Ok(Arc::clone(&input)),
                topology,
                global_shape,
                &axes,
                permute_dims,
            )?;
            let complex_input =
                Pencil::new_default(Arc::clone(topology), complex_shape).map_err(FftError::Pencil);
            let complex_route = build_c2c_route_ordered(
                complex_input,
                topology,
                complex_shape,
                &axes,
                permute_dims,
            )?;
            // Stage 0 reads the real input after the real initial transition;
            // every later stage and transition is the complex route's.
            let mut stages = complex_route.stages.into_vec();
            stages[0].source = input;
            let mut distributed = complex_route.distributed.into_vec();
            distributed[0] = real_route.distributed[0];
            let real_pencil = Arc::clone(&real_route.stages[0].output);
            Ok(RouteParts {
                route: super::C2cRouteCandidate {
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
                build_c2c_route_ordered(Ok(input), topology, global_shape, &axes, permute_dims)?;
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

/// The prepared stages, the real boundary of a real plan, and the warmed
/// local backend.
type PreparedStages<const N: usize, const M: usize> = (
    Box<[UnifiedStage<N, M>]>,
    Option<RealBoundary<N, M>>,
    LocalExec,
);

/// Builds the stages and their folds, checks the real boundary, then warms
/// the stages on internal buffers.
fn prepare_stages<R: FftReal, const N: usize, const M: usize>(
    parts: &RouteParts<N, M>,
    request: &Request<N>,
    orientation: Option<Orientation>,
    extra_shape: &ExtraShape,
    norm: FftNorm,
    engine: CpuEngine,
    warm: Warm<'_, N, M>,
) -> Result<PreparedStages<N, M>, MpiFftError> {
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
    let stages = stages.into_boxed_slice();
    let real = match orientation {
        None => None,
        Some(orientation) => Some(real::prepare_boundary::<R, N, M>(
            parts,
            request,
            orientation,
            &stages,
            extra_count,
            norm,
        )?),
    };
    let exec = LocalExec::adopt(engine);
    warm(&exec, &stages, real.as_ref(), norm)?;
    Ok((stages, real, exec))
}

/// Collectively builds the core of one family.
///
/// The header is agreed first, then the resolved options, the full
/// descriptor, the route, and the local preparation under its own operation
/// word, so a rank-local rejection fails on every rank instead of hanging.
fn build_core<R: FftReal, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: ExtraShape,
    options: &FftnOptions,
    layout: DistributedLayout,
    orientation: Option<Orientation>,
    engine: Result<CpuEngine, MpiFftError>,
    warm: Warm<'_, N, M>,
) -> Result<UnifiedCore<N, M>, MpiFftError> {
    let topology = Arc::clone(input.topology());
    let global_shape = *input.global_shape();
    let communicator = topology.communicator();
    let norm = options.norm;

    let expected_len = descriptor_len::<N, M>(&extra);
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

    // The caller's options and engine are validated before the descriptor can
    // be built, so a rank-local rejection is agreed here: the rejecting rank
    // keeps its own error, including a provider load failure, and the peers
    // return the shared precondition failure instead of entering a different
    // collective.
    let resolved = resolve_request::<N>(options, global_shape, orientation);
    let adopted = engine.and_then(|engine| classify_engine(&engine).map(|spec| (engine, spec)));
    if !collective_valid(communicator, resolved.is_ok() && adopted.is_ok()) {
        return Err(match (resolved, adopted) {
            (Err(error), _) => error,
            (Ok(_), Err(error)) => error,
            (Ok(_), Ok(_)) => FftError::CollectivePreconditionFailed.into(),
        });
    }
    let request = resolved.expect("agreed option resolution succeeded");
    let (engine, backend) = adopted.expect("agreed backend classification succeeded");

    let descriptor = expected_len.and_then(|_| {
        build_descriptor::<N, M>(
            &topology,
            global_shape,
            &extra,
            &request,
            orientation,
            norm,
            layout,
            size_of::<R>(),
            backend,
        )
        .ok()
    });
    // The family, the resolved axes, the real axis and length, the norm, the
    // layout, the backend and its settings and the backend revision are
    // identical on every rank from here on.
    let descriptor = collective_descriptor(communicator, descriptor, expected_len)?;

    let parts = agree_result(
        communicator,
        build_route(
            input,
            &topology,
            global_shape,
            &request,
            orientation,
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
    let prepared =
        prepare_stages::<R, N, M>(&parts, &request, orientation, &extra, norm, engine, warm);
    if !collective_valid(communicator, prepared.is_ok()) {
        return Err(match prepared {
            Err(error) => error,
            Ok(_) => FftError::CollectivePreconditionFailed.into(),
        });
    }
    let (stages, mut real, exec) = prepared.expect("agreed stage preparation succeeded");

    // The initial transition of an R2C plan moves real data, so its buffers
    // are the real staging buffers instead of the complex transpose buffers.
    let route = &parts.route;
    let real_initial = orientation == Some(Orientation::R2c);
    let first = [
        Arc::clone(&route.stages[0].source),
        Arc::clone(&parts.initial_target),
    ];
    let (initial_inputs, initial_outputs) =
        agree_result(communicator, pencil_columns(first.iter(), first.iter()))?;
    let (mut initial_transitions, initial_send, initial_receive, real_send, real_receive) =
        build_transitions::<N, M>(
            communicator,
            &initial_inputs,
            &initial_outputs,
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

    let (transition_layouts, _) = agree_result(
        communicator,
        pencil_columns(
            route.stages.iter().map(|stage| &stage.output),
            route.stages.iter().map(|stage| &stage.output),
        ),
    )?;
    let (transitions, transpose_send_len, transpose_receive_len, _, _) = build_transitions::<N, M>(
        communicator,
        &transition_layouts,
        &transition_layouts,
        &route.distributed[1..],
        &extra,
        layout.transpose_method,
        0,
    )?;

    Ok(UnifiedCore {
        stages,
        initial_transition,
        transitions: transitions.into_boxed_slice(),
        real,
        extra_shape: extra,
        norm,
        layout,
        descriptor: descriptor.into_boxed_slice(),
        transpose_send_len: transpose_send_len.max(initial_send),
        transpose_receive_len: transpose_receive_len.max(initial_receive),
        exec,
    })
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
        let warm: Warm<'_, N, M> =
            &|exec, stages, _, norm| warm_stages::<R, N, M>(exec, stages, norm);
        build_core::<R, N, M>(input, extra, options, layout, None, engine, warm)
            .map(Self::from_core)
    }

    /// Allocates a zero-initialized workspace for in-place and out-of-place
    /// execution of this plan.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local layout registration or
    /// vector allocation. This call is noncollective, so the caller that does
    /// not handle the error must agree it with its peers before the next
    /// collective call.
    pub fn allocate_workspace(&self) -> Result<MpiFftWorkspace<Complex<R>, N, M>, MpiFftError> {
        let intermediate = ManyPencilArray::from_elem(
            self.core.pencils()?,
            0,
            self.core.extra_shape.clone(),
            zero_complex::<R>(),
        )
        .map_err(map_array)?;
        self.workspace(Some(intermediate))
    }

    /// Allocates a zero-initialized workspace for in-place execution only.
    ///
    /// An in-place run transforms the carrier, so it never reads the
    /// out-of-place intermediate and this allocation leaves it out. The
    /// out-of-place methods reject such a workspace with
    /// [`FftError::WorkspaceMismatch`].
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local vector allocation. This
    /// call is noncollective, so the caller that does not handle the error must
    /// agree it with its peers before the next collective call.
    pub fn allocate_in_place_workspace(
        &self,
    ) -> Result<MpiFftWorkspace<Complex<R>, N, M>, MpiFftError> {
        self.workspace(None)
    }

    fn workspace(
        &self,
        intermediate: Option<ManyPencilArray<Complex<R>, N, M>>,
    ) -> Result<MpiFftWorkspace<Complex<R>, N, M>, MpiFftError> {
        Ok(MpiFftWorkspace {
            core: Arc::clone(&self.core),
            intermediate,
            transpose: TransposeWorkspace::from_vecs(
                initialized_vec(self.core.transpose_send_len, zero_complex::<R>())?,
                initialized_vec(self.core.transpose_receive_len, zero_complex::<R>())?,
            ),
            staging: None,
            spectrum: None,
        })
    }

    /// Allocates a zero-initialized in-place carrier in the input state.
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::Fft`] for a failed local layout registration or
    /// vector allocation. This call is noncollective, so the caller that does
    /// not handle the error must agree it with its peers before the next
    /// collective call.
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

    /// Runs the forward transform from `src` into `dst`.
    ///
    /// The plan's [`FftNorm`] selects the normalization: `Backward` (the
    /// default) leaves this transform unnormalized, `Forward` divides by the
    /// transform lengths, and `Ortho` applies the reciprocal square root.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::CollectiveDescriptorMismatch`] when the ranks pass
    /// different run options, [`FftError::InputLayoutMismatch`],
    /// [`FftError::OutputLayoutMismatch`], [`FftError::ExtraShapeMismatch`],
    /// [`FftError::WorkspaceMismatch`] or [`FftError::WorkspaceTooSmall`] for a
    /// rejected call, and [`MpiFftError::Unsupported`] for a non-default run
    /// option. A local stage that fails returns that rank's own
    /// [`MpiFftError::Backend`] or [`FftError`] while every other rank returns
    /// [`FftError::CollectivePreconditionFailed`], and `dst` is unspecified on
    /// every rank. A transition failure is agreed by the transport, so every
    /// rank returns an error at once, though the variant can differ between
    /// ranks, and `dst` is unspecified too. A transition failure takes priority
    /// over a local stage failure saved earlier in the run. This call is
    /// collective.
    pub fn forward_into(
        &self,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_into(RunDirection::Forward, src, dst, ws, *run)
    }

    /// Runs the inverse transform from `src` into `dst`.
    ///
    /// The plan's [`FftNorm`] selects the normalization: `Backward` (the
    /// default) divides by the transform lengths, `Forward` leaves this
    /// transform unnormalized, and `Ortho` applies the reciprocal square root.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_into`], with `dst`
    /// unspecified on every rank once a local stage or a transition fails. This
    /// call is collective.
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
    ///         let mut carrier = plan.allocate_in_place()?;
    ///         {
    ///             let mut view = carrier.view_mut()?;
    ///             for (index, value) in view.as_mut_slice().iter_mut().enumerate() {
    ///                 *value = Complex::new(index as f64 + 1.0, 0.0);
    ///             }
    ///         }
    ///         let original = carrier.view()?.as_slice().to_vec();
    ///         let mut workspace = plan.allocate_in_place_workspace()?;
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
    ///
    /// # Errors
    ///
    /// Returns [`MpiFftError::InvalidCarrierState`] when the carrier holds the
    /// other endpoint layout or is poisoned, [`FftError::WorkspaceMismatch`],
    /// [`FftError::ExtraShapeMismatch`] or [`FftError::WorkspaceTooSmall`] for a
    /// rejected workspace, [`FftError::CollectiveDescriptorMismatch`] when the
    /// ranks pass different run options, and [`MpiFftError::Unsupported`] for a
    /// non-default run option. A preflight rejection leaves the carrier
    /// unchanged. A failure after the preflight leaves it poisoned on every
    /// rank: a local stage failure returns that rank's own error while every
    /// other rank returns [`FftError::CollectivePreconditionFailed`]. A
    /// transition failure is already agreed by the transport, so every rank
    /// returns an error, though the variant can differ between ranks, and it
    /// takes priority over a saved local stage failure. This call is
    /// collective.
    pub fn forward_in_place(
        &self,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
        run: &MpiFftRunOptions,
    ) -> Result<MpiFftRunReport<N>, MpiFftError> {
        self.execute_in_place(RunDirection::Forward, carrier, ws, *run)
    }

    /// Runs the inverse transform inside `carrier`.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`MpiFftPlan::forward_in_place`]. A
    /// preflight rejection leaves the carrier unchanged, and a failure after the
    /// preflight leaves it poisoned on every rank. This call is collective.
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
        let preflight = preflight_out_of_place(&self.core, direction, src, dst, ws);
        if !collective_valid(communicator, preflight.is_ok()) {
            return Err(preflight
                .err()
                .unwrap_or(FftError::CollectivePreconditionFailed.into()));
        }

        let mut outcome = StageOutcome::default();
        let transitions = match direction {
            RunDirection::Forward => self.execute_forward(&mut outcome, src, dst, ws),
            RunDirection::Inverse => self.execute_reverse(&mut outcome, direction, src, dst, ws),
        };
        // A transition error is agreed inside the transport, so every rank
        // returns an error here at once, possibly a different variant per rank,
        // without the closing agreement and ahead of any saved stage failure.
        // A local stage failure is rank-local, so that path still runs every
        // transition and agrees its outcome below.
        transitions?;
        // Reached only when every transition succeeded. The one agreement after
        // the last transition: a rank whose local stage failed reports its
        // error here instead of leaving its peers in the next collective, and
        // the peers report the shared failure.
        outcome.finish(communicator)?;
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
        let preflight = self.preflight_in_place(direction, carrier, ws);
        if !collective_valid(communicator, preflight.is_ok()) {
            return Err(preflight
                .err()
                .unwrap_or(FftError::CollectivePreconditionFailed.into()));
        }

        let target = match direction {
            RunDirection::Forward => CarrierState::Output,
            RunDirection::Inverse => CarrierState::Input,
        };
        carrier.state = CarrierState::Poisoned;
        let mut outcome = StageOutcome::default();
        let transitions = match direction {
            RunDirection::Forward => self.run_forward_in_place(&mut outcome, carrier, ws),
            RunDirection::Inverse => {
                self.run_reverse_in_place(&mut outcome, direction, carrier, ws)
            }
        };
        // A transition error is agreed inside the transport, so every rank
        // returns an error here at once, possibly a different variant per rank,
        // without the closing agreement and ahead of any saved stage failure,
        // leaving the carrier poisoned. A local stage failure is agreed below,
        // once every transition succeeded.
        transitions?;
        // The carrier commits only after the agreement, so one rank's failure
        // leaves it poisoned on every rank instead of half transformed.
        outcome.finish(communicator)?;
        carrier.state = target;
        Ok(MpiFftRunReport::default())
    }

    fn execute_forward(
        &self,
        outcome: &mut StageOutcome,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        // The agreed preflight requires the intermediate, so its absence is an
        // internal invariant rather than a rank-local error after the agreement.
        let intermediate = ws
            .intermediate
            .as_mut()
            .expect("the agreed out-of-place preflight requires an intermediate");
        let transpose = &mut ws.transpose;
        outcome.local(|| copy_into(intermediate, &core.stages[0].input, src.as_slice()));

        if !matches!(core.initial_transition.forward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.forward,
                intermediate,
                transpose,
                None,
                0,
            )?;
        }
        outcome.local(|| core.stage_on(&core.stages[0], RunDirection::Forward, intermediate));

        let last = core.stages.len() - 1;
        for (index, transition) in core.transitions.iter().enumerate() {
            execute_transition_timed(&transition.forward, intermediate, transpose, None, index)?;
            let stage = &core.stages[index + 1];
            if index + 1 == last {
                outcome.local(|| {
                    let active = intermediate.active_view().map_err(map_array)?;
                    stage_into(
                        &core.exec,
                        stage,
                        RunDirection::Forward,
                        core.norm,
                        active.as_slice(),
                        dst.as_mut_slice(),
                    )
                });
            } else {
                outcome.local(|| core.stage_on(stage, RunDirection::Forward, intermediate));
            }
        }
        if last == 0 {
            outcome.local(|| copy_out(intermediate, dst.as_mut_slice()));
        }
        Ok(())
    }

    fn execute_reverse(
        &self,
        outcome: &mut StageOutcome,
        direction: RunDirection,
        src: &PencilArray<Complex<R>, N, M>,
        dst: &mut PencilArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        // The agreed preflight requires the intermediate, so its absence is an
        // internal invariant rather than a rank-local error after the agreement.
        let intermediate = ws
            .intermediate
            .as_mut()
            .expect("the agreed out-of-place preflight requires an intermediate");
        let transpose = &mut ws.transpose;
        let last = core.stages.len() - 1;
        let stage = &core.stages[last];
        outcome.local(|| {
            write_stage_and_commit_layout(intermediate, &stage.output, |target| {
                stage_into(
                    &core.exec,
                    stage,
                    direction,
                    core.norm,
                    src.as_slice(),
                    target,
                )
            })
        });

        for index in (0..core.transitions.len()).rev() {
            execute_transition_timed(
                &core.transitions[index].backward,
                intermediate,
                transpose,
                None,
                index,
            )?;
            outcome.local(|| core.stage_on(&core.stages[index], direction, intermediate));
        }
        if !matches!(core.initial_transition.backward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.backward,
                intermediate,
                transpose,
                None,
                0,
            )?;
        }
        outcome.local(|| copy_out(intermediate, dst.as_mut_slice()));
        Ok(())
    }

    fn run_forward_in_place(
        &self,
        outcome: &mut StageOutcome,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let transpose = &mut ws.transpose;
        if !matches!(core.initial_transition.forward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.forward,
                &mut carrier.array,
                transpose,
                None,
                0,
            )?;
        }
        outcome.local(|| core.stage_on(&core.stages[0], RunDirection::Forward, &mut carrier.array));
        for (index, transition) in core.transitions.iter().enumerate() {
            execute_transition_timed(
                &transition.forward,
                &mut carrier.array,
                transpose,
                None,
                index,
            )?;
            outcome.local(|| {
                core.stage_on(
                    &core.stages[index + 1],
                    RunDirection::Forward,
                    &mut carrier.array,
                )
            });
        }
        Ok(())
    }

    fn run_reverse_in_place(
        &self,
        outcome: &mut StageOutcome,
        direction: RunDirection,
        carrier: &mut MpiFftInPlaceArray<Complex<R>, N, M>,
        ws: &mut MpiFftWorkspace<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError> {
        let core = &self.core;
        let transpose = &mut ws.transpose;
        let last = core.stages.len() - 1;
        outcome.local(|| core.stage_on(&core.stages[last], direction, &mut carrier.array));
        for index in (0..core.transitions.len()).rev() {
            execute_transition_timed(
                &core.transitions[index].backward,
                &mut carrier.array,
                transpose,
                None,
                index,
            )?;
            outcome.local(|| core.stage_on(&core.stages[index], direction, &mut carrier.array));
        }
        if !matches!(core.initial_transition.backward, C2cTransition::Identity) {
            execute_transition_timed(
                &core.initial_transition.backward,
                &mut carrier.array,
                transpose,
                None,
                0,
            )?;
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
            RunDirection::Inverse => CarrierState::Output,
        };
        if carrier.state != expected_state {
            return Err(MpiFftError::InvalidCarrierState);
        }
        if carrier.array.extra_shape() != &core.extra_shape {
            return Err(FftError::ExtraShapeMismatch.into());
        }
        let expected_pencil = match direction {
            RunDirection::Forward => core.input_pencil(),
            RunDirection::Inverse => core.output_pencil(),
        };
        let active = carrier.array.active_pencil().map_err(map_array)?;
        if !active.same_layout(expected_pencil.as_ref()) {
            return Err(MpiFftError::InvalidCarrierState);
        }
        validate_transpose_lengths(
            &ws.transpose,
            core.transpose_send_len,
            core.transpose_receive_len,
        )
    }
}

impl<Tin, Tout, const N: usize, const M: usize> MpiFftPlan<Tin, Tout, N, M> {
    fn from_core(core: UnifiedCore<N, M>) -> Self {
        // The route holds MPI communicator handles, which are neither `Send`
        // nor `Sync`, exactly like the legacy plans and `pencil_array::Pencil`.
        #[allow(clippy::arc_with_non_send_sync)]
        let core = Arc::new(core);
        Self {
            core,
            values: PhantomData,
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

impl<const N: usize, const M: usize> UnifiedCore<N, M> {
    /// Runs one complex stage in place on the active layout of `intermediate`.
    fn stage_on<R: FftReal>(
        &self,
        stage: &UnifiedStage<N, M>,
        direction: RunDirection,
        intermediate: &mut ManyPencilArray<Complex<R>, N, M>,
    ) -> Result<(), MpiFftError>
    where
        Complex<R>: TensorScalar,
    {
        let mut active = intermediate.active_view_mut().map_err(map_array)?;
        stage_in_place(
            &self.exec,
            stage,
            direction,
            self.norm,
            active.as_mut_slice(),
        )
    }
}

/// Agrees the plan descriptor plus the run options before any write.
fn agree_run<const N: usize, const M: usize>(
    communicator: &mpi::topology::CartesianCommunicator,
    core: &UnifiedCore<N, M>,
    operation: u64,
    run: MpiFftRunOptions,
) -> Result<(), MpiFftError> {
    // The descriptor agreement is the next collective, so a rank-local
    // allocation failure must not turn into a rank-local error here.
    let mut descriptor = Vec::with_capacity(core.descriptor.len() + 2);
    descriptor.extend_from_slice(&core.descriptor);
    descriptor.extend(run.descriptor_words());
    agree_execution_descriptor_ref::<N, M>(communicator, operation, &descriptor)?;
    Ok(())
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
struct StageOutcome {
    first_error: Option<MpiFftError>,
}

impl StageOutcome {
    /// Runs a local step unless an earlier step already failed.
    fn local(&mut self, step: impl FnOnce() -> Result<(), MpiFftError>) {
        if self.first_error.is_none() {
            self.record(step());
        }
    }

    fn record(&mut self, result: Result<(), MpiFftError>) {
        if self.first_error.is_none() {
            self.first_error = result.err();
        }
    }

    /// Agrees the run's outcome with the peers and returns the local error.
    fn finish(
        self,
        communicator: &mpi::topology::CartesianCommunicator,
    ) -> Result<(), MpiFftError> {
        agree_result(
            communicator,
            match self.first_error {
                Some(error) => Err(error),
                None => Ok(()),
            },
        )
    }
}

#[cfg(test)]
thread_local! {
    static PREPARE_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static STAGE_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes the next local stage preparation fail on this rank.
#[cfg(test)]
pub(crate) fn inject_prepare_failure() {
    PREPARE_FAILURE.with(|slot| slot.set(true));
}

/// Makes the next local stage fail on this rank, out of place or in place, in
/// either direction. The hook sits in both backend call helpers, `stage_into`
/// and `stage_in_place`, so it also reaches the out-of-place inverse, whose
/// first stage runs inside the layout-changing write.
#[cfg(test)]
pub(crate) fn inject_stage_failure() {
    STAGE_FAILURE.with(|slot| slot.set(true));
}

#[cfg(test)]
fn consume_prepare_failure() -> bool {
    PREPARE_FAILURE.with(|slot| slot.replace(false))
}

#[cfg(test)]
fn consume_stage_failure() -> bool {
    STAGE_FAILURE.with(|slot| slot.replace(false))
}

mod real;

#[cfg(test)]
#[path = "unified/tests.rs"]
mod tests;
