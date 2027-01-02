#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Distributed Fourier, cosine, sine, and Hartley transforms on pencil arrays.
//!
//! Enable `system` for `MpiFftPlan` (local stages use `tenferro-fft`; call
//! `tenferro-fft` directly for standalone local transforms). Default features
//! expose scalar traits without MPI or an FFT backend.
//!
//! # Distributed compatibility and failure contract
//!
//! Build plans from a canonical input `Pencil`, `ExtraShape`, options,
//! `DistributedLayout`, and `Ok(&mut engine)` via `fftn`, `rfftn`, `irfftn` (real axis listed last;
//! `irfftn` requires the real length in `shape`), `r2rn`, or `dhtn`. Only
//! same-type plans run in place. Construction and execution are collective on
//! the topology's Cartesian communicator (matching calls/options required;
//! agree local workspace allocation failures before the next collective).
//! Forward maps input to output pencil (inverse reverses); out-of-place arrays
//! must match topology object, global shape, decomposition, permutation, and
//! `ExtraShape`. Workspaces and carriers belong to their creating plan.
//!
//! Pass `&mut engine` last at execution. Use `CpuEngine::serial()` or reserve a
//! team per rank with `CpuEngine::try_new(pool)`. With workers, request at least
//! `MPI_THREAD_FUNNELED` and keep MPI calls and drops on the initializing thread.
//!
//! Structural preflight validates the engine and all inputs (including every collection member)
//! before the first write, preserving arrays and workspace on rejection;
//! out-of-place calls always preserve `src`. Complex-to-real runs accept any
//! spectrum and ignore the imaginary part of DC and, for even lengths, Nyquist,
//! matching local `tenferro-fft` (the final bin of an odd length keeps its
//! imaginary part; non-finite values propagate). Other execution errors leave
//! `dst` unspecified, poison in-place carriers, and do not roll back earlier
//! collection members; member panics abort the communicator.
//!
//! # Native FFTW
//!
//! With `system,fftw`, install `Fftw` (`f32`+`f64` required; threads > 1 need
//! FFTW >= 3.3.9 + thread runtime; no fallback on load failure) on the
//! caller-owned `CpuEngine` passed to plan constructors and execution methods.
//! Separate GPL/commercial FFTW terms apply; no native FFTW binaries are bundled.

/// Complex scalar used by the Fourier and real-to-real plans.
pub use num_complex::Complex;

mod private {
    #[cfg(feature = "distributed")]
    pub trait DistributedReal:
        mpi::datatype::Equivalence + tenferro_tensor::TensorScalar + Sized
    {
        fn run_complex_c2c<const N: usize, const M: usize>(
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, super::Complex<Self>>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError>;
        fn run_complex_r2r<const N: usize, const M: usize>(
            stages: &crate::distributed::unified::r2r_stage::R2rStages,
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, super::Complex<Self>>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError>;
    }
    #[cfg(not(feature = "distributed"))]
    pub trait DistributedReal {}
    macro_rules! impl_distributed_real {
        ($r:ty) => {
            impl DistributedReal for $r {
                #[cfg(feature = "distributed")]
                fn run_complex_c2c<const N: usize, const M: usize>(
                    core: &crate::distributed::unified::UnifiedCore<N, M>,
                    index: usize,
                    direction: crate::distributed::unified::RunDirection,
                    buffers: crate::distributed::unified::same_type::StageBuffers<
                        '_,
                        super::Complex<Self>,
                    >,
                    engine: &mut tenferro_cpu::CpuEngine,
                ) -> Result<(), crate::MpiFftError> {
                    crate::distributed::unified::same_type::c2c::<Self, N, M>(
                        core, index, direction, buffers, engine,
                    )
                }
                #[cfg(feature = "distributed")]
                fn run_complex_r2r<const N: usize, const M: usize>(
                    stages: &crate::distributed::unified::r2r_stage::R2rStages,
                    core: &crate::distributed::unified::UnifiedCore<N, M>,
                    index: usize,
                    direction: crate::distributed::unified::RunDirection,
                    buffers: crate::distributed::unified::same_type::StageBuffers<
                        '_,
                        super::Complex<Self>,
                    >,
                    engine: &mut tenferro_cpu::CpuEngine,
                ) -> Result<(), crate::MpiFftError> {
                    crate::distributed::unified::same_type::r2r(
                        stages, core, index, direction, buffers, engine,
                    )
                }
            }
        };
    }
    impl_distributed_real!(f32);
    impl_distributed_real!(f64);

    pub trait Sealed: Sized {
        const IS_COMPLEX: bool;
        #[cfg(feature = "distributed")]
        fn run_c2c_stage<const N: usize, const M: usize>(
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, Self>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError>;
        #[cfg(feature = "distributed")]
        fn run_r2r_stage<const N: usize, const M: usize>(
            stages: &crate::distributed::unified::r2r_stage::R2rStages,
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, Self>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError>;
    }
    impl<R: super::FftReal> Sealed for R {
        const IS_COMPLEX: bool = false;
        #[cfg(feature = "distributed")]
        fn run_c2c_stage<const N: usize, const M: usize>(
            _core: &crate::distributed::unified::UnifiedCore<N, M>,
            _index: usize,
            _direction: crate::distributed::unified::RunDirection,
            _buffers: crate::distributed::unified::same_type::StageBuffers<'_, Self>,
            _engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError> {
            unreachable!("c2c plan requires complex scalars")
        }
        #[cfg(feature = "distributed")]
        fn run_r2r_stage<const N: usize, const M: usize>(
            stages: &crate::distributed::unified::r2r_stage::R2rStages,
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, Self>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError> {
            crate::distributed::unified::same_type::r2r(
                stages, core, index, direction, buffers, engine,
            )
        }
    }
    impl<R: super::FftReal> Sealed for super::Complex<R> {
        const IS_COMPLEX: bool = true;
        #[cfg(feature = "distributed")]
        fn run_c2c_stage<const N: usize, const M: usize>(
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, Self>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError> {
            R::run_complex_c2c(core, index, direction, buffers, engine)
        }
        #[cfg(feature = "distributed")]
        fn run_r2r_stage<const N: usize, const M: usize>(
            stages: &crate::distributed::unified::r2r_stage::R2rStages,
            core: &crate::distributed::unified::UnifiedCore<N, M>,
            index: usize,
            direction: crate::distributed::unified::RunDirection,
            buffers: crate::distributed::unified::same_type::StageBuffers<'_, Self>,
            engine: &mut tenferro_cpu::CpuEngine,
        ) -> Result<(), crate::MpiFftError> {
            R::run_complex_r2r(stages, core, index, direction, buffers, engine)
        }
    }
}

/// The real precision of a distributed FFT, sealed to `f32` and `f64`.
///
/// ```compile_fail
/// use pencil_fft::FftReal;
/// #[derive(Clone, Copy, Debug)]
/// struct ExternalReal(f64);
/// impl FftReal for ExternalReal {}
/// ```
pub trait FftReal:
    private::DistributedReal
    + num_traits::FromPrimitive
    + num_traits::Signed
    + Into<f64>
    + Copy
    + std::fmt::Debug
    + Send
    + Sync
    + 'static
{
}
impl FftReal for f32 {}
impl FftReal for f64 {}

/// A real or complex scalar accepted by same-type distributed transforms.
///
/// ```
/// use pencil_fft::{Complex, R2rScalar};
/// fn zero<T: R2rScalar>() -> T { T::zero() }
/// assert_eq!(zero::<Complex<f32>>(), Complex::new(0.0, 0.0));
/// ```
pub trait R2rScalar: private::Sealed + num_traits::Zero + Copy + Send + Sync + 'static {
    /// The precision of the real components.
    type Real: FftReal;
}
impl<R: FftReal> R2rScalar for R {
    type Real = R;
}
impl<R: FftReal> R2rScalar for Complex<R> {
    type Real = R;
}

#[cfg(feature = "distributed")]
mod distributed;
#[cfg(feature = "distributed")]
mod route_kernel;

#[cfg(feature = "distributed")]
pub use distributed::{
    CollectionError, CpuEngine, DhtnOptions, DistributedLayout, FftError, FftNorm, FftnOptions,
    MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport,
    MpiFftWorkspace, R2rKind, R2rNorm, R2rnOptions, StageTiming, StageTimings, TransformTiming,
    TransposeMethod,
};
#[cfg(all(feature = "distributed", feature = "fftw"))]
pub use distributed::{Fftw, FftwPlanning};
