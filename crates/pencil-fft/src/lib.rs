#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Distributed Fourier, cosine, sine, and Hartley transforms on pencil arrays.
//!
//! Enable `system` for `MpiFftPlan`. It uses `tenferro-fft` for each local
//! stage. For standalone local transforms, use `tenferro-fft` directly. The
//! default feature set exposes scalar types without MPI or an FFT backend.
//!
//! # Distributed compatibility and failure contract
//!
//! Construct a plan from a canonical input pencil, its `ExtraShape`, transform
//! options, and a `DistributedLayout`. Use `fftn`, `rfftn`, or `irfftn` for
//! Fourier transforms and `r2rn` or `dhtn` for real-to-real transforms. For
//! `rfftn` and `irfftn`, list the real axis last. `irfftn` also needs the
//! original real length. Only same-type plans support in-place execution.
//!
//! Plan construction and execution are collective on the topology's Cartesian
//! communicator. Use the same calls and options on every rank. Allocate the
//! workspace locally and agree on allocation success before the next collective.
//! Forward maps the input pencil to the output pencil. Inverse reverses them.
//! Out-of-place arrays must match the expected topology object, global shape,
//! ordered decomposition, memory permutation, and `ExtraShape`. Workspaces and
//! in-place carriers belong to the plan that allocated them.
//!
//! Structural preflight checks every collection member before the first write.
//! Rejection at this point preserves arrays and workspace. Out-of-place calls
//! always preserve the source. Before writing real Fourier output, the plan
//! checks the DC and even-length Nyquist planes in each batch. On
//! `MpiFftError::InvalidSpectrum`, the output stays unchanged but the workspace
//! may have changed. Other execution errors can leave partial output. Failed
//! in-place execution poisons the carrier. Allocate a fresh one before retrying.
//! A failed collection does not roll back previous members. A member execution
//! panic aborts the communicator. Coordinate recovery across ranks even when
//! they report different local and peer errors.
//!
//! # Native FFTW
//!
//! With `system,fftw`, install `Fftw` on a serial `CpuEngine` and pass it to
//! the matching `*_with_engine` constructor. Loading requires both precisions.
//! A thread count above one requires FFTW 3.3.9 or newer and its thread runtime.
//! Load failure does not select another provider. FFTW has separate GPL or
//! commercial licensing terms. This crate bundles no native FFTW binaries.

/// Complex scalar used by the Fourier and real-to-real plans.
pub use num_complex::Complex;

mod private {
    #[cfg(feature = "distributed")]
    pub trait DistributedReal: mpi::datatype::Equivalence {}
    #[cfg(not(feature = "distributed"))]
    pub trait DistributedReal {}
    impl DistributedReal for f32 {}
    impl DistributedReal for f64 {}

    pub trait Sealed {
        const IS_COMPLEX: bool;
    }
    impl<R: super::FftReal> Sealed for R {
        const IS_COMPLEX: bool = false;
    }
    impl<R: super::FftReal> Sealed for super::Complex<R> {
        const IS_COMPLEX: bool = true;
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
