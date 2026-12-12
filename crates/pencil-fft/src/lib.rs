#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Local real-to-real transforms and distributed FFTs.
//!
//! [`LocalR2rPlan`] and [`LocalDhtPlan`] process contiguous lines of `f32`,
//! `f64`, or their complex counterparts. Callers provide reusable buffers.
//! These plans and the default feature set do not require MPI.
//!
//! Enable `system` for `MpiFftPlan`. Its `fftn`, `rfftn`, `irfftn`, `r2rn`,
//! and `dhtn` constructors accept one transform family per plan. The last
//! listed axis is the real axis. Standalone `irfftn` requires the original
//! real length. Normalization comes from the options, not the method name.
//! Only same-type plans support in-place execution. `R2rPlan` and `DhtPlan`
//! also support native FFTW and a raw `backward` operation.
//!
//! # Distributed compatibility and failure contract
//!
//! Plan construction and execution are collective on the topology's Cartesian
//! communicator. Use the same calls and options on every rank. Allocate the
//! workspace locally and agree on allocation success before the next collective.
//! Forward maps the input pencil to the output pencil. Inverse reverses them.
//! Out-of-place arrays must match the expected pencil layout and `ExtraShape`.
//! Native `R2rPlan` and `DhtPlan` additionally require the endpoint `Arc`s
//! provided by the plan, even after a `with_fftw` rebuild.
//!
//! `same_layout` compares topology **object identity**, global spatial shape,
//! ordered decomposition, and memory-axis permutation. Equal local lengths or
//! an equivalent process grid do not suffice. Cloning an endpoint-pencil `Arc`
//! preserves its identity; constructing a separate, equivalent pencil does not.
//! The plan's allocation helpers use the expected endpoint `Arc`s, as can
//! caller-built arrays using clones of those `Arc`s and the required `ExtraShape`.
//!
//! Every distributed workspace is bound to the exact internal plan core that
//! allocated it. Opaque in-place arrays are also bound to that core and must
//! be in the operation's required state. Independent construction or rebuilding
//! creates a new core: allocate new workspaces and in-place arrays from the
//! returned plan. Sufficient buffer size or initialized length does not make
//! an old workspace reusable with it. Rebuilding does not mutate the original
//! plan.
//!
//! Before writing real output, `MpiFftPlan` checks the DC plane and, for even
//! real lengths, the Nyquist plane. Each extra-shape batch and plane must pass
//! separately. Floating-point reduction order can affect values at the threshold.
//!
//! ## Failure boundaries
//!
//! These are guarantees for checked, returned errors in supported execution
//! variants, not a general transaction or rollback mechanism:
//!
//! | Failure boundary | Preservation guarantee |
//! | --- | --- |
//! | Initial descriptor or structural preflight rejection, before execution starts | Source, destination, workspace, and in-place data/state are unchanged. |
//! | Single-array out-of-place `InvalidSpectrum` | Source and destination are unchanged; workspace may already have changed. |
//! | Other post-start out-of-place error | Source is unchanged; destination and workspace may have changed. There is no blanket destination rollback. |
//! | Post-start in-place failure | The array is poisoned, not restored; data and workspace may have changed. Reallocate the poisoned array rather than retrying it. |
//! | Collection failure after member execution starts | Completed members are not rolled back. The failing member follows its single-array contract; an `InvalidSpectrum` failure does not undo earlier outputs. |
//!
//! Initial collection preflight checks all members before any member executes.
//! In-place poisoning during unwinding is a local state guard, not a promise
//! of recovery from arbitrary panics, MPI failure, or process loss. Collection
//! member panics abort the communicator after unwinding owned guards.
//! Collective agreement can return different local and peer error variants
//! on different ranks. Ranks must not branch subsequent collective calls or
//! their order on the error variant; coordinate any recovery decision and keep
//! the same collective sequence on every rank.
//!
//! # Optional native FFTW
//!
//! `fftw` enables native `new_fftw` constructors for local real-to-real
//! plans and `with_fftw` rebuilds for `R2rPlan` and `DhtPlan`. To use FFTW
//! with `MpiFftPlan`, install `Fftw` in a `CpuEngine` and pass it to a
//! `*_with_engine` constructor. Unified R2R and DHT reject that provider
//! with `MpiFftError::Unsupported`. No plan silently switches providers.
//!
//! The Rust wrapper is MIT-licensed. FFTW is a separately loaded native library
//! licensed under the GPL or a commercial license; enabling or distributing
//! this integration does not remove those native licensing obligations. No
//! native FFTW source or binaries are bundled here.
//!
//! # Example
//!
//! ```
//! use pencil_fft::{Complex, LocalDhtPlan, LocalR2rError};
//!
//! fn main() -> Result<(), LocalR2rError> {
//!     let plan = LocalDhtPlan::<f64>::new(2)?;
//!     let mut data = [1.0, 3.0];
//!     let mut line = vec![Complex::default(); plan.embedding_len()];
//!     let mut scratch = vec![Complex::default(); plan.scratch_len()];
//!     plan.forward_in_place(&mut data, &mut line, &mut scratch)?;
//!     assert_eq!(data, [4.0, -2.0]);
//!     plan.inverse_in_place(&mut data, &mut line, &mut scratch)?;
//!     assert_eq!(data, [1.0, 3.0]);
//!     Ok(())
//! }
//! ```
//!
//! `FftReal` is sealed so that backend-specific numeric requirements remain
//! private:
//!
//! ```compile_fail
//! use pencil_fft::FftReal;
//!
//! #[derive(Clone, Copy, Debug)]
//! struct ExternalReal(f64);
//!
//! impl FftReal for ExternalReal {}
//! ```

/// The complex number type used by local FFT plans.
///
/// This is the `num_complex::Complex` type used by RustFFT. It is
/// backend-neutral at this crate's public API boundary.
pub use num_complex::Complex;

mod private {
    #[cfg(feature = "fftw")]
    pub trait FftwBound: pencil_fftw::Real {}
    #[cfg(feature = "fftw")]
    impl<T: pencil_fftw::Real> FftwBound for T {}
    #[cfg(not(feature = "fftw"))]
    pub trait FftwBound {}
    #[cfg(not(feature = "fftw"))]
    impl<T> FftwBound for T {}

    #[cfg(feature = "distributed")]
    pub trait DistributedReal: mpi::datatype::Equivalence {}

    #[cfg(not(feature = "distributed"))]
    pub trait DistributedReal {}

    impl DistributedReal for f32 {}
    impl DistributedReal for f64 {}

    pub trait Sealed: rustfft::FftNum + bytemuck::Pod {
        fn pencil_fft_as_f64(self) -> f64;
        fn pencil_fft_epsilon_f64() -> f64;
        fn pencil_fft_min_subnormal_f64() -> f64;
    }

    impl Sealed for f32 {
        fn pencil_fft_as_f64(self) -> f64 {
            self as f64
        }

        fn pencil_fft_epsilon_f64() -> f64 {
            f32::EPSILON as f64
        }

        fn pencil_fft_min_subnormal_f64() -> f64 {
            f32::from_bits(1) as f64
        }
    }

    impl Sealed for f64 {
        fn pencil_fft_as_f64(self) -> f64 {
            self
        }

        fn pencil_fft_epsilon_f64() -> f64 {
            f64::EPSILON
        }

        fn pencil_fft_min_subnormal_f64() -> f64 {
            f64::from_bits(1)
        }
    }
}

/// A real scalar supported by the local FFT plans.
///
/// This trait is sealed and is implemented only for `f32` and `f64`.
pub trait FftReal:
    private::Sealed + private::DistributedReal + private::FftwBound + Copy + Send + Sync + 'static
{
}

impl FftReal for f32 {}
impl FftReal for f64 {}

mod backend;
mod dht;
mod r2r;

pub use backend::BackendInitError;
pub use backend::BackendKind;
pub use dht::LocalDhtPlan;
#[cfg(feature = "fftw")]
pub use pencil_fftw::{
    FftwError, PlanOptions, PlanningRigor, WisdomError, export_wisdom, forget_wisdom,
    import_wisdom, runtime_version,
};
pub use r2r::{LocalR2rError, LocalR2rPlan, R2rKind, R2rScalar};

#[cfg(feature = "distributed")]
mod distributed;

#[cfg(feature = "distributed")]
pub use distributed::{
    AxisSelection, AxisSelectionError, CollectionError, CpuEngine, DhtPlan, DhtnOptions,
    DistributedLayout, FftError, FftNorm, FftOverlapError, FftnOptions, MpiFftError,
    MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport, MpiFftWorkspace, R2rError,
    R2rInPlaceArray, R2rInPlaceWorkspace, R2rNorm, R2rPlan, R2rState, R2rWorkspace, R2rnOptions,
    StageTiming, StageTimings, TransformTiming, TransposeMethod,
};
#[cfg(all(feature = "distributed", feature = "fftw"))]
pub use distributed::{Fftw, FftwPlanning};

/// Returns whether `length` elements of `element_size` bytes fit a slice.
pub(crate) fn is_addressable(length: usize, element_size: usize) -> bool {
    length
        .checked_mul(element_size)
        .is_some_and(|bytes| bytes <= isize::MAX as usize)
}
