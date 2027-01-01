//! Checked global reductions and root gathers for [`crate::PencilArrayView`].
//!
//! Calls are collective on the topology Cartesian communicator: every rank must
//! issue the same call in order with matching layout, callback type, and
//! [`Equivalence`]. Callbacks are local (no MPI calls or panics, which have no
//! recovery guarantee; captured state cannot be checked collectively), run in
//! local column-major order (revisiting broadcast dims) after collective
//! preflight, and fold into fixed-size O(1) accumulators (running once per local
//! point even after integer overflow). Custom reducers must be deterministic,
//! associative, and neutral-compatible. Integer sums check every local and
//! rank-order partial addition (e.g. `[i32::MAX, 1, -1]` overflows).

use std::{
    any::{type_name, type_name_of_val},
    mem::{align_of, size_of},
    slice,
};

use mpi::{
    Count,
    collective::{CommunicatorCollectives, SystemOperation},
    datatype::Equivalence,
    topology::{CartesianCommunicator, Communicator, CommunicatorRelation},
    traits::{Destination, Source},
};
use num_complex::{Complex32, Complex64};

use crate::{
    CollectiveError, Pencil, PencilArray, PencilArrayView,
    array_control_kernel::{
        self, ExtremeOutcome, GatherMessage, NormEdgeOutcome, SumNonFiniteOutcome,
        merge_nonfinite_flags, resolve_sum_nonfinite,
    },
    checked::{checked_product, try_reserve_vec},
    error::ArrayError,
    layout_kernel::{self, LayoutKernelError},
    preflight::{
        agree_header, agree_preflight, all_gather, all_reduce, expand_for_max, split_min_max,
    },
    preflight_kernel::{self, ManyLengthOutcome},
    scalar_kernel,
    transpose::collective_valid,
};

const DESCRIPTOR_SCHEMA: u64 = preflight_kernel::COLLECTIVE_SCHEMA;
const OPERATION_NAMESPACE: u64 = 0x4152_0000;
const OP_GLOBAL_SUM: u64 = OPERATION_NAMESPACE + 1;
const OP_GLOBAL_MIN: u64 = OPERATION_NAMESPACE + 2;
const OP_GLOBAL_MAX: u64 = OPERATION_NAMESPACE + 3;
const OP_L2_NORM: u64 = OPERATION_NAMESPACE + 4;
const OP_ANY: u64 = OPERATION_NAMESPACE + 5;
const OP_ALL: u64 = OPERATION_NAMESPACE + 6;
const OP_ANY_BY: u64 = OPERATION_NAMESPACE + 7;
const OP_ALL_BY: u64 = OPERATION_NAMESPACE + 8;
const OP_MAP_REDUCE2: u64 = 0x4d52_3201;
const OP_MAP_REDUCE3: u64 = 0x4d52_3301;
const OP_MAP_REDUCE_MANY: u64 = 0x4d52_4d01;
const OP_SUM_MANY: u64 = OPERATION_NAMESPACE + 16;
const OP_NORM_MANY: u64 = OPERATION_NAMESPACE + 17;
const OP_MIN_MANY: u64 = OPERATION_NAMESPACE + 18;
const OP_MAX_MANY: u64 = OPERATION_NAMESPACE + 19;
const OP_SUM_BY: u64 = OPERATION_NAMESPACE + 9;
const OP_NORM_BY: u64 = OPERATION_NAMESPACE + 10;
const OP_GATHER: u64 = OPERATION_NAMESPACE + 11;
const OP_MAPPED_MIN: u64 = OPERATION_NAMESPACE + 12;
const OP_MAPPED_MAX: u64 = OPERATION_NAMESPACE + 13;
const OP_ZIP_SUM_BY: u64 = OPERATION_NAMESPACE + 14;
const OP_ZIP_NORM_BY: u64 = OPERATION_NAMESPACE + 15;
const INVALID_WORD: u64 = u64::MAX;
// `descriptor_ready` bounds descriptor lengths by an MPI count.
const _: () = assert!(Count::MAX as usize == preflight_kernel::COUNT_MAX);
const GATHER_SEED_TAG: mpi::Tag = 0x4741;
const GATHER_PAYLOAD_TAG: mpi::Tag = 0x4742;

#[cfg(test)]
pub(crate) type GatherP2pCall = (&'static str, i32, mpi::Tag, usize, bool);

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_GATHER_ALLOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_GATHER_STAGE: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
    static GATHER_P2P_TRACE: std::cell::RefCell<Vec<GatherP2pCall>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn set_fail_next_gather_alloc(fail: bool) {
    FAIL_NEXT_GATHER_ALLOC.with(|flag| flag.set(fail));
}

#[cfg(test)]
pub(crate) fn set_fail_gather_stage(stage: Option<&'static str>) {
    FAIL_GATHER_STAGE.with(|cell| cell.set(stage));
}

#[cfg(test)]
fn take_fail_gather_stage(stage: &'static str) -> bool {
    FAIL_GATHER_STAGE.with(|cell| {
        if cell.get() == Some(stage) {
            cell.set(None);
            true
        } else {
            false
        }
    })
}

#[cfg(test)]
pub(crate) fn take_gather_p2p_trace() -> Vec<GatherP2pCall> {
    GATHER_P2P_TRACE.with(|trace| trace.take())
}

#[cfg(test)]
crate::protocol_tests::pin_protocol! {
    4;
    OP_GLOBAL_SUM = 0x4152_0001,
    OP_GLOBAL_MIN = 0x4152_0002,
    OP_GLOBAL_MAX = 0x4152_0003,
    OP_L2_NORM = 0x4152_0004,
    OP_ANY = 0x4152_0005,
    OP_ALL = 0x4152_0006,
    OP_ANY_BY = 0x4152_0007,
    OP_ALL_BY = 0x4152_0008,
    OP_SUM_BY = 0x4152_0009,
    OP_NORM_BY = 0x4152_000a,
    OP_GATHER = 0x4152_000b,
    OP_MAPPED_MIN = 0x4152_000c,
    OP_MAPPED_MAX = 0x4152_000d,
    OP_ZIP_SUM_BY = 0x4152_000e,
    OP_ZIP_NORM_BY = 0x4152_000f,
    OP_SUM_MANY = 0x4152_0010,
    OP_NORM_MANY = 0x4152_0011,
    OP_MIN_MANY = 0x4152_0012,
    OP_MAX_MANY = 0x4152_0013,
    OP_MAP_REDUCE2 = 0x4d52_3201,
    OP_MAP_REDUCE3 = 0x4d52_3301,
    OP_MAP_REDUCE_MANY = 0x4d52_4d01,
}

mod sealed {
    use super::CollectiveError;

    pub trait SumAccumulator<T>: Sized {
        fn new() -> Self;
        fn push(&mut self, value: T);
        fn finish(self) -> (Result<T, CollectiveError>, [u32; 6]);

        /// `new`, `push` of every value in order, then `finish`.
        #[inline]
        fn sum_slice(values: &[T]) -> (Result<T, CollectiveError>, [u32; 6])
        where
            T: Copy,
        {
            let mut acc = Self::new();
            for &value in values {
                acc.push(value);
            }
            acc.finish()
        }
    }

    #[derive(Debug)]
    pub struct IntSumAcc<T>(pub(super) Result<T, CollectiveError>);

    #[derive(Debug)]
    pub struct FloatSumAcc<T> {
        pub(super) sum: T,
        pub(super) flags: [u32; 6],
    }

    #[derive(Debug)]
    pub struct ComplexSumAcc<T> {
        pub(super) re: FloatSumAcc<T>,
        pub(super) im: FloatSumAcc<T>,
    }

    pub trait Scalar: Sized {
        type SumAcc: SumAccumulator<Self>;
    }
    pub trait Ordered {}
    pub trait NormOutput {}
    pub trait Truth {}
}

use sealed::{ComplexSumAcc, FloatSumAcc, IntSumAcc};

/// Real scalar returned by an L2 norm (sealed to `f32` and `f64`).
pub trait NormOutput: sealed::NormOutput + Equivalence + Copy + 'static {
    /// Converts the checked `f64` norm calculation to this result precision.
    fn from_f64(value: f64) -> Self;
}

impl NormOutput for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl NormOutput for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
}

impl sealed::NormOutput for f32 {}
impl sealed::NormOutput for f64 {}

/// Scalar supported by global sum, norm, and mapped reductions (sealed to
/// `i32`, `i64`, `f32`, `f64`, `Complex32`, and `Complex64`).
///
/// ```
/// use num_complex::{Complex32, Complex64};
/// use pencil_array::SupportedScalar;
///
/// fn zero<T: SupportedScalar>() -> T { T::zero() }
/// assert_eq!(zero::<i32>(), 0);
/// assert_eq!(zero::<i64>(), 0);
/// assert_eq!(zero::<f32>(), 0.0);
/// assert_eq!(zero::<f64>(), 0.0);
/// assert_eq!(zero::<Complex32>(), Complex32::new(0.0, 0.0));
/// assert_eq!(zero::<Complex64>(), Complex64::new(0.0, 0.0));
/// ```
///
/// ```compile_fail
/// fn reducible<T: pencil_array::SupportedScalar>() {}
/// reducible::<u8>();
/// ```
///
/// Low-level MPI hooks require matching scalar types, communicators, and call order.
pub trait SupportedScalar: sealed::Scalar + Equivalence + Copy + 'static {
    /// The precision used for this scalar's L2 norm.
    type Norm: NormOutput;

    /// Returns the additive identity.
    fn zero() -> Self;

    /// Computes a checked local sum without calling MPI.
    ///
    /// Errors are local; callers must agree them across ranks before entering
    /// a subsequent collective sum.
    fn local_sum(values: &[Self]) -> Result<Self, CollectiveError> {
        <Self::SumAcc as sealed::SumAccumulator<Self>>::sum_slice(values).0
    }

    /// Completes a global sum from a locally checked partial.
    ///
    /// This does not perform high-level descriptor or local-error agreement.
    fn collective_sum<C: CommunicatorCollectives>(
        communicator: &C,
        local: Self,
        local_flags: [u32; 6],
    ) -> Result<Self, CollectiveError>;

    /// Prepares pre-callback storage (integers agree one partial per rank; floats return empty `Vec`).
    fn prepare_collective_sum<C: CommunicatorCollectives>(
        communicator: &C,
    ) -> Result<Vec<Self>, CollectiveError> {
        let _ = communicator;
        Ok(Vec::new())
    }

    /// Completes a sum using pre-allocated `partials` (floats delegate to [`Self::collective_sum`];
    /// integers require one initialized partial per rank in `partials`, gather one partial per rank,
    /// and fold in rank order without descriptor/error preflight).
    fn collective_sum_prepared<C: CommunicatorCollectives>(
        communicator: &C,
        local: Self,
        local_flags: [u32; 6],
        partials: &mut Vec<Self>,
    ) -> Result<Self, CollectiveError> {
        let _ = partials;
        Self::collective_sum(communicator, local, local_flags)
    }
    /// Returns non-finite flags as `[NaN_re, +Inf_re, -Inf_re, NaN_im,
    /// +Inf_im, -Inf_im]`; real scalars use only the first three entries.
    fn nonfinite_flags(self) -> [u32; 6];
    /// Returns the absolute value used by the scaled norm algorithm.
    fn norm_abs(self) -> f64;

    /// Returns the scalar's Julia-like truth value for [`any`] and [`all`].
    fn truth(self) -> bool;
    /// Appends the exact scalar bits in a portable little-endian form.
    fn append_le_bits(self, bytes: &mut Vec<u8>);
}

/// A supported scalar for order-based global minimum and maximum.
///
/// Complex values intentionally do not implement this trait.
///
/// ```
/// use pencil_array::OrderedScalar;
///
/// fn nan<T: OrderedScalar>() -> T {
///     T::nan_value()
/// }
/// // Integers return an unused zero; floats return NaN.
/// assert_eq!(nan::<i32>(), 0);
/// assert_eq!(nan::<i64>(), 0);
/// assert!(nan::<f32>().is_nan());
/// assert!(nan::<f64>().is_nan());
/// ```
///
/// ```compile_fail
/// fn ordered<T: pencil_array::OrderedScalar>() {}
/// ordered::<num_complex::Complex64>();
/// ```
pub trait OrderedScalar: SupportedScalar + sealed::Ordered {
    /// Returns a NaN value for the explicit floating-point NaN policy.
    ///
    /// Integer implementations return an unused zero value because integers
    /// never set the global NaN flag.
    fn nan_value() -> Self;

    /// Returns a local min or max identity when `minimum` is true or false.
    fn local_extreme(values: &[Self], minimum: bool) -> Self;

    /// Performs the native MPI min or max reduction.
    fn collective_extreme<C: CommunicatorCollectives>(
        communicator: &C,
        local: Self,
        minimum: bool,
    ) -> Self {
        let mut result = local;
        let op = if minimum {
            SystemOperation::min()
        } else {
            SystemOperation::max()
        };
        all_reduce(
            communicator,
            slice::from_ref(&local),
            slice::from_mut(&mut result),
            op,
        );
        result
    }
}

/// A scalar with a global truth value for [`any`] and [`all`].
///
/// This includes the fixed numeric set, complex values, and `bool`. Arbitrary
/// input types can use [`any_by`] and [`all_by`] instead.
pub trait TruthValue: sealed::Truth + Copy + 'static {
    /// Returns whether one value is true for a global any/all operation.
    fn truth(self) -> bool;
}

fn reduce_sum_and_flags<T: Equivalence + Copy, C: CommunicatorCollectives>(
    communicator: &C,
    local: T,
    local_flags: [u32; 6],
) -> (T, [u32; 6]) {
    let mut result = local;
    all_reduce(
        communicator,
        slice::from_ref(&local),
        slice::from_mut(&mut result),
        SystemOperation::sum(),
    );
    (result, collective_flags(communicator, local_flags))
}

/// The verified checked-sum kernels of each integer scalar.
trait IntegerSumKernel: Sized {
    fn checked_step(acc: Self, value: Self) -> Option<Self>;
    fn checked_fold(values: &[Self]) -> Option<Self>;
}

impl IntegerSumKernel for i32 {
    #[inline]
    fn checked_step(acc: i32, value: i32) -> Option<i32> {
        scalar_kernel::checked_add_i32(acc, value)
    }
    #[inline]
    fn checked_fold(values: &[i32]) -> Option<i32> {
        scalar_kernel::checked_sum_i32(values)
    }
}

impl IntegerSumKernel for i64 {
    #[inline]
    fn checked_step(acc: i64, value: i64) -> Option<i64> {
        scalar_kernel::checked_add_i64(acc, value)
    }
    #[inline]
    fn checked_fold(values: &[i64]) -> Option<i64> {
        scalar_kernel::checked_sum_i64(values)
    }
}

macro_rules! impl_integer_scalar {
    ($($ty:ty),+ $(,)?) => {$(
        impl sealed::SumAccumulator<$ty> for IntSumAcc<$ty> {
            #[inline]
            fn new() -> Self {
                Self(Ok(0))
            }
            #[inline]
            fn push(&mut self, value: $ty) {
                if let Ok(sum) = &mut self.0 {
                    match <$ty as IntegerSumKernel>::checked_step(*sum, value) {
                        Some(next) => *sum = next,
                        None => self.0 = Err(CollectiveError::IntegerOverflow),
                    }
                }
            }
            #[inline]
            fn finish(self) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                (self.0, [0; 6])
            }
            #[inline]
            fn sum_slice(values: &[$ty]) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                (
                    <$ty as IntegerSumKernel>::checked_fold(values)
                        .ok_or(CollectiveError::IntegerOverflow),
                    [0; 6],
                )
            }
        }
        impl sealed::Scalar for $ty {
            type SumAcc = IntSumAcc<$ty>;
        }
        impl sealed::Ordered for $ty {}

        impl SupportedScalar for $ty {
            type Norm = f64;

            fn zero() -> Self { 0 }

            fn collective_sum<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                _local_flags: [u32; 6],
            ) -> Result<Self, CollectiveError> {
                integer_collective_sum(communicator, local)
            }

            fn prepare_collective_sum<C: CommunicatorCollectives>(
                communicator: &C,
            ) -> Result<Vec<Self>, CollectiveError> {
                prepare_integer_collective_sum(communicator)
            }

            fn collective_sum_prepared<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                _local_flags: [u32; 6],
                partials: &mut Vec<Self>,
            ) -> Result<Self, CollectiveError> {
                integer_collective_sum_prepared(communicator, local, partials)
            }

            fn nonfinite_flags(self) -> [u32; 6] {
                [0; 6]
            }

            fn norm_abs(self) -> f64 {
                (self as f64).abs()
            }

            fn truth(self) -> bool {
                self != 0
            }

            fn append_le_bits(self, bytes: &mut Vec<u8>) {
                bytes.extend_from_slice(&self.to_le_bytes());
            }
        }

        impl OrderedScalar for $ty {
            fn nan_value() -> Self { 0 }

            fn local_extreme(values: &[Self], minimum: bool) -> Self {
                let init = if minimum { <$ty>::MAX } else { <$ty>::MIN };
                values.iter().fold(init, |r, &v| if minimum { r.min(v) } else { r.max(v) })
            }
        }
    )+};
}

macro_rules! impl_float_scalar {
    ($ty:ty, $norm:ty) => {
        impl FloatSumAcc<$ty> {
            #[cold]
            #[inline(never)]
            fn record_nonfinite_slow(flags: &mut [u32; 6], value: $ty) {
                // All-NaN input lands here per element; merge only while the value's flag is clear.
                let slot = if value.is_nan() {
                    0
                } else if value > 0.0 {
                    1
                } else {
                    2
                };
                if flags[slot] == 0 {
                    *flags = merge_nonfinite_flags(*flags, value.nonfinite_flags());
                }
            }
        }

        impl sealed::SumAccumulator<$ty> for FloatSumAcc<$ty> {
            #[inline]
            fn new() -> Self {
                Self {
                    sum: 0.0,
                    flags: [0; 6],
                }
            }
            #[inline]
            fn push(&mut self, value: $ty) {
                self.sum += value;
                // Testing `value`, not the sum, keeps finite addends after a NaN or
                // infinite partial sum off the cold path.
                if !value.is_finite() {
                    Self::record_nonfinite_slow(&mut self.flags, value);
                }
            }
            #[inline]
            fn finish(self) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                (Ok(self.sum), self.flags)
            }
        }
        impl sealed::Scalar for $ty {
            type SumAcc = FloatSumAcc<$ty>;
        }
        impl sealed::Ordered for $ty {}

        impl SupportedScalar for $ty {
            type Norm = $norm;

            fn zero() -> Self {
                0.0
            }

            fn collective_sum<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                local_flags: [u32; 6],
            ) -> Result<Self, CollectiveError> {
                let (r, g) = reduce_sum_and_flags(communicator, local, local_flags);
                Ok(resolve_sum_component(r, g[0], g[1], g[2]))
            }

            fn nonfinite_flags(self) -> [u32; 6] {
                [
                    u32::from(self.is_nan()),
                    u32::from(self.is_infinite() && self.is_sign_positive()),
                    u32::from(self.is_infinite() && self.is_sign_negative()),
                    0,
                    0,
                    0,
                ]
            }

            fn norm_abs(self) -> f64 {
                (self as f64).abs()
            }

            fn truth(self) -> bool {
                self != 0.0
            }

            fn append_le_bits(self, bytes: &mut Vec<u8>) {
                bytes.extend_from_slice(&self.to_bits().to_le_bytes());
            }
        }

        impl OrderedScalar for $ty {
            fn nan_value() -> Self {
                <$ty>::NAN
            }

            fn local_extreme(values: &[Self], minimum: bool) -> Self {
                let init = if minimum {
                    <$ty>::INFINITY
                } else {
                    <$ty>::NEG_INFINITY
                };
                values
                    .iter()
                    .copied()
                    .filter(|v| !v.is_nan())
                    .fold(init, |r, v| if minimum { r.min(v) } else { r.max(v) })
            }
        }
    };
}

macro_rules! impl_complex_scalar {
    ($ty:ty, $real:ty, $norm:ty) => {
        impl sealed::SumAccumulator<$ty> for ComplexSumAcc<$real> {
            #[inline]
            fn new() -> Self {
                Self {
                    re: <FloatSumAcc<$real> as sealed::SumAccumulator<$real>>::new(),
                    im: <FloatSumAcc<$real> as sealed::SumAccumulator<$real>>::new(),
                }
            }
            #[inline]
            fn push(&mut self, value: $ty) {
                sealed::SumAccumulator::push(&mut self.re, value.re);
                sealed::SumAccumulator::push(&mut self.im, value.im);
            }
            #[inline]
            fn finish(self) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                let (re, rf) = sealed::SumAccumulator::finish(self.re);
                let (im, imf) = sealed::SumAccumulator::finish(self.im);
                let flags = [rf[0], rf[1], rf[2], imf[0], imf[1], imf[2]];
                let sum = re.and_then(|re| im.map(|im| <$ty>::new(re, im)));
                (sum, flags)
            }
        }
        impl sealed::Scalar for $ty {
            type SumAcc = ComplexSumAcc<$real>;
        }
        impl SupportedScalar for $ty {
            type Norm = $norm;

            fn zero() -> Self {
                <$ty>::new(0.0, 0.0)
            }

            fn collective_sum<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                local_flags: [u32; 6],
            ) -> Result<Self, CollectiveError> {
                let (r, g) = reduce_sum_and_flags(communicator, local, local_flags);
                let (re, im) = resolve_complex_sum(r.re, r.im, g);
                Ok(Self::new(re, im))
            }

            fn nonfinite_flags(self) -> [u32; 6] {
                let (re, im) = (self.re.nonfinite_flags(), self.im.nonfinite_flags());
                [re[0], re[1], re[2], im[0], im[1], im[2]]
            }

            fn norm_abs(self) -> f64 {
                f64::from(self.re).hypot(f64::from(self.im))
            }

            fn truth(self) -> bool {
                self.re != 0.0 || self.im != 0.0
            }

            fn append_le_bits(self, bytes: &mut Vec<u8>) {
                self.re.append_le_bits(bytes);
                self.im.append_le_bits(bytes);
            }
        }
    };
}

macro_rules! impl_scalar_truth {
    ($($ty:ty),+) => {$(
        impl sealed::Truth for $ty {}
        impl TruthValue for $ty {
            fn truth(self) -> bool {
                <Self as SupportedScalar>::truth(self)
            }
        }
    )+};
}

impl_integer_scalar!(i32, i64);
impl_float_scalar!(f32, f32);
impl_float_scalar!(f64, f64);
impl_complex_scalar!(Complex32, f32, f32);
impl_complex_scalar!(Complex64, f64, f64);
impl_scalar_truth!(i32, i64, f32, f64, Complex32, Complex64);

impl sealed::Truth for bool {}
impl TruthValue for bool {
    fn truth(self) -> bool {
        self
    }
}

/// Computes the replicated global sum of a view.
///
/// Integer additions are checked at every local and rank-partial fold step;
/// intermediate overflow returns an error even if the mathematical total fits.
/// Floating-point NaN wins globally. Opposite infinity signs produce NaN;
/// otherwise a single infinity sign is preserved. Complex components apply
/// those rules independently.
pub fn global_sum<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<T, CollectiveError>
where
    T: SupportedScalar,
{
    prepare_layout::<T, T, N, M>(view, OP_GLOBAL_SUM, 0, type_name::<()>())?;
    let communicator = view.pencil().topology().communicator();
    let (local, local_flags) = <T::SumAcc as sealed::SumAccumulator<T>>::sum_slice(view.as_slice());
    let value = agree_sum_result(communicator, local)?;
    T::collective_sum(communicator, value, local_flags)
}

/// Computes the replicated global minimum. `None` is returned for a globally
/// empty extra shape.
pub fn global_min<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<Option<T>, CollectiveError>
where
    T: OrderedScalar,
{
    mapped_extreme_layout(view, OP_GLOBAL_MIN, true, type_name::<()>(), |v| *v)
}

/// Computes the replicated global maximum. `None` is returned for a globally
/// empty extra shape.
pub fn global_max<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<Option<T>, CollectiveError>
where
    T: OrderedScalar,
{
    mapped_extreme_layout(view, OP_GLOBAL_MAX, false, type_name::<()>(), |v| *v)
}

/// Replicated scaled global L2 norm (NaN wins; any infinity yields `+Inf`).
/// Scales by the global max magnitude without forming unscaled intermediate squares.
pub fn l2_norm<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<T::Norm, CollectiveError>
where
    T: SupportedScalar,
{
    let global_count = prepare_layout::<T, T::Norm, N, M>(view, OP_L2_NORM, 0, type_name::<()>())?;
    let values = view.as_slice();
    let (flags, max) = values.iter().fold(([0u32; 6], 0.0_f64), |(f, m), &v| {
        (
            merge_nonfinite_flags(f, v.nonfinite_flags()),
            m.max(v.norm_abs()),
        )
    });
    Ok(finish_scaled_norm(
        view.pencil().topology().communicator(),
        flags,
        max,
        global_count,
        |g| {
            values.iter().fold(0.0_f64, |s, &v| {
                let r = v.norm_abs() / g;
                s + r * r
            })
        },
    ))
}

/// Computes global any using the fixed scalar truth rule.
pub fn any<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<bool, CollectiveError>
where
    T: TruthValue,
{
    by_truth_layout(view, OP_ANY, true, true, type_name::<()>(), |v| v.truth())
}

/// Computes global all using the fixed scalar truth rule.
pub fn all<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<bool, CollectiveError>
where
    T: TruthValue,
{
    by_truth_layout(view, OP_ALL, false, true, type_name::<()>(), |v| v.truth())
}

/// Global `any` after applying `predicate` under [`sum_by`]'s callback contract.
pub fn any_by<T, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    mut predicate: F,
) -> Result<bool, CollectiveError>
where
    F: FnMut(&T) -> bool,
{
    let wrapper = |value: &T| predicate(value);
    by_truth_layout(
        view,
        OP_ANY_BY,
        true,
        false,
        type_name_of_val(&wrapper),
        wrapper,
    )
}

/// Global `all` after applying `predicate` under [`sum_by`]'s callback contract.
pub fn all_by<T, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    mut predicate: F,
) -> Result<bool, CollectiveError>
where
    F: FnMut(&T) -> bool,
{
    let wrapper = |value: &T| predicate(value);
    by_truth_layout(
        view,
        OP_ALL_BY,
        false,
        false,
        type_name_of_val(&wrapper),
        wrapper,
    )
}

/// Computes a checked global sum after invoking `f` once per local value in
/// column-major order (revisiting broadcast dims in multi-input forms) with O(1)
/// accumulator state after collective preflight. Callbacks are local (no MPI
/// calls or panics; captured state is unchecked), and custom reducers must be
/// deterministic, associative, and neutral-compatible.
pub fn sum_by<T, U, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    mut f: F,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&T) -> U,
{
    let _ = prepare_layout::<T, U, N, M>(view, OP_SUM_BY, 0, type_name::<F>())?;
    let comm = view.pencil().topology().communicator();
    let mut sum = SumSession::new(comm)?;
    for value in view.as_slice() {
        sum.push(f(value));
    }
    sum.finish(comm)
}

/// Computes a global L2 norm after invoking `f` once per local input value.
/// Uses a one-pass scaled sum of squares, so the last bits can differ from
/// [`l2_norm`].
pub fn norm_by<T, U, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    mut f: F,
) -> Result<U::Norm, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&T) -> U,
{
    let global_count = prepare_layout::<T, U::Norm, N, M>(view, OP_NORM_BY, 0, type_name::<F>())?;
    let communicator = view.pencil().topology().communicator();
    let mut state = NormState::default();
    for value in view.as_slice() {
        state.push(f(value));
    }
    Ok(state.finish(communicator, global_count))
}

/// Checked global minimum of mapped values (`None` if empty; NaNs propagate; see [`sum_by`]).
pub fn min_by<T, U, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    f: F,
) -> Result<Option<U>, CollectiveError>
where
    U: OrderedScalar,
    F: FnMut(&T) -> U,
{
    mapped_extreme_layout(view, OP_MAPPED_MIN, true, type_name::<F>(), f)
}

/// Checked global maximum of mapped values (`None` if empty; NaNs propagate; see [`sum_by`]).
pub fn max_by<T, U, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    f: F,
) -> Result<Option<U>, CollectiveError>
where
    U: OrderedScalar,
    F: FnMut(&T) -> U,
{
    mapped_extreme_layout(view, OP_MAPPED_MAX, false, type_name::<F>(), f)
}

/// Checked global sum of mapped pairs (O(extra-rank) metadata, O(1) accumulator; see [`sum_by`]).
pub fn zip_sum_by<A, B, U, F, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    mut f: F,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&A, &B) -> U,
{
    let comm = left.pencil().topology().communicator();
    let plan = prepare_map_reduce2(left, right, U::zero(), type_name::<F>(), OP_ZIP_SUM_BY)?;
    let mut sum = SumSession::new(comm)?;
    for_each_pair(left, right, &plan, |a, b| sum.push(f(a, b)));
    sum.finish(comm)
}

/// Scaled global L2 norm of mapped pairs (O(extra-rank) metadata, O(1) accumulator; see [`sum_by`]).
pub fn zip_norm_by<A, B, U, F, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    mut f: F,
) -> Result<U::Norm, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&A, &B) -> U,
{
    let communicator = left.pencil().topology().communicator();
    let plan = prepare_map_reduce2(left, right, U::zero(), type_name::<F>(), OP_ZIP_NORM_BY)?;
    let mut state = NormState::default();
    for_each_pair(left, right, &plan, |a, b| state.push(f(a, b)));
    Ok(state.finish(communicator, plan.global_count))
}

macro_rules! for_each_fixed_plan {
    ($plan:expr, [$($view:expr),+], |$($elem:ident),+| $body:expr) => {{
        if $plan.spatial != 0 && $plan.extra != 0 {
            let ($($elem,)+) = ($($view.as_slice(),)+);
            let dims = [$($view.extra_shape().dimensions()),+];
            for linear in 0..$plan.extra {
                let mut it = broadcast_bases($plan, dims, linear).into_iter();
                let ($($elem,)+) = ($({
                    let b = it.next().unwrap();
                    &$elem[b..b + $plan.spatial]
                },)+);
                for k in 0..$plan.spatial {
                    $(let $elem = &$elem[k];)+
                    $body
                }
            }
        }
    }};
}

fn run_map_reduce<U: SupportedScalar, R: FnMut(U, U) -> U>(
    comm: &CartesianCommunicator,
    neutral: U,
    mut reduce: R,
    visit: impl FnOnce(&mut U, &mut R),
) -> Result<U, CollectiveError> {
    let partials = reserve_agreed_vec(comm, communicator_size(comm)?, Some(neutral))?;
    let mut local = neutral;
    visit(&mut local, &mut reduce);
    Ok(fold_rank_partials(comm, local, partials, neutral, reduce))
}

/// Maps three aligned views and folds mapped triples in rank order under [`sum_by`]'s callback contract.
pub fn map_reduce3<A, B, D, U, F, R, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    first: &PencilArrayView<'_, A, N, M>,
    second: &PencilArrayView<'_, B, N, M>,
    third: &PencilArrayView<'_, D, N, M>,
    neutral: U,
    mut map: F,
    reduce: R,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&A, &B, &D) -> U,
    R: FnMut(U, U) -> U,
{
    let plan = prepare_map_reduce3(
        communicator,
        first,
        second,
        third,
        neutral,
        type_name::<(F, R)>(),
    )?;
    run_map_reduce(communicator, neutral, reduce, |local, reduce| {
        for_each_fixed_plan!(&plan, [first, second, third], |a, b, d| {
            *local = reduce(*local, map(a, b, d))
        });
    })
}

/// Maps a non-empty homogeneous view slice (`map` must not retain its reusable slice)
/// and folds in rank order under [`sum_by`]'s callback contract.
pub fn map_reduce_many<T, U, F, R, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    inputs: &[PencilArrayView<'_, T, N, M>],
    neutral: U,
    mut map: F,
    mut reduce: R,
) -> Result<U, CollectiveError>
where
    T: 'static,
    U: SupportedScalar,
    F: FnMut(&[&T]) -> U,
    R: FnMut(U, U) -> U,
{
    let mut plan = prepare_map_reduce_many(
        communicator,
        inputs,
        neutral,
        type_name::<(F, R)>(),
        OP_MAP_REDUCE_MANY,
    )?;
    let (partials, mut refs) = reserve_partials_and_refs::<U, T, _>(
        communicator,
        communicator_size(communicator)?,
        neutral,
        inputs.len(),
    )?;
    let mut local = neutral;
    for_each_many(inputs, &mut plan, &mut refs, |values| {
        local = reduce(local, map(values))
    });
    Ok(fold_rank_partials(
        communicator,
        local,
        partials,
        neutral,
        reduce,
    ))
}

/// Sums values produced by mapping each tuple of homogeneous inputs.
/// Integer accumulation is checked; floating-point nonfinite policies match [`sum_by`].
/// Callbacks must have identical semantics on all ranks, must not call MPI or
/// panic. All preparation is agreed before mapping; callback panic has no
/// collective recovery guarantee.
pub fn sum_many_by<T, U, F, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    inputs: &[PencilArrayView<'_, T, N, M>],
    mut f: F,
) -> Result<U, CollectiveError>
where
    T: 'static,
    U: SupportedScalar,
    F: FnMut(&[&T]) -> U,
{
    let mut plan = prepare_map_reduce_many(
        communicator,
        inputs,
        U::zero(),
        type_name::<F>(),
        OP_SUM_MANY,
    )?;
    let mut sum = SumSession::new(communicator)?;
    let mut refs = prepare_many_refs(communicator, inputs.len())?;
    for_each_many(inputs, &mut plan, &mut refs, |values| sum.push(f(values)));
    sum.finish(communicator)
}

/// Computes a scaled norm after mapping each tuple of homogeneous inputs.
/// Uses the scaled and nonfinite policies of [`norm_by`]. The callback contract
/// and preflight guarantees are those of [`sum_many_by`].
/// The callback must not call MPI or panic; no recovery is guaranteed if it does.
pub fn norm_many_by<T, U, F, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    inputs: &[PencilArrayView<'_, T, N, M>],
    mut f: F,
) -> Result<U::Norm, CollectiveError>
where
    T: 'static,
    U: SupportedScalar,
    F: FnMut(&[&T]) -> U,
{
    let mut plan = prepare_map_reduce_many(
        communicator,
        inputs,
        U::zero(),
        type_name::<F>(),
        OP_NORM_MANY,
    )?;
    let mut refs = prepare_many_refs(communicator, inputs.len())?;
    let mut state = NormState::default();
    for_each_many(inputs, &mut plan, &mut refs, |values| state.push(f(values)));
    Ok(state.finish(communicator, plan.global_count))
}

/// Computes the minimum after mapping each tuple of homogeneous inputs.
/// Preserves [`min_by`]'s NaN policy and globally-empty `None` result.
/// The callback contract and preflight guarantees are those of [`sum_many_by`].
/// The callback must not call MPI or panic; no recovery is guaranteed if it does.
pub fn min_many_by<T, U, F, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    inputs: &[PencilArrayView<'_, T, N, M>],
    f: F,
) -> Result<Option<U>, CollectiveError>
where
    T: 'static,
    U: OrderedScalar,
    F: FnMut(&[&T]) -> U,
{
    mapped_extreme_many(communicator, inputs, OP_MIN_MANY, true, f)
}

/// Computes the maximum after mapping each tuple of homogeneous inputs.
/// Preserves [`max_by`]'s NaN policy and globally-empty `None` result.
/// The callback contract and preflight guarantees are those of [`sum_many_by`].
/// The callback must not call MPI or panic; no recovery is guaranteed if it does.
pub fn max_many_by<T, U, F, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    inputs: &[PencilArrayView<'_, T, N, M>],
    f: F,
) -> Result<Option<U>, CollectiveError>
where
    T: 'static,
    U: OrderedScalar,
    F: FnMut(&[&T]) -> U,
{
    mapped_extreme_many(communicator, inputs, OP_MAX_MANY, false, f)
}

fn mapped_extreme_many<T, U, F, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    inputs: &[PencilArrayView<'_, T, N, M>],
    operation: u64,
    minimum: bool,
    mut f: F,
) -> Result<Option<U>, CollectiveError>
where
    T: 'static,
    U: OrderedScalar,
    F: FnMut(&[&T]) -> U,
{
    let mut plan =
        prepare_map_reduce_many(communicator, inputs, U::zero(), type_name::<F>(), operation)?;
    let mut refs = prepare_many_refs(communicator, inputs.len())?;
    let mut state = ExtremeState::new(minimum);
    for_each_many(inputs, &mut plan, &mut refs, |values| state.push(f(values)));
    Ok(state.finish(communicator, plan.global_count))
}

/// Maps two aligned views and folds in rank order (O(extra-rank) metadata, O(P) partial storage/exchange; see [`sum_by`]).
pub fn map_reduce2<A, B, U, F, R, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    neutral: U,
    mut map: F,
    reduce: R,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&A, &B) -> U,
    R: FnMut(U, U) -> U,
{
    let plan = prepare_map_reduce2(left, right, neutral, type_name::<(F, R)>(), OP_MAP_REDUCE2)?;
    let comm = left.pencil().topology().communicator();
    run_map_reduce(comm, neutral, reduce, |local, reduce| {
        for_each_pair(left, right, &plan, |a, b| {
            *local = reduce(*local, map(a, b))
        });
    })
}

/// Gathers `view` (preserved) to `root` (`TryInto<usize>` Cartesian rank) in
/// logical global column-major order (`Ok(None)` on non-root ranks). Root
/// allocation and MPI counts are agreed before payload exchange on a duplicated
/// communicator context that isolates internal tags.
pub fn gather<T, R, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    root: R,
) -> Result<Option<Vec<T>>, CollectiveError>
where
    T: Copy + Equivalence,
    R: TryInto<usize> + Copy,
{
    gather_layout(view, root)
}

macro_rules! view_adapt {
    (ty $elem:ty, $n:ident, $m:ident) => {
        PencilArrayView<'_, $elem, $n, $m>
    };
    (ref $x:expr) => {
        $x
    };
}

macro_rules! array_adapt {
    (ty $elem:ty, $n:ident, $m:ident) => {
        PencilArray<$elem, $n, $m>
    };
    (ref $x:expr) => {
        &$x.view()
    };
}

macro_rules! reduction_methods {
    ($receiver:ty, $adapt:ident) => {
        impl<T, const N: usize, const M: usize> $receiver {
            /// See [`global_sum`].
            pub fn global_sum(&self) -> Result<T, CollectiveError>
            where
                T: SupportedScalar,
            {
                global_sum($adapt!(ref self))
            }

            /// See [`global_min`].
            pub fn global_min(&self) -> Result<Option<T>, CollectiveError>
            where
                T: OrderedScalar,
            {
                global_min($adapt!(ref self))
            }

            /// See [`global_max`].
            pub fn global_max(&self) -> Result<Option<T>, CollectiveError>
            where
                T: OrderedScalar,
            {
                global_max($adapt!(ref self))
            }

            /// See [`l2_norm`].
            pub fn l2_norm(&self) -> Result<T::Norm, CollectiveError>
            where
                T: SupportedScalar,
            {
                l2_norm($adapt!(ref self))
            }

            /// See [`any`].
            pub fn any(&self) -> Result<bool, CollectiveError>
            where
                T: TruthValue,
            {
                any($adapt!(ref self))
            }

            /// See [`all`].
            pub fn all(&self) -> Result<bool, CollectiveError>
            where
                T: TruthValue,
            {
                all($adapt!(ref self))
            }

            /// See [`any_by`].
            pub fn any_by<F>(&self, predicate: F) -> Result<bool, CollectiveError>
            where
                F: FnMut(&T) -> bool,
            {
                any_by($adapt!(ref self), predicate)
            }

            /// See [`all_by`].
            pub fn all_by<F>(&self, predicate: F) -> Result<bool, CollectiveError>
            where
                F: FnMut(&T) -> bool,
            {
                all_by($adapt!(ref self), predicate)
            }

            /// See [`sum_by`].
            pub fn sum_by<U, F>(&self, f: F) -> Result<U, CollectiveError>
            where
                U: SupportedScalar,
                F: FnMut(&T) -> U,
            {
                sum_by($adapt!(ref self), f)
            }

            /// See [`norm_by`].
            pub fn norm_by<U, F>(&self, f: F) -> Result<U::Norm, CollectiveError>
            where
                U: SupportedScalar,
                F: FnMut(&T) -> U,
            {
                norm_by($adapt!(ref self), f)
            }

            /// See [`min_by`].
            pub fn min_by<U, F>(&self, f: F) -> Result<Option<U>, CollectiveError>
            where
                U: OrderedScalar,
                F: FnMut(&T) -> U,
            {
                min_by($adapt!(ref self), f)
            }

            /// See [`max_by`].
            pub fn max_by<U, F>(&self, f: F) -> Result<Option<U>, CollectiveError>
            where
                U: OrderedScalar,
                F: FnMut(&T) -> U,
            {
                max_by($adapt!(ref self), f)
            }

            /// See [`gather`].
            pub fn gather<R>(&self, root: R) -> Result<Option<Vec<T>>, CollectiveError>
            where
                T: Copy + Equivalence,
                R: TryInto<usize> + Copy,
            {
                gather($adapt!(ref self), root)
            }

            /// See [`map_reduce3`].
            pub fn map_reduce3<B, D, U, F, R>(
                &self,
                second: &$adapt!(ty B, N, M),
                third: &$adapt!(ty D, N, M),
                neutral: U,
                map: F,
                reduce: R,
            ) -> Result<U, CollectiveError>
            where
                U: SupportedScalar,
                F: FnMut(&T, &B, &D) -> U,
                R: FnMut(U, U) -> U,
            {
                map_reduce3(
                    self.pencil().topology().communicator(),
                    $adapt!(ref self),
                    $adapt!(ref second),
                    $adapt!(ref third),
                    neutral,
                    map,
                    reduce,
                )
            }

            /// See [`map_reduce2`].
            pub fn map_reduce2<B, U, F, R>(
                &self,
                right: &$adapt!(ty B, N, M),
                neutral: U,
                map: F,
                reduce: R,
            ) -> Result<U, CollectiveError>
            where
                U: SupportedScalar,
                F: FnMut(&T, &B) -> U,
                R: FnMut(U, U) -> U,
            {
                map_reduce2($adapt!(ref self), $adapt!(ref right), neutral, map, reduce)
            }
        }
    };
}

reduction_methods!(PencilArrayView<'_, T, N, M>, view_adapt);
reduction_methods!(PencilArray<T, N, M>, array_adapt);

#[derive(Debug)]
struct MapPlan<const K: usize> {
    shape: Vec<usize>,
    strides: [Vec<usize>; K],
    output_strides: Vec<usize>,
    spatial: usize,
    extra: usize,
    global_count: usize,
}

#[derive(Debug)]
struct ManyPlan {
    shape: Vec<usize>,
    strides: Vec<Vec<usize>>,
    output_strides: Vec<usize>,
    spatial: usize,
    extra: usize,
    global_count: usize,
    /// Per-input base offset, reusing the input-count-sized length buffer.
    offsets: Vec<usize>,
}

fn combine_descriptors<U: SupportedScalar>(
    expected: usize,
    neutral: U,
    parts: impl IntoIterator<Item = (Result<Vec<u32>, ()>, Result<usize, ()>)>,
) -> Result<Vec<u32>, CollectiveError> {
    let mut out = reserved_vec(expected)?;
    for (words, len) in parts {
        let (Ok(words), Ok(len)) = (words, len) else {
            return Err(CollectiveError::PreparationFailed);
        };
        if words.len() != len {
            return Err(CollectiveError::PreparationFailed);
        }
        out.extend(words);
    }
    let mut bytes = reserved_vec(size_of::<U>())?;
    neutral.append_le_bits(&mut bytes);
    if bytes.len() != size_of::<U>() {
        return Err(CollectiveError::PreparationFailed);
    }
    for byte in bytes {
        out.extend(preflight_kernel::word_halves(u64::from(byte)));
    }
    (out.len() == expected)
        .then_some(out)
        .ok_or(CollectiveError::PreparationFailed)
}

fn prepare_broadcast_plan<const K: usize, const N: usize, const M: usize>(
    c: &CartesianCommunicator,
    pencil: &Pencil<N, M>,
    dims: [&[usize]; K],
    shape: Vec<usize>,
    map_stride_err_to_prep: bool,
) -> Result<MapPlan<K>, CollectiveError> {
    let extra = extra_count(&shape).ok();
    let skip_strides = if map_stride_err_to_prep {
        matches!(extra, None | Some(0))
    } else {
        extra == Some(0)
    };
    let strides = dims.map(|d| strides_or_empty(d, skip_strides));
    let output_strides = strides_or_empty(&shape, skip_strides);
    let ok = (!map_stride_err_to_prep || extra.is_some())
        && strides.iter().all(Result::is_ok)
        && output_strides.is_ok();
    if !collective_valid(c, ok) {
        if map_stride_err_to_prep {
            return Err(CollectiveError::PreparationFailed);
        }
        let err = strides
            .iter()
            .find_map(|r| r.as_ref().err())
            .or_else(|| output_strides.as_ref().err())
            .cloned();
        return Err(err.unwrap_or(CollectiveError::CollectivePreconditionFailed));
    }
    let global_count = extra
        .and_then(|e| layout_kernel::plan_counts(e, pencil.local_len(), pencil.global_len()).ok());
    if !collective_valid(c, global_count.is_some()) {
        return Err(CollectiveError::CountOverflow);
    }
    Ok(MapPlan {
        shape,
        strides: strides.map(Result::unwrap),
        output_strides: output_strides.unwrap(),
        spatial: pencil.local_len(),
        extra: extra.ok_or(CollectiveError::CountOverflow)?,
        global_count: global_count.ok_or(CollectiveError::CountOverflow)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_map_reduce_fixed<U: SupportedScalar, const K: usize, const N: usize, const M: usize>(
    c: &CartesianCommunicator,
    operation: u64,
    neutral: U,
    first_pencil: &Pencil<N, M>,
    pencils_valid: bool,
    dims: [&[usize]; K],
    lengths: [Result<usize, ()>; K],
    build_parts: impl FnOnce() -> [Result<Vec<u32>, ()>; K],
    map_err_to_common: bool,
) -> Result<MapPlan<K>, CollectiveError> {
    let expected = lengths.iter().all(Result::is_ok).then(|| {
        preflight_kernel::descriptor_total(size_of::<U>(), &lengths.map(|l| l.unwrap_or(0)))
    });
    agree_descriptor::<_, _, N, M>(c, operation, expected.flatten(), |expected| {
        combine_descriptors(expected?, neutral, build_parts().into_iter().zip(lengths)).ok()
    })?;
    let shape = dims[1..].iter().try_fold(None::<Vec<usize>>, |acc, &d| {
        let prev = acc.as_deref().unwrap_or(dims[0]);
        match broadcast_shape_dims(prev, d)? {
            Some(s) => Ok(Some(s)),
            None if dims.len() > 2 && acc.is_none() => {
                Err(CollectiveError::CollectivePreconditionFailed)
            }
            None => Ok(None),
        }
    });
    let shape = if map_err_to_common {
        if !collective_valid(c, shape.is_ok()) {
            return Err(CollectiveError::CollectivePreconditionFailed);
        }
        shape?
    } else {
        agree_preflight(c, shape, CollectiveError::CollectivePreconditionFailed)?
    };
    if !collective_valid(c, pencils_valid && shape.is_some()) {
        return Err(CollectiveError::CollectivePreconditionFailed);
    }
    prepare_broadcast_plan(c, first_pencil, dims, shape.unwrap(), map_err_to_common)
}

fn prepare_map_reduce3<A, B, D, U: SupportedScalar, const N: usize, const M: usize>(
    c: &CartesianCommunicator,
    a: &PencilArrayView<'_, A, N, M>,
    b: &PencilArrayView<'_, B, N, M>,
    d: &PencilArrayView<'_, D, N, M>,
    neutral: U,
    cb: &str,
) -> Result<MapPlan<3>, CollectiveError> {
    let pencils_valid = a.pencil().same_layout(b.pencil())
        && a.pencil().same_layout(d.pencil())
        && [a.pencil(), b.pencil(), d.pencil()]
            .into_iter()
            .all(|p| is_congruent(c, p.topology().communicator()));
    prepare_map_reduce_fixed(
        c,
        OP_MAP_REDUCE3,
        neutral,
        a.pencil(),
        pencils_valid,
        [
            a.extra_shape().dimensions(),
            b.extra_shape().dimensions(),
            d.extra_shape().dimensions(),
        ],
        [
            descriptor_len::<A, U, N, M>(a, cb),
            descriptor_len::<B, U, N, M>(b, cb),
            descriptor_len::<D, U, N, M>(d, cb),
        ],
        || {
            [
                build_descriptor::<A, U, N, M>(a, OP_MAP_REDUCE3, 0, cb),
                build_descriptor::<B, U, N, M>(b, OP_MAP_REDUCE3, 0, cb),
                build_descriptor::<D, U, N, M>(d, OP_MAP_REDUCE3, 0, cb),
            ]
        },
        true,
    )
}

fn is_congruent(c: &impl Communicator, other: &impl Communicator) -> bool {
    matches!(
        c.compare(other),
        CommunicatorRelation::Identical | CommunicatorRelation::Congruent
    )
}

fn reserved_vec<T>(elements: usize) -> Result<Vec<T>, CollectiveError> {
    try_reserve_vec(elements, |elements| CollectiveError::AllocationFailed {
        elements,
    })
}

fn strides_or_empty(dims: &[usize], skip: bool) -> Result<Vec<usize>, CollectiveError> {
    if skip {
        Ok(Vec::new())
    } else {
        strides_for_dims(dims)
    }
}

fn strides_for_dims(dims: &[usize]) -> Result<Vec<usize>, CollectiveError> {
    let mut out = reserved_vec(dims.len())?;
    out.resize(dims.len(), 0);
    match layout_kernel::write_strides(dims, &mut out) {
        Ok(()) => Ok(out),
        Err(LayoutKernelError::SizeOverflow) => Err(CollectiveError::CountOverflow),
        Err(_) => unreachable!("out was resized to dims.len()"),
    }
}

fn broadcast_bases<const K: usize>(
    plan: &MapPlan<K>,
    dims: [&[usize]; K],
    linear: usize,
) -> [usize; K] {
    let mut bases = [0usize; K];
    layout_kernel::block_bases(
        linear,
        plan.spatial,
        &plan.shape,
        &plan.output_strides,
        &FixedInputs {
            dims,
            strides: &plan.strides,
        },
        &mut bases,
    );
    bases
}

/// The inputs of a fixed-arity mapped reduction.
struct FixedInputs<'a, const K: usize> {
    dims: [&'a [usize]; K],
    strides: &'a [Vec<usize>; K],
}

impl<const K: usize> layout_kernel::BroadcastInputs for FixedInputs<'_, K> {
    fn dims(&self, input: usize) -> &[usize] {
        self.dims[input]
    }

    fn strides(&self, input: usize) -> &[usize] {
        &self.strides[input]
    }
}

/// The inputs of a slice mapped reduction.
struct ManyInputs<'a, 'v, T, const N: usize, const M: usize> {
    inputs: &'a [PencilArrayView<'v, T, N, M>],
    strides: &'a [Vec<usize>],
}

impl<T, const N: usize, const M: usize> layout_kernel::BroadcastInputs
    for ManyInputs<'_, '_, T, N, M>
{
    fn dims(&self, input: usize) -> &[usize] {
        self.inputs[input].extra_shape().dimensions()
    }

    fn strides(&self, input: usize) -> &[usize] {
        &self.strides[input]
    }
}

/// The inputs of a mapped reduction, each compared with the first.
struct ManyAlignment<'a, 'v, T, C, const N: usize, const M: usize> {
    communicator: &'a C,
    inputs: &'a [PencilArrayView<'v, T, N, M>],
}

impl<T, C: Communicator, const N: usize, const M: usize> layout_kernel::InputAlignment
    for ManyAlignment<'_, '_, T, C, N, M>
{
    fn aligned(&self, index: usize) -> bool {
        let pencil = self.inputs[index].pencil();
        pencil.same_layout(self.inputs[0].pencil())
            && is_congruent(self.communicator, pencil.topology().communicator())
    }
}

fn prepare_map_reduce_many<T, U, C, const N: usize, const M: usize>(
    c: &C,
    inputs: &[PencilArrayView<'_, T, N, M>],
    neutral: U,
    callback: &str,
    operation: u64,
) -> Result<ManyPlan, CollectiveError>
where
    T: 'static,
    U: SupportedScalar,
    C: CommunicatorCollectives,
{
    let header = [
        DESCRIPTOR_SCHEMA,
        operation,
        u64::try_from(N).unwrap_or(INVALID_WORD),
        u64::try_from(M).unwrap_or(INVALID_WORD),
        u64::try_from(inputs.len()).unwrap_or(INVALID_WORD),
    ];
    if !agree_header(c, header) {
        return Err(CollectiveError::CollectiveDescriptorMismatch);
    }
    let prepared = (|| {
        if inputs.is_empty() {
            return Err(CollectiveError::CollectivePreconditionFailed);
        }
        let mut lengths = reserved_vec(inputs.len())?;
        for input in inputs {
            lengths.push(
                descriptor_len::<T, U, N, M>(input, callback)
                    .map_err(|_| CollectiveError::CountOverflow)?,
            );
        }
        let expected = preflight_kernel::descriptor_total(size_of::<U>(), &lengths)
            .ok_or(CollectiveError::CountOverflow)?;
        let descriptor = combine_descriptors(
            expected,
            neutral,
            inputs.iter().zip(&lengths).map(|(input, &len)| {
                (
                    build_descriptor::<T, U, N, M>(input, operation, 0, callback),
                    Ok(len),
                )
            }),
        )?;
        let mut shape = reserved_vec(inputs[0].extra_shape().dimensions().len())?;
        shape.extend_from_slice(inputs[0].extra_shape().dimensions());
        for input in &inputs[1..] {
            if !layout_kernel::broadcast_shape_into(&mut shape, input.extra_shape().dimensions()) {
                return Err(CollectiveError::CollectivePreconditionFailed);
            }
        }
        let extra = extra_count(&shape)?;
        let (strides, output_strides) = if extra == 0 {
            (Vec::new(), Vec::new())
        } else {
            let mut strides = reserved_vec(inputs.len())?;
            for input in inputs {
                strides.push(strides_for_dims(input.extra_shape().dimensions())?);
            }
            (strides, strides_for_dims(&shape)?)
        };
        let spatial = inputs[0].pencil().local_len();
        let global_count =
            layout_kernel::plan_counts(extra, spatial, inputs[0].pencil().global_len())
                .map_err(|_| CollectiveError::CountOverflow)?;
        Ok((
            descriptor,
            expected,
            shape,
            strides,
            output_strides,
            spatial,
            extra,
            global_count,
            lengths,
        ))
    })();
    let expected = prepared.as_ref().ok().map(|p| p.1);
    let local = preflight_kernel::many_length_words(expected);
    let (mut paired, mut reduced) = ([0u64; 4], [0u64; 4]);
    expand_for_max(&local, &mut paired);
    all_reduce(c, &paired[..], &mut reduced[..], SystemOperation::max());
    let (mut min, mut max) = ([0u64; 2], [0u64; 2]);
    split_min_max(&reduced, &mut min, &mut max);
    match preflight_kernel::many_length_outcome(expected.is_some(), min, max) {
        ManyLengthOutcome::Proceed => {}
        ManyLengthOutcome::LocalFailed => {
            return Err(prepared.expect_err("local preparation failed"));
        }
        ManyLengthOutcome::PeerFailed => {
            return Err(CollectiveError::CollectivePreconditionFailed);
        }
        ManyLengthOutcome::LengthMismatch => {
            return Err(CollectiveError::CollectiveDescriptorMismatch);
        }
    }
    let (
        descriptor,
        expected,
        shape,
        strides,
        output_strides,
        spatial,
        extra,
        global_count,
        offsets,
    ) = prepared.expect("collective many preparation succeeded");
    collective_descriptor(c, Some(descriptor), Some(expected))?;
    let layout_ok = layout_kernel::all_aligned(
        &ManyAlignment {
            communicator: c,
            inputs,
        },
        inputs.len(),
    );
    if !collective_valid(c, layout_ok) {
        return Err(CollectiveError::CollectivePreconditionFailed);
    }
    Ok(ManyPlan {
        shape,
        strides,
        output_strides,
        spatial,
        extra,
        global_count,
        offsets,
    })
}

fn for_each_many<'v, T, F, const N: usize, const M: usize>(
    inputs: &'v [PencilArrayView<'v, T, N, M>],
    p: &mut ManyPlan,
    refs: &mut Vec<&'v T>,
    mut f: F,
) where
    F: FnMut(&[&T]),
{
    let spatial = p.spatial;
    if spatial == 0 {
        return;
    }
    macro_rules! fixed_zip {
        (@pat $p0:pat) => { $p0 };
        (@pat $p0:pat, $p1:pat $(, $pk:pat)*) => { fixed_zip!(@pat ($p0, $p1) $(, $pk)*) };
        (@zip $it:expr) => { $it };
        (@zip $it:expr, $e1:expr $(, $ek:expr)*) => { fixed_zip!(@zip $it.zip($e1) $(, $ek)*) };
        ($i0:ident : $idx0:literal $(, $ik:ident : $idxk:literal)*) => {{
            let $i0 = &$i0.as_slice()[p.offsets[$idx0]..p.offsets[$idx0] + spatial];
            $(let $ik = &$ik.as_slice()[p.offsets[$idxk]..p.offsets[$idxk] + spatial];)*
            for fixed_zip!(@pat $i0 $(, $ik)*) in fixed_zip!(@zip $i0.iter() $(, $ik)*) {
                f(&[$i0 $(, $ik)*]);
            }
        }};
    }
    let block_inputs = ManyInputs {
        inputs,
        strides: &p.strides,
    };
    for linear in 0..p.extra {
        layout_kernel::block_bases(
            linear,
            spatial,
            &p.shape,
            &p.output_strides,
            &block_inputs,
            &mut p.offsets,
        );
        match inputs {
            [i0] => fixed_zip!(i0: 0),
            [i0, i1] => fixed_zip!(i0: 0, i1: 1),
            [i0, i1, i2] => fixed_zip!(i0: 0, i1: 1, i2: 2),
            [i0, i1, i2, i3] => fixed_zip!(i0: 0, i1: 1, i2: 2, i3: 3),
            _ => {
                for k in 0..spatial {
                    refs.clear();
                    for (offset, input) in p.offsets.iter().zip(inputs) {
                        refs.push(&input.as_slice()[offset + k]);
                    }
                    f(refs);
                }
            }
        }
    }
}

fn communicator_size<C: CommunicatorCollectives>(
    communicator: &C,
) -> Result<usize, CollectiveError> {
    usize::try_from(communicator.size()).map_err(|_| CollectiveError::CountOverflow)
}

/// Reserves both vectors a collective operation needs under one allocation
/// agreement and fills each one that carries an initial value. A failed
/// reservation is reported in priority order; the peers that reserved locally
/// report the shared precondition failure.
fn reserve_agreed_vecs<A: Clone, B: Clone, C: CommunicatorCollectives>(
    communicator: &C,
    first: (usize, Option<A>),
    second: (usize, Option<B>),
) -> Result<(Vec<A>, Vec<B>), CollectiveError> {
    let mut first_values = Vec::new();
    let mut second_values = Vec::new();
    #[cfg(test)]
    let fail_first = crate::preflight::take_fail_next_collective_reserve();
    #[cfg(not(test))]
    let fail_first = false;
    let first_reserved = !fail_first && first_values.try_reserve_exact(first.0).is_ok();
    let second_reserved = second_values.try_reserve_exact(second.0).is_ok();
    if !collective_valid(communicator, first_reserved && second_reserved) {
        return Err(if !first_reserved {
            CollectiveError::AllocationFailed { elements: first.0 }
        } else if !second_reserved {
            CollectiveError::AllocationFailed { elements: second.0 }
        } else {
            CollectiveError::CollectivePreconditionFailed
        });
    }
    if let Some(init) = first.1 {
        first_values.resize(first.0, init);
    }
    if let Some(init) = second.1 {
        second_values.resize(second.0, init);
    }
    Ok((first_values, second_values))
}

/// Reserves `len` slots, agrees the reservation across `communicator`, and
/// optionally fills the vector with `init`. The single agreement is the caller's
/// only allocation collective.
fn reserve_agreed_vec<T: Clone, C: CommunicatorCollectives>(
    communicator: &C,
    len: usize,
    init: Option<T>,
) -> Result<Vec<T>, CollectiveError> {
    reserve_agreed_vecs::<T, (), _>(communicator, (len, init), (0, None)).map(|(values, _)| values)
}

/// Reserves the rank partials and the scratch reference vector with one
/// agreement. The partials are filled; the references keep zero length.
fn reserve_partials_and_refs<'v, U: Clone, T, C: CommunicatorCollectives>(
    communicator: &C,
    size: usize,
    neutral: U,
    ref_count: usize,
) -> Result<(Vec<U>, Vec<&'v T>), CollectiveError> {
    reserve_agreed_vecs::<U, &'v T, _>(communicator, (size, Some(neutral)), (ref_count, None))
}

/// Gathers one partial per rank and folds the partials in rank order.
fn fold_rank_partials<T, R, C>(
    communicator: &C,
    local: T,
    mut partials: Vec<T>,
    neutral: T,
    reduce: R,
) -> T
where
    T: SupportedScalar,
    R: FnMut(T, T) -> T,
    C: CommunicatorCollectives,
{
    all_gather(communicator, &local, &mut partials[..]);
    partials.into_iter().fold(neutral, reduce)
}

fn prepare_many_refs<'v, T, C: CommunicatorCollectives>(
    communicator: &C,
    input_count: usize,
) -> Result<Vec<&'v T>, CollectiveError> {
    reserve_agreed_vec(communicator, input_count, None::<&'v T>)
}

fn prepare_map_reduce2<A, B, U: SupportedScalar, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    neutral: U,
    cb: &str,
    operation: u64,
) -> Result<MapPlan<2>, CollectiveError> {
    prepare_map_reduce_fixed(
        left.pencil().topology().communicator(),
        operation,
        neutral,
        left.pencil(),
        left.pencil().same_layout(right.pencil()),
        [
            left.extra_shape().dimensions(),
            right.extra_shape().dimensions(),
        ],
        [
            descriptor_len::<A, U, N, M>(left, cb),
            descriptor_len::<B, U, N, M>(right, cb),
        ],
        || {
            [
                build_descriptor::<A, U, N, M>(left, operation, 0, cb),
                build_descriptor::<B, U, N, M>(right, operation, 0, cb),
            ]
        },
        false,
    )
}

fn broadcast_shape_dims(
    left: &[usize],
    right: &[usize],
) -> Result<Option<Vec<usize>>, CollectiveError> {
    if left.len() != right.len() {
        return Ok(None);
    }
    let mut shape = reserved_vec(left.len())?;
    shape.extend_from_slice(left);
    Ok(layout_kernel::broadcast_shape_into(&mut shape, right).then_some(shape))
}

fn extra_count(shape: &[usize]) -> Result<usize, CollectiveError> {
    checked_product(shape).map_err(|_| CollectiveError::CountOverflow)
}

fn for_each_pair<A, B, F: FnMut(&A, &B), const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    plan: &MapPlan<2>,
    mut f: F,
) {
    for_each_fixed_plan!(plan, [left, right], |a, b| f(a, b));
}

fn by_truth_layout<T, F: FnMut(&T) -> bool, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    operation: u64,
    is_any: bool,
    short_circuit: bool,
    callback_name: &str,
    mut predicate: F,
) -> Result<bool, CollectiveError> {
    let _ = prepare_layout::<T, bool, N, M>(view, operation, 0, callback_name)?;
    let mut iter = view.as_slice().iter();
    let local = match (short_circuit, is_any) {
        (true, true) => iter.any(&mut predicate),
        (true, false) => iter.all(&mut predicate),
        (false, true) => iter.fold(false, |acc, v| acc | predicate(v)),
        (false, false) => iter.fold(true, |acc, v| acc & predicate(v)),
    };
    let op = if is_any {
        SystemOperation::max()
    } else {
        SystemOperation::min()
    };
    let local_word = array_control_kernel::truth_word(local);
    let mut result = 0i32;
    all_reduce(
        view.pencil().topology().communicator(),
        slice::from_ref(&local_word),
        slice::from_mut(&mut result),
        op,
    );
    Ok(array_control_kernel::truth_from_word(result))
}

struct ExtremeState<U> {
    local: U,
    flags: [u32; 6],
    minimum: bool,
}

impl<U: OrderedScalar> ExtremeState<U> {
    fn new(minimum: bool) -> Self {
        Self {
            local: U::local_extreme(&[], minimum),
            flags: [0; 6],
            minimum,
        }
    }

    fn push(&mut self, value: U) {
        self.local = U::local_extreme(&[self.local, value], self.minimum);
        self.flags = merge_nonfinite_flags(self.flags, value.nonfinite_flags());
    }

    fn finish<C: CommunicatorCollectives>(self, comm: &C, global_count: usize) -> Option<U> {
        let result = U::collective_extreme(comm, self.local, self.minimum);
        let flags = collective_flags(comm, self.flags);
        match array_control_kernel::extreme_outcome(global_count, flags[0]) {
            ExtremeOutcome::Empty => None,
            ExtremeOutcome::Nan => Some(U::nan_value()),
            ExtremeOutcome::UseReduced => Some(result),
        }
    }
}

fn mapped_extreme_layout<T, U: OrderedScalar, F: FnMut(&T) -> U, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    operation: u64,
    minimum: bool,
    callback_name: &str,
    mut f: F,
) -> Result<Option<U>, CollectiveError> {
    let global_count = prepare_layout::<T, U, N, M>(view, operation, 0, callback_name)?;
    let mut state = ExtremeState::new(minimum);
    for value in view.as_slice() {
        state.push(f(value));
    }
    Ok(state.finish(view.pencil().topology().communicator(), global_count))
}

struct SumSession<U: SupportedScalar> {
    partials: Vec<U>,
    acc: U::SumAcc,
}

impl<U: SupportedScalar> SumSession<U> {
    fn new<C: CommunicatorCollectives>(comm: &C) -> Result<Self, CollectiveError> {
        Ok(Self {
            partials: U::prepare_collective_sum(comm)?,
            acc: sealed::SumAccumulator::new(),
        })
    }

    fn push(&mut self, value: U) {
        sealed::SumAccumulator::push(&mut self.acc, value);
    }

    fn finish<C: CommunicatorCollectives>(mut self, comm: &C) -> Result<U, CollectiveError> {
        let (local, flags) = sealed::SumAccumulator::finish(self.acc);
        let value = agree_sum_result(comm, local)?;
        U::collective_sum_prepared(comm, value, flags, &mut self.partials)
    }
}

fn agree_sum_result<T, C: CommunicatorCollectives>(
    communicator: &C,
    local: Result<T, CollectiveError>,
) -> Result<T, CollectiveError> {
    let local_overflow = matches!(local.as_ref().err(), Some(CollectiveError::IntegerOverflow));
    if !collective_valid(communicator, local.is_ok()) {
        let local_word = i32::from(local_overflow);
        let mut global_overflow = 0i32;
        all_reduce(
            communicator,
            slice::from_ref(&local_word),
            slice::from_mut(&mut global_overflow),
            SystemOperation::max(),
        );
        return Err(if global_overflow != 0 {
            CollectiveError::IntegerOverflow
        } else {
            local
                .err()
                .unwrap_or(CollectiveError::CollectivePreconditionFailed)
        });
    }
    local
}

#[derive(Default)]
struct NormState {
    scale: f64,
    ssq: f64,
    flags: [u32; 6],
}

impl NormState {
    fn push<T: SupportedScalar>(&mut self, value: T) {
        let a = value.norm_abs();
        if !a.is_finite() {
            // A NaN or infinite component makes `a` non-finite, so a finite `a` adds no flag.
            self.flags = merge_nonfinite_flags(self.flags, value.nonfinite_flags());
            if a.is_infinite() {
                self.scale = f64::INFINITY;
            }
            return;
        }
        if a == 0.0 || self.scale.is_infinite() {
            return;
        }
        if a > self.scale {
            // Keep scale^2 * ssq equal to the running sum of squares without
            // squaring values that may overflow or underflow.
            let ratio = self.scale / a;
            self.ssq = 1.0 + (self.ssq * ratio) * ratio;
            self.scale = a;
        } else {
            let ratio = a / self.scale;
            self.ssq += ratio * ratio;
        }
    }

    fn finish<R: NormOutput, C: CommunicatorCollectives>(
        self,
        communicator: &C,
        global_count: usize,
    ) -> R {
        finish_scaled_norm(communicator, self.flags, self.scale, global_count, |g| {
            let r = self.scale / g;
            (self.ssq * r) * r
        })
    }
}

fn finish_scaled_norm<R: NormOutput, C: CommunicatorCollectives>(
    communicator: &C,
    local_flags: [u32; 6],
    local_scale: f64,
    global_count: usize,
    local_scaled: impl FnOnce(f64) -> f64,
) -> R {
    let flags = collective_flags(communicator, local_flags);
    if array_control_kernel::norm_is_nan(flags) {
        return R::from_f64(f64::NAN);
    }
    let mut global_scale = 0.0_f64;
    all_reduce(
        communicator,
        slice::from_ref(&local_scale),
        slice::from_mut(&mut global_scale),
        SystemOperation::max(),
    );
    match array_control_kernel::norm_edge(
        flags,
        global_scale.is_infinite(),
        global_scale == 0.0,
        global_count,
    ) {
        NormEdgeOutcome::PosInf => return R::from_f64(f64::INFINITY),
        NormEdgeOutcome::Zero => return R::from_f64(0.0),
        NormEdgeOutcome::Scaled => {}
    }
    let local_ssq = local_scaled(global_scale);
    let mut global_ssq = 0.0_f64;
    all_reduce(
        communicator,
        slice::from_ref(&local_ssq),
        slice::from_mut(&mut global_ssq),
        SystemOperation::sum(),
    );
    R::from_f64(global_scale * global_ssq.sqrt())
}

fn prepare_layout<T, U, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    operation: u64,
    root_word: u64,
    callback_name: &str,
) -> Result<usize, CollectiveError> {
    let communicator = view.pencil().topology().communicator();
    agree_descriptor::<_, _, N, M>(
        communicator,
        operation,
        descriptor_len::<T, U, N, M>(view, callback_name).ok(),
        |expected_len| {
            expected_len.and_then(|_| {
                build_descriptor::<T, U, N, M>(view, operation, root_word, callback_name).ok()
            })
        },
    )?;

    let global_count = preflight_kernel::global_count(
        view.extra_shape().element_count(),
        view.pencil().global_len(),
    )
    .ok_or(CollectiveError::CountOverflow);
    agree_preflight(
        communicator,
        global_count,
        CollectiveError::CollectivePreconditionFailed,
    )
}

fn descriptor_len<T, U, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    callback_name: &str,
) -> Result<usize, ()> {
    preflight_kernel::layout_descriptor_len(
        N,
        M,
        N,
        view.extra_shape().dimensions().len(),
        M,
        [
            type_name::<T>().len(),
            type_name::<U>().len(),
            callback_name.len(),
        ],
    )
    .ok_or(())
}

fn build_descriptor<T, U, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    operation: u64,
    root_word: u64,
    callback_name: &str,
) -> Result<Vec<u32>, ()> {
    let length = descriptor_len::<T, U, N, M>(view, callback_name)?;
    let mut out = try_reserve_vec(length, |_| ())?;
    out.resize(length, 0);
    let pencil = view.pencil();
    preflight_kernel::fill_layout_descriptor(
        pencil.global_shape(),
        &pencil.decomposition().map(|a| a.index()),
        &pencil.permutation().axes().map(|a| a.index()),
        view.extra_shape().dimensions(),
        pencil.topology().process_grid(),
        operation,
        root_word,
        [
            size_of::<T>(),
            align_of::<T>(),
            size_of::<U>(),
            align_of::<U>(),
        ],
        type_name::<T>().as_bytes(),
        type_name::<U>().as_bytes(),
        callback_name.as_bytes(),
        &mut out,
    )
    .map_err(|_| ())?;
    Ok(out)
}

fn collective_descriptor<C: CommunicatorCollectives>(
    communicator: &C,
    descriptor: Option<Vec<u32>>,
    expected_len: Option<usize>,
) -> Result<Vec<u32>, CollectiveError> {
    let zero_buf = |len| {
        let mut v = try_reserve_vec(len, |_| ()).ok()?;
        v.resize(len, 0u32);
        Some(v)
    };
    let buffers = descriptor
        .filter(|w| preflight_kernel::descriptor_ready(w.len(), expected_len))
        .and_then(|w| {
            let len = w.len();
            Some((w, zero_buf(len)?, zero_buf(len)?))
        });
    let (words, mut minimum, mut maximum) = agree_preflight(
        communicator,
        buffers.ok_or(CollectiveError::PreparationFailed),
        CollectiveError::PreparationFailed,
    )?;
    all_reduce(communicator, &words, &mut minimum, SystemOperation::min());
    all_reduce(communicator, &words, &mut maximum, SystemOperation::max());
    preflight_kernel::slices_equal_u32(&minimum, &maximum)
        .then_some(words)
        .ok_or(CollectiveError::CollectiveDescriptorMismatch)
}

/// Agrees on one five-word header carrying the expected descriptor length,
/// then builds and compares the combined descriptor. The descriptor is built
/// only after the header is agreed, so a rank-set length mismatch is rejected
/// before any variable-length collective.
fn agree_descriptor<C, F, const N: usize, const M: usize>(
    communicator: &C,
    operation: u64,
    expected: Option<usize>,
    prepare: F,
) -> Result<(), CollectiveError>
where
    C: CommunicatorCollectives,
    F: FnOnce(Option<usize>) -> Option<Vec<u32>>,
{
    if !agree_header(
        communicator,
        preflight_kernel::descriptor_header(operation, N, M, expected),
    ) {
        return Err(CollectiveError::CollectiveDescriptorMismatch);
    }
    collective_descriptor(communicator, prepare(expected), expected)?;
    Ok(())
}

fn collective_flags<C: CommunicatorCollectives>(communicator: &C, local: [u32; 6]) -> [u32; 6] {
    let mut global = [0u32; 6];
    all_reduce(
        communicator,
        &local[..],
        &mut global[..],
        SystemOperation::max(),
    );
    global
}

trait FloatNonFinite: Copy {
    const POS_INF: Self;
    const NEG_INF: Self;
    const NAN_VAL: Self;
}

impl FloatNonFinite for f32 {
    const POS_INF: Self = f32::INFINITY;
    const NEG_INF: Self = f32::NEG_INFINITY;
    const NAN_VAL: Self = f32::NAN;
}

impl FloatNonFinite for f64 {
    const POS_INF: Self = f64::INFINITY;
    const NEG_INF: Self = f64::NEG_INFINITY;
    const NAN_VAL: Self = f64::NAN;
}

#[inline]
fn resolve_sum_component<T: FloatNonFinite>(value: T, nan: u32, positive: u32, negative: u32) -> T {
    match resolve_sum_nonfinite(nan, positive, negative) {
        SumNonFiniteOutcome::UseReduced => value,
        SumNonFiniteOutcome::PosInf => T::POS_INF,
        SumNonFiniteOutcome::NegInf => T::NEG_INF,
        SumNonFiniteOutcome::Nan => T::NAN_VAL,
    }
}

#[inline]
fn resolve_complex_sum<T: FloatNonFinite>(re: T, im: T, flags: [u32; 6]) -> (T, T) {
    (
        resolve_sum_component(re, flags[0], flags[1], flags[2]),
        resolve_sum_component(im, flags[3], flags[4], flags[5]),
    )
}

fn prepare_integer_collective_sum<T: SupportedScalar, C: CommunicatorCollectives>(
    communicator: &C,
) -> Result<Vec<T>, CollectiveError> {
    reserve_agreed_vec(
        communicator,
        communicator_size(communicator)?,
        Some(T::zero()),
    )
}

fn integer_collective_sum<T: SupportedScalar, C: CommunicatorCollectives>(
    communicator: &C,
    local: T,
) -> Result<T, CollectiveError> {
    let mut partials = prepare_integer_collective_sum(communicator)?;
    integer_collective_sum_prepared(communicator, local, &mut partials)
}

fn integer_collective_sum_prepared<T: SupportedScalar, C: CommunicatorCollectives>(
    communicator: &C,
    local: T,
    partials: &mut [T],
) -> Result<T, CollectiveError> {
    // ponytail: one checked scalar partial per rank is the deliberate O(P)
    // ceiling; a custom MPI integer operation would not provide the required
    // identical rank-order overflow result.
    all_gather(communicator, &local, partials);
    T::local_sum(partials)
}

#[inline]
fn duplicate_gather_communicator(
    communicator: &CartesianCommunicator,
) -> mpi::topology::SimpleCommunicator {
    #[cfg(test)]
    {
        use mpi::raw::AsRaw;
        crate::preflight::record_protocol_wire_call(
            "Comm_dup",
            "-",
            "-",
            Some(0),
            communicator.as_raw(),
        );
    }
    communicator.duplicate()
}

#[inline]
fn send_gather_seed<T: Equivalence>(
    gather_communicator: &mpi::topology::SimpleCommunicator,
    _parent: &CartesianCommunicator,
    dst_rank: i32,
    seed: &T,
) {
    #[cfg(test)]
    {
        use mpi::raw::AsRaw;
        GATHER_P2P_TRACE.with(|trace| {
            trace.borrow_mut().push((
                "SEND",
                dst_rank,
                GATHER_SEED_TAG,
                1,
                gather_communicator.as_raw() != _parent.as_raw(),
            ));
        });
    }
    gather_communicator
        .process_at_rank(dst_rank)
        .send_with_tag(seed, GATHER_SEED_TAG);
}

#[inline]
fn receive_gather_seed<T: Equivalence>(
    gather_communicator: &mpi::topology::SimpleCommunicator,
    _parent: &CartesianCommunicator,
    src_rank: i32,
) -> T {
    #[cfg(test)]
    {
        use mpi::raw::AsRaw;
        GATHER_P2P_TRACE.with(|trace| {
            trace.borrow_mut().push((
                "RECV",
                src_rank,
                GATHER_SEED_TAG,
                1,
                gather_communicator.as_raw() != _parent.as_raw(),
            ));
        });
    }
    gather_communicator
        .process_at_rank(src_rank)
        .receive_with_tag::<T>(GATHER_SEED_TAG)
        .0
}

#[inline]
fn send_gather_payload<T: Equivalence>(
    gather_communicator: &mpi::topology::SimpleCommunicator,
    _parent: &CartesianCommunicator,
    dst_rank: i32,
    payload: &[T],
) {
    #[cfg(test)]
    {
        use mpi::raw::AsRaw;
        GATHER_P2P_TRACE.with(|trace| {
            trace.borrow_mut().push((
                "SEND",
                dst_rank,
                GATHER_PAYLOAD_TAG,
                payload.len(),
                gather_communicator.as_raw() != _parent.as_raw(),
            ));
        });
    }
    gather_communicator
        .process_at_rank(dst_rank)
        .send_with_tag(payload, GATHER_PAYLOAD_TAG);
}

#[inline]
fn receive_gather_payload<T: Equivalence>(
    gather_communicator: &mpi::topology::SimpleCommunicator,
    _parent: &CartesianCommunicator,
    src_rank: i32,
    scratch_block: &mut [T],
) {
    #[cfg(test)]
    {
        use mpi::raw::AsRaw;
        GATHER_P2P_TRACE.with(|trace| {
            trace.borrow_mut().push((
                "RECV",
                src_rank,
                GATHER_PAYLOAD_TAG,
                scratch_block.len(),
                gather_communicator.as_raw() != _parent.as_raw(),
            ));
        });
    }
    gather_communicator
        .process_at_rank(src_rank)
        .receive_into_with_tag(scratch_block, GATHER_PAYLOAD_TAG);
}

fn gather_layout<T, R, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    root: R,
) -> Result<Option<Vec<T>>, CollectiveError>
where
    T: Copy + Equivalence,
    R: TryInto<usize> + Copy,
{
    let communicator = view.pencil().topology().communicator();
    let parsed_root = root.try_into().ok();
    let root_word = parsed_root.map_or(INVALID_WORD, |value| value as u64);
    let global_count = prepare_layout::<T, T, N, M>(view, OP_GATHER, root_word, type_name::<()>())?;
    let size = view.pencil().topology().size();
    let (root, _) = agree_preflight(
        communicator,
        parsed_root
            .and_then(|r| {
                let rank = i32::try_from(r).ok()?;
                (rank >= 0 && rank < communicator.size()).then_some((r, rank))
            })
            .ok_or_else(|| CollectiveError::RootOutOfBounds {
                root: parsed_root
                    .and_then(|v| i64::try_from(v).ok())
                    .unwrap_or(-1),
                size,
            }),
        CollectiveError::CollectivePreconditionFailed,
    )?;
    if size_of::<T>() == 0 {
        agree_preflight(
            communicator,
            Err::<(), _>(CollectiveError::ZeroSizedTypeUnsupported),
            CollectiveError::ZeroSizedTypeUnsupported,
        )?;
    }
    #[cfg(test)]
    let metadata_local = if take_fail_gather_stage("metadata") {
        Err(CollectiveError::PreparationFailed)
    } else {
        build_gather_metadata(view, global_count)
    };
    #[cfg(not(test))]
    let metadata_local = build_gather_metadata(view, global_count);
    let metadata = agree_preflight(
        communicator,
        metadata_local,
        CollectiveError::CollectivePreconditionFailed,
    )?;

    let rank = usize::try_from(communicator.rank()).ok();
    let local_first = rank
        .map(|rank| array_control_kernel::local_first(view.len(), rank, size))
        .and_then(|v| u64::try_from(v).ok());
    let local = rank
        .zip(u64::try_from(view.len()).ok())
        .zip(local_first)
        .filter(|_| Count::try_from(view.len()).is_ok())
        .ok_or(CollectiveError::CountOverflow);
    #[cfg(test)]
    let local = if take_fail_gather_stage("count") {
        Err(CollectiveError::CountOverflow)
    } else {
        local
    };
    let ((rank, local_count), local_first) = agree_preflight(
        communicator,
        local,
        CollectiveError::CollectivePreconditionFailed,
    )?;
    let (mut maximum_count, mut first_nonempty) = (0u64, 0u64);
    all_reduce(
        communicator,
        slice::from_ref(&local_count),
        slice::from_mut(&mut maximum_count),
        SystemOperation::max(),
    );
    all_reduce(
        communicator,
        slice::from_ref(&local_first),
        slice::from_mut(&mut first_nonempty),
        SystemOperation::min(),
    );
    // The shared layout determines every block count. Even a local discrepancy
    // must reach the same final agreement as a failed root allocation.
    let consistent = usize::try_from(maximum_count).ok() == Some(metadata.maximum_count)
        && usize::try_from(first_nonempty).ok() == Some(metadata.first_nonempty);
    let root_buffers = if !consistent {
        Err(CollectiveError::CollectivePreconditionFailed)
    } else if rank == root {
        #[cfg(test)]
        let alloc_len = if FAIL_NEXT_GATHER_ALLOC.with(|flag| flag.replace(false)) {
            usize::MAX
        } else {
            global_count
        };
        #[cfg(not(test))]
        let alloc_len = global_count;
        #[cfg(test)]
        let scratch_len = if take_fail_gather_stage("scratch_alloc") {
            usize::MAX
        } else {
            metadata.maximum_count
        };
        #[cfg(not(test))]
        let scratch_len = metadata.maximum_count;
        reserved_vec(alloc_len).and_then(|global| Ok(Some((global, reserved_vec(scratch_len)?))))
    } else {
        Ok(None)
    };
    let mut root_buffers = agree_preflight(
        communicator,
        root_buffers,
        CollectiveError::CollectivePreconditionFailed,
    )?;

    let gather_communicator = duplicate_gather_communicator(communicator);
    let first_rank = array_control_kernel::gather_first_rank(metadata.first_nonempty, size, root);
    let need_seed = array_control_kernel::gather_need_seed(first_rank, root);
    let mut seed_sent = false;
    if let GatherMessage::Seed { root: dst, .. } = array_control_kernel::gather_send_message(
        rank,
        first_rank,
        root,
        need_seed,
        seed_sent,
        view.len(),
    ) {
        let dst_rank = i32::try_from(dst).expect("rank fits MPI");
        send_gather_seed(
            &gather_communicator,
            communicator,
            dst_rank,
            &view.as_slice()[0],
        );
        seed_sent = true;
    }

    if rank == root {
        let (global, scratch) = root_buffers
            .as_mut()
            .expect("root allocation agreement created root buffers");
        if global_count != 0 {
            let seed = match array_control_kernel::gather_receive_message(
                first_rank,
                first_rank,
                root,
                need_seed,
                seed_sent,
                metadata.blocks[first_rank].count,
            ) {
                GatherMessage::Seed { sender, .. } => {
                    seed_sent = true;
                    let src_rank = i32::try_from(sender).expect("rank fits MPI");
                    receive_gather_seed::<T>(&gather_communicator, communicator, src_rank)
                }
                GatherMessage::Payload { .. } => view.as_slice()[0],
            };
            global.resize_with(global_count, || seed);
            scratch.resize_with(metadata.maximum_count, || seed);
        }

        let pencil = view.pencil();
        let axes: [usize; N] = std::array::from_fn(|m| pencil.permutation().axes()[m].index());
        let mut coords = [0usize; N];
        for (source_rank, block) in metadata.blocks.iter().enumerate().take(size) {
            let physical = if source_rank == root {
                view.as_slice()
            } else {
                let GatherMessage::Payload { sender, count, .. } =
                    array_control_kernel::gather_receive_message(
                        source_rank,
                        first_rank,
                        root,
                        need_seed,
                        seed_sent,
                        block.count,
                    )
                else {
                    unreachable!("seed already received before payload loop")
                };
                let src_rank = i32::try_from(sender).expect("rank fits MPI");
                let scratch_block = &mut scratch[..count];
                receive_gather_payload(&gather_communicator, communicator, src_rank, scratch_block);
                &*scratch_block
            };
            let Ok(()) = layout_kernel::unpack_block(
                global,
                physical,
                &block.starts,
                &block.extents,
                &axes,
                pencil.global_shape(),
                &mut coords,
            ) else {
                unreachable!("every gather block lies inside the global shape")
            };
        }
        Ok(Some(std::mem::take(global)))
    } else {
        if rank < size {
            let GatherMessage::Payload {
                root: dst, count, ..
            } = array_control_kernel::gather_send_message(
                rank,
                first_rank,
                root,
                need_seed,
                seed_sent,
                view.len(),
            )
            else {
                unreachable!("seed already sent before payload send")
            };
            let dst_rank = i32::try_from(dst).expect("rank fits MPI");
            send_gather_payload(
                &gather_communicator,
                communicator,
                dst_rank,
                &view.as_slice()[..count],
            );
        }
        Ok(None)
    }
}

#[derive(Debug)]
struct GatherBlock<const N: usize> {
    starts: [usize; N],
    extents: [usize; N],
    count: usize,
}

#[derive(Debug)]
struct GatherMetadata<const N: usize> {
    blocks: Vec<GatherBlock<N>>,
    maximum_count: usize,
    first_nonempty: usize,
}

fn build_gather_metadata<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    global_count: usize,
) -> Result<GatherMetadata<N>, CollectiveError> {
    let topology = view.pencil().topology();
    let size = topology.size();
    let mut slots: Vec<Option<GatherBlock<N>>> = reserved_vec(size)?;
    slots.resize_with(size, || None);

    let grid = *topology.process_grid();
    let mut coordinates = [0usize; M];
    loop {
        let rank = topology
            .rank_at(coordinates)
            .map_err(|_| CollectiveError::PreparationFailed)?;
        let rank = usize::try_from(rank).map_err(|_| CollectiveError::CountOverflow)?;
        if slots.get(rank).and_then(Option::as_ref).is_some() {
            return Err(CollectiveError::PreparationFailed);
        }
        let ranges = view
            .pencil()
            .ranges_at(coordinates)
            .map_err(|_| CollectiveError::PreparationFailed)?;
        let extents = std::array::from_fn(|axis| ranges[axis].len());
        let (_, count) = layout_kernel::block_count(&extents, view.extra_shape().element_count())
            .map_err(|_| CollectiveError::CountOverflow)?;
        Count::try_from(count).map_err(|_| CollectiveError::CountOverflow)?;
        slots[rank] = Some(GatherBlock {
            starts: std::array::from_fn(|axis| ranges[axis].start),
            extents,
            count,
        });
        if !advance_coordinates(&mut coordinates, grid) {
            break;
        }
    }

    let mut blocks = reserved_vec(size)?;
    for block in slots {
        blocks.push(block.ok_or(CollectiveError::PreparationFailed)?);
    }
    let mut total = 0usize;
    let mut maximum_count = 0usize;
    let mut first_nonempty = size;
    for (rank, block) in blocks.iter().enumerate() {
        total = total
            .checked_add(block.count)
            .ok_or(CollectiveError::CountOverflow)?;
        maximum_count = maximum_count.max(block.count);
        if block.count != 0 && first_nonempty == size {
            first_nonempty = rank;
        }
    }
    if total != global_count {
        return Err(CollectiveError::PreparationFailed);
    }
    let local_rank =
        usize::try_from(topology.rank()).map_err(|_| CollectiveError::CountOverflow)?;
    if blocks.get(local_rank).map(|block| block.count) != Some(view.len()) {
        return Err(CollectiveError::Array(ArrayError::StorageLengthMismatch {
            required: blocks.get(local_rank).map_or(0, |block| block.count),
            actual: view.len(),
        }));
    }
    Ok(GatherMetadata {
        blocks,
        maximum_count,
        first_nonempty,
    })
}

fn advance_coordinates<const M: usize>(coordinates: &mut [usize; M], grid: [usize; M]) -> bool {
    let Ok(advanced) = layout_kernel::advance_last_axis_first(coordinates, &grid) else {
        unreachable!("coordinates and grid both have M axes")
    };
    advanced
}

#[cfg(test)]
#[path = "tests/map_reduce.rs"]
mod map_reduce_tests;

#[cfg(test)]
#[path = "tests/gather_norm.rs"]
mod gather_norm_tests;

#[cfg(test)]
#[path = "tests/layout_preflight.rs"]
mod layout_preflight_tests;

#[cfg(test)]
mod tests {
    use super::{NormState, SupportedScalar, advance_coordinates};
    use num_complex::Complex64;

    #[test]
    fn gather_tags_are_distinct() {
        assert_eq!(super::GATHER_SEED_TAG, 0x4741);
        assert_eq!(super::GATHER_PAYLOAD_TAG, 0x4742);
        assert_ne!(super::GATHER_SEED_TAG, super::GATHER_PAYLOAD_TAG);
    }

    fn fold_norm<T: SupportedScalar>(values: &[T]) -> NormState {
        let mut state = NormState::default();
        for &v in values {
            state.push(v);
        }
        state
    }

    #[test]
    fn coordinate_increment_visits_the_last_tuple_once() {
        let mut coordinates = [0usize, 0usize];
        let mut count = 1;
        while advance_coordinates(&mut coordinates, [2, 3]) {
            count += 1;
        }
        assert_eq!((count, coordinates), (6, [0, 0]));
    }

    #[test]
    fn norm_state_scaling_and_flags() {
        let val = |s: &NormState| s.scale * s.ssq.sqrt();
        for (xs, want) in [
            (&[1.0_f64, 2.0, 3.0, 4.0][..], 30.0_f64.sqrt()),
            (&[4.0, 3.0, 2.0, 1.0], 30.0_f64.sqrt()),
            (&[3.0e300, 4.0e300], 5.0e300),
            (&[3.0e-300, 4.0e-300], 5.0e-300),
        ] {
            let got = val(&fold_norm(xs));
            assert!(got.is_finite() && got != 0.0 && (got - want).abs() / want < 1.0e-12);
        }
        let q = f64::from_bits(1);
        for xs in [[3.0 * q, 4.0 * q], [4.0 * q, 3.0 * q]] {
            assert_eq!(val(&fold_norm(&xs)).to_bits(), (5.0 * q).to_bits());
        }
        let zeros = fold_norm(&[0.0_f64, -0.0]);
        assert_eq!((zeros.scale, zeros.ssq), (0.0, 0.0));
        let nan = fold_norm(&[1.0_f64, f64::NAN, 2.0]);
        assert!(nan.flags[0] != 0 && nan.scale == 2.0);
        let inf = fold_norm(&[1.0_f64, f64::INFINITY, 2.0]);
        assert!(inf.scale == f64::INFINITY && inf.flags[1] != 0);
        assert_eq!(val(&fold_norm(&[Complex64::new(3.0, 4.0)])), 5.0);
    }
}
