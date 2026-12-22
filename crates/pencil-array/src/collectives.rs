//! Checked global reductions and root gathers for [`crate::PencilArrayView`] values.
//!
//! Reduction calls are collective on the view's topology Cartesian communicator.
//! Every rank must call the same operation in the same order with the same
//! communicator, layout, callback type, and correct MPI [`Equivalence`]
//! implementations. A callback is local code: it must not call MPI or panic.
//! Mapped reductions (`sum_by`, `norm_by`, `min_by`, `max_by`, and their
//! `zip_*` and `*_many_by` forms) fold callback results with fixed-size
//! O(1) accumulator state (buffering at most four mapped values per sum
//! accumulator), so their extra storage does not grow with the local length. All fallible preparation is agreed collectively before the first
//! callback, and the callback runs once per local output position, even after a
//! checked integer sum has overflowed.
//!
//! Standard integer sums check every addition in the local storage-order fold
//! and the rank-order fold of partials. An intermediate overflow is an error
//! even if the final mathematical sum would fit; for example, one rank's
//! `[i32::MAX, 1, -1]` fails at the second value rather than returning
//! `i32::MAX`.

use std::{
    any::{type_name, type_name_of_val},
    mem::{align_of, size_of},
    ops::Range,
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
    CollectiveError, ExtraShape, Pencil, PencilArray, PencilArrayView,
    array_control_kernel::{SumNonFiniteOutcome, merge_nonfinite_flags, resolve_sum_nonfinite},
    checked::checked_product,
    error::ArrayError,
    layout_kernel::{self, LayoutKernelError},
    preflight::{agree_header, agree_preflight},
    transpose::collective_valid,
    view::LocalArrayLayout,
};

const DESCRIPTOR_SCHEMA: u64 = 4;
const LAYOUT_COLUMN_MAJOR: u64 = 0x434d_0001;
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
const GATHER_SEED_TAG: mpi::Tag = 0x4741;
const GATHER_PAYLOAD_TAG: mpi::Tag = 0x4742;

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
        #[inline]
        fn push4(&mut self, values: [T; 4]) {
            for value in values {
                self.push(value);
            }
        }
        fn finish(self) -> (Result<T, CollectiveError>, [u32; 6]);
    }

    #[derive(Debug)]
    pub struct IntSumAcc<T>(pub(super) Result<T, CollectiveError>);

    #[derive(Debug)]
    pub struct FloatSumAcc<T> {
        pub(super) lanes: [T; 4],
        pub(super) flags: [u32; 6],
        pub(super) buf: [T; 4],
        pub(super) len: usize,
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

/// The real scalar returned by an L2 norm.
///
/// The trait is sealed. `f32` and `f64` are the only norm result types exposed
/// by this crate.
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

/// A scalar supported by global sum, norm, and mapped reduction operations.
///
/// Implementations are deliberately sealed to the crate's fixed scalar set:
/// `i32`, `i64`, `f32`, `f64`, `Complex32`, and `Complex64`.
///
/// ```
/// use num_complex::{Complex32, Complex64};
/// use pencil_array::SupportedScalar;
///
/// fn zero<T: SupportedScalar>() -> T {
///     T::zero()
/// }
/// assert_eq!(zero::<i32>(), 0);
/// assert_eq!(zero::<i64>(), 0);
/// assert_eq!(zero::<f32>(), 0.0);
/// assert_eq!(zero::<f64>(), 0.0);
/// assert_eq!(zero::<Complex32>(), Complex32::new(0.0, 0.0));
/// assert_eq!(zero::<Complex64>(), Complex64::new(0.0, 0.0));
/// ```
///
/// No other scalar implements it:
///
/// ```compile_fail
/// fn reducible<T: pencil_array::SupportedScalar>() {}
/// reducible::<u8>();
/// ```
///
/// These are low-level hooks. Calls that enter MPI require matching scalar
/// types, communicators, and collective call order on every rank.
pub trait SupportedScalar: sealed::Scalar + Equivalence + Copy + 'static {
    /// The precision used for this scalar's L2 norm.
    type Norm: NormOutput;

    /// Returns the additive identity.
    fn zero() -> Self;

    /// Computes a checked local sum without calling MPI.
    ///
    /// Errors are local; callers must agree them across ranks before entering
    /// a subsequent collective sum.
    fn local_sum(values: &[Self]) -> Result<Self, CollectiveError>;

    /// Completes a global sum from a locally checked partial.
    ///
    /// This does not perform high-level descriptor or local-error agreement.
    fn collective_sum<C: CommunicatorCollectives>(
        communicator: &C,
        local: Self,
        local_flags: [u32; 6],
    ) -> Result<Self, CollectiveError>;

    /// Prepares storage before a mapped callback is invoked.
    ///
    /// Integer implementations allocate one partial per communicator rank and
    /// collectively agree allocation success. The default used by floating-point
    /// and complex scalars returns an empty `Vec` without calling MPI.
    fn prepare_collective_sum<C: CommunicatorCollectives>(
        communicator: &C,
    ) -> Result<Vec<Self>, CollectiveError> {
        let _ = communicator;
        Ok(Vec::new())
    }

    /// Completes a sum using storage prepared before callbacks.
    ///
    /// The floating-point and complex default ignores `partials` and delegates
    /// to [`Self::collective_sum`]. Integer implementations require `partials`
    /// to contain exactly one element per communicator rank, gather into it,
    /// and perform a checked rank-order sum. This low-level call provides no
    /// high-level descriptor, local-error, or buffer-size agreement; callers
    /// must establish those preconditions before entering it on every rank.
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
    ) -> Self;
}

/// A scalar with a global truth value for [`any`] and [`all`].
///
/// This includes the fixed numeric set, complex values, and `bool`. Arbitrary
/// input types can use [`any_by`] and [`all_by`] instead.
pub trait TruthValue: sealed::Truth + Copy + 'static {
    /// Returns whether one value is true for a global any/all operation.
    fn truth(self) -> bool;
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
                    match sum.checked_add(value) {
                        Some(next) => *sum = next,
                        None => self.0 = Err(CollectiveError::IntegerOverflow),
                    }
                }
            }
            #[inline]
            fn finish(self) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                (self.0, [0; 6])
            }
        }
        impl sealed::Scalar for $ty {
            type SumAcc = IntSumAcc<$ty>;
        }
        impl sealed::Ordered for $ty {}
        impl sealed::Truth for $ty {}

        impl SupportedScalar for $ty {
            type Norm = f64;

            fn zero() -> Self { 0 }

            fn local_sum(values: &[Self]) -> Result<Self, CollectiveError> {
                values.iter().try_fold(0 as $ty, |sum, &value| {
                    sum.checked_add(value).ok_or(CollectiveError::IntegerOverflow)
                })
            }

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
                let _ = self;
                [0, 0, 0, 0, 0, 0]
            }

            fn norm_abs(self) -> f64 {
                (self as f64).abs()
            }

            fn truth(self) -> bool {
                self != 0
            }
            fn append_le_bits(self, bytes: &mut Vec<u8>) { bytes.extend_from_slice(&self.to_le_bytes()); }
        }

        impl OrderedScalar for $ty {
            fn nan_value() -> Self { 0 }

            fn local_extreme(values: &[Self], minimum: bool) -> Self {
                let mut result = if minimum { <$ty>::MAX } else { <$ty>::MIN };
                for &value in values {
                    result = if minimum { result.min(value) } else { result.max(value) };
                }
                result
            }

            fn collective_extreme<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                minimum: bool,
            ) -> Self {
                let mut result = local;
                let operation = if minimum { SystemOperation::min() } else { SystemOperation::max() };
                communicator.all_reduce_into(&local, &mut result, operation);
                result
            }
        }

        impl TruthValue for $ty {
            fn truth(self) -> bool { <Self as SupportedScalar>::truth(self) }
        }
    )+};
}

macro_rules! impl_float_scalar {
    ($ty:ty, $norm:ty, $sum_component:ident) => {
        impl FloatSumAcc<$ty> {
            #[inline]
            fn record_nonfinite(&mut self, value: $ty) {
                if !value.is_finite() {
                    // `|=` on 0/1 flags matches `merge_nonfinite_flags`'s max.
                    self.flags[0] |= u32::from(value.is_nan());
                    self.flags[1] |= u32::from(value.is_infinite() && value.is_sign_positive());
                    self.flags[2] |= u32::from(value.is_infinite() && value.is_sign_negative());
                }
            }

            #[inline]
            fn push4_aligned(&mut self, values: [$ty; 4]) {
                let n0 = self.lanes[0] + values[0];
                let n1 = self.lanes[1] + values[1];
                let n2 = self.lanes[2] + values[2];
                let n3 = self.lanes[3] + values[3];
                // Keep the loop invariant that `(lanes[0] + lanes[1]) + (lanes[2] + lanes[3])`
                // stays finite unless the true sequential prefix itself becomes non-finite.
                // On any intermediate overflow or non-finite input, collapse the pre-step
                // lanes and fold the four values sequentially so cancellation matches
                // sequential summation without re-invoking any callback.
                if ((n0 + n1) + (n2 + n3)).is_finite() {
                    self.lanes = [n0, n1, n2, n3];
                } else {
                    self.push4_slow(values);
                }
            }

            #[cold]
            #[inline(never)]
            fn push4_slow(&mut self, values: [$ty; 4]) {
                let mut sum = (self.lanes[0] + self.lanes[1]) + (self.lanes[2] + self.lanes[3]);
                for value in values {
                    self.record_nonfinite(value);
                    sum += value;
                }
                self.lanes = [sum, 0.0, 0.0, 0.0];
            }
        }

        impl sealed::SumAccumulator<$ty> for FloatSumAcc<$ty> {
            #[inline]
            fn new() -> Self {
                Self {
                    lanes: [0.0; 4],
                    flags: [0; 6],
                    buf: [0.0; 4],
                    len: 0,
                }
            }
            #[inline]
            fn push(&mut self, value: $ty) {
                self.buf[self.len] = value;
                self.len += 1;
                if self.len == 4 {
                    self.len = 0;
                    self.push4_aligned(self.buf);
                }
            }
            #[inline]
            fn push4(&mut self, values: [$ty; 4]) {
                if self.len == 0 {
                    self.push4_aligned(values);
                } else {
                    for value in values {
                        self.push(value);
                    }
                }
            }
            #[inline]
            fn finish(mut self) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                // Every lane starts at +0.0 and never becomes -0.0 under
                // round-to-nearest-even, so combining them preserves +0.0 bits.
                let mut sum = (self.lanes[0] + self.lanes[1]) + (self.lanes[2] + self.lanes[3]);
                for index in 0..self.len {
                    let value = self.buf[index];
                    self.record_nonfinite(value);
                    sum += value;
                }
                (Ok(sum), self.flags)
            }
        }
        impl sealed::Scalar for $ty {
            type SumAcc = FloatSumAcc<$ty>;
        }
        impl sealed::Ordered for $ty {}
        impl sealed::Truth for $ty {}

        impl SupportedScalar for $ty {
            type Norm = $norm;

            fn zero() -> Self {
                0.0
            }

            fn local_sum(values: &[Self]) -> Result<Self, CollectiveError> {
                let mut acc = <Self::SumAcc as sealed::SumAccumulator<Self>>::new();
                let (chunks, remainder) = values.as_chunks::<4>();
                for &chunk in chunks {
                    sealed::SumAccumulator::push4(&mut acc, chunk);
                }
                for &value in remainder {
                    sealed::SumAccumulator::push(&mut acc, value);
                }
                sealed::SumAccumulator::finish(acc).0
            }

            fn collective_sum<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                local_flags: [u32; 6],
            ) -> Result<Self, CollectiveError> {
                let mut result = local;
                communicator.all_reduce_into(&local, &mut result, SystemOperation::sum());
                // Flags describe input values, not overflowed local partials.
                // A finite partial must not manufacture the opposite infinity
                // sign and override a globally declared infinity.
                let global_flags = collective_flags(communicator, local_flags);
                Ok($sum_component(
                    result,
                    global_flags[0],
                    global_flags[1],
                    global_flags[2],
                ))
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
                let mut result = if minimum {
                    <$ty>::INFINITY
                } else {
                    <$ty>::NEG_INFINITY
                };
                for &value in values {
                    if !value.is_nan() {
                        result = if minimum {
                            result.min(value)
                        } else {
                            result.max(value)
                        };
                    }
                }
                result
            }

            fn collective_extreme<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                minimum: bool,
            ) -> Self {
                let mut result = local;
                let operation = if minimum {
                    SystemOperation::min()
                } else {
                    SystemOperation::max()
                };
                communicator.all_reduce_into(&local, &mut result, operation);
                result
            }
        }

        impl TruthValue for $ty {
            fn truth(self) -> bool {
                <Self as SupportedScalar>::truth(self)
            }
        }
    };
}

macro_rules! impl_complex_scalar {
    ($ty:ty, $real:ty, $norm:ty, $sum_component:ident, $flags:ident) => {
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
            fn push4(&mut self, values: [$ty; 4]) {
                sealed::SumAccumulator::push4(
                    &mut self.re,
                    [values[0].re, values[1].re, values[2].re, values[3].re],
                );
                sealed::SumAccumulator::push4(
                    &mut self.im,
                    [values[0].im, values[1].im, values[2].im, values[3].im],
                );
            }
            #[inline]
            fn finish(self) -> (Result<$ty, CollectiveError>, [u32; 6]) {
                let (re, re_flags) = sealed::SumAccumulator::finish(self.re);
                let (im, im_flags) = sealed::SumAccumulator::finish(self.im);
                let flags = [
                    re_flags[0],
                    re_flags[1],
                    re_flags[2],
                    im_flags[0],
                    im_flags[1],
                    im_flags[2],
                ];
                let sum = match (re, im) {
                    (Ok(re), Ok(im)) => Ok(<$ty>::new(re, im)),
                    (Err(error), _) | (_, Err(error)) => Err(error),
                };
                (sum, flags)
            }
        }
        impl sealed::Scalar for $ty {
            type SumAcc = ComplexSumAcc<$real>;
        }
        impl sealed::Truth for $ty {}
        impl SupportedScalar for $ty {
            type Norm = $norm;

            fn zero() -> Self {
                <$ty>::new(0.0, 0.0)
            }

            fn local_sum(values: &[Self]) -> Result<Self, CollectiveError> {
                let mut acc = <Self::SumAcc as sealed::SumAccumulator<Self>>::new();
                let (chunks, remainder) = values.as_chunks::<4>();
                for &chunk in chunks {
                    sealed::SumAccumulator::push4(&mut acc, chunk);
                }
                for &value in remainder {
                    sealed::SumAccumulator::push(&mut acc, value);
                }
                sealed::SumAccumulator::finish(acc).0
            }

            fn collective_sum<C: CommunicatorCollectives>(
                communicator: &C,
                local: Self,
                local_flags: [u32; 6],
            ) -> Result<Self, CollectiveError> {
                let mut result = local;
                communicator.all_reduce_into(&local, &mut result, SystemOperation::sum());
                let global_flags = collective_flags(communicator, local_flags);
                let real =
                    $sum_component(result.re, global_flags[0], global_flags[1], global_flags[2]);
                let imaginary =
                    $sum_component(result.im, global_flags[3], global_flags[4], global_flags[5]);
                Ok(Self::new(real, imaginary))
            }

            fn nonfinite_flags(self) -> [u32; 6] {
                $flags(self)
            }

            fn norm_abs(self) -> f64 {
                f64::from(self.re).hypot(f64::from(self.im))
            }

            fn truth(self) -> bool {
                self.re != 0.0 || self.im != 0.0
            }

            fn append_le_bits(self, bytes: &mut Vec<u8>) {
                bytes.extend_from_slice(&self.re.to_bits().to_le_bytes());
                bytes.extend_from_slice(&self.im.to_bits().to_le_bytes());
            }
        }

        impl TruthValue for $ty {
            fn truth(self) -> bool {
                <Self as SupportedScalar>::truth(self)
            }
        }
    };
}

impl_integer_scalar!(i32, i64);
impl_float_scalar!(f32, f32, sum_component_f32);
impl_float_scalar!(f64, f64, sum_component_f64);
impl_complex_scalar!(Complex32, f32, f32, sum_component_f32, complex_flags_f32);
impl_complex_scalar!(Complex64, f64, f64, sum_component_f64, complex_flags_f64);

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
    sum_layout(view, OP_GLOBAL_SUM)
}

/// Computes the replicated global minimum. `None` is returned for a globally
/// empty extra shape.
pub fn global_min<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<Option<T>, CollectiveError>
where
    T: OrderedScalar,
{
    extreme_layout(view, OP_GLOBAL_MIN, true)
}

/// Computes the replicated global maximum. `None` is returned for a globally
/// empty extra shape.
pub fn global_max<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<Option<T>, CollectiveError>
where
    T: OrderedScalar,
{
    extreme_layout(view, OP_GLOBAL_MAX, false)
}

/// Computes a replicated scaled global L2 norm.
///
/// NaN produces NaN and any infinity produces positive infinity.
///
/// The callback-free form invokes no user code. The implementation combines a
/// global maximum absolute value with a globally reduced sum of scaled squares;
/// it does not form avoidable intermediate squares of the original values.
pub fn l2_norm<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<T::Norm, CollectiveError>
where
    T: SupportedScalar,
{
    norm_layout(view, OP_L2_NORM)
}

/// Computes global any using the fixed scalar truth rule.
pub fn any<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<bool, CollectiveError>
where
    T: TruthValue,
{
    truth_layout(view, OP_ANY, true)
}

/// Computes global all using the fixed scalar truth rule.
pub fn all<T, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
) -> Result<bool, CollectiveError>
where
    T: TruthValue,
{
    truth_layout(view, OP_ALL, false)
}

/// Computes global any after applying `predicate` once to every local value.
///
/// `predicate` must not panic, call MPI, or depend on callback invocation
/// order beyond the local column-major storage order.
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

/// Computes global all after applying `predicate` once to every local value.
///
/// `predicate` must not panic, call MPI, or depend on callback invocation
/// order beyond the local column-major storage order.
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

/// Computes a global sum after invoking `f` once per local input value.
pub fn sum_by<T, U, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    f: F,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&T) -> U,
{
    mapped_sum_layout(view, OP_SUM_BY, f)
}

/// Computes a global L2 norm after invoking `f` once per local input value.
/// Uses a one-pass scaled sum of squares, so the last bits can differ from
/// [`l2_norm`].
pub fn norm_by<T, U, F, const N: usize, const M: usize>(
    view: &PencilArrayView<'_, T, N, M>,
    f: F,
) -> Result<U::Norm, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&T) -> U,
{
    mapped_norm_layout(view, OP_NORM_BY, f)
}

/// Computes a checked global minimum after mapping each value in memory order.
/// Empty global inputs return `None`; mapped NaNs propagate. The callback must
/// not panic or call MPI.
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

/// Computes a checked global maximum after mapping each value in memory order.
/// Empty global inputs return `None`; mapped NaNs propagate. The callback must
/// not panic or call MPI.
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

/// Computes a checked global sum of mapped pairs.
///
/// Traversal follows local column-major memory order (with broadcast dimensions
/// revisited). Metadata costs O(extra-rank); mapped values are folded with O(1)
/// fixed-size accumulator state (at most four buffered values). Captured callback state cannot be
/// verified collectively; the callback must not panic or call MPI.
pub fn zip_sum_by<A, B, U, F, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    mut f: F,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&A, &B) -> U,
{
    let communicator = left.pencil().topology().communicator();
    let plan = prepare_map_reduce2(left, right, U::zero(), type_name::<F>(), OP_ZIP_SUM_BY)?;
    let mut partials = U::prepare_collective_sum(communicator)?;
    let mut acc = <U::SumAcc as sealed::SumAccumulator<U>>::new();
    for_each_pair_sum(left, right, &plan, &mut f, &mut acc);
    let (local, flags) = sealed::SumAccumulator::finish(acc);
    finish_sum_prepared(communicator, local, flags, &mut partials)
}

/// Computes a scaled global L2 norm of mapped pairs.
///
/// Traversal follows local column-major memory order (with broadcast dimensions
/// revisited). Metadata costs O(extra-rank); mapped values are folded with O(1)
/// fixed-size accumulator state (at most four buffered values). Captured callback state cannot be
/// verified collectively; the callback must not panic or call MPI.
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

/// Maps three locally aligned inputs and folds their mapped triples in rank order.
/// The reducer must be deterministic, associative, and neutral-compatible; its
/// result must not depend on mutable invocation count or order (observational
/// counters are fine). All ranks must use matching callbacks. Map and reduce
/// callbacks must not call MPI or panic; no recovery is guaranteed if they do.
pub fn map_reduce3<A, B, D, U, F, R, const N: usize, const M: usize>(
    communicator: &CartesianCommunicator,
    first: &PencilArrayView<'_, A, N, M>,
    second: &PencilArrayView<'_, B, N, M>,
    third: &PencilArrayView<'_, D, N, M>,
    neutral: U,
    mut map: F,
    mut reduce: R,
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
    let partials = reserve_agreed_vec(
        communicator,
        communicator_size(communicator)?,
        Some(neutral),
    )?;
    let mut local = neutral;
    for_each_triple(first, second, third, &plan, |a, b, d| {
        local = reduce(local, map(a, b, d))
    });
    Ok(fold_rank_partials(
        communicator,
        local,
        partials,
        neutral,
        reduce,
    ))
}

/// Maps any non-empty collection of homogeneous views and folds it in rank order.
/// `map` receives reusable references; it must not retain them, call MPI, or panic.
/// The reducer must be deterministic, associative, and neutral-compatible; its
/// result must not depend on mutable invocation count or order (observational
/// counters are fine). All ranks must use matching callbacks. No recovery is
/// guaranteed if a callback calls MPI or panics.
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
    let mut partials = U::prepare_collective_sum(communicator)?;
    let mut refs = prepare_many_refs(communicator, inputs.len())?;
    let mut acc = <U::SumAcc as sealed::SumAccumulator<U>>::new();
    for_each_many_sum(inputs, &mut plan, &mut refs, &mut f, &mut acc);
    let (local, flags) = sealed::SumAccumulator::finish(acc);
    finish_sum_prepared(communicator, local, flags, &mut partials)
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
    let mut local = U::local_extreme(&[], minimum);
    let mut flags = [0_u32; 6];
    for_each_many(inputs, &mut plan, &mut refs, |values| {
        let value = f(values);
        local = U::local_extreme(&[local, value], minimum);
        flags = merge_nonfinite_flags(flags, value.nonfinite_flags());
    });
    Ok(finish_extreme(
        communicator,
        local,
        flags,
        minimum,
        plan.global_count,
    ))
}

/// Maps two locally aligned inputs and folds their mapped pairs in rank order.
/// Traversal follows local column-major memory order (with broadcast dimensions
/// revisited). Shape/stride metadata costs O(extra-rank); one partial per rank
/// makes the extra storage and communication cost O(P). Captured callback state
/// cannot be verified collectively; callbacks must be associative,
/// neutral-compatible, non-panicking, and must not call MPI.
pub fn map_reduce2<A, B, U, F, R, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    neutral: U,
    mut map: F,
    mut reduce: R,
) -> Result<U, CollectiveError>
where
    U: SupportedScalar,
    F: FnMut(&A, &B) -> U,
    R: FnMut(U, U) -> U,
{
    let plan = prepare_map_reduce2(left, right, neutral, type_name::<(F, R)>(), OP_MAP_REDUCE2)?;
    let communicator = left.pencil().topology().communicator();
    let partials = reserve_agreed_vec(
        communicator,
        communicator_size(communicator)?,
        Some(neutral),
    )?;
    // The allocation agreement above is deliberately before the first callback.
    let mut local = neutral;
    for_each_pair(left, right, &plan, |a, b| {
        local = reduce(local, map(a, b));
    });
    Ok(fold_rank_partials(
        communicator,
        local,
        partials,
        neutral,
        reduce,
    ))
}

/// Gathers a view to `root` in global logical column-major order.
///
/// The root is a rank in the view's topology Cartesian communicator and may be
/// supplied as any integer type convertible to `usize`. Non-root ranks return
/// `Ok(None)`. The source is preserved. Root allocation and all local MPI
/// counts are checked and agreed before the first payload message. Payload
/// messages use a duplicated communicator context, isolating the internal
/// tags from user traffic on the topology communicator.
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

macro_rules! reduction_methods {
    ($receiver:ty, |$this:ident| $view:expr) => {
        impl<T, const N: usize, const M: usize> $receiver {
            /// See [`global_sum`].
            pub fn global_sum(&self) -> Result<T, CollectiveError>
            where
                T: SupportedScalar,
            {
                let $this = self;
                global_sum($view)
            }

            /// See [`global_min`].
            pub fn global_min(&self) -> Result<Option<T>, CollectiveError>
            where
                T: OrderedScalar,
            {
                let $this = self;
                global_min($view)
            }

            /// See [`global_max`].
            pub fn global_max(&self) -> Result<Option<T>, CollectiveError>
            where
                T: OrderedScalar,
            {
                let $this = self;
                global_max($view)
            }

            /// See [`l2_norm`].
            pub fn l2_norm(&self) -> Result<T::Norm, CollectiveError>
            where
                T: SupportedScalar,
            {
                let $this = self;
                l2_norm($view)
            }

            /// See [`any`].
            pub fn any(&self) -> Result<bool, CollectiveError>
            where
                T: TruthValue,
            {
                let $this = self;
                any($view)
            }

            /// See [`all`].
            pub fn all(&self) -> Result<bool, CollectiveError>
            where
                T: TruthValue,
            {
                let $this = self;
                all($view)
            }

            /// See [`any_by`].
            pub fn any_by<F>(&self, predicate: F) -> Result<bool, CollectiveError>
            where
                F: FnMut(&T) -> bool,
            {
                let $this = self;
                any_by($view, predicate)
            }

            /// See [`all_by`].
            pub fn all_by<F>(&self, predicate: F) -> Result<bool, CollectiveError>
            where
                F: FnMut(&T) -> bool,
            {
                let $this = self;
                all_by($view, predicate)
            }

            /// See [`sum_by`].
            pub fn sum_by<U, F>(&self, f: F) -> Result<U, CollectiveError>
            where
                U: SupportedScalar,
                F: FnMut(&T) -> U,
            {
                let $this = self;
                sum_by($view, f)
            }

            /// See [`norm_by`].
            pub fn norm_by<U, F>(&self, f: F) -> Result<U::Norm, CollectiveError>
            where
                U: SupportedScalar,
                F: FnMut(&T) -> U,
            {
                let $this = self;
                norm_by($view, f)
            }

            /// See [`min_by`].
            pub fn min_by<U, F>(&self, f: F) -> Result<Option<U>, CollectiveError>
            where
                U: OrderedScalar,
                F: FnMut(&T) -> U,
            {
                let $this = self;
                min_by($view, f)
            }

            /// See [`max_by`].
            pub fn max_by<U, F>(&self, f: F) -> Result<Option<U>, CollectiveError>
            where
                U: OrderedScalar,
                F: FnMut(&T) -> U,
            {
                let $this = self;
                max_by($view, f)
            }

            /// See [`gather`].
            pub fn gather<R>(&self, root: R) -> Result<Option<Vec<T>>, CollectiveError>
            where
                T: Copy + Equivalence,
                R: TryInto<usize> + Copy,
            {
                let $this = self;
                gather($view, root)
            }
        }
    };
}

reduction_methods!(PencilArrayView<'_, T, N, M>, |view| view);
reduction_methods!(PencilArray<T, N, M>, |array| &array.view());

impl<T, const N: usize, const M: usize> PencilArrayView<'_, T, N, M> {
    /// See [`map_reduce3`].
    pub fn map_reduce3<B, D, U, F, R>(
        &self,
        second: &PencilArrayView<'_, B, N, M>,
        third: &PencilArrayView<'_, D, N, M>,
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
            self,
            second,
            third,
            neutral,
            map,
            reduce,
        )
    }

    /// See [`map_reduce2`].
    pub fn map_reduce2<B, U, F, R>(
        &self,
        right: &PencilArrayView<'_, B, N, M>,
        neutral: U,
        map: F,
        reduce: R,
    ) -> Result<U, CollectiveError>
    where
        U: SupportedScalar,
        F: FnMut(&T, &B) -> U,
        R: FnMut(U, U) -> U,
    {
        map_reduce2(self, right, neutral, map, reduce)
    }
}

impl<T, const N: usize, const M: usize> PencilArray<T, N, M> {
    /// See [`map_reduce3`].
    pub fn map_reduce3<B, D, U, F, R>(
        &self,
        second: &PencilArray<B, N, M>,
        third: &PencilArray<D, N, M>,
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
            &self.view(),
            &second.view(),
            &third.view(),
            neutral,
            map,
            reduce,
        )
    }

    /// See [`map_reduce2`].
    pub fn map_reduce2<B, U, F, R>(
        &self,
        right: &PencilArray<B, N, M>,
        neutral: U,
        map: F,
        reduce: R,
    ) -> Result<U, CollectiveError>
    where
        U: SupportedScalar,
        F: FnMut(&T, &B) -> U,
        R: FnMut(U, U) -> U,
    {
        map_reduce2(&self.view(), &right.view(), neutral, map, reduce)
    }
}

#[derive(Debug)]
struct MapPlan {
    shape: Vec<usize>,
    left_strides: Vec<usize>,
    right_strides: Vec<usize>,
    output_strides: Vec<usize>,
    spatial: usize,
    count: usize,
    global_count: usize,
}

#[derive(Debug)]
struct MapPlan3 {
    shape: Vec<usize>,
    strides: [Vec<usize>; 3],
    output_strides: Vec<usize>,
    spatial: usize,
    count: usize,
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

fn prepare_map_reduce3<A, B, D, U, const N: usize, const M: usize>(
    c: &CartesianCommunicator,
    a: &PencilArrayView<'_, A, N, M>,
    b: &PencilArrayView<'_, B, N, M>,
    d: &PencilArrayView<'_, D, N, M>,
    neutral: U,
    callback: &str,
) -> Result<MapPlan3, CollectiveError>
where
    U: SupportedScalar,
{
    let lengths = [
        descriptor_len::<A, U, N, M>(a, 0, callback),
        descriptor_len::<B, U, N, M>(b, 0, callback),
        descriptor_len::<D, U, N, M>(d, 0, callback),
    ];
    agree_descriptor::<_, _, N, M>(
        c,
        OP_MAP_REDUCE3,
        descriptor_total(lengths, size_of::<U>().checked_mul(2)),
        |expected| {
            let descriptor = (|| {
                let mut out = Vec::new();
                out.try_reserve_exact(expected.ok_or(())?).map_err(|_| ())?;
                let words_a = build_descriptor::<_, A, U, N, M>(a, OP_MAP_REDUCE3, 0, callback)?;
                let words_b = build_descriptor::<_, B, U, N, M>(b, OP_MAP_REDUCE3, 0, callback)?;
                let words_d = build_descriptor::<_, D, U, N, M>(d, OP_MAP_REDUCE3, 0, callback)?;
                for (words, len) in [
                    (words_a, lengths[0]),
                    (words_b, lengths[1]),
                    (words_d, lengths[2]),
                ] {
                    if Some(words.len()) != len.ok() {
                        return Err(());
                    }
                    out.extend(words);
                }
                for byte in neutral_bytes(neutral)? {
                    append_word(&mut out, u64::from(byte));
                }
                Ok(out)
            })();
            descriptor.ok()
        },
    )?;
    let shape = broadcast_shape3(a.extra_shape(), b.extra_shape(), d.extra_shape());
    if !collective_valid(c, shape.is_ok()) {
        return Err(CollectiveError::CollectivePreconditionFailed);
    }
    let shape = shape?;
    let valid = a.pencil().same_layout(b.pencil())
        && a.pencil().same_layout(d.pencil())
        && is_congruent(c, a.pencil().topology().communicator())
        && is_congruent(c, b.pencil().topology().communicator())
        && is_congruent(c, d.pencil().topology().communicator())
        && shape.is_some();
    if !collective_valid(c, valid) {
        return Err(CollectiveError::CollectivePreconditionFailed);
    }
    let shape = shape.unwrap();
    let dims = [
        a.extra_shape().dimensions(),
        b.extra_shape().dimensions(),
        d.extra_shape().dimensions(),
    ];
    let extra = extra_count(&shape).ok();
    // No element is visited for an empty extra shape, so the stride products
    // may overflow without affecting the reduction.
    let skip_strides = matches!(extra, None | Some(0));
    let strides = dims.map(|dims| strides_or_empty(dims, skip_strides));
    let output_strides = strides_or_empty(&shape, skip_strides);
    let ok = extra.is_some() && strides.iter().all(Result::is_ok) && output_strides.is_ok();
    if !collective_valid(c, ok) {
        return Err(CollectiveError::PreparationFailed);
    }
    let extra = extra.ok_or(CollectiveError::CountOverflow)?;
    let count = a.pencil().local_len().checked_mul(extra);
    let global_count = a.pencil().global_len().checked_mul(extra);
    if !collective_valid(c, count.is_some() && global_count.is_some()) {
        return Err(CollectiveError::CountOverflow);
    }
    let count = count.ok_or(CollectiveError::CountOverflow)?;
    Ok(MapPlan3 {
        shape,
        strides: strides.map(Result::unwrap),
        output_strides: output_strides.unwrap(),
        spatial: a.pencil().local_len(),
        count,
    })
}

fn broadcast_shape3(
    a: &ExtraShape,
    b: &ExtraShape,
    d: &ExtraShape,
) -> Result<Option<Vec<usize>>, CollectiveError> {
    let ab = broadcast_shape_dims(a.dimensions(), b.dimensions())?
        .ok_or(CollectiveError::CollectivePreconditionFailed)?;
    broadcast_shape_dims(&ab, d.dimensions())
}

fn is_congruent(c: &impl Communicator, other: &impl Communicator) -> bool {
    matches!(
        c.compare(other),
        CommunicatorRelation::Identical | CommunicatorRelation::Congruent
    )
}

fn reserved_vec<T>(elements: usize) -> Result<Vec<T>, CollectiveError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| CollectiveError::AllocationFailed { elements })?;
    Ok(values)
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

fn for_each_triple<A, B, D, F, const N: usize, const M: usize>(
    a: &PencilArrayView<'_, A, N, M>,
    b: &PencilArrayView<'_, B, N, M>,
    d: &PencilArrayView<'_, D, N, M>,
    p: &MapPlan3,
    mut f: F,
) where
    F: FnMut(&A, &B, &D),
{
    let sa = a.as_slice();
    let sb = b.as_slice();
    let sd = d.as_slice();
    if p.spatial == 0 {
        return;
    }
    let dims = [
        a.extra_shape().dimensions(),
        b.extra_shape().dimensions(),
        d.extra_shape().dimensions(),
    ];
    let extra = p.count / p.spatial;
    for linear in 0..extra {
        let mut ix = [0; 3];
        for q in 0..3 {
            for (axis, &dim) in dims[q].iter().enumerate() {
                let i = (linear / p.output_strides[axis]) % p.shape[axis];
                if dim != 1 {
                    ix[q] += i * p.strides[q][axis];
                }
            }
        }
        for k in 0..p.spatial {
            f(
                &sa[ix[0] * p.spatial + k],
                &sb[ix[1] * p.spatial + k],
                &sd[ix[2] * p.spatial + k],
            );
        }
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
    // The header is deliberately first: do not inspect input-dependent lengths
    // or allocate a composite descriptor before this agreement. It rejects a
    // mismatched map-reduce API or input-count set before any other collective.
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
        let mut expected = size_of::<U>()
            .checked_mul(2)
            .ok_or(CollectiveError::CountOverflow)?;
        for input in inputs {
            let length = descriptor_len::<T, U, N, M>(input, 0, callback)
                .map_err(|_| CollectiveError::CountOverflow)?;
            expected = expected
                .checked_add(length)
                .ok_or(CollectiveError::CountOverflow)?;
            lengths.push(length);
        }
        let mut descriptor = reserved_vec(expected)?;
        for (input, length) in inputs.iter().zip(&lengths) {
            let words = build_descriptor::<_, T, U, N, M>(input, operation, 0, callback)
                .map_err(|_| CollectiveError::PreparationFailed)?;
            if words.len() != *length {
                return Err(CollectiveError::PreparationFailed);
            }
            descriptor.extend(words);
        }
        for byte in neutral_bytes(neutral).map_err(|_| CollectiveError::AllocationFailed {
            elements: size_of::<U>(),
        })? {
            append_word(&mut descriptor, u64::from(byte));
        }
        if descriptor.len() != expected {
            return Err(CollectiveError::PreparationFailed);
        }
        let mut shape = reserved_vec(inputs[0].extra_shape().dimensions().len())?;
        shape.extend_from_slice(inputs[0].extra_shape().dimensions());
        for input in &inputs[1..] {
            shape = broadcast_shape_dims(&shape, input.extra_shape().dimensions())?
                .ok_or(CollectiveError::CollectivePreconditionFailed)?;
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
        // Keep reporting CountOverflow when the local output count does not fit usize.
        spatial
            .checked_mul(extra)
            .ok_or(CollectiveError::CountOverflow)?;
        let global_count = inputs[0]
            .pencil()
            .global_len()
            .checked_mul(extra)
            .ok_or(CollectiveError::CountOverflow)?;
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
    // Agree readiness and the descriptor length in one reduction. Readiness
    // wins, so a shape/precondition failure is reported before a length
    // mismatch; the agreed length then makes the variable-length descriptor
    // comparison safe.
    let expected = prepared.as_ref().ok().map(|prepared| prepared.1);
    let ready = u64::from(expected.is_some());
    let expected_word = expected
        .and_then(|value| u64::try_from(value).ok())
        .unwrap_or(0);
    let local = [ready, expected_word];
    let mut paired = [0u64; 4];
    paired[..2].copy_from_slice(&local);
    paired[2] = !local[0];
    paired[3] = !local[1];
    let mut reduced = [0u64; 4];
    c.all_reduce_into(&paired[..], &mut reduced[..], SystemOperation::max());
    let minimum_ready = !reduced[2];
    if minimum_ready == 0 {
        return Err(prepared
            .err()
            .unwrap_or(CollectiveError::CollectivePreconditionFailed));
    }
    let minimum_length = !reduced[3];
    let maximum_length = reduced[1];
    if minimum_length != maximum_length {
        return Err(CollectiveError::CollectiveDescriptorMismatch);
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
    let mut layout_ok = true;
    for input in inputs {
        if !(input.pencil().same_layout(inputs[0].pencil())
            && is_congruent(c, input.pencil().topology().communicator()))
        {
            layout_ok = false;
            break;
        }
    }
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
    for linear in 0..p.extra {
        // The broadcast index does not depend on the spatial index, so each
        // input's base offset is computed once and the inner loop only adds.
        p.offsets.clear();
        p.offsets.resize(inputs.len(), 0);
        for axis in 0..p.shape.len() {
            let x = (linear / p.output_strides[axis]) % p.shape[axis];
            for (q, input) in inputs.iter().enumerate() {
                if input.extra_shape().dimensions()[axis] != 1 {
                    p.offsets[q] += x * p.strides[q][axis] * spatial;
                }
            }
        }
        match inputs {
            [i0] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                for v0 in b0 {
                    f(&[v0]);
                }
            }
            [i0, i1] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let b1 = &i1.as_slice()[p.offsets[1]..p.offsets[1] + spatial];
                for (v0, v1) in b0.iter().zip(b1) {
                    f(&[v0, v1]);
                }
            }
            [i0, i1, i2] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let b1 = &i1.as_slice()[p.offsets[1]..p.offsets[1] + spatial];
                let b2 = &i2.as_slice()[p.offsets[2]..p.offsets[2] + spatial];
                for ((v0, v1), v2) in b0.iter().zip(b1).zip(b2) {
                    f(&[v0, v1, v2]);
                }
            }
            [i0, i1, i2, i3] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let b1 = &i1.as_slice()[p.offsets[1]..p.offsets[1] + spatial];
                let b2 = &i2.as_slice()[p.offsets[2]..p.offsets[2] + spatial];
                let b3 = &i3.as_slice()[p.offsets[3]..p.offsets[3] + spatial];
                for (((v0, v1), v2), v3) in b0.iter().zip(b1).zip(b2).zip(b3) {
                    f(&[v0, v1, v2, v3]);
                }
            }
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

fn for_each_many_sum<'v, T, U, F, const N: usize, const M: usize>(
    inputs: &'v [PencilArrayView<'v, T, N, M>],
    p: &mut ManyPlan,
    refs: &mut Vec<&'v T>,
    f: &mut F,
    acc: &mut U::SumAcc,
) where
    U: SupportedScalar,
    F: FnMut(&[&T]) -> U,
{
    let spatial = p.spatial;
    if spatial == 0 {
        return;
    }
    for linear in 0..p.extra {
        p.offsets.clear();
        p.offsets.resize(inputs.len(), 0);
        for axis in 0..p.shape.len() {
            let x = (linear / p.output_strides[axis]) % p.shape[axis];
            for (q, input) in inputs.iter().enumerate() {
                if input.extra_shape().dimensions()[axis] != 1 {
                    p.offsets[q] += x * p.strides[q][axis] * spatial;
                }
            }
        }
        match inputs {
            [i0] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let (c0, r0) = b0.as_chunks::<4>();
                for a0 in c0 {
                    sealed::SumAccumulator::push4(
                        acc,
                        [f(&[&a0[0]]), f(&[&a0[1]]), f(&[&a0[2]]), f(&[&a0[3]])],
                    );
                }
                for v0 in r0 {
                    sealed::SumAccumulator::push(acc, f(&[v0]));
                }
            }
            [i0, i1] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let b1 = &i1.as_slice()[p.offsets[1]..p.offsets[1] + spatial];
                let (c0, r0) = b0.as_chunks::<4>();
                let (c1, r1) = b1.as_chunks::<4>();
                for (a0, a1) in c0.iter().zip(c1) {
                    sealed::SumAccumulator::push4(
                        acc,
                        [
                            f(&[&a0[0], &a1[0]]),
                            f(&[&a0[1], &a1[1]]),
                            f(&[&a0[2], &a1[2]]),
                            f(&[&a0[3], &a1[3]]),
                        ],
                    );
                }
                for (v0, v1) in r0.iter().zip(r1) {
                    sealed::SumAccumulator::push(acc, f(&[v0, v1]));
                }
            }
            [i0, i1, i2] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let b1 = &i1.as_slice()[p.offsets[1]..p.offsets[1] + spatial];
                let b2 = &i2.as_slice()[p.offsets[2]..p.offsets[2] + spatial];
                let (c0, r0) = b0.as_chunks::<4>();
                let (c1, r1) = b1.as_chunks::<4>();
                let (c2, r2) = b2.as_chunks::<4>();
                for ((a0, a1), a2) in c0.iter().zip(c1).zip(c2) {
                    sealed::SumAccumulator::push4(
                        acc,
                        [
                            f(&[&a0[0], &a1[0], &a2[0]]),
                            f(&[&a0[1], &a1[1], &a2[1]]),
                            f(&[&a0[2], &a1[2], &a2[2]]),
                            f(&[&a0[3], &a1[3], &a2[3]]),
                        ],
                    );
                }
                for ((v0, v1), v2) in r0.iter().zip(r1).zip(r2) {
                    sealed::SumAccumulator::push(acc, f(&[v0, v1, v2]));
                }
            }
            [i0, i1, i2, i3] => {
                let b0 = &i0.as_slice()[p.offsets[0]..p.offsets[0] + spatial];
                let b1 = &i1.as_slice()[p.offsets[1]..p.offsets[1] + spatial];
                let b2 = &i2.as_slice()[p.offsets[2]..p.offsets[2] + spatial];
                let b3 = &i3.as_slice()[p.offsets[3]..p.offsets[3] + spatial];
                let (c0, r0) = b0.as_chunks::<4>();
                let (c1, r1) = b1.as_chunks::<4>();
                let (c2, r2) = b2.as_chunks::<4>();
                let (c3, r3) = b3.as_chunks::<4>();
                for (((a0, a1), a2), a3) in c0.iter().zip(c1).zip(c2).zip(c3) {
                    sealed::SumAccumulator::push4(
                        acc,
                        [
                            f(&[&a0[0], &a1[0], &a2[0], &a3[0]]),
                            f(&[&a0[1], &a1[1], &a2[1], &a3[1]]),
                            f(&[&a0[2], &a1[2], &a2[2], &a3[2]]),
                            f(&[&a0[3], &a1[3], &a2[3], &a3[3]]),
                        ],
                    );
                }
                for (((v0, v1), v2), v3) in r0.iter().zip(r1).zip(r2).zip(r3) {
                    sealed::SumAccumulator::push(acc, f(&[v0, v1, v2, v3]));
                }
            }
            _ => {
                for k in 0..spatial {
                    refs.clear();
                    for (offset, input) in p.offsets.iter().zip(inputs) {
                        refs.push(&input.as_slice()[offset + k]);
                    }
                    sealed::SumAccumulator::push(acc, f(refs));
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
    let first_reserved = first_values.try_reserve_exact(first.0).is_ok();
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
    communicator.all_gather_into(&local, &mut partials[..]);
    partials.into_iter().fold(neutral, reduce)
}

fn prepare_many_refs<'v, T, C: CommunicatorCollectives>(
    communicator: &C,
    input_count: usize,
) -> Result<Vec<&'v T>, CollectiveError> {
    reserve_agreed_vec(communicator, input_count, None::<&'v T>)
}

fn prepare_map_reduce2<A, B, U, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    neutral: U,
    callback_name: &str,
    operation: u64,
) -> Result<MapPlan, CollectiveError>
where
    U: SupportedScalar,
{
    let communicator = left.pencil().topology().communicator();
    let lengths = [
        descriptor_len::<A, U, N, M>(left, 0, callback_name),
        descriptor_len::<B, U, N, M>(right, 0, callback_name),
    ];
    agree_descriptor::<_, _, N, M>(
        communicator,
        operation,
        descriptor_total(lengths, size_of::<U>().checked_mul(2)),
        |expected| {
            let descriptor = match (lengths[0], lengths[1]) {
                (Ok(_), Ok(_)) => (|| {
                    let mut left_words =
                        build_descriptor::<_, A, U, N, M>(left, operation, 0, callback_name)?;
                    let right_words =
                        build_descriptor::<_, B, U, N, M>(right, operation, 0, callback_name)?;
                    left_words
                        .try_reserve_exact(expected.ok_or(())?.saturating_sub(left_words.len()))
                        .map_err(|_| ())?;
                    left_words.extend(right_words);
                    for byte in neutral_bytes(neutral)? {
                        append_word(&mut left_words, u64::from(byte));
                    }
                    if Some(left_words.len()) != expected {
                        return Err(());
                    }
                    Ok(left_words)
                })(),
                _ => Err(()),
            };
            descriptor.ok()
        },
    )?;
    let shape = broadcast_shape(left.extra_shape(), right.extra_shape());
    if !collective_valid(communicator, shape.is_ok()) {
        return Err(shape
            .err()
            .unwrap_or(CollectiveError::CollectivePreconditionFailed));
    }
    let shape = shape?;
    let valid = left.pencil().same_layout(right.pencil()) && shape.is_some();
    if !collective_valid(communicator, valid) {
        return Err(CollectiveError::CollectivePreconditionFailed);
    }
    let shape = shape.expect("broadcast shape validated");
    let left_dims = left.extra_shape().dimensions();
    let right_dims = right.extra_shape().dimensions();
    let extra = extra_count(&shape).ok();
    // No element is visited for an empty extra shape, so the stride products
    // may overflow without affecting the reduction.
    let prepared = if extra == Some(0) {
        (Ok(Vec::new()), Ok(Vec::new()), Ok(Vec::new()))
    } else {
        (
            strides_for_dims(left_dims),
            strides_for_dims(right_dims),
            strides_for_dims(&shape),
        )
    };
    let preparation_error = prepared
        .0
        .as_ref()
        .err()
        .or_else(|| prepared.1.as_ref().err())
        .or_else(|| prepared.2.as_ref().err())
        .cloned();
    if !collective_valid(
        communicator,
        prepared.0.is_ok() && prepared.1.is_ok() && prepared.2.is_ok(),
    ) {
        return Err(preparation_error.unwrap_or(CollectiveError::CollectivePreconditionFailed));
    }
    let count = extra.and_then(|extra| left.pencil().local_len().checked_mul(extra));
    let global_count = extra.and_then(|extra| left.pencil().global_len().checked_mul(extra));
    if !collective_valid(communicator, count.is_some() && global_count.is_some()) {
        return Err(CollectiveError::CountOverflow);
    }
    Ok(MapPlan {
        left_strides: prepared.0?,
        right_strides: prepared.1?,
        output_strides: prepared.2?,
        spatial: left.pencil().local_len(),
        count: count.ok_or(CollectiveError::CountOverflow)?,
        global_count: global_count.ok_or(CollectiveError::CountOverflow)?,
        shape,
    })
}

fn neutral_bytes<U: SupportedScalar>(value: U) -> Result<Vec<u8>, ()> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size_of::<U>()).map_err(|_| ())?;
    value.append_le_bits(&mut bytes);
    if bytes.len() != size_of::<U>() {
        return Err(());
    }
    Ok(bytes)
}

fn broadcast_shape(
    left: &ExtraShape,
    right: &ExtraShape,
) -> Result<Option<Vec<usize>>, CollectiveError> {
    broadcast_shape_dims(left.dimensions(), right.dimensions())
}

fn broadcast_shape_dims(
    left: &[usize],
    right: &[usize],
) -> Result<Option<Vec<usize>>, CollectiveError> {
    if left.len() != right.len() {
        return Ok(None);
    }
    let mut shape = reserved_vec(left.len())?;
    for (&a, &b) in left.iter().zip(right) {
        let dimension = if a == b {
            a
        } else if a == 1 {
            b
        } else if b == 1 {
            a
        } else {
            return Ok(None);
        };
        shape.push(dimension);
    }
    Ok(Some(shape))
}

fn extra_count(shape: &[usize]) -> Result<usize, CollectiveError> {
    checked_product(shape).map_err(|_| CollectiveError::CountOverflow)
}
fn for_each_pair<A, B, F, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    plan: &MapPlan,
    mut f: F,
) where
    F: FnMut(&A, &B),
{
    let ls = left.as_slice();
    let rs = right.as_slice();
    if plan.count == 0 {
        return;
    }
    let extra = plan.count / plan.spatial;
    for linear in 0..extra {
        let mut li = 0;
        let mut ri = 0;
        for axis in 0..plan.shape.len() {
            let index = (linear / plan.output_strides[axis]) % plan.shape[axis];
            if left.extra_shape().dimensions()[axis] != 1 {
                li += index * plan.left_strides[axis];
            }
            if right.extra_shape().dimensions()[axis] != 1 {
                ri += index * plan.right_strides[axis];
            }
        }
        let lb = &ls[li * plan.spatial..(li + 1) * plan.spatial];
        let rb = &rs[ri * plan.spatial..(ri + 1) * plan.spatial];
        for (a, b) in lb.iter().zip(rb) {
            f(a, b);
        }
    }
}

fn for_each_pair_sum<A, B, U, F, const N: usize, const M: usize>(
    left: &PencilArrayView<'_, A, N, M>,
    right: &PencilArrayView<'_, B, N, M>,
    plan: &MapPlan,
    f: &mut F,
    acc: &mut U::SumAcc,
) where
    U: SupportedScalar,
    F: FnMut(&A, &B) -> U,
{
    let ls = left.as_slice();
    let rs = right.as_slice();
    if plan.count == 0 {
        return;
    }
    let extra = plan.count / plan.spatial;
    for linear in 0..extra {
        let mut li = 0;
        let mut ri = 0;
        for axis in 0..plan.shape.len() {
            let index = (linear / plan.output_strides[axis]) % plan.shape[axis];
            if left.extra_shape().dimensions()[axis] != 1 {
                li += index * plan.left_strides[axis];
            }
            if right.extra_shape().dimensions()[axis] != 1 {
                ri += index * plan.right_strides[axis];
            }
        }
        let lb = &ls[li * plan.spatial..(li + 1) * plan.spatial];
        let rb = &rs[ri * plan.spatial..(ri + 1) * plan.spatial];
        let (lc, lr) = lb.as_chunks::<4>();
        let (rc, rr) = rb.as_chunks::<4>();
        for (la, ra) in lc.iter().zip(rc) {
            let v = [
                f(&la[0], &ra[0]),
                f(&la[1], &ra[1]),
                f(&la[2], &ra[2]),
                f(&la[3], &ra[3]),
            ];
            sealed::SumAccumulator::push4(acc, v);
        }
        for (a, b) in lr.iter().zip(rr) {
            sealed::SumAccumulator::push(acc, f(a, b));
        }
    }
}

fn sum_layout<L, T, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
) -> Result<T, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    T: SupportedScalar,
{
    prepare_layout::<L, T, T, N, M>(layout, operation, 0, type_name::<()>())?;
    let communicator = layout.pencil().topology().communicator();
    let mut acc = <T::SumAcc as sealed::SumAccumulator<T>>::new();
    let (chunks, remainder) = layout.as_slice().as_chunks::<4>();
    for &chunk in chunks {
        sealed::SumAccumulator::push4(&mut acc, chunk);
    }
    for &value in remainder {
        sealed::SumAccumulator::push(&mut acc, value);
    }
    let (local, local_flags) = sealed::SumAccumulator::finish(acc);
    let value = agree_sum_result(communicator, local)?;
    T::collective_sum(communicator, value, local_flags)
}

fn extreme_layout<L, T, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    minimum: bool,
) -> Result<Option<T>, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    T: OrderedScalar,
{
    mapped_extreme_layout(layout, operation, minimum, type_name::<()>(), |value| {
        *value
    })
}

fn norm_layout<L, T, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
) -> Result<T::Norm, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    T: SupportedScalar,
{
    let global_count =
        prepare_layout::<L, T, T::Norm, N, M>(layout, operation, 0, type_name::<()>())?;
    Ok(norm_values(
        layout.pencil().topology().communicator(),
        layout.as_slice(),
        global_count,
    ))
}

fn truth_layout<L, T, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    any_operation: bool,
) -> Result<bool, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    T: TruthValue,
{
    by_truth_layout(
        layout,
        operation,
        any_operation,
        true,
        type_name::<()>(),
        |value| TruthValue::truth(*value),
    )
}

fn by_truth_layout<L, T, F, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    any_operation: bool,
    short_circuit: bool,
    callback_name: &str,
    mut predicate: F,
) -> Result<bool, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    F: FnMut(&T) -> bool,
{
    let _ = prepare_layout::<L, T, bool, N, M>(layout, operation, 0, callback_name)?;
    let local = if short_circuit {
        // The direct any/all forms stop at the first deciding element.
        if any_operation {
            layout.as_slice().iter().any(&mut predicate)
        } else {
            layout.as_slice().iter().all(&mut predicate)
        }
    } else if any_operation {
        layout
            .as_slice()
            .iter()
            .fold(false, |result, value| result | predicate(value))
    } else {
        layout
            .as_slice()
            .iter()
            .fold(true, |result, value| result & predicate(value))
    };
    let communicator = layout.pencil().topology().communicator();
    let local_word = i32::from(local);
    let mut result = 0i32;
    let operation = if any_operation {
        SystemOperation::max()
    } else {
        SystemOperation::min()
    };
    communicator.all_reduce_into(&local_word, &mut result, operation);
    Ok(result != 0)
}

fn mapped_sum_layout<L, T, U, F, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    mut f: F,
) -> Result<U, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    U: SupportedScalar,
    F: FnMut(&T) -> U,
{
    let _ = prepare_layout::<L, T, U, N, M>(layout, operation, 0, type_name::<F>())?;
    let communicator = layout.pencil().topology().communicator();
    let mut partials = U::prepare_collective_sum(communicator)?;
    let mut acc = <U::SumAcc as sealed::SumAccumulator<U>>::new();
    let (chunks, remainder) = layout.as_slice().as_chunks::<4>();
    for chunk in chunks {
        let v = [f(&chunk[0]), f(&chunk[1]), f(&chunk[2]), f(&chunk[3])];
        sealed::SumAccumulator::push4(&mut acc, v);
    }
    for value in remainder {
        sealed::SumAccumulator::push(&mut acc, f(value));
    }
    let (local, flags) = sealed::SumAccumulator::finish(acc);
    finish_sum_prepared(communicator, local, flags, &mut partials)
}

fn mapped_extreme_layout<L, T, U, F, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    minimum: bool,
    callback_name: &str,
    mut f: F,
) -> Result<Option<U>, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    U: OrderedScalar,
    F: FnMut(&T) -> U,
{
    let global_count = prepare_layout::<L, T, U, N, M>(layout, operation, 0, callback_name)?;
    let communicator = layout.pencil().topology().communicator();
    let mut local = U::local_extreme(&[], minimum);
    let mut flags = [0_u32; 6];
    for value in layout.as_slice() {
        let mapped = f(value);
        local = U::local_extreme(&[local, mapped], minimum);
        flags = merge_nonfinite_flags(flags, mapped.nonfinite_flags());
    }
    Ok(finish_extreme(
        communicator,
        local,
        flags,
        minimum,
        global_count,
    ))
}

fn finish_extreme<U, C: CommunicatorCollectives>(
    communicator: &C,
    local: U,
    local_flags: [u32; 6],
    minimum: bool,
    global_count: usize,
) -> Option<U>
where
    U: OrderedScalar,
{
    let result = U::collective_extreme(communicator, local, minimum);
    let flags = collective_flags(communicator, local_flags);
    if global_count == 0 {
        None
    } else if flags[0] != 0 {
        Some(U::nan_value())
    } else {
        Some(result)
    }
}

fn mapped_norm_layout<L, T, U, F, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    mut f: F,
) -> Result<U::Norm, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
    U: SupportedScalar,
    F: FnMut(&T) -> U,
{
    let global_count =
        prepare_layout::<L, T, U::Norm, N, M>(layout, operation, 0, type_name::<F>())?;
    let communicator = layout.pencil().topology().communicator();
    let mut state = NormState::default();
    for value in layout.as_slice() {
        state.push(f(value));
    }
    Ok(state.finish(communicator, global_count))
}

fn finish_sum_prepared<T, C: CommunicatorCollectives>(
    communicator: &C,
    local: Result<T, CollectiveError>,
    local_flags: [u32; 6],
    partials: &mut Vec<T>,
) -> Result<T, CollectiveError>
where
    T: SupportedScalar,
{
    let value = agree_sum_result(communicator, local)?;
    T::collective_sum_prepared(communicator, value, local_flags, partials)
}

fn agree_sum_result<T, C: CommunicatorCollectives>(
    communicator: &C,
    local: Result<T, CollectiveError>,
) -> Result<T, CollectiveError> {
    let local_overflow = matches!(local.as_ref().err(), Some(CollectiveError::IntegerOverflow));
    if !collective_valid(communicator, local.is_ok()) {
        let local_word = i32::from(local_overflow);
        let mut global_overflow = 0i32;
        communicator.all_reduce_into(&local_word, &mut global_overflow, SystemOperation::max());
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
        self.flags = merge_nonfinite_flags(self.flags, value.nonfinite_flags());
        let a = value.norm_abs();
        if a.is_infinite() {
            self.scale = f64::INFINITY;
            return;
        }
        if a == 0.0 || a.is_nan() || self.scale.is_infinite() {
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
        let flags = collective_flags(communicator, self.flags);
        if flags[0] != 0 || flags[3] != 0 {
            return R::from_f64(f64::NAN);
        }
        let mut global_scale = 0.0_f64;
        communicator.all_reduce_into(&self.scale, &mut global_scale, SystemOperation::max());
        if let Some(edge) = norm_edge(flags, global_scale, global_count) {
            return edge;
        }
        let ratio = self.scale / global_scale;
        let local_scaled = (self.ssq * ratio) * ratio;
        let mut global_ssq = 0.0_f64;
        communicator.all_reduce_into(&local_scaled, &mut global_ssq, SystemOperation::sum());
        R::from_f64(global_scale * global_ssq.sqrt())
    }
}

fn norm_edge<R: NormOutput>(flags: [u32; 6], global_scale: f64, global_count: usize) -> Option<R> {
    if flags[1] != 0
        || flags[2] != 0
        || flags[4] != 0
        || flags[5] != 0
        || global_scale.is_infinite()
    {
        Some(R::from_f64(f64::INFINITY))
    } else if global_scale == 0.0 || global_count == 0 {
        Some(R::from_f64(0.0))
    } else {
        None
    }
}

fn norm_values<T, C: CommunicatorCollectives>(
    communicator: &C,
    values: &[T],
    global_count: usize,
) -> T::Norm
where
    T: SupportedScalar,
{
    let local_flags = values_nonfinite_flags(values.iter().copied());
    let flags = collective_flags(communicator, local_flags);
    if flags[0] != 0 || flags[3] != 0 {
        return <T::Norm as NormOutput>::from_f64(f64::NAN);
    }

    let local_max = values
        .iter()
        .copied()
        .map(SupportedScalar::norm_abs)
        .fold(0.0_f64, f64::max);
    let mut global_max = 0.0_f64;
    communicator.all_reduce_into(&local_max, &mut global_max, SystemOperation::max());
    if let Some(edge) = norm_edge(flags, global_max, global_count) {
        return edge;
    }

    let local_scaled = values.iter().copied().fold(0.0_f64, |sum, value| {
        let ratio = value.norm_abs() / global_max;
        sum + ratio * ratio
    });
    let mut global_scaled = 0.0_f64;
    communicator.all_reduce_into(&local_scaled, &mut global_scaled, SystemOperation::sum());
    <T::Norm as NormOutput>::from_f64(global_max * global_scaled.sqrt())
}

fn prepare_layout<L, T, U, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    root_word: u64,
    callback_name: &str,
) -> Result<usize, CollectiveError>
where
    L: LocalArrayLayout<T, N, M>,
{
    let communicator = layout.pencil().topology().communicator();
    let lengths = [descriptor_len::<T, U, N, M>(
        layout,
        root_word,
        callback_name,
    )];
    agree_descriptor::<_, _, N, M>(
        communicator,
        operation,
        descriptor_total(lengths, Some(0)),
        |expected_len| {
            expected_len.and_then(|_| {
                build_descriptor::<L, T, U, N, M>(layout, operation, root_word, callback_name).ok()
            })
        },
    )?;

    let global_count = layout
        .extra_shape()
        .element_count()
        .checked_mul(layout.pencil().global_len())
        .ok_or(CollectiveError::CountOverflow);
    agree_preflight(
        communicator,
        global_count,
        CollectiveError::CollectivePreconditionFailed,
    )
}

fn descriptor_len<T, U, const N: usize, const M: usize>(
    layout: &impl LocalArrayLayout<T, N, M>,
    root_word: u64,
    callback_name: &str,
) -> Result<usize, ()> {
    let mut length = 0usize;
    let add = |length: &mut usize, value: usize| -> Result<(), ()> {
        *length = length.checked_add(value).ok_or(())?;
        Ok(())
    };
    add(&mut length, 5)?; // schema, layout, operation, spatial rank, topology rank
    add(&mut length, N)?; // global spatial shape
    add(&mut length, M)?; // ordered decomposition
    add(&mut length, N)?; // memory permutation
    add(&mut length, 1 + layout.extra_shape().dimensions().len())?;
    add(&mut length, M)?; // process grid
    add(&mut length, 1)?; // root word
    add(&mut length, 4)?; // size/alignment for both Rust types
    add(&mut length, 1 + type_name::<T>().len())?;
    add(&mut length, 1 + type_name::<U>().len())?;
    add(&mut length, 1 + callback_name.len())?;
    let _ = root_word;
    length.checked_mul(2).ok_or(())
}

fn build_descriptor<L, T, U, const N: usize, const M: usize>(
    layout: &L,
    operation: u64,
    root_word: u64,
    callback_name: &str,
) -> Result<Vec<u32>, ()>
where
    L: LocalArrayLayout<T, N, M>,
{
    let length = descriptor_len::<T, U, N, M>(layout, root_word, callback_name)?;
    let mut descriptor = Vec::new();
    descriptor.try_reserve_exact(length).map_err(|_| ())?;
    append_word(&mut descriptor, DESCRIPTOR_SCHEMA);
    append_word(&mut descriptor, LAYOUT_COLUMN_MAJOR);
    append_word(&mut descriptor, operation);
    append_word(&mut descriptor, u64::try_from(N).map_err(|_| ())?);
    append_word(&mut descriptor, u64::try_from(M).map_err(|_| ())?);
    append_usizes(&mut descriptor, layout.pencil().global_shape())?;
    for axis in layout.pencil().decomposition() {
        append_word(
            &mut descriptor,
            u64::try_from(axis.index()).map_err(|_| ())?,
        );
    }
    for axis in layout.pencil().permutation().axes() {
        append_word(
            &mut descriptor,
            u64::try_from(axis.index()).map_err(|_| ())?,
        );
    }
    append_word(
        &mut descriptor,
        u64::try_from(layout.extra_shape().dimensions().len()).map_err(|_| ())?,
    );
    append_usizes(&mut descriptor, layout.extra_shape().dimensions())?;
    append_usizes(&mut descriptor, layout.pencil().topology().process_grid())?;
    append_word(&mut descriptor, root_word);
    append_word(&mut descriptor, size_of::<T>() as u64);
    append_word(&mut descriptor, align_of::<T>() as u64);
    append_word(&mut descriptor, size_of::<U>() as u64);
    append_word(&mut descriptor, align_of::<U>() as u64);
    append_type_name(&mut descriptor, type_name::<T>())?;
    append_type_name(&mut descriptor, type_name::<U>())?;
    append_type_name(&mut descriptor, callback_name)?;
    if descriptor.len() != length {
        return Err(());
    }
    Ok(descriptor)
}

fn append_word(words: &mut Vec<u32>, value: u64) {
    words.push(value as u32);
    words.push((value >> 32) as u32);
}

fn append_usizes(words: &mut Vec<u32>, values: &[usize]) -> Result<(), ()> {
    for &value in values {
        append_word(words, u64::try_from(value).map_err(|_| ())?);
    }
    Ok(())
}

fn append_type_name(words: &mut Vec<u32>, name: &str) -> Result<(), ()> {
    append_word(words, u64::try_from(name.len()).map_err(|_| ())?);
    for byte in name.bytes() {
        append_word(words, u64::from(byte));
    }
    Ok(())
}

fn collective_descriptor<C: CommunicatorCollectives>(
    communicator: &C,
    descriptor: Option<Vec<u32>>,
    expected_len: Option<usize>,
) -> Result<Vec<u32>, CollectiveError> {
    let mut ready = false;
    let mut minimum = None;
    let mut maximum = None;
    if let (Some(words), Some(length)) = (&descriptor, expected_len)
        && words.len() == length
        && Count::try_from(length).is_ok()
    {
        let mut min_words = Vec::new();
        let mut max_words = Vec::new();
        let min_ok = min_words.try_reserve_exact(length).is_ok();
        let max_ok = max_words.try_reserve_exact(length).is_ok();
        if min_ok && max_ok {
            min_words.resize(length, 0);
            max_words.resize(length, 0);
            minimum = Some(min_words);
            maximum = Some(max_words);
            ready = true;
        }
    }
    if !collective_valid(communicator, ready) {
        return Err(CollectiveError::PreparationFailed);
    }
    let words = descriptor.expect("collective descriptor preparation succeeded");
    let mut minimum = minimum.expect("collective descriptor minimum is prepared");
    let mut maximum = maximum.expect("collective descriptor maximum is prepared");
    communicator.all_reduce_into(
        words.as_slice(),
        minimum.as_mut_slice(),
        SystemOperation::min(),
    );
    communicator.all_reduce_into(
        words.as_slice(),
        maximum.as_mut_slice(),
        SystemOperation::max(),
    );
    if minimum != maximum {
        return Err(CollectiveError::CollectiveDescriptorMismatch);
    }
    Ok(words)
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
    let header = [
        DESCRIPTOR_SCHEMA,
        operation,
        u64::try_from(N).unwrap_or(INVALID_WORD),
        u64::try_from(M).unwrap_or(INVALID_WORD),
        expected
            .and_then(|length| u64::try_from(length).ok())
            .unwrap_or(INVALID_WORD),
    ];
    if !agree_header(communicator, header) {
        return Err(CollectiveError::CollectiveDescriptorMismatch);
    }
    collective_descriptor(communicator, prepare(expected), expected)?;
    Ok(())
}

fn descriptor_total(
    lengths: impl IntoIterator<Item = Result<usize, ()>>,
    neutral_words: Option<usize>,
) -> Option<usize> {
    neutral_words.and_then(|neutral| {
        lengths
            .into_iter()
            .try_fold(neutral, |total, length| total.checked_add(length.ok()?))
    })
}

fn collective_flags<C: CommunicatorCollectives>(communicator: &C, local: [u32; 6]) -> [u32; 6] {
    let mut global = [0u32; 6];
    communicator.all_reduce_into(&local[..], &mut global[..], SystemOperation::max());
    global
}

fn values_nonfinite_flags<T>(values: impl IntoIterator<Item = T>) -> [u32; 6]
where
    T: SupportedScalar,
{
    values.into_iter().fold([0u32; 6], |flags, value| {
        merge_nonfinite_flags(flags, value.nonfinite_flags())
    })
}

macro_rules! impl_float_nonfinite_helpers {
    ($ty:ty, $complex:ty, $sum_component:ident, $complex_flags:ident) => {
        fn $sum_component(value: $ty, nan: u32, positive: u32, negative: u32) -> $ty {
            match resolve_sum_nonfinite(nan, positive, negative) {
                SumNonFiniteOutcome::UseReduced => value,
                SumNonFiniteOutcome::PosInf => <$ty>::INFINITY,
                SumNonFiniteOutcome::NegInf => <$ty>::NEG_INFINITY,
                SumNonFiniteOutcome::Nan => <$ty>::NAN,
            }
        }

        fn $complex_flags(value: $complex) -> [u32; 6] {
            [
                u32::from(value.re.is_nan()),
                u32::from(value.re.is_infinite() && value.re.is_sign_positive()),
                u32::from(value.re.is_infinite() && value.re.is_sign_negative()),
                u32::from(value.im.is_nan()),
                u32::from(value.im.is_infinite() && value.im.is_sign_positive()),
                u32::from(value.im.is_infinite() && value.im.is_sign_negative()),
            ]
        }
    };
}

impl_float_nonfinite_helpers!(f32, Complex32, sum_component_f32, complex_flags_f32);
impl_float_nonfinite_helpers!(f64, Complex64, sum_component_f64, complex_flags_f64);

fn prepare_integer_collective_sum<T, C>(communicator: &C) -> Result<Vec<T>, CollectiveError>
where
    T: CheckedSum,
    C: CommunicatorCollectives,
{
    reserve_agreed_vec(
        communicator,
        communicator_size(communicator)?,
        Some(T::zero_for_sum()),
    )
}

fn integer_collective_sum<T, C>(communicator: &C, local: T) -> Result<T, CollectiveError>
where
    T: CheckedSum,
    C: CommunicatorCollectives,
{
    let mut partials = prepare_integer_collective_sum(communicator)?;
    integer_collective_sum_prepared(communicator, local, &mut partials)
}

fn integer_collective_sum_prepared<T, C>(
    communicator: &C,
    local: T,
    partials: &mut [T],
) -> Result<T, CollectiveError>
where
    T: CheckedSum,
    C: CommunicatorCollectives,
{
    // ponytail: one checked scalar partial per rank is the deliberate O(P)
    // ceiling; a custom MPI integer operation would not provide the required
    // identical rank-order overflow result.
    communicator.all_gather_into(&local, partials);
    partials
        .iter()
        .copied()
        .try_fold(T::zero_for_sum(), |sum, value| {
            sum.checked_add_for_sum(value)
        })
}

trait CheckedSum: Equivalence + Copy {
    fn zero_for_sum() -> Self;
    fn checked_add_for_sum(self, rhs: Self) -> Result<Self, CollectiveError>;
}

macro_rules! impl_checked_sum {
    ($($ty:ty),+ $(,)?) => {$(
        impl CheckedSum for $ty {
            fn zero_for_sum() -> Self { 0 }
            fn checked_add_for_sum(self, rhs: Self) -> Result<Self, CollectiveError> {
                self.checked_add(rhs).ok_or(CollectiveError::IntegerOverflow)
            }
        }
    )+};
}
impl_checked_sum!(i8, i16, i32, i64, u8, u16, u32, u64);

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
    let global_count =
        prepare_layout::<_, T, T, N, M>(view, OP_GATHER, root_word, type_name::<()>())?;
    let size = view.pencil().topology().size();
    let root_rank = parsed_root.and_then(|value| i32::try_from(value).ok());
    let root_valid = root_rank.is_some_and(|rank| rank >= 0 && rank < communicator.size());
    if !collective_valid(communicator, root_valid) {
        return Err(if root_valid {
            CollectiveError::CollectivePreconditionFailed
        } else {
            CollectiveError::RootOutOfBounds {
                root: parsed_root
                    .and_then(|value| i64::try_from(value).ok())
                    .unwrap_or(-1),
                size,
            }
        });
    }
    if size_of::<T>() == 0 {
        if !collective_valid(communicator, false) {
            return Err(CollectiveError::ZeroSizedTypeUnsupported);
        }
        unreachable!("zero-sized gather type agreement returned success")
    }
    let (root, root_rank) = parsed_root
        .zip(root_rank)
        .expect("collective root validation succeeded");
    let metadata = build_gather_metadata(view, global_count);
    let metadata_ok = metadata.is_ok();
    if !collective_valid(communicator, metadata_ok) {
        return Err(metadata
            .err()
            .unwrap_or(CollectiveError::CollectivePreconditionFailed));
    }
    let metadata = metadata.expect("collective gather metadata validation succeeded");

    let rank = usize::try_from(communicator.rank()).ok();
    let local_first =
        if view.is_empty() { Some(size) } else { rank }.and_then(|value| u64::try_from(value).ok());
    let local = rank.zip(u64::try_from(view.len()).ok()).zip(local_first);
    let count_ok = local.is_some() && Count::try_from(view.len()).is_ok();
    if !collective_valid(communicator, count_ok) {
        return Err(if count_ok {
            CollectiveError::CollectivePreconditionFailed
        } else {
            CollectiveError::CountOverflow
        });
    }
    let ((rank, local_count), local_first) = local.expect("collective count validation succeeded");
    let mut maximum_count = 0u64;
    communicator.all_reduce_into(&local_count, &mut maximum_count, SystemOperation::max());
    let mut first_nonempty = 0u64;
    communicator.all_reduce_into(&local_first, &mut first_nonempty, SystemOperation::min());
    // The shared layout determines every block count. Even a local discrepancy
    // must reach the same final agreement as a failed root allocation.
    let metadata_consistent = usize::try_from(maximum_count).ok() == Some(metadata.maximum_count)
        && usize::try_from(first_nonempty).ok() == Some(metadata.first_nonempty);
    let mut root_buffers = None;
    let mut allocation_error = None;
    if metadata_consistent && rank == root {
        let mut global = Vec::new();
        if global.try_reserve_exact(global_count).is_err() {
            allocation_error = Some(CollectiveError::AllocationFailed {
                elements: global_count,
            });
        } else {
            let mut scratch = Vec::new();
            if scratch.try_reserve_exact(metadata.maximum_count).is_err() {
                allocation_error = Some(CollectiveError::AllocationFailed {
                    elements: metadata.maximum_count,
                });
            } else {
                root_buffers = Some((global, scratch));
            }
        }
    }
    if !collective_valid(
        communicator,
        metadata_consistent && allocation_error.is_none(),
    ) {
        return Err(allocation_error.unwrap_or(CollectiveError::CollectivePreconditionFailed));
    }

    let gather_communicator = communicator.duplicate();
    if global_count != 0 && metadata.first_nonempty != root && rank == metadata.first_nonempty {
        let seed = &view.as_slice()[0];
        gather_communicator
            .process_at_rank(root_rank)
            .send_with_tag(seed, GATHER_SEED_TAG);
    }

    if rank == root {
        let (global, scratch) = root_buffers
            .as_mut()
            .expect("root allocation agreement created root buffers");
        let seed = if global_count == 0 {
            None
        } else if metadata.first_nonempty == root {
            Some(view.as_slice()[0])
        } else {
            Some(
                gather_communicator
                    .process_at_rank(i32::try_from(metadata.first_nonempty).expect("rank fits MPI"))
                    .receive_with_tag::<T>(GATHER_SEED_TAG)
                    .0,
            )
        };
        if let Some(seed) = seed {
            global.resize_with(global_count, || seed);
            scratch.resize_with(metadata.maximum_count, || seed);
        }

        // Pre-existing code; rewritten only because newer clippy (needless_range_loop) rejects the index loop.
        for (source_rank, block) in metadata.blocks.iter().enumerate().take(size) {
            if source_rank == root {
                unpack_block(global, view.as_slice(), view.pencil(), block);
            } else {
                let scratch_block = &mut scratch[..block.count];
                gather_communicator
                    .process_at_rank(i32::try_from(source_rank).expect("rank fits MPI"))
                    .receive_into_with_tag(scratch_block, GATHER_PAYLOAD_TAG);
                unpack_block(global, scratch_block, view.pencil(), block);
            }
        }
        Ok(Some(std::mem::take(global)))
    } else {
        for source_rank in 0..size {
            if source_rank == rank {
                gather_communicator
                    .process_at_rank(root_rank)
                    .send_with_tag(view.as_slice(), GATHER_PAYLOAD_TAG);
                break;
            }
        }
        Ok(None)
    }
}

#[derive(Debug)]
struct GatherBlock<const N: usize> {
    ranges: [Range<usize>; N],
    local_shape_memory: [usize; N],
    spatial_count: usize,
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
        let local_shape = std::array::from_fn(|axis| ranges[axis].len());
        let spatial_count =
            checked_product(&local_shape).map_err(|_| CollectiveError::CountOverflow)?;
        let count = spatial_count
            .checked_mul(view.extra_shape().element_count())
            .ok_or(CollectiveError::CountOverflow)?;
        Count::try_from(count).map_err(|_| CollectiveError::CountOverflow)?;
        slots[rank] = Some(GatherBlock {
            ranges,
            local_shape_memory: view.pencil().permutation().permute(local_shape),
            spatial_count,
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
    for axis in (0..M).rev() {
        coordinates[axis] += 1;
        if coordinates[axis] < grid[axis] {
            return true;
        }
        coordinates[axis] = 0;
    }
    false
}

fn unpack_block<T, const N: usize, const M: usize>(
    destination: &mut [T],
    physical: &[T],
    pencil: &Pencil<N, M>,
    block: &GatherBlock<N>,
) where
    T: Copy,
{
    if block.count == 0 {
        return;
    }
    let global_spatial_shape = pencil.global_shape();
    let global_spatial_count = pencil.global_len();
    let mut global_strides = [0usize; N];
    let mut stride = 1usize;
    for axis in 0..N {
        global_strides[axis] = stride;
        stride *= global_spatial_shape[axis];
    }
    let extra_count = block.count / block.spatial_count;
    for (physical_offset, &physical_value) in physical.iter().enumerate() {
        let extra_offset = physical_offset / block.spatial_count;
        let mut remainder = physical_offset % block.spatial_count;
        let mut memory_coordinates = [0usize; N];
        for (axis, coordinate) in memory_coordinates.iter_mut().enumerate() {
            let extent = block.local_shape_memory[axis];
            *coordinate = remainder % extent;
            remainder /= extent;
        }
        let mut global_coordinates = [0usize; N];
        for (memory_axis, &local_coordinate) in memory_coordinates.iter().enumerate() {
            let logical_axis = pencil.permutation().axes()[memory_axis].index();
            global_coordinates[logical_axis] = block.ranges[logical_axis].start + local_coordinate;
        }
        let mut global_spatial_offset = 0usize;
        for (logical_axis, &coordinate) in global_coordinates.iter().enumerate() {
            global_spatial_offset += coordinate * global_strides[logical_axis];
        }
        let global_offset = global_spatial_offset + extra_offset * global_spatial_count;
        debug_assert!(extra_offset < extra_count);
        destination[global_offset] = physical_value;
    }
}

#[cfg(test)]
mod tests {
    use super::{NormState, advance_coordinates};
    use num_complex::Complex64;

    #[test]
    fn gather_tags_are_distinct() {
        assert_eq!(super::GATHER_SEED_TAG, 0x4741);
        assert_eq!(super::GATHER_PAYLOAD_TAG, 0x4742);
        assert_ne!(super::GATHER_SEED_TAG, super::GATHER_PAYLOAD_TAG);
    }

    fn norm_state_value(state: &NormState) -> f64 {
        state.scale * state.ssq.sqrt()
    }

    #[test]
    fn coordinate_increment_visits_the_last_tuple_once() {
        let mut coordinates = [0usize, 0usize];
        let grid = [2usize, 3usize];
        let mut count = 1;
        while advance_coordinates(&mut coordinates, grid) {
            count += 1;
        }
        assert_eq!(count, 6);
        assert_eq!(coordinates, [0, 0]);
    }

    #[test]
    fn norm_state_order_independent() {
        let expected = 30.0_f64.sqrt();
        for values in [[1.0_f64, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]] {
            let mut state = NormState::default();
            for value in values {
                state.push(value);
            }
            let result = norm_state_value(&state);
            assert!((result - expected).abs() / expected < 1.0e-12);
        }
    }

    #[test]
    fn norm_state_large_values_stay_finite() {
        let mut state = NormState::default();
        state.push(3.0e300_f64);
        state.push(4.0e300_f64);
        let result = norm_state_value(&state);
        assert!(result.is_finite());
        assert!((result - 5.0e300).abs() / 5.0e300 < 1.0e-12);
    }

    #[test]
    fn norm_state_small_values_stay_nonzero() {
        let mut state = NormState::default();
        state.push(3.0e-300_f64);
        state.push(4.0e-300_f64);
        let result = norm_state_value(&state);
        assert!(result != 0.0);
        assert!((result - 5.0e-300).abs() / 5.0e-300 < 1.0e-12);
    }

    #[test]
    fn norm_state_subnormal_values_are_exact() {
        let q = f64::from_bits(1);
        for values in [[3.0 * q, 4.0 * q], [4.0 * q, 3.0 * q]] {
            let mut state = NormState::default();
            for value in values {
                state.push(value);
            }
            assert_eq!(norm_state_value(&state).to_bits(), (5.0 * q).to_bits());
        }
    }

    #[test]
    fn norm_state_signed_zeros_stay_zero() {
        let mut state = NormState::default();
        state.push(0.0_f64);
        state.push(-0.0_f64);
        assert_eq!(state.scale, 0.0);
        assert_eq!(state.ssq, 0.0);
    }

    #[test]
    fn norm_state_nan_is_flagged_and_skipped() {
        let mut state = NormState::default();
        state.push(1.0_f64);
        state.push(f64::NAN);
        state.push(2.0_f64);
        assert_ne!(state.flags[0], 0);
        assert_eq!(state.scale, 2.0);
    }

    #[test]
    fn norm_state_infinity_is_flagged() {
        let mut state = NormState::default();
        state.push(1.0_f64);
        state.push(f64::INFINITY);
        state.push(2.0_f64);
        assert_eq!(state.scale, f64::INFINITY);
        assert_ne!(state.flags[1], 0);
    }

    #[test]
    fn norm_state_complex_uses_magnitude() {
        let mut state = NormState::default();
        state.push(Complex64::new(3.0, 4.0));
        assert_eq!(norm_state_value(&state), 5.0);
    }
}
