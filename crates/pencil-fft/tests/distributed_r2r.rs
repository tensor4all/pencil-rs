//! Distributed DCT/DST and Hartley coverage on the unified [`MpiFftPlan`].
//!
//! Every case compares a run against a direct-sum oracle built from the
//! analytic cosine/sine/Hartley coefficients, indexed by logical global
//! coordinates rather than by buffer order. The matrix covers both precisions,
//! real and complex values, all eight DCT/DST kinds plus the DHT, both norms,
//! both layouts, point-to-point overlap, in-place and out-of-place runs,
//! batch remainders, single local or distributed axes, a two-dimensional
//! process grid, and the collective negative contracts.
//!
//! One MPI binary per invocation: the single test initializes MPI once and
//! drops every topology and array before the universe is released. Run it with
//! `mpiexec --oversubscribe -n {1,4,6} ... --test-threads=1`.
//!
//! [`MpiFftPlan`]: pencil_fft::MpiFftPlan

#[path = "support/array.rs"]
mod array;
#[path = "support/axes.rs"]
mod axes;
#[path = "distributed_r2r/dht_contract.rs"]
mod dht_contract;
#[path = "support/mismatch.rs"]
mod mismatch;
#[path = "support/overlap.rs"]
mod overlap;
#[path = "support/r2r_oracle.rs"]
mod r2r_oracle;
#[path = "support/timing.rs"]
mod timing;
#[path = "distributed_r2r/unified.rs"]
mod unified;

use std::fmt::Debug;

use mpi::{
    collective::{CommunicatorCollectives, SystemOperation},
    datatype::Equivalence,
    traits::*,
};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArrayViewMut, SpatialAxis};
use pencil_fft::{Complex, FftError, R2rScalar};
use r2r_oracle::{dht_factor, dht_oracle, product, r2r_factor, row_offset, tensor_oracle, unravel};

trait TestValue:
    R2rScalar + tenferro_tensor::TensorScalar + Equivalence + Copy + Debug + PartialEq
{
    fn from_parts(real: f64, imaginary: f64) -> Self;
    fn parts(value: Self) -> Complex<f64>;
    fn tolerance() -> (f64, f64);
}

macro_rules! impl_test_value {
    (real $t:ty => $tol:expr) => {
        impl TestValue for $t {
            fn from_parts(real: f64, _: f64) -> Self {
                real as $t
            }
            fn parts(value: Self) -> Complex<f64> {
                Complex::new(value as f64, 0.0)
            }
            fn tolerance() -> (f64, f64) {
                $tol
            }
        }
    };
    (complex $t:ty => $tol:expr) => {
        impl TestValue for Complex<$t> {
            fn from_parts(real: f64, imag: f64) -> Self {
                Complex::new(real as $t, imag as $t)
            }
            fn parts(value: Self) -> Complex<f64> {
                Complex::new(value.re as f64, value.im as f64)
            }
            fn tolerance() -> (f64, f64) {
                $tol
            }
        }
    };
}

impl_test_value!(real f32 => (3e-4, 3e-5));
impl_test_value!(real f64 => (2e-10, 2e-12));
impl_test_value!(complex f32 => (4e-4, 4e-5));
impl_test_value!(complex f64 => (2e-10, 2e-12));

fn value_tensor<T: TestValue, const N: usize>(
    shape: [usize; N],
    extra: &[usize],
    seed: f64,
) -> Vec<Complex<f64>> {
    let mut full_shape = shape.to_vec();
    full_shape.extend(extra);
    let mut values = Vec::with_capacity(product(&full_shape));
    for linear in 0..product(&full_shape) {
        let coordinates = unravel(linear, &full_shape);
        let spatial = &coordinates[..N];
        let extra_coordinates = &coordinates[N..];
        let mut real = 0.217 + seed * 0.013;
        let mut imaginary = -0.319 - seed * 0.017;
        for (axis, &coordinate) in extra_coordinates.iter().enumerate() {
            real += (axis + 2) as f64 * (coordinate + 1) as f64 * 0.071;
            imaginary -= (axis + 3) as f64 * (coordinate + 2) as f64 * 0.043;
        }
        for (axis, &coordinate) in spatial.iter().enumerate() {
            real += (axis + 1) as f64 * (coordinate + 1) as f64 * 0.173;
            real += ((coordinate + axis + 2) as f64 * 0.31 + seed).sin() * 0.029;
            imaginary += (axis + 2) as f64 * (coordinate + 2) as f64 * 0.119;
            imaginary += ((coordinate + axis + 3) as f64 * 0.27 - seed).cos() * 0.023;
        }
        for left in 0..spatial.len() {
            for right in left + 1..spatial.len() {
                real += 0.0091
                    * (left + 1) as f64
                    * (right + 2) as f64
                    * (spatial[left] + 1) as f64
                    * (spatial[right] + 2) as f64;
                imaginary -= 0.0063
                    * (left + 2) as f64
                    * (right + 1) as f64
                    * (spatial[left] + 2) as f64
                    * (spatial[right] + 1) as f64;
            }
        }
        values.push(T::parts(T::from_parts(real, imaginary)));
    }
    values
}

fn raw_offsets<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    extra: &ExtraShape,
    length: usize,
) -> Vec<usize> {
    let permutation = pencil.permutation().axes().map(SpatialAxis::index);
    let local_shape: [usize; N] =
        std::array::from_fn(|memory_axis| pencil.local_ranges()[permutation[memory_axis]].len());
    let mut physical_shape = local_shape.to_vec();
    physical_shape.extend(extra.dimensions());
    let mut global_shape = pencil.global_shape().to_vec();
    global_shape.extend(extra.dimensions());
    let mut offsets = Vec::with_capacity(length);
    for linear in 0..length {
        let physical = unravel(linear, &physical_shape);
        let mut spatial = [0usize; N];
        for (memory_axis, &logical_axis) in permutation.iter().enumerate() {
            spatial[logical_axis] =
                pencil.local_ranges()[logical_axis].start + physical[memory_axis];
        }
        let mut global = spatial.to_vec();
        global.extend(&physical[N..]);
        offsets.push(row_offset(&global_shape, &global));
    }
    offsets
}

fn fill_slice<T: TestValue, const N: usize, const M: usize>(
    storage: &mut [T],
    pencil: &Pencil<N, M>,
    extra: &ExtraShape,
    values: &[Complex<f64>],
) {
    let offsets = raw_offsets(pencil, extra, storage.len());
    for (slot, offset) in storage.iter_mut().zip(offsets) {
        *slot = T::from_parts(values[offset].re, values[offset].im);
    }
}

fn fill_view<T: TestValue, const N: usize, const M: usize>(
    view: &mut PencilArrayViewMut<'_, T, N, M>,
    values: &[Complex<f64>],
) {
    let offsets = raw_offsets(view.pencil(), view.extra_shape(), view.len());
    for (slot, offset) in view.as_mut_slice().iter_mut().zip(offsets) {
        *slot = T::from_parts(values[offset].re, values[offset].im);
    }
}

fn assert_close_component(actual: f64, expected: f64, tolerance: (f64, f64), label: &str) {
    let bound = tolerance.0 + tolerance.1 * actual.abs().max(expected.abs());
    assert!(
        actual.is_finite() && (actual - expected).abs() <= bound,
        "{label}: actual={actual:.17e} expected={expected:.17e} bound={bound:.3e}"
    );
}

fn check_slice<T: TestValue, const N: usize, const M: usize>(
    storage: &[T],
    pencil: &Pencil<N, M>,
    extra: &ExtraShape,
    values: &[Complex<f64>],
    label: &str,
) {
    let offsets = raw_offsets(pencil, extra, storage.len());
    for (index, (value, offset)) in storage.iter().zip(offsets).enumerate() {
        let actual = T::parts(*value);
        let expected = values[offset];
        assert_close_component(
            actual.re,
            expected.re,
            T::tolerance(),
            &format!("{label} slot={index} real"),
        );
        assert_close_component(
            actual.im,
            expected.im,
            T::tolerance(),
            &format!("{label} slot={index} imaginary"),
        );
    }
}

/// Every global element is held by exactly one rank.
fn assert_ownership<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    extra: &ExtraShape,
    local_len: usize,
    label: &str,
) {
    let mut global_shape = extra.dimensions().to_vec();
    global_shape.extend(*pencil.global_shape());
    let count = product(&global_shape);
    if count == 0 {
        return;
    }
    let offsets = raw_offsets(pencil, extra, local_len);
    let mut local = vec![0i32; count];
    for offset in offsets {
        local[offset] += 1;
    }
    let mut global = vec![0i32; count];
    pencil
        .topology()
        .communicator()
        .all_reduce_into(&local, &mut global, SystemOperation::sum());
    assert!(
        global.iter().all(|&count| count == 1),
        "{label}: {global:?}"
    );
}

#[test]
fn distributed_r2r_oracle_matrix_and_negative_contracts() {
    let universe = mpi::initialize().expect("MPI must not already be initialized");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 4 | 6), "run with 1, 4, or 6 ranks");
    let topology_1d = MpiTopology::<1>::new(&world, [size]).unwrap();
    let grid = match size {
        1 => [1, 1],
        4 => [2, 2],
        6 => [2, 3],
        _ => unreachable!(),
    };
    let topology_2d = MpiTopology::<2>::new(&world, grid).unwrap();
    unified::check(&topology_1d, &topology_2d);
    dht_contract::empty_axes_select_every_axis(&topology_1d);
    dht_contract::negative_collective_cases(&world, &topology_1d);
}
