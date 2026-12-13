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

#[path = "distributed_r2r/dht_contract.rs"]
mod dht_contract;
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
use tenferro_fft::R2rKind;

trait TestValue:
    R2rScalar + tenferro_tensor::TensorScalar + Equivalence + Copy + Debug + PartialEq
{
    fn from_parts(real: f64, imaginary: f64) -> Self;
    fn parts(value: Self) -> Complex<f64>;
    fn tolerance() -> (f64, f64);
}

impl TestValue for f32 {
    fn from_parts(real: f64, _imaginary: f64) -> Self {
        real as f32
    }

    fn parts(value: Self) -> Complex<f64> {
        Complex::new(value as f64, 0.0)
    }

    fn tolerance() -> (f64, f64) {
        (3e-4, 3e-5)
    }
}

impl TestValue for f64 {
    fn from_parts(real: f64, _imaginary: f64) -> Self {
        real
    }

    fn parts(value: Self) -> Complex<f64> {
        Complex::new(value, 0.0)
    }

    fn tolerance() -> (f64, f64) {
        (2e-10, 2e-12)
    }
}

impl TestValue for Complex<f32> {
    fn from_parts(real: f64, imaginary: f64) -> Self {
        Complex::new(real as f32, imaginary as f32)
    }

    fn parts(value: Self) -> Complex<f64> {
        Complex::new(value.re as f64, value.im as f64)
    }

    fn tolerance() -> (f64, f64) {
        (4e-4, 4e-5)
    }
}

impl TestValue for Complex<f64> {
    fn from_parts(real: f64, imaginary: f64) -> Self {
        Complex::new(real, imaginary)
    }

    fn parts(value: Self) -> Complex<f64> {
        value
    }

    fn tolerance() -> (f64, f64) {
        (2e-10, 2e-12)
    }
}

/// The kind an inverse route applies for a forward kind.
fn paired_kind(kind: R2rKind) -> R2rKind {
    match kind {
        R2rKind::DctI => R2rKind::DctI,
        R2rKind::DctII => R2rKind::DctIII,
        R2rKind::DctIII => R2rKind::DctII,
        R2rKind::DctIV => R2rKind::DctIV,
        R2rKind::DstI => R2rKind::DstI,
        R2rKind::DstII => R2rKind::DstIII,
        R2rKind::DstIII => R2rKind::DstII,
        R2rKind::DstIV => R2rKind::DstIV,
    }
}

/// The logical DFT length `R2rNorm::Inverse` divides by.
fn logical_scale(kind: R2rKind, length: usize) -> f64 {
    match kind {
        R2rKind::DctI => (2 * (length - 1)) as f64,
        R2rKind::DstI => (2 * (length + 1)) as f64,
        _ => (2 * length) as f64,
    }
}

fn coefficient(kind: R2rKind, source: usize, target: usize, length: usize) -> f64 {
    let pi = std::f64::consts::PI;
    match kind {
        R2rKind::DctI => {
            if source == 0 || source == length - 1 {
                if source == length - 1 && target % 2 == 1 {
                    -1.0
                } else {
                    1.0
                }
            } else {
                2.0 * (pi * source as f64 * target as f64 / (length - 1) as f64).cos()
            }
        }
        R2rKind::DctII => 2.0 * (pi * (source as f64 + 0.5) * target as f64 / length as f64).cos(),
        R2rKind::DctIII => {
            if source == 0 {
                1.0
            } else {
                2.0 * (pi * source as f64 * (target as f64 + 0.5) / length as f64).cos()
            }
        }
        R2rKind::DctIV => {
            2.0 * (pi * (source as f64 + 0.5) * (target as f64 + 0.5) / length as f64).cos()
        }
        R2rKind::DstI => {
            2.0 * (pi * (source as f64 + 1.0) * (target as f64 + 1.0) / (length + 1) as f64).sin()
        }
        R2rKind::DstII => {
            2.0 * (pi * (source as f64 + 0.5) * (target as f64 + 1.0) / length as f64).sin()
        }
        R2rKind::DstIII => {
            if source == length - 1 {
                if target.is_multiple_of(2) { 1.0 } else { -1.0 }
            } else {
                2.0 * (pi * (source as f64 + 1.0) * (target as f64 + 0.5) / length as f64).sin()
            }
        }
        R2rKind::DstIV => {
            2.0 * (pi * (source as f64 + 0.5) * (target as f64 + 0.5) / length as f64).sin()
        }
    }
}

fn product(values: &[usize]) -> usize {
    values.iter().copied().product()
}

fn unravel(mut linear: usize, shape: &[usize]) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for axis in 0..shape.len() {
        result[axis] = linear % shape[axis];
        linear /= shape[axis];
    }
    result
}

fn row_offset(shape: &[usize], indices: &[usize]) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    for (&extent, &index) in shape.iter().zip(indices) {
        offset += stride * index;
        stride *= extent;
    }
    offset
}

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

/// Direct-sum DCT/DST oracle: one kind per selected axis, none elsewhere.
fn tensor_oracle<const N: usize>(
    input: &[Complex<f64>],
    shape: [usize; N],
    extra: &[usize],
    kinds: [Option<R2rKind>; N],
    reverse: bool,
    normalize: bool,
) -> Vec<Complex<f64>> {
    let spatial_count = product(&shape);
    let mut full_shape = shape.to_vec();
    full_shape.extend(extra);
    let total = product(&full_shape);
    let mut result = vec![Complex::new(0.0, 0.0); total];
    let mut factor = 1.0;
    if normalize {
        for (axis, kind) in kinds.iter().enumerate() {
            if let Some(kind) = kind {
                factor *= logical_scale(*kind, shape[axis]);
            }
        }
    }

    for (target_linear, target_value) in result.iter_mut().enumerate() {
        let target_coordinates = unravel(target_linear, &full_shape);
        let target = &target_coordinates[..N];
        let extra_coordinates = &target_coordinates[N..];
        let mut sum = Complex::new(0.0, 0.0);
        for source_linear in 0..spatial_count {
            let source = unravel(source_linear, &shape);
            let mut coefficient_product = 1.0;
            for (axis, kind) in kinds.iter().enumerate() {
                match kind {
                    Some(kind) => {
                        let kind = if reverse { paired_kind(*kind) } else { *kind };
                        coefficient_product *=
                            coefficient(kind, source[axis], target[axis], shape[axis]);
                    }
                    None if source[axis] != target[axis] => {
                        coefficient_product = 0.0;
                        break;
                    }
                    None => {}
                }
            }
            if coefficient_product != 0.0 {
                let mut index = source.to_vec();
                index.extend(extra_coordinates);
                let source_offset = row_offset(&full_shape, &index);
                sum.re += input[source_offset].re * coefficient_product;
                sum.im += input[source_offset].im * coefficient_product;
            }
        }
        *target_value = Complex::new(sum.re / factor, sum.im / factor);
    }
    result
}

/// Direct-sum Hartley oracle over the selected axes.
fn dht_oracle<const N: usize>(
    input: &[Complex<f64>],
    shape: [usize; N],
    extra: &[usize],
    selected: [bool; N],
    normalize: bool,
) -> Vec<Complex<f64>> {
    let spatial_count = product(&shape);
    let mut full_shape = shape.to_vec();
    full_shape.extend(extra);
    let mut result = vec![Complex::new(0.0, 0.0); product(&full_shape)];
    let scale = if normalize {
        (0..N)
            .filter(|&axis| selected[axis])
            .map(|axis| shape[axis])
            .product::<usize>() as f64
    } else {
        1.0
    };

    for (target_linear, target_value) in result.iter_mut().enumerate() {
        let target_coordinates = unravel(target_linear, &full_shape);
        let target = &target_coordinates[..N];
        let extra_coordinates = &target_coordinates[N..];
        let mut sum = Complex::new(0.0, 0.0);
        for source_linear in 0..spatial_count {
            let source = unravel(source_linear, &shape);
            let mut coefficient = 1.0;
            for axis in 0..N {
                if selected[axis] {
                    let angle = std::f64::consts::TAU * source[axis] as f64 * target[axis] as f64
                        / shape[axis] as f64;
                    coefficient *= angle.cos() + angle.sin();
                } else if source[axis] != target[axis] {
                    coefficient = 0.0;
                    break;
                }
            }
            if coefficient != 0.0 {
                let mut source_index = source.to_vec();
                source_index.extend(extra_coordinates);
                let source_offset = row_offset(&full_shape, &source_index);
                sum.re += input[source_offset].re * coefficient;
                sum.im += input[source_offset].im * coefficient;
            }
        }
        *target_value = Complex::new(sum.re / scale, sum.im / scale);
    }
    result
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
