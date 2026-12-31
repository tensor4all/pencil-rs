//! Opt-in unified distributed C2C/R2C/C2R (incl. overlap) and R2R/DHT coverage on
//! a caller-supplied FFTW engine (`f32`+`f64` host libs required; leading/strided
//! axes, both planning modes, inverse-first, batch remainders, and zero-alloc vs zero-extent control).

#![cfg(all(feature = "distributed", feature = "fftw"))]

use std::{num::NonZeroUsize, path::Path, sync::Arc};

use mpi::collective::CommunicatorCollectives;
use mpi::datatype::Equivalence;
use mpi::topology::{Communicator, SimpleCommunicator};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    Complex, CpuEngine, DhtnOptions, DistributedLayout, FftError, FftnOptions, Fftw, FftwPlanning,
    MpiFftError, MpiFftPlan, MpiFftRunOptions, R2rNorm, R2rScalar, R2rnOptions, TransposeMethod,
};
use tenferro_fft::R2rKind;
use tenferro_tensor::TensorScalar;

#[path = "support/alloc_harness.rs"]
mod alloc_harness;
#[path = "support/array.rs"]
mod array;
#[path = "support/counting_alloc.rs"]
mod counting_alloc;
#[path = "support/fftw.rs"]
mod fftw;
#[path = "support/mismatch.rs"]
mod mismatch;

use array::elem_array as arr;
use fftw::fftw_engine;

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

fn ranks(world: &SimpleCommunicator) -> usize {
    usize::try_from(world.size()).expect("MPI size fits usize")
}

fn topology(world: &SimpleCommunicator) -> Arc<MpiTopology<1>> {
    MpiTopology::<1>::new(world, [ranks(world)]).expect("one-dimensional grid")
}

fn unified_fftn(
    world: &SimpleCommunicator,
    mut engine: Result<CpuEngine, MpiFftError>,
) -> Result<MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>, MpiFftError> {
    let input =
        Pencil::<2, 1>::new_default(topology(world), [4 * ranks(world), 4]).expect("input pencil");
    MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        input,
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        match engine {
            Ok(ref mut cpu) => Ok(cpu),
            Err(error) => Err(error),
        },
    )
}

fn in_place_parity<T: RealSameValue>(
    plan: &MpiFftPlan<T, T, 2, 1>,
    fill: &[T],
    expected_forward: &[T],
    expected_inverse: &[T],
    engine: &mut CpuEngine,
    label: &str,
) {
    let run = MpiFftRunOptions::default();
    let mut carrier = plan.allocate_in_place().expect("carrier");
    carrier
        .view_mut()
        .expect("carrier view")
        .as_mut_slice()
        .copy_from_slice(fill);
    let mut in_place_workspace = plan
        .allocate_in_place_workspace()
        .expect("in-place workspace");
    plan.forward_in_place(&mut carrier, &mut in_place_workspace, &run, engine)
        .expect("FFTW forward in place");
    T::assert_close(
        carrier.view().expect("carrier view").as_slice(),
        expected_forward,
        &format!("{label}: in-place forward"),
    );
    plan.inverse_in_place(&mut carrier, &mut in_place_workspace, &run, engine)
        .expect("FFTW inverse in place");
    T::assert_close(
        carrier.view().expect("carrier view").as_slice(),
        expected_inverse,
        &format!("{label}: in-place inverse"),
    );
}

fn c2r_dc_unfold(
    topology: &Arc<MpiTopology<1>>,
    extra: &ExtraShape,
    real_shape: [usize; 2],
    label: &str,
) {
    let mut native_engine = fftw_engine(FftwPlanning::Estimate, 1);
    let spectrum_pencil =
        Pencil::<2, 1>::new_default(Arc::clone(topology), [real_shape[0], real_shape[1] / 2 + 1])
            .expect("spectrum pencil");
    let options = FftnOptions::default().shape(Some(real_shape.to_vec()));
    let plan = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
        spectrum_pencil,
        extra.clone(),
        &options,
        DistributedLayout::default(),
        Ok(&mut native_engine),
    )
    .expect("FFTW C2R plan");
    assert_eq!(plan.output_pencil().global_shape(), &real_shape);
    let mut dc_spectrum = arr(
        plan.input_pencil(),
        extra,
        Complex::default(),
        "DC spectrum",
    );
    if let Some(dc) = dc_spectrum.get_global_mut(&[], [0, 0]) {
        *dc = Complex::new(1.0, 0.0);
    }
    let mut unfolded = arr(plan.output_pencil(), extra, 0.0, "real output");
    let mut workspace = plan.allocate_workspace().expect("FFTW C2R workspace");
    plan.forward_into(
        &dc_spectrum,
        &mut unfolded,
        &mut workspace,
        &MpiFftRunOptions::default(),
        &mut native_engine,
    )
    .expect("FFTW C2R forward");
    let expected = 1.0 / (real_shape[0] * real_shape[1]) as f64;
    for value in unfolded.as_slice() {
        assert!(
            (value - expected).abs() <= 1e-12,
            "{label}: {value} is not {expected}"
        );
    }
}

fn forward_out<T: R2rScalar + Equivalence + Default>(
    plan: &MpiFftPlan<T, T, 2, 1>,
    source: &PencilArray<T, 2, 1>,
    run: &MpiFftRunOptions,
    what: &str,
    engine: &mut CpuEngine,
) -> (PencilArray<T, 2, 1>, pencil_fft::MpiFftWorkspace<T, 2, 1>) {
    let mut out = arr(plan.output_pencil(), plan.extra_shape(), T::default(), what);
    let mut ws = plan.allocate_workspace().expect(what);
    plan.forward_into(source, &mut out, &mut ws, run, engine)
        .expect(what);
    (out, ws)
}

fn c2c_case<R>(world: &SimpleCommunicator, label: &str, width: usize, threads: usize)
where
    R: pencil_fft::FftReal + TensorScalar,
    Complex<R>: RealSameValue + Equivalence + TensorScalar,
{
    let mut cpu_engine = CpuEngine::serial();
    let mut native_engine = fftw::fftw_engine_with_width(FftwPlanning::Estimate, threads, width);
    let topology = topology(world);
    let input = Pencil::<2, 1>::new_default(Arc::clone(&topology), [4 * ranks(world), 4])
        .expect("input pencil");
    let extra = if width > 1 || threads > 1 {
        ExtraShape::new([2048]).unwrap()
    } else {
        ExtraShape::scalar()
    };
    let options = FftnOptions::default();
    let layout = DistributedLayout::default();
    let reference = MpiFftPlan::<Complex<R>, Complex<R>, 2, 1>::fftn(
        Arc::clone(&input),
        extra.clone(),
        &options,
        layout,
        Ok(&mut cpu_engine),
    )
    .expect("default-engine plan");
    let mut second_engine = CpuEngine::serial();
    let native = MpiFftPlan::<Complex<R>, Complex<R>, 2, 1>::fftn(
        input,
        extra.clone(),
        &options,
        layout,
        Ok(&mut native_engine),
    );
    if width > 1 && threads > 1 {
        assert!(matches!(native, Err(MpiFftError::Unsupported(_))));
        return;
    }
    let native = native.expect("FFTW plan");

    let mut source = arr(
        reference.input_pencil(),
        &extra,
        Complex::<R>::default(),
        "source",
    );
    for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
        let phase = index as f64 * 0.37;
        *value = Complex::new(
            R::from_f64(phase.cos() * 0.5).unwrap(),
            R::from_f64(phase.sin() * 0.25).unwrap(),
        );
    }
    let original = source.as_slice().to_vec();
    let run = MpiFftRunOptions::default();

    let (reference_out, _) = forward_out(
        &reference,
        &source,
        &run,
        "default forward",
        &mut cpu_engine,
    );
    let (explicit_out, _) = forward_out(
        &reference,
        &source,
        &run,
        "second CPU engine",
        &mut second_engine,
    );
    assert_eq!(
        explicit_out.as_slice(),
        reference_out.as_slice(),
        "{label}: switching serial engines changed the result"
    );
    let (native_out, mut native_workspace) =
        forward_out(&native, &source, &run, "FFTW forward", &mut native_engine);
    Complex::<R>::assert_close(
        native_out.as_slice(),
        reference_out.as_slice(),
        &format!("{label}: FFTW spectrum against the CPU reference"),
    );

    let mut restored = arr(
        native.input_pencil(),
        &extra,
        Complex::<R>::default(),
        "restored",
    );
    if world.size() == 2 {
        let engine = if world.rank() == 0 {
            &mut cpu_engine
        } else {
            &mut native_engine
        };
        assert_rank0_rejection(
            native.inverse_into(
                &native_out,
                &mut restored,
                &mut native_workspace,
                &run,
                engine,
            ),
            world.rank(),
            |e| assert!(matches!(e, MpiFftError::Unsupported(_))),
        );
        assert!(
            restored
                .as_slice()
                .iter()
                .all(|&v| v == Complex::<R>::default())
        );
    }
    native
        .inverse_into(
            &native_out,
            &mut restored,
            &mut native_workspace,
            &run,
            &mut native_engine,
        )
        .expect("FFTW inverse");
    Complex::<R>::assert_close(
        restored.as_slice(),
        &original,
        &format!("{label}: FFTW out-of-place round trip"),
    );
    in_place_parity(
        &native,
        &original,
        reference_out.as_slice(),
        &original,
        &mut native_engine,
        label,
    );
}

fn overlap_case(world: &SimpleCommunicator) {
    let mut cpu_engine = CpuEngine::serial();
    let mut native_engine = fftw_engine(FftwPlanning::Estimate, 1);
    let ranks = ranks(world);
    let topology = topology(world);
    let extra = ExtraShape::scalar();
    let input =
        Pencil::<2, 1>::new_default(Arc::clone(&topology), [4 * ranks, 4]).expect("input pencil");
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    };
    let options = FftnOptions::default();
    let cpu = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Arc::clone(&input),
        extra.clone(),
        &options,
        layout,
        Ok(&mut cpu_engine),
    )
    .expect("CPU plan");
    let native = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        input,
        extra.clone(),
        &options,
        layout,
        Ok(&mut native_engine),
    )
    .expect("FFTW plan");
    let mut source = arr(cpu.input_pencil(), &extra, Complex::default(), "source");
    for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
        let phase = index as f64 * 0.21;
        *value = Complex::new(phase.cos(), phase.sin() * 0.5);
    }
    let original = source.as_slice().to_vec();
    let mut run = MpiFftRunOptions::default();
    run.overlap = true;

    let (cpu_out, _) = forward_out(
        &cpu,
        &source,
        &run,
        "overlapped CPU forward",
        &mut cpu_engine,
    );
    let (native_out, mut native_workspace) = forward_out(
        &native,
        &source,
        &run,
        "overlapped FFTW forward",
        &mut native_engine,
    );
    Complex::<f64>::assert_close(
        native_out.as_slice(),
        cpu_out.as_slice(),
        "FFTW overlapped spectrum against the CPU reference",
    );
    assert_eq!(
        source.as_slice(),
        original.as_slice(),
        "overlapped forward modified source"
    );
    let mut restored = arr(
        native.input_pencil(),
        &extra,
        Complex::default(),
        "restored",
    );
    native
        .inverse_into(
            &native_out,
            &mut restored,
            &mut native_workspace,
            &run,
            &mut native_engine,
        )
        .expect("overlapped FFTW inverse");
    Complex::<f64>::assert_close(restored.as_slice(), &original, "FFTW overlapped round trip");
}

fn real_cases(world: &SimpleCommunicator) {
    let mut cpu_engine = CpuEngine::serial();
    let mut native_engine = fftw_engine(FftwPlanning::Estimate, 1);
    let ranks = ranks(world);
    let topology = topology(world);
    let extra = ExtraShape::scalar();
    let run = MpiFftRunOptions::default();

    let real_shape = [4, 6 * ranks];
    let input =
        Pencil::<2, 1>::new_default(Arc::clone(&topology), real_shape).expect("real input pencil");
    let reference = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Arc::clone(&input),
        extra.clone(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        Ok(&mut cpu_engine),
    )
    .expect("default-engine R2C plan");
    let native = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        input,
        extra.clone(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        Ok(&mut native_engine),
    )
    .expect("FFTW R2C plan");
    let mut real = arr(native.input_pencil(), &extra, 0.0, "real input");
    for (index, value) in real.as_mut_slice().iter_mut().enumerate() {
        *value = (index as f64 * 0.11).sin() + index as f64 * 0.01;
    }
    let original = real.as_slice().to_vec();
    let run_r2c =
        |plan: &MpiFftPlan<f64, Complex<f64>, 2, 1>, what: &str, engine: &mut CpuEngine| {
            let mut out = arr(plan.output_pencil(), &extra, Complex::default(), what);
            let mut ws = plan.allocate_workspace().expect(what);
            plan.forward_into(&real, &mut out, &mut ws, &run, engine)
                .expect(what);
            (out, ws)
        };
    let (reference_spectrum, _) = run_r2c(&reference, "default R2C forward", &mut cpu_engine);
    let (spectrum, mut workspace) = run_r2c(&native, "FFTW R2C forward", &mut native_engine);
    Complex::<f64>::assert_close(
        spectrum.as_slice(),
        reference_spectrum.as_slice(),
        "R2C: FFTW spectrum against the CPU reference",
    );
    let mut restored = arr(native.input_pencil(), &extra, 0.0, "restored");
    native
        .inverse_into(
            &spectrum,
            &mut restored,
            &mut workspace,
            &run,
            &mut native_engine,
        )
        .expect("FFTW R2C inverse");
    f64::assert_close(restored.as_slice(), &original, "R2C: FFTW round trip");

    c2r_dc_unfold(&topology, &extra, [6 * ranks, 4], "C2R known value");
    c2r_dc_unfold(&topology, &extra, [4 * ranks, 1], "C2R real length one");
}

fn real32_case(world: &SimpleCommunicator) {
    let mut native_engine = fftw_engine(FftwPlanning::Estimate, 1);
    let input = Pencil::new_default(topology(world), [4, 2 * ranks(world)]).unwrap();
    let extra = ExtraShape::scalar();
    let plan = MpiFftPlan::<f32, Complex<f32>, 2, 1>::rfftn(
        input,
        extra.clone(),
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(&mut native_engine),
    )
    .unwrap();
    let src = arr(plan.input_pencil(), &extra, 1.0, "src");
    let mut spectrum = arr(plan.output_pencil(), &extra, Complex::default(), "spectrum");
    let mut restored = arr(plan.input_pencil(), &extra, 0.0, "restored");
    let mut ws = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    plan.forward_into(&src, &mut spectrum, &mut ws, &run, &mut native_engine)
        .unwrap();
    let expected = [
        Complex::new(4.0, 0.0),
        Complex::default(),
        Complex::default(),
    ];
    let (lines, tail) = spectrum.as_slice().as_chunks::<3>();
    assert!(!lines.is_empty() && tail.is_empty());
    for line in lines {
        Complex::<f32>::assert_close(line, &expected, "f32 real FFT of a constant");
    }
    plan.inverse_into(&spectrum, &mut restored, &mut ws, &run, &mut native_engine)
        .unwrap();
    assert!(restored.as_slice().iter().all(|x| (x - 1.0).abs() < 3e-5));
}

fn allocation_counts(world: &SimpleCommunicator, batches: usize) -> [usize; 2] {
    let mut native_engine = fftw_engine(FftwPlanning::Estimate, 1);
    let extra = ExtraShape::new(vec![batches]).unwrap();
    let input = Pencil::new_default(topology(world), [4, 2 * ranks(world)]).unwrap();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        input,
        extra,
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(&mut native_engine),
    )
    .unwrap();
    alloc_harness::measure_forwards::<_, 2, 2, 1>(&plan, &mut native_engine)
}

/// One R2R or DHT family with the options that select its route.
#[derive(Clone, Copy, Debug)]
enum RealSame {
    R2r(R2rKind),
    Dht,
}

/// One real-same case: family, axes, normalization and route layout.
#[derive(Clone, Copy, Debug)]
struct RealSameCase {
    family: RealSame,
    axes: &'static [isize],
    norm: R2rNorm,
    layout: DistributedLayout,
    planning: FftwPlanning,
}

/// The strided route keeps the transform axis off the leading local axis.
fn strided_layout() -> DistributedLayout {
    DistributedLayout {
        permute_dims: false,
        ..DistributedLayout::default()
    }
}

/// Scalar fills and comparisons for the four real-same input types.
trait RealSameValue: R2rScalar + TensorScalar + Equivalence + Copy + Default {
    fn sample(index: usize) -> Self;
    fn assert_close(actual: &[Self], expected: &[Self], label: &str);
}

fn assert_close_with<T: Copy + std::fmt::Debug>(
    actual: &[T],
    expected: &[T],
    tolerance: f64,
    label: &str,
    diff_and_size: impl Fn(T, T) -> (f64, f64),
) {
    assert_eq!(actual.len(), expected.len(), "{label}: element count");
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let (error, size) = diff_and_size(a, e);
        assert!(
            error <= tolerance * (1.0 + size),
            "{label}: element {index} is {a:?}, expected {e:?}"
        );
    }
}

macro_rules! impl_real_same_values {
    ($($scalar:ty => $tol:expr);+ $(;)?) => {$(
        impl RealSameValue for $scalar {
            fn sample(index: usize) -> Self {
                let x = index as f64 * 0.37 - 0.6;
                (x.sin() + index as f64 * 0.031) as $scalar
            }
            fn assert_close(actual: &[Self], expected: &[Self], label: &str) {
                assert_close_with(actual, expected, $tol, label, |a, e| {
                    let (a, e) = (f64::from(a), f64::from(e));
                    ((a - e).abs(), e.abs())
                });
            }
        }
        impl RealSameValue for Complex<$scalar> {
            fn sample(index: usize) -> Self {
                let x = index as f64 * 0.23 - 0.4;
                Complex::new((x.cos() * 0.5) as $scalar, (x.sin() * 0.25 - 0.1) as $scalar)
            }
            fn assert_close(actual: &[Self], expected: &[Self], label: &str) {
                assert_close_with(actual, expected, $tol, label, |a, e| {
                    (f64::from((a - e).norm()), f64::from(e.norm()))
                });
            }
        }
    )+};
}

impl_real_same_values! {
    f64 => 1e-9;
    f32 => 3e-5;
}

fn real_same_plan<T>(
    input: Arc<Pencil<2, 1>>,
    extra: &ExtraShape,
    case: RealSameCase,
    engine: &mut CpuEngine,
) -> Result<MpiFftPlan<T, T, 2, 1>, MpiFftError>
where
    T: R2rScalar + TensorScalar + Equivalence,
{
    match case.family {
        RealSame::R2r(kind) => {
            let options = R2rnOptions::default()
                .axes(case.axes.to_vec())
                .kinds(vec![kind])
                .norm(case.norm);
            MpiFftPlan::r2rn(input, extra.clone(), &options, case.layout, Ok(engine))
        }
        RealSame::Dht => {
            let options = DhtnOptions::default()
                .axes(case.axes.to_vec())
                .norm(case.norm);
            MpiFftPlan::dhtn(input, extra.clone(), &options, case.layout, Ok(engine))
        }
    }
}

/// Compares one FFTW real-same plan against the default CPU engine on the same
/// pencil, out of place in both directions and in place after a forward.
fn real_same_parity<T: RealSameValue>(
    world: &SimpleCommunicator,
    shape: [usize; 2],
    extra: &ExtraShape,
    case: RealSameCase,
    label: &str,
) {
    let mut cpu_engine = CpuEngine::serial();
    let mut native_engine = fftw_engine(case.planning, 1);
    let input = Pencil::<2, 1>::new_default(topology(world), shape).expect("input pencil");
    let reference = real_same_plan::<T>(Arc::clone(&input), extra, case, &mut cpu_engine)
        .expect("default-engine plan");
    let native = real_same_plan::<T>(input, extra, case, &mut native_engine).expect("FFTW plan");
    assert_eq!(
        native.output_pencil().global_shape(),
        reference.output_pencil().global_shape(),
        "{label}: the FFTW plan changed the output shape"
    );
    let run = MpiFftRunOptions::default();
    let zero = T::default();
    let mut source = arr(native.input_pencil(), extra, zero, "source");
    for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
        *value = T::sample(index);
    }
    let original = source.as_slice().to_vec();

    let (reference_out, mut reference_workspace) = forward_out(
        &reference,
        &source,
        &run,
        "default forward",
        &mut cpu_engine,
    );
    let (native_out, mut native_workspace) =
        forward_out(&native, &source, &run, "FFTW forward", &mut native_engine);
    T::assert_close(
        native_out.as_slice(),
        reference_out.as_slice(),
        &format!("{label}: forward against the CPU engine"),
    );

    let mut reference_restored = arr(reference.input_pencil(), extra, zero, "reference restored");
    reference
        .inverse_into(
            &reference_out,
            &mut reference_restored,
            &mut reference_workspace,
            &run,
            &mut cpu_engine,
        )
        .expect("default inverse");
    let mut restored = arr(native.input_pencil(), extra, zero, "restored");
    native
        .inverse_into(
            &native_out,
            &mut restored,
            &mut native_workspace,
            &run,
            &mut native_engine,
        )
        .expect("FFTW inverse");
    T::assert_close(
        restored.as_slice(),
        reference_restored.as_slice(),
        &format!("{label}: inverse against the CPU engine"),
    );

    let inverse_first = real_same_plan::<T>(
        native.input_pencil().clone(),
        extra,
        case,
        &mut native_engine,
    )
    .expect("inverse-first FFTW plan");
    let mut first_out = arr(inverse_first.input_pencil(), extra, zero, "first out");
    let mut first_workspace = inverse_first.allocate_workspace().unwrap();
    inverse_first
        .inverse_into(
            &reference_out,
            &mut first_out,
            &mut first_workspace,
            &run,
            &mut native_engine,
        )
        .unwrap();
    T::assert_close(first_out.as_slice(), reference_restored.as_slice(), label);

    in_place_parity(
        &native,
        &original,
        reference_out.as_slice(),
        reference_restored.as_slice(),
        &mut native_engine,
        label,
    );
}

/// A constant line exposes the DC gain without a reference plan.
fn real_same_dc<T: RealSameValue>(
    world: &SimpleCommunicator,
    shape: [usize; 2],
    case: RealSameCase,
    label: &str,
) {
    assert_eq!(
        case.axes,
        [0],
        "{label}: the DC case needs the leading axis"
    );
    let mut native_engine = fftw_engine(case.planning, 1);
    let scalar = ExtraShape::scalar();
    let input = Pencil::<2, 1>::new_default(topology(world), shape).expect("input pencil");
    let native = real_same_plan::<T>(input, &scalar, case, &mut native_engine).expect("FFTW plan");
    let constant = T::sample(0);
    let source = arr(native.input_pencil(), &scalar, constant, "constant input");
    let (out, _) = forward_out(
        &native,
        &source,
        &MpiFftRunOptions::default(),
        "FFTW forward",
        &mut native_engine,
    );
    for line in out.as_slice().chunks(shape[0]) {
        for (k, value) in line.iter().enumerate() {
            let expected = if k == 0 { constant } else { T::default() };
            T::assert_close(&[*value], &[expected], &format!("{label}: DC wave {k}"));
        }
    }
}

/// Counts the allocations of two full execution rounds on a fresh FFTW plan.
///
/// `inverse_first` runs `inverse_into` before any forward. New carriers start in input state.
fn real_same_alloc<T: RealSameValue>(
    world: &SimpleCommunicator,
    case: RealSameCase,
    n: usize,
    batches: usize,
    inverse_first: bool,
) -> [[usize; 4]; 2] {
    let mut native_engine = fftw_engine(case.planning, 1);
    let shape = if case.axes == [0] {
        [n, 3 * ranks(world)]
    } else {
        [3 * ranks(world), n]
    };
    let input = Pencil::<2, 1>::new_default(topology(world), shape).expect("input pencil");
    let extra = ExtraShape::new(vec![batches]).expect("extra shape");
    let plan = real_same_plan::<T>(input, &extra, case, &mut native_engine).expect("FFTW plan");
    alloc_harness::measure_real_same_rounds(
        &plan,
        &mut native_engine,
        inverse_first,
        true,
        T::sample,
    )
}

fn real_same_cases(world: &SimpleCommunicator) {
    use FftwPlanning::{Estimate, Measure};
    use R2rKind::{DctI, DctII, DctIV, DstI, DstII, DstIII, DstIV};
    use R2rNorm::{Inverse, None as Unnorm};
    use RealSame::{Dht, R2r};
    let (leading, strided) = (DistributedLayout::default(), strided_layout());
    let (scalar, tail) = (ExtraShape::scalar(), ExtraShape::new([5]).unwrap());
    let (rows, columns) = ([2 * ranks(world), 4], [4, 2 * ranks(world)]);
    let case = |family, axes: &'static [isize], norm, layout, planning| RealSameCase {
        family,
        axes,
        norm,
        layout,
        planning,
    };
    let cosine = case(R2r(DctII), &[0], Unnorm, leading, Estimate);
    let hartley = case(Dht, &[1], Unnorm, strided, Measure);
    for (label, shape, extra, spec) in [
        ("DCT-II", rows, &scalar, cosine),
        (
            "strided DCT-IV",
            columns,
            &scalar,
            case(R2r(DctIV), &[1], Unnorm, strided, Measure),
        ),
        (
            "DST-II tail",
            rows,
            &tail,
            case(R2r(DstII), &[0], Inverse, leading, Estimate),
        ),
        (
            "DHT",
            rows,
            &scalar,
            case(Dht, &[0], Unnorm, leading, Estimate),
        ),
        ("strided DHT", columns, &scalar, hartley),
        (
            "DHT both axes",
            [2 * ranks(world), 3],
            &tail,
            case(Dht, &[0, 1], Inverse, leading, Estimate),
        ),
        (
            "strided DST-III tail",
            columns,
            &tail,
            case(R2r(DstIII), &[1], Inverse, strided, Estimate),
        ),
        (
            "DCT-I",
            rows,
            &scalar,
            case(R2r(DctI), &[1], Unnorm, leading, Estimate),
        ),
        (
            "strided DST-I tail",
            columns,
            &tail,
            case(R2r(DstI), &[0], Inverse, strided, Estimate),
        ),
        (
            "DST-IV",
            rows,
            &scalar,
            case(R2r(DstIV), &[0], Unnorm, leading, Measure),
        ),
    ] {
        real_same_parity::<f64>(world, shape, extra, spec, label);
        real_same_parity::<f32>(world, shape, extra, spec, label);
    }
    real_same_parity::<Complex<f64>>(world, rows, &scalar, cosine, "complex DCT-II");
    real_same_parity::<Complex<f32>>(
        world,
        columns,
        &tail,
        RealSameCase {
            norm: Inverse,
            ..hartley
        },
        "complex strided DHT",
    );
    for family in [R2r(DctII), Dht] {
        real_same_dc::<f64>(
            world,
            rows,
            case(family, &[0], Inverse, leading, Estimate),
            "constant input",
        );
    }
    macro_rules! check_alloc {
        ($spec:expr, $inv:expr; $($ty:ty),+) => {$(
            for n in [1, 4] {
                assert_eq!(
                    real_same_alloc::<$ty>(world, $spec, n, 5, $inv),
                    real_same_alloc::<$ty>(world, $spec, n, 0, $inv),
                    "{} {:?} n={n} inverse_first={}",
                    stringify!($ty),
                    $spec,
                    $inv
                );
            }
        )+};
    }
    for inverse_first in [false, true] {
        for spec in [
            cosine,
            hartley,
            case(R2r(DstII), &[0], Inverse, leading, Measure),
            case(R2r(DctIV), &[1], Unnorm, strided, Estimate),
            case(R2r(DctII), &[0, 1], Unnorm, strided, Estimate),
        ] {
            check_alloc!(spec, inverse_first; f64, f32, Complex<f64>, Complex<f32>);
        }
    }
}

fn assert_rank0_rejection<T>(
    res: Result<T, MpiFftError>,
    rank: i32,
    on_rank0: impl FnOnce(MpiFftError),
) {
    match res {
        Ok(_) => panic!("expected rank-0 rejection"),
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
            assert_ne!(rank, 0, "peers see the collective precondition failure");
        }
        Err(err) => {
            assert_eq!(rank, 0, "only rank 0 keeps its local rejection: {err:?}");
            on_rank0(err);
        }
    }
}

fn rejection_cases(world: &SimpleCommunicator) {
    let rank = world.rank();
    let r2r = |shape, kind, mut engine: CpuEngine| {
        let input = Pencil::new_default(topology(world), shape).unwrap();
        let options = R2rnOptions::default().axes(vec![0]).kinds(vec![kind]);
        MpiFftPlan::<f64, f64, 2, 1>::r2rn(
            input,
            ExtraShape::scalar(),
            &options,
            DistributedLayout::default(),
            Ok(&mut engine),
        )
    };
    let est = || fftw_engine(FftwPlanning::Estimate, 1);

    assert!(
        matches!(
            r2r([1, 2 * ranks(world)], R2rKind::DctI, est()),
            Err(MpiFftError::InvalidShape)
        ),
        "a length-one DCT-I native plan must fail with InvalidShape"
    );

    if ranks(world) > 1 {
        let kind = if rank == 0 {
            R2rKind::DctII
        } else {
            R2rKind::DctIII
        };
        mismatch::assert_descriptor_mismatch(r2r([3, 2 * ranks(world)], kind, est()), "DCT kinds");
        let prov = if rank == 0 {
            est()
        } else {
            CpuEngine::serial()
        };
        mismatch::assert_descriptor_mismatch(
            r2r([3, 2 * ranks(world)], R2rKind::DctII, prov),
            "R2R providers",
        );
        for (what, other) in [
            ("providers", CpuEngine::serial()),
            ("FFTW planning modes", fftw_engine(FftwPlanning::Measure, 1)),
            ("FFTW thread counts", fftw_engine(FftwPlanning::Estimate, 2)),
        ] {
            let engine = Ok(if rank == 0 { est() } else { other });
            mismatch::assert_descriptor_mismatch(unified_fftn(world, engine), what);
        }
    }

    let bad_load: Result<CpuEngine, MpiFftError> = if rank == 0 {
        Fftw::load_from(
            Path::new("/nonexistent/fft-provider"),
            FftwPlanning::Estimate,
            NonZeroUsize::MIN,
        )
        .map(|fftw| {
            let mut engine = CpuEngine::serial();
            fftw.install(&mut engine);
            engine
        })
        .map_err(MpiFftError::from)
    } else {
        Ok(est())
    };
    assert_rank0_rejection(unified_fftn(world, bad_load), rank, |err| match err {
        MpiFftError::Fftw(error) => println!("unified FFTW load failure: {error}"),
        other => panic!("unexpected load-failure rejection: {other:?}"),
    });

    if ranks(world) > 1 {
        let engine = Ok(if rank == 0 {
            let mut engine = CpuEngine::serial();
            engine.set_fft_provider(Arc::new(7_u32));
            engine
        } else {
            est()
        });
        assert_rank0_rejection(unified_fftn(world, engine), rank, |err| {
            assert!(
                matches!(err, MpiFftError::Unsupported(_)),
                "unexpected provider rejection: {err:?}"
            );
        });
    }
}

#[test]
#[ignore = "needs a native FFTW host; one MPI binary per invocation, run with --ignored --exact"]
fn distributed_unified_fftw_one_mpi_binary() {
    let (universe, provided) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        .expect("MPI initialization failed");
    assert!(
        provided >= mpi::Threading::Funneled,
        "MPI must provide FUNNELED"
    );
    let world = universe.world();
    {
        c2c_case::<f64>(&world, "f64 C2C", 1, 1);
        c2c_case::<f32>(&world, "f32 C2C", 1, 1);
        if world.size() == 2 {
            for (width, threads) in [(2, 1), (1, 2), (2, 2)] {
                c2c_case::<f64>(&world, "f64 hybrid", width, threads);
                c2c_case::<f32>(&world, "f32 hybrid", width, threads);
            }
        }
        real_cases(&world);
        real32_case(&world);
        overlap_case(&world);
        assert_eq!(
            allocation_counts(&world, 1),
            allocation_counts(&world, 0),
            "FFTW local stages allocate on a caller execution"
        );
        real_same_cases(&world);
        rejection_cases(&world);
        world.barrier();
        if world.rank() == 0 {
            println!("PASSED distributed_unified_fftw_one_mpi_binary");
        }
    }
    drop(universe);
}
