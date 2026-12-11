//! The unified distributed plans on a caller-supplied FFTW engine.
//!
//! One MPI binary per invocation: run with
//! `mpiexec --oversubscribe -n {1,4,6} ... --exact --ignored --test-threads=1`.
//! The suite is opt-in because it needs both FFTW precisions on the host.

#![cfg(all(feature = "distributed", feature = "fftw"))]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    num::NonZeroUsize,
    path::Path,
    sync::Arc,
};

use mpi::collective::CommunicatorCollectives;
use mpi::topology::{Communicator, SimpleCommunicator};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    Complex, CpuEngine, DhtnOptions, DistributedLayout, FftError, FftnOptions, Fftw, FftwPlanning,
    MpiFftError, MpiFftPlan, MpiFftRunOptions, R2rnOptions, TransposeMethod,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn record() {
    TRACKING.with(|tracking| {
        if tracking.get() {
            COUNT.with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: every method delegates to `System` with the same arguments, and the
// tracked state is thread-local, so other test threads are unaffected.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwards the caller's layout and pointer contract to `System`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        // SAFETY: forwards the caller's layout, size and pointer contract to `System`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

fn measure(run: impl FnOnce()) -> usize {
    COUNT.with(|slot| slot.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    run();
    TRACKING.with(|tracking| tracking.set(false));
    COUNT.with(Cell::get)
}

fn fftw_engine(planning: FftwPlanning, threads: usize) -> CpuEngine {
    let threads = NonZeroUsize::new(threads).expect("a positive FFTW thread count");
    let fftw = Fftw::load(planning, threads)
        .expect("the host must provide both FFTW precisions and the FFTW thread runtime");
    let mut engine = CpuEngine::serial();
    fftw.install(&mut engine);
    assert!(
        Fftw::installed(&engine).is_some(),
        "the provider installed above must be readable again"
    );
    engine
}

fn ranks(world: &SimpleCommunicator) -> usize {
    usize::try_from(world.size()).expect("MPI size fits usize")
}

fn topology(world: &SimpleCommunicator) -> Arc<MpiTopology<1>> {
    MpiTopology::<1>::new(world, [ranks(world)]).expect("one-dimensional grid")
}

fn unified_fftn(
    world: &SimpleCommunicator,
    engine: Result<CpuEngine, MpiFftError>,
) -> Result<MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>, MpiFftError> {
    let input =
        Pencil::<2, 1>::new_default(topology(world), [4 * ranks(world), 4]).expect("input pencil");
    MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn_with_engine(
        input,
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        engine,
    )
}

fn assert_complex64_close(
    actual: &[Complex<f64>],
    expected: &[Complex<f64>],
    tolerance: f64,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: element count");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).norm();
        assert!(
            error <= tolerance * (1.0 + expected.norm()),
            "{label}: element {index} is {actual:?}, expected {expected:?}"
        );
    }
}

fn assert_complex32_close(
    actual: &[Complex<f32>],
    expected: &[Complex<f32>],
    tolerance: f64,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: element count");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = f64::from((actual - expected).norm());
        assert!(
            error <= tolerance * (1.0 + f64::from(expected.norm())),
            "{label}: element {index} is {actual:?}, expected {expected:?}"
        );
    }
}

fn assert_real64_close(actual: &[f64], expected: &[f64], tolerance: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: element count");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{label}: element {index} is {actual}, expected {expected}"
        );
    }
}

macro_rules! c2c_case {
    ($scalar:ty, $close:path, $tolerance:expr, $label:expr, $world:expr) => {{
        let world = $world;
        let topology = topology(world);
        let input = Pencil::<2, 1>::new_default(Arc::clone(&topology), [4 * ranks(world), 4])
            .expect("input pencil");
        let extra = ExtraShape::scalar();
        let options = FftnOptions::default();
        let layout = DistributedLayout::default();
        let reference = MpiFftPlan::<Complex<$scalar>, Complex<$scalar>, 2, 1>::fftn(
            Arc::clone(&input),
            extra.clone(),
            &options,
            layout,
        )
        .expect("default-engine plan");
        let explicit = MpiFftPlan::<Complex<$scalar>, Complex<$scalar>, 2, 1>::fftn_with_engine(
            Arc::clone(&input),
            extra.clone(),
            &options,
            layout,
            Ok(CpuEngine::serial()),
        )
        .expect("explicit serial-engine plan");
        let native = MpiFftPlan::<Complex<$scalar>, Complex<$scalar>, 2, 1>::fftn_with_engine(
            Arc::clone(&input),
            extra.clone(),
            &options,
            layout,
            Ok(fftw_engine(FftwPlanning::Estimate, 1)),
        )
        .expect("FFTW plan");

        let zero = Complex::<$scalar>::default();
        let mut source =
            PencilArray::from_elem(reference.input_pencil().clone(), extra.clone(), zero)
                .expect("source");
        for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
            let phase = index as f64 * 0.37;
            *value = Complex::new(
                (phase.cos() * 0.5) as $scalar,
                (phase.sin() * 0.25) as $scalar,
            );
        }
        let original = source.as_slice().to_vec();
        let run = MpiFftRunOptions::default();

        let mut reference_out =
            PencilArray::from_elem(reference.output_pencil().clone(), extra.clone(), zero)
                .expect("reference output");
        let mut reference_workspace = reference.allocate_workspace().expect("reference workspace");
        reference
            .forward_into(&source, &mut reference_out, &mut reference_workspace, &run)
            .expect("default forward");

        let mut explicit_out =
            PencilArray::from_elem(explicit.output_pencil().clone(), extra.clone(), zero)
                .expect("explicit output");
        let mut explicit_workspace = explicit.allocate_workspace().expect("explicit workspace");
        explicit
            .forward_into(&source, &mut explicit_out, &mut explicit_workspace, &run)
            .expect("explicit forward");
        assert_eq!(
            explicit_out.as_slice(),
            reference_out.as_slice(),
            "{}: an explicit serial engine changed the default backend's result",
            $label
        );

        let mut native_out =
            PencilArray::from_elem(native.output_pencil().clone(), extra.clone(), zero)
                .expect("FFTW output");
        let mut native_workspace = native.allocate_workspace().expect("FFTW workspace");
        native
            .forward_into(&source, &mut native_out, &mut native_workspace, &run)
            .expect("FFTW forward");
        $close(
            native_out.as_slice(),
            reference_out.as_slice(),
            $tolerance,
            concat!($label, ": FFTW spectrum against the CPU reference"),
        );

        let mut restored =
            PencilArray::from_elem(native.input_pencil().clone(), extra.clone(), zero)
                .expect("restored");
        native
            .inverse_into(&native_out, &mut restored, &mut native_workspace, &run)
            .expect("FFTW inverse");
        $close(
            restored.as_slice(),
            &original,
            $tolerance,
            concat!($label, ": FFTW out-of-place round trip"),
        );

        let mut carrier = native.allocate_in_place().expect("carrier");
        carrier
            .view_mut()
            .expect("carrier view")
            .as_mut_slice()
            .copy_from_slice(&original);
        let mut in_place_workspace = native
            .allocate_in_place_workspace()
            .expect("in-place workspace");
        native
            .forward_in_place(&mut carrier, &mut in_place_workspace, &run)
            .expect("FFTW forward in place");
        $close(
            carrier.view().expect("carrier view").as_slice(),
            reference_out.as_slice(),
            $tolerance,
            concat!($label, ": FFTW in-place spectrum"),
        );
        native
            .inverse_in_place(&mut carrier, &mut in_place_workspace, &run)
            .expect("FFTW inverse in place");
        $close(
            carrier.view().expect("carrier view").as_slice(),
            &original,
            $tolerance,
            concat!($label, ": FFTW in-place round trip"),
        );
    }};
}

/// A minimal natively planned overlap run: a point-to-point route computes the
/// same spectrum with FFTW and with the CPU reference, in both directions.
fn overlap_case(world: &SimpleCommunicator) {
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
    )
    .expect("CPU plan");
    let native = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn_with_engine(
        input,
        extra.clone(),
        &options,
        layout,
        Ok(fftw_engine(FftwPlanning::Estimate, 1)),
    )
    .expect("FFTW plan");
    let zero = Complex::<f64>::default();
    let mut source =
        PencilArray::from_elem(cpu.input_pencil().clone(), extra.clone(), zero).expect("source");
    for (index, value) in source.as_mut_slice().iter_mut().enumerate() {
        let phase = index as f64 * 0.21;
        *value = Complex::new(phase.cos(), phase.sin() * 0.5);
    }
    let original = source.as_slice().to_vec();
    let mut run = MpiFftRunOptions::default();
    run.overlap = true;

    let mut cpu_out =
        PencilArray::from_elem(cpu.output_pencil().clone(), extra.clone(), zero).expect("CPU out");
    let mut cpu_workspace = cpu.allocate_workspace().expect("CPU workspace");
    cpu.forward_into(&source, &mut cpu_out, &mut cpu_workspace, &run)
        .expect("overlapped CPU forward");
    let mut native_out =
        PencilArray::from_elem(native.output_pencil().clone(), extra.clone(), zero)
            .expect("FFTW out");
    let mut native_workspace = native.allocate_workspace().expect("FFTW workspace");
    native
        .forward_into(&source, &mut native_out, &mut native_workspace, &run)
        .expect("overlapped FFTW forward");
    assert_complex64_close(
        native_out.as_slice(),
        cpu_out.as_slice(),
        1e-9,
        "FFTW overlapped spectrum against the CPU reference",
    );
    assert_eq!(
        source.as_slice(),
        original.as_slice(),
        "the overlapped forward modified its source"
    );
    let mut restored = PencilArray::from_elem(native.input_pencil().clone(), extra.clone(), zero)
        .expect("restored");
    native
        .inverse_into(&native_out, &mut restored, &mut native_workspace, &run)
        .expect("overlapped FFTW inverse");
    assert_complex64_close(
        restored.as_slice(),
        &original,
        1e-9,
        "FFTW overlapped round trip",
    );
}

fn real_cases(world: &SimpleCommunicator) {
    let ranks = ranks(world);
    let topology = topology(world);
    let extra = ExtraShape::scalar();
    let run = MpiFftRunOptions::default();

    // Real to complex against the CPU reference, then back.
    let real_shape = [4, 6 * ranks];
    let input =
        Pencil::<2, 1>::new_default(Arc::clone(&topology), real_shape).expect("real input pencil");
    let reference = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Arc::clone(&input),
        extra.clone(),
        &FftnOptions::default(),
        DistributedLayout::default(),
    )
    .expect("default-engine R2C plan");
    let native = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn_with_engine(
        Arc::clone(&input),
        extra.clone(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        Ok(fftw_engine(FftwPlanning::Estimate, 1)),
    )
    .expect("FFTW R2C plan");
    let mut real = PencilArray::from_elem(native.input_pencil().clone(), extra.clone(), 0.0)
        .expect("real input");
    for (index, value) in real.as_mut_slice().iter_mut().enumerate() {
        *value = (index as f64 * 0.11).sin() + index as f64 * 0.01;
    }
    let original = real.as_slice().to_vec();
    let mut reference_spectrum = PencilArray::from_elem(
        reference.output_pencil().clone(),
        extra.clone(),
        Complex::new(0.0, 0.0),
    )
    .expect("reference spectrum");
    let mut reference_workspace = reference.allocate_workspace().expect("reference workspace");
    reference
        .forward_into(
            &real,
            &mut reference_spectrum,
            &mut reference_workspace,
            &run,
        )
        .expect("default R2C forward");
    let mut spectrum = PencilArray::from_elem(
        native.output_pencil().clone(),
        extra.clone(),
        Complex::new(0.0, 0.0),
    )
    .expect("spectrum");
    let mut workspace = native.allocate_workspace().expect("FFTW R2C workspace");
    native
        .forward_into(&real, &mut spectrum, &mut workspace, &run)
        .expect("FFTW R2C forward");
    assert_complex64_close(
        spectrum.as_slice(),
        reference_spectrum.as_slice(),
        1e-9,
        "R2C: FFTW spectrum against the CPU reference",
    );
    let mut restored = PencilArray::from_elem(native.input_pencil().clone(), extra.clone(), 0.0)
        .expect("restored");
    native
        .inverse_into(&spectrum, &mut restored, &mut workspace, &run)
        .expect("FFTW R2C inverse");
    assert_real64_close(restored.as_slice(), &original, 1e-9, "R2C: FFTW round trip");

    // A DC-only spectrum unfolds to a constant real output of 1 / N.
    let c2r_shape = [6 * ranks, 4];
    let spectrum_pencil =
        Pencil::<2, 1>::new_default(Arc::clone(&topology), [c2r_shape[0], c2r_shape[1] / 2 + 1])
            .expect("spectrum pencil");
    let options = FftnOptions::default().shape(Some(c2r_shape.to_vec()));
    let known = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn_with_engine(
        spectrum_pencil,
        extra.clone(),
        &options,
        DistributedLayout::default(),
        Ok(fftw_engine(FftwPlanning::Estimate, 1)),
    )
    .expect("FFTW C2R plan");
    let mut dc_spectrum = PencilArray::from_elem(
        known.input_pencil().clone(),
        extra.clone(),
        Complex::new(0.0, 0.0),
    )
    .expect("DC spectrum");
    if let Some(dc) = dc_spectrum.get_global_mut(&[], [0, 0]) {
        *dc = Complex::new(1.0, 0.0);
    }
    let mut unfolded = PencilArray::from_elem(known.output_pencil().clone(), extra.clone(), 0.0)
        .expect("real output");
    let mut known_workspace = known.allocate_workspace().expect("FFTW C2R workspace");
    known
        .forward_into(&dc_spectrum, &mut unfolded, &mut known_workspace, &run)
        .expect("FFTW C2R forward");
    let expected = 1.0 / (c2r_shape[0] * c2r_shape[1]) as f64;
    for value in unfolded.as_slice() {
        assert!(
            (value - expected).abs() <= 1e-12,
            "C2R known value: {value} is not {expected}"
        );
    }

    // A real length of one: the half-spectrum keeps its single line.
    let single_pencil = Pencil::<2, 1>::new_default(Arc::clone(&topology), [4 * ranks, 1])
        .expect("single-line spectrum pencil");
    let single_options = FftnOptions::default().shape(Some(vec![4 * ranks, 1]));
    let single = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn_with_engine(
        single_pencil,
        extra.clone(),
        &single_options,
        DistributedLayout::default(),
        Ok(fftw_engine(FftwPlanning::Estimate, 1)),
    )
    .expect("FFTW C2R plan with a real length of one");
    assert_eq!(single.output_pencil().global_shape(), &[4 * ranks, 1]);
    let mut single_spectrum = PencilArray::from_elem(
        single.input_pencil().clone(),
        extra.clone(),
        Complex::new(0.0, 0.0),
    )
    .expect("single-line spectrum");
    if let Some(dc) = single_spectrum.get_global_mut(&[], [0, 0]) {
        *dc = Complex::new(1.0, 0.0);
    }
    let mut single_output = PencilArray::from_elem(single.output_pencil().clone(), extra, 0.0)
        .expect("single-line output");
    let mut single_workspace = single.allocate_workspace().expect("workspace");
    single
        .forward_into(
            &single_spectrum,
            &mut single_output,
            &mut single_workspace,
            &run,
        )
        .expect("FFTW C2R forward with a real length of one");
    let single_expected = 1.0 / (4 * ranks) as f64;
    for value in single_output.as_slice() {
        assert!(
            (value - single_expected).abs() <= 1e-12,
            "C2R real length one: {value} is not {single_expected}"
        );
    }
}

fn real32_case(world: &SimpleCommunicator) {
    let input = Pencil::new_default(topology(world), [4, 2 * ranks(world)]).unwrap();
    let extra = ExtraShape::scalar();
    let plan = MpiFftPlan::<f32, Complex<f32>, 2, 1>::rfftn_with_engine(
        input,
        extra.clone(),
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(fftw_engine(FftwPlanning::Estimate, 1)),
    )
    .unwrap();
    let src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0).unwrap();
    let mut spectrum = PencilArray::from_elem(
        plan.output_pencil().clone(),
        extra.clone(),
        Complex::default(),
    )
    .unwrap();
    let mut restored = PencilArray::from_elem(plan.input_pencil().clone(), extra, 0.0).unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    plan.forward_into(&src, &mut spectrum, &mut ws, &run)
        .unwrap();
    let expected = [
        Complex::new(4.0, 0.0),
        Complex::default(),
        Complex::default(),
    ];
    let (lines, tail) = spectrum.as_slice().as_chunks::<3>();
    assert!(!lines.is_empty() && tail.is_empty());
    for line in lines {
        assert_complex32_close(line, &expected, 3e-5, "f32 real FFT of a constant");
    }
    plan.inverse_into(&spectrum, &mut restored, &mut ws, &run)
        .unwrap();
    assert!(restored.as_slice().iter().all(|x| (x - 1.0).abs() < 3e-5));
}

fn allocation_counts(world: &SimpleCommunicator, batches: usize) -> [usize; 2] {
    let extra = ExtraShape::new(vec![batches]).unwrap();
    let input = Pencil::new_default(topology(world), [4, 2 * ranks(world)]).unwrap();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn_with_engine(
        input,
        extra.clone(),
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(fftw_engine(FftwPlanning::Estimate, 1)),
    )
    .unwrap();
    let zero = Complex::new(0.0, 0.0);
    let source =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).expect("source");
    let mut destination =
        PencilArray::from_elem(plan.output_pencil().clone(), extra, zero).expect("destination");
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let run = MpiFftRunOptions::default();
    let mut call = |destination: &mut PencilArray<Complex<f64>, 2, 1>| {
        plan.forward_into(&source, destination, &mut workspace, &run)
            .expect("FFTW forward");
    };
    std::array::from_fn(|_| measure(|| call(&mut destination)))
}

fn rejects_fftw_real_same(world: &SimpleCommunicator) {
    let input = Pencil::new_default(topology(world), [3, 2 * ranks(world)]).unwrap();
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    for result in [
        MpiFftPlan::<f64, f64, 2, 1>::r2rn_with_engine(
            input.clone(),
            extra.clone(),
            &R2rnOptions::default(),
            layout,
            Ok(fftw_engine(FftwPlanning::Estimate, 1)),
        ),
        MpiFftPlan::<f64, f64, 2, 1>::dhtn_with_engine(
            input,
            extra,
            &DhtnOptions::default(),
            layout,
            Ok(fftw_engine(FftwPlanning::Estimate, 1)),
        ),
    ] {
        assert!(matches!(
            result,
            Err(MpiFftError::Unsupported("FFTW for R2R or DHT"))
        ));
    }
}

fn rejects_mismatched_backend(world: &SimpleCommunicator) {
    if ranks(world) == 1 {
        return;
    }
    let engine = if world.rank() == 0 {
        Ok(fftw_engine(FftwPlanning::Estimate, 1))
    } else {
        Ok(CpuEngine::serial())
    };
    match unified_fftn(world, engine) {
        Ok(_) => panic!("ranks with different providers agreed one plan"),
        Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
        Err(error) => panic!("unexpected backend mismatch rejection: {error}"),
    }
}

fn rejects_mismatched_planning(world: &SimpleCommunicator) {
    if ranks(world) == 1 {
        return;
    }
    let engine = if world.rank() == 0 {
        Ok(fftw_engine(FftwPlanning::Estimate, 1))
    } else {
        Ok(fftw_engine(FftwPlanning::Measure, 1))
    };
    match unified_fftn(world, engine) {
        Ok(_) => panic!("ranks with different FFTW planning modes agreed one plan"),
        Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
        Err(error) => panic!("unexpected planning mismatch rejection: {error}"),
    }
}

fn rejects_mismatched_threads(world: &SimpleCommunicator) {
    if ranks(world) == 1 {
        return;
    }
    let engine = if world.rank() == 0 {
        Ok(fftw_engine(FftwPlanning::Estimate, 1))
    } else {
        Ok(fftw_engine(FftwPlanning::Estimate, 2))
    };
    match unified_fftn(world, engine) {
        Ok(_) => panic!("ranks with different FFTW thread counts agreed one plan"),
        Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
        Err(error) => panic!("unexpected thread-count mismatch rejection: {error}"),
    }
}

fn rejects_provider_load_failure(world: &SimpleCommunicator) {
    let engine: Result<CpuEngine, MpiFftError> = if world.rank() == 0 {
        Fftw::load_from(
            Path::new("/nonexistent/pencil-fftw"),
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
        Ok(fftw_engine(FftwPlanning::Estimate, 1))
    };
    match unified_fftn(world, engine) {
        Ok(_) => panic!("a failed provider load was accepted"),
        Err(MpiFftError::Fftw(error)) => {
            assert_eq!(
                world.rank(),
                0,
                "only the failing rank keeps its load error"
            );
            println!("unified FFTW load failure: {error}");
        }
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
            assert_ne!(
                world.rank(),
                0,
                "peers see the collective precondition failure"
            );
        }
        Err(error) => panic!("unexpected load-failure rejection: {error}"),
    }
}

fn rejects_unidentified_provider(world: &SimpleCommunicator) {
    if ranks(world) == 1 {
        return;
    }
    let engine: Result<CpuEngine, MpiFftError> = if world.rank() == 0 {
        let mut engine = CpuEngine::serial();
        engine.set_fft_provider(Arc::new(7_u32));
        Ok(engine)
    } else {
        Ok(fftw_engine(FftwPlanning::Estimate, 1))
    };
    match unified_fftn(world, engine) {
        Ok(_) => panic!("an unidentifiable provider was accepted"),
        Err(MpiFftError::Unsupported(_)) => {
            assert_eq!(world.rank(), 0, "only that rank keeps its local rejection");
        }
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
            assert_ne!(
                world.rank(),
                0,
                "peers see the collective precondition failure"
            );
        }
        Err(error) => panic!("unexpected provider rejection: {error}"),
    }
}

#[test]
#[ignore = "needs a native FFTW host; one MPI binary per invocation, run with --ignored --exact"]
fn distributed_unified_fftw_one_mpi_binary() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        c2c_case!(f64, assert_complex64_close, 1e-9, "f64 C2C", &world);
        c2c_case!(f32, assert_complex32_close, 3e-5, "f32 C2C", &world);
        real_cases(&world);
        real32_case(&world);
        overlap_case(&world);
        let counts = allocation_counts(&world, 1);
        let control = allocation_counts(&world, 0);
        assert_eq!(
            counts, control,
            "FFTW local stages allocate on a caller execution"
        );
        rejects_fftw_real_same(&world);
        rejects_mismatched_backend(&world);
        rejects_mismatched_planning(&world);
        rejects_mismatched_threads(&world);
        rejects_provider_load_failure(&world);
        rejects_unidentified_provider(&world);
        world.barrier();
        if world.rank() == 0 {
            println!("PASSED distributed_unified_fftw_one_mpi_binary");
        }
    }
    drop(universe);
}
