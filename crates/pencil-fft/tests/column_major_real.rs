#![cfg(feature = "distributed")]

use std::sync::Arc;

use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil};
use pencil_fft::{
    AxisSelection, C2rError, C2rPlan, Complex, DhtPlan, DistributedLayout, FftError, R2cError,
    R2cPlan, TransposeMethod,
};

fn mark_case<const M: usize>(topology: &MpiTopology<M>, case: &str) {
    println!();
    println!(
        "CM_FFT_REAL_CASE={case} rank={} size={}",
        topology.rank(),
        topology.communicator().size()
    );
}

fn product<const N: usize>(shape: [usize; N]) -> usize {
    shape.into_iter().product()
}

fn selected_volume<const N: usize>(shape: [usize; N], selection: AxisSelection<N>) -> f64 {
    (0..N)
        .filter(|&axis| selection.contains(axis))
        .map(|axis| shape[axis])
        .product::<usize>() as f64
}

fn unravel<const N: usize>(mut linear: usize, shape: [usize; N]) -> [usize; N] {
    let mut coordinates = [0; N];
    for axis in 0..N {
        coordinates[axis] = linear % shape[axis];
        linear /= shape[axis];
    }
    coordinates
}

fn local_offset<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    batch: usize,
    global: [usize; N],
) -> usize {
    let axes = pencil.permutation().axes().map(|axis| axis.index());
    let memory_shape = pencil.local_shape_memory();
    let mut offset = batch * pencil.local_len();
    let mut stride = 1;
    for memory_axis in 0..N {
        let logical_axis = axes[memory_axis];
        let local = global[logical_axis] - pencil.local_ranges()[logical_axis].start;
        offset += local * stride;
        stride *= memory_shape[memory_axis];
    }
    offset
}

fn for_each_owned<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    batches: usize,
    mut visit: impl FnMut(usize, [usize; N]),
) {
    let local_shape = pencil.local_shape_logical();
    for batch in 0..batches {
        for linear in 0..pencil.local_len() {
            let local = unravel(linear, local_shape);
            visit(
                batch,
                std::array::from_fn(|axis| pencil.local_ranges()[axis].start + local[axis]),
            );
        }
    }
}

fn real_signal<const N: usize>(batch: usize, x: [usize; N], seed: f64) -> f64 {
    let mut value = 0.173 + batch as f64 * 0.317 + seed;
    let mut phase = 0.0;
    for (axis, coordinate) in x.iter().copied().enumerate() {
        value += (axis + 2) as f64 * (coordinate + 1) as f64 * 0.071;
        phase += (axis + 1) as f64 * (coordinate + 1) as f64 * 0.23;
    }
    value + phase.sin() * 0.19
}

fn direct_spectrum<const N: usize>(
    batch: usize,
    target: [usize; N],
    shape: [usize; N],
    selection: AxisSelection<N>,
    seed: f64,
) -> Complex<f64> {
    let mut result = Complex::new(0.0, 0.0);
    for linear in 0..product(shape) {
        let x = unravel(linear, shape);
        if (0..N).any(|axis| !selection.contains(axis) && x[axis] != target[axis]) {
            continue;
        }
        let phase = -std::f64::consts::TAU
            * (0..N)
                .filter(|&axis| selection.contains(axis))
                .map(|axis| target[axis] as f64 * x[axis] as f64 / shape[axis] as f64)
                .sum::<f64>();
        let (sin, cos) = phase.sin_cos();
        let value = real_signal(batch, x, seed);
        result.re += value * cos;
        result.im += value * sin;
    }
    result
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 2e-9 * (1.0 + expected.abs()),
        "CM_FFT_REAL_CONTRACT: {label}: actual={actual:.17e}, expected={expected:.17e}"
    );
}

fn run_default_r2c_c2r(topology: &Arc<MpiTopology<1>>, layout: DistributedLayout) {
    let case = match (layout.permute_dims, layout.transpose_method) {
        (false, TransposeMethod::AllToAllv) => "default_no_permute_alltoallv",
        (false, TransposeMethod::PointToPoint) => "default_no_permute_p2p",
        (true, TransposeMethod::AllToAllv) => "default_permute_alltoallv",
        (true, TransposeMethod::PointToPoint) => "default_permute_p2p",
    };
    mark_case(topology, case);
    let real_shape = [5, 4];
    let reduced_shape = [3, 4];
    let extra = ExtraShape::new([2, 3]).unwrap();
    let selection = AxisSelection::all();
    let r2c = R2cPlan::<f64, 2, 1>::from_shape_with_layout(
        Arc::clone(topology),
        real_shape,
        extra.clone(),
        layout,
    )
    .expect("CM_FFT_REAL_CONTRACT: canonical real input must construct");
    assert_eq!(r2c.input_pencil().global_shape(), &real_shape);
    assert_eq!(
        r2c.input_pencil().decomposition().map(|axis| axis.index()),
        [1],
        "CM_FFT_REAL_CONTRACT: canonical input uses trailing default decomposition"
    );
    assert_eq!(r2c.output_pencil().global_shape(), &reduced_shape);
    assert_eq!(
        r2c.stage_geometry()
            .iter()
            .map(|stage| stage.axis)
            .collect::<Vec<_>>(),
        [0, 1],
        "CM_FFT_REAL_CONTRACT: R2C applies the default minimum reduction axis first, then selected axes ascending"
    );

    let batches = extra.element_count();
    let input_pencil = Arc::clone(r2c.input_pencil());
    let mut input = r2c.allocate_input().unwrap();
    for_each_owned(&input_pencil, batches, |batch, x| {
        input.as_mut_slice()[local_offset(&input_pencil, batch, x)] = real_signal(batch, x, 0.0);
    });
    let input_before = input.as_slice().to_vec();
    let mut spectrum = r2c.allocate_output().unwrap();
    let mut r2c_workspace = r2c.allocate_workspace().unwrap();
    r2c.forward(&input, &mut spectrum, &mut r2c_workspace)
        .unwrap();
    assert_eq!(input.as_slice(), input_before.as_slice());
    let output_pencil = Arc::clone(r2c.output_pencil());
    for_each_owned(&output_pencil, batches, |batch, k| {
        let actual = spectrum.as_slice()[local_offset(&output_pencil, batch, k)];
        let expected = direct_spectrum(batch, k, real_shape, selection, 0.0);
        assert_close(actual.re, expected.re, "default forward real part");
        assert_close(actual.im, expected.im, "default forward imaginary part");
    });

    let c2r = C2rPlan::<f64, 2, 1>::from_shape_with_selection_and_layout(
        Arc::clone(topology),
        reduced_shape,
        real_shape[0],
        extra.clone(),
        selection,
        layout,
    )
    .expect("CM_FFT_REAL_CONTRACT: explicit odd real length must construct C2R");
    assert_eq!(
        c2r.stage_geometry()
            .iter()
            .map(|stage| stage.axis)
            .collect::<Vec<_>>(),
        [1, 0],
        "CM_FFT_REAL_CONTRACT: independent C2R runs selected non-reduction axes descending and reduces last"
    );
    let c2r_input_pencil = Arc::clone(c2r.input_pencil());
    let mut independent_input = c2r.allocate_input().unwrap();
    for_each_owned(&c2r_input_pencil, batches, |batch, k| {
        independent_input.as_mut_slice()[local_offset(&c2r_input_pencil, batch, k)] =
            direct_spectrum(batch, k, real_shape, selection, 1.7);
    });
    let independent_before = independent_input.as_slice().to_vec();
    let mut recovered = c2r.allocate_output().unwrap();
    let mut c2r_workspace = c2r.allocate_workspace().unwrap();
    c2r.forward(&independent_input, &mut recovered, &mut c2r_workspace)
        .unwrap();
    assert_eq!(independent_input.as_slice(), independent_before.as_slice());
    let inverse_scale = selected_volume(real_shape, selection);
    let c2r_output_pencil = Arc::clone(c2r.output_pencil());
    for_each_owned(&c2r_output_pencil, batches, |batch, x| {
        let actual = recovered.as_slice()[local_offset(&c2r_output_pencil, batch, x)];
        assert_close(
            actual,
            inverse_scale * real_signal(batch, x, 1.7),
            "independent inverse",
        );
    });
}

fn explicit_nonleading_reduction(topology: &Arc<MpiTopology<2>>) {
    mark_case(topology, "explicit_nonleading_even");
    let real_shape = [2, 3, 6, 4];
    let reduced_shape = [2, 3, 4, 4];
    let extra = ExtraShape::new([2]).unwrap();
    let selection = AxisSelection::from_indices([3, 1, 2]).unwrap();
    let input = Pencil::new_default(Arc::clone(topology), real_shape).unwrap();
    let r2c =
        R2cPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(input, extra.clone(), selection, 2)
            .expect("CM_FFT_REAL_CONTRACT: selected non-leading reduction axis must construct R2C");
    assert_eq!(r2c.output_pencil().global_shape(), &reduced_shape);
    assert_eq!(
        r2c.stage_geometry()
            .iter()
            .map(|stage| stage.axis)
            .collect::<Vec<_>>(),
        [2, 1, 3],
        "CM_FFT_REAL_CONTRACT: explicit R2C reduction precedes other selected ascending axes"
    );
    assert_eq!(
        r2c.output_pencil()
            .permutation()
            .axes()
            .map(|axis| axis.index()),
        [3, 1, 2, 0],
        "CM_FFT_REAL_CONTRACT: selected route produces a non-self-inverse physical permutation"
    );

    let batches = extra.element_count();
    let real_input_pencil = Arc::clone(r2c.input_pencil());
    let mut real_input = r2c.allocate_input().unwrap();
    for_each_owned(&real_input_pencil, batches, |batch, x| {
        real_input.as_mut_slice()[local_offset(&real_input_pencil, batch, x)] =
            real_signal(batch, x, 0.4);
    });
    let mut forward_output = r2c.allocate_output().unwrap();
    let mut r2c_workspace = r2c.allocate_workspace().unwrap();
    r2c.forward(&real_input, &mut forward_output, &mut r2c_workspace)
        .unwrap();
    let r2c_output_pencil = Arc::clone(r2c.output_pencil());
    for_each_owned(&r2c_output_pencil, batches, |batch, k| {
        let actual = forward_output.as_slice()[local_offset(&r2c_output_pencil, batch, k)];
        let expected = direct_spectrum(batch, k, real_shape, selection, 0.4);
        assert_close(actual.re, expected.re, "explicit-axis forward real part");
        assert_close(
            actual.im,
            expected.im,
            "explicit-axis forward imaginary part",
        );
    });

    let complex_input = Pencil::new_default(Arc::clone(topology), reduced_shape).unwrap();
    let c2r = C2rPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
        complex_input,
        real_shape[2],
        extra,
        selection,
        2,
    )
    .expect("CM_FFT_REAL_CONTRACT: explicit even non-leading C2R length must construct");
    assert_eq!(c2r.output_pencil().global_shape(), &real_shape);
    assert_eq!(
        c2r.stage_geometry()
            .iter()
            .map(|stage| stage.axis)
            .collect::<Vec<_>>(),
        [3, 1, 2],
        "CM_FFT_REAL_CONTRACT: independent C2R runs other selected axes descending before explicit reduction"
    );
    assert_eq!(
        c2r.output_pencil()
            .permutation()
            .axes()
            .map(|axis| axis.index()),
        [2, 1, 3, 0],
        "CM_FFT_REAL_CONTRACT: independent C2R uses its reversed route rather than R2C endpoint layout"
    );
    let c2r_input_pencil = Arc::clone(c2r.input_pencil());
    let mut independent_input = c2r.allocate_input().unwrap();
    for_each_owned(&c2r_input_pencil, batches, |batch, k| {
        independent_input.as_mut_slice()[local_offset(&c2r_input_pencil, batch, k)] =
            direct_spectrum(batch, k, real_shape, selection, 1.7);
    });
    let mut recovered = c2r.allocate_output().unwrap();
    let mut c2r_workspace = c2r.allocate_workspace().unwrap();
    c2r.forward(&independent_input, &mut recovered, &mut c2r_workspace)
        .unwrap();
    let inverse_scale = selected_volume(real_shape, selection);
    let c2r_output_pencil = Arc::clone(c2r.output_pencil());
    for_each_owned(&c2r_output_pencil, batches, |batch, x| {
        let actual = recovered.as_slice()[local_offset(&c2r_output_pencil, batch, x)];
        assert_close(
            actual,
            inverse_scale * real_signal(batch, x, 1.7),
            "explicit-axis independent inverse",
        );
    });
}

fn explicit_unit_length_reduction(topology: &Arc<MpiTopology<2>>) {
    mark_case(topology, "explicit_length_one_empty_ranks");
    let shape = [2, 3, 1, 4];
    let selection = AxisSelection::from_indices([2]).unwrap();
    let input = Pencil::new_default(Arc::clone(topology), shape).unwrap();
    let r2c = R2cPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
        input,
        ExtraShape::scalar(),
        selection,
        2,
    )
    .expect("CM_FFT_REAL_CONTRACT: length-one real boundary must construct");
    assert_eq!(r2c.output_pencil().global_shape(), &shape);
    assert_eq!(
        r2c.stage_geometry()
            .iter()
            .map(|stage| stage.axis)
            .collect::<Vec<_>>(),
        [2]
    );
    let input_pencil = Arc::clone(r2c.input_pencil());
    let mut input = r2c.allocate_input().unwrap();
    for_each_owned(&input_pencil, 1, |batch, x| {
        input.as_mut_slice()[local_offset(&input_pencil, batch, x)] = real_signal(batch, x, 2.3);
    });
    let mut spectrum = r2c.allocate_output().unwrap();
    let mut workspace = r2c.allocate_workspace().unwrap();
    r2c.forward(&input, &mut spectrum, &mut workspace).unwrap();
    let output_pencil = Arc::clone(r2c.output_pencil());
    for_each_owned(&output_pencil, 1, |batch, k| {
        let actual = spectrum.as_slice()[local_offset(&output_pencil, batch, k)];
        let expected = direct_spectrum(batch, k, shape, selection, 2.3);
        assert_close(actual.re, expected.re, "length-one forward real part");
        assert_close(actual.im, expected.im, "length-one forward imaginary part");
    });

    let complex_input = Pencil::new_default(Arc::clone(topology), shape).unwrap();
    let c2r = C2rPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
        complex_input,
        1,
        ExtraShape::scalar(),
        selection,
        2,
    )
    .expect("CM_FFT_REAL_CONTRACT: explicit length-one C2R must construct");
    let c2r_input_pencil = Arc::clone(c2r.input_pencil());
    let mut independent_input = c2r.allocate_input().unwrap();
    for_each_owned(&c2r_input_pencil, 1, |batch, k| {
        independent_input.as_mut_slice()[local_offset(&c2r_input_pencil, batch, k)] =
            direct_spectrum(batch, k, shape, selection, 3.1);
    });
    let mut recovered = c2r.allocate_output().unwrap();
    let mut c2r_workspace = c2r.allocate_workspace().unwrap();
    c2r.forward(&independent_input, &mut recovered, &mut c2r_workspace)
        .unwrap();
    let inverse_scale = selected_volume(shape, selection);
    let output_pencil = Arc::clone(c2r.output_pencil());
    for_each_owned(&output_pencil, 1, |batch, x| {
        let actual = recovered.as_slice()[local_offset(&output_pencil, batch, x)];
        assert_close(
            actual,
            inverse_scale * real_signal(batch, x, 3.1),
            "length-one independent inverse",
        );
    });
}

fn assert_r2c_descriptor_mismatch(result: Result<(), R2cError>, case: &str) {
    assert!(
        matches!(
            result,
            Err(R2cError::Fft(FftError::CollectiveDescriptorMismatch))
        ),
        "CM_FFT_REAL_CONTRACT: {case} must fail collectively with a typed descriptor mismatch; got {result:?}"
    );
}

fn assert_c2r_descriptor_mismatch(result: Result<(), C2rError>, case: &str) {
    assert!(
        matches!(
            result,
            Err(C2rError::Fft(FftError::CollectiveDescriptorMismatch))
        ),
        "CM_FFT_REAL_CONTRACT: {case} must fail collectively with a typed descriptor mismatch; got {result:?}"
    );
}

fn rank_disagreement_cases(
    world: &mpi::topology::SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
) {
    if world.size() == 1 {
        return;
    }
    let rank = world.rank();
    let shape = [2, 3, 6, 4];
    let selection = AxisSelection::from_indices([1, 2, 3]).unwrap();

    mark_case(topology, "mismatch_reduction_axis");
    let reduction = if rank == 0 { 1 } else { 2 };
    let result = R2cPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
        Pencil::new_default(Arc::clone(topology), shape).unwrap(),
        ExtraShape::scalar(),
        selection,
        reduction,
    )
    .map(|_| ());
    assert_r2c_descriptor_mismatch(result, "rank-varying reduction axis");

    mark_case(topology, "mismatch_selection");
    let selected = if rank == 0 {
        selection
    } else {
        AxisSelection::from_indices([0, 2, 3]).unwrap()
    };
    let result = R2cPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
        Pencil::new_default(Arc::clone(topology), shape).unwrap(),
        ExtraShape::scalar(),
        selected,
        2,
    )
    .map(|_| ());
    assert_r2c_descriptor_mismatch(result, "rank-varying axis selection");

    mark_case(topology, "mismatch_scalar_type");
    let result = if rank == 0 {
        R2cPlan::<f32, 4, 2>::from_pencil_with_reduction_axis(
            Pencil::new_default(Arc::clone(topology), shape).unwrap(),
            ExtraShape::scalar(),
            selection,
            2,
        )
        .map(|_| ())
    } else {
        R2cPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
            Pencil::new_default(Arc::clone(topology), shape).unwrap(),
            ExtraShape::scalar(),
            selection,
            2,
        )
        .map(|_| ())
    };
    assert_r2c_descriptor_mismatch(result, "rank-varying real scalar type");

    mark_case(topology, "mismatch_real_length");
    let real_len = if rank == 0 { 6 } else { 7 };
    let result = C2rPlan::<f64, 4, 2>::from_pencil_with_reduction_axis(
        Pencil::new_default(Arc::clone(topology), [2, 3, 4, 4]).unwrap(),
        real_len,
        ExtraShape::scalar(),
        selection,
        2,
    )
    .map(|_| ());
    assert_c2r_descriptor_mismatch(result, "rank-varying original real length");
}

fn dht_empty_selection_is_a_valid_noop(topology: &Arc<MpiTopology<1>>) {
    mark_case(topology, "empty_dht_noop");
    let plan = DhtPlan::<f64, 2, 1>::from_shape_with_selection_and_layout(
        Arc::clone(topology),
        [5, 4],
        ExtraShape::scalar(),
        AxisSelection::empty(),
        DistributedLayout {
            transpose_method: TransposeMethod::AllToAllv,
            permute_dims: false,
        },
    )
    .expect("CM_FFT_REAL_CONTRACT: empty DHT selection is a validated no-op");
    assert!(plan.input_pencil().same_layout(plan.output_pencil()));
    let mut input = plan.allocate_input().unwrap();
    for (index, value) in input.as_mut_slice().iter_mut().enumerate() {
        *value = index as f64 + 0.25;
    }
    let before = input.as_slice().to_vec();
    let mut output = plan.allocate_output().unwrap();
    let mut workspace = plan.allocate_workspace().unwrap();
    plan.forward(&input, &mut output, &mut workspace).unwrap();
    assert_eq!(
        output.as_slice(),
        before,
        "CM_FFT_REAL_CONTRACT: empty DHT selection preserves every value"
    );
}

#[test]
fn column_major_real_contract() {
    let universe = mpi::initialize().expect("MPI must not already be initialized");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 4 | 6), "run with 1, 4, or 6 ranks");
    println!();
    println!(
        "CM_FFT_REAL_CASE=column_major_real_contract rank={} size={}",
        world.rank(),
        size
    );
    let one = MpiTopology::<1>::new(&world, [size]).unwrap();
    let grid = match size {
        1 => [1, 1],
        4 => [2, 2],
        6 => [2, 3],
        _ => unreachable!(),
    };
    let two = MpiTopology::<2>::new(&world, grid).unwrap();
    for permute_dims in [false, true] {
        for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
            let layout = DistributedLayout {
                transpose_method,
                permute_dims,
            };
            run_default_r2c_c2r(&one, layout);
        }
    }
    explicit_nonleading_reduction(&two);
    explicit_unit_length_reduction(&two);
    rank_disagreement_cases(&world, &two);
    dht_empty_selection_is_a_valid_noop(&one);
}
