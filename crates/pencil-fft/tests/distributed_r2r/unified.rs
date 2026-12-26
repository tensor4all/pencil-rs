use super::{
    Complex, TestValue, array::elem_array, assert_ownership, check_slice, dht_oracle, fill_slice,
    fill_view, overlap, tensor_oracle, timing::assert_timing, value_tensor,
};
use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil, SpatialAxis};
use pencil_fft::R2rKind;
use pencil_fft::{
    CpuEngine, DhtnOptions, DistributedLayout, MpiFftError, MpiFftPlan, MpiFftRunOptions, R2rNorm,
    R2rnOptions, TransposeMethod,
};
use std::sync::Arc;

const SHAPE: [usize; 3] = [3, 2, 5];
const KINDS: [R2rKind; 8] = [
    R2rKind::DctI,
    R2rKind::DctII,
    R2rKind::DctIII,
    R2rKind::DctIV,
    R2rKind::DstI,
    R2rKind::DstII,
    R2rKind::DstIII,
    R2rKind::DstIV,
];
/// Three axes: `-1` (distributed) and `0` (local) so a route has both kinds.
const AXES: [isize; 2] = [-1, 0];

/// One kind applies to every listed axis; otherwise one kind per listed axis.
fn kind_masks<const N: usize>(listed: &[usize], kinds: &[R2rKind]) -> [Option<R2rKind>; N] {
    let mut masks = [None; N];
    for (index, &axis) in listed.iter().enumerate() {
        masks[axis] = Some(kinds[index % kinds.len()]);
    }
    masks
}

fn layouts() -> Vec<DistributedLayout> {
    let mut layouts = Vec::new();
    for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for permute_dims in [true, false] {
            layouts.push(DistributedLayout {
                transpose_method,
                permute_dims,
            });
        }
    }
    layouts
}

fn point_to_point() -> DistributedLayout {
    DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    }
}

/// Whether this layout accepts the overlap run option.
fn overlaps(layout: DistributedLayout) -> bool {
    layout.transpose_method == TransposeMethod::PointToPoint
}

fn initial_transition<T, const N: usize, const M: usize>(
    plan: &MpiFftPlan<T, T, N, M>,
    listed: &[usize],
) -> bool {
    let first = *listed.iter().min().unwrap();
    (plan.layout().permute_dims && first != 0)
        || plan
            .input_pencil()
            .decomposition()
            .map(SpatialAxis::index)
            .contains(&first)
}

/// Runs one plan out of place and in place against the oracle, then with
/// timing, and finally with overlap where the layout accepts it.
fn exercise<T: TestValue, const N: usize, const M: usize>(
    plan: &MpiFftPlan<T, T, N, M>,
    oracle: impl Fn(&[Complex<f64>], bool) -> Vec<Complex<f64>>,
    round_trip_scale: f64,
    stages: usize,
    initial: bool,
    case: &str,
    engine: &mut CpuEngine,
) {
    let extra = plan.extra_shape().clone();
    let shape = *plan.input_pencil().global_shape();
    let layout = plan.layout();
    let input = &value_tensor::<T, N>(shape, extra.dimensions(), 2.0);
    let reverse_input = &value_tensor::<T, N>(shape, extra.dimensions(), -3.0);
    let zero = T::from_parts(0.0, 0.0);
    let arr = |p, msg| elem_array(p, &extra, zero, msg);
    let check_time = |r: &pencil_fft::MpiFftRunReport<N>, tag: &str| {
        assert_timing(r, stages, Some(initial), &format!("{case} {tag}"));
    };
    let mut src = arr(plan.input_pencil(), "src");
    let mut dst = arr(plan.output_pencil(), "dst");
    assert_ownership(
        src.pencil(),
        &extra,
        src.len(),
        &format!("{case} input ownership"),
    );
    assert_ownership(
        dst.pencil(),
        &extra,
        dst.len(),
        &format!("{case} output ownership"),
    );
    let mut restored = arr(plan.input_pencil(), "restored");
    let mut ws = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    fill_slice(src.as_mut_slice(), plan.input_pencil(), &extra, input);
    let snapshot = src.as_slice().to_vec();
    let forward = oracle(input, false);
    let report = plan
        .forward_into(&src, &mut dst, &mut ws, &run, engine)
        .unwrap();
    assert_eq!(
        report.timing, None,
        "{case}: a run without timing reports none"
    );
    check_slice(dst.as_slice(), dst.pencil(), &extra, &forward, case);
    assert_eq!(src.as_slice(), snapshot);

    fill_slice(
        dst.as_mut_slice(),
        plan.output_pencil(),
        &extra,
        reverse_input,
    );
    let snapshot = dst.as_slice().to_vec();
    let inverse = oracle(reverse_input, true);
    plan.inverse_into(&dst, &mut restored, &mut ws, &run, engine)
        .unwrap();
    check_slice(
        restored.as_slice(),
        restored.pencil(),
        &extra,
        &inverse,
        case,
    );
    assert_eq!(dst.as_slice(), snapshot);

    let mut carrier = plan.allocate_in_place().unwrap();
    let mut in_place = plan.allocate_in_place_workspace().unwrap();
    let expected: Vec<_> = input.iter().map(|v| *v * round_trip_scale).collect();
    let mut timed_run = MpiFftRunOptions::default();
    timed_run.timing = true;
    for opts in [run, timed_run] {
        fill_view(&mut carrier.view_mut().unwrap(), input);
        let fwd = plan
            .forward_in_place(&mut carrier, &mut in_place, &opts, engine)
            .unwrap();
        let actual = carrier.view().unwrap();
        assert!(actual.pencil().same_layout(plan.output_pencil()));
        check_slice(actual.as_slice(), actual.pencil(), &extra, &forward, case);
        let inv = plan
            .inverse_in_place(&mut carrier, &mut in_place, &opts, engine)
            .unwrap();
        let actual = carrier.view().unwrap();
        assert!(actual.pencil().same_layout(plan.input_pencil()));
        check_slice(actual.as_slice(), actual.pencil(), &extra, &expected, case);
        if opts.timing {
            check_time(&fwd, "forward in place");
            check_time(&inv, "inverse in place");
        }
    }

    // Timed and (for point-to-point routes) overlapped out-of-place runs.
    let mut timed_dst = arr(plan.output_pencil(), "timed dst");
    let mut timed_restored = arr(plan.input_pencil(), "timed restored");
    let fwd = plan
        .forward_into(&src, &mut timed_dst, &mut ws, &timed_run, engine)
        .unwrap();
    check_slice(
        timed_dst.as_slice(),
        timed_dst.pencil(),
        &extra,
        &forward,
        case,
    );
    check_time(&fwd, "forward");
    let inv = plan
        .inverse_into(&timed_dst, &mut timed_restored, &mut ws, &timed_run, engine)
        .unwrap();
    check_time(&inv, "inverse");

    if overlaps(layout) {
        let mut overlap_run = timed_run;
        overlap_run.overlap = true;
        let mut overlapped = arr(plan.output_pencil(), "overlapped");
        let fwd = plan
            .forward_into(&src, &mut overlapped, &mut ws, &overlap_run, engine)
            .unwrap();
        assert_eq!(
            overlapped.as_slice(),
            timed_dst.as_slice(),
            "{case}: overlap forward"
        );
        check_time(&fwd, "overlapped forward");
        let mut overlapped_back = arr(plan.input_pencil(), "overlapped back");
        let inv = plan
            .inverse_into(
                &overlapped,
                &mut overlapped_back,
                &mut ws,
                &overlap_run,
                engine,
            )
            .unwrap();
        assert_eq!(
            overlapped_back.as_slice(),
            timed_restored.as_slice(),
            "{case}: overlap inverse"
        );
        check_time(&inv, "overlapped inverse");
        fill_view(&mut carrier.view_mut().unwrap(), input);
        overlap::assert_in_place_overlap_rejected(plan, &mut carrier, &mut in_place, case, engine);
    }
}

fn run_case<T: TestValue, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    axes: &[isize],
    kinds: Option<&[R2rKind]>,
    norm: R2rNorm,
    engine: &mut CpuEngine,
) {
    let shape = *input.global_shape();
    let normalized = norm == R2rNorm::Inverse;
    let (plan, listed, mask, factor, masks, label) = match kinds {
        Some(kinds) => {
            let options = R2rnOptions::default()
                .axes(axes.to_vec())
                .kinds(kinds.to_vec())
                .norm(norm);
            let plan =
                MpiFftPlan::<T, T, N, M>::r2rn(input, extra.clone(), &options, layout, Ok(engine))
                    .unwrap();
            let (listed, mask) = super::axes::resolve_axes::<N>(axes);
            let masks = kind_masks::<N>(&listed, kinds);
            (
                plan,
                listed,
                mask,
                super::r2r_factor(shape, masks),
                Some(masks),
                format!("unified R2R {axes:?} {kinds:?} {norm:?} {layout:?}"),
            )
        }
        None => {
            let options = DhtnOptions::default().axes(axes.to_vec()).norm(norm);
            let plan =
                MpiFftPlan::<T, T, N, M>::dhtn(input, extra.clone(), &options, layout, Ok(engine))
                    .unwrap();
            let (listed, mask) = super::axes::resolve_axes::<N>(axes);
            (
                plan,
                listed,
                mask,
                super::dht_factor(shape, mask),
                None,
                format!("unified DHT {axes:?} {norm:?} {layout:?}"),
            )
        }
    };
    let round_trip_scale = if normalized { factor.recip() } else { factor };
    let initial = initial_transition(&plan, &listed);
    exercise::<T, N, M>(
        &plan,
        |values, inverse| match masks {
            Some(masks) => tensor_oracle(
                values,
                shape,
                extra.dimensions(),
                masks,
                inverse,
                normalized,
            ),
            None => dht_oracle(values, shape, extra.dimensions(), mask, normalized),
        },
        round_trip_scale,
        listed.len(),
        initial,
        &label,
        engine,
    );
}

fn r2r<T: TestValue, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    axes: &[isize],
    kinds: &[R2rKind],
    norm: R2rNorm,
    engine: &mut CpuEngine,
) {
    run_case::<T, N, M>(input, extra, layout, axes, Some(kinds), norm, engine);
}

fn dht<T: TestValue, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    axes: &[isize],
    norm: R2rNorm,
    engine: &mut CpuEngine,
) {
    run_case::<T, N, M>(input, extra, layout, axes, None, norm, engine);
}

pub(super) fn check(
    topology: &Arc<MpiTopology<1>>,
    topology_2d: &Arc<MpiTopology<2>>,
    engine: &mut CpuEngine,
) {
    let input = || Pencil::new_default(topology.clone(), SHAPE).unwrap();
    let extra = ExtraShape::new(vec![1, 2, 1, 1, 3, 1]).unwrap();
    let layout = DistributedLayout::default();

    for kind in KINDS {
        r2r::<f64, 3, 1>(
            input(),
            &extra,
            layout,
            &AXES,
            &[kind],
            R2rNorm::None,
            engine,
        );
        r2r::<f32, 3, 1>(
            input(),
            &extra,
            layout,
            &AXES,
            &[kind],
            R2rNorm::Inverse,
            engine,
        );
    }
    for kind in [KINDS[1], KINDS[6]] {
        r2r::<Complex<f64>, 3, 1>(
            input(),
            &extra,
            layout,
            &AXES,
            &[kind],
            R2rNorm::Inverse,
            engine,
        );
        r2r::<Complex<f32>, 3, 1>(
            input(),
            &extra,
            layout,
            &AXES,
            &[kind],
            R2rNorm::None,
            engine,
        );
    }

    for layout in layouts() {
        r2r::<Complex<f64>, 3, 1>(
            input(),
            &extra,
            layout,
            &AXES,
            &[KINDS[4], KINDS[1]],
            R2rNorm::Inverse,
            engine,
        );
        for norm in [R2rNorm::None, R2rNorm::Inverse] {
            dht::<Complex<f32>, 3, 1>(input(), &extra, layout, &AXES, norm, engine);
        }
    }

    r2r::<Complex<f32>, 3, 1>(
        input(),
        &extra,
        layout,
        &[0],
        &[KINDS[3]],
        R2rNorm::Inverse,
        engine,
    );
    r2r::<Complex<f64>, 3, 1>(
        input(),
        &extra,
        layout,
        &[-1],
        &[KINDS[5]],
        R2rNorm::None,
        engine,
    );
    dht::<f64, 3, 1>(input(), &extra, layout, &[0], R2rNorm::Inverse, engine);
    dht::<f64, 3, 1>(input(), &extra, layout, &[], R2rNorm::Inverse, engine);

    for batch in [0usize, 3, 7, 13] {
        let extra = ExtraShape::new([batch]).unwrap();
        r2r::<f64, 3, 1>(
            input(),
            &extra,
            point_to_point(),
            &AXES,
            &[KINDS[2], KINDS[7]],
            R2rNorm::None,
            engine,
        );
        dht::<Complex<f64>, 3, 1>(
            input(),
            &extra,
            point_to_point(),
            &AXES,
            R2rNorm::Inverse,
            engine,
        );
    }

    let grid_shape = [2, 3, 1, 3];
    let grid = || Pencil::new_default(topology_2d.clone(), grid_shape).unwrap();
    let grid_extra = ExtraShape::new([2]).unwrap();
    r2r::<f64, 4, 2>(
        grid(),
        &grid_extra,
        point_to_point(),
        &[-1, 1],
        &[KINDS[1], KINDS[6]],
        R2rNorm::Inverse,
        engine,
    );
    dht::<Complex<f64>, 4, 2>(
        grid(),
        &grid_extra,
        point_to_point(),
        &[-1, 1],
        R2rNorm::None,
        engine,
    );

    errors(topology, engine);
}

fn errors(topology: &Arc<MpiTopology<1>>, engine: &mut CpuEngine) {
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    let rank = topology.communicator().rank();
    let input = Pencil::new_default(topology.clone(), SHAPE).unwrap();
    let r2r = |options: &R2rnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(
            input.clone(),
            extra.clone(),
            options,
            layout,
            Ok(engine),
        )
    };
    let dht = |options: &DhtnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, f64, 3, 1>::dhtn(
            input.clone(),
            extra.clone(),
            options,
            layout,
            Ok(engine),
        )
    };
    let options = R2rnOptions::default().axes(vec![-1, 0]);
    assert!(matches!(
        r2r(&options.clone().axes(vec![-1, 2]), engine),
        Err(MpiFftError::DuplicateAxes { axis: 2 })
    ));
    assert!(matches!(
        dht(&DhtnOptions::default().axes(vec![3]), engine),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(matches!(
        r2r(&options.clone().shape(Some(vec![5, 3])), engine),
        Err(MpiFftError::Unsupported(_))
    ));
    for actual in [0, 3] {
        assert!(matches!(
            r2r(&options.clone().kinds(vec![R2rKind::DctII; actual]), engine),
            Err(MpiFftError::InvalidKinds { axes: 2, actual: got }) if got == actual
        ));
    }

    let single = Pencil::new_default(topology.clone(), [1, 2, 5]).unwrap();
    let dct1 = R2rnOptions::default()
        .axes(vec![0])
        .kinds(vec![R2rKind::DctI]);
    assert!(matches!(
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(single, extra.clone(), &dct1, layout, Ok(engine),),
        Err(MpiFftError::InvalidShape)
    ));

    if topology.communicator().size() > 1 {
        let equivalent = if rank == 0 {
            R2rnOptions::default()
                .axes(vec![-1, 0])
                .kinds(vec![R2rKind::DstI, R2rKind::DctII])
        } else {
            R2rnOptions::default()
                .axes(vec![0, 2])
                .kinds(vec![R2rKind::DctII, R2rKind::DstI])
        };
        assert!(r2r(&equivalent, engine).is_ok());
    }
}
