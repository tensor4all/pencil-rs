use super::{
    Complex, TestValue, assert_ownership, check_slice, dht_oracle, fill_slice, fill_view,
    logical_scale, tensor_oracle, value_tensor,
};
use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray, SpatialAxis};
use pencil_fft::R2rKind;
use pencil_fft::{
    DhtnOptions, DistributedLayout, MpiFftError, MpiFftPlan, MpiFftRunOptions, MpiFftRunReport,
    R2rNorm, R2rnOptions, TransposeMethod,
};
use std::{sync::Arc, time::Duration};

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

/// Resolves option axes as `R2rnOptions`/`DhtnOptions` do: negative indices
/// count from `N`, and an empty list selects every axis in order.
fn resolve<const N: usize>(axes: &[isize]) -> Vec<usize> {
    if axes.is_empty() {
        return (0..N).collect();
    }
    axes.iter()
        .map(|&axis| {
            let resolved = if axis < 0 { N as isize + axis } else { axis };
            usize::try_from(resolved).expect("axis is non-negative")
        })
        .collect()
}

/// One kind applies to every listed axis; otherwise one kind per listed axis.
fn kind_masks<const N: usize>(axes: &[isize], kinds: &[R2rKind]) -> [Option<R2rKind>; N] {
    let mut masks = [None; N];
    for (index, axis) in resolve::<N>(axes).into_iter().enumerate() {
        masks[axis] = Some(kinds[index % kinds.len()]);
    }
    masks
}

fn selected<const N: usize>(axes: &[isize]) -> [bool; N] {
    let mut mask = [false; N];
    for axis in resolve::<N>(axes) {
        mask[axis] = true;
    }
    mask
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
    axes: &[isize],
) -> bool {
    let first = resolve::<N>(axes).into_iter().min().unwrap();
    (plan.layout().permute_dims && first != 0)
        || plan
            .input_pencil()
            .decomposition()
            .map(SpatialAxis::index)
            .contains(&first)
}

fn assert_timing<const N: usize>(
    report: &MpiFftRunReport<N>,
    stages: usize,
    initial: bool,
    case: &str,
) {
    let timing = report
        .timing
        .as_ref()
        .unwrap_or_else(|| panic!("{case}: the run reported no timing"));
    assert_eq!(timing.stages.len(), stages, "{case}: active slot count");
    let mut slots = Duration::ZERO;
    for (index, slot) in timing.stages.iter().enumerate() {
        assert_eq!(
            slot.fft_calls, 1,
            "{case}: slot {index} holds one FFT phase"
        );
        assert_eq!(
            slot.transition_calls,
            u64::from(index + 1 < stages) + u64::from(index == 0 && initial),
            "{case}: slot {index} must count every transition assigned to it"
        );
        assert!(
            slot.total >= slot.fft && slot.total >= slot.transpose,
            "{case}: slot {index} total covers its parts"
        );
        assert!(
            slot.communication.pack <= slot.transpose
                && slot.communication.unpack <= slot.transpose
                && slot.communication.collective_wait <= slot.transpose,
            "{case}: slot {index} communication is part of its transition"
        );
        slots += slot.total;
    }
    assert!(
        slots <= timing.total,
        "{case}: the slots exceed the run total"
    );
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
) {
    let extra = plan.extra_shape().clone();
    let shape = *plan.input_pencil().global_shape();
    let layout = plan.layout();
    let input = &value_tensor::<T, N>(shape, extra.dimensions(), 2.0);
    let reverse_input = &value_tensor::<T, N>(shape, extra.dimensions(), -3.0);
    let zero = T::from_parts(0.0, 0.0);
    let mut src = PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
    let mut dst =
        PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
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
    let mut restored =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    fill_slice(src.as_mut_slice(), plan.input_pencil(), &extra, input);
    let snapshot = src.as_slice().to_vec();
    let forward = oracle(input, false);
    let report = plan.forward_into(&src, &mut dst, &mut ws, &run).unwrap();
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
    plan.inverse_into(&dst, &mut restored, &mut ws, &run)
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
    fill_view(&mut carrier.view_mut().unwrap(), input);
    plan.forward_in_place(&mut carrier, &mut in_place, &run)
        .unwrap();
    let actual = carrier.view().unwrap();
    assert!(actual.pencil().same_layout(plan.output_pencil()));
    check_slice(actual.as_slice(), actual.pencil(), &extra, &forward, case);
    plan.inverse_in_place(&mut carrier, &mut in_place, &run)
        .unwrap();
    let actual = carrier.view().unwrap();
    assert!(actual.pencil().same_layout(plan.input_pencil()));
    let expected: Vec<_> = input
        .iter()
        .map(|value| *value * round_trip_scale)
        .collect();
    check_slice(actual.as_slice(), actual.pencil(), &extra, &expected, case);

    // Timing: the same walk reports one FFT phase per route stage and leaves
    // the numerics alone, out of place and in place.
    let mut timed_run = MpiFftRunOptions::default();
    timed_run.timing = true;
    let mut timed_dst =
        PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
    let report = plan
        .forward_into(&src, &mut timed_dst, &mut ws, &timed_run)
        .unwrap();
    check_slice(
        timed_dst.as_slice(),
        timed_dst.pencil(),
        &extra,
        &forward,
        case,
    );
    assert_timing(&report, stages, initial, &format!("{case} forward"));
    let mut timed_restored =
        PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
    let report = plan
        .inverse_into(&timed_dst, &mut timed_restored, &mut ws, &timed_run)
        .unwrap();
    assert_timing(&report, stages, initial, &format!("{case} inverse"));
    fill_view(&mut carrier.view_mut().unwrap(), input);
    let report = plan
        .forward_in_place(&mut carrier, &mut in_place, &timed_run)
        .unwrap();
    assert_timing(
        &report,
        stages,
        initial,
        &format!("{case} forward in place"),
    );
    let actual = carrier.view().unwrap();
    check_slice(actual.as_slice(), actual.pencil(), &extra, &forward, case);
    let report = plan
        .inverse_in_place(&mut carrier, &mut in_place, &timed_run)
        .unwrap();
    assert_timing(
        &report,
        stages,
        initial,
        &format!("{case} inverse in place"),
    );
    let actual = carrier.view().unwrap();
    check_slice(actual.as_slice(), actual.pencil(), &extra, &expected, case);

    // Overlap: a point-to-point route computes the same result with each local
    // stage inside the transition that precedes it, in both directions.
    if overlaps(layout) {
        let mut overlap_run = MpiFftRunOptions::default();
        overlap_run.timing = true;
        overlap_run.overlap = true;
        let mut overlapped =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero).unwrap();
        let report = plan
            .forward_into(&src, &mut overlapped, &mut ws, &overlap_run)
            .unwrap();
        assert_eq!(
            overlapped.as_slice(),
            timed_dst.as_slice(),
            "{case}: overlap changed the forward numerics"
        );
        assert_timing(
            &report,
            stages,
            initial,
            &format!("{case} overlapped forward"),
        );
        let mut overlapped_back =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), zero).unwrap();
        let report = plan
            .inverse_into(&overlapped, &mut overlapped_back, &mut ws, &overlap_run)
            .unwrap();
        assert_eq!(
            overlapped_back.as_slice(),
            timed_restored.as_slice(),
            "{case}: overlap changed the inverse numerics"
        );
        assert_timing(
            &report,
            stages,
            initial,
            &format!("{case} overlapped inverse"),
        );
        // An overlapped in-place run is rejected before the carrier changes.
        let mut in_place_run = MpiFftRunOptions::default();
        in_place_run.overlap = true;
        fill_view(&mut carrier.view_mut().unwrap(), input);
        let before = carrier.view().unwrap().as_slice().to_vec();
        match plan.forward_in_place(&mut carrier, &mut in_place, &in_place_run) {
            Err(MpiFftError::Unsupported(reason)) => assert_eq!(
                reason, "MpiFftRunOptions::overlap with an in-place run",
                "{case}"
            ),
            other => panic!("{case}: overlap was accepted for an in-place run: {other:?}"),
        }
        assert_eq!(
            carrier.view().unwrap().as_slice(),
            before.as_slice(),
            "{case}: the rejected in-place run wrote its carrier"
        );
    }
}

fn r2r<T: TestValue, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    axes: &[isize],
    kinds: &[R2rKind],
    norm: R2rNorm,
) {
    let shape = *input.global_shape();
    let options = R2rnOptions::default()
        .axes(axes.to_vec())
        .kinds(kinds.to_vec())
        .norm(norm);
    let plan = MpiFftPlan::<T, T, N, M>::r2rn(input, extra.clone(), &options, layout).unwrap();
    let masks = kind_masks::<N>(axes, kinds);
    let normalized = norm == R2rNorm::Inverse;
    let mut factor = 1.0;
    for (axis, kind) in masks.iter().enumerate() {
        if let Some(kind) = kind {
            factor *= logical_scale(*kind, shape[axis]);
        }
    }
    let round_trip_scale = if normalized { factor.recip() } else { factor };
    exercise::<T, N, M>(
        &plan,
        |values, inverse| {
            tensor_oracle(
                values,
                shape,
                extra.dimensions(),
                masks,
                inverse,
                normalized,
            )
        },
        round_trip_scale,
        resolve::<N>(axes).len(),
        initial_transition(&plan, axes),
        &format!("unified R2R {axes:?} {kinds:?} {norm:?} {layout:?}"),
    );
}

fn dht<T: TestValue, const N: usize, const M: usize>(
    input: Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    layout: DistributedLayout,
    axes: &[isize],
    norm: R2rNorm,
) {
    let shape = *input.global_shape();
    let options = DhtnOptions::default().axes(axes.to_vec()).norm(norm);
    let plan = MpiFftPlan::<T, T, N, M>::dhtn(input, extra.clone(), &options, layout).unwrap();
    let mask = selected::<N>(axes);
    let normalized = norm == R2rNorm::Inverse;
    let factor = (0..N)
        .filter(|&axis| mask[axis])
        .map(|axis| shape[axis])
        .product::<usize>() as f64;
    let round_trip_scale = if normalized { factor.recip() } else { factor };
    exercise::<T, N, M>(
        &plan,
        |values, _| dht_oracle(values, shape, extra.dimensions(), mask, normalized),
        round_trip_scale,
        resolve::<N>(axes).len(),
        initial_transition(&plan, axes),
        &format!("unified DHT {axes:?} {norm:?} {layout:?}"),
    );
}

pub(super) fn check(topology: &Arc<MpiTopology<1>>, topology_2d: &Arc<MpiTopology<2>>) {
    let input = || Pencil::new_default(topology.clone(), SHAPE).unwrap();
    let extra = ExtraShape::new(vec![1, 2, 1, 1, 3, 1]).unwrap();
    let layout = DistributedLayout::default();

    for kind in KINDS {
        r2r::<f64, 3, 1>(input(), &extra, layout, &AXES, &[kind], R2rNorm::None);
        r2r::<f32, 3, 1>(input(), &extra, layout, &AXES, &[kind], R2rNorm::Inverse);
    }
    for kind in [KINDS[1], KINDS[6]] {
        r2r::<Complex<f64>, 3, 1>(input(), &extra, layout, &AXES, &[kind], R2rNorm::Inverse);
        r2r::<Complex<f32>, 3, 1>(input(), &extra, layout, &AXES, &[kind], R2rNorm::None);
    }

    for layout in layouts() {
        r2r::<Complex<f64>, 3, 1>(
            input(),
            &extra,
            layout,
            &AXES,
            &[KINDS[4], KINDS[1]],
            R2rNorm::Inverse,
        );
        for norm in [R2rNorm::None, R2rNorm::Inverse] {
            dht::<Complex<f32>, 3, 1>(input(), &extra, layout, &AXES, norm);
        }
    }

    r2r::<Complex<f32>, 3, 1>(input(), &extra, layout, &[0], &[KINDS[3]], R2rNorm::Inverse);
    r2r::<Complex<f64>, 3, 1>(input(), &extra, layout, &[-1], &[KINDS[5]], R2rNorm::None);
    dht::<f64, 3, 1>(input(), &extra, layout, &[0], R2rNorm::Inverse);
    dht::<f64, 3, 1>(input(), &extra, layout, &[], R2rNorm::Inverse);

    for batch in [0usize, 3, 7, 13] {
        let extra = ExtraShape::new([batch]).unwrap();
        r2r::<f64, 3, 1>(
            input(),
            &extra,
            point_to_point(),
            &AXES,
            &[KINDS[2], KINDS[7]],
            R2rNorm::None,
        );
        dht::<Complex<f64>, 3, 1>(input(), &extra, point_to_point(), &AXES, R2rNorm::Inverse);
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
    );
    dht::<Complex<f64>, 4, 2>(
        grid(),
        &grid_extra,
        point_to_point(),
        &[-1, 1],
        R2rNorm::None,
    );

    errors(topology);
}

fn errors(topology: &Arc<MpiTopology<1>>) {
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    let rank = topology.communicator().rank();
    let input = Pencil::new_default(topology.clone(), SHAPE).unwrap();
    let r2r = |options: &R2rnOptions| {
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(input.clone(), extra.clone(), options, layout)
    };
    let dht = |options: &DhtnOptions| {
        MpiFftPlan::<f64, f64, 3, 1>::dhtn(input.clone(), extra.clone(), options, layout)
    };
    let options = R2rnOptions::default().axes(vec![-1, 0]);
    assert!(matches!(
        r2r(&options.clone().axes(vec![-1, 2])),
        Err(MpiFftError::DuplicateAxes { axis: 2 })
    ));
    assert!(matches!(
        dht(&DhtnOptions::default().axes(vec![3])),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(matches!(
        r2r(&options.clone().shape(Some(vec![5, 3]))),
        Err(MpiFftError::Unsupported(_))
    ));
    for actual in [0, 3] {
        assert!(matches!(
            r2r(&options.clone().kinds(vec![R2rKind::DctII; actual])),
            Err(MpiFftError::InvalidKinds { axes: 2, actual: got }) if got == actual
        ));
    }

    let single = Pencil::new_default(topology.clone(), [1, 2, 5]).unwrap();
    let dct1 = R2rnOptions::default()
        .axes(vec![0])
        .kinds(vec![R2rKind::DctI]);
    assert!(matches!(
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(single, extra.clone(), &dct1, layout),
        Err(MpiFftError::InvalidShape)
    ));

    if topology.communicator().size() > 1 {
        let mismatch = |result| {
            assert!(matches!(
                result,
                Err(MpiFftError::Fft(
                    super::FftError::CollectiveDescriptorMismatch
                ))
            ))
        };
        let norm = if rank == 0 {
            R2rNorm::None
        } else {
            R2rNorm::Inverse
        };
        let unequal_kind = if rank == 0 {
            R2rKind::DctII
        } else {
            R2rKind::DstI
        };
        mismatch(r2r(&options.clone().norm(norm)));
        mismatch(r2r(&options.kinds(vec![unequal_kind])));
        mismatch(if rank == 0 {
            r2r(&R2rnOptions::default())
        } else {
            dht(&DhtnOptions::default())
        });

        let equivalent = if rank == 0 {
            R2rnOptions::default()
                .axes(vec![-1, 0])
                .kinds(vec![R2rKind::DstI, R2rKind::DctII])
        } else {
            R2rnOptions::default()
                .axes(vec![0, 2])
                .kinds(vec![R2rKind::DctII, R2rKind::DstI])
        };
        assert!(r2r(&equivalent).is_ok());
    }
}
