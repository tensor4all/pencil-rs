use super::*;
use mpi::topology::{CartesianCommunicator, Communicator};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};

use crate::distributed::{CollectionError, FftError, MPI_TEST_LOCK, TransposeMethod};
use crate::{Complex, DistributedLayout, FftNorm, FftnOptions};

fn check_all(comm: &CartesianCommunicator, check: bool, message: &str) {
    use mpi::collective::{CommunicatorCollectives, SystemOperation};
    let mut passed = 0_i32;
    comm.all_reduce_into(&i32::from(check), &mut passed, SystemOperation::min());
    assert_eq!(passed, 1, "{message}; rank {}: {check}", comm.rank());
}

fn direct_dft_2d(
    nx: usize,
    ny: usize,
    inverse: bool,
    f: impl Fn(usize, usize) -> Complex<f64>,
) -> Vec<Vec<Complex<f64>>> {
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse {
        1.0 / ((nx * ny) as f64)
    } else {
        1.0
    };
    let mut out = vec![vec![Complex::new(0.0, 0.0); ny]; nx];
    for (kx, row) in out.iter_mut().enumerate() {
        for (ky, slot) in row.iter_mut().enumerate() {
            let mut sum = Complex::new(0.0, 0.0);
            for ix in 0..nx {
                for iy in 0..ny {
                    let angle = sign
                        * 2.0
                        * std::f64::consts::PI
                        * ((kx * ix) as f64 / nx as f64 + (ky * iy) as f64 / ny as f64);
                    let w = Complex::new(angle.cos(), angle.sin());
                    sum += f(ix, iy) * w;
                }
            }
            *slot = sum * scale;
        }
    }
    out
}

fn fill_2d_complex<const M: usize>(
    pencil: &Arc<Pencil<2, M>>,
    f: impl Fn(usize, usize) -> Complex<f64>,
) -> PencilArray<Complex<f64>, 2, M> {
    let mut arr = PencilArray::from_elem(
        Arc::clone(pencil),
        ExtraShape::scalar(),
        Complex::new(0.0, 0.0),
    )
    .unwrap();
    let perm = pencil.permutation();
    let ranges = pencil.local_ranges();
    let shape = pencil.local_shape_memory();
    let slice = arr.as_mut_slice();
    let mut idx = 0;
    for m1 in 0..shape[1] {
        for m0 in 0..shape[0] {
            let [lx, ly] = perm.unpermute([m0, m1]);
            slice[idx] = f(ranges[0].start + lx, ranges[1].start + ly);
            idx += 1;
        }
    }
    arr
}

fn matches_2d_complex<const M: usize>(
    arr: &PencilArray<Complex<f64>, 2, M>,
    expected: &[Vec<Complex<f64>>],
    tol: f64,
) -> bool {
    let pencil = arr.pencil();
    let perm = pencil.permutation();
    let ranges = pencil.local_ranges();
    let shape = pencil.local_shape_memory();
    let slice = arr.as_slice();
    let mut idx = 0;
    for m1 in 0..shape[1] {
        for m0 in 0..shape[0] {
            let [lx, ly] = perm.unpermute([m0, m1]);
            if (slice[idx] - expected[ranges[0].start + lx][ranges[1].start + ly]).norm() >= tol {
                return false;
            }
            idx += 1;
        }
    }
    true
}

/// Covers `MpiFftPlan::execute_into`, `execute_out_of_place`, `MpiFftPlan::execute_in_place`,
/// `MpiFftPlan::run_in_place` (`RouteWalk.{route,walk,Job.{halt,publish,invoke}}`,
/// `SingleRun.{physicalCarrier,runner}`, `Values.withValues`).
#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn route_walk_same_type_and_in_place_schedules() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let mpi = mpi::initialize().unwrap();
    let world = mpi.world();
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
    let comm = topology.communicator();
    let rank = comm.rank();

    let nx = 4;
    let ny = ranks.max(2) * 2;
    let input_fn = |ix: usize, iy: usize| {
        Complex::new(
            (ix as f64 + 1.0) * 0.5 + (iy as f64) * 0.25,
            -(ix as f64) * 0.125,
        )
    };
    let expected_fwd = direct_dft_2d(nx, ny, false, input_fn);

    let pencil = Pencil::new_default(Arc::clone(&topology), [nx, ny]).unwrap();
    let mut engine = CpuEngine::serial();
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    };

    // 1. Two-stage C2C forward/inverse out-of-place matching exact 2D DFT (Values.withValues).
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Arc::clone(&pencil),
        ExtraShape::scalar(),
        &FftnOptions::default().norm(FftNorm::Backward),
        layout,
        Ok(&mut engine),
    )
    .unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let src = fill_2d_complex(plan.input_pencil(), input_fn);
    let sentinel = Complex::new(-99.0, 17.0);
    let mut spec = PencilArray::from_elem(
        Arc::clone(plan.output_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();
    let mut back = PencilArray::from_elem(
        Arc::clone(plan.input_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();
    let opts = MpiFftRunOptions::default();

    plan.forward_into(&src, &mut spec, &mut ws, &opts, &mut engine)
        .unwrap();
    check_all(
        comm,
        matches_2d_complex(&spec, &expected_fwd, 1e-10),
        "2D forward_into matches direct DFT",
    );
    plan.inverse_into(&spec, &mut back, &mut ws, &opts, &mut engine)
        .unwrap();
    let roundtrip_ok = src
        .as_slice()
        .iter()
        .zip(back.as_slice())
        .all(|(a, b)| (*a - *b).norm() < 1e-10);
    check_all(comm, roundtrip_ok, "2D inverse_into round-trips input");

    // 2. Single-stage direct-dst (has_init=false) and single-stage transitioned (has_init=true) schedules.
    let direct_plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Arc::clone(&pencil),
        ExtraShape::scalar(),
        &FftnOptions::default().axes(vec![0]),
        layout,
        Ok(&mut engine),
    )
    .unwrap();
    let mut direct_ws = direct_plan.allocate_workspace().unwrap();
    let mut direct_dst = PencilArray::from_elem(
        Arc::clone(direct_plan.output_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();
    let mut direct_back = PencilArray::from_elem(
        Arc::clone(direct_plan.input_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();
    direct_plan
        .forward_into(&src, &mut direct_dst, &mut direct_ws, &opts, &mut engine)
        .unwrap();
    direct_plan
        .inverse_into(
            &direct_dst,
            &mut direct_back,
            &mut direct_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    check_all(
        comm,
        src.as_slice()
            .iter()
            .zip(direct_back.as_slice())
            .all(|(a, b)| (*a - *b).norm() < 1e-10),
        "single-stage direct-dst round-trip",
    );

    let init_plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Arc::clone(&pencil),
        ExtraShape::scalar(),
        &FftnOptions::default().axes(vec![1]),
        layout,
        Ok(&mut engine),
    )
    .unwrap();
    let mut init_ws = init_plan.allocate_workspace().unwrap();
    let mut init_dst = PencilArray::from_elem(
        Arc::clone(init_plan.output_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();
    let mut init_back = PencilArray::from_elem(
        Arc::clone(init_plan.input_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();
    init_plan
        .forward_into(&src, &mut init_dst, &mut init_ws, &opts, &mut engine)
        .unwrap();
    init_plan
        .inverse_into(&init_dst, &mut init_back, &mut init_ws, &opts, &mut engine)
        .unwrap();
    check_all(
        comm,
        src.as_slice()
            .iter()
            .zip(init_back.as_slice())
            .all(|(a, b)| (*a - *b).norm() < 1e-10),
        "single-stage initial-transition copy_out round-trip",
    );

    // 3. Deferred local stage error in execute_out_of_place reaches closing agreement cleanly.
    if rank == 0 {
        inject_stage_failure();
    }
    let stage_err = plan.forward_into(&src, &mut spec, &mut ws, &opts, &mut engine);
    let stage_err_ok = if rank == 0 {
        matches!(stage_err, Err(MpiFftError::Fft(_)))
            && !matches!(
                stage_err,
                Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
            )
    } else {
        matches!(
            stage_err,
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
        )
    };
    check_all(
        comm,
        stage_err_ok,
        "deferred local stage error reported locally on rank 0 and peer error on peers",
    );
    // Workspace remains usable after a stage error (no poison on normal stage Err).
    plan.forward_into(&src, &mut spec, &mut ws, &opts, &mut engine)
        .unwrap();
    check_all(
        comm,
        matches_2d_complex(&spec, &expected_fwd, 1e-10),
        "workspace stays healthy after normal stage failure",
    );

    // 4. In-place carrier lifecycle (`execute_in_place`, `run_in_place`, `physicalCarrier`, `runner`).
    let mut ip_ws = plan.allocate_in_place_workspace().unwrap();
    let mut carrier = plan.allocate_in_place().unwrap();
    carrier
        .view_mut()
        .unwrap()
        .as_mut_slice()
        .copy_from_slice(src.as_slice());

    // Preflight rejection (inverse on Input state) preserves Input state & data.
    let wrong_dir = plan.inverse_in_place(&mut carrier, &mut ip_ws, &opts, &mut engine);
    check_all(
        comm,
        matches!(wrong_dir, Err(MpiFftError::InvalidCarrierState))
            && carrier.state == CarrierState::Input
            && carrier.view().unwrap().as_slice() == src.as_slice(),
        "in-place preflight rejection preserves carrier state and data",
    );

    // Forward commits Output state matching out-of-place forward_into.
    plan.forward_in_place(&mut carrier, &mut ip_ws, &opts, &mut engine)
        .unwrap();
    check_all(
        comm,
        carrier.state == CarrierState::Output
            && carrier
                .view()
                .unwrap()
                .as_slice()
                .iter()
                .zip(spec.as_slice())
                .all(|(a, b)| (*a - *b).norm() < 1e-10),
        "forward_in_place commits Output matching out-of-place DFT",
    );

    // Inverse commits Input state recovering original source.
    plan.inverse_in_place(&mut carrier, &mut ip_ws, &opts, &mut engine)
        .unwrap();
    check_all(
        comm,
        carrier.state == CarrierState::Input
            && carrier
                .view()
                .unwrap()
                .as_slice()
                .iter()
                .zip(src.as_slice())
                .all(|(a, b)| (*a - *b).norm() < 1e-10),
        "inverse_in_place commits Input recovering source",
    );

    // Mid-run stage failure poisons carrier on EVERY rank (`Job.publish` / `physicalCarrier`).
    if rank == 0 {
        inject_stage_failure();
    }
    let ip_fail = plan.forward_in_place(&mut carrier, &mut ip_ws, &opts, &mut engine);
    let ip_fail_ok = if rank == 0 {
        matches!(ip_fail, Err(MpiFftError::Fft(_)))
    } else {
        matches!(
            ip_fail,
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
        )
    };
    check_all(
        comm,
        ip_fail_ok && carrier.state == CarrierState::Poisoned && carrier.view().is_err(),
        "failed in-place run poisons carrier on all ranks",
    );

    // Poisoned carrier is rejected by subsequent preflight on all ranks.
    let retry_poison = plan.forward_in_place(&mut carrier, &mut ip_ws, &opts, &mut engine);
    check_all(
        comm,
        matches!(retry_poison, Err(MpiFftError::InvalidCarrierState))
            && carrier.state == CarrierState::Poisoned,
        "poisoned carrier rejected by preflight",
    );

    drop((
        carrier,
        ip_ws,
        init_back,
        init_dst,
        init_ws,
        init_plan,
        direct_back,
        direct_dst,
        direct_ws,
        direct_plan,
        back,
        spec,
        src,
        ws,
        plan,
        pencil,
        topology,
    ));
}

/// Covers `real::execute_real` (`RouteWalk.route`): staged R2C/C2R (including the 1-stage
/// uneven empty-boundary `[1, 4]` staged C2R schedule `[check, stage true false, transition true]`),
/// unstaged single-stage direct-`dst` C2R (`[check, stage false true]`), `irfftn`, and C2R
/// boundary agreement preserving `dst` untouched on transverse stage failure.
#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn route_walk_real_r2c_c2r_and_staged_schedules() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let mpi = mpi::initialize().unwrap();
    let world = mpi.world();
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
    let comm = topology.communicator();
    let rank = comm.rank();
    let mut engine = CpuEngine::serial();
    let opts = MpiFftRunOptions::default();

    // 1. 1-stage staged C2R with empty spectrum on 3/4 ranks when ranks == 4 (`[1, 4]`, axes=[1]).
    let uneven_pencil = Pencil::<2, 1>::new_default(Arc::clone(&topology), [1, 4]).unwrap();
    let uneven_plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Arc::clone(&uneven_pencil),
        ExtraShape::scalar(),
        &FftnOptions::default().axes(vec![1]),
        DistributedLayout::default(),
        Ok(&mut engine),
    )
    .unwrap();
    let mut uneven_ws = uneven_plan.allocate_workspace().unwrap();
    check_all(
        comm,
        uneven_ws.staging.is_some(),
        "uneven [1, 4] axes=[1] uses staged real route",
    );
    let uneven_src =
        PencilArray::from_elem(Arc::clone(&uneven_pencil), ExtraShape::scalar(), 2.5_f64).unwrap();
    let mut uneven_spec = PencilArray::from_elem(
        Arc::clone(uneven_plan.output_pencil()),
        ExtraShape::scalar(),
        Complex::new(0.0, 0.0),
    )
    .unwrap();
    let mut uneven_dst =
        PencilArray::from_elem(Arc::clone(&uneven_pencil), ExtraShape::scalar(), -77.0_f64)
            .unwrap();
    uneven_plan
        .forward_into(
            &uneven_src,
            &mut uneven_spec,
            &mut uneven_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    uneven_plan
        .inverse_into(
            &uneven_spec,
            &mut uneven_dst,
            &mut uneven_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    check_all(
        comm,
        uneven_dst
            .as_slice()
            .iter()
            .all(|&v| (v - 2.5).abs() < 1e-12),
        "1-stage staged C2R round-trips even with empty spectral ranks",
    );

    // 2. Unstaged single-stage direct-dst R2C/C2R (`[4, ranks * 2]`, axes=[0]).
    let direct_pencil =
        Pencil::<2, 1>::new_default(Arc::clone(&topology), [4, ranks.max(2) * 2]).unwrap();
    let direct_plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Arc::clone(&direct_pencil),
        ExtraShape::scalar(),
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(&mut engine),
    )
    .unwrap();
    let mut direct_ws = direct_plan.allocate_workspace().unwrap();
    check_all(
        comm,
        direct_ws.staging.is_none(),
        "axes=[0] rfftn uses unstaged direct-dst route",
    );
    let mut direct_src =
        PencilArray::from_elem(Arc::clone(&direct_pencil), ExtraShape::scalar(), 0.0_f64).unwrap();
    for (i, slot) in direct_src.as_mut_slice().iter_mut().enumerate() {
        *slot = (i as f64 + 1.0) * 0.75 + (rank as f64) * 0.1;
    }
    let mut direct_spec = PencilArray::from_elem(
        Arc::clone(direct_plan.output_pencil()),
        ExtraShape::scalar(),
        Complex::new(0.0, 0.0),
    )
    .unwrap();
    let mut direct_dst =
        PencilArray::from_elem(Arc::clone(&direct_pencil), ExtraShape::scalar(), -55.0_f64)
            .unwrap();
    direct_plan
        .forward_into(
            &direct_src,
            &mut direct_spec,
            &mut direct_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    direct_plan
        .inverse_into(
            &direct_spec,
            &mut direct_dst,
            &mut direct_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    check_all(
        comm,
        direct_src
            .as_slice()
            .iter()
            .zip(direct_dst.as_slice())
            .all(|(a, b)| (*a - *b).abs() < 1e-11),
        "unstaged direct-dst C2R round-trips",
    );

    // 3. 2-stage rfftn forward + inverse, plus C2R boundary agreement preserving dst on transverse error.
    let full_plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Arc::clone(&direct_pencil),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: true,
        },
        Ok(&mut engine),
    )
    .unwrap();
    let mut full_ws = full_plan.allocate_workspace().unwrap();
    let mut full_spec = PencilArray::from_elem(
        Arc::clone(full_plan.output_pencil()),
        ExtraShape::scalar(),
        Complex::new(0.0, 0.0),
    )
    .unwrap();
    let sentinel = -123.25_f64;
    let mut full_dst =
        PencilArray::from_elem(Arc::clone(&direct_pencil), ExtraShape::scalar(), sentinel).unwrap();
    full_plan
        .forward_into(
            &direct_src,
            &mut full_spec,
            &mut full_ws,
            &opts,
            &mut engine,
        )
        .unwrap();

    // Inject transverse stage failure on rank 0 during 2-stage C2R inverse: boundary gate stops
    // BEFORE the C2R boundary stage writes `dst`, preserving sentinel on EVERY rank!
    if rank == 0 {
        inject_stage_failure();
    }
    let c2r_fail =
        full_plan.inverse_into(&full_spec, &mut full_dst, &mut full_ws, &opts, &mut engine);
    let c2r_fail_ok = if rank == 0 {
        matches!(c2r_fail, Err(MpiFftError::Fft(_)))
    } else {
        matches!(
            c2r_fail,
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
        )
    };
    check_all(
        comm,
        c2r_fail_ok && full_dst.as_slice().iter().all(|&v| v == sentinel),
        "C2R boundary agreement preserves dst sentinel when transverse stage fails",
    );

    // Subsequent clean C2R inverse succeeds and recovers direct_src.
    full_plan
        .inverse_into(&full_spec, &mut full_dst, &mut full_ws, &opts, &mut engine)
        .unwrap();
    check_all(
        comm,
        direct_src
            .as_slice()
            .iter()
            .zip(full_dst.as_slice())
            .all(|(a, b)| (*a - *b).abs() < 1e-11),
        "2-stage rfftn inverse recovers input",
    );

    // 4. `irfftn` forward (C2R) and inverse (R2C).
    let irfft_plan = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
        Arc::clone(full_plan.output_pencil()),
        ExtraShape::scalar(),
        &FftnOptions::default().shape(Some(vec![4, ranks.max(2) * 2])),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: true,
        },
        Ok(&mut engine),
    )
    .unwrap();
    let mut irfft_ws = irfft_plan.allocate_workspace().unwrap();
    let mut irfft_real = PencilArray::from_elem(
        Arc::clone(irfft_plan.output_pencil()),
        ExtraShape::scalar(),
        0.0_f64,
    )
    .unwrap();
    let mut irfft_spec = PencilArray::from_elem(
        Arc::clone(irfft_plan.input_pencil()),
        ExtraShape::scalar(),
        Complex::new(0.0, 0.0),
    )
    .unwrap();
    irfft_plan
        .forward_into(
            &full_spec,
            &mut irfft_real,
            &mut irfft_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    irfft_plan
        .inverse_into(
            &irfft_real,
            &mut irfft_spec,
            &mut irfft_ws,
            &opts,
            &mut engine,
        )
        .unwrap();
    check_all(
        comm,
        full_spec
            .as_slice()
            .iter()
            .zip(irfft_spec.as_slice())
            .all(|(a, b)| (*a - *b).norm() < 1e-10),
        "irfftn forward+inverse round-trips Hermitian spectrum",
    );

    drop((
        irfft_spec,
        irfft_real,
        irfft_ws,
        irfft_plan,
        full_dst,
        full_spec,
        full_ws,
        full_plan,
        direct_dst,
        direct_spec,
        direct_src,
        direct_ws,
        direct_plan,
        direct_pencil,
        uneven_dst,
        uneven_spec,
        uneven_src,
        uneven_ws,
        uneven_plan,
        uneven_pencil,
        topology,
    ));
}

/// Covers `StageOutcome::stage` (`RunOptions.lap`), `execute_out_of_place`
/// (`RunOptions.{timedWalk,timedInvoke}`), and `run_transition_and_stage`
/// (`RouteWalk.Ws.poison`, `trusted:unwind`: overlap callback panic poisons the workspace
/// intermediate on all ranks so subsequent runs on that workspace reject without writing `dst`).
#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn run_options_timing_and_overlap_poison() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let mpi = mpi::initialize().unwrap();
    let world = mpi.world();
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
    let comm = topology.communicator();
    let rank = comm.rank();

    let pencil = Pencil::new_default(Arc::clone(&topology), [4, ranks.max(2) * 2]).unwrap();
    let mut engine = CpuEngine::serial();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Arc::clone(&pencil),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: true,
        },
        Ok(&mut engine),
    )
    .unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let src = PencilArray::from_elem(
        Arc::clone(plan.input_pencil()),
        ExtraShape::scalar(),
        Complex::new(1.5, -0.5),
    )
    .unwrap();
    let sentinel = Complex::new(33.0, -44.0);
    let mut dst = PencilArray::from_elem(
        Arc::clone(plan.output_pencil()),
        ExtraShape::scalar(),
        sentinel,
    )
    .unwrap();

    // 1. Untimed returns `None`.
    let untimed = plan
        .forward_into(
            &src,
            &mut dst,
            &mut ws,
            &MpiFftRunOptions::default(),
            &mut engine,
        )
        .unwrap();
    check_all(
        comm,
        untimed.timing.is_none(),
        "untimed run returns timing=None",
    );
    let expected = dst.as_slice().to_vec();

    // 2. Timed (both non-overlapped and overlapped) returns exact stage counts & totals.
    for overlap in [false, true] {
        let opts = MpiFftRunOptions {
            timing: true,
            overlap,
        };
        let report = plan
            .forward_into(&src, &mut dst, &mut ws, &opts, &mut engine)
            .unwrap();
        let timing = report.timing.as_ref();
        let timing_ok = timing.is_some_and(|t| {
            t.stages.len() == plan.core.stages.len()
                && t.stages.iter().all(|s| {
                    s.fft_calls == 1 && s.total == s.fft + s.transpose && s.total <= t.total
                })
                && t.stages.iter().map(|s| s.transition_calls).sum::<u64>() >= 1
        });
        check_all(
            comm,
            timing_ok && dst.as_slice() == expected.as_slice(),
            "timed run satisfies TimingContract and matches untimed result",
        );
    }

    // 3. Mixed `timing` flag across ranks rejects at entry and preserves destination.
    if ranks > 1 {
        let mut guard_dst = PencilArray::from_elem(
            Arc::clone(plan.output_pencil()),
            ExtraShape::scalar(),
            sentinel,
        )
        .unwrap();
        let mixed = MpiFftRunOptions {
            timing: rank == 0,
            overlap: false,
        };
        let res = plan.forward_into(&src, &mut guard_dst, &mut ws, &mixed, &mut engine);
        check_all(
            comm,
            matches!(
                res,
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
            ) && guard_dst.as_slice().iter().all(|&v| v == sentinel),
            "mixed timing option rejected at entry with dst preserved",
        );
    }

    // 4. Failed timed run returns Err (no timing report).
    if rank == 0 {
        inject_stage_failure();
    }
    let failed_timed = plan.forward_into(
        &src,
        &mut dst,
        &mut ws,
        &MpiFftRunOptions {
            timing: true,
            overlap: false,
        },
        &mut engine,
    );
    check_all(comm, failed_timed.is_err(), "failed timed run returns Err");

    // 5. `RouteWalk.Ws.poison` (`trusted:unwind`): overlap callback panic poisons `ws.intermediate`
    //    on all ranks, causing subsequent reuse of `ws` to fail preflight while preserving `dst`.
    if ranks > 1 {
        let mut poison_ws = plan.allocate_workspace().unwrap();
        let mut panic_dst = PencilArray::from_elem(
            Arc::clone(plan.output_pencil()),
            ExtraShape::scalar(),
            sentinel,
        )
        .unwrap();
        let overlap_opts = MpiFftRunOptions {
            timing: false,
            overlap: true,
        };
        if rank == 0 {
            inject_overlap_panic();
        }
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            plan.forward_into(
                &src,
                &mut panic_dst,
                &mut poison_ws,
                &overlap_opts,
                &mut engine,
            )
        }));
        let panic_ok = matches!(
            (rank, caught),
            (0, Err(_)) | (_, Ok(Err(MpiFftError::PeerPanicked)))
        );
        check_all(
            comm,
            panic_ok,
            "overlap callback panic unwinds on rank 0 and returns PeerPanicked on peers",
        );
        // Workspace intermediate is now poisoned on EVERY rank.
        let ws_poisoned = poison_ws
            .intermediate
            .as_ref()
            .is_some_and(|m| m.active_pencil().is_err());
        check_all(
            comm,
            ws_poisoned,
            "overlap callback panic leaves ws.intermediate poisoned on all ranks",
        );

        let mut after_dst = PencilArray::from_elem(
            Arc::clone(plan.output_pencil()),
            ExtraShape::scalar(),
            sentinel,
        )
        .unwrap();
        let reuse = plan.forward_into(
            &src,
            &mut after_dst,
            &mut poison_ws,
            &MpiFftRunOptions::default(),
            &mut engine,
        );
        check_all(
            comm,
            reuse.is_err() && after_dst.as_slice().iter().all(|&v| v == sentinel),
            "reusing poisoned workspace rejects on all ranks and preserves dst",
        );

        // Fresh workspace still works cleanly after the overlap panic.
        let mut fresh_ws = plan.allocate_workspace().unwrap();
        plan.forward_into(
            &src,
            &mut after_dst,
            &mut fresh_ws,
            &MpiFftRunOptions::default(),
            &mut engine,
        )
        .unwrap();
        check_all(
            comm,
            after_dst.as_slice() == expected.as_slice(),
            "fresh workspace computes exact expected output after overlap panic",
        );
    }

    drop((dst, src, ws, plan, pencil, topology));
}

/// Covers `collections::member_result` (`Collection.memberResult`) and
/// `collections::run_members` (`Collection.system`, `Values.setupWithValues`).
#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn collection_member_result_and_values_composition() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let mpi = mpi::initialize().unwrap();
    let world = mpi.world();
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
    let comm = topology.communicator();
    let rank = comm.rank();

    let nx = 4;
    let ny = ranks.max(2) * 2;
    let pencil = Pencil::new_default(Arc::clone(&topology), [nx, ny]).unwrap();
    let mut engine = CpuEngine::serial();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Arc::clone(&pencil),
        ExtraShape::scalar(),
        &FftnOptions::default().norm(FftNorm::Backward),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: true,
        },
        Ok(&mut engine),
    )
    .unwrap();
    let mut ws = plan.allocate_workspace().unwrap();

    // 1. Successful 3-member timed collection matches direct 2D DFT per member (`Values.setupWithValues`).
    let members: usize = 3;
    let expected: Vec<_> = (0..members)
        .map(|k| {
            direct_dft_2d(nx, ny, false, |ix, iy| {
                Complex::new((k as f64 + 1.0) * (ix as f64 + 0.5), (iy as f64) * 0.25)
            })
        })
        .collect();
    let sources: Vec<_> = (0..members)
        .map(|k| {
            fill_2d_complex(plan.input_pencil(), |ix, iy| {
                Complex::new((k as f64 + 1.0) * (ix as f64 + 0.5), (iy as f64) * 0.25)
            })
        })
        .collect();
    let sentinel = Complex::new(-11.0, 22.0);
    let mut dsts: Vec<_> = (0..members)
        .map(|_| {
            PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                ExtraShape::scalar(),
                sentinel,
            )
            .unwrap()
        })
        .collect();
    let timed_opts = MpiFftRunOptions {
        timing: true,
        overlap: false,
    };
    let report = plan
        .forward_many_into(&sources, &mut dsts, &mut ws, &timed_opts, &mut engine)
        .unwrap();
    let all_values_ok = dsts
        .iter()
        .zip(&expected)
        .all(|(dst, exp)| matches_2d_complex(dst, exp, 1e-10));
    let timing_calls_ok = report.timing.as_ref().is_some_and(|t| {
        t.stages.len() == plan.core.stages.len()
            && t.stages.iter().all(|s| s.fft_calls == members as u64)
    });
    check_all(
        comm,
        all_values_ok && timing_calls_ok,
        "collection forward_many_into computes exact DFT per member and sums timing calls",
    );

    // 2. Asymmetric preflight rejection on member 1 (`member_result(..., true)` -> Member / PeerPreflight).
    let mut guard_dsts: Vec<_> = (0..members)
        .map(|_| {
            PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                ExtraShape::scalar(),
                sentinel,
            )
            .unwrap()
        })
        .collect();
    if rank == 0 {
        guard_dsts[1] = PencilArray::from_elem(
            Arc::clone(plan.output_pencil()),
            ExtraShape::new(vec![2]).unwrap(),
            sentinel,
        )
        .unwrap();
    }
    let pre_err = plan.forward_many_into(
        &sources,
        &mut guard_dsts,
        &mut ws,
        &MpiFftRunOptions::default(),
        &mut engine,
    );
    let pre_ok = if rank == 0 {
        matches!(
            pre_err,
            Err(CollectionError::Member {
                index: 1,
                error: MpiFftError::Fft(FftError::ExtraShapeMismatch),
            })
        )
    } else {
        matches!(pre_err, Err(CollectionError::PeerPreflight { index: 1 }))
    };
    let sentinels_preserved = guard_dsts
        .iter()
        .all(|d| d.as_slice().iter().all(|&v| v == sentinel));
    check_all(
        comm,
        pre_ok && sentinels_preserved,
        "asymmetric member 1 preflight reports Member/PeerPreflight and preserves all destinations",
    );

    // 3. Asymmetric execution failure in `collections::run_members` (`member_result(..., false)` -> Member / PeerExecution).
    let mut visited = Vec::<usize>::new();
    let exec_err = super::collections::run_members(
        &plan.core,
        0x11a2_u64,
        RunDirection::Forward,
        false,
        members,
        members,
        MpiFftRunOptions::default(),
        &mut engine,
        &mut visited,
        |_, _| Ok(()),
        |idx, log, _| {
            log.push(idx);
            if idx == 1 && rank == 0 {
                Err(MpiFftError::Fft(FftError::PreparationFailed))
            } else {
                Ok(MpiFftRunReport { timing: None })
            }
        },
    );
    let exec_ok = if rank == 0 {
        matches!(
            exec_err,
            Err(CollectionError::Member {
                index: 1,
                error: MpiFftError::Fft(FftError::PreparationFailed),
            })
        )
    } else {
        matches!(exec_err, Err(CollectionError::PeerExecution { index: 1 }))
    };
    check_all(
        comm,
        exec_ok && visited == [0, 1],
        "asymmetric member 1 execution reports Member/PeerExecution and stops before member 2",
    );

    // 4. In-place collection mid-run failure commits member 0, poisons member 1, leaves member 2 untouched.
    let mut ip_ws = plan.allocate_in_place_workspace().unwrap();
    let mut carriers: Vec<_> = sources
        .iter()
        .map(|s| {
            let mut c = plan.allocate_in_place().unwrap();
            c.view_mut()
                .unwrap()
                .as_mut_slice()
                .copy_from_slice(s.as_slice());
            c
        })
        .collect();
    let member2_before = carriers[2].view().unwrap().as_slice().to_vec();
    if rank == 0 {
        super::collections::inject_member_failure(1);
    }
    let ip_coll_err = plan.forward_many_in_place(
        &mut carriers,
        &mut ip_ws,
        &MpiFftRunOptions::default(),
        &mut engine,
    );
    let ip_coll_ok = matches!(ip_coll_err, Err(CollectionError::Member { index: 1, .. }));
    let states_ok = carriers[0].state == CarrierState::Output
        && carriers[0]
            .view()
            .unwrap()
            .as_slice()
            .iter()
            .zip(dsts[0].as_slice())
            .all(|(a, b)| (*a - *b).norm() < 1e-10)
        && carriers[1].state == CarrierState::Poisoned
        && carriers[2].state == CarrierState::Input
        && carriers[2].view().unwrap().as_slice() == member2_before.as_slice();
    check_all(
        comm,
        ip_coll_ok && states_ok,
        "in-place collection commits member 0, poisons member 1, leaves member 2 untouched",
    );

    // 5. Mixed collection vs single call across ranks rejected at entry.
    if ranks > 1 {
        let mut mixed_dsts: Vec<_> = (0..members)
            .map(|_| {
                PencilArray::from_elem(
                    Arc::clone(plan.output_pencil()),
                    ExtraShape::scalar(),
                    sentinel,
                )
                .unwrap()
            })
            .collect();
        let mixed_ok = if rank == 0 {
            matches!(
                plan.forward_many_into(
                    &sources,
                    &mut mixed_dsts,
                    &mut ws,
                    &MpiFftRunOptions::default(),
                    &mut engine
                ),
                Err(CollectionError::HeaderMismatch)
            )
        } else {
            matches!(
                plan.forward_into(
                    &sources[0],
                    &mut mixed_dsts[0],
                    &mut ws,
                    &MpiFftRunOptions::default(),
                    &mut engine
                ),
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
            )
        };
        check_all(
            comm,
            mixed_ok
                && mixed_dsts
                    .iter()
                    .all(|d| d.as_slice().iter().all(|&v| v == sentinel)),
            "mixed collection and standalone calls reject cleanly preserving destinations",
        );
    }

    drop((
        carriers, ip_ws, guard_dsts, dsts, sources, ws, plan, pencil, topology,
    ));
}
