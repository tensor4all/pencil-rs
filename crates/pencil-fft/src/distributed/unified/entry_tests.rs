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

#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn built_plan_run_entry_preserves_destination_on_rejection() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let mpi = mpi::initialize().unwrap();
    let world = mpi.world();
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
    let comm = topology.communicator();
    let root = comm.rank() == 0;
    // 111 extra dimensions put the 129-word descriptor one word beyond two full chunks.
    let extra = ExtraShape::new(vec![1; 111]).unwrap();
    let pencil = Pencil::new_default(Arc::clone(&topology), [ranks * 4, 3]).unwrap();
    let mut engine = CpuEngine::serial();
    let plan_of = |norm, engine: &mut CpuEngine| {
        MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Arc::clone(&pencil),
            extra.clone(),
            &FftnOptions::default().norm(norm),
            DistributedLayout {
                transpose_method: TransposeMethod::PointToPoint,
                permute_dims: true,
            },
            Ok(engine),
        )
        .unwrap()
    };
    let plan = plan_of(FftNorm::Ortho, &mut engine);
    let other = plan_of(FftNorm::Backward, &mut engine);
    let mut ws = plan.allocate_workspace().unwrap();
    let mut other_ws = other.allocate_workspace().unwrap();
    let src = PencilArray::from_elem(
        Arc::clone(plan.input_pencil()),
        extra.clone(),
        Complex::new(1., 0.),
    )
    .unwrap();
    let sentinel = Complex::new(42., -7.);
    let mut dst =
        PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra, sentinel).unwrap();
    let opts = MpiFftRunOptions::default();
    let peer =
        |e: &MpiFftError| matches!(e, MpiFftError::Fft(FftError::CollectivePreconditionFailed));
    check_all(
        comm,
        plan.core.descriptor.len() == 129,
        "built descriptor length",
    );

    if ranks > 1 {
        let (selected, workspace) = if root {
            (&other, &mut other_ws)
        } else {
            (&plan, &mut ws)
        };
        let single = selected.forward_into(&src, &mut dst, workspace, &opts, &mut engine);
        check_all(
            comm,
            matches!(
                single,
                Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch))
            ),
            "independently constructed plan descriptors must agree",
        );
        let collection = selected.forward_many_into(
            std::slice::from_ref(&src),
            std::slice::from_mut(&mut dst),
            workspace,
            &opts,
            &mut engine,
        );
        check_all(
            comm,
            matches!(collection, Err(CollectionError::HeaderMismatch)),
            "collection descriptor mismatch",
        );
    }

    let mismatched = plan.forward_many_into(
        std::slice::from_ref(&src),
        &mut [],
        &mut ws,
        &opts,
        &mut engine,
    );
    check_all(
        comm,
        matches!(
            mismatched,
            Err(CollectionError::CountMismatch {
                sources: 1,
                destinations: 0
            })
        ),
        "agreed unequal counts reject before member preflights",
    );
    let empty = plan.forward_many_into(&[], &mut [], &mut ws, &opts, &mut engine);
    check_all(
        comm,
        matches!(empty, Err(CollectionError::Empty)),
        "an agreed empty collection is not executable",
    );

    let mut unknown = CpuEngine::serial();
    if root {
        unknown.set_fft_provider(Arc::new(7_u32));
    }
    let expected = |e: &MpiFftError| {
        if root {
            matches!(
                e,
                MpiFftError::Unsupported(
                    "a CpuEngine carrying an FFT provider this build cannot identify"
                )
            )
        } else {
            peer(e)
        }
    };
    let single = plan.forward_into(&src, &mut dst, &mut ws, &opts, &mut unknown);
    check_all(
        comm,
        matches!(single, Err(ref error) if expected(error)),
        "unknown provider at standalone entry",
    );
    let collection = plan.forward_many_into(
        std::slice::from_ref(&src),
        std::slice::from_mut(&mut dst),
        &mut ws,
        &opts,
        &mut unknown,
    );
    check_all(
        comm,
        matches!(collection, Err(CollectionError::Member { index: 0, ref error }) if expected(error)),
        "unknown provider at collection entry",
    );
    let empty = plan.forward_many_into(&[], &mut [], &mut ws, &opts, &mut unknown);
    check_all(
        comm,
        matches!(empty, Err(CollectionError::Member { index: 0, ref error }) if expected(error)),
        "engine rejection takes precedence over the empty collection",
    );
    check_all(
        comm,
        dst.as_slice().iter().all(|v| *v == sentinel),
        "entry failures must not write dst",
    );

    let bad_ws = if root { &mut other_ws } else { &mut ws };
    let wrong_workspace = plan.forward_into(&src, &mut dst, bad_ws, &opts, &mut engine);
    check_all(
        comm,
        matches!(wrong_workspace, Err(ref e) if if root { matches!(e, MpiFftError::Fft(FftError::WorkspaceMismatch)) } else { peer(e) }),
        "modeled workspace or peer rejection",
    );
    check_all(
        comm,
        dst.as_slice().iter().all(|v| *v == sentinel),
        "workspace rejection must not write dst",
    );

    let mut broken = CpuEngine::serial();
    if root {
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            broken.with_exec(|_| panic!("test broken engine"))
        }));
        assert!(failed.is_err());
    }
    let broken_result = plan.forward_into(&src, &mut dst, &mut ws, &opts, &mut broken);
    check_all(
        comm,
        matches!(broken_result, Err(ref e) if if root { matches!(e, MpiFftError::BrokenEngine) } else { peer(e) }),
        "modeled broken engine or peer rejection",
    );
    check_all(
        comm,
        dst.as_slice().iter().all(|v| *v == sentinel),
        "broken engine must not write dst",
    );

    let mut outcome = StageOutcome::<2>::new(opts);
    outcome.stage(0, || {
        if root {
            Err(FftError::PreparationFailed.into())
        } else {
            Ok(())
        }
    });
    let agreed = outcome.agree(comm);
    check_all(
        comm,
        matches!(agreed, Err(ref e) if if root { matches!(e, MpiFftError::Fft(FftError::PreparationFailed)) } else { peer(e) }),
        "closing MIN keeps the local stage diagnostic and supplies the peer diagnostic elsewhere",
    );
    check_all(
        comm,
        outcome.first_error.is_none(),
        "the closing agreement consumes the error slot",
    );

    let mut carrier = plan.allocate_in_place().unwrap();
    let mut carrier_ws = plan.allocate_in_place_workspace().unwrap();
    let overlap = MpiFftRunOptions {
        overlap: true,
        ..opts
    };
    let forbidden = plan.forward_many_in_place(
        std::slice::from_mut(&mut carrier),
        &mut carrier_ws,
        &overlap,
        &mut engine,
    );
    check_all(
        comm,
        matches!(
            forbidden,
            Err(CollectionError::Member {
                index: 0,
                error: MpiFftError::Unsupported("MpiFftRunOptions::overlap with an in-place run")
            })
        ),
        "collection options reject in-place overlap before inspecting members",
    );
    let bad_state = plan.inverse_in_place(&mut carrier, &mut carrier_ws, &opts, &mut engine);
    check_all(
        comm,
        matches!(bad_state, Err(MpiFftError::InvalidCarrierState)),
        "inverse rejects an input carrier",
    );
    let in_place = plan.forward_in_place(&mut carrier, &mut carrier_ws, &opts, &mut engine);
    check_all(
        comm,
        in_place.is_ok(),
        "in-place carrier remains usable after preflight rejection",
    );

    let accepted = plan.forward_many_into(
        std::slice::from_ref(&src),
        std::slice::from_mut(&mut dst),
        &mut ws,
        &opts,
        &mut engine,
    );
    check_all(
        comm,
        accepted.is_ok() && dst.as_slice().iter().all(|v| *v != sentinel),
        "recognized provider works on the same plan and workspace",
    );

    let intermediate = ws.intermediate.as_mut().unwrap();
    let target = plan.input_pencil();
    let failed = write_stage_and_commit_layout(intermediate, target, |_| {
        Err(FftError::PreparationFailed.into())
    });
    check_all(
        comm,
        matches!(failed, Err(MpiFftError::Fft(FftError::PreparationFailed)))
            && intermediate
                .active_pencil()
                .is_ok_and(|pencil| pencil.same_layout(target)),
        "a stage error keeps its diagnostic and commits the registered layout",
    );
}

#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn real_preflight_checks_staging_before_engine() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let mpi = mpi::initialize().unwrap();
    let world = mpi.world();
    let ranks = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [ranks]).unwrap();
    let comm = topology.communicator();
    let root = comm.rank() == 0;
    let pencil = Pencil::new_default(Arc::clone(&topology), [ranks * 4, 4]).unwrap();
    let extra = ExtraShape::scalar();
    let mut engine = CpuEngine::serial();
    let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        pencil,
        extra.clone(),
        &FftnOptions::default().axes(vec![1]),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: true,
        },
        Ok(&mut engine),
    )
    .unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let src = PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), 1.0).unwrap();
    let sentinel = Complex::new(42., -7.);
    let mut dst =
        PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra, sentinel).unwrap();
    let opts = MpiFftRunOptions::default();
    let expected = |e: &MpiFftError| {
        if root {
            matches!(e, MpiFftError::Fft(FftError::WorkspaceMismatch))
        } else {
            matches!(e, MpiFftError::Fft(FftError::CollectivePreconditionFailed))
        }
    };
    let mut unknown = CpuEngine::serial();
    if root {
        unknown.set_fft_provider(Arc::new(7_u32));
        ws.real = false;
    }
    let bad_kind = plan.forward_into(&src, &mut dst, &mut ws, &opts, &mut unknown);
    ws.real = true;
    check_all(
        comm,
        matches!(bad_kind, Err(ref e) if expected(e)),
        "real workspace check precedes engine rejection",
    );
    let staged = ws.staging.is_some();
    check_all(
        comm,
        staged,
        "a real axis on the decomposed dimension with layout permutation uses staging",
    );
    let staging = if root { ws.staging.take() } else { None };
    let bad_staging = plan.forward_into(&src, &mut dst, &mut ws, &opts, &mut engine);
    if root {
        ws.staging = staging;
    }
    check_all(
        comm,
        matches!(bad_staging, Err(ref e) if expected(e)),
        "required real staging is not optional",
    );
    check_all(
        comm,
        dst.as_slice().iter().all(|v| *v == sentinel),
        "real preflight does not write dst",
    );
    let good = plan.forward_into(&src, &mut dst, &mut ws, &opts, &mut engine);
    check_all(
        comm,
        good.is_ok() && dst.as_slice().iter().all(|v| *v != sentinel),
        "restored staging executes",
    );
}

#[test]
fn stage_accumulator_keeps_first_error_and_skips_later_stage() {
    let mut outcome = StageOutcome::<1>::new(MpiFftRunOptions::default());
    let mut called = 0;
    outcome.stage(0, || {
        called += 1;
        Ok(())
    });
    assert_eq!(called, 1);
    assert!(outcome.first_error.is_none());
    outcome.stage(0, || Err(FftError::PreparationFailed.into()));
    outcome.stage(0, || panic!("a stage ran after a recorded error"));
    assert!(matches!(
        outcome.first_error,
        Some(MpiFftError::Fft(FftError::PreparationFailed))
    ));
}
