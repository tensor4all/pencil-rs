use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};

use super::*;
use crate::distributed::{CollectionError, FftError, MPI_TEST_LOCK, TransposeMethod};
use crate::{Complex, DistributedLayout, FftNorm, FftnOptions};
use tenferro_fft::{DhtnOptions, R2rKind, R2rnOptions};

thread_local! {
    /// The word lists this thread passed to `agree_words` since recording began.
    static AGREED_WORDS: std::cell::RefCell<Option<Vec<Vec<u64>>>> =
        const { std::cell::RefCell::new(None) };
    static AGREEMENT_PROTOCOL: std::cell::RefCell<Option<Vec<AgreementProtocolEvent>>> =
        const { std::cell::RefCell::new(None) };
    static REVERSE_PLAN_FAILURE_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static REVERSE_PLAN_FAILURE_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AgreementProtocolEvent {
    Words(Vec<u64>),
    GateMin { local: i32, minimum: i32 },
    Transition(TransitionProtocolStep),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransitionProtocolStep {
    Forward,
    Backward,
    Plan,
    WorkspaceRequirements,
    Local,
}

fn record_protocol_event(event: impl FnOnce() -> AgreementProtocolEvent) {
    AGREEMENT_PROTOCOL.with(|events| {
        if let Some(events) = events.borrow_mut().as_mut() {
            events.push(event());
        }
    });
}

/// The test hook of `agree_words`: copies `words` only while this thread records.
pub(crate) fn record_agreed_words(words: &[u64]) {
    AGREED_WORDS.with(|agreed| {
        if let Some(agreed) = agreed.borrow_mut().as_mut() {
            agreed.push(words.to_vec());
        }
    });
    record_protocol_event(|| AgreementProtocolEvent::Words(words.to_vec()));
}

pub(crate) fn record_gate_min(local: i32, minimum: i32) {
    record_protocol_event(|| AgreementProtocolEvent::GateMin { local, minimum });
}

pub(crate) fn record_transition_protocol_step(step: TransitionProtocolStep) {
    if step == TransitionProtocolStep::Backward
        && REVERSE_PLAN_FAILURE_ARMED.with(|armed| armed.replace(false))
    {
        REVERSE_PLAN_FAILURE_ACTIVE.with(|active| active.set(true));
    }
    record_protocol_event(|| AgreementProtocolEvent::Transition(step));
}

pub(crate) fn inject_reverse_plan_failure_for_test() {
    REVERSE_PLAN_FAILURE_ARMED.with(|armed| armed.set(true));
}

pub(crate) fn consume_reverse_plan_failure_for_test() -> bool {
    REVERSE_PLAN_FAILURE_ACTIVE.with(|active| active.replace(false))
}

pub(crate) fn start_recording_protocol() {
    AGREEMENT_PROTOCOL.with(|events| events.replace(Some(Vec::new())));
}

pub(crate) fn take_protocol_events() -> Vec<AgreementProtocolEvent> {
    AGREEMENT_PROTOCOL.with(|events| events.replace(Some(Vec::new())).unwrap_or_default())
}

pub(crate) fn stop_recording_protocol() {
    AGREEMENT_PROTOCOL.with(|events| events.replace(None));
}

/// Returns the word lists recorded on this thread since the last call and
/// records from now on, until `stop_recording_words`.
fn take_agreed_words() -> Vec<Vec<u64>> {
    AGREED_WORDS.with(|agreed| agreed.replace(Some(Vec::new())).unwrap_or_default())
}

fn stop_recording_words() {
    AGREED_WORDS.with(|agreed| agreed.replace(None));
}

#[test]
fn pinned_backend_revision_matches_the_manifest() {
    let manifest = include_str!("../../../Cargo.toml");
    let tag = TENFERRO_REVISION_TAG.to_be_bytes();
    assert_eq!(tag[..2], [0, 0]);
    for (name, offset) in [
        ("tenferro-fft", 2),
        ("tenferro-cpu", 4),
        ("tenferro-tensor", 6),
    ] {
        let pin = format!("version = \"=0.{}.{}\"", tag[offset], tag[offset + 1]);
        let key = format!("{name} = ");
        assert!(
            manifest
                .lines()
                .any(|line| line.starts_with(&key) && line.contains(&pin)),
            "expected {name} with {pin} in Cargo.toml"
        );
    }
}

#[test]
fn fold_is_empty_finds_any_zero_extent() {
    for (dims, empty) in [
        ([2, 3, 4], false),
        ([0, 3, 4], true),
        ([2, 0, 4], true),
        ([2, 3, 0], true),
    ] {
        assert_eq!(Fold { dims }.is_empty(), empty, "{dims:?}");
    }
}

#[test]
fn run_operations_and_options_follow_the_wire_format() {
    for (direction, in_place, single, collection) in [
        (RunDirection::Forward, false, 140, 146),
        (RunDirection::Forward, true, 143, 148),
        (RunDirection::Inverse, false, 142, 147),
        (RunDirection::Inverse, true, 145, 149),
    ] {
        assert_eq!(direction.operation(in_place), single);
        assert_eq!(direction.collection_operation(in_place), collection);
    }
    let overlap = MpiFftRunOptions {
        timing: false,
        overlap: true,
    };
    assert!(
        overlap
            .validate(false, TransposeMethod::PointToPoint)
            .is_ok()
    );
    assert!(matches!(
        overlap.validate(true, TransposeMethod::PointToPoint),
        Err(MpiFftError::Unsupported(
            "MpiFftRunOptions::overlap with an in-place run"
        ))
    ));
    assert!(matches!(
        overlap.validate(true, TransposeMethod::AllToAllv),
        Err(MpiFftError::Unsupported(
            "MpiFftRunOptions::overlap with an in-place run"
        ))
    ));
    assert!(matches!(
        overlap.validate(false, TransposeMethod::AllToAllv),
        Err(MpiFftError::Unsupported(
            "MpiFftRunOptions::overlap without point-to-point transitions"
        ))
    ));
    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        for in_place in [false, true] {
            assert!(
                MpiFftRunOptions::default()
                    .validate(in_place, method)
                    .is_ok()
            );
        }
    }
}

#[test]
fn engine_classification_orders_its_rejections() {
    let fftw = |measure, threads| BackendSpec {
        fftw: true,
        measure,
        threads,
    };
    assert_eq!(fftw(true, 3).words(), [1, 1, 3]);
    assert_eq!(fftw(false, 1).words(), [1, 0, 1]);

    let cpu = classify_engine(&CpuEngine::serial())
        .expect("a serial engine without a provider is the CPU");
    assert_eq!(cpu.words(), [0, 0, 0]);
    let unknown = engine_with_unknown_provider();
    assert!(matches!(
        classify_engine(&unknown),
        Err(MpiFftError::Unsupported(
            "a CpuEngine carrying an FFT provider this build cannot identify"
        ))
    ));
    assert!(matches!(
        classify_engine(&broken_engine(unknown)),
        Err(MpiFftError::BrokenEngine)
    ));

    #[cfg(feature = "fftw")]
    {
        let one_worker = fftw_engine(FftwPlanning::Measure, 3, 1);
        assert_eq!(classify_engine(&one_worker).expect("FFTW"), fftw(true, 3));
        let one_thread = fftw_engine(FftwPlanning::Estimate, 1, 2);
        assert_eq!(classify_engine(&one_thread).expect("FFTW"), fftw(false, 1));
        assert!(matches!(
            classify_engine(&fftw_engine(FftwPlanning::Estimate, 2, 2)),
            Err(MpiFftError::Unsupported(TWO_THREAD_POOLS))
        ));
        assert!(matches!(
            classify_engine(&broken_engine(fftw_engine(FftwPlanning::Estimate, 2, 2))),
            Err(MpiFftError::BrokenEngine)
        ));
    }
}

/// `check_execution_engine` alone, so its classification is the first one a
/// mutant of the kernel can fail.
#[test]
fn execution_engine_must_match_the_plan_backend() {
    let cpu = BackendSpec {
        fftw: false,
        measure: false,
        threads: 0,
    };
    let serial = CpuEngine::serial();
    assert!(check_execution_engine(&serial, cpu).is_ok());
    let fftw = BackendSpec {
        fftw: true,
        measure: false,
        threads: 1,
    };
    assert!(matches!(
        check_execution_engine(&serial, fftw),
        Err(MpiFftError::Unsupported(
            "a CpuEngine whose FFT provider does not match the plan"
        ))
    ));
    let unknown = engine_with_unknown_provider();
    assert!(matches!(
        check_execution_engine(&unknown, cpu),
        Err(MpiFftError::Unsupported(
            "a CpuEngine carrying an FFT provider this build cannot identify"
        ))
    ));
    assert!(matches!(
        check_execution_engine(&broken_engine(unknown), cpu),
        Err(MpiFftError::BrokenEngine)
    ));

    #[cfg(feature = "fftw")]
    {
        let fftw = BackendSpec {
            fftw: true,
            measure: false,
            threads: 2,
        };
        let one_worker = fftw_engine(FftwPlanning::Estimate, 2, 1);
        assert!(check_execution_engine(&one_worker, fftw).is_ok());
        for other in [
            cpu,
            BackendSpec {
                measure: true,
                ..fftw
            },
            BackendSpec { threads: 1, ..fftw },
        ] {
            assert!(matches!(
                check_execution_engine(&one_worker, other),
                Err(MpiFftError::Unsupported(
                    "a CpuEngine whose FFT provider does not match the plan"
                ))
            ));
        }
        // Two thread pools are rejected before the plan's spec is compared.
        assert!(matches!(
            check_execution_engine(&fftw_engine(FftwPlanning::Estimate, 2, 2), fftw),
            Err(MpiFftError::Unsupported(TWO_THREAD_POOLS))
        ));
        assert!(matches!(
            check_execution_engine(
                &broken_engine(fftw_engine(FftwPlanning::Estimate, 2, 2)),
                cpu
            ),
            Err(MpiFftError::BrokenEngine)
        ));
    }
}

#[cfg(feature = "fftw")]
const TWO_THREAD_POOLS: &str =
    "a CpuEngine combining multi-threaded workers and multi-threaded FFTW";

/// An engine with `workers` threads and an installed FFTW with `threads`
/// threads.
#[cfg(feature = "fftw")]
fn fftw_engine(planning: FftwPlanning, threads: usize, workers: usize) -> CpuEngine {
    let threads = std::num::NonZeroUsize::new(threads).expect("a positive FFTW thread count");
    let fftw = Fftw::load(planning, threads)
        .expect("the fftw feature needs both FFTW precisions and their thread runtime");
    let mut engine = if workers == 1 {
        CpuEngine::serial()
    } else {
        let pool = tenferro_cpu::Pool::builder()
            .threads(workers)
            .build()
            .expect("worker pool");
        CpuEngine::try_new(pool).expect("reserve the worker threads")
    };
    assert_eq!(engine.num_threads(), workers);
    fftw.install(&mut engine);
    engine
}

fn engine_with_unknown_provider() -> CpuEngine {
    let mut engine = CpuEngine::serial();
    engine.set_fft_provider(Arc::new(7_u32));
    engine
}

fn broken_engine(mut engine: CpuEngine) -> CpuEngine {
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.with_exec(|_| panic!("breaks the engine"))
    }));
    assert!(unwind.is_err() && engine.is_broken());
    engine
}

/// `resolve_axes` and `resolve_request` (`route_kernel::{resolve_request_axes,
/// request_boundary}`): a refused shape first, then the axes in listed order, then the real
/// boundary of a real plan.
#[test]
fn request_resolution_orders_its_rejections() {
    let resolve = |shape: Option<&[usize]>, axes: &[isize]| resolve_axes::<3>(shape, axes);
    // A shape is refused before the invalid axis is read.
    assert!(matches!(
        resolve(Some(&[4]), &[5]),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        resolve(None, &[3]),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(matches!(
        resolve(None, &[-4]),
        Err(MpiFftError::InvalidAxes { axis: -4 })
    ));
    assert!(matches!(
        resolve(None, &[0, -3, 7]),
        Err(MpiFftError::DuplicateAxes { axis: 0 })
    ));
    assert!(matches!(
        resolve(None, &[7, 0, 0]),
        Err(MpiFftError::InvalidAxes { axis: 7 })
    ));
    assert_eq!(resolve(None, &[]).expect("all axes"), vec![0, 1, 2]);
    assert_eq!(resolve(None, &[-1, 0]).expect("listed axes"), vec![2, 0]);

    let options = |axes: Vec<isize>, shape: Option<Vec<usize>>| {
        FftnOptions::default().axes(axes).shape(shape)
    };
    let request = |options: &FftnOptions, global: [usize; 3], orientation| {
        resolve_request::<3>(options, global, orientation)
    };
    let fft = |result: Result<Request<3>, MpiFftError>| match result.expect("request") {
        Request::Fft { mask, boundary, .. } => {
            (mask, boundary.map(|b| (b.orientation, b.axis, b.n)))
        }
        Request::RealSame { .. } => panic!("an FFT request"),
    };
    let global = [4, 5, 6];
    assert_eq!(
        fft(request(&options(vec![2, 0], None), global, None)),
        ([true, false, true], None)
    );
    assert!(matches!(
        request(&options(vec![9], Some(vec![4])), global, None),
        Err(MpiFftError::Unsupported(_))
    ));
    assert_eq!(
        fft(request(
            &options(vec![-1, 1], None),
            global,
            Some(Orientation::R2c)
        )),
        ([false, true, true], Some((Orientation::R2c, 1, 5)))
    );
    assert!(matches!(
        request(
            &options(vec![0], Some(vec![4])),
            global,
            Some(Orientation::R2c)
        ),
        Err(MpiFftError::Unsupported(_))
    ));

    // C2R on the half spectrum [4, 5, 4]: the axes first, then the output shape.
    let half = [4, 5, 4];
    let c2r = |axes: Vec<isize>, shape: Option<Vec<usize>>| {
        request(&options(axes, shape), half, Some(Orientation::C2r))
    };
    assert!(matches!(
        c2r(vec![0, 0], None),
        Err(MpiFftError::DuplicateAxes { axis: 0 })
    ));
    assert!(matches!(
        c2r(vec![0, 3], Some(vec![4, 7])),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(matches!(
        c2r(vec![0, 2], None),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        c2r(vec![0, 2], Some(vec![])),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        c2r(vec![0, 2], Some(vec![7])),
        Err(MpiFftError::InvalidShape)
    ));
    // A zero real length is invalid even when the transverse length pads.
    assert!(matches!(
        c2r(vec![0, 2], Some(vec![5, 0])),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        c2r(vec![0, 2], Some(vec![5, 7])),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        c2r(vec![0, 2], Some(vec![4, 8])),
        Err(MpiFftError::Unsupported(_))
    ));
    assert_eq!(
        fft(c2r(vec![0, 2], Some(vec![4, 7]))),
        ([true, false, true], Some((Orientation::C2r, 2, 7)))
    );
    assert_eq!(
        fft(c2r(vec![2, 1], Some(vec![4, 9]))),
        ([false, true, true], Some((Orientation::C2r, 1, 9)))
    );
    // The transverse length is compared with the listed axis's extent, not the position's.
    assert_eq!(
        fft(c2r(vec![1, 2], Some(vec![5, 7]))),
        ([false, true, true], Some((Orientation::C2r, 2, 7)))
    );

    // No spatial axis: a real plan has no real axis.
    assert!(matches!(
        resolve_request::<0>(&FftnOptions::default(), [], Some(Orientation::R2c)),
        Err(MpiFftError::Fft(FftError::InvalidDimensions))
    ));
    assert!(matches!(
        resolve_request::<0>(&FftnOptions::default(), [], None),
        Ok(Request::Fft { boundary: None, .. })
    ));
}

/// The decomposition and memory order of a pencil, as axis indices.
fn pencil_layout<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
) -> (Vec<usize>, Vec<usize>) {
    (
        pencil
            .decomposition()
            .iter()
            .map(|axis| axis.index())
            .collect(),
        pencil
            .permutation()
            .axes()
            .iter()
            .map(|axis| axis.index())
            .collect(),
    )
}

/// Each stage's axis, output shape, decomposition and memory order, and whether it
/// redistributes.
type StageRow = (usize, Vec<usize>, Vec<usize>, Vec<usize>, bool);

fn route_rows<const N: usize, const M: usize>(
    route: &crate::distributed::RouteCandidate<N, M>,
) -> Vec<StageRow> {
    route
        .stages
        .iter()
        .zip(route.distributed.iter())
        .map(|(stage, &distributed)| {
            let (decomposition, permutation) = pencil_layout(&stage.output);
            (
                stage.axis,
                stage.output.global_shape().to_vec(),
                decomposition,
                permutation,
                distributed,
            )
        })
        .collect()
}

/// Runs `check` on a one-dimensional grid over every rank.
fn on_world(check: impl FnOnce(&mpi::topology::SimpleCommunicator, &Arc<MpiTopology<1>>)) {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("one-dimensional grid");
        check(&world, &topology);
    }
}

fn core_descriptor_words(ranks: usize) -> Vec<u64> {
    vec![
        4,
        3,
        ranks as u64,
        0,
        8,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        TENFERRO_REVISION_TAG,
    ]
}

/// Calls `build_core` directly through descriptor construction, route planning, stage-length
/// checks, both transition kinds, and both directions of the distributed workspace gates.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn build_core_protocol_order_including_prepare_header() {
    on_world(|_, topology| {
        let ranks = topology.process_grid()[0];
        let input = Pencil::<2, 1>::new_default(Arc::clone(topology), [4, 3]).expect("input");
        let mut engine = CpuEngine::serial();
        let mut required = None;
        start_recording_protocol();
        let result = build_core::<f64, 2, 1, _>(
            input,
            ExtraShape::scalar(),
            DistributedLayout::default(),
            Ok(&mut engine),
            |_| {
                Ok(Request::Fft {
                    mask: [true; 2],
                    norm: FftNorm::Backward,
                    boundary: None,
                })
            },
            |_, _, _, _, length, _| {
                required = Some(length);
                Ok(())
            },
        );
        let events = take_protocol_events();
        stop_recording_protocol();
        let (core, ()) = result.expect("direct build_core");
        let descriptor = core_descriptor_words(ranks);
        assert_eq!(core.descriptor.as_ref(), descriptor.as_slice());
        assert_eq!(core.stages.len(), 2);
        assert_eq!(pencil_layout(&core.stages[0].output), (vec![1], vec![0, 1]));
        assert_eq!(pencil_layout(&core.stages[1].output), (vec![0], vec![1, 0]));
        assert!(matches!(
            &core.initial_transition.forward,
            Transition::Identity
        ));
        assert!(matches!(
            &core.transitions[0].forward,
            Transition::AllToAllv(_)
        ));
        let required_from_stages = core
            .stages
            .iter()
            .map(|stage| stage.fold.len().expect("fold length"))
            .max()
            .expect("two stages");
        assert_eq!(required, Some(required_from_stages));
        let workspace = core.stages[0]
            .output
            .local_len()
            .max(core.stages[1].output.local_len());
        assert_eq!(core.transpose_send_len, workspace);
        assert_eq!(core.transpose_receive_len, workspace);

        let pass = AgreementProtocolEvent::GateMin {
            local: 1,
            minimum: 1,
        };
        let step = AgreementProtocolEvent::Transition;
        assert_eq!(
            events,
            vec![
                AgreementProtocolEvent::Words(vec![6, 138, 2, 1, 18]),
                pass.clone(),
                pass.clone(),
                AgreementProtocolEvent::Words(descriptor),
                pass.clone(),
                AgreementProtocolEvent::Words(vec![6, 139, 2, 1, 18]),
                pass.clone(),
                pass.clone(),
                pass.clone(),
                pass.clone(),
                pass.clone(),
                step(TransitionProtocolStep::Forward),
                step(TransitionProtocolStep::Plan),
                pass.clone(),
                step(TransitionProtocolStep::WorkspaceRequirements),
                pass.clone(),
                step(TransitionProtocolStep::Backward),
                step(TransitionProtocolStep::Plan),
                pass.clone(),
                step(TransitionProtocolStep::WorkspaceRequirements),
                pass,
            ]
        );
    });
}

#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn build_core_rank_route_and_prepare_failures_short_circuit() {
    on_world(|world, topology| {
        let rank = world.rank();
        let ranks = topology.process_grid()[0];
        let shape = [4, 3];
        let input = if rank == 0 {
            Pencil::new_permuted(
                Arc::clone(topology),
                shape,
                [1],
                AxisPermutation::new([1, 0]).expect("permutation"),
            )
            .expect("noncanonical input")
        } else {
            Pencil::new_default(Arc::clone(topology), shape).expect("input")
        };
        let mut engine = CpuEngine::serial();
        start_recording_protocol();
        let route_result = build_core::<f64, 2, 1, ()>(
            input,
            ExtraShape::scalar(),
            DistributedLayout::default(),
            Ok(&mut engine),
            |_| {
                Ok(Request::Fft {
                    mask: [true; 2],
                    norm: FftNorm::Backward,
                    boundary: None,
                })
            },
            |_, _, _, _, _, _| panic!("prepare must follow an agreed route"),
        );
        if rank == 0 {
            assert!(matches!(
                route_result,
                Err(MpiFftError::Fft(FftError::InvalidInputLayout))
            ));
        } else {
            assert!(matches!(
                route_result,
                Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
            ));
        }
        let route_events = take_protocol_events();
        let route_gate = AgreementProtocolEvent::GateMin {
            local: i32::from(rank != 0),
            minimum: 0,
        };
        assert_eq!(
            route_events,
            vec![
                AgreementProtocolEvent::Words(vec![6, 138, 2, 1, 18]),
                AgreementProtocolEvent::GateMin {
                    local: 1,
                    minimum: 1,
                },
                AgreementProtocolEvent::GateMin {
                    local: 1,
                    minimum: 1,
                },
                AgreementProtocolEvent::Words(core_descriptor_words(ranks)),
                route_gate,
            ]
        );

        let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("input");
        let prepare_result = build_core::<f64, 2, 1, ()>(
            input,
            ExtraShape::scalar(),
            DistributedLayout::default(),
            Ok(&mut engine),
            |_| {
                Ok(Request::Fft {
                    mask: [true; 2],
                    norm: FftNorm::Backward,
                    boundary: None,
                })
            },
            |_, _, _, _, _, _| {
                if rank == 0 {
                    Err(MpiFftError::Unsupported("test local prepare"))
                } else {
                    Ok(())
                }
            },
        );
        if rank == 0 {
            assert!(matches!(
                prepare_result,
                Err(MpiFftError::Unsupported("test local prepare"))
            ));
        } else {
            assert!(matches!(
                prepare_result,
                Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
            ));
        }
        assert_eq!(
            take_protocol_events(),
            vec![
                AgreementProtocolEvent::Words(vec![6, 138, 2, 1, 18]),
                AgreementProtocolEvent::GateMin {
                    local: 1,
                    minimum: 1,
                },
                AgreementProtocolEvent::GateMin {
                    local: 1,
                    minimum: 1,
                },
                AgreementProtocolEvent::Words(core_descriptor_words(ranks)),
                AgreementProtocolEvent::GateMin {
                    local: 1,
                    minimum: 1,
                },
                AgreementProtocolEvent::Words(vec![6, 139, 2, 1, 18]),
                AgreementProtocolEvent::GateMin {
                    local: i32::from(rank != 0),
                    minimum: 0,
                },
            ]
        );
        stop_recording_protocol();
    });
}

/// `build_route_ordered` (`route_kernel::{route_geometry, route_plan}`) and `Fold::new`
/// (`route_kernel::fold_new`), called directly.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn ordered_routes_and_folds_follow_the_route_kernels() {
    on_world(|world, topology| {
        ordered_routes_follow_route_plan(world, topology);
        large_rank_single_axis_plans_build(topology);
        folds_follow_fold_new(topology);
    });
}

/// `fftn` at rank 1024 over one axis: `build_route_ordered` keeps one row per stage on the
/// heap, so the route fits a default 8 MiB stack (`N` rows of `N` words took 8 MiB).
fn large_rank_single_axis_plans_build(topology: &Arc<MpiTopology<1>>) {
    let mut shape = [1; 1024];
    shape[0] = 4;
    let mut engine = CpuEngine::serial();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 1024, 1>::fftn(
        Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
        ExtraShape::scalar(),
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
        Ok(&mut engine),
    )
    .expect("rank-1024 plan");
    assert_eq!(plan.core.stages.len(), 1);
}

/// `build_route` (`route_kernel::{route_axes, route_geometry, route_plan}`), called directly.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn unified_routes_follow_the_route_kernels() {
    on_world(|_, topology| unified_routes_follow_build_route(topology));
}

/// `MpiFftPlan::r2rn` then `MpiFftPlan::dhtn` through `build`
/// (`route_kernel::{resolve_request_axes, assign_r2r_kind_indices, assign_dht_axes}`).
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn r2r_requests_follow_the_request_kernels() {
    on_world(|_, topology| {
        r2rn_orders_request_rejections(topology);
        dhtn_orders_request_rejections(topology);
    });
}

/// `MpiFftPlan::dhtn` alone (`route_kernel::{resolve_request_axes, assign_dht_axes}`).
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn dht_requests_follow_the_request_kernels() {
    on_world(|_, topology| dhtn_orders_request_rejections(topology));
}

/// `build_core` through `fftn` and `irfftn`: the request before the engine argument and
/// `classify_engine` (`route_kernel::classify_backend`).
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn fft_constructors_resolve_the_request_before_the_engine() {
    on_world(|_, topology| fft_constructors_order_request_rejections(topology));
}

/// `build_core`'s length loop (`check_stage_lengths`, `route_kernel::{stage_lengths,
/// op_accepts}`) through `r2rn`, `dhtn` and `fftn`: the first rejected R2R line is `InvalidShape`
/// on every rank, a Hartley or Fourier line has no length condition, and the warm-up after the
/// loop runs every stage.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn preparation_checks_every_stage_length() {
    on_world(|world, topology| preparation_follows_stage_lengths(topology, world.rank()));
}

fn ordered_routes_follow_route_plan(
    world: &mpi::topology::SimpleCommunicator,
    topology: &Arc<MpiTopology<1>>,
) {
    let shape = [4, 5, 6];
    let input = Pencil::new_default(Arc::clone(topology), shape).expect("pencil");
    let ordered = |input: &Arc<Pencil<3, 1>>, global, axes: &[usize], permute| {
        build_route_ordered(Arc::clone(input), topology, global, axes, permute)
    };
    let route = ordered(&input, shape, &[1, 2], true).expect("route");
    assert_eq!(
        route_rows(&route),
        vec![
            (1, shape.to_vec(), vec![2], vec![1, 0, 2], false),
            (2, shape.to_vec(), vec![1], vec![2, 1, 0], true),
        ]
    );
    assert!(Arc::ptr_eq(&route.stages[0].source, &input));
    assert!(Arc::ptr_eq(
        &route.stages[1].source,
        &route.stages[0].output
    ));
    let route = ordered(&input, shape, &[2, 0, 1], true).expect("route");
    assert_eq!(
        route_rows(&route),
        vec![
            (2, shape.to_vec(), vec![0], vec![2, 0, 1], true),
            (0, shape.to_vec(), vec![2], vec![0, 2, 1], true),
            (1, shape.to_vec(), vec![2], vec![1, 0, 2], false),
        ]
    );
    let route = ordered(&input, shape, &[2, 0, 1], false).expect("route");
    assert_eq!(
        route_rows(&route),
        vec![
            (2, shape.to_vec(), vec![0], vec![0, 1, 2], true),
            (0, shape.to_vec(), vec![2], vec![0, 1, 2], true),
            (1, shape.to_vec(), vec![2], vec![0, 1, 2], false),
        ]
    );
    let route = ordered(&input, shape, &[], true).expect("route");
    assert_eq!(
        route_rows(&route),
        vec![(0, shape.to_vec(), vec![2], vec![0, 1, 2], false)]
    );
    assert!(Arc::ptr_eq(&route.stages[0].output, &input));
    for axes in [&[1, 1][..], &[3], &[0, 2, 0]] {
        assert!(matches!(
            ordered(&input, shape, axes, true),
            Err(FftError::PreparationFailed)
        ));
    }

    // The geometry checks, each before the next one that also fails.
    let line = Pencil::<1, 1>::new_default(Arc::clone(topology), [3]).expect("pencil");
    assert!(matches!(
        build_route_ordered(line, topology, [0], &[0], true),
        Err(FftError::InvalidDimensions)
    ));
    let permuted = Pencil::new_permuted(
        Arc::clone(topology),
        shape,
        [2],
        pencil_array::AxisPermutation::new([1, 0, 2]).expect("permutation"),
    )
    .expect("pencil");
    assert!(matches!(
        ordered(&permuted, [4, 0, 6], &[0], true),
        Err(FftError::Pencil(
            pencil_array::PencilError::ZeroGlobalExtent { axis: 1 }
        ))
    ));
    assert!(matches!(
        ordered(&permuted, [4, 5, 7], &[0, 0], true),
        Err(FftError::PreparationFailed)
    ));
    let other =
        MpiTopology::<1>::new(world, *topology.process_grid()).expect("one-dimensional grid");
    let foreign = Pencil::new_default(other, shape).expect("pencil");
    assert!(matches!(
        ordered(&foreign, shape, &[0], true),
        Err(FftError::PreparationFailed)
    ));
    assert!(matches!(
        ordered(&permuted, shape, &[0, 0], true),
        Err(FftError::InvalidInputLayout)
    ));
    let moved = Pencil::new(Arc::clone(topology), shape, [0]).expect("pencil");
    assert!(matches!(
        ordered(&moved, shape, &[0, 0], true),
        Err(FftError::InvalidInputLayout)
    ));
}

fn unified_routes_follow_build_route(topology: &Arc<MpiTopology<1>>) {
    let real_shape = [4, 5, 6];
    let half_shape = [4, 5, 4];
    let request = |boundary| Request::<3>::Fft {
        mask: [true; 3],
        norm: FftNorm::Backward,
        boundary,
    };
    let boundary = |orientation| {
        Some(RequestedBoundary {
            orientation,
            axis: 2,
            n: 6,
        })
    };
    let build = |shape, request: &Request<3>, permute| {
        let input = Pencil::new_default(Arc::clone(topology), shape).expect("pencil");
        let parts =
            build_route(Arc::clone(&input), topology, shape, request, permute).expect("route");
        (input, parts)
    };

    let (input, parts) = build(real_shape, &request(None), true);
    assert_eq!(
        route_rows(&parts.route),
        vec![
            (0, real_shape.to_vec(), vec![2], vec![0, 1, 2], false),
            (1, real_shape.to_vec(), vec![2], vec![1, 0, 2], false),
            (2, real_shape.to_vec(), vec![1], vec![2, 1, 0], true),
        ]
    );
    assert!(Arc::ptr_eq(&parts.route.stages[0].source, &input));
    assert!(Arc::ptr_eq(
        &parts.initial_target,
        &parts.route.stages[0].output
    ));
    assert!(parts.real_pencil.is_none());

    // R2C: the real axis first; stage 0 reads the real input and keeps the real route's
    // redistribution, every output is complex, and the real side is the real stage 0.
    let (input, parts) = build(real_shape, &request(boundary(Orientation::R2c)), true);
    assert_eq!(
        route_rows(&parts.route),
        vec![
            (2, half_shape.to_vec(), vec![0], vec![2, 0, 1], true),
            (0, half_shape.to_vec(), vec![2], vec![0, 2, 1], true),
            (1, half_shape.to_vec(), vec![2], vec![1, 0, 2], false),
        ]
    );
    assert!(Arc::ptr_eq(&parts.route.stages[0].source, &input));
    let real = parts.real_pencil.as_ref().expect("real side");
    assert!(Arc::ptr_eq(&parts.initial_target, real));
    assert_eq!(real.global_shape(), &real_shape);
    assert_eq!(pencil_layout(real), (vec![0], vec![2, 0, 1]));

    // C2R: transverse axes descending, then the real axis; the real side keeps the last
    // stage's layout on the real shape.
    let (input, parts) = build(half_shape, &request(boundary(Orientation::C2r)), true);
    assert_eq!(
        route_rows(&parts.route),
        vec![
            (1, half_shape.to_vec(), vec![2], vec![1, 0, 2], false),
            (0, half_shape.to_vec(), vec![2], vec![0, 1, 2], false),
            (2, half_shape.to_vec(), vec![0], vec![2, 0, 1], true),
        ]
    );
    assert!(Arc::ptr_eq(&parts.route.stages[0].source, &input));
    assert!(Arc::ptr_eq(
        &parts.initial_target,
        &parts.route.stages[0].output
    ));
    let real = parts.real_pencil.as_ref().expect("real side");
    assert_eq!(real.global_shape(), &real_shape);
    assert_eq!(pencil_layout(real), (vec![0], vec![2, 0, 1]));

    let (_, parts) = build(half_shape, &request(boundary(Orientation::C2r)), false);
    assert_eq!(
        route_rows(&parts.route),
        vec![
            (1, half_shape.to_vec(), vec![2], vec![0, 1, 2], false),
            (0, half_shape.to_vec(), vec![2], vec![0, 1, 2], false),
            (2, half_shape.to_vec(), vec![0], vec![0, 1, 2], true),
        ]
    );

    // The geometry check runs on the input before any route.
    let line = Pencil::<1, 1>::new_default(Arc::clone(topology), [3]).expect("pencil");
    let line_request = Request::<1>::Fft {
        mask: [true],
        norm: FftNorm::Backward,
        boundary: None,
    };
    assert!(matches!(
        build_route(line, topology, [3], &line_request, true),
        Err(MpiFftError::Fft(FftError::InvalidDimensions))
    ));
}

fn folds_follow_fold_new(topology: &Arc<MpiTopology<1>>) {
    let pencil = Pencil::new_permuted(
        Arc::clone(topology),
        [4, 5, 6],
        [2],
        pencil_array::AxisPermutation::new([1, 0, 2]).expect("permutation"),
    )
    .expect("pencil");
    let [m0, m1, m2] = pencil.local_shape_memory();
    // Memory order [1, 0, 2]: axis 0 is memory position 1, axis 1 position 0.
    assert_eq!(
        Fold::new(&pencil, 0, 3).expect("fold").dims,
        [m0, m1, m2 * 3]
    );
    assert_eq!(
        Fold::new(&pencil, 1, 3).expect("fold").dims,
        [1, m0, m1 * m2 * 3]
    );
    assert_eq!(
        Fold::new(&pencil, 2, 3).expect("fold").dims,
        [m0 * m1, m2, 3]
    );
    assert!(matches!(
        Fold::new(&pencil, 3, 3),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(
        matches!(
            Fold::new(&pencil, 0, usize::MAX),
            Err(MpiFftError::InvalidAxes { axis: 0 })
        ) == (m2 > 1)
    );
}

fn preparation_follows_stage_lengths(topology: &Arc<MpiTopology<1>>, rank: i32) {
    let ranks = topology.process_grid()[0];
    let shape = [4, 1, 2 * ranks];
    let mut engine = CpuEngine::serial();
    let r2rn = |options: &R2rnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(
            Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
            ExtraShape::scalar(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
        .map(|_| ())
    };
    // DCT-I needs two points; the one-point axis is rejected whichever axis comes first.
    for axes in [vec![1], vec![0, 1], vec![1, 2]] {
        let kinds = vec![R2rKind::DctI; axes.len()];
        assert!(matches!(
            r2rn(&R2rnOptions::default().axes(axes).kinds(kinds), &mut engine),
            Err(MpiFftError::InvalidShape)
        ));
    }
    r2rn(
        &R2rnOptions::default()
            .axes(vec![0, 1])
            .kinds(vec![R2rKind::DctI, R2rKind::DctII]),
        &mut engine,
    )
    .expect("DCT-II takes one point");
    MpiFftPlan::<f64, f64, 3, 1>::dhtn(
        Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
        ExtraShape::scalar(),
        &DhtnOptions::default().axes(vec![1, 0]),
        DistributedLayout::default(),
        Ok(&mut engine),
    )
    .expect("a Hartley line has no length condition");
    // The warm-up runs each stage, so a stage failure injected on rank 0 fails construction.
    inject_stage_and_expect(rank, "fftn warm-up", || {
        MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
            Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
            ExtraShape::scalar(),
            &FftnOptions::default(),
            DistributedLayout::default(),
            Ok(&mut engine),
        )
        .map(|_| ())
    });
}

fn fft_constructors_order_request_rejections(topology: &Arc<MpiTopology<1>>) {
    let shape = [4, 5, 6];
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout::default();
    let mut engine = CpuEngine::serial();
    let fftn = |options: &FftnOptions, engine: Result<&mut CpuEngine, MpiFftError>| {
        MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
            Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
            extra.clone(),
            options,
            layout,
            engine,
        )
        .map(|_| ())
    };
    // The request is resolved before the engine is read or classified.
    let mut broken = broken_engine(CpuEngine::serial());
    assert!(matches!(
        fftn(&FftnOptions::default().axes(vec![3]), Ok(&mut broken)),
        Err(MpiFftError::InvalidAxes { axis: 3 })
    ));
    assert!(matches!(
        fftn(
            &FftnOptions::default().shape(Some(vec![4])),
            Err(MpiFftError::InvalidShape)
        ),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        fftn(&FftnOptions::default(), Err(MpiFftError::InvalidShape)),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        fftn(&FftnOptions::default(), Ok(&mut broken)),
        Err(MpiFftError::BrokenEngine)
    ));
    let mut unknown = engine_with_unknown_provider();
    assert!(matches!(
        fftn(&FftnOptions::default(), Ok(&mut unknown)),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(fftn(&FftnOptions::default().axes(vec![-1]), Ok(&mut engine)).is_ok());
    #[cfg(feature = "fftw")]
    {
        let mut measure = fftw_engine(FftwPlanning::Measure, 1, 1);
        let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
            Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
            extra.clone(),
            &FftnOptions::default(),
            layout,
            Ok(&mut measure),
        )
        .expect("FFTW plan");
        assert_eq!(
            plan.core.backend,
            BackendSpec {
                fftw: true,
                measure: true,
                threads: 1,
            }
        );
        let mut two_pools = fftw_engine(FftwPlanning::Estimate, 2, 2);
        assert!(matches!(
            fftn(&FftnOptions::default(), Ok(&mut two_pools)),
            Err(MpiFftError::Unsupported(TWO_THREAD_POOLS))
        ));
    }
    let irfftn = |options: &FftnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
            Pencil::new_default(Arc::clone(topology), [4, 5, 4]).expect("pencil"),
            extra.clone(),
            options,
            layout,
            Ok(engine),
        )
        .map(|_| ())
    };
    assert!(matches!(
        irfftn(
            &FftnOptions::default().shape(Some(vec![4, 5, 8])),
            &mut engine
        ),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        irfftn(&FftnOptions::default().shape(Some(vec![4, 5])), &mut engine),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(
        irfftn(
            &FftnOptions::default().shape(Some(vec![4, 5, 7])),
            &mut engine
        )
        .is_ok()
    );
}

fn r2rn_orders_request_rejections(topology: &Arc<MpiTopology<1>>) {
    let mut engine = CpuEngine::serial();
    let r2rn = |options: &R2rnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, f64, 3, 1>::r2rn(
            Pencil::new_default(Arc::clone(topology), [4, 5, 6]).expect("pencil"),
            ExtraShape::scalar(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
        .map(|plan| plan.core.descriptor[6..9].to_vec())
    };
    // A shape is refused before the axes, and the axes before the kinds.
    assert!(matches!(
        r2rn(
            &R2rnOptions::default().axes(vec![3]).shape(Some(vec![4])),
            &mut engine
        ),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        r2rn(
            &R2rnOptions::default()
                .axes(vec![0, 0])
                .kinds(vec![R2rKind::DctII; 3]),
            &mut engine
        ),
        Err(MpiFftError::DuplicateAxes { axis: 0 })
    ));
    assert!(matches!(
        r2rn(
            &R2rnOptions::default()
                .axes(vec![0, 2])
                .kinds(vec![R2rKind::DctII; 3]),
            &mut engine
        ),
        Err(MpiFftError::InvalidKinds { axes: 2, actual: 3 })
    ));
    // Axis words: 2 + kind (DCT-II is 1, DST-I is 4) on the listed axes, 0 elsewhere.
    assert_eq!(
        r2rn(&R2rnOptions::default().axes(vec![2, 0]), &mut engine).expect("plan"),
        vec![3, 0, 3]
    );
    assert_eq!(
        r2rn(
            &R2rnOptions::default()
                .axes(vec![-1, 1])
                .kinds(vec![R2rKind::DstI, R2rKind::DctII]),
            &mut engine
        )
        .expect("plan"),
        vec![0, 3, 6]
    );
}

fn dhtn_orders_request_rejections(topology: &Arc<MpiTopology<1>>) {
    let mut engine = CpuEngine::serial();
    let dhtn = |options: &DhtnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, f64, 3, 1>::dhtn(
            Pencil::new_default(Arc::clone(topology), [4, 5, 6]).expect("pencil"),
            ExtraShape::scalar(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
        .map(|plan| plan.core.descriptor[6..9].to_vec())
    };
    // A shape is refused before the axes.
    assert!(matches!(
        dhtn(
            &DhtnOptions::default().axes(vec![3]).shape(Some(vec![4])),
            &mut engine
        ),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        dhtn(
            &DhtnOptions::default().shape(Some(vec![4, 5, 6])),
            &mut engine
        ),
        Err(MpiFftError::Unsupported(_))
    ));
    assert!(matches!(
        dhtn(&DhtnOptions::default().axes(vec![-4]), &mut engine),
        Err(MpiFftError::InvalidAxes { axis: -4 })
    ));
    assert!(matches!(
        dhtn(&DhtnOptions::default().axes(vec![1, -2]), &mut engine),
        Err(MpiFftError::DuplicateAxes { axis: 1 })
    ));
    // Axis words: 10 on the Hartley axes, 0 elsewhere.
    assert_eq!(
        dhtn(&DhtnOptions::default().axes(vec![1]), &mut engine).expect("plan"),
        vec![0, 10, 0]
    );
    assert_eq!(
        dhtn(&DhtnOptions::default().axes(vec![-1, 0]), &mut engine).expect("plan"),
        vec![10, 0, 10]
    );
}

/// The descriptor words of every family in push order (`build_descriptor`).
#[test]
fn descriptor_words_follow_the_push_order() {
    let extra = ExtraShape::new(vec![3, 5]).expect("extra");
    let fftw = BackendSpec {
        fftw: true,
        measure: true,
        threads: 2,
    };
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: false,
    };
    let fft = |norm, boundary| Request::Fft {
        mask: [true, false, true],
        norm,
        boundary,
    };
    let boundary = |orientation, n| {
        Some(RequestedBoundary {
            orientation,
            axis: 2,
            n,
        })
    };
    let real_same = |complex| Request::RealSame {
        axes: [
            Some(r2r_stage::R2rOp::R2r(R2rKind::DstII)),
            None,
            Some(r2r_stage::R2rOp::Dht),
        ],
        norm: R2rNorm::Inverse,
        complex,
    };
    let tag = TENFERRO_REVISION_TAG;
    let prefix = [4, 6, 8, 2, 1, 2, 3, 5, 16];
    for (request, layout, backend, tail) in [
        (
            fft(FftNorm::Backward, None),
            DistributedLayout::default(),
            BackendSpec {
                fftw: false,
                measure: true,
                threads: 4,
            },
            [1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, tag],
        ),
        (
            fft(FftNorm::Forward, boundary(Orientation::R2c, 8)),
            layout,
            fftw,
            [1, 0, 1, 2, 1, 2, 8, 1, 1, 0, 1, 1, 2, tag],
        ),
        (
            fft(FftNorm::Ortho, boundary(Orientation::C2r, 15)),
            layout,
            fftw,
            [1, 0, 1, 1, 2, 2, 15, 2, 1, 0, 1, 1, 2, tag],
        ),
        (
            real_same(false),
            layout,
            fftw,
            [7, 0, 10, 1, 1, 0, 0, 1, 1, 0, 1, 1, 2, tag],
        ),
        (
            real_same(true),
            layout,
            fftw,
            [7, 0, 10, 2, 2, 0, 0, 1, 1, 0, 1, 1, 2, tag],
        ),
    ] {
        let words =
            build_descriptor::<3, 2>(&[2, 1], [4, 6, 8], &extra, &request, layout, 16, backend)
                .expect("descriptor");
        assert_eq!(words.len(), descriptor_len::<3, 2>(&extra).unwrap());
        assert_eq!(words[..prefix.len()], prefix);
        assert_eq!(words[prefix.len()..], tail);
    }
}

/// `R2rKind as u64` and `R2rKind::inverse_kind` are tenferro's; the descriptor
/// sends `2 + kind`, so this pins both before a tenferro upgrade can change them.
#[test]
fn r2r_kind_discriminants_are_pinned() {
    let kinds = [
        R2rKind::DctI,
        R2rKind::DctII,
        R2rKind::DctIII,
        R2rKind::DctIV,
        R2rKind::DstI,
        R2rKind::DstII,
        R2rKind::DstIII,
        R2rKind::DstIV,
    ];
    assert_eq!(kinds.map(|kind| kind as u64), [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(
        kinds.map(|kind| kind.inverse_kind() as u64),
        [0, 2, 1, 3, 4, 6, 5, 7]
    );
    let extra = ExtraShape::scalar();
    for pair in kinds.chunks(2) {
        let request = Request::RealSame {
            axes: [
                Some(r2r_stage::R2rOp::R2r(pair[0])),
                Some(r2r_stage::R2rOp::R2r(pair[1])),
            ],
            norm: R2rNorm::None,
            complex: false,
        };
        let words = build_descriptor::<2, 1>(
            &[1],
            [4, 4],
            &extra,
            &request,
            DistributedLayout::default(),
            8,
            BackendSpec {
                fftw: false,
                measure: false,
                threads: 0,
            },
        )
        .expect("descriptor");
        assert_eq!(words[5..7], [2 + pair[0] as u64, 2 + pair[1] as u64]);
        assert_eq!(words[11], 0, "R2rNorm::None");
    }
}

/// The backend error stays reachable through the public error's source, so a
/// caller can inspect the structured cause instead of the message alone.
#[test]
fn backend_error_keeps_its_source() {
    use std::error::Error as _;

    let backend = tenferro_tensor::Error::shape_mismatch("add", [2], [3]);
    let message = backend.to_string();
    let error = map_backend(backend);
    let source = error.source().expect("the backend error is the source");
    assert_eq!(source.to_string(), message);
}

/// Runs at one, four and six ranks with `--ignored --exact`, one test per MPI
/// process: MPI can be initialized only once per unit-test process, so this
/// ignored entry is what CI drives instead of the shared library run.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn collective_agreement_rank_asymmetry_and_in_place_poison() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let rank = world.rank();
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("one-dimensional grid");
        // The trailing axis is decomposed and has one element per rank, so
        // every rank owns data before the route moves the grid slot.
        let shape = [2 * ranks, ranks.max(2)];
        let extra = ExtraShape::scalar();
        let options = FftnOptions::default();
        let mut engine = CpuEngine::serial();
        let limit = 1 << 20;
        engine.set_buffer_pool_limit_bytes(limit);
        let mut new_plan = |topology: &Arc<MpiTopology<1>>, options: &FftnOptions| {
            MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
                extra.clone(),
                options,
                DistributedLayout::default(),
                Ok(&mut engine),
            )
        };

        // A preparation failure on one rank is reported on every rank: the
        // failing rank keeps its local error and the peers see the shared
        // precondition failure.
        if rank == 0 {
            inject_prepare_failure();
        }
        expect_rank_zero_failure(
            new_plan(&topology, &options).map(|_| ()),
            rank,
            "injected preparation",
        );

        let mut other = CpuEngine::serial();
        if rank == 0 {
            other.set_fft_provider(Arc::new(7_u32));
        }
        match MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
            Pencil::new_default(Arc::clone(&topology), shape).expect("pencil"),
            extra.clone(),
            &options,
            DistributedLayout::default(),
            Ok(&mut other),
        ) {
            Ok(_) => panic!("an unknown provider was accepted"),
            Err(MpiFftError::Unsupported(_)) => assert_eq!(rank, 0),
            Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
                assert_ne!(rank, 0, "peers see the collective precondition failure");
            }
            Err(error) => panic!("unexpected engine rejection: {error}"),
        }

        // A repeated axis, an out-of-range axis and a cropped transform are
        // rejected identically on every rank.
        assert!(matches!(
            new_plan(&topology, &options.clone().axes(vec![0, 0])),
            Err(MpiFftError::DuplicateAxes { axis: 0 })
        ));
        assert!(matches!(
            new_plan(&topology, &options.clone().axes(vec![2])),
            Err(MpiFftError::InvalidAxes { axis: 2 })
        ));
        assert!(matches!(
            new_plan(&topology, &options.clone().axes(vec![-3])),
            Err(MpiFftError::InvalidAxes { axis: -3 })
        ));
        assert!(matches!(
            new_plan(&topology, &options.clone().shape(Some(vec![2, 2]))),
            Err(MpiFftError::Unsupported("a padded or cropped transform"))
        ));

        // Two ranks may describe the same axes differently: the descriptor
        // carries the resolved mask, so `[0, -1]` and `[0, 1]` agree.
        let spelled = if rank == 0 {
            options.clone().axes(vec![0, -1])
        } else {
            options.clone().axes(vec![0, 1])
        };
        let plan = new_plan(&topology, &spelled).expect("resolved axes agree across ranks");

        // A rank-local norm difference is a descriptor mismatch, not a hang. A
        // single rank cannot disagree with itself, so this needs two ranks.
        if ranks > 1 {
            let differing_norm = if rank == 0 {
                options.clone()
            } else {
                options.clone().norm(FftNorm::Ortho)
            };
            assert_descriptor_mismatch(new_plan(&topology, &differing_norm));
        }
        assert_eq!(engine.buffer_pool_limit_bytes(), limit);

        let zero = Complex::new(0.0, 0.0);
        let source = elem_array(
            plan.input_pencil(),
            &extra,
            Complex::new(1.0, 0.0),
            "source",
        );
        let mut destination = elem_array(plan.output_pencil(), &extra, zero, "destination");
        let mut workspace = plan.allocate_workspace().expect("workspace");

        // Mismatched run options are agreed before any payload, so the call
        // fails on every rank instead of leaving the peers in a transition. A
        // single rank cannot disagree with itself, so this needs two ranks.
        if ranks > 1 {
            let original = destination.as_slice().to_vec();
            for (timing, overlap) in [(true, false), (false, true), (true, true)] {
                let differing = if rank == 0 {
                    MpiFftRunOptions::default()
                } else {
                    MpiFftRunOptions { timing, overlap }
                };
                assert_descriptor_mismatch(plan.forward_into(
                    &source,
                    &mut destination,
                    &mut workspace,
                    &differing,
                    &mut engine,
                ));
                assert_eq!(destination.as_slice(), original);
            }
        }

        let run = MpiFftRunOptions::default();
        let sentinel = Complex::new(42.0, -7.0);
        workspace
            .intermediate
            .as_mut()
            .unwrap()
            .active_view_mut()
            .unwrap()
            .as_mut_slice()
            .fill(sentinel);
        let error = plan
            .forward_into(&source, &mut destination, &mut workspace, &run, &mut other)
            .unwrap_err();
        if rank == 0 {
            assert!(matches!(error, MpiFftError::Unsupported(_)));
        } else {
            assert!(matches!(
                error,
                MpiFftError::Fft(FftError::CollectivePreconditionFailed)
            ));
        }
        assert!(destination.as_slice().iter().all(|&v| v == zero));
        let scratch = workspace.intermediate.as_ref().unwrap();
        assert!(std::ptr::eq(
            scratch.active_pencil().unwrap(),
            scratch.pencils()[0].as_ref()
        ));
        assert!(
            scratch
                .active_view()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&v| v == sentinel)
        );

        // A stage failure that only rank 0 hits is agreed before the call
        // returns: rank 0 keeps its own error, the peers report the shared
        // precondition failure, and the carrier ends poisoned on every rank
        // because the commit follows the agreement.
        let mut carrier = plan.allocate_in_place().expect("carrier");
        inject_stage_and_expect(rank, "injected in-place forward", || {
            plan.forward_in_place(&mut carrier, &mut workspace, &run, &mut engine)
        });
        assert_carrier_poisoned(&carrier);
        assert!(matches!(
            plan.forward_in_place(&mut carrier, &mut workspace, &run, &mut engine),
            Err(MpiFftError::InvalidCarrierState)
        ));

        inject_and_recover(rank, "injected out-of-place forward", || {
            plan.forward_into(&source, &mut destination, &mut workspace, &run, &mut engine)
        });

        let mut restored = elem_array(plan.input_pencil(), &extra, zero, "restored");
        inject_and_recover(rank, "injected out-of-place inverse", || {
            plan.inverse_into(
                &destination,
                &mut restored,
                &mut workspace,
                &run,
                &mut engine,
            )
        });

        let mut reversed = plan.allocate_in_place().expect("carrier");
        plan.forward_in_place(&mut reversed, &mut workspace, &run, &mut engine)
            .expect("forward in place before the injected inverse");
        inject_stage_and_expect(rank, "injected in-place inverse", || {
            plan.inverse_in_place(&mut reversed, &mut workspace, &run, &mut engine)
        });
        assert_carrier_poisoned(&reversed);

        // An in-place workspace has no intermediate, so an out-of-place call is
        // rejected on every rank before any payload moves.
        let mut in_place_only = plan
            .allocate_in_place_workspace()
            .expect("in-place workspace");
        for candidate in [&mut engine, &mut other] {
            match plan.forward_into(
                &source,
                &mut destination,
                &mut in_place_only,
                &run,
                candidate,
            ) {
                Err(MpiFftError::Fft(FftError::WorkspaceMismatch)) => {}
                other => panic!("workspace mismatch must precede engine rejection: {other:?}"),
            }
        }

        // A fresh carrier still round-trips, so poisoning is per carrier.
        let mut fresh = plan.allocate_in_place().expect("carrier");
        {
            let mut view = fresh.view_mut().expect("input view");
            for (index, value) in view.as_mut_slice().iter_mut().enumerate() {
                *value = Complex::new(index as f64 + 1.0, -(index as f64));
            }
        }
        let original = fresh.view().expect("input view").as_slice().to_vec();
        plan.forward_in_place(
            &mut fresh,
            &mut in_place_only,
            &MpiFftRunOptions::default(),
            &mut engine,
        )
        .expect("forward in place");
        plan.inverse_in_place(
            &mut fresh,
            &mut in_place_only,
            &MpiFftRunOptions::default(),
            &mut engine,
        )
        .expect("inverse in place");
        for (actual, expected) in fresh
            .view()
            .expect("input view")
            .as_slice()
            .iter()
            .zip(&original)
        {
            assert!((actual.re - expected.re).abs() < 1e-10);
            assert!((actual.im - expected.im).abs() < 1e-10);
        }

        assert_eq!(engine.buffer_pool_limit_bytes(), limit);

        // R2R kinds bind to the listed axes in order (`assign_r2r_kind_indices`; axis word
        // 2 + kind, DCT-II is 1 and DST-I is 4), and a kind count that is neither one nor the
        // axis count is rejected on every rank.
        let r2rn = |options: &R2rnOptions, engine: &mut CpuEngine| {
            MpiFftPlan::<f64, f64, 3, 1>::r2rn(
                Pencil::new_default(Arc::clone(&topology), [4, 5, 6]).expect("pencil"),
                ExtraShape::scalar(),
                options,
                DistributedLayout::default(),
                Ok(engine),
            )
            .map(|plan| plan.core.descriptor[6..9].to_vec())
        };
        assert_eq!(
            r2rn(
                &R2rnOptions::default()
                    .axes(vec![-1, 1])
                    .kinds(vec![R2rKind::DstI, R2rKind::DctII]),
                &mut engine
            )
            .expect("per-axis kinds"),
            vec![0, 3, 6]
        );
        assert!(matches!(
            r2rn(
                &R2rnOptions::default()
                    .axes(vec![0, 2])
                    .kinds(vec![R2rKind::DctII; 3]),
                &mut engine
            ),
            Err(MpiFftError::InvalidKinds { axes: 2, actual: 3 })
        ));
        real_local_failures_are_agreed(&topology, rank);
        real_same_failures_are_agreed(&topology, rank);
        collections_are_indexed(&topology, rank, ranks);
        overlap_runs_the_next_stage_inside_the_transport(&topology, rank, ranks);
        single_call_words_follow_the_wire_format(&topology, ranks);
    }
}

/// A plan whose agreed words the wire-format tests pin, and its descriptor.
fn wire_plan(
    topology: &Arc<MpiTopology<1>>,
    ranks: usize,
    engine: &mut CpuEngine,
) -> (MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>, Vec<u64>) {
    let shape = [2 * ranks, ranks.max(2)];
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        Ok(engine),
    )
    .expect("plan");
    let word = |value: usize| u64::try_from(value).expect("count fits u64");
    #[rustfmt::skip]
    let descriptor = vec![
        word(shape[0]), word(shape[1]), word(ranks), 0, 8, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0,
        TENFERRO_REVISION_TAG,
    ];
    (plan, descriptor)
}

/// The single-call header of `wire_plan`: schema, operation, `N`, `M` and the
/// descriptor length.
fn wire_header(operation: u64) -> Vec<u64> {
    vec![6, operation, 2, 1, 18]
}

const TIMING_BIT: u64 = 1 << 32;

/// The plan and preparation headers, the descriptor, and the headers of single
/// calls in both directions and modes, word for word.
fn single_call_words_follow_the_wire_format(topology: &Arc<MpiTopology<1>>, ranks: usize) {
    let mut engine = CpuEngine::serial();
    let extra = ExtraShape::scalar();
    take_agreed_words();
    let (plan, descriptor) = wire_plan(topology, ranks, &mut engine);
    let built = take_agreed_words();
    assert_eq!(plan.core.descriptor[..], descriptor[..]);
    // The input already has stage 0's layout, so the initial transition is
    // the identity and needs no local transpose plans or workspace.
    assert!(matches!(
        plan.core.initial_transition,
        StageTransition {
            forward: Transition::Identity,
            backward: Transition::Identity,
        }
    ));

    let zero = Complex::new(0.0, 0.0);
    let source = elem_array(
        plan.input_pencil(),
        &extra,
        Complex::new(1.0, 0.0),
        "source",
    );
    let mut destination = elem_array(plan.output_pencil(), &extra, zero, "destination");
    let mut restored = elem_array(plan.input_pencil(), &extra, zero, "restored");
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let mut carrier = plan.allocate_in_place().expect("carrier");
    let run = MpiFftRunOptions::default();
    let timed = MpiFftRunOptions {
        timing: true,
        overlap: false,
    };
    plan.forward_into(
        &source,
        &mut destination,
        &mut workspace,
        &timed,
        &mut engine,
    )
    .expect("forward");
    assert_eq!(take_agreed_words(), [wire_header(140 | TIMING_BIT), vec![]]);
    plan.inverse_into(
        &destination,
        &mut restored,
        &mut workspace,
        &run,
        &mut engine,
    )
    .expect("inverse");
    assert_eq!(take_agreed_words(), [wire_header(142), vec![]]);
    plan.forward_in_place(&mut carrier, &mut workspace, &run, &mut engine)
        .expect("forward in place");
    assert_eq!(take_agreed_words(), [wire_header(143), vec![]]);
    plan.inverse_in_place(&mut carrier, &mut workspace, &timed, &mut engine)
        .expect("inverse in place");
    assert_eq!(take_agreed_words(), [wire_header(145 | TIMING_BIT), vec![]]);
    stop_recording_words();
    // After the run headers, so that a header mutant fails on a run first:
    // `build_core`'s headers carry no run operation.
    assert_eq!(
        built,
        [wire_header(138), descriptor.clone(), wire_header(139)]
    );
}

/// Collection headers and run options, in a process of its own so that a
/// collection call is the first to send its words and validate its options.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn collection_words_and_options_follow_the_wire_format() {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("one-dimensional grid");
        let mut engine = CpuEngine::serial();
        let extra = ExtraShape::scalar();
        let (plan, descriptor) = wire_plan(&topology, ranks, &mut engine);
        take_agreed_words();

        let zero = Complex::new(0.0, 0.0);
        let sources = [1.0, 2.0].map(|value| {
            elem_array(
                plan.input_pencil(),
                &extra,
                Complex::new(value, 0.0),
                "source",
            )
        });
        let mut destinations =
            [(); 2].map(|()| elem_array(plan.output_pencil(), &extra, zero, "destination"));
        let restored = elem_array(plan.input_pencil(), &extra, zero, "restored");
        let mut workspace = plan.allocate_workspace().expect("workspace");
        let mut carriers = [(); 2].map(|()| plan.allocate_in_place().expect("carrier"));
        let run = MpiFftRunOptions::default();
        let timed = MpiFftRunOptions {
            timing: true,
            overlap: false,
        };
        plan.forward_many_into(
            &sources,
            &mut destinations,
            &mut workspace,
            &timed,
            &mut engine,
        )
        .expect("collection");
        let operation = 146 | TIMING_BIT;
        assert_eq!(
            take_agreed_words()[..3],
            [
                vec![6, operation, 2, 2, 1],
                wire_header(operation),
                descriptor.clone()
            ]
        );
        let mismatch = plan.inverse_many_into(
            &destinations,
            &mut [restored],
            &mut workspace,
            &run,
            &mut engine,
        );
        assert!(matches!(
            mismatch,
            Err(CollectionError::CountMismatch {
                sources: 2,
                destinations: 1
            })
        ));
        assert_eq!(take_agreed_words(), [vec![6, 147, 2, 1, 1]]);
        plan.forward_many_in_place(&mut carriers, &mut workspace, &run, &mut engine)
            .expect("collection in place");
        assert_eq!(
            take_agreed_words()[..2],
            [vec![6, 148, 2, 2, 1], wire_header(148)]
        );

        // A collection validates its run options after the descriptor, as member 0.
        let overlap = MpiFftRunOptions {
            timing: false,
            overlap: true,
        };
        for (result, expected) in [
            (
                plan.forward_many_into(
                    &sources,
                    &mut destinations,
                    &mut workspace,
                    &overlap,
                    &mut engine,
                ),
                "MpiFftRunOptions::overlap without point-to-point transitions",
            ),
            (
                plan.forward_many_in_place(&mut carriers, &mut workspace, &overlap, &mut engine),
                "MpiFftRunOptions::overlap with an in-place run",
            ),
        ] {
            match result {
                Err(CollectionError::Member {
                    index: 0,
                    error: MpiFftError::Unsupported(reason),
                }) => assert_eq!(reason, expected),
                other => panic!("collection overlap was not rejected as member 0: {other:?}"),
            }
        }
        stop_recording_words();
    }
}

/// The overlap path, in a subsection of its own: the run options it rejects,
/// the local stage failure that must still commit the transition's layout on
/// every rank, and the panic that proves the stage really ran inside the
/// transport callback.
fn overlap_runs_the_next_stage_inside_the_transport(
    topology: &Arc<MpiTopology<1>>,
    rank: i32,
    ranks: usize,
) {
    let extra = ExtraShape::scalar();
    let point_to_point = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    };
    let run = MpiFftRunOptions {
        overlap: true,
        ..MpiFftRunOptions::default()
    };
    // The trailing axis is decomposed and every rank owns data in both layouts,
    // so a two-axis route has a real point-to-point transition, and a plan that
    // selects the decomposed axis alone runs its only stage in the initial
    // transition's callback.
    let two_axis = [2 * ranks, ranks.max(2)];
    let one_axis = [ranks.max(2), 2 * ranks];
    let mut engine = CpuEngine::serial();
    let plan_of =
        |shape: [usize; 2], axes: Vec<isize>, layout: DistributedLayout, engine: &mut CpuEngine| {
            let options = FftnOptions::default().axes(axes);
            MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Pencil::new_default(Arc::clone(topology), shape).expect("pencil"),
                extra.clone(),
                &options,
                layout,
                Ok(engine),
            )
        };

    // Overlap is rejected before any write on a plan whose transitions are not
    // point-to-point, and on an in-place run whose carrier the transport itself
    // would be writing.
    let alltoallv = plan_of(
        two_axis,
        Vec::new(),
        DistributedLayout::default(),
        &mut engine,
    )
    .expect("collective plan");
    let source = elem_array(
        alltoallv.input_pencil(),
        &extra,
        Complex::new(1.5, -2.5),
        "source",
    );
    let mut destination = elem_array(
        alltoallv.output_pencil(),
        &extra,
        Complex::new(9.0, 9.0),
        "destination",
    );
    let untouched = destination.as_slice().to_vec();
    let mut workspace = alltoallv.allocate_workspace().expect("workspace");
    match alltoallv.forward_into(&source, &mut destination, &mut workspace, &run, &mut engine) {
        Err(MpiFftError::Unsupported(reason)) => {
            assert_eq!(
                reason,
                "MpiFftRunOptions::overlap without point-to-point transitions"
            )
        }
        other => panic!("overlap was accepted without point-to-point transitions: {other:?}"),
    }
    assert_eq!(
        destination.as_slice(),
        untouched.as_slice(),
        "the rejected run wrote its destination"
    );
    let mut carrier = alltoallv.allocate_in_place().expect("carrier");
    let mut in_place_workspace = alltoallv
        .allocate_in_place_workspace()
        .expect("in-place workspace");
    match alltoallv.forward_in_place(&mut carrier, &mut in_place_workspace, &run, &mut engine) {
        Err(MpiFftError::Unsupported(reason)) => {
            assert_eq!(reason, "MpiFftRunOptions::overlap with an in-place run")
        }
        other => panic!("overlap was accepted for an in-place run: {other:?}"),
    }
    assert!(
        carrier.view().is_ok(),
        "the rejected in-place run poisoned its carrier"
    );

    // A local stage failure inside an overlapped transition is agreed like any
    // other: the rejecting rank keeps its own error, the peers report the shared
    // failure, and the transition still commits its layout on every rank, so the
    // next overlapped run works instead of failing the transport preflight.
    let one = plan_of(one_axis, vec![1], point_to_point, &mut engine).expect("point-to-point plan");
    let source = elem_array(one.input_pencil(), &extra, Complex::new(0.5, 1.5), "source");
    let original = source.as_slice().to_vec();
    let zero = Complex::new(0.0, 0.0);
    let mut expected = elem_array(one.output_pencil(), &extra, zero, "expected");
    let mut workspace = one.allocate_workspace().expect("workspace");
    let plain = MpiFftRunOptions {
        timing: true,
        ..MpiFftRunOptions::default()
    };
    let timed_overlap = MpiFftRunOptions {
        overlap: true,
        ..plain
    };
    let report = one
        .forward_into(&source, &mut expected, &mut workspace, &plain, &mut engine)
        .expect("the plan runs without overlap");
    let plain_timing = report.timing.expect("the plain run is timed");
    let mut failed = elem_array(one.output_pencil(), &extra, zero, "failed");
    inject_stage_and_expect(rank, "overlapped stage failure", || {
        one.forward_into(
            &source,
            &mut failed,
            &mut workspace,
            &timed_overlap,
            &mut engine,
        )
    });
    let mut overlapped = elem_array(one.output_pencil(), &extra, zero, "overlapped");
    let report = one
        .forward_into(
            &source,
            &mut overlapped,
            &mut workspace,
            &timed_overlap,
            &mut engine,
        )
        .expect("a failed overlapped run leaves the plan and workspace usable");
    assert_eq!(
        overlapped.as_slice(),
        expected.as_slice(),
        "overlap changed the forward numerics"
    );
    assert_eq!(
        source.as_slice(),
        original.as_slice(),
        "an out-of-place overlapped run modified its source"
    );
    let overlapped_timing = report.timing.expect("the overlapped run is timed");
    assert_eq!(overlapped_timing.stages.len(), 1, "one route stage");
    assert_eq!(overlapped_timing.stages[0].fft_calls, 1, "one FFT phase");
    assert_eq!(
        overlapped_timing.stages[0].transition_calls, plain_timing.stages[0].transition_calls,
        "the overlapped run reports the same transition slot as the plain run"
    );
    if overlapped_timing.stages[0].transition_calls > 0 {
        // The transport's callback API reports no per-phase communication
        // timings, so an overlapped transition adds nothing here, while its
        // wall time still lands in the slot.
        assert_eq!(
            overlapped_timing.stages[0].communication,
            pencil_array::TransposeTiming::default(),
            "an overlapped transition reports no phase timings"
        );
        let slot = overlapped_timing.stages[0];
        assert_eq!(slot.total, slot.fft + slot.transpose);
        assert!(slot.total <= overlapped_timing.total);
    }

    // The injected panic fires only in a stage that runs inside a transport
    // callback, so a run that returns normally here never reached one. The
    // panicking rank resumes unwinding after its sends were drained and every
    // peer returns the typed peer error instead of entering the next collective.
    if ranks > 1 {
        let mut workspace = one.allocate_workspace().expect("workspace");
        let mut panicking = elem_array(one.output_pencil(), &extra, zero, "panicking destination");
        if rank == 0 {
            inject_overlap_panic();
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            one.forward_into(&source, &mut panicking, &mut workspace, &run, &mut engine)
        }));
        match (rank, outcome) {
            (0, Err(_)) => {}
            (0, Ok(result)) => {
                panic!("the overlapped callback never ran on the panicking rank: {result:?}")
            }
            (_, Err(payload)) => std::panic::resume_unwind(payload),
            (_, Ok(Err(MpiFftError::PeerPanicked))) => {}
            (_, Ok(other)) => panic!("a peer of the panicking rank returned {other:?}"),
        }
        // A fresh plan and workspace run afterwards, so the panicking
        // transition left no unfinished request behind.
        let fresh = plan_of(one_axis, vec![1], point_to_point, &mut engine).expect("fresh plan");
        let mut workspace = fresh.allocate_workspace().expect("fresh workspace");
        let mut again = elem_array(fresh.output_pencil(), &extra, zero, "fresh destination");
        fresh
            .forward_into(&source, &mut again, &mut workspace, &run, &mut engine)
            .expect("a fresh overlapped plan runs after the panic");
        assert_eq!(
            again.as_slice(),
            expected.as_slice(),
            "the run after the panic computed a different spectrum"
        );
    }
}

/// Collections over the unified plan: the header that rejects a mixed single
/// and collection call, a member only one rank rejects, and an injected mid-run
/// failure at the second member with the carrier states that follow.
fn collections_are_indexed(topology: &Arc<MpiTopology<1>>, rank: i32, ranks: usize) {
    let mut engine = CpuEngine::serial();
    const MEMBERS: usize = 3;
    let extra = ExtraShape::scalar();
    let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
        Pencil::new_default(Arc::clone(topology), [2 * ranks.max(2), 4]).expect("pencil"),
        extra.clone(),
        &FftnOptions::default(),
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: false,
        },
        Ok(&mut engine),
    )
    .expect("point-to-point plan");
    let run = MpiFftRunOptions::default();
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let zero = Complex::new(0.0, 0.0);
    let sources = (0..MEMBERS)
        .map(|member| {
            elem_array(
                plan.input_pencil(),
                &extra,
                Complex::new(member as f64 + 1.0, 0.0),
                "source",
            )
        })
        .collect::<Vec<_>>();
    let mut destinations = (0..MEMBERS)
        .map(|_| elem_array(plan.output_pencil(), &extra, zero, "destination"))
        .collect::<Vec<_>>();

    // Rank 0 enters the single call while its peers enter the collection. The
    // distinct operation word rejects the mixed call instead of half running it.
    if ranks > 1 {
        if rank == 0 {
            assert_descriptor_mismatch(plan.forward_into(
                &sources[0],
                &mut destinations[0],
                &mut workspace,
                &run,
                &mut engine,
            ));
        } else {
            assert!(matches!(
                plan.forward_many_into(
                    &sources,
                    &mut destinations,
                    &mut workspace,
                    &run,
                    &mut engine
                ),
                Err(CollectionError::HeaderMismatch)
            ));
        }
        for destination in &destinations {
            assert!(
                destination.as_slice().iter().all(|value| value == &zero),
                "a rejected mixed call writes nothing"
            );
        }
    }

    // Only rank 0 rejects the second member's extra shape. Both sides report
    // the same index, and the arrays stay untouched.
    let rejected = elem_array(
        plan.output_pencil(),
        &ExtraShape::new(vec![3]).expect("extra"),
        Complex::new(7.0, 0.0),
        "rejected member",
    );
    let member = elem_array(plan.output_pencil(), &extra, zero, "member");
    let good = if rank == 0 {
        std::mem::replace(&mut destinations[1], rejected)
    } else {
        std::mem::replace(&mut destinations[1], member)
    };
    match plan.forward_many_into(
        &sources,
        &mut destinations,
        &mut workspace,
        &run,
        &mut engine,
    ) {
        Err(CollectionError::Member { index: 1, error }) => {
            assert_eq!(rank, 0, "only the rejecting rank keeps its own error");
            assert!(matches!(
                error,
                MpiFftError::Fft(FftError::ExtraShapeMismatch)
            ));
        }
        Err(CollectionError::PeerPreflight { index: 1 }) => {
            assert_ne!(rank, 0, "peers report the peer preflight");
        }
        other => panic!("unexpected asymmetric preflight result: {other:?}"),
    }
    destinations[1] = good;

    // The in-place collection commits the members before the injected failure,
    // poisons the failing one, and leaves the later one untouched.
    let fill_carrier = |val: Complex<f64>| {
        let mut c = plan.allocate_in_place().expect("carrier");
        c.view_mut().expect("input view").as_mut_slice().fill(val);
        c
    };
    let mut carriers: Vec<_> = (0..MEMBERS)
        .map(|m| fill_carrier(Complex::new(m as f64 + 1.0, 0.0)))
        .collect();
    let mut reference = fill_carrier(Complex::new(1.0, 0.0));
    let mut in_place_workspace = plan.allocate_in_place_workspace().expect("workspace");
    plan.forward_in_place(&mut reference, &mut in_place_workspace, &run, &mut engine)
        .expect("single reference run");
    let last_before = carriers[2].view().expect("input view").as_slice().to_vec();
    if rank == 0 {
        super::collections::inject_member_failure(1);
    }
    match plan.forward_many_in_place(&mut carriers, &mut in_place_workspace, &run, &mut engine) {
        Err(CollectionError::Member { index: 1, error }) => {
            expect_rank_zero_failure::<()>(Err(error), rank, "injected collection member");
        }
        other => panic!("unexpected injected collection failure: {other:?}"),
    }
    assert_eq!(
        carriers[0].view().expect("committed view").as_slice(),
        reference.view().expect("reference view").as_slice(),
        "the member before the failure is committed"
    );
    assert_carrier_poisoned(&carriers[1]);
    assert_eq!(
        carriers[2].view().expect("untouched view").as_slice(),
        last_before.as_slice(),
        "the member after the failure is untouched"
    );

    // The poisoned carrier is rejected by the collection's own preflight, which
    // keeps the single API's poison contract.
    assert!(matches!(
        plan.forward_many_in_place(
            &mut carriers[1..],
            &mut in_place_workspace,
            &run,
            &mut engine
        ),
        Err(CollectionError::Member {
            index: 0,
            error: MpiFftError::InvalidCarrierState
        })
    ));
    assert_eq!(
        carriers[2].view().expect("untouched view").as_slice(),
        last_before.as_slice(),
        "a rejected collection writes nothing"
    );
}

fn real_same_failures_are_agreed(topology: &Arc<MpiTopology<1>>, rank: i32) {
    let mut engine = CpuEngine::serial();
    use crate::{DhtnOptions, R2rnOptions};

    let input =
        Pencil::new_default(Arc::clone(topology), [4, 3 * topology.process_grid()[0]]).unwrap();
    let extra = ExtraShape::scalar();
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: false,
    };
    type Plan = MpiFftPlan<f64, f64, 2, 1>;
    let run = MpiFftRunOptions::default();
    for plan in [
        Plan::r2rn(
            Arc::clone(&input),
            extra.clone(),
            &R2rnOptions::default(),
            layout,
            Ok(&mut engine),
        )
        .unwrap(),
        Plan::dhtn(
            input,
            extra,
            &DhtnOptions::default(),
            layout,
            Ok(&mut engine),
        )
        .unwrap(),
    ] {
        let mut ws = plan.allocate_in_place_workspace().unwrap();
        let mut carrier = plan.allocate_in_place().unwrap();
        inject_stage_and_expect(rank, "real-same stage", || {
            plan.forward_in_place(&mut carrier, &mut ws, &run, &mut engine)
        });
        assert_carrier_poisoned(&carrier);
        let mut fresh = plan.allocate_in_place().unwrap();
        plan.forward_in_place(&mut fresh, &mut ws, &run, &mut engine)
            .unwrap();
        inject_stage_and_expect(rank, "real-same inverse", || {
            plan.inverse_in_place(&mut fresh, &mut ws, &run, &mut engine)
        });
        assert_carrier_poisoned(&fresh);
    }
}

fn elem_array<T: Clone, const N: usize, const M: usize>(
    pencil: &Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    value: T,
    label: &str,
) -> PencilArray<T, N, M> {
    PencilArray::from_elem(Arc::clone(pencil), extra.clone(), value).expect(label)
}

fn assert_carrier_poisoned<T, const N: usize, const M: usize>(
    carrier: &MpiFftInPlaceArray<T, N, M>,
) {
    assert!(
        matches!(carrier.view(), Err(MpiFftError::InvalidCarrierState)),
        "the carrier is poisoned on every rank"
    );
}

fn assert_descriptor_mismatch<T>(result: Result<T, MpiFftError>) {
    match result {
        Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
        Err(error) => panic!("expected descriptor mismatch, got Err({error:?})"),
        Ok(_) => panic!("expected descriptor mismatch, got Ok"),
    }
}

fn inject_stage_and_expect<T: std::fmt::Debug>(
    rank: i32,
    case: &str,
    op: impl FnOnce() -> Result<T, MpiFftError>,
) {
    if rank == 0 {
        inject_stage_failure();
    }
    expect_rank_zero_failure(op(), rank, case);
}

fn inject_and_recover<T: std::fmt::Debug>(
    rank: i32,
    case: &str,
    mut op: impl FnMut() -> Result<T, MpiFftError>,
) {
    inject_stage_and_expect(rank, case, &mut op);
    op().unwrap_or_else(|e| panic!("a failed {case} leaves the plan usable: {e:?}"));
}

/// Asserts the agreed outcome of a failure injected on rank 0 alone.
fn expect_rank_zero_failure<T: std::fmt::Debug>(
    result: Result<T, MpiFftError>,
    rank: i32,
    case: &str,
) {
    match result {
        Err(MpiFftError::Fft(FftError::PreparationFailed)) => {
            assert_eq!(
                rank, 0,
                "{case}: only the injected rank keeps the local error"
            );
        }
        Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed)) => {
            assert_ne!(
                rank, 0,
                "{case}: peers see the collective precondition failure"
            );
        }
        other => panic!("{case}: unexpected result {other:?}"),
    }
}

/// The real plans keep the two-phase agreement: one rank's preparation
/// failure, and one rank's local stage failure on either side of the type
/// change or of the C2R boundary agreement, fail every rank with the same
/// split of errors, and the plan and workspace stay usable.
fn real_local_failures_are_agreed(topology: &Arc<MpiTopology<1>>, rank: i32) {
    let ranks = topology.process_grid()[0];
    let extra = ExtraShape::scalar();
    let run = MpiFftRunOptions::default();
    // The real axis is the decomposed last axis, so the R2C real data moves
    // before the boundary and every route has transverse stages.
    let real_shape = [4, 3, 2 * ranks];
    let complex_shape = [4, 3, ranks + 1];
    let mut engine = CpuEngine::serial();
    let r2c = |options: &FftnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
            Pencil::new_default(Arc::clone(topology), real_shape).expect("pencil"),
            extra.clone(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
    };
    let c2r = |options: &FftnOptions, engine: &mut CpuEngine| {
        MpiFftPlan::<Complex<f64>, f64, 3, 1>::irfftn(
            Pencil::new_default(Arc::clone(topology), complex_shape).expect("pencil"),
            extra.clone(),
            options,
            DistributedLayout::default(),
            Ok(engine),
        )
    };
    let full = FftnOptions::default().shape(Some(real_shape.to_vec()));
    // Only the real axis: the boundary is the only local call, after the
    // C2R boundary agreement.
    let only_real = FftnOptions::default()
        .axes(vec![2])
        .shape(Some(vec![2 * ranks]));

    let check_prep = |case: &str, op: &mut dyn FnMut() -> Result<(), MpiFftError>| {
        if rank == 0 {
            inject_prepare_failure();
        }
        expect_rank_zero_failure(op(), rank, case);
    };
    check_prep("R2C preparation", &mut || {
        r2c(&FftnOptions::default(), &mut engine).map(|_| ())
    });
    check_prep("C2R preparation", &mut || {
        c2r(&full, &mut engine).map(|_| ())
    });

    let assert_ones = |arr: &PencilArray<f64, 3, 1>| {
        assert!(arr.as_slice().iter().all(|v| (v - 1.0).abs() < 1e-12));
    };
    let zero = Complex::new(0.0, 0.0);

    let plan = r2c(&FftnOptions::default(), &mut engine).expect("R2C plan");
    let mut workspace = plan.allocate_workspace().expect("workspace");
    let source = elem_array(plan.input_pencil(), &extra, 1.0, "source");
    let mut spectrum = elem_array(plan.output_pencil(), &extra, zero, "spectrum");
    let mut restored = elem_array(plan.input_pencil(), &extra, 0.0, "restored");
    for _ in 0..2 {
        inject_and_recover(rank, "R2C forward", || {
            plan.forward_into(&source, &mut spectrum, &mut workspace, &run, &mut engine)
        });
        inject_and_recover(rank, "R2C inverse", || {
            plan.inverse_into(&spectrum, &mut restored, &mut workspace, &run, &mut engine)
        });
        assert_ones(&restored);
    }

    for options in [full, only_real] {
        let plan = c2r(&options, &mut engine).expect("C2R plan");
        let mut workspace = plan.allocate_workspace().expect("workspace");
        let mut real = elem_array(plan.output_pencil(), &extra, 1.0, "real");
        let mut half = elem_array(plan.input_pencil(), &extra, zero, "half spectrum");
        plan.inverse_into(&real, &mut half, &mut workspace, &run, &mut engine)
            .expect("R2C direction of the C2R plan");
        inject_and_recover(rank, "C2R forward", || {
            plan.forward_into(&half, &mut real, &mut workspace, &run, &mut engine)
        });
        assert_ones(&real);
        inject_and_recover(rank, "C2R inverse", || {
            plan.inverse_into(&real, &mut half, &mut workspace, &run, &mut engine)
        });
    }
}

/// Direct `run_c2c_stage` (`route_kernel::fft_stage_op`) check against exact 1-D DFT/IDFT values
/// on asymmetric complex lines (both split and in-place, forward and inverse).
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn c2c_stage_op_runs_forward_and_inverse_fourier() {
    on_world(|_, topology| {
        let ranks = topology.process_grid()[0];
        let pencil = Pencil::<2, 1>::new_default(Arc::clone(topology), [4, 2 * ranks])
            .expect("c2c stage pencil");
        let fold = Fold::new(pencil.as_ref(), 0, 1).expect("fold");
        let stage = UnifiedStage {
            fold,
            input: Arc::clone(&pencil),
            output: Arc::clone(&pencil),
        };
        let len = fold.len().expect("fold len");
        let input: Vec<Complex<f64>> = (0..len)
            .map(|i| Complex::new((i as f64 + 1.0) * 0.75, -((i % 5) as f64) + 0.5))
            .collect();
        let mut engine = CpuEngine::serial();
        let mut executor = FftExecutor::default();
        let mut exec = LocalExec::new(&mut executor, &mut engine);

        let mut fwd = vec![Complex::new(0.0, 0.0); len];
        run_c2c_stage(
            &mut exec,
            &stage,
            RunDirection::Forward,
            FftNorm::Backward,
            same_type::StageBuffers::Split(&input, &mut fwd),
        )
        .expect("forward c2c stage");

        let [lead, n, trail] = fold.dims;
        for q in 0..trail {
            for p in 0..lead {
                for k in 0..n {
                    let mut sum = Complex::new(0.0, 0.0);
                    for j in 0..n {
                        let angle = -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                        let w = Complex::new(angle.cos(), angle.sin());
                        sum += input[p + j * lead + q * (lead * n)] * w;
                    }
                    let got = fwd[p + k * lead + q * (lead * n)];
                    assert!(
                        (got - sum).norm() < 1e-11,
                        "forward mismatch at ({p},{k},{q}): got {got:?}, expected {sum:?}"
                    );
                }
            }
        }

        let mut inv = fwd.clone();
        run_c2c_stage(
            &mut exec,
            &stage,
            RunDirection::Inverse,
            FftNorm::Backward,
            same_type::StageBuffers::InPlace(&mut inv),
        )
        .expect("inverse c2c stage");
        for (i, (got, expected)) in inv.iter().zip(&input).enumerate() {
            assert!(
                (*got - *expected).norm() < 1e-11,
                "inverse mismatch at {i}: got {got:?}, expected {expected:?}"
            );
        }
    });
}

/// Direct `run_transition` (`StorageRun.moveBuf`) check across `Transition::Identity`,
/// `Transition::Local` (`fused_copy`), and distributed `Transition::{AllToAllv, PointToPoint}`
/// under both multi-batch serial unpack (`peer_transfer_slice`, `batch_block_bounds`,
/// `copy_region`) and single-batch parallel slab-split unpack (`select_slab_split`,
/// `packed_walk_strides`, `slab_walk`).
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn run_transition_moves_identity_local_and_distributed_buffers() {
    use pencil_array::{
        AllToAllvTransposePlan, AxisPermutation, LocalTransposePlan, PointToPointTransposePlan,
    };
    use tenferro_cpu::Pool;

    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let (universe, provided) =
        mpi::initialize_with_threading(mpi::Threading::Funneled).expect("MPI funneled init");
    assert!(provided >= mpi::Threading::Funneled);
    {
        let world = universe.world();
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("1D topology");
        let mut serial = CpuEngine::serial();
        let pool = Pool::builder().threads(2).build().expect("2-thread pool");
        let mut team = CpuEngine::try_new(pool).expect("team engine");
        let run = MpiFftRunOptions::default();

        fn for_each_3d(p: &Pencil<3, 1>, mut f: impl FnMut([usize; 3])) {
            let [r0, r1, r2] = p.local_ranges().clone();
            for i0 in r0 {
                for i1 in r1.clone() {
                    for i2 in r2.clone() {
                        f([i0, i1, i2]);
                    }
                }
            }
        }
        fn for_each_2d(p: &Pencil<2, 1>, mut f: impl FnMut([usize; 2])) {
            let [r0, r1] = p.local_ranges().clone();
            for i0 in r0 {
                for i1 in r1.clone() {
                    f([i0, i1]);
                }
            }
        }

        // 1. Identity and Local transitions on 3D pencil with extra shape [2].
        {
            let shape = [4, 6, 4 * ranks];
            let extra = ExtraShape::new([2]).expect("extra");
            let src_p =
                Pencil::<3, 1>::new_default(Arc::clone(&topology), shape).expect("src pencil");
            let perm = AxisPermutation::new([2, 0, 1]).expect("perm");
            let local_p = src_p.with_permutation(perm).expect("local perm pencil");
            let pencils = registered_pencils([&src_p, &local_p].into_iter()).expect("reg");
            let mut array = ManyPencilArray::<Complex<f64>, 3, 1>::from_elem(
                pencils,
                0,
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("many");
            let fill_val = |e: usize, g: [usize; 3]| {
                Complex::new(
                    (e * 1000 + g[0] * 100 + g[1] * 10 + g[2]) as f64,
                    -((g[0] + 2 * g[1] + 3 * g[2]) as f64),
                )
            };
            {
                let mut v = array.active_view_mut().expect("active mut");
                for_each_3d(&src_p, |g| {
                    for e in 0..2 {
                        *v.get_global_mut(&[e], g).expect("owned") = fill_val(e, g);
                    }
                });
            }
            let before = array.active_view().expect("before").as_slice().to_vec();
            let mut ws = TransposeWorkspace::from_vecs(
                vec![Complex::new(0.0, 0.0); src_p.local_len() * 2],
                Vec::new(),
            );
            let mut outcome = StageOutcome::<3>::new(run);
            run_transition(
                &mut outcome,
                &Transition::Identity,
                &mut array,
                &mut ws,
                None,
                &mut serial,
            )
            .expect("identity transition");
            assert_eq!(array.active_view().expect("after id").as_slice(), &before);

            let local_plan = LocalTransposePlan::new(Arc::clone(&src_p), Arc::clone(&local_p))
                .expect("local plan");
            run_transition(
                &mut outcome,
                &Transition::Local(local_plan),
                &mut array,
                &mut ws,
                None,
                &mut serial,
            )
            .expect("local transition");
            let view = array.active_view().expect("after local");
            assert!(view.pencil().same_layout(local_p.as_ref()));
            for_each_3d(&local_p, |g| {
                for e in 0..2 {
                    assert_eq!(
                        *view.get_global(&[e], g).expect("owned after local"),
                        fill_val(e, g)
                    );
                }
            });
        }

        // 2. Distributed AllToAllv and PointToPoint multi-batch serial transitions.
        {
            let shape = [2 * ranks.max(2), 5, 2 * ranks];
            let extra = ExtraShape::new([2]).expect("extra");
            let src_p = Pencil::<3, 1>::new_default(Arc::clone(&topology), shape).expect("src");
            let dst_p = Pencil::<3, 1>::new_permuted(
                Arc::clone(&topology),
                shape,
                [0],
                AxisPermutation::new([2, 0, 1]).expect("perm"),
            )
            .expect("dst");
            let all = AllToAllvTransposePlan::new(Arc::clone(&src_p), Arc::clone(&dst_p))
                .expect("alltoallv");
            let p2p = PointToPointTransposePlan::new(Arc::clone(&src_p), Arc::clone(&dst_p))
                .expect("p2p");
            let fill_val = |e: usize, g: [usize; 3]| {
                Complex::new(
                    (e * 10000 + g[0] * 100 + g[1] * 10 + g[2]) as f64,
                    (g[2] as f64) - (g[0] as f64),
                )
            };
            for transition in [Transition::AllToAllv(all), Transition::PointToPoint(p2p)] {
                let pencils = registered_pencils([&src_p, &dst_p].into_iter()).expect("reg");
                let mut array = ManyPencilArray::<Complex<f64>, 3, 1>::from_elem(
                    pencils,
                    0,
                    extra.clone(),
                    Complex::new(0.0, 0.0),
                )
                .expect("many");
                {
                    let mut v = array.active_view_mut().expect("active mut");
                    for_each_3d(&src_p, |g| {
                        for e in 0..2 {
                            *v.get_global_mut(&[e], g).expect("owned") = fill_val(e, g);
                        }
                    });
                }
                let cap = src_p.local_len().max(dst_p.local_len()) * 2;
                let mut ws = TransposeWorkspace::from_vecs(
                    vec![Complex::new(0.0, 0.0); cap],
                    vec![Complex::new(0.0, 0.0); cap],
                );
                let mut outcome = StageOutcome::<3>::new(run);
                run_transition(
                    &mut outcome,
                    &transition,
                    &mut array,
                    &mut ws,
                    None,
                    &mut serial,
                )
                .expect("distributed multi-batch transition");
                let view = array.active_view().expect("after dist");
                assert!(view.pencil().same_layout(dst_p.as_ref()));
                for_each_3d(&dst_p, |g| {
                    for e in 0..2 {
                        assert_eq!(
                            *view.get_global(&[e], g).expect("owned after dist"),
                            fill_val(e, g)
                        );
                    }
                });
            }
        }

        // 3. Distributed single-batch parallel slab-split transition (34816 elements/peer >= 32768).
        {
            let shape = [256 * ranks, 136 * ranks];
            let extra = ExtraShape::scalar();
            let src_p = Pencil::<2, 1>::new_default(Arc::clone(&topology), shape).expect("src");
            let dst_p = Pencil::<2, 1>::new_permuted(
                Arc::clone(&topology),
                shape,
                [0],
                AxisPermutation::new([1, 0]).expect("perm"),
            )
            .expect("dst");
            let all = AllToAllvTransposePlan::new(Arc::clone(&src_p), Arc::clone(&dst_p))
                .expect("alltoallv");
            let pencils = registered_pencils([&src_p, &dst_p].into_iter()).expect("reg");
            let mut array = ManyPencilArray::<Complex<f64>, 2, 1>::from_elem(
                pencils,
                0,
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("many");
            let fill_val =
                |g: [usize; 2]| Complex::new((g[0] * 1024 + g[1]) as f64, (g[1] as f64) * 0.5);
            {
                let mut v = array.active_view_mut().expect("active mut");
                for_each_2d(&src_p, |g| {
                    *v.get_global_mut(&[], g).expect("owned") = fill_val(g);
                });
            }
            let cap = src_p.local_len().max(dst_p.local_len());
            let mut ws = TransposeWorkspace::from_vecs(
                vec![Complex::new(0.0, 0.0); cap],
                vec![Complex::new(0.0, 0.0); cap],
            );
            let mut outcome = StageOutcome::<2>::new(run);
            run_transition(
                &mut outcome,
                &Transition::AllToAllv(all),
                &mut array,
                &mut ws,
                None,
                &mut team,
            )
            .expect("distributed parallel slab-split transition");
            let view = array.active_view().expect("after parallel dist");
            assert!(view.pencil().same_layout(dst_p.as_ref()));
            for_each_2d(&dst_p, |g| {
                assert_eq!(
                    *view.get_global(&[], g).expect("owned after parallel"),
                    fill_val(g)
                );
            });
        }

        // 4. Local parallel transitions via 2-thread team:
        //    (a) single-batch outer-axis slab split (`FusedPlan::copy_single` -> `fused_copy_block`,
        //        local_len = 256 * 136 = 34816 >= 2 * 16384 per rank), and
        //    (b) multi-batch parallel chunks (`FusedPlan::copy` -> `fused_copy`,
        //        4 batches * 64 * 136 = 34816 >= 2 * 16384 per rank).
        {
            let shape = [256, 136 * ranks];
            let extra = ExtraShape::scalar();
            let src_p = Pencil::<2, 1>::new_default(Arc::clone(&topology), shape).expect("src");
            let dst_p = src_p
                .with_permutation(AxisPermutation::new([1, 0]).expect("perm"))
                .expect("dst");
            let local_plan =
                LocalTransposePlan::new(Arc::clone(&src_p), Arc::clone(&dst_p)).expect("local");
            let pencils = registered_pencils([&src_p, &dst_p].into_iter()).expect("reg");
            let mut array = ManyPencilArray::<Complex<f64>, 2, 1>::from_elem(
                pencils,
                0,
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("many");
            let fill_val =
                |g: [usize; 2]| Complex::new((g[0] * 2048 + g[1]) as f64, -(g[0] as f64) * 0.25);
            {
                let mut v = array.active_view_mut().expect("active mut");
                for_each_2d(&src_p, |g| {
                    *v.get_global_mut(&[], g).expect("owned") = fill_val(g);
                });
            }
            let mut ws = TransposeWorkspace::from_vecs(
                vec![Complex::new(0.0, 0.0); src_p.local_len()],
                Vec::new(),
            );
            let mut outcome = StageOutcome::<2>::new(run);
            run_transition(
                &mut outcome,
                &Transition::Local(local_plan),
                &mut array,
                &mut ws,
                None,
                &mut team,
            )
            .expect("local single-batch parallel transition");
            let view = array
                .active_view()
                .expect("after local single-batch parallel");
            assert!(view.pencil().same_layout(dst_p.as_ref()));
            for_each_2d(&dst_p, |g| {
                assert_eq!(
                    *view
                        .get_global(&[], g)
                        .expect("owned after local single-batch parallel"),
                    fill_val(g)
                );
            });
        }
        {
            let shape = [64, 136 * ranks];
            let extra = ExtraShape::new([4]).expect("extra");
            let src_p = Pencil::<2, 1>::new_default(Arc::clone(&topology), shape).expect("src");
            let dst_p = src_p
                .with_permutation(AxisPermutation::new([1, 0]).expect("perm"))
                .expect("dst");
            let local_plan =
                LocalTransposePlan::new(Arc::clone(&src_p), Arc::clone(&dst_p)).expect("local");
            let pencils = registered_pencils([&src_p, &dst_p].into_iter()).expect("reg");
            let mut array = ManyPencilArray::<Complex<f64>, 2, 1>::from_elem(
                pencils,
                0,
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("many");
            let fill_val = |e: usize, g: [usize; 2]| {
                Complex::new(
                    (e * 100_000 + g[0] * 1024 + g[1]) as f64,
                    (g[1] as f64) * 0.5 - (e as f64),
                )
            };
            {
                let mut v = array.active_view_mut().expect("active mut");
                for_each_2d(&src_p, |g| {
                    for e in 0..4 {
                        *v.get_global_mut(&[e], g).expect("owned") = fill_val(e, g);
                    }
                });
            }
            let mut ws = TransposeWorkspace::from_vecs(
                vec![Complex::new(0.0, 0.0); src_p.local_len() * 4],
                Vec::new(),
            );
            let mut outcome = StageOutcome::<2>::new(run);
            run_transition(
                &mut outcome,
                &Transition::Local(local_plan),
                &mut array,
                &mut ws,
                None,
                &mut team,
            )
            .expect("local multi-batch parallel transition");
            let view = array
                .active_view()
                .expect("after local multi-batch parallel");
            assert!(view.pencil().same_layout(dst_p.as_ref()));
            for_each_2d(&dst_p, |g| {
                for e in 0..4 {
                    assert_eq!(
                        *view
                            .get_global(&[e], g)
                            .expect("owned after local multi-batch parallel"),
                        fill_val(e, g)
                    );
                }
            });
        }
    }
    drop(universe);
}

fn on_world_funneled(
    check: impl FnOnce(
        &mpi::topology::SimpleCommunicator,
        &Arc<MpiTopology<1>>,
        &mut CpuEngine,
        &mut CpuEngine,
    ),
) {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let (universe, provided) =
        mpi::initialize_with_threading(mpi::Threading::Funneled).expect("MPI funneled init");
    assert!(provided >= mpi::Threading::Funneled);
    {
        let world = universe.world();
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("1D topology");
        let mut serial = CpuEngine::serial();
        let pool = tenferro_cpu::Pool::builder()
            .threads(2)
            .build()
            .expect("2-thread pool");
        let mut team = CpuEngine::try_new(pool).expect("team engine");
        check(&world, &topology, &mut serial, &mut team);
    }
    drop(universe);
}

fn route_for_each_2d(p: &Pencil<2, 1>, mut f: impl FnMut([usize; 2])) {
    let [r0, r1] = p.local_ranges().clone();
    for i0 in r0 {
        for i1 in r1.clone() {
            f([i0, i1]);
        }
    }
}

fn route_for_each_3d(p: &Pencil<3, 1>, mut f: impl FnMut([usize; 3])) {
    let [r0, r1, r2] = p.local_ranges().clone();
    for i0 in r0 {
        for i1 in r1.clone() {
            for i2 in r2.clone() {
                f([i0, i1, i2]);
            }
        }
    }
}

/// Exact 2-D DFT of two asymmetric impulses `c0 * delta(p) + c1 * delta(q)` on `shape`.
fn two_impulse_dft_2d(
    shape: [usize; 2],
    g: [usize; 2],
    p: [usize; 2],
    c0: Complex<f64>,
    q: [usize; 2],
    c1: Complex<f64>,
    sign: f64,
) -> Complex<f64> {
    let phase = |pos: [usize; 2]| {
        let a0 = sign * 2.0 * std::f64::consts::PI * (pos[0] * g[0]) as f64 / shape[0] as f64;
        let a1 = sign * 2.0 * std::f64::consts::PI * (pos[1] * g[1]) as f64 / shape[1] as f64;
        Complex::new((a0 + a1).cos(), (a0 + a1).sin())
    };
    c0 * phase(p) + c1 * phase(q)
}

/// Same-type forward route execution (`MpiFftPlan::{execute_into, forward_into}`): calls ONLY
/// `forward_into`, exercising 2-D C2C multi-batch DFT oracle, 3-D serial multi-batch (`fused_copy`)
/// and 2-thread single-batch (`fused_copy_block`) local transitions, 2-D 2-thread distributed slab
/// split (`select_slab_split`, `packed_walk_strides`, `slab_walk`), 2-D DCT-II (`effective_kind`),
/// and the empty-batch `[isize::MAX + 1, 1]` no-write path (`fold_len == 0` where
/// `fold_strides` would overflow `isize`).
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn same_type_route_execution_follows_run_action() {
    on_world_funneled(|_, topology, serial, team| {
        let ranks = topology.process_grid()[0];
        let run = MpiFftRunOptions::default();

        // 1. 2-D C2C multi-batch forward_into against exact 2-D DFT oracle.
        {
            let shape = [4, 2 * ranks.max(2)];
            let extra = ExtraShape::new([2]).expect("extra");
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("input");
            let c2c = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("fftn plan");
            let mut ws = c2c.allocate_workspace().expect("ws");
            let val = |e: usize, g: [usize; 2]| {
                Complex::new(
                    (e as f64 + 1.0) * ((g[0] as f64 + 1.0) * 0.5 - (g[1] as f64) * 0.25),
                    (g[0] as f64) * 0.3 + (g[1] as f64 + 1.0) * 0.1 - (e as f64) * 0.2,
                )
            };
            let mut src =
                PencilArray::from_elem(Arc::clone(&input), extra.clone(), Complex::new(0.0, 0.0))
                    .expect("src");
            route_for_each_2d(&input, |g| {
                for e in 0..2 {
                    *src.get_global_mut(&[e], g).expect("owned") = val(e, g);
                }
            });
            let mut dst = PencilArray::from_elem(
                Arc::clone(c2c.output_pencil()),
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("dst");
            c2c.forward_into(&src, &mut dst, &mut ws, &run, &mut *serial)
                .expect("fftn forward_into");
            route_for_each_2d(c2c.output_pencil(), |g| {
                for e in 0..2 {
                    let mut sum = Complex::new(0.0, 0.0);
                    for j0 in 0..shape[0] {
                        for j1 in 0..shape[1] {
                            let a0 =
                                -2.0 * std::f64::consts::PI * (j0 * g[0]) as f64 / shape[0] as f64;
                            let a1 =
                                -2.0 * std::f64::consts::PI * (j1 * g[1]) as f64 / shape[1] as f64;
                            let w = Complex::new((a0 + a1).cos(), (a0 + a1).sin());
                            sum += val(e, [j0, j1]) * w;
                        }
                    }
                    let got = *dst.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - sum).norm() < 1e-10,
                        "fftn forward_into mismatch at ({e}, {g:?}): got {got:?}, expected {sum:?}"
                    );
                }
            });
        }

        // 2. 3-D C2C local multi-batch (`fused_copy`) and 2-thread single-batch (`fused_copy_block`).
        {
            let opts = FftnOptions::default().axes(vec![0, 1]);
            // (a) Serial multi-batch 3-D local transition.
            let shape = [4, 6, ranks];
            let extra = ExtraShape::new([2]).expect("extra");
            let input = Pencil::<3, 1>::new_default(Arc::clone(topology), shape).expect("in3");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("3d serial plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut src =
                PencilArray::from_elem(Arc::clone(&input), extra.clone(), Complex::new(0.0, 0.0))
                    .expect("src");
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);
            route_for_each_3d(&input, |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    if g[0] == 1 && g[1] == 2 {
                        *src.get_global_mut(&[e], g).expect("owned") = c0 * s;
                    } else if g[0] == 3 && g[1] == 5 {
                        *src.get_global_mut(&[e], g).expect("owned") = c1 * s;
                    }
                }
            });
            let mut dst = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("dst");
            plan.forward_into(&src, &mut dst, &mut ws, &run, &mut *serial)
                .expect("3d serial forward_into");
            route_for_each_3d(plan.output_pencil(), |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    let expected = two_impulse_dft_2d(
                        [4, 6],
                        [g[0], g[1]],
                        [1, 2],
                        c0 * s,
                        [3, 5],
                        c1 * s,
                        -1.0,
                    );
                    let got = *dst.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-10,
                        "3d serial local mismatch at {g:?}"
                    );
                }
            });

            // (b) 2-thread single-batch 3-D local transition (`fused_copy_block`, 192*176=33792>=32768).
            let shape_p = [192, 176, ranks];
            let extra_s = ExtraShape::scalar();
            let input_p = Pencil::<3, 1>::new_default(Arc::clone(topology), shape_p).expect("in3p");
            let plan_p = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Arc::clone(&input_p),
                extra_s.clone(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("3d parallel plan");
            let mut ws_p = plan_p.allocate_workspace().expect("ws_p");
            let mut src_p = PencilArray::from_elem(
                Arc::clone(&input_p),
                extra_s.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("src_p");
            route_for_each_3d(&input_p, |g| {
                if g[0] == 1 && g[1] == 2 {
                    *src_p.get_global_mut(&[], g).expect("owned") = c0;
                } else if g[0] == 3 && g[1] == 5 {
                    *src_p.get_global_mut(&[], g).expect("owned") = c1;
                }
            });
            let mut dst_p = PencilArray::from_elem(
                Arc::clone(plan_p.output_pencil()),
                extra_s,
                Complex::new(0.0, 0.0),
            )
            .expect("dst_p");
            plan_p
                .forward_into(&src_p, &mut dst_p, &mut ws_p, &run, &mut *team)
                .expect("3d parallel forward_into");
            route_for_each_3d(plan_p.output_pencil(), |g| {
                let expected =
                    two_impulse_dft_2d([192, 176], [g[0], g[1]], [1, 2], c0, [3, 5], c1, -1.0);
                let got = *dst_p.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).norm() < 1e-8,
                    "3d parallel local mismatch at {g:?}: got {got:?}, expected {expected:?}"
                );
            });
        }

        // 3. 2-D C2C 2-thread distributed slab split (`select_slab_split`, `packed_walk_strides`,
        //    `slab_walk`: per-peer elements = 192 * 176 = 33792 >= 32768).
        {
            let shape = [192 * ranks, 176 * ranks];
            let extra = ExtraShape::scalar();
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("in2p");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("2d parallel plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut src =
                PencilArray::from_elem(Arc::clone(&input), extra.clone(), Complex::new(0.0, 0.0))
                    .expect("src");
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);
            let p1 = [shape[0] - 3, shape[1] - 5];
            if let Some(slot) = src.get_global_mut(&[], [1, 2]) {
                *slot = c0;
            }
            if let Some(slot) = src.get_global_mut(&[], p1) {
                *slot = c1;
            }
            let mut dst = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("dst");
            plan.forward_into(&src, &mut dst, &mut ws, &run, &mut *team)
                .expect("2d parallel forward_into");
            route_for_each_2d(plan.output_pencil(), |g| {
                let expected = two_impulse_dft_2d(shape, g, [1, 2], c0, p1, c1, -1.0);
                let got = *dst.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).norm() < 1e-8,
                    "2d parallel dist mismatch at {g:?}: got {got:?}, expected {expected:?}"
                );
            });
        }

        // 4. 2-D R2R (DCT-II) forward_into against exact 2-D DCT-II oracle (`effective_kind`).
        {
            let shape = [4, 2 * ranks.max(2)];
            let extra = ExtraShape::scalar();
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("r2r in");
            let r2r = MpiFftPlan::<f64, f64, 2, 1>::r2rn(
                Arc::clone(&input),
                extra.clone(),
                &R2rnOptions::default().kinds(vec![R2rKind::DctII]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("r2rn plan");
            let mut r2r_ws = r2r.allocate_workspace().expect("r2r ws");
            let rval = |g: [usize; 2]| (g[0] as f64 + 1.0) * 1.25 - (g[1] as f64) * 0.4;
            let mut rsrc =
                PencilArray::from_elem(Arc::clone(&input), extra.clone(), 0.0).expect("rsrc");
            route_for_each_2d(&input, |g| {
                *rsrc.get_global_mut(&[], g).expect("owned") = rval(g);
            });
            let mut rdst =
                PencilArray::from_elem(Arc::clone(r2r.output_pencil()), extra, 0.0).expect("rdst");
            r2r.forward_into(&rsrc, &mut rdst, &mut r2r_ws, &run, &mut *serial)
                .expect("r2rn forward_into");
            route_for_each_2d(r2r.output_pencil(), |g| {
                let mut sum = 0.0;
                for n0 in 0..shape[0] {
                    for n1 in 0..shape[1] {
                        let c0 = (std::f64::consts::PI * (n0 as f64 + 0.5) * g[0] as f64
                            / shape[0] as f64)
                            .cos();
                        let c1 = (std::f64::consts::PI * (n1 as f64 + 0.5) * g[1] as f64
                            / shape[1] as f64)
                            .cos();
                        sum += rval([n0, n1]) * c0 * c1;
                    }
                }
                let expected = 4.0 * sum;
                let got = *rdst.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).abs() < 1e-10,
                    "r2rn DCT-II forward_into mismatch at {g:?}: got {got}, expected {expected}"
                );
            });
        }

        // 5. Empty-batch counterexample to mandatory `fold_strides`: `[isize::MAX + 1, 1]`,
        //    axes `[0]`, `extra = [0]`, succeeds with zero-length slices and no large allocation.
        {
            let big = isize::MAX as usize + 1;
            let extra0 = ExtraShape::new([0]).expect("empty extra");
            let empty_in = Pencil::<2, 1>::new_default(Arc::clone(topology), [big, 1])
                .expect("empty big pencil");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&empty_in),
                extra0.clone(),
                &FftnOptions::default().axes(vec![0]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("empty big fftn plan");
            let mut ws = plan.allocate_workspace().expect("empty big ws");
            let src = PencilArray::from_elem(
                Arc::clone(&empty_in),
                extra0.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("empty src");
            let mut dst = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra0,
                Complex::new(0.0, 0.0),
            )
            .expect("empty dst");
            plan.forward_into(&src, &mut dst, &mut ws, &run, &mut *serial)
                .expect("empty big fftn forward_into succeeds without calling fold_strides");
            assert!(dst.as_slice().is_empty());
        }
    });
}

/// Same-type inverse route execution (`MpiFftPlan::inverse_into`): calls ONLY `inverse_into`,
/// exercising 2-D C2C multi-batch IDFT oracle, 3-D serial multi-batch (`fused_copy`) and 2-thread
/// single-batch (`fused_copy_block`) local transitions, 2-D 2-thread distributed slab split
/// (`select_slab_split`, `packed_walk_strides`, `slab_walk`), 2-D DCT-II inverse (`effective_kind`
/// swapping DCT-II -> DCT-III), and the empty-batch `[isize::MAX + 1, 1]` no-write path.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn same_type_inverse_into_route_execution() {
    on_world_funneled(|_, topology, serial, team| {
        let ranks = topology.process_grid()[0];
        let run = MpiFftRunOptions::default();

        // 1. 2-D C2C multi-batch inverse_into against exact 2-D IDFT oracle.
        {
            let shape = [4, 2 * ranks.max(2)];
            let extra = ExtraShape::new([2]).expect("extra");
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("input");
            let c2c = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("fftn plan");
            let mut ws = c2c.allocate_workspace().expect("ws");
            let spec_val = |e: usize, g: [usize; 2]| {
                Complex::new(
                    (e as f64 + 1.0) * ((g[0] as f64 + 1.0) * 0.4 - (g[1] as f64) * 0.2),
                    (g[0] as f64) * 0.25 + (g[1] as f64 + 1.0) * 0.15 - (e as f64) * 0.3,
                )
            };
            let mut spec = PencilArray::from_elem(
                Arc::clone(c2c.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            route_for_each_2d(c2c.output_pencil(), |g| {
                for e in 0..2 {
                    *spec.get_global_mut(&[e], g).expect("owned") = spec_val(e, g);
                }
            });
            let mut dst = PencilArray::from_elem(Arc::clone(&input), extra, Complex::new(0.0, 0.0))
                .expect("dst");
            c2c.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect("fftn inverse_into");
            let scale = (shape[0] * shape[1]) as f64;
            route_for_each_2d(&input, |g| {
                for e in 0..2 {
                    let mut sum = Complex::new(0.0, 0.0);
                    for k0 in 0..shape[0] {
                        for k1 in 0..shape[1] {
                            let a0 =
                                2.0 * std::f64::consts::PI * (k0 * g[0]) as f64 / shape[0] as f64;
                            let a1 =
                                2.0 * std::f64::consts::PI * (k1 * g[1]) as f64 / shape[1] as f64;
                            let w = Complex::new((a0 + a1).cos(), (a0 + a1).sin());
                            sum += spec_val(e, [k0, k1]) * w;
                        }
                    }
                    let expected = sum / scale;
                    let got = *dst.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-10,
                        "fftn inverse_into mismatch at ({e}, {g:?}): got {got:?}, expected {expected:?}"
                    );
                }
            });
        }

        // 2. 3-D C2C local multi-batch (`fused_copy`) and 2-thread single-batch (`fused_copy_block`).
        {
            let opts = FftnOptions::default().axes(vec![0, 1]);
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);

            // (a) Serial multi-batch 3-D local inverse_into.
            let shape = [4, 6, ranks];
            let extra = ExtraShape::new([2]).expect("extra");
            let input = Pencil::<3, 1>::new_default(Arc::clone(topology), shape).expect("in3");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("3d serial plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            route_for_each_3d(plan.output_pencil(), |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    if g[0] == 1 && g[1] == 2 {
                        *spec.get_global_mut(&[e], g).expect("owned") = c0 * s;
                    } else if g[0] == 3 && g[1] == 5 {
                        *spec.get_global_mut(&[e], g).expect("owned") = c1 * s;
                    }
                }
            });
            let mut dst = PencilArray::from_elem(Arc::clone(&input), extra, Complex::new(0.0, 0.0))
                .expect("dst");
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect("3d serial inverse_into");
            let scale = 24.0;
            route_for_each_3d(&input, |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    let expected = two_impulse_dft_2d(
                        [4, 6],
                        [g[0], g[1]],
                        [1, 2],
                        c0 * s,
                        [3, 5],
                        c1 * s,
                        1.0,
                    ) / scale;
                    let got = *dst.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-10,
                        "3d serial inverse_into mismatch at {g:?}"
                    );
                }
            });

            // (b) 2-thread single-batch 3-D local inverse_into (`fused_copy_block`).
            let shape_p = [192, 176, ranks];
            let extra_s = ExtraShape::scalar();
            let input_p = Pencil::<3, 1>::new_default(Arc::clone(topology), shape_p).expect("in3p");
            let plan_p = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Arc::clone(&input_p),
                extra_s.clone(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("3d parallel plan");
            let mut ws_p = plan_p.allocate_workspace().expect("ws_p");
            let mut spec_p = PencilArray::from_elem(
                Arc::clone(plan_p.output_pencil()),
                extra_s.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec_p");
            route_for_each_3d(plan_p.output_pencil(), |g| {
                if g[0] == 1 && g[1] == 2 {
                    *spec_p.get_global_mut(&[], g).expect("owned") = c0;
                } else if g[0] == 3 && g[1] == 5 {
                    *spec_p.get_global_mut(&[], g).expect("owned") = c1;
                }
            });
            let mut dst_p =
                PencilArray::from_elem(Arc::clone(&input_p), extra_s, Complex::new(0.0, 0.0))
                    .expect("dst_p");
            plan_p
                .inverse_into(&spec_p, &mut dst_p, &mut ws_p, &run, &mut *team)
                .expect("3d parallel inverse_into");
            let scale_p = (192 * 176) as f64;
            route_for_each_3d(&input_p, |g| {
                let expected =
                    two_impulse_dft_2d([192, 176], [g[0], g[1]], [1, 2], c0, [3, 5], c1, 1.0)
                        / scale_p;
                let got = *dst_p.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).norm() < 1e-10,
                    "3d parallel inverse_into mismatch at {g:?}: got {got:?}, expected {expected:?}"
                );
            });
        }

        // 3. 2-D C2C 2-thread distributed slab split inverse_into.
        {
            let shape = [192 * ranks, 176 * ranks];
            let extra = ExtraShape::scalar();
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("in2p");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("2d parallel plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);
            let p1 = [shape[0] - 3, shape[1] - 5];
            if let Some(slot) = spec.get_global_mut(&[], [1, 2]) {
                *slot = c0;
            }
            if let Some(slot) = spec.get_global_mut(&[], p1) {
                *slot = c1;
            }
            let mut dst = PencilArray::from_elem(Arc::clone(&input), extra, Complex::new(0.0, 0.0))
                .expect("dst");
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *team)
                .expect("2d parallel inverse_into");
            let scale = (shape[0] * shape[1]) as f64;
            route_for_each_2d(&input, |g| {
                let expected = two_impulse_dft_2d(shape, g, [1, 2], c0, p1, c1, 1.0) / scale;
                let got = *dst.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).norm() < 1e-10,
                    "2d parallel dist inverse_into mismatch at {g:?}: got {got:?}, expected {expected:?}"
                );
            });
        }

        // 4. 2-D R2R (DCT-II) inverse_into (= DCT-III) against exact analytical DCT-II spectrum.
        {
            let shape = [4, 2 * ranks.max(2)];
            let extra = ExtraShape::scalar();
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("r2r in");
            let r2r = MpiFftPlan::<f64, f64, 2, 1>::r2rn(
                Arc::clone(&input),
                extra.clone(),
                &R2rnOptions::default().kinds(vec![R2rKind::DctII]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("r2rn plan");
            let mut r2r_ws = r2r.allocate_workspace().expect("r2r ws");
            let rval = |g: [usize; 2]| (g[0] as f64 + 1.0) * 1.25 - (g[1] as f64) * 0.4;
            let mut spec =
                PencilArray::from_elem(Arc::clone(r2r.output_pencil()), extra.clone(), 0.0)
                    .expect("spec");
            route_for_each_2d(r2r.output_pencil(), |g| {
                let mut sum = 0.0;
                for n0 in 0..shape[0] {
                    for n1 in 0..shape[1] {
                        let c0 = (std::f64::consts::PI * (n0 as f64 + 0.5) * g[0] as f64
                            / shape[0] as f64)
                            .cos();
                        let c1 = (std::f64::consts::PI * (n1 as f64 + 0.5) * g[1] as f64
                            / shape[1] as f64)
                            .cos();
                        sum += rval([n0, n1]) * c0 * c1;
                    }
                }
                *spec.get_global_mut(&[], g).expect("owned") = 4.0 * sum;
            });
            let mut rdst = PencilArray::from_elem(Arc::clone(&input), extra, 0.0).expect("rdst");
            r2r.inverse_into(&spec, &mut rdst, &mut r2r_ws, &run, &mut *serial)
                .expect("r2rn inverse_into");
            let r2r_scale = (4 * shape[0] * shape[1]) as f64;
            route_for_each_2d(&input, |g| {
                let got = *rdst.get_global(&[], g).expect("owned");
                assert!(
                    (got / r2r_scale - rval(g)).abs() < 1e-10,
                    "r2rn DCT-II inverse_into mismatch at {g:?}"
                );
            });
        }

        // 5. Empty-batch `[isize::MAX + 1, 1]`, axes `[0]`, `extra = [0]` inverse_into.
        {
            let big = isize::MAX as usize + 1;
            let extra0 = ExtraShape::new([0]).expect("empty extra");
            let empty_in = Pencil::<2, 1>::new_default(Arc::clone(topology), [big, 1])
                .expect("empty big pencil");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&empty_in),
                extra0.clone(),
                &FftnOptions::default().axes(vec![0]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("empty big fftn plan");
            let mut ws = plan.allocate_workspace().expect("empty big ws");
            let spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra0.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("empty spec");
            let mut dst =
                PencilArray::from_elem(Arc::clone(&empty_in), extra0, Complex::new(0.0, 0.0))
                    .expect("empty dst");
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect("empty big fftn inverse_into succeeds without calling fold_strides");
            assert!(dst.as_slice().is_empty());
        }
    });
}

/// In-place-only same-type route execution (`MpiFftPlan::run_in_place`): calls ONLY
/// `forward_in_place` and `inverse_in_place`, exercising 2-D C2C multi-batch DFT oracle and round
/// trip, 3-D serial multi-batch (`fused_copy`) and 2-thread single-batch (`fused_copy_block`) local
/// transitions, 2-D 2-thread distributed slab split (`select_slab_split`, `packed_walk_strides`,
/// `slab_walk`), 2-D R2R (DCT-II) and DHT in-place round trips, and the empty-batch
/// `[isize::MAX + 1, 1]` no-write path.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn same_type_in_place_route_execution_follows_run_action() {
    on_world_funneled(|_, topology, serial, team| {
        let ranks = topology.process_grid()[0];
        let run = MpiFftRunOptions::default();

        // 1. 2-D C2C multi-batch forward_in_place oracle + inverse_in_place round trip, plus 2-D
        //    R2R (DCT-II) and DHT in-place round trips.
        {
            let shape = [4, 2 * ranks.max(2)];
            let extra = ExtraShape::new([2]).expect("extra");
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("input");
            let c2c = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("fftn plan");
            let mut ws = c2c.allocate_workspace().expect("ws");
            let val = |e: usize, g: [usize; 2]| {
                Complex::new(
                    (e as f64 + 1.0) * ((g[0] as f64 + 1.0) * 0.5 - (g[1] as f64) * 0.25),
                    (g[0] as f64) * 0.3 + (g[1] as f64 + 1.0) * 0.1 - (e as f64) * 0.2,
                )
            };
            let mut carrier = c2c.allocate_in_place().expect("carrier");
            {
                let mut v = carrier.view_mut().expect("carrier mut");
                route_for_each_2d(&input, |g| {
                    for e in 0..2 {
                        *v.get_global_mut(&[e], g).expect("owned") = val(e, g);
                    }
                });
            }
            c2c.forward_in_place(&mut carrier, &mut ws, &run, &mut *serial)
                .expect("fftn forward_in_place");
            {
                let view = carrier.view().expect("after forward_in_place");
                route_for_each_2d(c2c.output_pencil(), |g| {
                    for e in 0..2 {
                        let mut sum = Complex::new(0.0, 0.0);
                        for j0 in 0..shape[0] {
                            for j1 in 0..shape[1] {
                                let a0 = -2.0 * std::f64::consts::PI * (j0 * g[0]) as f64
                                    / shape[0] as f64;
                                let a1 = -2.0 * std::f64::consts::PI * (j1 * g[1]) as f64
                                    / shape[1] as f64;
                                let w = Complex::new((a0 + a1).cos(), (a0 + a1).sin());
                                sum += val(e, [j0, j1]) * w;
                            }
                        }
                        let got = *view.get_global(&[e], g).expect("owned");
                        assert!(
                            (got - sum).norm() < 1e-10,
                            "fftn forward_in_place mismatch at ({e}, {g:?}): got {got:?}, expected {sum:?}"
                        );
                    }
                });
            }
            c2c.inverse_in_place(&mut carrier, &mut ws, &run, &mut *serial)
                .expect("fftn inverse_in_place");
            {
                let view = carrier.view().expect("after inverse_in_place");
                route_for_each_2d(&input, |g| {
                    for e in 0..2 {
                        let got = *view.get_global(&[e], g).expect("owned");
                        let expected = val(e, g);
                        assert!(
                            (got - expected).norm() < 1e-10,
                            "fftn inverse_in_place round-trip mismatch at ({e}, {g:?})"
                        );
                    }
                });
            }

            // 2-D R2R (DCT-II) in-place round trip.
            let extra_s = ExtraShape::scalar();
            let r2r = MpiFftPlan::<f64, f64, 2, 1>::r2rn(
                Arc::clone(&input),
                extra_s.clone(),
                &R2rnOptions::default().kinds(vec![R2rKind::DctII]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("r2rn plan");
            let mut r2r_ws = r2r.allocate_workspace().expect("r2r ws");
            let rval = |g: [usize; 2]| (g[0] as f64 + 1.0) * 1.25 - (g[1] as f64) * 0.4;
            let mut r2r_carrier = r2r.allocate_in_place().expect("r2r carrier");
            {
                let mut v = r2r_carrier.view_mut().expect("r2r mut");
                route_for_each_2d(&input, |g| {
                    *v.get_global_mut(&[], g).expect("owned") = rval(g);
                });
            }
            r2r.forward_in_place(&mut r2r_carrier, &mut r2r_ws, &run, &mut *serial)
                .expect("r2rn forward_in_place");
            {
                let view = r2r_carrier.view().expect("r2r fwd view");
                route_for_each_2d(r2r.output_pencil(), |g| {
                    let mut sum = 0.0;
                    for n0 in 0..shape[0] {
                        for n1 in 0..shape[1] {
                            let c0 = (std::f64::consts::PI * (n0 as f64 + 0.5) * g[0] as f64
                                / shape[0] as f64)
                                .cos();
                            let c1 = (std::f64::consts::PI * (n1 as f64 + 0.5) * g[1] as f64
                                / shape[1] as f64)
                                .cos();
                            sum += rval([n0, n1]) * c0 * c1;
                        }
                    }
                    let expected = 4.0 * sum;
                    let got = *view.get_global(&[], g).expect("owned");
                    assert!(
                        (got - expected).abs() < 1e-10,
                        "r2rn DCT-II forward_in_place mismatch at {g:?}: got {got}, expected {expected}"
                    );
                });
            }
            r2r.inverse_in_place(&mut r2r_carrier, &mut r2r_ws, &run, &mut *serial)
                .expect("r2rn inverse_in_place");
            let r2r_scale = (4 * shape[0] * shape[1]) as f64;
            {
                let view = r2r_carrier.view().expect("r2r view");
                route_for_each_2d(&input, |g| {
                    let got = *view.get_global(&[], g).expect("owned");
                    assert!(
                        (got / r2r_scale - rval(g)).abs() < 1e-10,
                        "r2rn in-place round-trip mismatch at {g:?}"
                    );
                });
            }

            // 2-D DHT in-place round trip.
            let dht = MpiFftPlan::<f64, f64, 2, 1>::dhtn(
                Arc::clone(&input),
                extra_s,
                &DhtnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("dhtn plan");
            let mut dht_ws = dht.allocate_workspace().expect("dht ws");
            let mut dht_carrier = dht.allocate_in_place().expect("dht carrier");
            {
                let mut v = dht_carrier.view_mut().expect("dht mut");
                route_for_each_2d(&input, |g| {
                    *v.get_global_mut(&[], g).expect("owned") = rval(g);
                });
            }
            dht.forward_in_place(&mut dht_carrier, &mut dht_ws, &run, &mut *serial)
                .expect("dhtn forward_in_place");
            dht.inverse_in_place(&mut dht_carrier, &mut dht_ws, &run, &mut *serial)
                .expect("dhtn inverse_in_place");
            let dht_scale = (shape[0] * shape[1]) as f64;
            {
                let view = dht_carrier.view().expect("dht view");
                route_for_each_2d(&input, |g| {
                    let got = *view.get_global(&[], g).expect("owned");
                    assert!(
                        (got / dht_scale - rval(g)).abs() < 1e-10,
                        "dhtn in-place round-trip mismatch at {g:?}"
                    );
                });
            }
        }

        // 2. 3-D C2C local multi-batch (`fused_copy`) and 2-thread single-batch (`fused_copy_block`).
        {
            let opts = FftnOptions::default().axes(vec![0, 1]);
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);

            // (a) Serial multi-batch 3-D local in-place.
            let input =
                Pencil::<3, 1>::new_default(Arc::clone(topology), [4, 6, ranks]).expect("in3");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Arc::clone(&input),
                ExtraShape::new([2]).expect("extra"),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("3d serial in-place plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut carrier = plan.allocate_in_place().expect("carrier");
            {
                let mut v = carrier.view_mut().expect("v mut");
                route_for_each_3d(&input, |g| {
                    for e in 0..2 {
                        let s = (e + 1) as f64;
                        if g[0] == 1 && g[1] == 2 {
                            *v.get_global_mut(&[e], g).expect("owned") = c0 * s;
                        } else if g[0] == 3 && g[1] == 5 {
                            *v.get_global_mut(&[e], g).expect("owned") = c1 * s;
                        }
                    }
                });
            }
            plan.forward_in_place(&mut carrier, &mut ws, &run, &mut *serial)
                .expect("3d serial forward_in_place");
            {
                let v = carrier.view().expect("v");
                route_for_each_3d(plan.output_pencil(), |g| {
                    for e in 0..2 {
                        let s = (e + 1) as f64;
                        let expected = two_impulse_dft_2d(
                            [4, 6],
                            [g[0], g[1]],
                            [1, 2],
                            c0 * s,
                            [3, 5],
                            c1 * s,
                            -1.0,
                        );
                        let got = *v.get_global(&[e], g).expect("owned");
                        assert!(
                            (got - expected).norm() < 1e-10,
                            "3d serial in-place mismatch at {g:?}"
                        );
                    }
                });
            }

            // (b) 2-thread single-batch 3-D local in-place (`fused_copy_block`).
            let input_p =
                Pencil::<3, 1>::new_default(Arc::clone(topology), [192, 176, ranks]).expect("in3p");
            let plan_p = MpiFftPlan::<Complex<f64>, Complex<f64>, 3, 1>::fftn(
                Arc::clone(&input_p),
                ExtraShape::scalar(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("3d parallel in-place plan");
            let mut ws_p = plan_p.allocate_workspace().expect("ws_p");
            let mut carrier_p = plan_p.allocate_in_place().expect("carrier_p");
            {
                let mut v = carrier_p.view_mut().expect("v mut");
                route_for_each_3d(&input_p, |g| {
                    if g[0] == 1 && g[1] == 2 {
                        *v.get_global_mut(&[], g).expect("owned") = c0;
                    } else if g[0] == 3 && g[1] == 5 {
                        *v.get_global_mut(&[], g).expect("owned") = c1;
                    }
                });
            }
            plan_p
                .forward_in_place(&mut carrier_p, &mut ws_p, &run, &mut *team)
                .expect("3d parallel forward_in_place");
            {
                let v = carrier_p.view().expect("v");
                route_for_each_3d(plan_p.output_pencil(), |g| {
                    let expected =
                        two_impulse_dft_2d([192, 176], [g[0], g[1]], [1, 2], c0, [3, 5], c1, -1.0);
                    let got = *v.get_global(&[], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-8,
                        "3d parallel in-place mismatch at {g:?}"
                    );
                });
            }
        }

        // 3. 2-D C2C 2-thread distributed slab split in-place.
        {
            let shape = [192 * ranks, 176 * ranks];
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("in2p");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&input),
                ExtraShape::scalar(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("2d parallel in-place plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut carrier = plan.allocate_in_place().expect("carrier");
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);
            {
                let mut v = carrier.view_mut().expect("v mut");
                if let Some(slot) = v.get_global_mut(&[], [1, 2]) {
                    *slot = c0;
                }
                if let Some(slot) = v.get_global_mut(&[], [3, 5]) {
                    *slot = c1;
                }
            }
            plan.forward_in_place(&mut carrier, &mut ws, &run, &mut *team)
                .expect("2d parallel forward_in_place");
            {
                let v = carrier.view().expect("v");
                route_for_each_2d(plan.output_pencil(), |g| {
                    let expected = two_impulse_dft_2d(shape, g, [1, 2], c0, [3, 5], c1, -1.0);
                    let got = *v.get_global(&[], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-8,
                        "2d parallel dist in-place mismatch at {g:?}"
                    );
                });
            }
        }

        // 4. Empty-batch `[isize::MAX + 1, 1]`, axes `[0]`, `extra = [0]` in-place.
        {
            let big = isize::MAX as usize + 1;
            let extra0 = ExtraShape::new([0]).expect("empty extra");
            let empty_in = Pencil::<2, 1>::new_default(Arc::clone(topology), [big, 1])
                .expect("empty big pencil");
            let plan = MpiFftPlan::<Complex<f64>, Complex<f64>, 2, 1>::fftn(
                Arc::clone(&empty_in),
                extra0,
                &FftnOptions::default().axes(vec![0]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("empty big in-place plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut carrier = plan.allocate_in_place().expect("carrier");
            plan.forward_in_place(&mut carrier, &mut ws, &run, &mut *serial)
                .expect("empty big forward_in_place");
            plan.inverse_in_place(&mut carrier, &mut ws, &run, &mut *serial)
                .expect("empty big inverse_in_place");
            assert!(carrier.view().expect("view").as_slice().is_empty());
        }
    });
}

/// Real forward route execution (`real::execute_real` and `real::MpiFftPlan::forward_into`): calls
/// ONLY `forward_into` (both `rfftn` R2C and `irfftn` C2R), exercising 2-D multi-batch oracles,
/// 3-D serial multi-batch (`fused_copy`) and 2-thread single-batch (`fused_copy_block`) local
/// transitions, 2-D 2-thread distributed slab split (`select_slab_split`, `packed_walk_strides`,
/// `slab_walk`), and the empty-batch `[isize::MAX + 1, 1]` no-write path.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn real_route_execution_follows_run_kernels() {
    on_world_funneled(|_, topology, serial, team| {
        let ranks = topology.process_grid()[0];
        let run = MpiFftRunOptions::default();

        // 1. 2-D multi-batch rfftn::forward_into (R2C) and irfftn::forward_into (C2R) against
        //    exact 2-D R2C DFT oracles.
        {
            let shape = [4, 2 * ranks.max(2)];
            let half_shape = [4, shape[1] / 2 + 1];
            let extra = ExtraShape::new([2]).expect("extra");
            let real_input =
                Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("real in");
            let c2r_input =
                Pencil::<2, 1>::new_default(Arc::clone(topology), half_shape).expect("c2r in");
            let real_val = |e: usize, g: [usize; 2]| {
                (e as f64 + 1.0) * ((g[0] as f64 + 1.0) * 0.7 - (g[1] as f64) * 0.35 + 0.1)
            };
            let exact_r2c = |e: usize, g: [usize; 2]| {
                let mut sum = Complex::new(0.0, 0.0);
                for j0 in 0..shape[0] {
                    for j1 in 0..shape[1] {
                        let a0 = -2.0 * std::f64::consts::PI * (j0 * g[0]) as f64 / shape[0] as f64;
                        let a1 = -2.0 * std::f64::consts::PI * (j1 * g[1]) as f64 / shape[1] as f64;
                        let w = Complex::new((a0 + a1).cos(), (a0 + a1).sin());
                        sum += Complex::new(real_val(e, [j0, j1]), 0.0) * w;
                    }
                }
                sum
            };

            let r2c = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&real_input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("rfftn plan");
            let mut ws = r2c.allocate_workspace().expect("r2c ws");
            let mut rsrc =
                PencilArray::from_elem(Arc::clone(&real_input), extra.clone(), 0.0).expect("rsrc");
            route_for_each_2d(&real_input, |g| {
                for e in 0..2 {
                    *rsrc.get_global_mut(&[e], g).expect("owned") = real_val(e, g);
                }
            });
            let mut spec = PencilArray::from_elem(
                Arc::clone(r2c.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            r2c.forward_into(&rsrc, &mut spec, &mut ws, &run, &mut *serial)
                .expect("rfftn forward_into");
            route_for_each_2d(r2c.output_pencil(), |g| {
                for e in 0..2 {
                    let expected = exact_r2c(e, g);
                    let got = *spec.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-10,
                        "rfftn forward_into mismatch at ({e}, {g:?}): got {got:?}, expected {expected:?}"
                    );
                }
            });

            // Standalone 2-D irfftn::forward_into (C2R) from analytical Hermitian spectrum.
            let c2r_opts = FftnOptions::default().shape(Some(shape.to_vec()));
            let c2r = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
                Arc::clone(&c2r_input),
                extra.clone(),
                &c2r_opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("irfftn plan");
            let mut c2r_ws = c2r.allocate_workspace().expect("c2r ws");
            let mut c2r_half = PencilArray::from_elem(
                Arc::clone(&c2r_input),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("c2r half");
            route_for_each_2d(&c2r_input, |g| {
                for e in 0..2 {
                    *c2r_half.get_global_mut(&[e], g).expect("owned") = exact_r2c(e, g);
                }
            });
            let mut c2r_out = PencilArray::from_elem(Arc::clone(c2r.output_pencil()), extra, 0.0)
                .expect("c2r out");
            c2r.forward_into(&c2r_half, &mut c2r_out, &mut c2r_ws, &run, &mut *serial)
                .expect("irfftn forward_into");
            route_for_each_2d(c2r.output_pencil(), |g| {
                for e in 0..2 {
                    let expected = real_val(e, g);
                    let got = *c2r_out.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).abs() < 1e-10,
                        "irfftn forward_into mismatch at ({e}, {g:?}): got {got}, expected {expected}"
                    );
                }
            });
        }

        // 2. 3-D rfftn local multi-batch (`fused_copy`) and 2-thread single-batch (`fused_copy_block`).
        {
            let opts = FftnOptions::default().axes(vec![0, 1]);
            // (a) Serial multi-batch 3-D local.
            let input =
                Pencil::<3, 1>::new_default(Arc::clone(topology), [4, 6, ranks]).expect("in3");
            let extra = ExtraShape::new([2]).expect("extra");
            let plan = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                Arc::clone(&input),
                extra.clone(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("3d rfftn serial plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut src =
                PencilArray::from_elem(Arc::clone(&input), extra.clone(), 0.0).expect("src");
            route_for_each_3d(&input, |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    if g[0] == 1 && g[1] == 2 {
                        *src.get_global_mut(&[e], g).expect("owned") = 1.5 * s;
                    } else if g[0] == 3 && g[1] == 5 {
                        *src.get_global_mut(&[e], g).expect("owned") = -0.75 * s;
                    }
                }
            });
            let mut dst = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("dst");
            plan.forward_into(&src, &mut dst, &mut ws, &run, &mut *serial)
                .expect("3d rfftn serial forward_into");
            route_for_each_3d(plan.output_pencil(), |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    let expected = two_impulse_dft_2d(
                        [4, 6],
                        [g[0], g[1]],
                        [1, 2],
                        Complex::new(1.5 * s, 0.0),
                        [3, 5],
                        Complex::new(-0.75 * s, 0.0),
                        -1.0,
                    );
                    let got = *dst.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-10,
                        "3d rfftn serial local mismatch"
                    );
                }
            });

            // (b) 2-thread single-batch 3-D local (`fused_copy_block`: 192 * 177 = 33984 >= 32768).
            let input_p =
                Pencil::<3, 1>::new_default(Arc::clone(topology), [192, 352, ranks]).expect("in3p");
            let plan_p = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                Arc::clone(&input_p),
                ExtraShape::scalar(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("3d rfftn parallel plan");
            let mut ws_p = plan_p.allocate_workspace().expect("ws_p");
            let mut src_p = PencilArray::from_elem(Arc::clone(&input_p), ExtraShape::scalar(), 0.0)
                .expect("src_p");
            route_for_each_3d(&input_p, |g| {
                if g[0] == 1 && g[1] == 2 {
                    *src_p.get_global_mut(&[], g).expect("owned") = 1.5;
                } else if g[0] == 3 && g[1] == 5 {
                    *src_p.get_global_mut(&[], g).expect("owned") = -0.75;
                }
            });
            let mut dst_p = PencilArray::from_elem(
                Arc::clone(plan_p.output_pencil()),
                ExtraShape::scalar(),
                Complex::new(0.0, 0.0),
            )
            .expect("dst_p");
            plan_p
                .forward_into(&src_p, &mut dst_p, &mut ws_p, &run, &mut *team)
                .expect("3d rfftn parallel forward_into");
            route_for_each_3d(plan_p.output_pencil(), |g| {
                let expected = two_impulse_dft_2d(
                    [192, 352],
                    [g[0], g[1]],
                    [1, 2],
                    Complex::new(1.5, 0.0),
                    [3, 5],
                    Complex::new(-0.75, 0.0),
                    -1.0,
                );
                let got = *dst_p.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).norm() < 1e-8,
                    "3d rfftn parallel local mismatch"
                );
            });
        }

        // 3. 2-D rfftn 2-thread distributed slab split (`select_slab_split`, `packed_walk_strides`,
        //    `slab_walk`: per-peer complex elements >= 192 * 176 = 33792 >= 32768).
        {
            let shape = [192 * ranks, 352 * ranks];
            let extra = ExtraShape::scalar();
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("in2p");
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("2d rfftn parallel plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut src =
                PencilArray::from_elem(Arc::clone(&input), extra.clone(), 0.0).expect("src");
            if let Some(slot) = src.get_global_mut(&[], [1, 2]) {
                *slot = 1.5;
            }
            if let Some(slot) = src.get_global_mut(&[], [3, 5]) {
                *slot = -0.75;
            }
            let mut dst = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra,
                Complex::new(0.0, 0.0),
            )
            .expect("dst");
            plan.forward_into(&src, &mut dst, &mut ws, &run, &mut *team)
                .expect("2d rfftn parallel forward_into");
            route_for_each_2d(plan.output_pencil(), |g| {
                let expected = two_impulse_dft_2d(
                    shape,
                    g,
                    [1, 2],
                    Complex::new(1.5, 0.0),
                    [3, 5],
                    Complex::new(-0.75, 0.0),
                    -1.0,
                );
                let got = *dst.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).norm() < 1e-8,
                    "2d rfftn parallel dist mismatch"
                );
            });
        }

        // 4. Empty-batch `[isize::MAX + 1, 1]`, axes `[0]`, `extra = [0]` rfftn::forward_into.
        {
            let big = isize::MAX as usize + 1;
            let extra0 = ExtraShape::new([0]).expect("empty extra");
            let empty_in = Pencil::<2, 1>::new_default(Arc::clone(topology), [big, 1])
                .expect("empty big pencil");
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&empty_in),
                extra0.clone(),
                &FftnOptions::default().axes(vec![0]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("empty big rfftn plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let src = PencilArray::from_elem(Arc::clone(&empty_in), extra0.clone(), 0.0)
                .expect("empty src");
            let mut dst = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra0,
                Complex::new(0.0, 0.0),
            )
            .expect("empty dst");
            plan.forward_into(&src, &mut dst, &mut ws, &run, &mut *serial)
                .expect("empty big rfftn forward_into");
            assert!(dst.as_slice().is_empty());
        }
    });
}

/// Real inverse route execution (`real::MpiFftPlan::inverse_into`): calls ONLY `inverse_into`
/// (both `rfftn` C2R and `irfftn` R2C), exercising 2-D multi-batch oracles, 3-D serial multi-batch
/// (`fused_copy`) and 2-thread single-batch (`fused_copy_block`) local transitions, 2-D 2-thread
/// distributed slab split (`select_slab_split`, `packed_walk_strides`, `slab_walk`), and the
/// empty-batch `[isize::MAX + 1, 1]` no-write path.
#[test]
#[ignore = "MPI can be initialized only once per unit-test process; run with --ignored --exact"]
fn real_inverse_into_route_execution() {
    on_world_funneled(|_, topology, serial, team| {
        let ranks = topology.process_grid()[0];
        let run = MpiFftRunOptions::default();

        // 1. 2-D multi-batch rfftn::inverse_into (C2R) and irfftn::inverse_into (R2C).
        {
            let shape = [4, 2 * ranks.max(2)];
            let half_shape = [4, shape[1] / 2 + 1];
            let extra = ExtraShape::new([2]).expect("extra");
            let real_input =
                Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("real in");
            let c2r_input =
                Pencil::<2, 1>::new_default(Arc::clone(topology), half_shape).expect("c2r in");
            let real_val = |e: usize, g: [usize; 2]| {
                (e as f64 + 1.0) * ((g[0] as f64 + 1.0) * 0.7 - (g[1] as f64) * 0.35 + 0.1)
            };
            let exact_r2c = |e: usize, g: [usize; 2]| {
                let mut sum = Complex::new(0.0, 0.0);
                for j0 in 0..shape[0] {
                    for j1 in 0..shape[1] {
                        let a0 = -2.0 * std::f64::consts::PI * (j0 * g[0]) as f64 / shape[0] as f64;
                        let a1 = -2.0 * std::f64::consts::PI * (j1 * g[1]) as f64 / shape[1] as f64;
                        let w = Complex::new((a0 + a1).cos(), (a0 + a1).sin());
                        sum += Complex::new(real_val(e, [j0, j1]), 0.0) * w;
                    }
                }
                sum
            };

            let r2c = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&real_input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("rfftn plan");
            let mut ws = r2c.allocate_workspace().expect("ws");
            let mut spec = PencilArray::from_elem(
                Arc::clone(r2c.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            route_for_each_2d(r2c.output_pencil(), |g| {
                for e in 0..2 {
                    *spec.get_global_mut(&[e], g).expect("owned") = exact_r2c(e, g);
                }
            });
            let mut rback =
                PencilArray::from_elem(Arc::clone(&real_input), extra.clone(), 0.0).expect("rback");
            r2c.inverse_into(&spec, &mut rback, &mut ws, &run, &mut *serial)
                .expect("rfftn inverse_into");
            route_for_each_2d(&real_input, |g| {
                for e in 0..2 {
                    let expected = real_val(e, g);
                    let got = *rback.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).abs() < 1e-10,
                        "rfftn inverse_into mismatch at ({e}, {g:?}): got {got}, expected {expected}"
                    );
                }
            });

            // Standalone 2-D irfftn::inverse_into (R2C).
            let c2r_opts = FftnOptions::default().shape(Some(shape.to_vec()));
            let c2r = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
                Arc::clone(&c2r_input),
                extra.clone(),
                &c2r_opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("irfftn plan");
            let mut c2r_ws = c2r.allocate_workspace().expect("c2r ws");
            let mut c2r_real =
                PencilArray::from_elem(Arc::clone(c2r.output_pencil()), extra.clone(), 0.0)
                    .expect("c2r real");
            route_for_each_2d(c2r.output_pencil(), |g| {
                for e in 0..2 {
                    *c2r_real.get_global_mut(&[e], g).expect("owned") = real_val(e, g);
                }
            });
            let mut c2r_half =
                PencilArray::from_elem(Arc::clone(&c2r_input), extra, Complex::new(0.0, 0.0))
                    .expect("c2r half");
            c2r.inverse_into(&c2r_real, &mut c2r_half, &mut c2r_ws, &run, &mut *serial)
                .expect("irfftn inverse_into");
            route_for_each_2d(&c2r_input, |g| {
                for e in 0..2 {
                    let expected = exact_r2c(e, g);
                    let got = *c2r_half.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).norm() < 1e-10,
                        "irfftn inverse_into mismatch at ({e}, {g:?}): got {got:?}, expected {expected:?}"
                    );
                }
            });
        }

        // 2. 3-D rfftn::inverse_into (C2R) local multi-batch (`fused_copy`) and 2-thread
        //    single-batch (`fused_copy_block`).
        {
            let opts = FftnOptions::default().axes(vec![0, 1]);
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);

            // (a) Serial multi-batch 3-D local C2R.
            let input =
                Pencil::<3, 1>::new_default(Arc::clone(topology), [4, 6, ranks]).expect("in3");
            let extra = ExtraShape::new([2]).expect("extra");
            let plan = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                Arc::clone(&input),
                extra.clone(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("3d rfftn serial plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            route_for_each_3d(plan.output_pencil(), |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    if g[0] == 1 && g[1] == 1 {
                        *spec.get_global_mut(&[e], g).expect("owned") = c0 * s;
                    } else if g[0] == 3 && g[1] == 2 {
                        *spec.get_global_mut(&[e], g).expect("owned") = c1 * s;
                    }
                }
            });
            let mut dst = PencilArray::from_elem(Arc::clone(&input), extra, 0.0).expect("dst");
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect("3d rfftn serial inverse_into");
            route_for_each_3d(&input, |g| {
                for e in 0..2 {
                    let s = (e + 1) as f64;
                    let expected =
                        2.0 * two_impulse_dft_2d(
                            [4, 6],
                            [g[0], g[1]],
                            [1, 1],
                            c0 * s,
                            [3, 2],
                            c1 * s,
                            1.0,
                        )
                        .re / 24.0;
                    let got = *dst.get_global(&[e], g).expect("owned");
                    assert!(
                        (got - expected).abs() < 1e-10,
                        "3d rfftn serial inverse mismatch"
                    );
                }
            });

            // (b) 2-thread single-batch 3-D local C2R (`fused_copy_block`).
            let input_p =
                Pencil::<3, 1>::new_default(Arc::clone(topology), [192, 352, ranks]).expect("in3p");
            let plan_p = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                Arc::clone(&input_p),
                ExtraShape::scalar(),
                &opts,
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("3d rfftn parallel plan");
            let mut ws_p = plan_p.allocate_workspace().expect("ws_p");
            let mut spec_p = PencilArray::from_elem(
                Arc::clone(plan_p.output_pencil()),
                ExtraShape::scalar(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec_p");
            route_for_each_3d(plan_p.output_pencil(), |g| {
                if g[0] == 1 && g[1] == 2 {
                    *spec_p.get_global_mut(&[], g).expect("owned") = c0;
                } else if g[0] == 3 && g[1] == 5 {
                    *spec_p.get_global_mut(&[], g).expect("owned") = c1;
                }
            });
            let mut dst_p = PencilArray::from_elem(Arc::clone(&input_p), ExtraShape::scalar(), 0.0)
                .expect("dst_p");
            plan_p
                .inverse_into(&spec_p, &mut dst_p, &mut ws_p, &run, &mut *team)
                .expect("3d rfftn parallel inverse_into");
            let scale_p = (192 * 352) as f64;
            route_for_each_3d(&input_p, |g| {
                let expected = 2.0
                    * two_impulse_dft_2d([192, 352], [g[0], g[1]], [1, 2], c0, [3, 5], c1, 1.0).re
                    / scale_p;
                let got = *dst_p.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).abs() < 1e-10,
                    "3d rfftn parallel inverse mismatch"
                );
            });
        }

        // 3. 2-D rfftn::inverse_into (C2R) 2-thread distributed slab split.
        {
            let shape = [192 * ranks, 352 * ranks];
            let extra = ExtraShape::scalar();
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("in2p");
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default(),
                DistributedLayout::default(),
                Ok(&mut *team),
            )
            .expect("2d rfftn parallel plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            let c0 = Complex::new(1.5, -0.5);
            let c1 = Complex::new(-0.75, 1.25);
            if let Some(slot) = spec.get_global_mut(&[], [1, 2]) {
                *slot = c0;
            }
            if let Some(slot) = spec.get_global_mut(&[], [3, 5]) {
                *slot = c1;
            }
            let mut dst = PencilArray::from_elem(Arc::clone(&input), extra, 0.0).expect("dst");
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *team)
                .expect("2d rfftn parallel inverse_into");
            let scale = (shape[0] * shape[1]) as f64;
            route_for_each_2d(&input, |g| {
                let expected =
                    2.0 * two_impulse_dft_2d(shape, g, [1, 2], c0, [3, 5], c1, 1.0).re / scale;
                let got = *dst.get_global(&[], g).expect("owned");
                assert!(
                    (got - expected).abs() < 1e-10,
                    "2d rfftn parallel dist inverse mismatch"
                );
            });
        }

        // 4. Empty-batch `[isize::MAX + 1, 1]`, axes `[0]`, `extra = [0]` rfftn::inverse_into.
        {
            let big = isize::MAX as usize + 1;
            let extra0 = ExtraShape::new([0]).expect("empty extra");
            let empty_in = Pencil::<2, 1>::new_default(Arc::clone(topology), [big, 1])
                .expect("empty big pencil");
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&empty_in),
                extra0.clone(),
                &FftnOptions::default().axes(vec![0]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("empty big rfftn plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra0.clone(),
                Complex::new(0.0, 0.0),
            )
            .expect("empty spec");
            let mut dst =
                PencilArray::from_elem(Arc::clone(&empty_in), extra0, 0.0).expect("empty dst");
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect("empty big rfftn inverse_into");
            assert!(dst.as_slice().is_empty());
        }

        // 5. Uneven-layout staged C2R (`[1, 4]`, axes `[1]`, scalar extra, default layout):
        //    at 4 ranks, ranks 0..=2 have 0-length boundary scratch while caller dst holds 1
        //    element initialized to `-123.5`; inverse_into must recover constant `2.0` on all
        //    ranks.
        {
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), [1, 4]).expect("in14");
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&input),
                ExtraShape::scalar(),
                &FftnOptions::default().axes(vec![1]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("uneven staged rfftn plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let mut spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                ExtraShape::scalar(),
                Complex::new(0.0, 0.0),
            )
            .expect("spec");
            if let Some(slot) = spec.get_global_mut(&[], [0, 0]) {
                *slot = Complex::new(8.0, 0.0);
            }
            let mut dst = PencilArray::from_elem(Arc::clone(&input), ExtraShape::scalar(), -123.5)
                .expect("dst");
            if ranks == 4 {
                assert_eq!(dst.as_slice().len(), 1);
                let expected_spec = if topology.rank() as usize == ranks - 1 {
                    3
                } else {
                    0
                };
                assert_eq!(spec.as_slice().len(), expected_spec);
            }
            plan.inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect("uneven staged rfftn inverse_into");
            for (idx, &got) in dst.as_slice().iter().enumerate() {
                assert!(
                    (got - 2.0).abs() < 1e-12,
                    "uneven staged inverse mismatch at slot {idx}: got {got}, expected 2.0"
                );
            }
        }

        // 6. Rank-asymmetric pre-boundary C2R rejection (`[4, 16]`, axes `[0, 1]`, scalar extra):
        //    rank 0 fails the first transverse stage, peers succeed, all ranks execute the
        //    collective transition to the agreement gate, agreement rejects, and every rank's
        //    destination sentinel `-123.5` survives untouched.
        if ranks >= 2 {
            let input = Pencil::<2, 1>::new_default(Arc::clone(topology), [4, 16]).expect("in416");
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Arc::clone(&input),
                ExtraShape::scalar(),
                &FftnOptions::default().axes(vec![0, 1]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .expect("c2r reject rfftn plan");
            let mut ws = plan.allocate_workspace().expect("ws");
            let spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                ExtraShape::scalar(),
                Complex::new(1.0, 0.0),
            )
            .expect("spec");
            let mut dst = PencilArray::from_elem(Arc::clone(&input), ExtraShape::scalar(), -123.5)
                .expect("dst");
            let expected_sentinel = dst.as_slice().to_vec();
            if topology.rank() == 0 {
                inject_stage_failure();
            }
            let err = plan
                .inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .expect_err("rank-0 transverse failure must reject at C2R pre-boundary agreement");
            if topology.rank() == 0 {
                assert!(
                    matches!(err, MpiFftError::Fft(FftError::PreparationFailed)),
                    "rank 0 expected PreparationFailed, got {err:?}"
                );
            } else {
                assert!(
                    matches!(
                        err,
                        MpiFftError::Fft(FftError::CollectivePreconditionFailed)
                    ),
                    "peer rank expected CollectivePreconditionFailed, got {err:?}"
                );
            }
            assert_eq!(
                dst.as_slice(),
                expected_sentinel.as_slice(),
                "C2R pre-boundary rejection must preserve caller destination sentinel on every rank"
            );
        }

        // Two transverse stages: rank 0 fails stage 2 and skips stage 1, but
        // still reaches the pre-boundary agreement alongside healthy peers.
        if ranks >= 2 {
            let input = Pencil::<3, 1>::new_default(Arc::clone(topology), [4, 4, 4]).unwrap();
            let extra = ExtraShape::scalar();
            let plan = MpiFftPlan::<f64, Complex<f64>, 3, 1>::rfftn(
                Arc::clone(&input),
                extra.clone(),
                &FftnOptions::default().axes(vec![0, 1, 2]),
                DistributedLayout::default(),
                Ok(&mut *serial),
            )
            .unwrap();
            let mut ws = plan.allocate_workspace().unwrap();
            let spec = PencilArray::from_elem(
                Arc::clone(plan.output_pencil()),
                extra.clone(),
                Complex::new(0.0, 0.0),
            )
            .unwrap();
            let mut dst = PencilArray::from_elem(input, extra, -123.5).unwrap();
            let rank = topology.rank();
            if rank == 0 {
                inject_stage_failure();
            }
            let err = plan
                .inverse_into(&spec, &mut dst, &mut ws, &run, &mut *serial)
                .unwrap_err();
            assert!(
                matches!(
                    (rank, &err),
                    (0, MpiFftError::Fft(FftError::PreparationFailed))
                ) || rank != 0
                    && matches!(
                        err,
                        MpiFftError::Fft(FftError::CollectivePreconditionFailed)
                    ),
                "rank {rank} did not reject at C2R pre-boundary agreement: {err:?}"
            );
            assert!(dst.as_slice().iter().all(|&value| value == -123.5));
        }
    });
}
