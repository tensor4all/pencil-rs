use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, TransposeError};

use super::unified::tests::{
    AgreementProtocolEvent as Event, TransitionProtocolStep as Step,
    inject_reverse_plan_failure_for_test, start_recording_protocol, stop_recording_protocol,
    take_protocol_events,
};
use super::*;

fn on_world(check: impl FnOnce(i32, usize, &Arc<MpiTopology<1>>)) {
    let _lock = MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let ranks = usize::try_from(world.size()).expect("MPI size fits usize");
        let topology = MpiTopology::<1>::new(&world, [ranks]).expect("one-dimensional grid");
        check(world.rank(), ranks, &topology);
    }
}

fn gate(local: i32, minimum: i32) -> Event {
    Event::GateMin { local, minimum }
}

fn transition(step: Step) -> Event {
    Event::Transition(step)
}

#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn plan_header_wire_and_rank_mismatches() {
    on_world(|rank, ranks, topology| {
        let comm = topology.communicator();
        start_recording_protocol();
        assert!(agree_plan_header::<2, 1>(comm, 138, Some(18)).is_ok());
        assert_eq!(
            take_protocol_events(),
            [Event::Words(vec![6, 138, 2, 1, 18])]
        );

        if ranks > 1 {
            let operation = if rank == 0 { 138 } else { 139 };
            assert!(matches!(
                agree_plan_header::<2, 1>(comm, operation, Some(18)),
                Err(FftError::CollectiveDescriptorMismatch)
            ));
            assert_eq!(
                take_protocol_events(),
                [Event::Words(vec![6, operation, 2, 1, 18])]
            );

            let length = if rank == 0 { Some(18) } else { Some(19) };
            assert!(matches!(
                agree_plan_header::<2, 1>(comm, 138, length),
                Err(FftError::CollectiveDescriptorMismatch)
            ));
            assert_eq!(
                take_protocol_events(),
                [Event::Words(vec![
                    6,
                    138,
                    2,
                    1,
                    if rank == 0 { 18 } else { 19 }
                ])]
            );

            let length = if rank == 0 { None } else { Some(18) };
            assert!(matches!(
                agree_plan_header::<2, 1>(comm, 138, length),
                Err(FftError::CollectiveDescriptorMismatch)
            ));
            assert_eq!(
                take_protocol_events(),
                [Event::Words(vec![
                    6,
                    138,
                    2,
                    1,
                    if rank == 0 { u64::MAX } else { 18 },
                ])]
            );

            let result = if rank == 0 {
                agree_plan_header::<3, 1>(comm, 138, Some(18))
            } else {
                agree_plan_header::<2, 1>(comm, 138, Some(18))
            };
            assert!(matches!(
                result,
                Err(FftError::CollectiveDescriptorMismatch)
            ));
            assert_eq!(
                take_protocol_events(),
                [Event::Words(vec![
                    6,
                    138,
                    if rank == 0 { 3 } else { 2 },
                    1,
                    18
                ])]
            );

            let result = if rank == 0 {
                agree_plan_header::<2, 2>(comm, 138, Some(18))
            } else {
                agree_plan_header::<2, 1>(comm, 138, Some(18))
            };
            assert!(matches!(
                result,
                Err(FftError::CollectiveDescriptorMismatch)
            ));
            assert_eq!(
                take_protocol_events(),
                [Event::Words(vec![
                    6,
                    138,
                    2,
                    if rank == 0 { 2 } else { 1 },
                    18
                ])]
            );
        }
        stop_recording_protocol();
    });
}

#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn agree_result_min_wire_and_error_priority() {
    on_world(|rank, ranks, topology| {
        let comm = topology.communicator();
        start_recording_protocol();

        assert!(agree_result(comm, Ok::<_, FftError>(())).is_ok());
        assert_eq!(take_protocol_events(), [gate(1, 1)]);

        let result = agree_result(
            comm,
            if rank == 0 {
                Err(FftError::WorkspaceMismatch)
            } else {
                Ok(())
            },
        );
        if rank == 0 {
            assert!(matches!(result, Err(FftError::WorkspaceMismatch)));
        } else {
            assert!(matches!(
                result,
                Err(FftError::CollectivePreconditionFailed)
            ));
        }
        assert_eq!(take_protocol_events(), [gate(i32::from(rank != 0), 0)]);

        let failing_rank = i32::try_from(ranks - 1).expect("rank fits i32");
        let result = agree_result(
            comm,
            if rank == failing_rank {
                Err(FftError::PreparationFailed)
            } else {
                Ok(())
            },
        );
        if rank == failing_rank {
            assert!(matches!(result, Err(FftError::PreparationFailed)));
        } else {
            assert!(matches!(
                result,
                Err(FftError::CollectivePreconditionFailed)
            ));
        }
        assert_eq!(
            take_protocol_events(),
            [gate(i32::from(rank != failing_rank), 0)]
        );
        stop_recording_protocol();
    });
}

#[test]
#[ignore = "run in an isolated MPI test process with --ignored --exact"]
fn build_transitions_agreement_counts_order_and_forward_overflow() {
    on_world(|rank, ranks, topology| {
        let comm = topology.communicator();
        let shape = [4, 3];
        let source = Pencil::<2, 1>::new_default(Arc::clone(topology), shape).expect("source");
        let local = Pencil::new_permuted(
            Arc::clone(topology),
            shape,
            [1],
            AxisPermutation::new([1, 0]).expect("permutation"),
        )
        .expect("local destination");
        let distributed = Pencil::new_permuted(
            Arc::clone(topology),
            shape,
            [0],
            AxisPermutation::new([1, 0]).expect("permutation"),
        )
        .expect("distributed destination");
        let extra = ExtraShape::scalar();
        let pass = gate(1, 1);

        start_recording_protocol();
        let (identity, send, receive, real_send, real_receive) = build_transitions(
            comm,
            &[Arc::clone(&source), Arc::clone(&source)],
            &[false],
            &extra,
            TransposeMethod::AllToAllv,
            0,
        )
        .expect("identity transition");
        assert!(matches!(&identity[0].forward, Transition::Identity));
        assert_eq!((send, receive, real_send, real_receive), (0, 0, 0, 0));
        assert_eq!(
            take_protocol_events().as_slice(),
            std::slice::from_ref(&pass)
        );

        let (local_transitions, send, receive, _, _) = build_transitions(
            comm,
            &[Arc::clone(&source), Arc::clone(&local)],
            &[false],
            &extra,
            TransposeMethod::AllToAllv,
            0,
        )
        .expect("local transition");
        assert!(matches!(
            &local_transitions[0].forward,
            Transition::Local(_)
        ));
        assert_eq!(send, source.local_len().max(local.local_len()));
        assert_eq!(receive, 0);
        assert_eq!(
            take_protocol_events(),
            [pass.clone(), transition(Step::Local), pass.clone()]
        );

        let (distributed_transitions, send, receive, _, _) = build_transitions(
            comm,
            &[Arc::clone(&source), Arc::clone(&distributed)],
            &[true],
            &extra,
            TransposeMethod::AllToAllv,
            0,
        )
        .expect("distributed transition");
        assert!(matches!(
            &distributed_transitions[0].forward,
            Transition::AllToAllv(_)
        ));
        let requirements = source.local_len().max(distributed.local_len());
        assert_eq!((send, receive), (requirements, requirements));
        assert_eq!(
            take_protocol_events(),
            [
                pass.clone(),
                transition(Step::Forward),
                transition(Step::Plan),
                pass.clone(),
                transition(Step::WorkspaceRequirements),
                pass.clone(),
                transition(Step::Backward),
                transition(Step::Plan),
                pass.clone(),
                transition(Step::WorkspaceRequirements),
                pass.clone(),
            ]
        );

        if ranks == 6 {
            let large = ExtraShape::new(vec![i32::MAX as usize]).expect("large batch shape");
            let result = build_transitions(
                comm,
                &[Arc::clone(&source), Arc::clone(&distributed)],
                &[true],
                &large,
                TransposeMethod::AllToAllv,
                0,
            );
            if rank == 0 {
                assert!(matches!(
                    result,
                    Err(FftError::CollectivePreconditionFailed)
                ));
            } else {
                assert!(matches!(
                    result,
                    Err(FftError::Transpose(TransposeError::CountOverflow))
                ));
            }
            assert_eq!(
                take_protocol_events(),
                [
                    pass.clone(),
                    transition(Step::Forward),
                    transition(Step::Plan),
                    pass.clone(),
                    transition(Step::WorkspaceRequirements),
                    gate(i32::from(rank == 0), 0),
                ]
            );
        }

        if rank == 0 {
            inject_reverse_plan_failure_for_test();
        }
        let reverse_plan_failure = build_transitions(
            comm,
            &[Arc::clone(&source), Arc::clone(&distributed)],
            &[true],
            &extra,
            TransposeMethod::AllToAllv,
            0,
        );
        if rank == 0 {
            assert!(matches!(
                reverse_plan_failure,
                Err(FftError::PreparationFailed)
            ));
        } else {
            assert!(matches!(
                reverse_plan_failure,
                Err(FftError::CollectivePreconditionFailed)
            ));
        }
        assert_eq!(
            take_protocol_events(),
            [
                pass.clone(),
                transition(Step::Forward),
                transition(Step::Plan),
                pass.clone(),
                transition(Step::WorkspaceRequirements),
                pass.clone(),
                transition(Step::Backward),
                transition(Step::Plan),
                gate(i32::from(rank != 0), 0),
            ]
        );

        stop_recording_protocol();
    });
}
