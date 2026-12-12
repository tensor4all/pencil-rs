use mpi::topology::Communicator;

use super::*;

#[test]
fn identity_transition_supports_overlap() {
    assert!(Transition::<2, 1>::Identity.supports_overlap());
}

#[test]
#[ignore = "MPI must be initialized in a fresh one-rank test process"]
fn transition_overlap_support_covers_every_transport_kind() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    assert_eq!(world.size(), 1, "run this test with one MPI rank");
    let topology = MpiTopology::<1>::new(&world, [1]).unwrap();
    let source = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [0]).unwrap();
    let destination = Pencil::<2, 1>::new(Arc::clone(&topology), [4, 4], [1]).unwrap();

    let local_destination = source
        .with_permutation(AxisPermutation::new([1, 0]).unwrap())
        .unwrap();
    assert!(
        Transition::Local(LocalTransposePlan::new(Arc::clone(&source), local_destination).unwrap())
            .supports_overlap()
    );
    assert!(
        !build_distributed_transition(
            Arc::clone(&source),
            Arc::clone(&destination),
            TransposeMethod::AllToAllv,
        )
        .unwrap()
        .supports_overlap()
    );
    assert!(
        build_distributed_transition(source, destination, TransposeMethod::PointToPoint,)
            .unwrap()
            .supports_overlap()
    );
}

#[test]
fn r2r_workspace_buffer_allocator_preserves_typed_lengths_and_zeroes() {
    for (send, receive, embedding, scratch, line) in [
        (2, 3, 4, 5, 6),
        (0, 0, 0, 0, 0),
        (0, 3, 0, 5, 0),
        (2, 0, 4, 0, 6),
    ] {
        let buffers =
            allocate_r2r_workspace_buffers::<f64>(send, receive, embedding, scratch, line).unwrap();
        let lengths = [
            buffers.transpose.send_buffer.len(),
            buffers.transpose.receive_buffer.len(),
            buffers.embedding_line.len(),
            buffers.fft_scratch.len(),
            buffers.line_buffer.len(),
        ];
        let capacities = [
            buffers.transpose.send_buffer.capacity(),
            buffers.transpose.receive_buffer.capacity(),
            buffers.embedding_line.capacity(),
            buffers.fft_scratch.capacity(),
            buffers.line_buffer.capacity(),
        ];
        let requested = [send, receive, embedding, scratch, line];
        assert_eq!(lengths, requested);
        for (capacity, length) in capacities.into_iter().zip(requested) {
            if length == 0 {
                assert_eq!(capacity, 0);
            } else {
                assert!(capacity >= length);
            }
        }
        assert!(
            buffers
                .transpose
                .send_buffer
                .iter()
                .all(|&value| value == 0.0)
        );
        assert!(
            buffers
                .transpose
                .receive_buffer
                .iter()
                .all(|&value| value == 0.0)
        );
        assert!(
            buffers
                .embedding_line
                .iter()
                .all(|&value| value == Complex::new(0.0, 0.0))
        );
        assert!(
            buffers
                .fft_scratch
                .iter()
                .all(|&value| value == Complex::new(0.0, 0.0))
        );
        assert!(buffers.line_buffer.iter().all(|&value| value == 0.0));

        let storage = [
            (send, buffers.transpose.send_buffer.as_ptr().cast::<()>()),
            (
                receive,
                buffers.transpose.receive_buffer.as_ptr().cast::<()>(),
            ),
            (embedding, buffers.embedding_line.as_ptr().cast::<()>()),
            (scratch, buffers.fft_scratch.as_ptr().cast::<()>()),
            (line, buffers.line_buffer.as_ptr().cast::<()>()),
        ];
        for left in 0..storage.len() {
            for right in (left + 1)..storage.len() {
                if storage[left].0 > 0 && storage[right].0 > 0 {
                    assert_ne!(storage[left].1, storage[right].1);
                }
            }
        }
    }
}

#[test]
fn strided_batch_errors_belong_to_the_real_transform() {
    let count = strided_line_count::<R2rError>;
    assert!(matches!(count(0, 2, 0), Ok(0)));
    for result in [count(1, 2, 0), count(0, 2, usize::MAX)] {
        assert!(matches!(
            result,
            Err(R2rError::Fft(FftError::PreparationFailed))
        ));
    }
    assert!(matches!(
        count(5, 2, 2),
        Err(R2rError::LocalR2r(LocalR2rError::NonIntegralBatch))
    ));
    assert!(matches!(
        strided_line_count::<MpiFftError>(5, 2, 2),
        Err(MpiFftError::LocalR2r(LocalR2rError::NonIntegralBatch))
    ));
}
