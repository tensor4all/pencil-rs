use std::{sync::Arc, time::Duration};

use mpi::traits::*;

use super::{TIMING_SAMPLES, TransposeError, TransposeTiming, TransposeWorkspace};
use crate::{
    AllToAllvTransposePlan, ExtraShape, ManyPencilArray, MpiTopology, Pencil, PencilArray,
    PointToPointTransposePlan,
    preflight::take_header_keys,
    transpose_kernel::TimingStep::{self, *},
};

fn check(alltoallv: bool, in_place: bool, timed: bool, word: u64) {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let topology = MpiTopology::new(&world, [world.size() as usize]).unwrap();
    let src = Pencil::new(Arc::clone(&topology), [7, 9], [0]).unwrap();
    let dst = Pencil::new(topology, [7, 9], [1]).unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let source = PencilArray::from_elem(Arc::clone(&src), extra.clone(), 19_u64).unwrap();
    let all = AllToAllvTransposePlan::new(Arc::clone(&src), Arc::clone(&dst)).unwrap();
    let p2p = PointToPointTransposePlan::new(Arc::clone(&src), Arc::clone(&dst)).unwrap();
    let req = all.workspace_requirements(&extra).unwrap();
    let phases: &[TimingStep] = if !timed {
        &[]
    } else if alltoallv {
        &[Pack, CollectiveWait, Unpack, Total]
    } else {
        &[Pack, PostReceive, ReceiveWait, SendWait, Unpack, Total]
    };
    let sample = |s| {
        phases
            .iter()
            .position(|&p| p == s)
            .map_or(Duration::ZERO, |i| Duration::from_nanos(i as u64 + 1))
    };
    let expected_timing = timed.then(|| TransposeTiming {
        pack: sample(Pack),
        post_receive: sample(PostReceive),
        receive_wait: sample(ReceiveWait),
        collective_wait: sample(CollectiveWait),
        unpack: sample(Unpack),
        send_wait: sample(SendWait),
        total: sample(Total),
    });

    for short in [true, false] {
        let send_len = req.send_len - usize::from(short && world.rank() == 0);
        let mut ws = TransposeWorkspace::from_vecs(vec![23; send_len], vec![29; req.receive_len]);
        let mut destination = PencilArray::from_elem(Arc::clone(&dst), extra.clone(), 31).unwrap();
        let mut array = ManyPencilArray::from_elem(
            vec![Arc::clone(&src), Arc::clone(&dst)],
            0,
            extra.clone(),
            19,
        )
        .unwrap();
        let array_before = array.active_view().unwrap().as_slice().to_vec();
        take_header_keys();
        TIMING_SAMPLES.with_borrow_mut(|s| *s = Some(Vec::new()));
        let result = match (alltoallv, in_place, timed) {
            (true, false, false) => all
                .execute_views(source.view(), destination.view_mut(), &mut ws)
                .map(|()| None),
            (true, true, false) => all.execute_in_place(&mut array, &mut ws).map(|()| None),
            (false, false, false) => p2p
                .execute_views(source.view(), destination.view_mut(), &mut ws)
                .map(|()| None),
            (false, true, false) => p2p.execute_in_place(&mut array, &mut ws).map(|()| None),
            (true, false, true) => all
                .execute_views_with_timing(source.view(), destination.view_mut(), &mut ws)
                .map(Some),
            (true, true, true) => all
                .execute_in_place_with_timing(&mut array, &mut ws)
                .map(Some),
            (false, false, true) => p2p
                .execute_views_with_timing(source.view(), destination.view_mut(), &mut ws)
                .map(Some),
            (false, true, true) => p2p
                .execute_in_place_with_timing(&mut array, &mut ws)
                .map(Some),
        };
        let trace = TIMING_SAMPLES.with_borrow_mut(|s| s.take().unwrap());
        let headers = take_header_keys();
        assert_eq!(headers.len(), 1);
        assert_eq!(headers[0].1, word, "execute header operation word");
        if short {
            let expected = if world.rank() == 0 {
                TransposeError::WorkspaceTooSmall {
                    send_required: req.send_len,
                    send_len,
                    receive_required: req.receive_len,
                    receive_len: req.receive_len,
                }
            } else {
                TransposeError::CollectivePreconditionFailed
            };
            assert_eq!(result, Err(expected));
            assert!(
                trace.is_empty(),
                "no phase or total sample on rejection: {trace:?}"
            );
            assert!(ws.send_buffer.iter().all(|&x| x == 23));
            assert!(ws.receive_buffer.iter().all(|&x| x == 29));
            assert_eq!(array.active_view().unwrap().as_slice(), array_before);
            assert!(array.active_pencil().unwrap().same_layout(&src));
            assert!(destination.as_slice().iter().all(|&x| x == 31));
        } else {
            assert_eq!(trace, phases, "phase order");
            assert_eq!(result.unwrap(), expected_timing, "published phase fields");
            if in_place {
                assert!(array.active_pencil().unwrap().same_layout(&dst));
                assert!(
                    array
                        .active_view()
                        .unwrap()
                        .as_slice()
                        .iter()
                        .all(|&x| x == 19)
                );
            } else {
                assert!(destination.as_slice().iter().all(|&x| x == 19));
            }
        }
    }
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn alltoallv_views() {
    check(true, false, false, 2);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn alltoallv_in_place() {
    check(true, true, false, 3);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn p2p_views() {
    check(false, false, false, 5);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn p2p_in_place() {
    check(false, true, false, 6);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn alltoallv_timed_views() {
    check(true, false, true, 0x10004);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn alltoallv_timed_in_place() {
    check(true, true, true, 0x10005);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn p2p_timed_views() {
    check(false, false, true, 0x10002);
}

#[test]
#[ignore = "run in an isolated MPI process"]
fn p2p_timed_in_place() {
    check(false, true, true, 0x10003);
}
