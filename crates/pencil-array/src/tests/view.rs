use std::{ops::Range, sync::Arc};

use mpi::traits::*;

use super::{PencilArrayView, PencilArrayViewMut};
use crate::{
    ArrayError, AxisPermutation, ExtraShape, GeometryError, LocalGridError, LocalTransposeError,
    LocalTransposePlan, ManyPencilArray, MpiTopology, Pencil, PointToPointTransposePlan,
    TransposeError, TransposeWorkspace,
    point_to_point_transpose::{test_trace_event, test_trace_finish, test_trace_start},
};

/// A `[2 * size + 1, 3]` pencil split along axis 0 and stored with axis 1 fastest, and the global
/// range of axis 0 this rank owns. Local `(x, y)` of extra index `e` is at
/// `e * 3 * nx + y + 3 * x`.
fn permuted_pencil(world: &impl Communicator) -> (Arc<Pencil<2, 1>>, Range<usize>) {
    let size = world.size() as usize;
    let rank = world.rank() as usize;
    let topology = MpiTopology::<1>::new(world, [size]).unwrap();
    let length = 2 * size + 1;
    let pencil = Pencil::<2, 1>::new_permuted(
        topology,
        [length, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    (pencil, length * rank / size..length * (rank + 1) / size)
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn view_from_slice_checks_the_storage_length() {
    let universe = mpi::initialize().unwrap();
    let (pencil, owned) = permuted_pencil(&universe.world());
    let extra = ExtraShape::new([2]).unwrap();
    let required = 6 * owned.len();
    let storage = vec![0_u8; required + 1];
    assert!(PencilArrayView::from_slice(&pencil, &extra, &storage[..required]).is_ok());
    for actual in [required - 1, required + 1] {
        assert_eq!(
            PencilArrayView::from_slice(&pencil, &extra, &storage[..actual]).unwrap_err(),
            ArrayError::StorageLengthMismatch { required, actual },
        );
    }
    let huge = ExtraShape::new([usize::MAX]).unwrap();
    assert_eq!(
        PencilArrayView::from_slice(&pencil, &huge, &storage).unwrap_err(),
        ArrayError::Geometry(GeometryError::SizeOverflow),
    );
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn view_get_local_reads_permuted_offsets() {
    let universe = mpi::initialize().unwrap();
    let (pencil, owned) = permuted_pencil(&universe.world());
    let extra = ExtraShape::new([2]).unwrap();
    let nx = owned.len();
    let storage: Vec<usize> = (0..6 * nx).collect();
    let view = PencilArrayView::from_slice(&pencil, &extra, &storage).unwrap();
    for e in 0..2 {
        for x in 0..nx {
            for y in 0..3 {
                assert_eq!(
                    view.get_local(&[e], [x, y]),
                    Some(&(e * 3 * nx + y + 3 * x))
                );
            }
        }
    }
    for (extra_indices, spatial) in [
        (&[][..], [0, 0]),
        (&[2], [0, 0]),
        (&[0], [nx, 0]),
        (&[0], [0, 3]),
    ] {
        assert_eq!(view.get_local(extra_indices, spatial), None);
    }
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn view_get_global_reads_owned_slots() {
    let universe = mpi::initialize().unwrap();
    let (pencil, owned) = permuted_pencil(&universe.world());
    let extra = ExtraShape::new([2]).unwrap();
    let nx = owned.len();
    let storage: Vec<usize> = (0..6 * nx).collect();
    let view = PencilArrayView::from_slice(&pencil, &extra, &storage).unwrap();
    for e in 0..2 {
        for gx in 0..pencil.global_shape()[0] {
            for y in 0..3 {
                let expected = owned
                    .contains(&gx)
                    .then(|| e * 3 * nx + y + 3 * (gx - owned.start));
                assert_eq!(view.get_global(&[e], [gx, y]).copied(), expected);
            }
        }
    }
    assert_eq!(view.get_global(&[0], [owned.start, 3]), None);
    assert_eq!(view.get_global(&[], [owned.start, 0]), None);
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn view_get_global_mut_writes_owned_slots() {
    let universe = mpi::initialize().unwrap();
    let (pencil, owned) = permuted_pencil(&universe.world());
    let extra = ExtraShape::new([2]).unwrap();
    let nx = owned.len();
    let mut storage = vec![usize::MAX; 6 * nx];
    {
        let mut view = PencilArrayViewMut::from_slice_mut(&pencil, &extra, &mut storage).unwrap();
        for e in 0..2 {
            for gx in 0..pencil.global_shape()[0] {
                for y in 0..3 {
                    match view.get_global_mut(&[e], [gx, y]) {
                        Some(slot) => *slot = 1000 * e + 10 * gx + y,
                        None => assert!(!owned.contains(&gx)),
                    }
                }
            }
        }
        assert!(view.get_global_mut(&[0], [owned.start, 3]).is_none());
    }
    for e in 0..2 {
        for x in 0..nx {
            for y in 0..3 {
                let value = 1000 * e + 10 * (owned.start + x) + y;
                assert_eq!(storage[e * 3 * nx + y + 3 * x], value);
            }
        }
    }
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn view_local_grid_iterates_the_owned_points() {
    let universe = mpi::initialize().unwrap();
    let (pencil, owned) = permuted_pencil(&universe.world());
    let extra = ExtraShape::scalar();
    let storage = vec![0_u8; pencil.local_len()];
    let view = PencilArrayView::from_slice(&pencil, &extra, &storage).unwrap();
    let length = pencil.global_shape()[0];
    let xs: Vec<usize> = (0..length).collect();
    let ys = [0, 1, 2];
    assert_eq!(
        view.local_grid([&xs[..length - 1], &ys[..]]).unwrap_err(),
        LocalGridError::AxisLengthMismatch {
            axis: 0,
            expected: length,
            actual: length - 1,
        },
    );
    assert_eq!(
        view.local_grid([&xs[..], &ys[..2]]).unwrap_err(),
        LocalGridError::AxisLengthMismatch {
            axis: 1,
            expected: 3,
            actual: 2,
        },
    );
    let grid = view.local_grid([&xs[..], &ys[..]]).unwrap();
    let points: Vec<[usize; 2]> = grid.iter().map(|point| point.map(|c| *c)).collect();
    let expected: Vec<[usize; 2]> = owned.flat_map(|x| ys.map(|y| [x, y])).collect();
    assert_eq!(points, expected);
}

#[test]
fn views_validate_storage_and_expose_permuted_local_layout() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    if world.size() != 1 {
        let topology = MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
        check_callback_schedule(&topology);
        if matches!(world.size(), 4 | 6) {
            let grid = MpiTopology::<2>::new(&world, [world.size() as usize / 2, 2]).unwrap();
            check_send_order(&grid, [11, 7, 5]);
            check_send_order(&grid, [2, 1, 5]);
        }
        check_packed_self(&topology);
        return;
    }

    let topology = MpiTopology::<1>::new(&world, [1]).unwrap();
    let pencil = Pencil::<2, 1>::new_permuted(
        Arc::clone(&topology),
        [2, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra_shape = ExtraShape::new([2]).unwrap();
    let destination = pencil
        .with_permutation(AxisPermutation::new([0, 1]).unwrap())
        .unwrap();

    // `ManyPencilArray` registry and write guards come first, so their kernels are not reached
    // through another entry before. `from_vec_preserving` returns the storage with every error.
    let pair = || vec![Arc::clone(&pencil), Arc::clone(&destination)];
    let preserving = |pencils, active, storage: Vec<i32>| {
        ManyPencilArray::from_vec_preserving(pencils, active, extra_shape.clone(), storage)
    };
    let short: Vec<i32> = (0..11).collect();
    let (error, returned) = preserving(Vec::new(), 0, short.clone()).unwrap_err();
    assert_eq!(error, ArrayError::IncompatiblePencils);
    assert_eq!(returned, short);
    let (error, returned) = preserving(pair(), 0, short.clone()).unwrap_err();
    assert_eq!(
        error,
        ArrayError::StorageLengthMismatch {
            required: 12,
            actual: 11,
        },
    );
    assert_eq!(returned, short);
    let (error, returned) = preserving(pair(), 2, short.clone()).unwrap_err();
    assert_eq!(
        error,
        ArrayError::InvalidActiveLayout {
            index: 2,
            layout_count: 2,
        },
    );
    assert_eq!(returned, short);
    let reshaped = destination.with_global_shape([3, 3]).unwrap();
    let (error, returned) =
        preserving(vec![Arc::clone(&pencil), reshaped], 0, short.clone()).unwrap_err();
    assert_eq!(error, ArrayError::IncompatiblePencils);
    assert_eq!(returned, short);
    let doubled = vec![Arc::clone(&pencil), Arc::clone(&pencil)];
    let (error, returned) = preserving(doubled, 0, short.clone()).unwrap_err();
    assert_eq!(error, ArrayError::IncompatiblePencils);
    assert_eq!(returned, short);
    let mut tripled = pair();
    tripled.push(Arc::clone(&pencil));
    let (error, returned) = preserving(tripled, 0, short.clone()).unwrap_err();
    assert_eq!(error, ArrayError::IncompatiblePencils);
    assert_eq!(returned, short);
    let exact: Vec<i32> = (0..12).collect();
    let preserved = preserving(pair(), 1, exact.clone()).unwrap();
    assert_eq!(preserved.active_index().unwrap(), 1);
    assert_eq!(preserved.into_storage(), exact);

    // `begin_in_place_write` poisons a valid array and rejects a poisoned one; `commit` publishes
    // a registered layout and keeps the array poisoned otherwise.
    let mut guarded = preserving(pair(), 0, vec![0; 12]).unwrap();
    let _ = guarded.begin_in_place_write().unwrap();
    assert_eq!(guarded.active_index().unwrap_err(), ArrayError::Poisoned);
    assert_eq!(
        guarded.begin_in_place_write().unwrap_err(),
        ArrayError::Poisoned
    );
    let mut guarded = preserving(pair(), 0, vec![0; 12]).unwrap();
    let guard = guarded.begin_in_place_write().unwrap();
    assert_eq!(
        guard.commit(2).unwrap_err(),
        ArrayError::InvalidActiveLayout {
            index: 2,
            layout_count: 2,
        },
    );
    assert_eq!(guarded.active_index().unwrap_err(), ArrayError::Poisoned);
    let mut guarded = preserving(pair(), 0, vec![0; 12]).unwrap();
    guarded.begin_in_place_write().unwrap().commit(1).unwrap();
    assert_eq!(guarded.active_index().unwrap(), 1);
    guarded.begin_in_place_write().unwrap().commit(0).unwrap();
    assert_eq!(guarded.active_index().unwrap(), 0);

    assert_eq!(
        PencilArrayView::new(&pencil, &extra_shape, &[0; 11]).unwrap_err(),
        ArrayError::StorageLengthMismatch {
            required: 12,
            actual: 11,
        },
    );
    assert_eq!(
        PencilArrayView::new(&pencil, &extra_shape, &[0; 13]).unwrap_err(),
        ArrayError::StorageLengthMismatch {
            required: 12,
            actual: 13,
        },
    );
    let mut short_storage = [0; 11];
    assert_eq!(
        PencilArrayViewMut::new(&pencil, &extra_shape, &mut short_storage).unwrap_err(),
        ArrayError::StorageLengthMismatch {
            required: 12,
            actual: 11,
        },
    );

    let storage: Vec<_> = (0..12).collect();
    let view = PencilArrayView::new(&pencil, &extra_shape, &storage).unwrap();
    // `local_grid` reports the first short axis; otherwise its iterator visits the owned
    // coordinates in memory order (axis 1 fastest here), stepped by hand.
    let (xs, ys) = ([10, 11], [20, 21, 22]);
    assert_eq!(
        view.local_grid([&xs[..1], &ys[..2]]).unwrap_err(),
        LocalGridError::AxisLengthMismatch {
            axis: 0,
            expected: 2,
            actual: 1,
        },
    );
    assert_eq!(
        view.local_grid([&xs[..], &ys[..2]]).unwrap_err(),
        LocalGridError::AxisLengthMismatch {
            axis: 1,
            expected: 3,
            actual: 2,
        },
    );
    let grid = view.local_grid([&xs[..], &ys[..]]).unwrap();
    let mut points = grid.iter();
    for expected in [[10, 20], [10, 21], [10, 22], [11, 20], [11, 21], [11, 22]] {
        assert_eq!(points.next().map(|point| point.map(|c| *c)), Some(expected));
    }
    assert!(points.next().is_none());
    assert!(std::ptr::eq(view.pencil(), pencil.as_ref()));
    assert_eq!(view.extra_shape(), &extra_shape);
    assert_eq!(view.local_spatial_shape(), [2, 3]);
    assert_eq!(view.local_spatial_memory_shape(), [3, 2]);
    assert_eq!(view.logical_shape(), [2, 3, 2]);
    assert_eq!(view.memory_shape(), [3, 2, 2]);
    assert_eq!(view.len(), 12);
    assert!(!view.is_empty());
    assert_eq!(view.as_slice(), storage.as_slice());
    assert_eq!(view.get_local(&[1], [1, 2]), Some(&11));
    assert_eq!(view.get_local(&[0], [1, 0]), Some(&3));
    assert_eq!(view.get_local(&[0], [0, 1]), Some(&1));
    assert_eq!(view.get_local(&[], [1, 2]), None);
    assert_eq!(view.get_local(&[2], [1, 2]), None);
    assert_eq!(view.get_local(&[0], [2, 0]), None);
    assert_eq!(view.get_local(&[0], [0, 3]), None);

    let mut storage: Vec<_> = (0..12).collect();
    {
        let mut view = PencilArrayViewMut::new(&pencil, &extra_shape, &mut storage).unwrap();
        assert_eq!(view.logical_shape(), [2, 3, 2]);
        assert_eq!(view.memory_shape(), [3, 2, 2]);
        assert_eq!(view.get_local(&[0], [1, 2]), Some(&5));
        assert_eq!(view.get_local(&[0], [1, 0]), Some(&3));
        assert_eq!(view.get_local(&[0], [0, 1]), Some(&1));
        *view.get_local_mut(&[0], [1, 2]).unwrap() = 99;
        view.as_mut_slice()[0] = 77;
    }
    assert_eq!(storage[5], 99);
    assert_eq!(storage[0], 77);

    let transpose_plan =
        LocalTransposePlan::new(Arc::clone(&pencil), Arc::clone(&destination)).unwrap();

    let mut many = ManyPencilArray::from_vec(
        vec![Arc::clone(&pencil), Arc::clone(&destination)],
        0,
        extra_shape.clone(),
        (0..12).collect(),
    )
    .unwrap();
    let expected_logical = {
        let view = many.active_view().unwrap();
        let mut values = Vec::new();
        for extra_index in 0..2 {
            for x in 0..2 {
                for y in 0..3 {
                    values.push(*view.get_local(&[extra_index], [x, y]).unwrap());
                }
            }
        }
        values
    };
    let buf_meta = |v: &Vec<i32>| (v.as_ptr(), v.len(), v.capacity());
    let assert_buf_unchanged = |v: &Vec<i32>, before: &[i32], meta: (*const i32, usize, usize)| {
        assert_eq!(v.as_slice(), before);
        assert_eq!(buf_meta(v), meta);
    };
    let tail = [0xfeed_i32, 0xcafe_i32, 0xbeef_i32];
    let mut send = Vec::with_capacity(32);
    send.resize(12, 0);
    send.extend_from_slice(&tail);
    let send_meta = buf_meta(&send);
    let receive = vec![0x1234_i32, 0x5678_i32];
    let receive_before = receive.clone();
    let receive_meta = buf_meta(&receive);
    let mut workspace = TransposeWorkspace::from_vecs(send, receive);
    transpose_plan
        .execute_in_place_with_transpose_workspace(&mut many, &mut workspace)
        .unwrap();
    assert!(
        many.active_pencil()
            .unwrap()
            .same_layout(destination.as_ref())
    );
    {
        let view = many.active_view().unwrap();
        let mut index = 0;
        for extra_index in 0..2 {
            for x in 0..2 {
                for y in 0..3 {
                    assert_eq!(
                        view.get_local(&[extra_index], [x, y]),
                        Some(&expected_logical[index])
                    );
                    index += 1;
                }
            }
        }
        assert_eq!(index, expected_logical.len());
    }
    let expected_staged: Vec<_> = (0..12).collect();
    assert_eq!(&workspace.send_buffer[..12], expected_staged.as_slice());
    assert_eq!(&workspace.send_buffer[12..], &tail);
    assert_eq!(buf_meta(&workspace.send_buffer), send_meta);
    assert_buf_unchanged(&workspace.receive_buffer, &receive_before, receive_meta);

    let mut short_many = ManyPencilArray::from_vec(
        vec![Arc::clone(&pencil), Arc::clone(&destination)],
        0,
        extra_shape,
        (0..12).collect(),
    )
    .unwrap();
    let short_values = short_many.active_view().unwrap().as_slice().to_vec();
    let mut short_send = Vec::with_capacity(12);
    short_send.resize(11, 0);
    let short_send_before = short_send.clone();
    let short_send_meta = buf_meta(&short_send);
    let short_receive = vec![0x9abc_i32, 0xdef0_i32];
    let short_receive_before = short_receive.clone();
    let short_receive_meta = buf_meta(&short_receive);
    let mut short_workspace = TransposeWorkspace::from_vecs(short_send, short_receive);
    assert!(matches!(
        transpose_plan
            .execute_in_place_with_transpose_workspace(&mut short_many, &mut short_workspace,),
        Err(LocalTransposeError::ScratchTooSmall {
            required: 12,
            actual: 11,
        })
    ));
    assert!(
        short_many
            .active_pencil()
            .unwrap()
            .same_layout(pencil.as_ref())
    );
    assert_eq!(short_many.active_view().unwrap().as_slice(), short_values);
    assert_buf_unchanged(
        &short_workspace.send_buffer,
        &short_send_before,
        short_send_meta,
    );
    assert_buf_unchanged(
        &short_workspace.receive_buffer,
        &short_receive_before,
        short_receive_meta,
    );

    check_callback_schedule(&topology);
    check_packed_self(&topology);
}

fn check_packed_self(topology: &Arc<MpiTopology<1>>) {
    use crate::point_to_point_transpose::{FAIL_RESERVATION, POST_TRACE};
    let rank = topology.subcommunicator(0).rank() as usize;
    let size = topology.size();
    let src = Pencil::new(topology.clone(), [3, 5], [0]).unwrap();
    let dst = Pencil::new(topology.clone(), [3, 5], [1]).unwrap();
    let plan = PointToPointTransposePlan::new(src.clone(), dst.clone()).unwrap();
    let xs = &src.local_ranges()[0];
    let ys = &dst.local_ranges()[1];
    let send_start = xs.len() * ys.start;
    let recv_start = ys.len() * xs.start;
    if size == 2 && rank == 1 {
        assert_eq!((send_start, recv_start), (4, 3));
    }
    for batch in [1, 3] {
        let extra = ExtraShape::new([batch]).unwrap();
        let req = plan.workspace_requirements(&extra).unwrap();
        let mut ws =
            TransposeWorkspace::from_vecs(vec![-1; req.send_len], vec![-2; req.receive_len]);
        let mut array =
            ManyPencilArray::from_elem(vec![src.clone(), dst.clone()], 0, extra.clone(), 0_i32)
                .unwrap();
        let values = |x: usize, y: usize, b: usize| (1 + x + 3 * y + 15 * b) as i32;
        let source: Vec<_> = (0..batch)
            .flat_map(|b| (0..5).flat_map(move |y| xs.clone().map(move |x| values(x, y, b))))
            .collect();
        let expected: Vec<_> = (0..batch)
            .flat_map(|b| {
                ys.clone()
                    .flat_map(move |y| (0..3).map(move |x| values(x, y, b)))
            })
            .collect();
        array
            .active_view_mut()
            .unwrap()
            .as_mut_slice()
            .copy_from_slice(&source);
        // Rank 0 fails its own reservation; the others see the agreed peer failure.
        let reservation_error = if rank == 0 {
            TransposeError::PreparationFailed
        } else {
            TransposeError::CollectivePreconditionFailed
        };
        POST_TRACE.with_borrow_mut(Vec::clear);
        let mut out = vec![-3; expected.len()];
        FAIL_RESERVATION.set(rank == 0);
        assert_eq!(
            plan.execute_views(
                array.active_view().unwrap(),
                PencilArrayViewMut::new(&dst, &extra, &mut out).unwrap(),
                &mut ws,
            ),
            Err(reservation_error.clone())
        );
        assert!(out.iter().all(|&x| x == -3));
        FAIL_RESERVATION.set(rank == 0);
        assert_eq!(
            plan.execute_in_place(&mut array, &mut ws),
            Err(reservation_error)
        );
        assert!(POST_TRACE.take().is_empty());
        assert_eq!(array.active_view().unwrap().as_slice(), source);
        assert!(ws.send_buffer.iter().all(|&x| x == -1));
        assert!(ws.receive_buffer.iter().all(|&x| x == -2));
        if batch == 1 {
            plan.execute_in_place_with_timing(&mut array, &mut ws)
                .unwrap();
        } else {
            plan.execute_in_place_with_callback(&mut array, &mut ws, |data| {
                assert_eq!(data, expected);
                Ok::<_, ()>(())
            })
            .unwrap();
        }
        assert_eq!(array.active_view().unwrap().as_slice(), expected);
        let len = xs.len() * ys.len() * batch;
        assert!(
            ws.receive_buffer[recv_start * batch..recv_start * batch + len]
                .iter()
                .all(|&x| x == -2)
        );
        assert!(
            ws.send_buffer[send_start * batch..send_start * batch + len]
                .iter()
                .all(|&x| x > 0)
        );
        let posts = POST_TRACE.take();
        assert!(posts.iter().all(|&(_, peer)| peer as usize != rank));
        for send in [false, true] {
            let count = (0..size)
                .filter(|&i| {
                    let (extent, active) = if send {
                        (5, !xs.is_empty())
                    } else {
                        (3, !ys.is_empty())
                    };
                    i != rank && active && extent * i / size < extent * (i + 1) / size
                })
                .count();
            assert_eq!(posts.iter().filter(|(s, _)| *s == send).count(), count);
        }
    }
}

fn check_send_order(topology: &Arc<MpiTopology<2>>, shape: [usize; 3]) {
    use crate::point_to_point_transpose::{SEND_TRACE, WAIT_TRACE};

    let src = Pencil::new(Arc::clone(topology), shape, [0, 2]).unwrap();
    let dst = Pencil::new(Arc::clone(topology), shape, [1, 2]).unwrap();
    let plan = PointToPointTransposePlan::new(src.clone(), dst.clone()).unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let req = plan.workspace_requirements(&extra).unwrap();
    let mut ws = TransposeWorkspace::from_vecs(vec![0; req.send_len], vec![0; req.receive_len]);
    let mut array =
        ManyPencilArray::from_elem(vec![src.clone(), dst.clone()], 0, extra.clone(), 0_i32)
            .unwrap();
    let mut out = vec![0; req.receive_len];
    let comm = topology.subcommunicator(0);
    for in_place in [false, true] {
        SEND_TRACE.with_borrow_mut(Vec::clear);
        WAIT_TRACE.with_borrow_mut(Vec::clear);
        if in_place {
            plan.execute_in_place(&mut array, &mut ws).unwrap();
        } else {
            plan.execute_views_with_callback(
                array.active_view().unwrap(),
                PencilArrayViewMut::new(&dst, &extra, &mut out).unwrap(),
                &mut ws,
                |_| Ok::<_, ()>(()),
            )
            .unwrap();
        }
        let peers: Vec<_> = (0..comm.size())
            .map(|step| (comm.rank() + step) % comm.size())
            .filter(|&peer| {
                let mut coord = [0];
                comm.rank_to_coordinates_into(peer, &mut coord);
                let i = coord[0] as usize;
                let n = comm.size() as usize;
                peer != comm.rank()
                    && src.local_len() != 0
                    && shape[1] * i / n < shape[1] * (i + 1) / n
            })
            .collect();
        let sent = SEND_TRACE.take();
        assert_eq!(sent.iter().map(|x| x.0).collect::<Vec<_>>(), peers);
        assert_eq!(
            WAIT_TRACE.take(),
            sent.iter().map(|x| x.1).collect::<Vec<_>>()
        );
    }
}

fn check_callback_schedule(topology: &Arc<MpiTopology<1>>) {
    let src = Pencil::<2, 1>::new(Arc::clone(topology), [2, 3], [0]).unwrap();
    let dst = Pencil::<2, 1>::new_permuted(
        Arc::clone(topology),
        [2, 3],
        [1],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let plan = PointToPointTransposePlan::new(Arc::clone(&src), Arc::clone(&dst)).unwrap();
    let req = plan.workspace_requirements(&extra).unwrap();
    let mut ws = TransposeWorkspace::from_vecs(vec![0; req.send_len], vec![0; req.receive_len]);
    let src_buf = vec![0_i32; src.local_len() * 2];
    let mut dst_buf = vec![0_i32; dst.local_len() * 2];
    test_trace_start();
    plan.execute_views_with_callback(
        PencilArrayView::new(&src, &extra, &src_buf).unwrap(),
        PencilArrayViewMut::new(&dst, &extra, &mut dst_buf).unwrap(),
        &mut ws,
        |_values| {
            test_trace_event("callback");
            Ok::<_, ()>(())
        },
    )
    .unwrap();
    assert_eq!(test_trace_finish(), ["unpack", "callback", "send_wait"]);
}
