use std::sync::Arc;

use mpi::topology::Communicator;

use super::*;
use crate::{ExtraShape, MpiTopology};

/// Input `id`'s element at storage slot `slot`.
fn value(id: i64, slot: usize) -> i64 {
    id * 1000 + slot as i64
}

fn storage(id: i64, len: usize) -> Vec<i64> {
    (0..len).map(|slot| value(id, slot)).collect()
}

/// The storage slot that visit `slot` (block `slot / spatial`, lane `slot % spatial`) reads from
/// an input with extents `dims` broadcast to `shape`.
fn broadcast_slot(shape: &[usize], dims: &[usize], spatial: usize, slot: usize) -> usize {
    let (mut block, mut linear, mut stride) = (slot / spatial, 0, 1);
    for (&extent, &dim) in shape.iter().zip(dims) {
        if dim != 1 {
            linear += block % extent * stride;
        }
        block /= extent;
        stride *= dim;
    }
    linear * spatial + slot % spatial
}

fn extra(dims: &[usize]) -> ExtraShape {
    ExtraShape::new(dims.to_vec()).unwrap()
}

/// An order-sensitive fold, so the result fixes the visit order.
fn reduce(acc: i64, x: i64) -> i64 {
    acc.wrapping_mul(1_000_003).wrapping_add(x)
}

/// The reduction over `ranks` equal local partials of `visits` mapped values.
fn expected(ranks: usize, visits: impl Iterator<Item = i64>) -> i64 {
    let partial = visits.fold(0, reduce);
    (0..ranks).fold(0, |acc, _| reduce(acc, partial))
}

/// A pencil with three local points per rank, one whose layout differs, and the communicator.
fn pencils(
    world: &mpi::topology::SimpleCommunicator,
) -> (Arc<Pencil<1, 1>>, Arc<Pencil<1, 1>>, usize) {
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(world, [size]).unwrap();
    let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [3 * size], [0]).unwrap();
    let other = Pencil::<1, 1>::new(topology, [3 * size + 1], [0]).unwrap();
    (pencil, other, size)
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn map_reduce_many_plans_and_visits_broadcast_inputs() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, other, size) = pencils(&world);
    let comm = pencil.topology().communicator();
    let spatial = pencil.local_len();
    let (e21, e13, e31, e2) = (extra(&[2, 1]), extra(&[1, 3]), extra(&[3, 1]), extra(&[2]));
    let (a, b) = (storage(1, 2 * spatial), storage(2, 3 * spatial));
    let (tall, flat) = (storage(3, 3 * spatial), storage(4, 2 * spatial));
    let elsewhere = storage(5, 3 * other.local_len());
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let map = |xs: &[&i64]| *xs[0] * 1_000_000 + *xs[1];
    let run =
        |inputs: &[PencilArrayView<'_, i64, 1, 1>]| map_reduce_many(comm, inputs, 0, map, reduce);

    let want = expected(
        size,
        (0..6 * spatial).map(|slot| {
            value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot)) * 1_000_000
                + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot))
        }),
    );
    assert_eq!(run(&[view(&e21, &a), view(&e13, &b)]), Ok(want));

    // A third input without singleton axes has a stride of 2 on its second axis.
    let e23 = extra(&[2, 3]);
    let c = storage(6, 6 * spatial);
    let want3 = expected(
        size,
        (0..6 * spatial).map(|slot| {
            value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot)) * 1_000_000_000
                + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot)) * 1_000_000
                + value(6, slot)
        }),
    );
    assert_eq!(
        map_reduce_many(
            comm,
            &[view(&e21, &a), view(&e13, &b), view(&e23, &c)],
            0,
            |xs: &[&i64]| *xs[0] * 1_000_000_000 + *xs[1] * 1_000_000 + *xs[2],
            reduce,
        ),
        Ok(want3)
    );

    // Extents that do not broadcast, ranks that differ, and inputs whose layouts differ.
    let precondition = Err(CollectiveError::CollectivePreconditionFailed);
    assert_eq!(run(&[view(&e21, &a), view(&e31, &tall)]), precondition);
    assert_eq!(run(&[view(&e21, &a), view(&e2, &flat)]), precondition);
    let elsewhere_view = PencilArrayView::new(&other, &e13, &elsewhere).unwrap();
    assert_eq!(run(&[view(&e21, &a), elsewhere_view]), precondition);

    // A zero extra extent leaves no visit.
    let (e01, e03) = (extra(&[0, 1]), extra(&[0, 3]));
    let empty = map_reduce_many(
        comm,
        &[
            PencilArrayView::new(&pencil, &e01, &[]).unwrap(),
            PencilArrayView::new(&pencil, &e03, &[]).unwrap(),
        ],
        0,
        |_: &[&i64]| -> i64 { panic!("no element to visit") },
        reduce,
    );
    assert_eq!(empty, Ok(0));
}

/// `prepare_map_reduce_many` agrees on the combined descriptor: each input's descriptor in input
/// order, then the neutral value's bytes. Rank 0 differs in one of them only.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn map_reduce_many_descriptors_cover_inputs_and_neutral() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, _, size) = pencils(&world);
    let comm = pencil.topology().communicator();
    let differs = world.rank() == 0 && size > 1;
    let spatial = pencil.local_len();
    let (e21, e13) = (extra(&[2, 1]), extra(&[1, 3]));
    let (a, b) = (storage(1, 2 * spatial), storage(2, 3 * spatial));
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let map = |xs: &[&i64]| *xs[0] + *xs[1];
    let run = |inputs: &[PencilArrayView<'_, i64, 1, 1>], neutral| {
        map_reduce_many(comm, inputs, neutral, map, reduce)
    };
    let ordered = [view(&e21, &a), view(&e13, &b)];
    let reversed = [view(&e13, &b), view(&e21, &a)];
    let want = expected(
        size,
        (0..6 * spatial).map(|slot| {
            value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot))
                + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot))
        }),
    );
    let mismatch = || {
        if size == 1 {
            Ok(want)
        } else {
            Err(CollectiveError::CollectiveDescriptorMismatch)
        }
    };
    let results = [
        ("agreed", run(&ordered, 0), Ok(want)),
        (
            "neutral bytes",
            run(&ordered, i64::from(differs)),
            mismatch(),
        ),
        (
            "input order",
            run(if differs { &reversed } else { &ordered }, 0),
            mismatch(),
        ),
        ("agreed again", run(&ordered, 0), Ok(want)),
    ];
    for (case, got, want) in results {
        assert_eq!(got, want, "{case}");
    }
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn map_reduce3_broadcasts_three_inputs() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, _, size) = pencils(&world);
    let comm = pencil.topology().communicator();
    let spatial = pencil.local_len();
    let (e21, e13, e31, e23) = (
        extra(&[2, 1]),
        extra(&[1, 3]),
        extra(&[3, 1]),
        extra(&[2, 3]),
    );
    let (a, b, c) = (
        storage(1, 2 * spatial),
        storage(2, 3 * spatial),
        storage(3, 6 * spatial),
    );
    let tall = storage(4, 3 * spatial);
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let map = |x: &i64, y: &i64, z: &i64| *x * 1_000_000_000 + *y * 1_000_000 + *z;

    let want = expected(
        size,
        (0..6 * spatial).map(|slot| {
            value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot)) * 1_000_000_000
                + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot)) * 1_000_000
                + value(3, slot)
        }),
    );
    assert_eq!(
        map_reduce3(
            comm,
            &view(&e21, &a),
            &view(&e13, &b),
            &view(&e23, &c),
            0,
            map,
            reduce
        ),
        Ok(want)
    );
    // The first pair does not broadcast.
    assert_eq!(
        map_reduce3(
            comm,
            &view(&e21, &a),
            &view(&e31, &tall),
            &view(&e23, &c),
            0,
            map,
            reduce
        ),
        Err(CollectiveError::CollectivePreconditionFailed)
    );
}

/// Direct protocol and wire-trace tests for `reserve_agreed_vec`, `prepare_map_reduce_fixed`
/// (`map_reduce2` / `map_reduce3`), `prepare_map_reduce_many`, and `map_reduce_many`.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn reserve_agreed_vec_and_map_reduce_protocols() {
    use crate::preflight::take_wire_trace;
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = usize::try_from(world.rank()).unwrap();
    let rank0 = rank == 0;
    let w = world.as_raw();

    // 1. `reserve_agreed_vec` directly on `world` before any topology setup.
    take_wire_trace();
    assert_eq!(reserve_agreed_vec(&world, 2, Some(7i64)), Ok(vec![7, 7]));
    assert_eq!(take_wire_trace(), [("MIN", "i32", 1, w)]);

    let len = if rank0 { usize::MAX } else { 2 };
    let res = reserve_agreed_vec(&world, len, Some(0i64));
    let want_err = if rank0 {
        CollectiveError::AllocationFailed {
            elements: usize::MAX,
        }
    } else {
        CollectiveError::CollectivePreconditionFailed
    };
    assert_eq!(res, Err(want_err));
    assert_eq!(take_wire_trace(), [("MIN", "i32", 1, w)]);

    // 2. `map_reduce2`, `map_reduce3`, and `map_reduce_many` protocols on Cartesian comm.
    let (pencil, other, size) = pencils(&world);
    let comm = pencil.topology().communicator();
    let cart = comm.as_raw();
    let spatial = pencil.local_len();
    let (e21, e13, e23, e2) = (extra(&[2, 1]), extra(&[1, 3]), extra(&[2, 3]), extra(&[2]));
    let (a, b, c, flat) = (
        storage(1, 2 * spatial),
        storage(2, 3 * spatial),
        storage(3, 6 * spatial),
        storage(4, 2 * spatial),
    );
    let elsewhere = storage(5, 3 * other.local_len());
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let elsewhere_view = PencilArrayView::new(&other, &e13, &elsewhere).unwrap();

    // `map_reduce3` (`prepareFixed`, `common = true`): success emits header, descriptor, 5 gates, allgather.
    take_wire_trace();
    let res3 = map_reduce3(
        comm,
        &view(&e21, &a),
        &view(&e13, &b),
        &view(&e23, &c),
        0,
        |x, y, z| *x + *y + *z,
        reduce,
    );
    assert!(res3.is_ok());
    let trace3 = take_wire_trace();
    assert_eq!(trace3[0], ("MAX", "u64", 10, cart));
    assert_eq!(trace3[1], ("MIN", "i32", 1, cart));
    assert_eq!(trace3[2].0, "MIN");
    assert_eq!(trace3[2].1, "u32");
    assert_eq!(trace3[2].3, cart);
    assert_eq!(trace3[3].0, "MAX");
    assert_eq!(trace3[3].1, "u32");
    assert_eq!(trace3[3].2, trace3[2].2);
    assert_eq!(trace3[3].3, cart);
    assert_eq!(
        &trace3[4..],
        &[
            ("MIN", "i32", 1, cart),
            ("MIN", "i32", 1, cart),
            ("MIN", "i32", 1, cart),
            ("MIN", "i32", 1, cart),
            ("MIN", "i32", 1, cart),
            ("ALLGATHER", "i64", size, cart),
        ]
    );

    // `map_reduce3` descriptor mismatch stops before shape/alignment/stride/count/partials/allgather.
    if size > 1 {
        take_wire_trace();
        assert_eq!(
            map_reduce3(
                comm,
                &view(&e21, &a),
                &view(&e13, &b),
                &view(&e23, &c),
                i64::from(rank0),
                |x, y, z| *x + *y + *z,
                reduce,
            ),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        let bad3 = take_wire_trace();
        assert_eq!(bad3.len(), 4);
        assert_eq!(bad3[0], ("MAX", "u64", 10, cart));
        assert_eq!(bad3[1], ("MIN", "i32", 1, cart));
    }

    // `map_reduce3` alignment failure stops after alignment gate (before strides/counts/partials/allgather).
    take_wire_trace();
    assert_eq!(
        map_reduce3(
            comm,
            &view(&e21, &a),
            &elsewhere_view,
            &view(&e23, &c),
            0,
            |x, y, z| *x + *y + *z,
            reduce,
        ),
        Err(CollectiveError::CollectivePreconditionFailed)
    );
    let align_trace = take_wire_trace();
    assert_eq!(align_trace.len(), 6);

    // `map_reduce2` (`prepareFixed`, `common = false`): broadcast `[2, 1]` x `[1, 5]` -> `[2, 5]` + allgather.
    let e15 = extra(&[1, 5]);
    let b5 = storage(8, 5 * spatial);
    take_wire_trace();
    assert!(map_reduce2(&view(&e21, &a), &view(&e15, &b5), 0, |x, y| *x + *y, reduce,).is_ok());
    let trace2 = take_wire_trace();
    assert_eq!(trace2.last(), Some(&("ALLGATHER", "i64", size, cart)));

    // `map_reduce_many` (`prepareMany` + `mapReduce`): vary values by rank so reversing
    // `partials.into_iter()` fails at >1 ranks, and verify 4-word u64 MAX + ALLGATHER + exact fold.
    let a_ranked: Vec<i64> = a.iter().map(|&v| v + (rank as i64) * 17).collect();
    let ordered = [view(&e21, &a), view(&e13, &b)];
    let ordered_ranked = [view(&e21, &a_ranked), view(&e13, &b)];
    let expected_many = (0..size).fold(0i64, |acc, r| {
        let mut partial = 0i64;
        for j in 0..3 {
            for i in 0..2 {
                for s in 0..spatial {
                    partial = reduce(
                        partial,
                        (a[i * spatial + s] + (r as i64) * 17) + b[j * spatial + s],
                    );
                }
            }
        }
        reduce(acc, partial)
    });
    take_wire_trace();
    assert_eq!(
        map_reduce_many(comm, &ordered_ranked, 0, |xs| *xs[0] + *xs[1], reduce).unwrap(),
        expected_many
    );
    let trace_many = take_wire_trace();
    assert_eq!(trace_many[0], ("MAX", "u64", 10, cart));
    assert_eq!(trace_many[1], ("MAX", "u64", 4, cart));
    assert_eq!(trace_many[2], ("MIN", "i32", 1, cart));
    assert_eq!(trace_many[3].0, "MIN");
    assert_eq!(trace_many[3].1, "u32");
    assert_eq!(trace_many[4].0, "MAX");
    assert_eq!(trace_many[4].1, "u32");
    assert_eq!(trace_many[4].2, trace_many[3].2);
    assert_eq!(
        &trace_many[5..],
        &[
            ("MIN", "i32", 1, cart),
            ("MIN", "i32", 1, cart),
            ("ALLGATHER", "i64", size, cart),
        ]
    );

    // `prepareMany` empty input on all ranks fails at 4-word MAX (LocalFailed).
    take_wire_trace();
    let empty_inputs: [PencilArrayView<'_, i64, 1, 1>; 0] = [];
    assert_eq!(
        map_reduce_many(comm, &empty_inputs, 0, |_| 0, reduce),
        Err(CollectiveError::CollectivePreconditionFailed)
    );
    assert_eq!(
        take_wire_trace(),
        [("MAX", "u64", 10, cart), ("MAX", "u64", 4, cart)]
    );

    if size > 1 {
        // `prepareMany`: rank 0 fails local shape broadcast while peers pass (LocalFailed vs PeerFailed).
        let tall = storage(6, 3 * spatial);
        let e31 = extra(&[3, 1]);
        let bad_local = [view(&e21, &a), view(&e31, &tall)];
        take_wire_trace();
        assert_eq!(
            map_reduce_many(
                comm,
                if rank0 { &bad_local } else { &ordered },
                0,
                |xs| *xs[0] + *xs[1],
                reduce,
            ),
            Err(CollectiveError::CollectivePreconditionFailed)
        );
        assert_eq!(
            take_wire_trace(),
            [("MAX", "u64", 10, cart), ("MAX", "u64", 4, cart)]
        );

        // `prepareMany`: both ranks succeed locally with different descriptor lengths -> LengthMismatch.
        let short_inputs = [view(&e2, &flat), view(&e2, &flat)];
        take_wire_trace();
        assert_eq!(
            map_reduce_many(
                comm,
                if rank0 { &short_inputs } else { &ordered },
                0,
                |xs| *xs[0] + *xs[1],
                reduce,
            ),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert_eq!(
            take_wire_trace(),
            [("MAX", "u64", 10, cart), ("MAX", "u64", 4, cart)]
        );

        // `prepareMany`: header mismatch (different input count) stops after 10-word MAX.
        let single = [view(&e21, &a)];
        take_wire_trace();
        assert_eq!(
            map_reduce_many(
                comm,
                if rank0 { &single } else { &ordered },
                0,
                |xs| *xs[0],
                reduce,
            ),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);

        // `map_reduce3`: same descriptor length with mismatched spatial rank N (2 vs 1) stops at header MAX.
        let pencil2 = Pencil::<2, 1>::new(Arc::clone(pencil.topology()), [size, 2], [0]).unwrap();
        let s2 = storage(7, pencil2.local_len());
        let scalar = ExtraShape::scalar();
        let v2 = PencilArrayView::new(&pencil2, &scalar, &s2).unwrap();
        take_wire_trace();
        let res_n = if rank0 {
            map_reduce3(comm, &v2, &v2, &v2, 0, |x, y, z| *x + *y + *z, reduce)
        } else {
            map_reduce3(
                comm,
                &view(&e23, &c),
                &view(&e23, &c),
                &view(&e23, &c),
                0,
                |x, y, z| *x + *y + *z,
                reduce,
            )
        };
        assert_eq!(res_n, Err(CollectiveError::CollectiveDescriptorMismatch));
        assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);
    }
}
