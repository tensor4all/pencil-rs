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
