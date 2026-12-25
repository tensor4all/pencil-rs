use std::{cell::Cell, sync::Arc};

use mpi::topology::Communicator;
use pencil_array::{CollectiveError, ExtraShape, MpiTopology, Pencil, PencilArray, map_reduce3};

pub fn reduce_i64(x: i64, y: i64) -> i64 {
    x + y
}

fn assert_recovered(topology: &MpiTopology<1>, good: &PencilArray<i64, 1, 1>, size: usize) {
    assert_eq!(
        map_reduce3(
            topology.communicator(),
            &good.view(),
            &good.view(),
            &good.view(),
            0_i64,
            |x, y, z| x + y + z,
            reduce_i64,
        )
        .unwrap(),
        size as i64 * 3
    );
}

pub fn run_map_reduce3_mismatch_retry_suite<C: Communicator>(
    world: &C,
    topology: &Arc<MpiTopology<1>>,
    pencil: &Arc<Pencil<1, 1>>,
) {
    let size = usize::try_from(world.size()).unwrap();
    let scalar =
        |value| PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), value).unwrap();
    let good = scalar(1_i64);
    if size == 1 {
        assert_recovered(topology, &good, size);
        return;
    }

    let rank = usize::try_from(world.rank()).unwrap();
    let check_case =
        |expected: CollectiveError,
         run: &mut dyn FnMut(&Cell<usize>) -> Result<i64, CollectiveError>| {
            let calls = Cell::new(0);
            assert_eq!(run(&calls), Err(expected));
            assert_eq!(calls.get(), 0);
            assert_recovered(topology, &good, size);
        };

    let mismatched = if rank == 0 {
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::new([2]).unwrap(), 1_i64).unwrap()
    } else {
        scalar(1_i64)
    };
    check_case(
        CollectiveError::CollectiveDescriptorMismatch,
        &mut |calls| {
            map_reduce3(
                topology.communicator(),
                &mismatched.view(),
                &mismatched.view(),
                &mismatched.view(),
                0_i64,
                |x, y, z| {
                    calls.set(calls.get() + 1);
                    x + y + z
                },
                reduce_i64,
            )
        },
    );

    let i32_input =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), 1_i32).unwrap();
    let i64_input = scalar(1_i64);
    check_case(
        CollectiveError::CollectiveDescriptorMismatch,
        &mut |calls| {
            if rank == 0 {
                map_reduce3(
                    topology.communicator(),
                    &i32_input.view(),
                    &i32_input.view(),
                    &i32_input.view(),
                    0_i64,
                    |x, y, z| {
                        calls.set(calls.get() + 1);
                        i64::from(*x + *y + *z)
                    },
                    reduce_i64,
                )
            } else {
                map_reduce3(
                    topology.communicator(),
                    &i64_input.view(),
                    &i64_input.view(),
                    &i64_input.view(),
                    0_i64,
                    |x, y, z| {
                        calls.set(calls.get() + 1);
                        x + y + z
                    },
                    reduce_i64,
                )
            }
        },
    );

    check_case(
        CollectiveError::CollectiveDescriptorMismatch,
        &mut |calls| {
            map_reduce3(
                topology.communicator(),
                &good.view(),
                &good.view(),
                &good.view(),
                if rank == 0 { 0_i64 } else { 1_i64 },
                |x, y, z| {
                    calls.set(calls.get() + 1);
                    x + y + z
                },
                reduce_i64,
            )
        },
    );

    let other_topology = MpiTopology::<1>::new(world, [size]).unwrap();
    let other_pencil = Pencil::<1, 1>::new(other_topology, [size], [0]).unwrap();
    let other =
        PencilArray::from_elem(Arc::clone(&other_pencil), ExtraShape::scalar(), 1_i64).unwrap();
    let last = if rank == 0 { &other } else { &good };
    check_case(
        CollectiveError::CollectivePreconditionFailed,
        &mut |calls| {
            map_reduce3(
                topology.communicator(),
                &good.view(),
                &good.view(),
                &last.view(),
                0_i64,
                |x, y, z| {
                    calls.set(calls.get() + 1);
                    x + y + z
                },
                reduce_i64,
            )
        },
    );

    let reduce_calls = Cell::new(0);
    check_case(
        CollectiveError::CollectiveDescriptorMismatch,
        &mut |map_calls| {
            if rank == 0 {
                map_reduce3(
                    topology.communicator(),
                    &good.view(),
                    &good.view(),
                    &good.view(),
                    0_i64,
                    |x, y, z| {
                        map_calls.set(map_calls.get() + 1);
                        x + y + z
                    },
                    |x, y| {
                        reduce_calls.set(reduce_calls.get() + 1);
                        x + y
                    },
                )
            } else {
                pencil_array::map_reduce_many(
                    topology.communicator(),
                    &[good.view()],
                    0_i64,
                    |xs| {
                        map_calls.set(map_calls.get() + 1);
                        *xs[0]
                    },
                    |x, y| {
                        reduce_calls.set(reduce_calls.get() + 1);
                        x + y
                    },
                )
            }
        },
    );
    assert_eq!(reduce_calls.get(), 0);
}
