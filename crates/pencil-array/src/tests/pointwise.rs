use std::sync::Arc;

use mpi::topology::Communicator;

use super::*;
use crate::{ExtraShape, MpiTopology, Pencil};

/// Input `id`'s element at storage slot `slot`.
fn value(id: i64, slot: usize) -> i64 {
    id * 1000 + slot as i64
}

fn storage(id: i64, len: usize) -> Vec<i64> {
    (0..len).map(|slot| value(id, slot)).collect()
}

/// The storage slot that output slot `slot` reads from an input with extents `dims`: the
/// output block's column-major extra coordinates, singleton axes at zero, then the lane.
fn broadcast_slot(output: &[usize], dims: &[usize], spatial: usize, slot: usize) -> usize {
    let (mut block, mut linear, mut stride) = (slot / spatial, 0, 1);
    for (&extent, &dim) in output.iter().zip(dims) {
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

/// A pencil with three local points per rank and one whose layout differs from it.
fn pencils(world: &mpi::topology::SimpleCommunicator) -> (Arc<Pencil<1, 1>>, Arc<Pencil<1, 1>>) {
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(world, [size]).unwrap();
    let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [3 * size], [0]).unwrap();
    let other = Pencil::<1, 1>::new(topology, [3 * size + 1], [0]).unwrap();
    (pencil, other)
}

fn input_error(index: usize, source: PointwiseError) -> Result<(), MultiInputError> {
    Err(MultiInputError::Input { index, source })
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn many_views_validate_and_read_block_bases() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, other) = pencils(&world);
    let spatial = pencil.local_len();
    let (e21, e13, e23, e2, e33) = (
        extra(&[2, 1]),
        extra(&[1, 3]),
        extra(&[2, 3]),
        extra(&[2]),
        extra(&[3, 3]),
    );
    let (a, b) = (storage(1, 2 * spatial), storage(2, 3 * spatial));
    let (rank1, wide) = (storage(3, 2 * spatial), storage(4, 9 * spatial));
    let elsewhere = storage(5, 2 * other.local_len());
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let mut out = vec![-1_i64; 6 * spatial];
    let combine = |xs: &[&i64]| *xs[0] * 1_000_000 + *xs[1];

    let run = |out: &mut [i64], inputs: &[PencilArrayView<'_, i64, 1, 1>]| {
        pointwise_many_views(
            inputs,
            PencilArrayViewMut::new(&pencil, &e23, out).unwrap(),
            combine,
        )
    };
    assert_eq!(run(&mut out, &[]), Err(MultiInputError::EmptyInputs));
    let elsewhere_view = PencilArrayView::new(&other, &e21, &elsewhere).unwrap();
    assert_eq!(
        run(&mut out, &[view(&e21, &a), elsewhere_view]),
        input_error(1, PointwiseError::IncompatiblePencils)
    );
    assert_eq!(
        run(&mut out, &[view(&e2, &rank1), view(&e13, &b)]),
        input_error(
            0,
            PointwiseError::ExtraRankMismatch {
                expected: 2,
                actual: 1
            }
        )
    );
    assert_eq!(
        run(&mut out, &[view(&e21, &a), view(&e33, &wide)]),
        input_error(
            1,
            PointwiseError::ExtraExtentMismatch {
                axis: 0,
                output: 2,
                input: 3
            }
        )
    );
    assert!(
        out.iter().all(|&x| x == -1),
        "validation errors write nothing"
    );

    run(&mut out, &[view(&e21, &a), view(&e13, &b)]).unwrap();
    for (slot, &got) in out.iter().enumerate() {
        let want = value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot)) * 1_000_000
            + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot));
        assert_eq!(got, want, "slot {slot}");
    }

    // A zero extra extent leaves an empty output and never calls back.
    let (e03, e01) = (extra(&[0, 3]), extra(&[0, 1]));
    let mut empty: Vec<i64> = Vec::new();
    pointwise_many_views(
        &[
            PencilArrayView::new(&pencil, &e01, &[]).unwrap(),
            view(&e13, &b),
        ],
        PencilArrayViewMut::new(&pencil, &e03, &mut empty).unwrap(),
        |_| -> i64 { panic!("no element to visit") },
    )
    .unwrap();

    // A scalar extra shape is one block: the plan's count is checked_product of no extents.
    let scalar = ExtraShape::scalar();
    let (s, mut scalar_out) = (storage(6, spatial), vec![-1_i64; spatial]);
    pointwise_many_views(
        &[view(&scalar, &s)],
        PencilArrayViewMut::new(&pencil, &scalar, &mut scalar_out).unwrap(),
        |xs| *xs[0],
    )
    .unwrap();
    assert_eq!(scalar_out, s);
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn many_in_place_reads_old_values_and_block_bases() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, _) = pencils(&world);
    let spatial = pencil.local_len();
    let (e21, e13, e23) = (extra(&[2, 1]), extra(&[1, 3]), extra(&[2, 3]));
    let (a, b) = (storage(1, 2 * spatial), storage(2, 3 * spatial));
    let mut left = storage(3, 6 * spatial);
    pointwise_many_in_place_views(
        PencilArrayViewMut::new(&pencil, &e23, &mut left).unwrap(),
        &[
            PencilArrayView::new(&pencil, &e21, &a).unwrap(),
            PencilArrayView::new(&pencil, &e13, &b).unwrap(),
        ],
        |old, xs| *old * 7 + *xs[0] * 1_000_000 + *xs[1],
    )
    .unwrap();
    for (slot, &got) in left.iter().enumerate() {
        let want = value(3, slot) * 7
            + value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot)) * 1_000_000
            + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot));
        assert_eq!(got, want, "slot {slot}");
    }
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn pointwise2_checks_layouts_first_and_reads_block_bases() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, other) = pencils(&world);
    let spatial = pencil.local_len();
    let (e23, e13, e33, e12, e3) = (
        extra(&[2, 3]),
        extra(&[1, 3]),
        extra(&[3, 3]),
        extra(&[1, 2]),
        extra(&[3]),
    );
    let (left, right) = (storage(1, 6 * spatial), storage(2, 3 * spatial));
    let (wide, narrow, flat) = (
        storage(3, 9 * spatial),
        storage(4, 2 * spatial),
        storage(5, 3 * spatial),
    );
    let elsewhere = storage(6, 6 * other.local_len());
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let mut out = vec![-1_i64; 6 * spatial];
    let run =
        |out: &mut [i64], l: PencilArrayView<'_, i64, 1, 1>, r: PencilArrayView<'_, i64, 1, 1>| {
            pointwise2_views(
                l,
                r,
                PencilArrayViewMut::new(&pencil, &e23, out).unwrap(),
                |x, y| *x * 1_000_000 + *y,
            )
        };
    let elsewhere_view = || PencilArrayView::new(&other, &e23, &elsewhere).unwrap();
    // The layouts are checked before any extent: the left against the right, then against the
    // output.
    assert_eq!(
        run(&mut out, elsewhere_view(), view(&e12, &narrow)),
        Err(PointwiseError::IncompatiblePencils)
    );
    assert_eq!(
        run(&mut out, view(&e33, &wide), elsewhere_view()),
        Err(PointwiseError::IncompatiblePencils)
    );
    // Then the left extents before the right ones.
    assert_eq!(
        run(&mut out, view(&e33, &wide), view(&e12, &narrow)),
        Err(PointwiseError::ExtraExtentMismatch {
            axis: 0,
            output: 2,
            input: 3
        })
    );
    assert_eq!(
        run(&mut out, view(&e23, &left), view(&e3, &flat)),
        Err(PointwiseError::ExtraRankMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert!(
        out.iter().all(|&x| x == -1),
        "validation errors write nothing"
    );

    run(&mut out, view(&e23, &left), view(&e13, &right)).unwrap();
    for (slot, &got) in out.iter().enumerate() {
        let want =
            value(1, slot) * 1_000_000 + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot));
        assert_eq!(got, want, "slot {slot}");
    }

    // The output's own layout is checked against the left input.
    let mut elsewhere_out = vec![-1_i64; 6 * other.local_len()];
    assert_eq!(
        pointwise2_views(
            view(&e23, &left),
            view(&e13, &right),
            PencilArrayViewMut::new(&other, &e23, &mut elsewhere_out).unwrap(),
            |x, y| *x + *y,
        ),
        Err(PointwiseError::IncompatiblePencils)
    );
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn pointwise3_reports_the_first_bad_input() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let (pencil, other) = pencils(&world);
    let spatial = pencil.local_len();
    let (e21, e13, e23, e33, e2) = (
        extra(&[2, 1]),
        extra(&[1, 3]),
        extra(&[2, 3]),
        extra(&[3, 3]),
        extra(&[2]),
    );
    let (a, b, c) = (
        storage(1, 2 * spatial),
        storage(2, 3 * spatial),
        storage(3, 6 * spatial),
    );
    let (wide, rank1) = (storage(4, 9 * spatial), storage(5, 2 * spatial));
    let elsewhere = storage(6, 3 * other.local_len());
    let view = |e, s| PencilArrayView::new(&pencil, e, s).unwrap();
    let mut out = vec![-1_i64; 6 * spatial];
    let run = |out: &mut [i64],
               x: PencilArrayView<'_, i64, 1, 1>,
               y: PencilArrayView<'_, i64, 1, 1>,
               z: PencilArrayView<'_, i64, 1, 1>| {
        pointwise3_views(
            x,
            y,
            z,
            PencilArrayViewMut::new(&pencil, &e23, out).unwrap(),
            |p, q, r| *p * 1_000_000_000 + *q * 1_000_000 + *r,
        )
    };
    let elsewhere_view = || PencilArrayView::new(&other, &e13, &elsewhere).unwrap();
    assert_eq!(
        run(
            &mut out,
            view(&e2, &rank1),
            elsewhere_view(),
            view(&e33, &wide)
        ),
        input_error(
            0,
            PointwiseError::ExtraRankMismatch {
                expected: 2,
                actual: 1
            }
        )
    );
    assert_eq!(
        run(
            &mut out,
            view(&e21, &a),
            elsewhere_view(),
            view(&e33, &wide)
        ),
        input_error(1, PointwiseError::IncompatiblePencils)
    );
    assert_eq!(
        run(&mut out, view(&e21, &a), view(&e13, &b), view(&e33, &wide)),
        input_error(
            2,
            PointwiseError::ExtraExtentMismatch {
                axis: 0,
                output: 2,
                input: 3
            }
        )
    );
    assert!(
        out.iter().all(|&x| x == -1),
        "validation errors write nothing"
    );

    run(&mut out, view(&e21, &a), view(&e13, &b), view(&e23, &c)).unwrap();
    for (slot, &got) in out.iter().enumerate() {
        let want = value(1, broadcast_slot(&[2, 3], &[2, 1], spatial, slot)) * 1_000_000_000
            + value(2, broadcast_slot(&[2, 3], &[1, 3], spatial, slot)) * 1_000_000
            + value(3, slot);
        assert_eq!(got, want, "slot {slot}");
    }
}
