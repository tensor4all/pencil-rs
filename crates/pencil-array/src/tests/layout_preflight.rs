use std::sync::Arc;

use mpi::topology::Communicator;

use super::*;
use crate::{AxisPermutation, ExtraShape, MpiTopology, Pencil};

fn pick<X>(first: bool, x: X, y: X) -> X {
    if first { x } else { y }
}

/// `prepare_layout` returns the global count when every rank builds the same descriptor, and a
/// mismatch when rank 0 differs in one field only. Every case keeps the descriptor length; the
/// operation case fails in the header, which carries the operation word, and every other case
/// passes the header and fails in the descriptor payload.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn prepare_layout_agrees_on_every_descriptor_field() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank0 = world.rank() == 0;
    let topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let permuted = AxisPermutation::new([1, 0]).unwrap();
    let pencil =
        Pencil::<2, 2>::new_permuted(Arc::clone(&topology), [5, 7], [1, 0], permuted.clone())
            .unwrap();
    let identity = pencil
        .with_permutation(AxisPermutation::identity())
        .unwrap();
    let swapped =
        Pencil::<2, 2>::new_permuted(Arc::clone(&topology), [5, 7], [0, 1], permuted).unwrap();
    let (e23, e32, e0) = (
        ExtraShape::new([2, 3]).unwrap(),
        ExtraShape::new([3, 2]).unwrap(),
        ExtraShape::new([0]).unwrap(),
    );
    let ints = |p: &Pencil<2, 2>, e: &ExtraShape| vec![0_i64; p.local_len() * e.element_count()];
    let (a, b, c, d) = (
        ints(&pencil, &e23),
        ints(&pencil, &e32),
        ints(&identity, &e23),
        ints(&swapped, &e23),
    );
    let floats = vec![0.0_f64; pencil.local_len() * 6];
    let v = PencilArrayView::new(&pencil, &e23, &a).unwrap();
    let transposed = PencilArrayView::new(&pencil, &e32, &b).unwrap();
    let unpermuted = PencilArrayView::new(&identity, &e23, &c).unwrap();
    let redistributed = PencilArrayView::new(&swapped, &e23, &d).unwrap();
    let empty = PencilArrayView::new(&pencil, &e0, &[]).unwrap();
    let real = PencilArrayView::new(&pencil, &e23, &floats).unwrap();
    let layout = |view: &PencilArrayView<'_, i64, 2, 2>, op, root, callback| {
        prepare_layout::<i64, i64, 2, 2>(view, op, root, callback)
    };

    let count = || Ok(6 * 35);
    let mismatch = || {
        if size == 1 {
            count()
        } else {
            Err(CollectiveError::CollectiveDescriptorMismatch)
        }
    };
    let results = [
        ("agreed", layout(&v, 1, 0, "ab"), count()),
        ("empty extra shape", layout(&empty, 1, 0, "ab"), Ok(0)),
        (
            "root low half",
            layout(&v, 1, pick(rank0, 1, 0), "ab"),
            mismatch(),
        ),
        (
            "root high half",
            layout(&v, 1, pick(rank0, 1 << 32, 0), "ab"),
            mismatch(),
        ),
        (
            "operation",
            layout(&v, pick(rank0, 2, 1), 0, "ab"),
            mismatch(),
        ),
        (
            "callback bytes",
            layout(&v, 1, 0, pick(rank0, "ba", "ab")),
            mismatch(),
        ),
        (
            "extra extents",
            layout(pick(rank0, &transposed, &v), 1, 0, "ab"),
            mismatch(),
        ),
        (
            "permutation",
            layout(pick(rank0, &unpermuted, &v), 1, 0, "ab"),
            mismatch(),
        ),
        (
            "decomposition",
            layout(pick(rank0, &redistributed, &v), 1, 0, "ab"),
            mismatch(),
        ),
        (
            "element type name",
            if rank0 {
                prepare_layout::<f64, i64, 2, 2>(&real, 1, 0, "ab")
            } else {
                layout(&v, 1, 0, "ab")
            },
            mismatch(),
        ),
        ("agreed again", layout(&v, 1, 0, "ab"), count()),
    ];
    for (case, got, want) in results {
        assert_eq!(got, want, "{case}");
    }
}
