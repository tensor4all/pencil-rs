use std::sync::Arc;

use mpi::{collective::SystemOperation, topology::Communicator, traits::CommunicatorCollectives};
use num_complex::Complex64;

use super::*;
use crate::{AxisPermutation, ExtraShape, MpiTopology};

/// The root-buffer offset of each local storage slot, computed independently of the kernels:
/// decode the slot in memory order, undo the permutation, add the box start, then take the
/// column-major offset in the global shape plus the extra block.
fn destinations<const N: usize, const M: usize>(pencil: &Pencil<N, M>, extra: usize) -> Vec<i64> {
    let memory = pencil.local_shape_memory();
    let axes = pencil.permutation().axes();
    let ranges = pencil.local_ranges();
    let global = pencil.global_shape();
    let local_len = pencil.local_len();
    (0..extra * local_len)
        .map(|slot| {
            let mut rest = slot % local_len;
            let mut coords = [0usize; N];
            for (m, &extent) in memory.iter().enumerate() {
                coords[axes[m].index()] = ranges[axes[m].index()].start + rest % extent;
                rest /= extent;
            }
            let (mut offset, mut stride) = (0usize, 1usize);
            for (&coord, &extent) in coords.iter().zip(global) {
                offset += coord * stride;
                stride *= extent;
            }
            (offset + slot / local_len * pencil.global_len()) as i64
        })
        .collect()
}

/// Global shape, decomposed axes, memory order and extra shape of one gathered layout.
type Layout = ([usize; 3], [usize; 2], [usize; 3], &'static [usize]);

fn grid(size: usize) -> [usize; 2] {
    match size {
        4 => [2, 2],
        6 => [2, 3],
        other => [other, 1],
    }
}

/// Every layout stores each entry's expected root offset, so the gathered buffer must be
/// `0, 1, 2, ...`: runs along a full first memory axis (stride one), along a strided axis, runs of
/// one entry that carry across two axes, several extra blocks, and ranks with empty blocks.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn gather_writes_every_block_entry_at_its_offset() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<2>::new(&world, grid(size)).unwrap();
    let cases: [Layout; 4] = [
        ([5, 4, 3], [1, 2], [0, 1, 2], &[2]),
        ([3, 5, 4], [0, 2], [1, 0, 2], &[]),
        ([1, 6, 5], [1, 2], [0, 2, 1], &[2, 3]),
        ([2, 1, 4], [0, 1], [2, 0, 1], &[3]),
    ];
    for (shape, decomposition, order, extra) in cases {
        let pencil = Pencil::<3, 2>::new_permuted(
            Arc::clone(&topology),
            shape,
            decomposition,
            AxisPermutation::new(order).unwrap(),
        )
        .unwrap();
        let extra = ExtraShape::new(extra.to_vec()).unwrap();
        let count = extra.element_count() * pencil.global_len();
        let storage = destinations(&pencil, extra.element_count());
        let array = PencilArray::from_vec(Arc::clone(&pencil), extra, storage).unwrap();
        for root in [0, size - 1] {
            let gathered = gather(&array.view(), root).unwrap();
            let want = (rank == root).then(|| (0..count as i64).collect::<Vec<_>>());
            // Every rank fails with the root, instead of waiting in the next gather.
            let mut wrong = 0u8;
            world.all_reduce_into(
                &u8::from(gathered != want),
                &mut wrong,
                SystemOperation::max(),
            );
            assert_eq!(gathered, want, "{shape:?} {order:?}");
            assert_eq!(wrong, 0, "the root's buffer is wrong: {shape:?} {order:?}");
        }
    }
}

/// `l2_norm`'s edges: a NaN in either component wins over an infinity, an infinite reduced scale
/// (here an overflowing complex magnitude) gives `+Inf`, a zero scale or no element gives zero,
/// else the scaled sum.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn l2_norm_edges_follow_the_flag_and_scale_order() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let first = world.rank() == 0;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [2 * size], [0]).unwrap();
    let norm = |a: Complex64, b: Complex64| {
        let values = if first {
            vec![a, b]
        } else {
            vec![Complex64::new(0.0, 0.0); 2]
        };
        l2_norm(
            &PencilArray::from_vec(Arc::clone(&pencil), ExtraShape::scalar(), values)
                .unwrap()
                .view(),
        )
        .unwrap()
    };
    let c = Complex64::new;
    assert_eq!(norm(c(3.0, 0.0), c(0.0, 4.0)), 5.0);
    assert_eq!(norm(c(f64::MAX, f64::MAX), c(1.0, 0.0)), f64::INFINITY);
    assert_eq!(norm(c(0.0, f64::NEG_INFINITY), c(1.0, 0.0)), f64::INFINITY);
    assert_eq!(norm(c(0.0, -0.0), c(0.0, 0.0)), 0.0);
    assert_eq!(norm(c(f64::INFINITY, 0.0), c(1.0, 0.0)), f64::INFINITY);
    assert!(norm(c(f64::NAN, 0.0), c(f64::INFINITY, 0.0)).is_nan());
    assert!(norm(c(0.0, f64::NAN), c(f64::INFINITY, 0.0)).is_nan());
    let empty = PencilArray::from_vec(
        Arc::clone(&pencil),
        ExtraShape::new([0]).unwrap(),
        Vec::<f64>::new(),
    )
    .unwrap();
    assert_eq!(l2_norm(&empty.view()).unwrap(), 0.0);
}
