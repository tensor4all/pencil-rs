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

/// Direct wire-contract and edge tests for `finish_scaled_norm`, `l2_norm`, and `norm_by`:
/// calls `finish_scaled_norm` directly on `world` first (1 call on NaN, 2 on Inf/zero, 3 on
/// scaled positive), then checks `l2_norm` and `norm_by` preflight rejection and norm edges.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn norm_protocols_wire_calls_and_norm_by_edges() {
    use crate::preflight::take_wire_trace;
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let rank0 = rank == 0;
    let w = world.as_raw();

    // 1. `finish_scaled_norm` directly on `world`: 1 call on NaN, 2 on +Inf/zero, 3 on finitePos.
    take_wire_trace();
    let nan_flags = if rank0 { [1, 0, 0, 0, 0, 0] } else { [0; 6] };
    let nan_res: f64 = finish_scaled_norm(&world, nan_flags, 0.0, 4, |_| {
        panic!("scaled sum must not run on NaN")
    });
    assert!(nan_res.is_nan());
    assert_eq!(take_wire_trace(), [("MAX", "u32", 6, w)]);

    let inf_flags = if rank0 { [0, 1, 0, 0, 0, 0] } else { [0; 6] };
    let inf_res: f64 = finish_scaled_norm(&world, inf_flags, 1.0, 4, |_| {
        panic!("scaled sum must not run on Inf")
    });
    assert_eq!(inf_res, f64::INFINITY);
    assert_eq!(
        take_wire_trace(),
        [("MAX", "u32", 6, w), ("MAX", "f64", 1, w)]
    );

    let zero_res: f64 = finish_scaled_norm(&world, [0; 6], 0.0, 4, |_| {
        panic!("scaled sum must not run on zero scale")
    });
    assert_eq!(zero_res, 0.0);
    assert_eq!(
        take_wire_trace(),
        [("MAX", "u32", 6, w), ("MAX", "f64", 1, w)]
    );

    let local_scale = if rank == 0 {
        3.0
    } else if rank == 1 {
        4.0
    } else {
        0.0
    };
    let scaled_res: f64 = finish_scaled_norm(&world, [0; 6], local_scale, 4, |g| {
        if rank == 0 {
            let r = 3.0 / g;
            r * r
        } else if rank == 1 {
            let r = 4.0 / g;
            r * r
        } else {
            0.0
        }
    });
    assert_eq!(scaled_res, if size > 1 { 5.0 } else { 3.0 });
    assert_eq!(
        take_wire_trace(),
        [
            ("MAX", "u32", 6, w),
            ("MAX", "f64", 1, w),
            ("SUM", "f64", 1, w),
        ]
    );

    // 2. `l2_norm` and `norm_by` on a Cartesian communicator: wire calls and edges.
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [2 * size], [0]).unwrap();
    let cart = topology.communicator().as_raw();
    let c = Complex64::new;

    let check_pair = |a: Complex64, b: Complex64, want_norm_calls: usize| {
        let values = if rank0 {
            vec![a, b]
        } else {
            vec![c(0.0, 0.0); 2]
        };
        let arr = PencilArray::from_vec(Arc::clone(&pencil), ExtraShape::scalar(), values).unwrap();
        let view = arr.view();

        take_wire_trace();
        let r_l2 = l2_norm(&view).unwrap();
        let t_l2 = take_wire_trace();
        assert_eq!(t_l2.len(), 5 + want_norm_calls);
        assert_eq!(t_l2[5], ("MAX", "u32", 6, cart));
        if want_norm_calls >= 2 {
            assert_eq!(t_l2[6], ("MAX", "f64", 1, cart));
        }
        if want_norm_calls == 3 {
            assert_eq!(t_l2[7], ("SUM", "f64", 1, cart));
        }

        take_wire_trace();
        let r_by = norm_by(&view, |&v| v).unwrap();
        let t_by = take_wire_trace();
        assert_eq!(t_by.len(), 5 + want_norm_calls);
        assert_eq!(t_by[5], ("MAX", "u32", 6, cart));
        if want_norm_calls >= 2 {
            assert_eq!(t_by[6], ("MAX", "f64", 1, cart));
        }
        if want_norm_calls == 3 {
            assert_eq!(t_by[7], ("SUM", "f64", 1, cart));
        }
        (r_l2, r_by)
    };

    let (a, b) = check_pair(c(3.0, 0.0), c(0.0, 4.0), 3);
    assert_eq!(a, 5.0);
    assert_eq!(b, 5.0);

    // Multi-rank contributing finite norm: rank 0 contributes 3.0 and rank 1 contributes 4.0,
    // so zeroing any nonzero rank's scaled sum fails at size > 1.
    {
        let values = if rank == 0 {
            vec![c(3.0, 0.0), c(0.0, 0.0)]
        } else if rank == 1 {
            vec![c(0.0, 4.0), c(0.0, 0.0)]
        } else {
            vec![c(0.0, 0.0); 2]
        };
        let arr = PencilArray::from_vec(Arc::clone(&pencil), ExtraShape::scalar(), values).unwrap();
        let view = arr.view();
        let want = if size > 1 { 5.0 } else { 3.0 };
        take_wire_trace();
        assert_eq!(l2_norm(&view).unwrap(), want);
        assert_eq!(take_wire_trace().len(), 8);
        assert_eq!(norm_by(&view, |&v| v).unwrap(), want);
        assert_eq!(take_wire_trace().len(), 8);
    }

    let (a, b) = check_pair(c(0.0, -0.0), c(0.0, 0.0), 2);
    assert_eq!(a, 0.0);
    assert_eq!(b, 0.0);

    let (a, b) = check_pair(c(f64::MAX, f64::MAX), c(1.0, 0.0), 2);
    assert_eq!(a, f64::INFINITY);
    assert_eq!(b, f64::INFINITY);

    let (a, b) = check_pair(c(0.0, f64::NEG_INFINITY), c(1.0, 0.0), 2);
    assert_eq!(a, f64::INFINITY);
    assert_eq!(b, f64::INFINITY);

    let (a, b) = check_pair(c(f64::NAN, 0.0), c(f64::INFINITY, 0.0), 1);
    assert!(a.is_nan());
    assert!(b.is_nan());

    let (a, b) = check_pair(c(0.0, f64::NAN), c(f64::INFINITY, 0.0), 1);
    assert!(a.is_nan());
    assert!(b.is_nan());

    let empty = PencilArray::from_vec(
        Arc::clone(&pencil),
        ExtraShape::new([0]).unwrap(),
        Vec::<f64>::new(),
    )
    .unwrap();
    take_wire_trace();
    assert_eq!(norm_by(&empty.view(), |&v| v).unwrap(), 0.0);
    assert_eq!(take_wire_trace().len(), 7);

    // 3. Preflight mismatch stops before any norm collective or callback invocation.
    if size > 1 {
        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![1.0_f64; pencil.local_len()];
        let v2 = vec![1.0_f64; 2 * pencil.local_len()];
        let view_l2 = if rank0 {
            PencilArrayView::new(&pencil, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&pencil, &e1, &v1).unwrap()
        };
        take_wire_trace();
        assert_eq!(
            l2_norm(&view_l2),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert_eq!(take_wire_trace().len(), 4);

        let mut called = false;
        assert_eq!(
            norm_by(&view_l2, |&v| {
                called = true;
                v
            }),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert!(
            !called,
            "norm_by callback must not run after preflight error"
        );
        assert_eq!(take_wire_trace().len(), 4);

        // Header-length mismatch (0 vs 1 extra axis) stops at the 10-word header MAX.
        let scalar = ExtraShape::scalar();
        let view_hdr = if rank0 {
            PencilArrayView::new(&pencil, &scalar, &v1).unwrap()
        } else {
            PencilArrayView::new(&pencil, &e1, &v1).unwrap()
        };
        take_wire_trace();
        assert_eq!(
            l2_norm(&view_hdr),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);
        assert_eq!(
            norm_by(&view_hdr, |&v| v),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);

        // Same-length operation mismatches (`l2_norm` vs `global_sum`, `norm_by` vs `sum_by`) stop at header MAX.
        let view_same = PencilArrayView::new(&pencil, &e1, &v1).unwrap();
        take_wire_trace();
        let res_op = if rank0 {
            l2_norm(&view_same)
        } else {
            global_sum(&view_same)
        };
        assert_eq!(res_op, Err(CollectiveError::CollectiveDescriptorMismatch));
        assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);

        let id = |v: &f64| *v;
        take_wire_trace();
        let res_op_by = if rank0 {
            norm_by(&view_same, id)
        } else {
            sum_by(&view_same, id)
        };
        assert_eq!(
            res_op_by,
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        assert_eq!(take_wire_trace(), [("MAX", "u64", 10, cart)]);
    }
}
