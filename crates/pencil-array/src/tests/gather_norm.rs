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

/// Computes the exact `u32` layout-descriptor lane count independently from the
/// `LayoutPreflight.Call.words` specification (`2 * words.len()`), pinning descriptor widths
/// against extra or missing lanes.
fn expected_layout_halves<T, U>(
    n: usize,
    m: usize,
    extra_rank: usize,
    callback_name: &str,
) -> usize {
    let words = 14
        + 2 * n
        + 2 * m
        + extra_rank
        + std::any::type_name::<T>().len()
        + std::any::type_name::<U>().len()
        + callback_name.len();
    2 * words
}

/// Pins the exact blocking wire trace of `global_sum` (`Plan.trace .sum`) across integer success,
/// post-gather integer overflow, local integer overflow (`fault = "localSum"`), partials
/// reservation failure (`fault = "partials"`), `f32`/`f64`/`Complex32`/`Complex64` (including
/// exact `SUM`-before-flag-`MAX` ordering and per-component non-finite resolution), and header /
/// layout mismatches. Also verifies `collectives.rs` has zero direct `all_reduce_into` or
/// `all_gather_into` calls.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn global_sum_wire_trace_and_reduction_protocols() {
    use crate::preflight::{
        ProtocolWireCall, set_fail_next_collective_reserve, take_protocol_wire_trace,
    };
    use mpi::raw::AsRaw;
    use num_complex::Complex32;

    let src = include_str!("../collectives.rs");
    assert_eq!(src.matches(concat!("all_reduce", "_into(")).count(), 0);
    assert_eq!(src.matches(concat!("all_gather", "_into(")).count(), 0);

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [2 * size], [0]).unwrap();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();

    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);
    let assert_layout_prefix = |trace: &[ProtocolWireCall], expected_halves: usize| {
        assert!(trace.len() >= 5, "short trace: {trace:?}");
        assert_eq!(trace[0], header);
        assert_eq!(trace[1], gate);
        assert_eq!(
            trace[2],
            ("Allreduce", "MIN", "u32", Some(expected_halves), cart)
        );
        assert_eq!(
            trace[3],
            ("Allreduce", "MAX", "u32", Some(expected_halves), cart)
        );
        assert_eq!(trace[4], gate);
    };

    let h_i32 = expected_layout_halves::<i32, i32>(1, 1, 0, unit_cb);
    let h_i64 = expected_layout_halves::<i64, i64>(1, 1, 0, unit_cb);
    let h_f64 = expected_layout_halves::<f64, f64>(1, 1, 0, unit_cb);
    let h_f32 = expected_layout_halves::<f32, f32>(1, 1, 0, unit_cb);
    let h_c64 = expected_layout_halves::<Complex64, Complex64>(1, 1, 0, unit_cb);
    let h_c32 = expected_layout_halves::<Complex32, Complex32>(1, 1, 0, unit_cb);
    let h_bool = expected_layout_halves::<bool, bool>(1, 1, 0, unit_cb);

    // 1. Integer success (i32 and i64): exact wire trace ends with localSum gate, partials gate,
    //    and Allgather of 1 partial per rank.
    {
        let arr32 = PencilArray::from_vec(
            Arc::clone(&pencil),
            scalar.clone(),
            vec![rank as i32 + 1, 2],
        )
        .unwrap();
        take_protocol_wire_trace();
        let got32 = global_sum(&arr32.view()).unwrap();
        let want32: i32 = (0..size as i32).map(|r| r + 3).sum();
        assert_eq!(got32, want32);
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_i32);
        assert_eq!(
            &trace[5..],
            &[gate, gate, ("Allgather", "-", "i32", Some(1), cart)]
        );

        let arr64 = PencilArray::from_vec(
            Arc::clone(&pencil),
            scalar.clone(),
            vec![rank as i64 + 10, -5],
        )
        .unwrap();
        take_protocol_wire_trace();
        let got64 = global_sum(&arr64.view()).unwrap();
        let want64: i64 = (0..size as i64).map(|r| r + 5).sum();
        assert_eq!(got64, want64);
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_i64);
        assert_eq!(
            &trace[5..],
            &[gate, gate, ("Allgather", "-", "i64", Some(1), cart)]
        );
    }

    // 2. Post-gather integer overflow (`twoStage`/`rankResult` checked fold after Allgather):
    //    same wire trace as integer success, terminal `IntegerOverflow` with no extra MPI call.
    if size >= 2 {
        let vals32 = match rank {
            0 => vec![i32::MAX, 0],
            1 => vec![1, 0],
            2 => vec![-1, 0],
            _ => vec![0, 0],
        };
        let arr32 = PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vals32).unwrap();
        take_protocol_wire_trace();
        assert_eq!(
            global_sum(&arr32.view()),
            Err(CollectiveError::IntegerOverflow)
        );
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_i32);
        assert_eq!(
            &trace[5..],
            &[gate, gate, ("Allgather", "-", "i32", Some(1), cart)]
        );

        let vals64 = match rank {
            0 => vec![i64::MIN, 0],
            1 => vec![-1, 0],
            2 => vec![1, 0],
            _ => vec![0, 0],
        };
        let arr64 = PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vals64).unwrap();
        take_protocol_wire_trace();
        assert_eq!(
            global_sum(&arr64.view()),
            Err(CollectiveError::IntegerOverflow)
        );
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_i64);
        assert_eq!(
            &trace[5..],
            &[gate, gate, ("Allgather", "-", "i64", Some(1), cart)]
        );
    }

    // 3. Local integer overflow (`fault = "localSum"`): stops after localSum gate + overflow MAX,
    //    skipping partials reservation and Allgather on every rank.
    {
        let vals = if rank == size - 1 {
            vec![i32::MAX, 1]
        } else {
            vec![0, 0]
        };
        let arr = PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vals).unwrap();
        take_protocol_wire_trace();
        assert_eq!(
            global_sum(&arr.view()),
            Err(CollectiveError::IntegerOverflow)
        );
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_i32);
        assert_eq!(
            &trace[5..],
            &[gate, ("Allreduce", "MAX", "i32", Some(1), cart)]
        );
    }

    // 4. Partials reservation failure (`fault = "partials"`): stops right after partials gate,
    //    skipping Allgather.
    {
        let arr =
            PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vec![1i32, 2]).unwrap();
        if rank == 0 {
            set_fail_next_collective_reserve(true);
        }
        take_protocol_wire_trace();
        let res = global_sum(&arr.view());
        if rank == 0 {
            assert!(matches!(res, Err(CollectiveError::AllocationFailed { .. })));
        } else {
            assert_eq!(res, Err(CollectiveError::CollectivePreconditionFailed));
        }
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_i32);
        assert_eq!(&trace[5..], &[gate, gate]);
    }

    // 5. Float and Complex sums: exact `SUM` BEFORE 6-word flag `MAX`, plus per-component
    //    `resolve_sum_nonfinite` covering finite, +Inf, -Inf, (+Inf + -Inf -> NaN), and NaN on
    //    both `re` and `im`.
    {
        let f64_cases: [([f64; 2], [f64; 2], Option<f64>); 5] = [
            ([1.5, 2.5], [0.5, 0.5], Some(4.0 + (size - 1) as f64)),
            ([f64::INFINITY, 1.0], [2.0, 0.0], Some(f64::INFINITY)),
            (
                [f64::NEG_INFINITY, 1.0],
                [2.0, 0.0],
                Some(f64::NEG_INFINITY),
            ),
            ([f64::INFINITY, f64::NEG_INFINITY], [1.0, 0.0], None),
            ([f64::NAN, 1.0], [f64::INFINITY, 0.0], None),
        ];
        for (r0, other, want) in f64_cases {
            let vals = if rank == 0 {
                r0.to_vec()
            } else {
                other.to_vec()
            };
            let arr = PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vals).unwrap();
            take_protocol_wire_trace();
            let got = global_sum(&arr.view()).unwrap();
            let trace = take_protocol_wire_trace();
            assert_layout_prefix(&trace, h_f64);
            assert_eq!(
                &trace[5..],
                &[
                    gate,
                    ("Allreduce", "SUM", "f64", Some(1), cart),
                    ("Allreduce", "MAX", "u32", Some(6), cart),
                ]
            );
            match want {
                Some(w) => assert_eq!(got, w),
                None => assert!(got.is_nan(), "expected NaN, got {got}"),
            }
        }

        let arr32 = PencilArray::from_vec(
            Arc::clone(&pencil),
            scalar.clone(),
            if rank == 0 {
                vec![f32::NEG_INFINITY, 1.0]
            } else {
                vec![2.0f32, 0.0]
            },
        )
        .unwrap();
        take_protocol_wire_trace();
        assert_eq!(global_sum(&arr32.view()).unwrap(), f32::NEG_INFINITY);
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_f32);
        assert_eq!(
            &trace[5..],
            &[
                gate,
                ("Allreduce", "SUM", "f32", Some(1), cart),
                ("Allreduce", "MAX", "u32", Some(6), cart),
            ]
        );

        let nan32 = PencilArray::from_vec(
            Arc::clone(&pencil),
            scalar.clone(),
            if rank == 0 {
                vec![f32::NAN, f32::INFINITY]
            } else {
                vec![f32::INFINITY, 0.0]
            },
        )
        .unwrap();
        let got = global_sum(&nan32.view()).unwrap();
        assert!(got.is_nan(), "expected f32 NaN to override +inf, got {got}");

        let c64 = Complex64::new;
        let c_cases = [
            // re: +Inf + -Inf -> NaN; im: +Inf -> +Inf
            (
                vec![
                    c64(f64::INFINITY, f64::INFINITY),
                    c64(f64::NEG_INFINITY, 1.0),
                ],
                vec![c64(1.0, 2.0), c64(0.0, 0.0)],
                (None, Some(f64::INFINITY)),
            ),
            // re: -Inf -> -Inf; im: NaN -> NaN
            (
                vec![c64(f64::NEG_INFINITY, f64::NAN), c64(1.0, 2.0)],
                vec![c64(0.0, f64::INFINITY), c64(0.0, 0.0)],
                (Some(f64::NEG_INFINITY), None),
            ),
            // both finite
            (
                vec![c64(1.0, 2.0), c64(3.0, 4.0)],
                vec![c64(1.0, 1.0), c64(0.0, 0.0)],
                (Some(4.0 + (size - 1) as f64), Some(6.0 + (size - 1) as f64)),
            ),
        ];
        for (r0, other, (want_re, want_im)) in c_cases {
            let vals = if rank == 0 { r0 } else { other };
            let arr = PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vals).unwrap();
            take_protocol_wire_trace();
            let got = global_sum(&arr.view()).unwrap();
            let trace = take_protocol_wire_trace();
            assert_layout_prefix(&trace, h_c64);
            assert_eq!(
                &trace[5..],
                &[
                    gate,
                    (
                        "Allreduce",
                        "SUM",
                        std::any::type_name::<Complex64>(),
                        Some(1),
                        cart,
                    ),
                    ("Allreduce", "MAX", "u32", Some(6), cart),
                ]
            );
            match want_re {
                Some(w) => assert_eq!(got.re, w),
                None => assert!(got.re.is_nan()),
            }
            match want_im {
                Some(w) => assert_eq!(got.im, w),
                None => assert!(got.im.is_nan()),
            }
        }

        let c32_arr = PencilArray::from_vec(
            Arc::clone(&pencil),
            scalar.clone(),
            vec![Complex32::new(1.0, f32::INFINITY), Complex32::new(2.0, 0.0)],
        )
        .unwrap();
        take_protocol_wire_trace();
        let got_c32 = global_sum(&c32_arr.view()).unwrap();
        assert_eq!(got_c32.re, 3.0 * size as f32);
        assert_eq!(got_c32.im, f32::INFINITY);
        let trace = take_protocol_wire_trace();
        assert_layout_prefix(&trace, h_c32);
        assert_eq!(
            &trace[5..],
            &[
                gate,
                (
                    "Allreduce",
                    "SUM",
                    std::any::type_name::<Complex32>(),
                    Some(1),
                    cart,
                ),
                ("Allreduce", "MAX", "u32", Some(6), cart),
            ]
        );
    }

    // 6. `any`, `all`, `global_min`, `global_max` wire traces & edge behavior (empty, NaN,
    //    non-uniform ranks).
    {
        let uneven = Pencil::<1, 1>::new(Arc::clone(&topology), [size + 1], [0]).unwrap();
        let bool_all_false =
            PencilArray::from_elem(Arc::clone(&uneven), scalar.clone(), false).unwrap();
        let bool_one_true = PencilArray::from_vec(
            Arc::clone(&uneven),
            scalar.clone(),
            if rank == size - 1 {
                let mut v = vec![false; uneven.local_len()];
                v[0] = true;
                v
            } else {
                vec![false; uneven.local_len()]
            },
        )
        .unwrap();
        let bool_all_true =
            PencilArray::from_elem(Arc::clone(&uneven), scalar.clone(), true).unwrap();
        let bool_one_false = PencilArray::from_vec(
            Arc::clone(&uneven),
            scalar.clone(),
            if rank == size - 1 {
                let mut v = vec![true; uneven.local_len()];
                v[0] = false;
                v
            } else {
                vec![true; uneven.local_len()]
            },
        )
        .unwrap();
        let bool_empty = PencilArray::from_vec(
            Arc::clone(&uneven),
            ExtraShape::new([0]).unwrap(),
            Vec::<bool>::new(),
        )
        .unwrap();

        take_protocol_wire_trace();
        assert!(!any(&bool_all_false.view()).unwrap());
        let t_any = take_protocol_wire_trace();
        assert_layout_prefix(&t_any, h_bool);
        assert_eq!(&t_any[5..], &[("Allreduce", "MAX", "i32", Some(1), cart)]);

        assert!(any(&bool_one_true.view()).unwrap());
        assert!(!any(&bool_empty.view()).unwrap());

        take_protocol_wire_trace();
        assert!(all(&bool_all_true.view()).unwrap());
        let t_all = take_protocol_wire_trace();
        assert_layout_prefix(&t_all, h_bool);
        assert_eq!(&t_all[5..], &[("Allreduce", "MIN", "i32", Some(1), cart)]);

        assert!(!all(&bool_one_false.view()).unwrap());
        assert!(all(&bool_empty.view()).unwrap());

        // `global_min` / `global_max` on i32, f64, empty, and NaN.
        let i32_arr = PencilArray::from_vec(
            Arc::clone(&uneven),
            scalar.clone(),
            (0..uneven.local_len())
                .map(|j| (rank as i32) * 10 - (j as i32) * 3)
                .collect(),
        )
        .unwrap();
        let want_min = (0..size)
            .flat_map(|r| {
                let len = uneven.ranges_at([r]).unwrap()[0].len();
                (0..len).map(move |j| (r as i32) * 10 - (j as i32) * 3)
            })
            .min();
        let want_max = (0..size)
            .flat_map(|r| {
                let len = uneven.ranges_at([r]).unwrap()[0].len();
                (0..len).map(move |j| (r as i32) * 10 - (j as i32) * 3)
            })
            .max();
        take_protocol_wire_trace();
        assert_eq!(global_min(&i32_arr.view()).unwrap(), want_min);
        let t_min = take_protocol_wire_trace();
        assert_layout_prefix(&t_min, h_i32);
        assert_eq!(
            &t_min[5..],
            &[
                ("Allreduce", "MIN", "i32", Some(1), cart),
                ("Allreduce", "MAX", "u32", Some(6), cart),
            ]
        );

        take_protocol_wire_trace();
        assert_eq!(global_max(&i32_arr.view()).unwrap(), want_max);
        let t_max = take_protocol_wire_trace();
        assert_layout_prefix(&t_max, h_i32);
        assert_eq!(
            &t_max[5..],
            &[
                ("Allreduce", "MAX", "i32", Some(1), cart),
                ("Allreduce", "MAX", "u32", Some(6), cart),
            ]
        );

        let empty_i32 = PencilArray::from_vec(
            Arc::clone(&uneven),
            ExtraShape::new([0]).unwrap(),
            Vec::<i32>::new(),
        )
        .unwrap();
        assert_eq!(global_min(&empty_i32.view()).unwrap(), None);
        assert_eq!(global_max(&empty_i32.view()).unwrap(), None);

        let f64_nan = PencilArray::from_vec(
            Arc::clone(&uneven),
            scalar.clone(),
            if rank == size - 1 {
                let mut v = vec![1.0f64; uneven.local_len()];
                v[0] = f64::NAN;
                v
            } else {
                vec![-5.0f64; uneven.local_len()]
            },
        )
        .unwrap();
        assert!(global_min(&f64_nan.view()).unwrap().unwrap().is_nan());
        assert!(global_max(&f64_nan.view()).unwrap().unwrap().is_nan());
    }

    // 7. Header and layout mismatches stop early at the exact prefix.
    if size > 1 {
        let arr = PencilArray::from_elem(Arc::clone(&pencil), scalar.clone(), 1i32).unwrap();
        take_protocol_wire_trace();
        let res = if rank == 0 {
            global_sum(&arr.view()).map(|_| ())
        } else {
            global_max(&arr.view()).map(|_| ())
        };
        assert_eq!(res, Err(CollectiveError::CollectiveDescriptorMismatch));
        assert_eq!(take_protocol_wire_trace(), [header]);

        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![1i32; pencil.local_len()];
        let v2 = vec![1i32; 2 * pencil.local_len()];
        let view = if rank == 0 {
            PencilArrayView::new(&pencil, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&pencil, &e1, &v1).unwrap()
        };
        let h_i32_e1 = expected_layout_halves::<i32, i32>(1, 1, 1, unit_cb);
        take_protocol_wire_trace();
        assert_eq!(
            global_sum(&view),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
        let trace = take_protocol_wire_trace();
        assert_eq!(
            trace,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_i32_e1), cart),
                ("Allreduce", "MAX", "u32", Some(h_i32_e1), cart),
            ]
        );
    }
}

/// Pins the exact blocking wire trace (`Plan.trace .gather`) and point-to-point seed/payload
/// rendezvous (`Observation.{first, send, receive, rendezvous}`, `Model.needSeed`,
/// `Collectives.Gather.{first, result}`) of `gather` across:
/// - empty root + nonempty peer (`need_seed = true`),
/// - nonempty root (`need_seed = false`),
/// - all-empty extra shape (`first_nonempty = size`, `need_seed = false`),
/// - ZST rejection (`fault = "zst"`),
/// - out-of-bounds root (`fault = "root"`),
/// - mismatched root across ranks (`layout` mismatch),
/// - stage-specific `metadata` (`len = 7`) and `count` (`len = 8`) gate failures,
/// - root global and scratch allocation failures (`fault = "allocation"`, `len = 11`).
#[test]
#[ignore = "run in an isolated MPI test process"]
fn gather_wire_trace_and_p2p_protocol() {
    use crate::preflight::{ProtocolWireCall, take_protocol_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();

    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);
    let assert_gather_full_wire = |trace: &[ProtocolWireCall], expected_halves: usize| {
        assert_eq!(trace.len(), 12, "unexpected gather wire trace: {trace:?}");
        assert_eq!(trace[0], header);
        assert_eq!(trace[1], gate);
        assert_eq!(
            trace[2],
            ("Allreduce", "MIN", "u32", Some(expected_halves), cart)
        );
        assert_eq!(
            trace[3],
            ("Allreduce", "MAX", "u32", Some(expected_halves), cart)
        );
        assert_eq!(
            &trace[4..],
            &[
                gate, // globalCount
                gate, // root
                gate, // metadata
                gate, // count
                ("Allreduce", "MAX", "u64", Some(1), cart),
                ("Allreduce", "MIN", "u64", Some(1), cart),
                gate, // allocation
                ("Comm_dup", "-", "-", Some(0), cart),
            ]
        );
    };

    let h_i64_s = expected_layout_halves::<i64, i64>(1, 1, 0, unit_cb);
    let h_i64_e1 = expected_layout_halves::<i64, i64>(1, 1, 1, unit_cb);

    // 1. Empty root + nonempty peer when `size > 1` (`global_shape = [1]` on `[size]` gives rank
    //    `size - 1` length 1 and ranks `0..size-1` length 0 under the floor rule; gathering to
    //    `root = 0` makes `root` empty and `first_nonempty = size - 1 != root`, so
    //    `need_seed = true`!).
    {
        let sparse = Pencil::<1, 1>::new(Arc::clone(&topology), [1], [0]).unwrap();
        let root = 0usize;
        let first_rank = size - 1;
        let storage = if sparse.local_len() == 1 {
            vec![42i64]
        } else {
            Vec::new()
        };
        assert_eq!(sparse.local_len(), usize::from(rank == first_rank));
        let arr = PencilArray::from_vec(Arc::clone(&sparse), scalar.clone(), storage).unwrap();

        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let got = gather(&arr.view(), root).unwrap();
        let wire = take_protocol_wire_trace();
        let p2p = take_gather_p2p_trace();
        assert_gather_full_wire(&wire, h_i64_s);

        if size == 4 {
            assert_eq!(
                gather(&arr.view(), 99usize),
                Err(CollectiveError::RootOutOfBounds { root: 99, size })
            );
            assert_eq!(take_protocol_wire_trace().len(), 6);
            assert!(take_gather_p2p_trace().is_empty());
        }

        if rank == root {
            assert_eq!(got, Some(vec![42i64]));
        } else {
            assert_eq!(got, None);
        }

        if size == 1 {
            assert!(p2p.is_empty());
        } else if rank == first_rank {
            assert_eq!(
                p2p,
                vec![
                    ("SEND", root as i32, GATHER_SEED_TAG, 1, true),
                    ("SEND", root as i32, GATHER_PAYLOAD_TAG, 1, true),
                ]
            );
        } else if rank == root {
            let mut expected = vec![("RECV", first_rank as i32, GATHER_SEED_TAG, 1, true)];
            for src in 0..size {
                if src != root {
                    let count = usize::from(src == first_rank);
                    expected.push(("RECV", src as i32, GATHER_PAYLOAD_TAG, count, true));
                }
            }
            assert_eq!(p2p, expected);
        } else {
            assert_eq!(
                p2p,
                vec![("SEND", root as i32, GATHER_PAYLOAD_TAG, 0, true)]
            );
        }
    }

    // 2. Nonempty root (`root = 0`, `first_nonempty = 0`, `need_seed = false`).
    {
        let dense = Pencil::<1, 1>::new(Arc::clone(&topology), [size + 1], [0]).unwrap();
        let range = dense.local_ranges()[0].clone();
        let storage: Vec<i64> = range.map(|x| x as i64 * 3 + 7).collect();
        let arr = PencilArray::from_vec(Arc::clone(&dense), scalar.clone(), storage).unwrap();

        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let got = gather(&arr.view(), 0usize).unwrap();
        let wire = take_protocol_wire_trace();
        let p2p = take_gather_p2p_trace();
        assert_gather_full_wire(&wire, h_i64_s);

        if rank == 0 {
            let want: Vec<i64> = (0..=size).map(|x| x as i64 * 3 + 7).collect();
            assert_eq!(got, Some(want));
            let expected: Vec<GatherP2pCall> = (1..size)
                .map(|src| {
                    let len = dense.ranges_at([src]).unwrap()[0].len();
                    ("RECV", src as i32, GATHER_PAYLOAD_TAG, len, true)
                })
                .collect();
            assert_eq!(p2p, expected);
        } else {
            assert_eq!(got, None);
            assert_eq!(
                p2p,
                vec![("SEND", 0, GATHER_PAYLOAD_TAG, dense.local_len(), true)]
            );
        }
    }

    // 3. All-empty extra shape (`first_nonempty = size`, `need_seed = false`): no seed transfer.
    {
        let dense = Pencil::<1, 1>::new(Arc::clone(&topology), [size], [0]).unwrap();
        let empty = PencilArray::from_vec(
            Arc::clone(&dense),
            ExtraShape::new([0]).unwrap(),
            Vec::<i64>::new(),
        )
        .unwrap();
        let root = size - 1;
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let got = gather(&empty.view(), root).unwrap();
        let wire = take_protocol_wire_trace();
        let p2p = take_gather_p2p_trace();
        assert_gather_full_wire(&wire, h_i64_e1);
        if rank == root {
            assert_eq!(got, Some(Vec::new()));
            let expected: Vec<GatherP2pCall> = (0..size)
                .filter(|&s| s != root)
                .map(|s| ("RECV", s as i32, GATHER_PAYLOAD_TAG, 0, true))
                .collect();
            assert_eq!(p2p, expected);
        } else {
            assert_eq!(got, None);
            assert_eq!(
                p2p,
                vec![("SEND", root as i32, GATHER_PAYLOAD_TAG, 0, true)]
            );
        }
    }

    // 4. Negative paths: ZST (zero-byte datatype), out-of-bounds root, mismatched root,
    //    metadata gate (`len = 7`), count gate (`len = 8`), global allocation (`len = 11`),
    //    and scratch allocation (`len = 11`).
    {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct ZeroSized;
        unsafe impl Equivalence for ZeroSized {
            type Out = mpi::datatype::UserDatatype;
            fn equivalent_datatype() -> Self::Out {
                mpi::datatype::UserDatatype::contiguous(0, &u8::equivalent_datatype())
            }
        }
        let h_zst = expected_layout_halves::<ZeroSized, ZeroSized>(1, 1, 0, unit_cb);
        let dense = Pencil::<1, 1>::new(Arc::clone(&topology), [size], [0]).unwrap();
        let zst = PencilArray::from_elem(Arc::clone(&dense), scalar.clone(), ZeroSized).unwrap();
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        assert_eq!(
            gather(&zst.view(), 0usize),
            Err(CollectiveError::ZeroSizedTypeUnsupported)
        );
        let wire = take_protocol_wire_trace();
        assert_eq!(
            wire,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_zst), cart),
                ("Allreduce", "MAX", "u32", Some(h_zst), cart),
                gate,
                gate,
                gate,
            ]
        );
        assert!(take_gather_p2p_trace().is_empty());

        let arr = PencilArray::from_elem(Arc::clone(&dense), scalar.clone(), 5i64).unwrap();
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        assert_eq!(
            gather(&arr.view(), size),
            Err(CollectiveError::RootOutOfBounds {
                root: size as i64,
                size,
            })
        );
        let wire = take_protocol_wire_trace();
        assert_eq!(
            wire,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_i64_s), cart),
                ("Allreduce", "MAX", "u32", Some(h_i64_s), cart),
                gate,
                gate,
            ]
        );
        assert!(take_gather_p2p_trace().is_empty());

        if size > 1 {
            let bad_root = if rank == 0 { 0usize } else { 1usize };
            take_protocol_wire_trace();
            take_gather_p2p_trace();
            assert_eq!(
                gather(&arr.view(), bad_root),
                Err(CollectiveError::CollectiveDescriptorMismatch)
            );
            let wire = take_protocol_wire_trace();
            assert_eq!(
                wire,
                [
                    header,
                    gate,
                    ("Allreduce", "MIN", "u32", Some(h_i64_s), cart),
                    ("Allreduce", "MAX", "u32", Some(h_i64_s), cart),
                ]
            );
            assert!(take_gather_p2p_trace().is_empty());
        }

        // Stage-specific `metadata` gate failure stops at prefix length 7 (before `count`).
        if rank == 0 {
            set_fail_gather_stage(Some("metadata"));
        }
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let meta_res = gather(&arr.view(), 0usize);
        if rank == 0 {
            assert_eq!(meta_res, Err(CollectiveError::PreparationFailed));
        } else {
            assert_eq!(meta_res, Err(CollectiveError::CollectivePreconditionFailed));
        }
        let wire = take_protocol_wire_trace();
        assert_eq!(
            wire,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_i64_s), cart),
                ("Allreduce", "MAX", "u32", Some(h_i64_s), cart),
                gate, // globalCount
                gate, // root
                gate, // metadata
            ]
        );
        assert!(take_gather_p2p_trace().is_empty());

        // Stage-specific `count` gate failure stops at prefix length 8 (after `metadata`, before u64 MAX/MIN).
        if rank == 0 {
            set_fail_gather_stage(Some("count"));
        }
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let count_res = gather(&arr.view(), 0usize);
        if rank == 0 {
            assert_eq!(count_res, Err(CollectiveError::CountOverflow));
        } else {
            assert_eq!(
                count_res,
                Err(CollectiveError::CollectivePreconditionFailed)
            );
        }
        let wire = take_protocol_wire_trace();
        assert_eq!(
            wire,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_i64_s), cart),
                ("Allreduce", "MAX", "u32", Some(h_i64_s), cart),
                gate, // globalCount
                gate, // root
                gate, // metadata
                gate, // count
            ]
        );
        assert!(take_gather_p2p_trace().is_empty());

        // Root global reservation failure stops at prefix length 11 (before `Comm_dup`).
        if rank == 0 {
            set_fail_next_gather_alloc(true);
        }
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let alloc_res = gather(&arr.view(), 0usize);
        if rank == 0 {
            assert!(matches!(
                alloc_res,
                Err(CollectiveError::AllocationFailed { .. })
            ));
        } else {
            assert_eq!(
                alloc_res,
                Err(CollectiveError::CollectivePreconditionFailed)
            );
        }
        let wire = take_protocol_wire_trace();
        assert_eq!(
            wire,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_i64_s), cart),
                ("Allreduce", "MAX", "u32", Some(h_i64_s), cart),
                gate,
                gate,
                gate,
                gate,
                ("Allreduce", "MAX", "u64", Some(1), cart),
                ("Allreduce", "MIN", "u64", Some(1), cart),
                gate,
            ]
        );
        assert!(take_gather_p2p_trace().is_empty());

        // Root scratch reservation failure also stops at prefix length 11 (before `Comm_dup`).
        if rank == 0 {
            set_fail_gather_stage(Some("scratch_alloc"));
        }
        take_protocol_wire_trace();
        take_gather_p2p_trace();
        let scratch_res = gather(&arr.view(), 0usize);
        if rank == 0 {
            assert!(matches!(
                scratch_res,
                Err(CollectiveError::AllocationFailed { .. })
            ));
        } else {
            assert_eq!(
                scratch_res,
                Err(CollectiveError::CollectivePreconditionFailed)
            );
        }
        let wire = take_protocol_wire_trace();
        assert_eq!(
            wire,
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_i64_s), cart),
                ("Allreduce", "MAX", "u32", Some(h_i64_s), cart),
                gate,
                gate,
                gate,
                gate,
                ("Allreduce", "MAX", "u64", Some(1), cart),
                ("Allreduce", "MIN", "u64", Some(1), cart),
                gate,
            ]
        );
        assert!(take_gather_p2p_trace().is_empty());
    }
}

/// Entry-isolated protocol test for `pencil_array::any` (`Collectives.Reduction.globalAny`):
/// invokes only `any` so every `truth_word` / `truth_from_word` mutant fails inside `any`.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn any_truth_protocol_isolated() {
    use crate::preflight::{ProtocolWireCall, take_protocol_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let uneven = Pencil::<1, 1>::new(Arc::clone(&topology), [size + 1], [0]).unwrap();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();
    let h_bool = expected_layout_halves::<bool, bool>(1, 1, 0, unit_cb);
    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);

    let all_false = PencilArray::from_elem(Arc::clone(&uneven), scalar.clone(), false).unwrap();
    take_protocol_wire_trace();
    assert!(!any(&all_false.view()).unwrap());
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_bool), cart),
            ("Allreduce", "MAX", "u32", Some(h_bool), cart),
            gate,
            ("Allreduce", "MAX", "i32", Some(1), cart),
        ]
    );

    let one_true = PencilArray::from_vec(
        Arc::clone(&uneven),
        scalar.clone(),
        if rank == size - 1 {
            let mut v = vec![false; uneven.local_len()];
            v[0] = true;
            v
        } else {
            vec![false; uneven.local_len()]
        },
    )
    .unwrap();
    assert!(any(&one_true.view()).unwrap());

    let empty = PencilArray::from_vec(
        Arc::clone(&uneven),
        ExtraShape::new([0]).unwrap(),
        Vec::<bool>::new(),
    )
    .unwrap();
    assert!(!any(&empty.view()).unwrap());

    if size > 1 {
        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![false; uneven.local_len()];
        let v2 = vec![false; 2 * uneven.local_len()];
        let view = if rank == 0 {
            PencilArrayView::new(&uneven, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&uneven, &e1, &v1).unwrap()
        };
        assert_eq!(
            any(&view),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
    }
}

/// Entry-isolated protocol test for `pencil_array::all` (`Collectives.Reduction.globalAll`):
/// invokes only `all` so every `truth_word` / `truth_from_word` mutant fails inside `all`.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn all_truth_protocol_isolated() {
    use crate::preflight::{ProtocolWireCall, take_protocol_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let uneven = Pencil::<1, 1>::new(Arc::clone(&topology), [size + 1], [0]).unwrap();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();
    let h_bool = expected_layout_halves::<bool, bool>(1, 1, 0, unit_cb);
    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);

    let all_true = PencilArray::from_elem(Arc::clone(&uneven), scalar.clone(), true).unwrap();
    take_protocol_wire_trace();
    assert!(all(&all_true.view()).unwrap());
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_bool), cart),
            ("Allreduce", "MAX", "u32", Some(h_bool), cart),
            gate,
            ("Allreduce", "MIN", "i32", Some(1), cart),
        ]
    );

    let one_false = PencilArray::from_vec(
        Arc::clone(&uneven),
        scalar.clone(),
        if rank == size - 1 {
            let mut v = vec![true; uneven.local_len()];
            v[0] = false;
            v
        } else {
            vec![true; uneven.local_len()]
        },
    )
    .unwrap();
    assert!(!all(&one_false.view()).unwrap());

    let empty = PencilArray::from_vec(
        Arc::clone(&uneven),
        ExtraShape::new([0]).unwrap(),
        Vec::<bool>::new(),
    )
    .unwrap();
    assert!(all(&empty.view()).unwrap());

    if size > 1 {
        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![true; uneven.local_len()];
        let v2 = vec![true; 2 * uneven.local_len()];
        let view = if rank == 0 {
            PencilArrayView::new(&uneven, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&uneven, &e1, &v1).unwrap()
        };
        assert_eq!(
            all(&view),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
    }
}

/// Entry-isolated protocol test for `pencil_array::global_min` (`mapped_extreme_layout`,
/// `Collectives.Reduction.{extreme, globalMin}`, `FloatCollectives.hasNan`):
/// invokes only `global_min` so every `merge_nonfinite_flags` / `extreme_outcome` mutant fails
/// directly inside `global_min` / `mapped_extreme_layout`.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn global_min_extreme_protocol_isolated() {
    use crate::preflight::{ProtocolWireCall, take_protocol_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let uneven = Pencil::<1, 1>::new(Arc::clone(&topology), [size + 1], [0]).unwrap();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();
    let h_i32 = expected_layout_halves::<i32, i32>(1, 1, 0, unit_cb);
    let h_f64 = expected_layout_halves::<f64, f64>(1, 1, 0, unit_cb);
    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);

    let i32_arr = PencilArray::from_vec(
        Arc::clone(&uneven),
        scalar.clone(),
        (0..uneven.local_len())
            .map(|j| (rank as i32) * 10 - (j as i32) * 3)
            .collect(),
    )
    .unwrap();
    let want_min = (0..size)
        .flat_map(|r| {
            let len = uneven.ranges_at([r]).unwrap()[0].len();
            (0..len).map(move |j| (r as i32) * 10 - (j as i32) * 3)
        })
        .min();
    take_protocol_wire_trace();
    assert_eq!(global_min(&i32_arr.view()).unwrap(), want_min);
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_i32), cart),
            ("Allreduce", "MAX", "u32", Some(h_i32), cart),
            gate,
            ("Allreduce", "MIN", "i32", Some(1), cart),
            ("Allreduce", "MAX", "u32", Some(6), cart),
        ]
    );

    let empty_i32 = PencilArray::from_vec(
        Arc::clone(&uneven),
        ExtraShape::new([0]).unwrap(),
        Vec::<i32>::new(),
    )
    .unwrap();
    assert_eq!(global_min(&empty_i32.view()).unwrap(), None);

    let finite =
        PencilArray::from_elem(Arc::clone(&uneven), scalar.clone(), (rank + 1) as f64).unwrap();
    assert_eq!(global_min(&finite.view()).unwrap(), Some(1.0));

    let f64_nan = PencilArray::from_vec(
        Arc::clone(&uneven),
        scalar.clone(),
        if rank == size - 1 {
            let mut v = vec![1.0f64; uneven.local_len()];
            v[0] = f64::NAN;
            v
        } else {
            vec![-5.0f64; uneven.local_len()]
        },
    )
    .unwrap();
    take_protocol_wire_trace();
    assert!(global_min(&f64_nan.view()).unwrap().unwrap().is_nan());
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_f64), cart),
            ("Allreduce", "MAX", "u32", Some(h_f64), cart),
            gate,
            ("Allreduce", "MIN", "f64", Some(1), cart),
            ("Allreduce", "MAX", "u32", Some(6), cart),
        ]
    );

    if size > 1 {
        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![1i32; uneven.local_len()];
        let v2 = vec![1i32; 2 * uneven.local_len()];
        let view = if rank == 0 {
            PencilArrayView::new(&uneven, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&uneven, &e1, &v1).unwrap()
        };
        assert_eq!(
            global_min(&view),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
    }
}

/// Entry-isolated protocol test for `pencil_array::global_max` (`Collectives.Reduction.globalMax`):
/// invokes only `global_max` so every `merge_nonfinite_flags` / `extreme_outcome` mutant fails
/// directly inside `global_max`.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn global_max_extreme_protocol_isolated() {
    use crate::preflight::{ProtocolWireCall, take_protocol_wire_trace};
    use mpi::raw::AsRaw;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let uneven = Pencil::<1, 1>::new(Arc::clone(&topology), [size + 1], [0]).unwrap();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();
    let h_i32 = expected_layout_halves::<i32, i32>(1, 1, 0, unit_cb);
    let h_f64 = expected_layout_halves::<f64, f64>(1, 1, 0, unit_cb);
    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);

    let i32_arr = PencilArray::from_vec(
        Arc::clone(&uneven),
        scalar.clone(),
        (0..uneven.local_len())
            .map(|j| (rank as i32) * 10 - (j as i32) * 3)
            .collect(),
    )
    .unwrap();
    let want_max = (0..size)
        .flat_map(|r| {
            let len = uneven.ranges_at([r]).unwrap()[0].len();
            (0..len).map(move |j| (r as i32) * 10 - (j as i32) * 3)
        })
        .max();
    take_protocol_wire_trace();
    assert_eq!(global_max(&i32_arr.view()).unwrap(), want_max);
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_i32), cart),
            ("Allreduce", "MAX", "u32", Some(h_i32), cart),
            gate,
            ("Allreduce", "MAX", "i32", Some(1), cart),
            ("Allreduce", "MAX", "u32", Some(6), cart),
        ]
    );

    let empty_i32 = PencilArray::from_vec(
        Arc::clone(&uneven),
        ExtraShape::new([0]).unwrap(),
        Vec::<i32>::new(),
    )
    .unwrap();
    assert_eq!(global_max(&empty_i32.view()).unwrap(), None);

    let finite =
        PencilArray::from_elem(Arc::clone(&uneven), scalar.clone(), (rank + 1) as f64).unwrap();
    assert_eq!(global_max(&finite.view()).unwrap(), Some(size as f64));

    let f64_nan = PencilArray::from_vec(
        Arc::clone(&uneven),
        scalar.clone(),
        if rank == size - 1 {
            let mut v = vec![1.0f64; uneven.local_len()];
            v[0] = f64::NAN;
            v
        } else {
            vec![-5.0f64; uneven.local_len()]
        },
    )
    .unwrap();
    take_protocol_wire_trace();
    assert!(global_max(&f64_nan.view()).unwrap().unwrap().is_nan());
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_f64), cart),
            ("Allreduce", "MAX", "u32", Some(h_f64), cart),
            gate,
            ("Allreduce", "MAX", "f64", Some(1), cart),
            ("Allreduce", "MAX", "u32", Some(6), cart),
        ]
    );

    if size > 1 {
        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![1i32; uneven.local_len()];
        let v2 = vec![1i32; 2 * uneven.local_len()];
        let view = if rank == 0 {
            PencilArrayView::new(&uneven, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&uneven, &e1, &v1).unwrap()
        };
        assert_eq!(
            global_max(&view),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
    }
}

/// Entry-isolated protocol test for complex `pencil_array::global_sum`
/// (`FloatCollectives.complexSumResolve`): invokes only `Complex64` and `Complex32` `global_sum`
/// so every `resolve_sum_nonfinite` mutant fails directly inside the complex sum path.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn complex_sum_resolve_protocol_isolated() {
    use crate::preflight::{ProtocolWireCall, take_protocol_wire_trace};
    use mpi::raw::AsRaw;
    use num_complex::Complex32;

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart = topology.communicator().as_raw();
    let pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [2 * size], [0]).unwrap();
    let scalar = ExtraShape::scalar();
    let unit_cb = std::any::type_name::<()>();
    let h_c64 = expected_layout_halves::<Complex64, Complex64>(1, 1, 0, unit_cb);
    let h_c32 = expected_layout_halves::<Complex32, Complex32>(1, 1, 0, unit_cb);
    let header: ProtocolWireCall = ("Allreduce", "MAX", "u64", Some(10), cart);
    let gate: ProtocolWireCall = ("Allreduce", "MIN", "i32", Some(1), cart);

    let c64 = Complex64::new;
    let c_cases = [
        // re: +Inf + -Inf -> NaN; im: +Inf -> +Inf
        (
            vec![
                c64(f64::INFINITY, f64::INFINITY),
                c64(f64::NEG_INFINITY, 1.0),
            ],
            vec![c64(1.0, 2.0), c64(0.0, 0.0)],
            (None, Some(f64::INFINITY)),
        ),
        // re: -Inf -> -Inf; im: NaN -> NaN
        (
            vec![c64(f64::NEG_INFINITY, f64::NAN), c64(1.0, 2.0)],
            vec![c64(0.0, f64::INFINITY), c64(0.0, 0.0)],
            (Some(f64::NEG_INFINITY), None),
        ),
        // both finite
        (
            vec![c64(1.0, 2.0), c64(3.0, 4.0)],
            vec![c64(1.0, 1.0), c64(0.0, 0.0)],
            (Some(4.0 + (size - 1) as f64), Some(6.0 + (size - 1) as f64)),
        ),
    ];
    for (r0, other, (want_re, want_im)) in c_cases {
        let vals = if rank == 0 { r0 } else { other };
        let arr = PencilArray::from_vec(Arc::clone(&pencil), scalar.clone(), vals).unwrap();
        take_protocol_wire_trace();
        let got = global_sum(&arr.view()).unwrap();
        assert_eq!(
            take_protocol_wire_trace(),
            [
                header,
                gate,
                ("Allreduce", "MIN", "u32", Some(h_c64), cart),
                ("Allreduce", "MAX", "u32", Some(h_c64), cart),
                gate,
                gate,
                (
                    "Allreduce",
                    "SUM",
                    std::any::type_name::<Complex64>(),
                    Some(1),
                    cart,
                ),
                ("Allreduce", "MAX", "u32", Some(6), cart),
            ]
        );
        match want_re {
            Some(w) => assert_eq!(got.re, w),
            None => assert!(got.re.is_nan()),
        }
        match want_im {
            Some(w) => assert_eq!(got.im, w),
            None => assert!(got.im.is_nan()),
        }
    }

    let nan32 = PencilArray::from_vec(
        Arc::clone(&pencil),
        scalar.clone(),
        vec![
            if rank == 0 {
                Complex32::new(f32::NAN, f32::NAN)
            } else {
                Complex32::new(0.0, 0.0)
            },
            Complex32::new(f32::NEG_INFINITY, f32::INFINITY),
        ],
    )
    .unwrap();
    let got = global_sum(&nan32.view()).unwrap();
    assert!(
        got.re.is_nan(),
        "expected Complex32 NaN to override -inf, got {got}"
    );
    assert!(
        got.im.is_nan(),
        "expected Complex32 NaN to override +inf, got {got}"
    );

    let c32_arr = PencilArray::from_vec(
        Arc::clone(&pencil),
        scalar.clone(),
        vec![Complex32::new(1.0, f32::INFINITY), Complex32::new(2.0, 0.0)],
    )
    .unwrap();
    take_protocol_wire_trace();
    let got_c32 = global_sum(&c32_arr.view()).unwrap();
    assert_eq!(got_c32.re, 3.0 * size as f32);
    assert_eq!(got_c32.im, f32::INFINITY);
    assert_eq!(
        take_protocol_wire_trace(),
        [
            header,
            gate,
            ("Allreduce", "MIN", "u32", Some(h_c32), cart),
            ("Allreduce", "MAX", "u32", Some(h_c32), cart),
            gate,
            gate,
            (
                "Allreduce",
                "SUM",
                std::any::type_name::<Complex32>(),
                Some(1),
                cart,
            ),
            ("Allreduce", "MAX", "u32", Some(6), cart),
        ]
    );

    if size > 1 {
        let e1 = ExtraShape::new([1]).unwrap();
        let e2 = ExtraShape::new([2]).unwrap();
        let v1 = vec![c64(1.0, 0.0); pencil.local_len()];
        let v2 = vec![c64(1.0, 0.0); 2 * pencil.local_len()];
        let view = if rank == 0 {
            PencilArrayView::new(&pencil, &e2, &v2).unwrap()
        } else {
            PencilArrayView::new(&pencil, &e1, &v1).unwrap()
        };
        assert_eq!(
            global_sum(&view),
            Err(CollectiveError::CollectiveDescriptorMismatch)
        );
    }
}
