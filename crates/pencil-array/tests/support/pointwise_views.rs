use std::sync::Arc;

use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::Communicator;
use pencil_array::{
    AxisPermutation, ExtraShape, MpiTopology, MultiInputError, Pencil, PencilArray, PointwiseError,
    map_reduce_many, pointwise_many, pointwise_many_in_place_views, pointwise_many_views,
    pointwise3_in_place_views, pointwise3_views,
};

#[derive(Debug, PartialEq)]
struct NonClone(u64);

fn array<T>(pencil: Arc<Pencil<2, 1>>, shape: ExtraShape, values: Vec<T>) -> PencilArray<T, 2, 1> {
    PencilArray::from_vec(pencil, shape, values).unwrap()
}

// Compatibility regression: the original public enum has exactly four variants.
// Do not add a wildcard or extend this match to accommodate new variants.
fn match_pointwise_error(error: PointwiseError) {
    match error {
        PointwiseError::IncompatiblePencils => {}
        PointwiseError::ExtraRankMismatch { .. } => {}
        PointwiseError::ExtraExtentMismatch { .. } => {}
        PointwiseError::Array(_) => {}
    }
}

fn exercise_four_apis(
    on: &PencilArray<i32, 2, 1>,
    out: &mut PencilArray<i32, 2, 1>,
    calls: &std::cell::Cell<usize>,
) {
    pointwise3_views(
        on.view(),
        on.view(),
        on.view(),
        out.view_mut(),
        |x, y, z| {
            calls.set(calls.get() + 1);
            x + y + z
        },
    )
    .unwrap();
    pointwise_many_views(&[on.view()], out.view_mut(), |xs| {
        calls.set(calls.get() + 1);
        *xs[0]
    })
    .unwrap();
    pointwise3_in_place_views(out.view_mut(), on.view(), on.view(), |x, y, z| {
        calls.set(calls.get() + 1);
        x + y + z
    })
    .unwrap();
    pointwise_many_in_place_views(out.view_mut(), &[on.view()], |x, xs| {
        calls.set(calls.get() + 1);
        x + xs[0]
    })
    .unwrap();
}

/// Run the pointwise borrowed-view matrix from `multi_input`.
///
/// Invocation from the existing MPI test:
/// `support::pointwise_views::run(&world);`
pub fn run<C: Communicator>(world: &C) {
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(world, [size]).unwrap();
    let permutation = AxisPermutation::new([1, 0]).unwrap();
    let pencil =
        Pencil::<2, 1>::new_permuted(Arc::clone(&topology), [2, 3], [0], permutation.clone())
            .unwrap();
    let spatial = pencil.local_len();
    let shape_a = ExtraShape::new([1, 3]).unwrap();
    let shape_b = ExtraShape::new([2, 1]).unwrap();
    let shape_c = ExtraShape::new([1, 1]).unwrap();
    let output_shape = ExtraShape::new([2, 3]).unwrap();

    let a = array(
        Arc::clone(&pencil),
        shape_a,
        (0..3 * spatial)
            .map(|i| 10_i64 + (i / spatial) as i64 + (i % spatial) as i64)
            .collect(),
    );
    let b = array(
        Arc::clone(&pencil),
        shape_b,
        (0..2 * spatial)
            .map(|i| 100_i64 + (i / spatial) as i64 + (i % spatial) as i64)
            .collect(),
    );
    let c = array(
        Arc::clone(&pencil),
        shape_c,
        (0..spatial).map(|i| 1_000_i64 + i as i64).collect(),
    );

    // All four view APIs, including singleton broadcasting and physical order.
    let mut typed_out = array(
        Arc::clone(&pencil),
        output_shape.clone(),
        vec![0; 6 * spatial],
    );
    let mut seen = Vec::new();
    pointwise3_views(
        a.view(),
        b.view(),
        c.view(),
        typed_out.view_mut(),
        |x, y, z| {
            seen.push((*x, *y, *z));
            x + y + z
        },
    )
    .unwrap();
    for e in 0..6 {
        let expected = 10 + (e / 2) as i64 + 100 + (e % 2) as i64 + 1_000;
        for k in 0..spatial {
            assert_eq!(
                typed_out.as_slice()[e * spatial + k],
                expected + 3 * k as i64
            );
            assert_eq!(
                seen[e * spatial + k],
                (
                    10 + (e / 2) as i64 + k as i64,
                    100 + (e % 2) as i64 + k as i64,
                    1000 + k as i64
                )
            );
        }
    }

    let mut many_out = array(
        Arc::clone(&pencil),
        output_shape.clone(),
        vec![0; 6 * spatial],
    );
    pointwise_many_views(&[a.view(), b.view(), c.view()], many_out.view_mut(), |xs| {
        xs.iter().map(|x| **x).sum::<i64>()
    })
    .unwrap();
    assert_eq!(many_out.as_slice(), typed_out.as_slice());

    let mut typed_ip = array(
        Arc::clone(&pencil),
        output_shape.clone(),
        vec![7; 6 * spatial],
    );
    pointwise3_in_place_views(typed_ip.view_mut(), b.view(), c.view(), |x, y, z| x + y + z)
        .unwrap();
    for e in 0..6 {
        for k in 0..spatial {
            assert_eq!(
                typed_ip.as_slice()[e * spatial + k],
                1107 + (e % 2) as i64 + 2 * k as i64
            );
        }
    }

    // The in-place many API's output shape is the left input's shape, so use
    // the already-expanded output as the destination for this direct view call.
    let mut many_ip = array(
        Arc::clone(&pencil),
        output_shape.clone(),
        vec![7; 6 * spatial],
    );
    pointwise_many_in_place_views(many_ip.view_mut(), &[b.view(), c.view()], |x, xs| {
        *x + xs.iter().map(|v| **v).sum::<i64>()
    })
    .unwrap();
    for e in 0..6 {
        for k in 0..spatial {
            assert_eq!(
                many_ip.as_slice()[e * spatial + k],
                7 + 100 + (e % 2) as i64 + k as i64 + 1_000 + k as i64
            );
        }
    }

    // Dedicated nonempty [2 * size, 3] pencil covering 2-input broadcast paths
    // (#116, #117, #199) with collision-free base-100 weights on every rank.
    let pencil_nonempty = Pencil::<2, 1>::new_permuted(
        Arc::clone(&topology),
        [2 * size, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let local_x = pencil_nonempty.local_ranges()[0].clone();
    assert_eq!(pencil_nonempty.local_len(), 6);
    let fill_nonempty = |dims: [usize; 2]| -> Vec<i64> {
        let mut values = vec![0; dims[0] * dims[1] * 6];
        for e0 in 0..dims[0] {
            for e1 in 0..dims[1] {
                let extra_linear = e0 + dims[0] * e1;
                for x in 0..2usize {
                    for y in 0..3usize {
                        values[extra_linear * 6 + y + 3 * x] =
                            (e0 * 1_000_000 + e1 * 10_000 + (local_x.start + x) * 100 + y) as i64;
                    }
                }
            }
        }
        values
    };
    let a2 = array(
        Arc::clone(&pencil_nonempty),
        ExtraShape::new([1, 3]).unwrap(),
        fill_nonempty([1, 3]),
    );
    let b2 = array(
        Arc::clone(&pencil_nonempty),
        ExtraShape::new([2, 1]).unwrap(),
        fill_nonempty([2, 1]),
    );
    let mut owned_many2 = array(
        Arc::clone(&pencil_nonempty),
        output_shape.clone(),
        vec![0i64; 36],
    );
    pointwise_many(&[&a2, &b2], &mut owned_many2, |xs| *xs[0] + *xs[1]).unwrap();
    for e0 in 0..2usize {
        for e1 in 0..3usize {
            for x in 0..2usize {
                for y in 0..3usize {
                    let gx = local_x.start + x;
                    let a_val = (e1 * 10_000 + gx * 100 + y) as i64;
                    let b_val = (e0 * 1_000_000 + gx * 100 + y) as i64;
                    assert_eq!(
                        owned_many2.get_local(&[e0, e1], [x, y]),
                        Some(&(a_val + b_val))
                    );
                }
            }
        }
    }

    let mut many_ip2 = array(
        Arc::clone(&pencil_nonempty),
        output_shape.clone(),
        fill_nonempty([2, 3]),
    );
    let mut calls = 0usize;
    pointwise_many_in_place_views(many_ip2.view_mut(), &[a2.view(), b2.view()], |left, xs| {
        calls += 1;
        *left + *xs[0] + *xs[1]
    })
    .unwrap();
    assert_eq!(calls, 36);
    for e0 in 0..2usize {
        for e1 in 0..3usize {
            for x in 0..2usize {
                for y in 0..3usize {
                    let gx = local_x.start + x;
                    let a_val = (e1 * 10_000 + gx * 100 + y) as i64;
                    let b_val = (e0 * 1_000_000 + gx * 100 + y) as i64;
                    let left_val = (e0 * 1_000_000 + e1 * 10_000 + gx * 100 + y) as i64;
                    assert_eq!(
                        many_ip2.get_local(&[e0, e1], [x, y]),
                        Some(&(left_val + a_val + b_val))
                    );
                }
            }
        }
    }

    let mapped = map_reduce_many(
        topology.communicator(),
        &[a2.view(), b2.view()],
        0i64,
        |xs| *xs[0] + *xs[1],
        |left, right| left + right,
    )
    .unwrap();
    let local_expected: i64 = owned_many2.as_slice().iter().sum();
    let mut global_expected = 0i64;
    topology.communicator().all_reduce_into(
        &local_expected,
        &mut global_expected,
        SystemOperation::sum(),
    );
    assert_eq!(mapped, global_expected);

    // Non-Clone heterogeneous in-place typed-three input.
    let mut na =
        PencilArray::from_fn(Arc::clone(&pencil), ExtraShape::scalar(), || NonClone(2)).unwrap();
    let nb = PencilArray::from_fn(Arc::clone(&pencil), ExtraShape::scalar(), || 3_u64).unwrap();
    let nc = PencilArray::from_fn(Arc::clone(&pencil), ExtraShape::scalar(), || 4_i32).unwrap();
    pointwise3_in_place_views(na.view_mut(), nb.view(), nc.view(), |x, y, z| {
        NonClone(x.0 + *y + *z as u64)
    })
    .unwrap();
    assert!(na.as_slice().iter().all(|x| x.0 == 9));

    // Zero extras are valid and must not invoke callbacks.
    let zero = array(
        Arc::clone(&pencil),
        ExtraShape::new([0, 2]).unwrap(),
        Vec::<i32>::new(),
    );
    let mut zero_out = array(
        Arc::clone(&pencil),
        ExtraShape::new([0, 2]).unwrap(),
        Vec::new(),
    );
    let calls = std::cell::Cell::new(0);
    exercise_four_apis(&zero, &mut zero_out, &calls);
    assert_eq!(calls.get(), 0);

    // A rank-empty local geometry still validates and runs without callbacks.
    let empty_pencil =
        Pencil::<2, 1>::new_permuted(Arc::clone(&topology), [1, 3], [0], permutation).unwrap();
    let empty =
        PencilArray::from_elem(Arc::clone(&empty_pencil), ExtraShape::scalar(), 1_i32).unwrap();
    let mut empty_out =
        PencilArray::from_elem(Arc::clone(&empty_pencil), ExtraShape::scalar(), 0_i32).unwrap();
    exercise_four_apis(&empty, &mut empty_out, &calls);
    assert_eq!(calls.get(), 4 * empty_pencil.local_len());
    if empty_pencil.local_len() == 0 {
        assert!(empty_out.as_slice().is_empty());
    }

    assert!(matches!(
        pointwise_many_views::<i32, i32, _, 2, 1>(&[], empty_out.view_mut(), |_| 0),
        Err(MultiInputError::EmptyInputs)
    ));

    assert!(matches!(
        pointwise_many_in_place_views::<i32, _, 2, 1>(empty_out.view_mut(), &[], |_, _| 0),
        Err(MultiInputError::EmptyInputs)
    ));

    // Last-input validation is atomic for typed-three output and in-place APIs.
    let bad = array(
        Arc::clone(&pencil),
        ExtraShape::new([4, 3]).unwrap(),
        vec![9; 12 * spatial],
    );
    let mut sentinel = array(
        Arc::clone(&pencil),
        output_shape.clone(),
        vec![77; 6 * spatial],
    );
    let output_calls = std::cell::Cell::new(0);
    let error = pointwise3_views(
        a.view(),
        b.view(),
        bad.view(),
        sentinel.view_mut(),
        |x, y, z| {
            output_calls.set(output_calls.get() + 1);
            x + y + z
        },
    )
    .unwrap_err();
    if let MultiInputError::Input { source, .. } = error.clone() {
        match_pointwise_error(source);
    }
    assert!(matches!(error, MultiInputError::Input { index: 2, .. }));
    assert_eq!(output_calls.get(), 0);
    assert!(sentinel.as_slice().iter().all(|x| *x == 77));

    let mut inplace_sentinel = array(Arc::clone(&pencil), output_shape, vec![88; 6 * spatial]);
    let inplace_calls = std::cell::Cell::new(0);
    let error = pointwise3_in_place_views(
        inplace_sentinel.view_mut(),
        b.view(),
        bad.view(),
        |x, y, z| {
            inplace_calls.set(inplace_calls.get() + 1);
            *x + *y + *z
        },
    )
    .unwrap_err();
    if let MultiInputError::Input { source, .. } = error.clone() {
        match_pointwise_error(source);
    }
    assert!(matches!(error, MultiInputError::Input { index: 2, .. }));
    assert_eq!(inplace_calls.get(), 0);
    assert!(inplace_sentinel.as_slice().iter().all(|x| *x == 88));
    let error = pointwise_many_in_place_views(
        inplace_sentinel.view_mut(),
        &[b.view(), bad.view()],
        |x, _| {
            inplace_calls.set(inplace_calls.get() + 1);
            *x
        },
    )
    .unwrap_err();
    assert!(matches!(error, MultiInputError::Input { index: 1, .. }));
    assert_eq!(inplace_calls.get(), 0);
    assert!(inplace_sentinel.as_slice().iter().all(|x| *x == 88));

    // Exercise inline/heap boundaries: extra_rank = 8 (inline) vs 9 (heap) and
    // inputs = 4 (inline/fixed-K) vs 5 (heap fallback), including 9th-axis
    // broadcast and 5th-input validation error atomicity.
    for extra_rank in [8usize, 9] {
        let mut out_dims = vec![1usize; extra_rank];
        out_dims[extra_rank - 1] = 2;
        let bcast_dims = vec![1usize; extra_rank];
        let out_shape = ExtraShape::new(out_dims).unwrap();
        let bcast_shape = ExtraShape::new(bcast_dims).unwrap();
        let out_len = 2 * spatial;
        let full_inputs: Vec<_> = (0..5i32)
            .map(|idx| {
                if idx == 4 {
                    array(
                        Arc::clone(&pencil),
                        bcast_shape.clone(),
                        (0..spatial).map(|k| 1000 + k as i32).collect(),
                    )
                } else {
                    array(
                        Arc::clone(&pencil),
                        out_shape.clone(),
                        (0..out_len).map(|k| (idx + 1) * 100 + k as i32).collect(),
                    )
                }
            })
            .collect();
        let views5: Vec<_> = full_inputs.iter().map(PencilArray::view).collect();
        for count in [4usize, 5] {
            let mut out = array(Arc::clone(&pencil), out_shape.clone(), vec![0; out_len]);
            pointwise_many_views(&views5[..count], out.view_mut(), |xs| {
                xs.iter().map(|v| **v).sum()
            })
            .unwrap();
            let mut ip = array(
                Arc::clone(&pencil),
                out_shape.clone(),
                (0..out_len).map(|k| k as i32 + 5).collect(),
            );
            pointwise_many_in_place_views(ip.view_mut(), &views5[..count], |left, xs| {
                *left + xs.iter().map(|v| **v).sum::<i32>()
            })
            .unwrap();
            for k in 0..out_len {
                let mut expected: i32 = (0..count.min(4))
                    .map(|idx| (idx as i32 + 1) * 100 + k as i32)
                    .sum();
                if count == 5 {
                    expected += 1000 + (k % spatial) as i32;
                }
                assert_eq!(out.as_slice()[k], expected);
                assert_eq!(ip.as_slice()[k], expected + k as i32 + 5);
            }
        }
        // Fifth-input extent mismatch must report index 4 without mutating output.
        let mut bad_dims = vec![1usize; extra_rank];
        bad_dims[extra_rank - 1] = 3;
        let bad5 = array(
            Arc::clone(&pencil),
            ExtraShape::new(bad_dims).unwrap(),
            vec![1; 3 * spatial],
        );
        let bad_views = [
            full_inputs[0].view(),
            full_inputs[1].view(),
            full_inputs[2].view(),
            full_inputs[3].view(),
            bad5.view(),
        ];
        let mut sentinel_out = array(Arc::clone(&pencil), out_shape.clone(), vec![55; out_len]);
        let err = pointwise_many_views(&bad_views, sentinel_out.view_mut(), |_| {
            panic!("invalid 5th input must not invoke callback")
        })
        .unwrap_err();
        assert!(matches!(err, MultiInputError::Input { index: 4, .. }));
        assert!(sentinel_out.as_slice().iter().all(|&x| x == 55));

        let mut sentinel_ip = array(Arc::clone(&pencil), out_shape, vec![66; out_len]);
        let err = pointwise_many_in_place_views(sentinel_ip.view_mut(), &bad_views, |_, _| {
            panic!("invalid 5th input must not invoke callback")
        })
        .unwrap_err();
        assert!(matches!(err, MultiInputError::Input { index: 4, .. }));
        assert!(sentinel_ip.as_slice().iter().all(|&x| x == 66));
    }
}
