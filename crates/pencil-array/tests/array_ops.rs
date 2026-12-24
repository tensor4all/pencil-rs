#[path = "support/mpi_check.rs"]
mod mpi_check;

use mpi::topology::Communicator;
use num_complex::Complex64;
use pencil_array::*;
use std::{cell::Cell, sync::Arc};

fn array<T: Clone>(p: &Arc<Pencil<2, 1>>, dims: &[usize], value: T) -> PencilArray<T, 2, 1> {
    PencilArray::from_elem(p.clone(), ExtraShape::new(dims).unwrap(), value).unwrap()
}

fn pointwise(p: &Arc<Pencil<2, 1>>) {
    let n = p.local_len();
    let mut a = array(p, &[1, 3], 0i64);
    let mut b = array(p, &[2, 1], 0i64);
    for e1 in 0..3 {
        for k in 0..n {
            a.as_mut_slice()[e1 * n + k] = (e1 * 2 * n + k) as i64;
        }
    }
    for e0 in 0..2 {
        for k in 0..n {
            b.as_mut_slice()[e0 * n + k] = 100 + (e0 * 6 * n + k) as i64;
        }
    }
    let mut out = array(p, &[2, 3], -1);
    let mut calls = 0;
    let scalar = 7;
    let mut seen = Vec::with_capacity(out.len());
    pointwise2_views(a.view(), b.view(), out.view_mut(), |x, y| {
        calls += 1;
        seen.push((*x, *y));
        x + y + scalar
    })
    .unwrap();
    assert_eq!(calls, out.len());
    for e1 in 0..3 {
        for e0 in 0..2 {
            let batch = e0 + 2 * e1;
            for k in 0..n {
                assert_eq!(
                    seen[batch * n + k],
                    (a.as_slice()[e1 * n + k], b.as_slice()[e0 * n + k])
                );
                assert_eq!(
                    out.as_slice()[batch * n + k],
                    a.as_slice()[e1 * n + k] + b.as_slice()[e0 * n + k] + scalar
                );
            }
        }
    }
    let mut owned_out = array(p, &[2, 3], -1);
    pointwise2(&a, &b, &mut owned_out, |x, y| x + y + scalar).unwrap();
    assert_eq!(owned_out.as_slice(), out.as_slice());

    let before = out.as_slice().to_vec();
    let other = Pencil::new(p.topology().clone(), *p.global_shape(), [0]).unwrap();
    let topology = MpiTopology::<1>::new(
        p.topology().communicator(),
        [p.topology().communicator().size() as usize],
    )
    .unwrap();
    let different = Pencil::new_permuted(
        topology,
        *p.global_shape(),
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    for bad in [
        array(p, &[2, 2], 1),
        array(&other, &[2, 1], 1),
        array(p, &[1], 1),
        array(&different, &[2, 1], 1),
    ] {
        assert!(pointwise2(&a, &bad, &mut out, |_, _| panic!("rejected callback")).is_err());
        assert_eq!(out.as_slice(), before);
    }
    struct NonClone(i64);
    let mut nc = PencilArray::from_vec(
        p.clone(),
        ExtraShape::new([2, 3]).unwrap(),
        (0..out.len()).map(|_| NonClone(1)).collect(),
    )
    .unwrap();
    pointwise2_in_place(&mut nc, &b, |x, y| NonClone(x.0 + y)).unwrap();
    assert!(nc.as_slice().iter().all(|v| v.0 >= 101));
    pointwise2_in_place_views(nc.view_mut(), b.view(), |x, y| NonClone(x.0 - y)).unwrap();
    assert!(nc.as_slice().iter().all(|v| v.0 == 1));
    let (empty, singleton, mut empty_out) =
        (array(p, &[0], 1), array(p, &[1], 1), array(p, &[0], 9));
    pointwise2(&empty, &singleton, &mut empty_out, |_, _| {
        panic!("empty callback")
    })
    .unwrap();
}

fn reductions(p: &Arc<Pencil<2, 1>>, size: usize, rank: usize) {
    let a = array(p, &[1, 3], 2i64);
    let b = array(p, &[2, 1], 3i64);
    assert_eq!(
        zip_sum_by(&a.view(), &b.view(), |x, y| x * y).unwrap(),
        (p.global_len() * 36) as i64
    );
    assert_eq!(
        map_reduce2(&a.view(), &b.view(), 0i64, |x, y| x + y, |x, y| x + y).unwrap(),
        (p.global_len() * 30) as i64
    );
    // Addition is associative; observe the final rank-ordered fold separately.
    let one = array(p, &[], rank as i64 + 1);
    let local_calls = one.len();
    let mut operands = Vec::with_capacity(local_calls + size);
    map_reduce2(
        &one.view(),
        &one.view(),
        0i64,
        |x, _| *x,
        |x, y| {
            operands.push(y);
            x + y
        },
    )
    .unwrap();
    let topology = p.topology();
    let comm = topology.communicator();
    let local = (rank as i64 + 1) * local_calls as i64;
    let mut expected = vec![0i64; size];
    mpi::collective::CommunicatorCollectives::all_gather_into(comm, &local, &mut expected[..]);
    assert_eq!(&operands[local_calls..], expected);
    // The callback still runs for every output position after the checked
    // local sum overflows.
    let overflow_calls = Cell::new(0);
    let overflow = zip_sum_by(&a.view(), &b.view(), |_, _| {
        overflow_calls.set(overflow_calls.get() + 1);
        i32::MAX
    });
    assert!(all_ranks_succeeded(
        p.topology(),
        matches!(overflow, Err(CollectiveError::IntegerOverflow))
            && overflow_calls.get() == 6 * p.local_len()
    ));
    for scale in [1e300, 1e-300] {
        let result = zip_norm_by(&a.view(), &b.view(), |_, _| scale).unwrap();
        let expected = scale * (p.global_len() as f64 * 6.0).sqrt();
        assert!((result / expected - 1.0).abs() < 1e-12);
    }
    let norm = zip_norm_by(&a.view(), &b.view(), |_, _| Complex64::new(3.0, 4.0)).unwrap();
    assert!((norm / (5.0 * (p.global_len() as f64 * 6.0).sqrt()) - 1.0).abs() < 1e-12);
    assert!(min_by(&a.view(), |_| f64::NAN).unwrap().unwrap().is_nan());
    assert!(max_by(&a.view(), |_| f64::NAN).unwrap().unwrap().is_nan());
    assert_eq!(
        min_by(&a.view(), |_| f64::NEG_INFINITY).unwrap(),
        Some(f64::NEG_INFINITY)
    );
    assert_eq!(
        max_by(&a.view(), |_| f64::INFINITY).unwrap(),
        Some(f64::INFINITY)
    );
    let empty = array(p, &[0], 1i64);
    let single = array(p, &[1], 1i64);
    assert_eq!(min_by(&empty.view(), |_| 1).unwrap(), None);
    assert_eq!(max_by(&empty.view(), |_| 1).unwrap(), None);
    assert_eq!(
        map_reduce2(
            &empty.view(),
            &single.view(),
            0i64,
            |_, _| panic!("empty"),
            |x, y| x + y
        )
        .unwrap(),
        0
    );
    let duplicate_topology = MpiTopology::<1>::new(p.topology().communicator(), [size]).unwrap();
    let duplicate_pencil = Pencil::new_permuted(
        duplicate_topology,
        *p.global_shape(),
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let wrong_topology = array(&duplicate_pencil, &[2, 1], 3i64);
    let calls = Cell::new(0);
    let right = if rank == 0 { &wrong_topology } else { &b };
    assert!(matches!(
        map_reduce2(
            &a.view(),
            &right.view(),
            0i64,
            |x, y| {
                calls.set(calls.get() + 1);
                x + y
            },
            |x, y| x + y
        ),
        Err(CollectiveError::CollectivePreconditionFailed)
    ));
    assert_eq!(calls.get(), 0);
    let zip_sum_calls = Cell::new(0);
    let zip_sum = zip_sum_by(&a.view(), &right.view(), |x, y| {
        zip_sum_calls.set(zip_sum_calls.get() + 1);
        *x + *y
    });
    assert!(all_ranks_succeeded(
        p.topology(),
        matches!(zip_sum, Err(CollectiveError::CollectivePreconditionFailed))
            && zip_sum_calls.get() == 0
    ));
    let zip_norm_calls = Cell::new(0);
    let zip_norm = zip_norm_by(&a.view(), &right.view(), |x, y| {
        zip_norm_calls.set(zip_norm_calls.get() + 1);
        (*x + *y) as f64
    });
    assert!(all_ranks_succeeded(
        p.topology(),
        matches!(zip_norm, Err(CollectiveError::CollectivePreconditionFailed))
            && zip_norm_calls.get() == 0
    ));
    if size > 1 {
        for neutral in [
            if rank == 0 { -0.0 } else { 0.0 },
            f64::from_bits(0x7ff8000000000000 + u64::from(rank == 0)),
        ] {
            let calls = Cell::new(0);
            let result = map_reduce2(
                &a.view(),
                &b.view(),
                neutral,
                |_, _| {
                    calls.set(calls.get() + 1);
                    0.0
                },
                |x, y| x + y,
            );
            assert!(matches!(
                result,
                Err(CollectiveError::CollectiveDescriptorMismatch)
            ));
            assert_eq!(calls.get(), 0);
        }
        let bad = array(p, if rank == 0 { &[2, 2] } else { &[2, 1] }, 1i64);
        let calls = Cell::new(0);
        assert!(
            zip_sum_by(&a.view(), &bad.view(), |x, y| {
                calls.set(calls.get() + 1);
                x + y
            })
            .is_err()
        );
        assert_eq!(calls.get(), 0);
        let result = if rank == 0 {
            global_sum(&a.view())
        } else {
            zip_sum_by(&a.view(), &b.view(), |x, y| x + y)
        };
        assert!(matches!(
            result,
            Err(CollectiveError::CollectiveDescriptorMismatch)
        ));
    }
    assert_eq!(global_sum(&a.view()).unwrap(), (p.global_len() * 6) as i64);
}

// A zero extent keeps the extra element count empty even when an earlier
// axis product overflows usize. The empty plan must skip the stride products
// that would otherwise overflow before reaching the zero.
fn empty_overflow_shapes(p: &Arc<Pencil<2, 1>>) {
    for dims in [[usize::MAX, 2, 0], [0, usize::MAX, 2]] {
        let input = array(p, &dims, 1i64);
        let mut output = array(p, &dims, 9i64);
        let calls = Cell::new(0);
        let bump = || calls.set(calls.get() + 1);
        pointwise2(&input, &input, &mut output, |_, _| {
            bump();
            0
        })
        .unwrap();
        assert!(output.is_empty());
        assert_eq!(
            zip_sum_by(&input.view(), &input.view(), |_, _| {
                bump();
                1i64
            })
            .unwrap(),
            0
        );
        assert_eq!(
            map_reduce2(
                &input.view(),
                &input.view(),
                0i64,
                |_, _| {
                    bump();
                    1i64
                },
                |x, y| x + y
            )
            .unwrap(),
            0
        );
        assert_eq!(calls.get(), 0);
    }
}

fn preparation_failures(topology: &Arc<MpiTopology<1>>, size: usize) {
    let p = Pencil::<2, 1>::new(topology.clone(), [1, 1], [0]).unwrap();
    let make = |dims: &[usize]| {
        let extra = ExtraShape::new(dims).unwrap();
        PencilArray::from_vec(
            p.clone(),
            extra.clone(),
            vec![(); extra.element_count() * p.local_len()],
        )
        .unwrap()
    };
    let (huge, two, small) = (make(&[usize::MAX, 1]), make(&[1, 2]), make(&[1]));
    assert!(
        map_reduce2(
            &huge.view(),
            &two.view(),
            0i64,
            |_, _| panic!(),
            |x, y| x + y
        )
        .is_err()
    );
    assert!(zip_sum_by(&huge.view(), &two.view(), |_, _| -> f64 { panic!() }).is_err());
    assert!(zip_norm_by(&huge.view(), &two.view(), |_, _| -> f64 { panic!() }).is_err());
    assert_eq!(
        zip_sum_by(&small.view(), &small.view(), |_, _| 1i64).unwrap(),
        1
    );

    let no_inputs: [PencilArrayView<'_, i64, 2, 1>; 0] = [];
    let empty_many = map_reduce_many(
        topology.communicator(),
        &no_inputs,
        0i64,
        |_| 0i64,
        |l, r| l + r,
    );

    let pencil = Pencil::<2, 1>::new_permuted(
        Arc::clone(topology),
        [2 * size, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let permuted = pencil
        .with_permutation(AxisPermutation::new([0, 1]).unwrap())
        .unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let short_err = ArrayError::StorageLengthMismatch {
        required: 12,
        actual: 11,
    };
    let huge_extra = ExtraShape::new([usize::MAX / 2 + 1]).unwrap();
    let overflow = ArrayError::Geometry(GeometryError::SizeOverflow);
    let local_ok = empty_many == Err(CollectiveError::CollectivePreconditionFailed)
        && PencilArrayView::from_slice(&pencil, &extra, &[0i64; 11]).unwrap_err() == short_err
        && PencilArray::<i64, 2, 1>::from_vec(Arc::clone(&pencil), extra.clone(), vec![0i64; 11])
            .unwrap_err()
            == short_err
        && ManyPencilArray::<i64, 2, 1>::from_vec(
            vec![Arc::clone(&pencil), Arc::clone(&permuted)],
            0,
            extra,
            vec![0i64; 11],
        )
        .unwrap_err()
            == short_err
        && PencilArrayView::from_slice(&pencil, &huge_extra, &[] as &[i64]).unwrap_err()
            == overflow
        && PencilArray::<i64, 2, 1>::from_vec(Arc::clone(&pencil), huge_extra.clone(), Vec::new())
            .unwrap_err()
            == overflow
        && ManyPencilArray::<i64, 2, 1>::from_vec(
            vec![Arc::clone(&pencil), Arc::clone(&permuted)],
            0,
            huge_extra,
            Vec::new(),
        )
        .unwrap_err()
            == overflow;
    mpi_check::check_all(topology.communicator(), local_ok);
}

fn pointwise_two_input_error_precedence(p: &Arc<Pencil<2, 1>>) {
    let other = Pencil::new(p.topology().clone(), *p.global_shape(), [0]).unwrap();
    let check = |in_place: bool,
                 left: &PencilArray<i64, 2, 1>,
                 right: &PencilArray<i64, 2, 1>,
                 expected: PointwiseError| {
        let mut out = array(p, &[2, 3], -1i64);
        let calls = Cell::new(0);
        let err = if in_place {
            pointwise2_in_place_views(out.view_mut(), right.view(), |_, _| {
                calls.set(calls.get() + 1);
                0
            })
        } else {
            pointwise2_views(left.view(), right.view(), out.view_mut(), |_, _| {
                calls.set(calls.get() + 1);
                0
            })
        }
        .unwrap_err();
        assert_eq!((err, calls.get()), (expected, 0));
        assert!(out.as_slice().iter().all(|&v| v == -1));
    };
    let dummy = array(p, &[2, 3], 0);
    check(
        false,
        &array(p, &[2, 2], 1),
        &array(&other, &[2, 3], 2),
        PointwiseError::IncompatiblePencils,
    );
    check(
        false,
        &array(p, &[2], 1),
        &array(p, &[2, 2], 2),
        PointwiseError::ExtraRankMismatch {
            expected: 2,
            actual: 1,
        },
    );
    check(
        true,
        &dummy,
        &array(&other, &[2, 2], 2),
        PointwiseError::IncompatiblePencils,
    );
    check(
        true,
        &dummy,
        &array(p, &[2, 2], 2),
        PointwiseError::ExtraExtentMismatch {
            axis: 1,
            output: 3,
            input: 2,
        },
    );
}

#[test]
fn array_ops() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let size = world.size() as usize;
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    preparation_failures(&topology, size);
    for shape in [[size * 2 + 1, 3], [1, 1]] {
        let p = Pencil::new_permuted(
            topology.clone(),
            shape,
            [0],
            AxisPermutation::new([1, 0]).unwrap(),
        )
        .unwrap();
        pointwise(&p);
        pointwise_two_input_error_precedence(&p);
        empty_overflow_shapes(&p);
        reductions(&p, size, p.topology().communicator().rank() as usize);
    }
}
