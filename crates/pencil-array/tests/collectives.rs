use std::{cell::Cell, sync::Arc};

use mpi::{
    collective::{CommunicatorCollectives, SystemOperation},
    topology::Communicator,
};
use num_complex::{Complex32, Complex64};
use pencil_array::{
    AllToAllvTransposePlan, AxisPermutation, CollectiveError, ExtraShape, MpiTopology, Pencil,
    PencilArray, PencilArrayView, SupportedScalar, TransposeError, all, all_by, any, any_by,
    gather, global_max, global_min, global_sum, l2_norm, map_reduce_many, map_reduce3, max_by,
    max_many_by, min_by, min_many_by, norm_by, norm_many_by, sum_by, sum_many_by,
};

fn check_all<C: CommunicatorCollectives>(communicator: &C, local: bool) {
    let local_word = i32::from(local);
    let mut all_valid = 0i32;
    communicator.all_reduce_into(&local_word, &mut all_valid, SystemOperation::min());
    assert_eq!(all_valid, 1, "a rank failed the collective test check");
}

fn check_prepared_sum<T: SupportedScalar + PartialEq>(
    communicator: &impl CommunicatorCollectives,
    expected_partials: usize,
) {
    let partials = T::prepare_collective_sum(communicator);
    check_all(
        communicator,
        partials
            .as_ref()
            .is_ok_and(|partials| partials.len() == expected_partials),
    );
    let mut partials = partials.unwrap();
    let result = T::collective_sum_prepared(communicator, T::zero(), [0; 6], &mut partials);
    check_all(communicator, result == Ok(T::zero()));
}

fn descriptor_mismatch<T>(result: &Result<T, CollectiveError>) -> bool {
    matches!(result, Err(CollectiveError::CollectiveDescriptorMismatch))
}

fn regular_array(pencil: Arc<Pencil<2, 2>>, extra: ExtraShape) -> PencilArray<i64, 2, 2> {
    let dimensions = extra.dimensions();
    assert_eq!(dimensions, &[2, 3]);
    let mut array = PencilArray::from_elem(Arc::clone(&pencil), extra, 0_i64).unwrap();
    let shape = pencil.local_shape_logical();
    let ranges = pencil.local_ranges().clone();
    for e0 in 0..2 {
        for e1 in 0..3 {
            for x in 0..shape[0] {
                for y in 0..shape[1] {
                    let global_x = ranges[0].start + x;
                    let global_y = ranges[1].start + y;
                    *array.get_local_mut(&[e0, e1], [x, y]).unwrap() =
                        (e0 * 100_000 + e1 * 10_000 + global_x * 100 + global_y) as i64;
                }
            }
        }
    }
    array
}

fn regular_expected() -> Vec<i64> {
    (0..3)
        .flat_map(|e1| {
            (0..2).flat_map(move |e0| {
                (0..7).flat_map(move |y| {
                    (0..5).map(move |x| (e0 * 100_000 + e1 * 10_000 + x * 100 + y) as i64)
                })
            })
        })
        .collect()
}

fn successful_empty_collective<C: CommunicatorCollectives>(
    communicator: &C,
    array: &PencilArray<i64, 2, 2>,
) {
    let result = global_sum(&array.view());
    check_all(communicator, result == Ok(7_i64));
}

fn run_cross_api_mismatch<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    topology: &Arc<MpiTopology<2>>,
    followup: &PencilArray<i64, 2, 2>,
) {
    if size == 1 {
        successful_empty_collective(communicator, followup);
        return;
    }

    // N and M match on both sides. Only the API operation namespace differs,
    // so this exercises the shared five-word header protocol itself.
    let source = Pencil::<3, 2>::new(Arc::clone(topology), [5, 5, 5], [0, 1]).unwrap();
    let destination = Pencil::<3, 2>::new(Arc::clone(topology), [5, 5, 5], [0, 2]).unwrap();
    let local_ok = if rank == 0 {
        let array =
            PencilArray::from_elem(Arc::clone(&source), ExtraShape::scalar(), 1_i64).unwrap();
        descriptor_mismatch(&array.global_sum())
    } else {
        matches!(
            AllToAllvTransposePlan::new(source, destination),
            Err(TransposeError::CollectiveDescriptorMismatch)
        )
    };
    check_all(communicator, local_ok);
    successful_empty_collective(communicator, followup);
}

#[allow(clippy::too_many_arguments)]
fn check_preflight_case<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    followup: &PencilArray<i64, 2, 2>,
    single: impl FnOnce() -> bool,
    root: impl FnOnce() -> bool,
    other: impl FnOnce() -> bool,
) {
    let local_ok = if size == 1 {
        single()
    } else if rank == 0 {
        root()
    } else {
        other()
    };
    check_all(communicator, local_ok);
    successful_empty_collective(communicator, followup);
}

fn run_descriptor_mismatch_suite<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    pencil: &Arc<Pencil<2, 2>>,
    followup: &PencilArray<i64, 2, 2>,
) {
    let scalar_i64 =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), 1_i64).unwrap();
    let scalar_i64_before = scalar_i64.as_slice().to_vec();

    // Input type mismatch.
    let scalar_f64 =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), 1.0_f64).unwrap();
    let scalar_f64_before = scalar_f64.as_slice().to_vec();
    check_preflight_case(
        communicator,
        rank,
        size,
        followup,
        || {
            global_sum(&scalar_i64.view()) == Ok(pencil.global_len() as i64)
                && scalar_i64.as_slice() == scalar_i64_before.as_slice()
        },
        || {
            descriptor_mismatch(&global_sum(&scalar_f64.view()))
                && scalar_f64.as_slice() == scalar_f64_before.as_slice()
        },
        || {
            descriptor_mismatch(&global_sum(&scalar_i64.view()))
                && scalar_i64.as_slice() == scalar_i64_before.as_slice()
        },
    );

    // Scalar precision mismatch.
    let scalar_i32 =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), 1_i32).unwrap();
    let scalar_i64_again =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), 1_i64).unwrap();
    let scalar_i32_before = scalar_i32.as_slice().to_vec();
    let scalar_i64_again_before = scalar_i64_again.as_slice().to_vec();
    check_preflight_case(
        communicator,
        rank,
        size,
        followup,
        || {
            global_sum(&scalar_i32.view()) == Ok(pencil.global_len() as i32)
                && scalar_i32.as_slice() == scalar_i32_before.as_slice()
        },
        || {
            descriptor_mismatch(&global_sum(&scalar_i32.view()))
                && scalar_i32.as_slice() == scalar_i32_before.as_slice()
        },
        || {
            descriptor_mismatch(&global_sum(&scalar_i64_again.view()))
                && scalar_i64_again.as_slice() == scalar_i64_again_before.as_slice()
        },
    );

    // Mismatched mapped output types must reject before invoking either
    // callback. The input snapshots also cover the no-write preflight path.
    let output_before = scalar_i64.as_slice().to_vec();
    let calls = Cell::new(0usize);
    check_preflight_case(
        communicator,
        rank,
        size,
        followup,
        || {
            let result = sum_by(&scalar_i64.view(), |value| {
                calls.set(calls.get() + 1);
                *value as i32
            });
            result == Ok(pencil.global_len() as i32)
                && calls.get() == scalar_i64.len()
                && scalar_i64.as_slice() == output_before.as_slice()
        },
        || {
            let result = sum_by(&scalar_i64.view(), |value| {
                calls.set(calls.get() + 1);
                *value as f32
            });
            descriptor_mismatch(&result)
                && calls.get() == 0
                && scalar_i64.as_slice() == output_before.as_slice()
        },
        || {
            let result = sum_by(&scalar_i64.view(), |value| {
                calls.set(calls.get() + 1);
                *value as f64
            });
            descriptor_mismatch(&result)
                && calls.get() == 0
                && scalar_i64.as_slice() == output_before.as_slice()
        },
    );

    // Norm output types are also part of the descriptor.
    let calls = Cell::new(0usize);
    check_preflight_case(
        communicator,
        rank,
        size,
        followup,
        || {
            let result = norm_by(&scalar_i64.view(), |value| {
                calls.set(calls.get() + 1);
                *value as f32
            });
            result.is_ok() && calls.get() == scalar_i64.len()
        },
        || {
            let result = norm_by(&scalar_i64.view(), |value| {
                calls.set(calls.get() + 1);
                *value as f32
            });
            descriptor_mismatch(&result) && calls.get() == 0
        },
        || {
            let result = norm_by(&scalar_i64.view(), |value| {
                calls.set(calls.get() + 1);
                *value as f64
            });
            descriptor_mismatch(&result) && calls.get() == 0
        },
    );

    // Operation mismatch.
    check_preflight_case(
        communicator,
        rank,
        size,
        followup,
        || global_sum(&scalar_i64.view()) == Ok(pencil.global_len() as i64),
        || descriptor_mismatch(&global_sum(&scalar_i64.view())),
        || descriptor_mismatch(&global_min(&scalar_i64.view())),
    );

    // Root mismatch is rejected by the descriptor before point-to-point
    // gather traffic begins.
    let gather_before = scalar_i64.as_slice().to_vec();
    let local_root = if rank == 0 { 0_i32 } else { 1_i32 };
    let local_ok = if size == 1 {
        gather(&scalar_i64.view(), 0_i32).is_ok()
            && scalar_i64.as_slice() == gather_before.as_slice()
    } else {
        descriptor_mismatch(&gather(&scalar_i64.view(), local_root))
            && scalar_i64.as_slice() == gather_before.as_slice()
    };
    check_all(communicator, local_ok);
    successful_empty_collective(communicator, followup);

    // Layout mismatch, including memory permutation, is also preflight-only.
    let wrong_pencil = pencil
        .with_permutation(AxisPermutation::identity())
        .unwrap();
    let wrong_array =
        PencilArray::from_elem(Arc::clone(&wrong_pencil), ExtraShape::scalar(), 1_i64).unwrap();
    let wrong_before = wrong_array.as_slice().to_vec();
    check_preflight_case(
        communicator,
        rank,
        size,
        followup,
        || global_sum(&scalar_i64.view()) == Ok(pencil.global_len() as i64),
        || {
            descriptor_mismatch(&global_sum(&wrong_array.view()))
                && wrong_array.as_slice() == wrong_before.as_slice()
        },
        || {
            descriptor_mismatch(&global_sum(&scalar_i64.view()))
                && scalar_i64.as_slice() == scalar_i64_before.as_slice()
        },
    );
}

fn check_cross_rank_overflow<T, C: CommunicatorCollectives>(
    communicator: &C,
    size: usize,
    pencil: &Arc<Pencil<2, 2>>,
    value: T,
    followup: &PencilArray<i64, 2, 2>,
) where
    T: pencil_array::SupportedScalar + Clone + PartialEq,
{
    let array = PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), value).unwrap();
    let before = array.as_slice().to_vec();
    let result = global_sum(&array.view());
    let local_ok = if size == 1 {
        result == Ok(value)
    } else {
        matches!(result, Err(CollectiveError::IntegerOverflow))
    } && array.as_slice() == before.as_slice();
    check_all(communicator, local_ok);
    successful_empty_collective(communicator, followup);
}

fn run_integer_overflow_tests<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    topology: &Arc<MpiTopology<2>>,
    pencil: &Arc<Pencil<2, 2>>,
    followup: &PencilArray<i64, 2, 2>,
) {
    // Rank zero overflows its local partial; the other ranks do not.
    let local_value = if rank == 0 { i32::MAX } else { 0_i32 };
    let local_array =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), local_value).unwrap();
    let local_before = local_array.as_slice().to_vec();
    let local_ok = matches!(
        global_sum(&local_array.view()),
        Err(CollectiveError::IntegerOverflow)
    ) && local_array.as_slice() == local_before.as_slice();
    check_all(communicator, local_ok);
    successful_empty_collective(communicator, followup);

    // Every rank's partial fits in i32/i64, but the checked rank-order fold does
    // not. This is distinct from the local partial overflow above.
    let grid = *topology.process_grid();
    let one_value_pencil = Pencil::<2, 2>::new(Arc::clone(topology), grid, [0, 1]).unwrap();
    check_cross_rank_overflow(
        communicator,
        size,
        &one_value_pencil,
        i32::MAX / 2 + 1,
        followup,
    );
    check_cross_rank_overflow(
        communicator,
        size,
        &one_value_pencil,
        i64::MAX / 2 + 1,
        followup,
    );
}

fn gather_ok(
    gathered: &Result<Option<Vec<i64>>, CollectiveError>,
    rank: usize,
    root: usize,
    expected: &[i64],
) -> bool {
    match gathered.as_ref() {
        Ok(Some(values)) => rank == root && values.as_slice() == expected,
        Ok(None) => rank != root,
        Err(_) => false,
    }
}

fn run_gather_tests<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    pencil: &Arc<Pencil<2, 2>>,
    array: &PencilArray<i64, 2, 2>,
    expected: &[i64],
) {
    let root = if size == 1 { 0 } else { size - 1 };
    let before = array.as_slice().to_vec();
    let gathered = gather(&array.view(), i32::try_from(root).unwrap());
    check_all(communicator, gather_ok(&gathered, rank, root, expected));
    check_all(communicator, array.as_slice() == before.as_slice());

    // A process whose local spatial block is empty can still be the root.
    let empty_pencil = Pencil::<2, 2>::new(Arc::clone(pencil.topology()), [1, 1], [0, 1]).unwrap();
    let empty_array =
        PencilArray::from_elem(Arc::clone(&empty_pencil), ExtraShape::scalar(), 7_i64).unwrap();
    let empty_before = empty_array.as_slice().to_vec();
    let gathered = gather(&empty_array.view(), i32::try_from(root).unwrap());
    check_all(communicator, gather_ok(&gathered, rank, root, &[7_i64]));
    check_all(
        communicator,
        empty_array.as_slice() == empty_before.as_slice(),
    );

    // No payload at all is a separate path from ranks with empty spatial
    // blocks. It must still return an allocated empty root vector.
    let zero_extra = ExtraShape::new([0]).unwrap();
    let zero_array = PencilArray::from_elem(Arc::clone(pencil), zero_extra, 9_i64).unwrap();
    let zero_before = zero_array.as_slice().to_vec();
    let gathered = gather(&zero_array.view(), i32::try_from(root).unwrap());
    check_all(communicator, gather_ok(&gathered, rank, root, &[]));
    check_all(
        communicator,
        zero_array.as_slice() == zero_before.as_slice(),
    );

    let bad_root = i32::try_from(size).unwrap();
    let before = array.as_slice().to_vec();
    let result = gather(&array.view(), bad_root);
    let expected_error = CollectiveError::RootOutOfBounds {
        root: i64::try_from(size).unwrap(),
        size,
    };
    let local_ok =
        result.as_ref().err() == Some(&expected_error) && array.as_slice() == before.as_slice();
    check_all(communicator, local_ok);
}

fn run_complex_sum_tests<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    pencil: &Arc<Pencil<2, 2>>,
    followup: &PencilArray<i64, 2, 2>,
) {
    // Rank one has finite partials that overflow to the opposite signs. Rank
    // zero contributes exactly one input infinity per component. Raw input
    // flags, rather than native partial results, determine the answer.
    let mut witness = vec![Complex32::new(0.0, 0.0); pencil.local_len()];
    if rank == 0 {
        witness[0] = Complex32::new(f32::INFINITY, f32::NEG_INFINITY);
    } else if size > 1 && rank == 1 {
        witness.fill(Complex32::new(-f32::MAX, f32::MAX));
    }
    let witness_array =
        PencilArray::from_vec(Arc::clone(pencil), ExtraShape::scalar(), witness).unwrap();
    let witness_result = global_sum(&witness_array.view());
    let witness_ok = match witness_result {
        Ok(value) => {
            value.re.is_infinite()
                && value.re.is_sign_positive()
                && value.im.is_infinite()
                && value.im.is_sign_negative()
        }
        Err(_) => false,
    };
    check_all(communicator, witness_ok);

    // NaN wins independently for each complex component.
    let mut nan_values = vec![Complex32::new(0.0, 0.0); pencil.local_len()];
    if rank == 0 {
        nan_values[0] = Complex32::new(f32::NAN, 3.0);
    }
    let nan_array =
        PencilArray::from_vec(Arc::clone(pencil), ExtraShape::scalar(), nan_values).unwrap();
    let nan_result = global_sum(&nan_array.view());
    let nan_ok = match nan_result {
        Ok(value) => value.re.is_nan() && value.im.is_finite() && value.im == 3.0,
        Err(_) => false,
    };
    check_all(communicator, nan_ok);

    // Opposing input signs produce NaN; with one rank, the lone sign is kept.
    let opposing_value = if rank == 0 {
        Complex32::new(f32::INFINITY, 0.0)
    } else if size > 1 && rank == 1 {
        Complex32::new(f32::NEG_INFINITY, 0.0)
    } else {
        Complex32::new(0.0, 0.0)
    };
    let opposing_array =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), opposing_value).unwrap();
    let opposing_result = global_sum(&opposing_array.view());
    let opposing_ok = match opposing_result {
        Ok(value) if size == 1 => value.re.is_infinite() && value.re.is_sign_positive(),
        Ok(value) => value.re.is_nan(),
        Err(_) => false,
    };
    check_all(communicator, opposing_ok);

    let finite_large = PencilArray::from_elem(
        Arc::clone(pencil),
        ExtraShape::scalar(),
        Complex32::new(f32::MAX, f32::MAX),
    )
    .unwrap();
    let norm_ok = l2_norm(&finite_large.view())
        .map(|value| value.is_infinite())
        .unwrap_or(false);
    check_all(communicator, norm_ok);
    successful_empty_collective(communicator, followup);
}

fn same_extreme(
    left: Result<Option<f64>, CollectiveError>,
    right: Result<Option<f64>, CollectiveError>,
) -> bool {
    match (left, right) {
        (Ok(Some(left)), Ok(Some(right))) => (left.is_nan() && right.is_nan()) || left == right,
        (Ok(None), Ok(None)) => true,
        _ => false,
    }
}

fn run_mapped_reduction_tests<C: CommunicatorCollectives>(
    communicator: &C,
    rank: usize,
    size: usize,
    topology: &Arc<MpiTopology<2>>,
    pencil: &Arc<Pencil<2, 2>>,
    array: &PencilArray<i64, 2, 2>,
    followup: &PencilArray<i64, 2, 2>,
) {
    // Every rank needs at least the first three callback positions below.
    check_all(communicator, array.len() >= 3);
    let local_input_count = array.len();

    let as_f64 = |value: &i64| *value as f64;
    let array_minimum = array.min_by(as_f64);
    let array_maximum = array.max_by(as_f64);
    let view_minimum = min_by(&array.view(), as_f64);
    let view_maximum = max_by(&array.view(), as_f64);
    check_all(
        communicator,
        array_minimum != array_maximum
            && same_extreme(array_minimum, view_minimum)
            && same_extreme(array_maximum, view_maximum),
    );

    // The checked local fold overflows at the second value even though the
    // mathematical total (`i32::MAX`) fits, and mapping still visits every
    // value.
    let calls = Cell::new(0usize);
    let result = sum_by(&array.view(), |_| {
        let k = calls.get();
        calls.set(k + 1);
        match k {
            0 => i32::MAX,
            1 => 1,
            2 => -1,
            _ => 0,
        }
    });
    check_all(
        communicator,
        matches!(result, Err(CollectiveError::IntegerOverflow)) && calls.get() == local_input_count,
    );
    successful_empty_collective(communicator, followup);

    // The local partial passes through +inf into NaN, but nonfinite handling
    // uses the raw callback values, so the declared -inf dominates.
    let calls = Cell::new(0usize);
    let result = sum_by(&array.view(), |_| {
        let k = calls.get();
        calls.set(k + 1);
        match k {
            0 | 1 => f64::MAX,
            2 => f64::NEG_INFINITY,
            _ => 0.0,
        }
    });
    check_all(
        communicator,
        result == Ok(f64::NEG_INFINITY) && calls.get() == local_input_count,
    );

    let calls = Cell::new(0usize);
    let result = sum_by(&array.view(), |_| {
        let k = calls.get();
        calls.set(k + 1);
        if k == 0 { f64::NAN } else { 1.0 }
    });
    check_all(
        communicator,
        matches!(result, Ok(value) if value.is_nan()) && calls.get() == local_input_count,
    );

    let calls = Cell::new(0usize);
    let result = sum_by(&array.view(), |_| {
        let k = calls.get();
        calls.set(k + 1);
        if k == 0 { f64::INFINITY } else { 1.0 }
    });
    check_all(
        communicator,
        result == Ok(f64::INFINITY) && calls.get() == local_input_count,
    );

    // Signed zero: starting at +0.0 yields +0.0 bits even when every mapped value is -0.0.
    let cart = array.pencil().topology().communicator();
    let neg_zero = sum_by(&array.view(), |_| -0.0_f64).unwrap();
    check_all(communicator, neg_zero.to_bits() == 0.0_f64.to_bits());
    let zip_neg_zero =
        pencil_array::zip_sum_by(&array.view(), &array.view(), |_, _| -0.0_f64).unwrap();
    check_all(communicator, zip_neg_zero.to_bits() == 0.0_f64.to_bits());
    let many_neg_zero = sum_many_by(cart, &[array.view(), array.view()], |_| -0.0_f64).unwrap();
    check_all(communicator, many_neg_zero.to_bits() == 0.0_f64.to_bits());

    // Complex mapped sum tracks real and imaginary nonfinite flags independently.
    let c_calls = Cell::new(0usize);
    let complex_res = pencil_array::zip_sum_by(&array.view(), &array.view(), |_, _| {
        let k = c_calls.get();
        c_calls.set(k + 1);
        match k {
            0 => Complex64::new(f64::NAN, f64::INFINITY),
            1 => Complex64::new(1.0, 2.0),
            _ => Complex64::new(0.0, 0.0),
        }
    })
    .unwrap();
    check_all(
        communicator,
        complex_res.re.is_nan()
            && complex_res.im.is_infinite()
            && complex_res.im.is_sign_positive()
            && c_calls.get() == local_input_count,
    );
    let c_many = sum_many_by(cart, &[array.view()], |_| {
        Complex64::new(-0.0_f64, f64::NEG_INFINITY)
    })
    .unwrap();
    check_all(
        communicator,
        c_many.re.to_bits() == 0.0_f64.to_bits()
            && c_many.im.is_infinite()
            && c_many.im.is_sign_negative(),
    );
    // Overflow + opposite-signed infinity yields (NaN, NaN) under plain IEEE
    // addition, so getting (-inf, +inf) proves both real and imaginary nonfinite
    // flags are tracked independently.
    let overflow_then_inf = |k: usize| match k {
        0 | 1 => Complex64::new(f64::MAX, -f64::MAX),
        2 => Complex64::new(f64::NEG_INFINITY, f64::INFINITY),
        _ => Complex64::new(0.0, 0.0),
    };
    let c_sum_calls = Cell::new(0usize);
    let c_sum = sum_by(&array.view(), |_| {
        let k = c_sum_calls.get();
        c_sum_calls.set(k + 1);
        overflow_then_inf(k)
    })
    .unwrap();
    check_all(
        communicator,
        c_sum == Complex64::new(f64::NEG_INFINITY, f64::INFINITY)
            && c_sum_calls.get() == local_input_count,
    );
    let c_zip_calls = Cell::new(0usize);
    let c_zip = pencil_array::zip_sum_by(&array.view(), &array.view(), |_, _| {
        let k = c_zip_calls.get();
        c_zip_calls.set(k + 1);
        overflow_then_inf(k)
    })
    .unwrap();
    check_all(
        communicator,
        c_zip == Complex64::new(f64::NEG_INFINITY, f64::INFINITY)
            && c_zip_calls.get() == local_input_count,
    );
    let c_many_calls = Cell::new(0usize);
    let c_many_flag = sum_many_by(cart, &[array.view(), array.view()], |_| {
        let k = c_many_calls.get();
        c_many_calls.set(k + 1);
        overflow_then_inf(k)
    })
    .unwrap();
    check_all(
        communicator,
        c_many_flag == Complex64::new(f64::NEG_INFINITY, f64::INFINITY)
            && c_many_calls.get() == local_input_count,
    );

    // Sequential left-to-right float/complex summation must match exact
    // sequential fold bit-for-bit across every sum API (`global_sum`, `sum_by`,
    // `zip_sum_by`, `sum_many_by` arities 1..=5, `SupportedScalar::local_sum`)
    // across `spatial=1` (all four float/complex types) and `spatial=5`
    // (`f64`), including near-MAX cancellation and rounding-sensitive cases.
    {
        let _ = size;
        let grid = *topology.process_grid();
        let active_len_for = |spatial_x: usize, extra_len: usize| {
            let shape = [grid[0] * spatial_x, grid[1]];
            let p = Pencil::new(Arc::clone(topology), shape, [0, 1]).unwrap();
            let extra = ExtraShape::new([extra_len]).unwrap();
            (p, extra)
        };
        let check_f64_shape =
            |spatial_x: usize, extra_len: usize, pattern: &[f64], expected: f64| {
                assert_eq!(spatial_x * extra_len, pattern.len());
                let (p, extra) = active_len_for(spatial_x, extra_len);
                let mut arr = PencilArray::from_elem(Arc::clone(&p), extra, 0.0_f64).unwrap();
                if rank == 0 {
                    arr.as_mut_slice().copy_from_slice(pattern);
                }
                let expected_bits = expected.to_bits();
                let s_global = global_sum(&arr.view()).unwrap();
                let s_by = sum_by(&arr.view(), |x| *x).unwrap();
                let s_zip = pencil_array::zip_sum_by(&arr.view(), &arr.view(), |x, _| *x).unwrap();
                let s_many1 = sum_many_by(cart, &[arr.view()], |xs| *xs[0]).unwrap();
                let s_many2 = sum_many_by(cart, &[arr.view(), arr.view()], |xs| *xs[0]).unwrap();
                let s_many3 =
                    sum_many_by(cart, &[arr.view(), arr.view(), arr.view()], |xs| *xs[0]).unwrap();
                let s_many4 = sum_many_by(
                    cart,
                    &[arr.view(), arr.view(), arr.view(), arr.view()],
                    |xs| *xs[0],
                )
                .unwrap();
                let s_many5 = sum_many_by(
                    cart,
                    &[arr.view(), arr.view(), arr.view(), arr.view(), arr.view()],
                    |xs| *xs[0],
                )
                .unwrap();
                let s_local = pencil_array::SupportedScalar::local_sum(arr.as_slice()).unwrap();
                check_all(
                    communicator,
                    s_global.to_bits() == expected_bits
                        && s_by.to_bits() == expected_bits
                        && s_zip.to_bits() == expected_bits
                        && s_many1.to_bits() == expected_bits
                        && s_many2.to_bits() == expected_bits
                        && s_many3.to_bits() == expected_bits
                        && s_many4.to_bits() == expected_bits
                        && s_many5.to_bits() == expected_bits
                        && (rank != 0 || s_local.to_bits() == expected_bits),
                );
            };
        let check_f64_pattern = |pattern: &[f64], expected: f64| {
            check_f64_shape(1, pattern.len(), pattern, expected);
        };
        let m64 = f64::MAX;
        let l64 = 3.0_f64 * 2.0_f64.powi(1022);
        let h64 = 2.0_f64.powi(970);
        check_f64_pattern(&[m64, -m64, 0.0, 0.0, m64, -m64, 0.0, 0.0], 0.0);
        check_f64_pattern(&[m64, 0.0, -m64, -m64], -m64);
        check_f64_pattern(&[m64, -m64, 0.0, 0.0, m64], m64);
        check_f64_pattern(&[l64, 0.0, -l64, -h64, h64, m64], m64);
        check_f64_pattern(&[l64, 0.0, -l64, -h64, h64, m64, -m64, 0.0], 0.0);
        let opus_f64 = [
            0.0,
            -m64 / 2.0,
            2.0_f64.powi(1023),
            -2.0_f64.powi(966),
            m64,
            -0.75 * m64,
        ];
        let opus_f64_expected = opus_f64.iter().fold(0.0_f64, |acc, &x| acc + x);
        assert!(opus_f64_expected.is_finite());
        check_f64_pattern(&opus_f64, opus_f64_expected);
        // Non-associative finite pattern across spatial=1 (extra=8) and
        // spatial=5 (extra=2) verifies bit-identical left-to-right folding
        // across every sum API and arity.
        let non_assoc_8 = [1.0e16, 1.0, 0.5, 0.25, -1.0e16, 1.0, 0.5, 0.25];
        let non_assoc_8_expected = non_assoc_8.iter().fold(0.0_f64, |acc, &x| acc + x);
        check_f64_pattern(&non_assoc_8, non_assoc_8_expected);
        let non_assoc_10 = [l64, 0.0, -l64, -h64, h64, m64, -m64, 1.0e16, 1.0, -1.0e16];
        let non_assoc_10_expected = non_assoc_10.iter().fold(0.0_f64, |acc, &x| acc + x);
        check_f64_shape(5, 2, &non_assoc_10, non_assoc_10_expected);

        let check_f32_pattern = |pattern: &[f32], expected: f32| {
            let (p, extra) = active_len_for(1, pattern.len());
            let mut arr = PencilArray::from_elem(Arc::clone(&p), extra, 0.0_f32).unwrap();
            if rank == 0 {
                arr.as_mut_slice().copy_from_slice(pattern);
            }
            let expected_bits = expected.to_bits();
            let s_global = global_sum(&arr.view()).unwrap();
            let s_by = sum_by(&arr.view(), |x| *x).unwrap();
            let s_zip = pencil_array::zip_sum_by(&arr.view(), &arr.view(), |x, _| *x).unwrap();
            let s_many1 = sum_many_by(cart, &[arr.view()], |xs| *xs[0]).unwrap();
            let s_many2 = sum_many_by(cart, &[arr.view(), arr.view()], |xs| *xs[0]).unwrap();
            let s_many3 =
                sum_many_by(cart, &[arr.view(), arr.view(), arr.view()], |xs| *xs[0]).unwrap();
            let s_many4 = sum_many_by(
                cart,
                &[arr.view(), arr.view(), arr.view(), arr.view()],
                |xs| *xs[0],
            )
            .unwrap();
            let s_many5 = sum_many_by(
                cart,
                &[arr.view(), arr.view(), arr.view(), arr.view(), arr.view()],
                |xs| *xs[0],
            )
            .unwrap();
            let s_local = pencil_array::SupportedScalar::local_sum(arr.as_slice()).unwrap();
            check_all(
                communicator,
                s_global.to_bits() == expected_bits
                    && s_by.to_bits() == expected_bits
                    && s_zip.to_bits() == expected_bits
                    && s_many1.to_bits() == expected_bits
                    && s_many2.to_bits() == expected_bits
                    && s_many3.to_bits() == expected_bits
                    && s_many4.to_bits() == expected_bits
                    && s_many5.to_bits() == expected_bits
                    && (rank != 0 || s_local.to_bits() == expected_bits),
            );
        };
        let m32 = f32::MAX;
        let l32 = 3.0_f32 * 2.0_f32.powi(126);
        let h32 = 2.0_f32.powi(103);
        check_f32_pattern(&[m32, -m32, 0.0, 0.0, m32, -m32, 0.0, 0.0], 0.0);
        check_f32_pattern(&[m32, 0.0, -m32, -m32], -m32);
        check_f32_pattern(&[m32, -m32, 0.0, 0.0, m32], m32);
        check_f32_pattern(&[l32, 0.0, -l32, -h32, h32, m32], m32);
        check_f32_pattern(&[l32, 0.0, -l32, -h32, h32, m32, -m32, 0.0], 0.0);
        let opus_f32 = [
            0.0,
            -m32 / 2.0,
            2.0_f32.powi(127),
            -2.0_f32.powi(101),
            m32,
            -0.75 * m32,
        ];
        let opus_f32_expected = opus_f32.iter().fold(0.0_f32, |acc, &x| acc + x);
        assert!(opus_f32_expected.is_finite());
        check_f32_pattern(&opus_f32, opus_f32_expected);

        let c64_bits = |z: Complex64| (z.re.to_bits(), z.im.to_bits());
        let check_c64_pattern = |pattern: &[Complex64], expected: Complex64| {
            let (p, extra) = active_len_for(1, pattern.len());
            let mut arr =
                PencilArray::from_elem(Arc::clone(&p), extra, Complex64::new(0.0, 0.0)).unwrap();
            if rank == 0 {
                arr.as_mut_slice().copy_from_slice(pattern);
            }
            let expected_bits = c64_bits(expected);
            let s_global = global_sum(&arr.view()).unwrap();
            let s_by = sum_by(&arr.view(), |x| *x).unwrap();
            let s_zip = pencil_array::zip_sum_by(&arr.view(), &arr.view(), |x, _| *x).unwrap();
            let s_many1 = sum_many_by(cart, &[arr.view()], |xs| *xs[0]).unwrap();
            let s_many2 = sum_many_by(cart, &[arr.view(), arr.view()], |xs| *xs[0]).unwrap();
            let s_many3 =
                sum_many_by(cart, &[arr.view(), arr.view(), arr.view()], |xs| *xs[0]).unwrap();
            let s_many4 = sum_many_by(
                cart,
                &[arr.view(), arr.view(), arr.view(), arr.view()],
                |xs| *xs[0],
            )
            .unwrap();
            let s_many5 = sum_many_by(
                cart,
                &[arr.view(), arr.view(), arr.view(), arr.view(), arr.view()],
                |xs| *xs[0],
            )
            .unwrap();
            let s_local = pencil_array::SupportedScalar::local_sum(arr.as_slice()).unwrap();
            check_all(
                communicator,
                c64_bits(s_global) == expected_bits
                    && c64_bits(s_by) == expected_bits
                    && c64_bits(s_zip) == expected_bits
                    && c64_bits(s_many1) == expected_bits
                    && c64_bits(s_many2) == expected_bits
                    && c64_bits(s_many3) == expected_bits
                    && c64_bits(s_many4) == expected_bits
                    && c64_bits(s_many5) == expected_bits
                    && (rank != 0 || c64_bits(s_local) == expected_bits),
            );
        };
        check_c64_pattern(
            &[
                Complex64::new(m64, m64),
                Complex64::new(-m64, 0.0),
                Complex64::new(0.0, -m64),
                Complex64::new(0.0, -m64),
                Complex64::new(m64, m64),
                Complex64::new(-m64, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            ],
            Complex64::new(0.0, 0.0),
        );
        check_c64_pattern(
            &[
                Complex64::new(m64, m64),
                Complex64::new(0.0, -m64),
                Complex64::new(-m64, 0.0),
                Complex64::new(-m64, 0.0),
                Complex64::new(0.0, m64),
            ],
            Complex64::new(-m64, m64),
        );
        check_c64_pattern(
            &[
                Complex64::new(l64, l64),
                Complex64::new(0.0, 0.0),
                Complex64::new(-l64, -l64),
                Complex64::new(-h64, -h64),
                Complex64::new(h64, h64),
                Complex64::new(m64, m64),
            ],
            Complex64::new(m64, m64),
        );
        check_c64_pattern(
            &[
                Complex64::new(l64, l64),
                Complex64::new(0.0, 0.0),
                Complex64::new(-l64, -l64),
                Complex64::new(-h64, -h64),
                Complex64::new(h64, h64),
                Complex64::new(m64, m64),
                Complex64::new(-m64, -m64),
                Complex64::new(0.0, 0.0),
            ],
            Complex64::new(0.0, 0.0),
        );

        let c32_bits = |z: Complex32| (z.re.to_bits(), z.im.to_bits());
        let check_c32_pattern = |pattern: &[Complex32], expected: Complex32| {
            let (p, extra) = active_len_for(1, pattern.len());
            let mut arr =
                PencilArray::from_elem(Arc::clone(&p), extra, Complex32::new(0.0, 0.0)).unwrap();
            if rank == 0 {
                arr.as_mut_slice().copy_from_slice(pattern);
            }
            let expected_bits = c32_bits(expected);
            let s_global = global_sum(&arr.view()).unwrap();
            let s_by = sum_by(&arr.view(), |x| *x).unwrap();
            let s_zip = pencil_array::zip_sum_by(&arr.view(), &arr.view(), |x, _| *x).unwrap();
            let s_many1 = sum_many_by(cart, &[arr.view()], |xs| *xs[0]).unwrap();
            let s_many2 = sum_many_by(cart, &[arr.view(), arr.view()], |xs| *xs[0]).unwrap();
            let s_many3 =
                sum_many_by(cart, &[arr.view(), arr.view(), arr.view()], |xs| *xs[0]).unwrap();
            let s_many4 = sum_many_by(
                cart,
                &[arr.view(), arr.view(), arr.view(), arr.view()],
                |xs| *xs[0],
            )
            .unwrap();
            let s_many5 = sum_many_by(
                cart,
                &[arr.view(), arr.view(), arr.view(), arr.view(), arr.view()],
                |xs| *xs[0],
            )
            .unwrap();
            let s_local = pencil_array::SupportedScalar::local_sum(arr.as_slice()).unwrap();
            check_all(
                communicator,
                c32_bits(s_global) == expected_bits
                    && c32_bits(s_by) == expected_bits
                    && c32_bits(s_zip) == expected_bits
                    && c32_bits(s_many1) == expected_bits
                    && c32_bits(s_many2) == expected_bits
                    && c32_bits(s_many3) == expected_bits
                    && c32_bits(s_many4) == expected_bits
                    && c32_bits(s_many5) == expected_bits
                    && (rank != 0 || c32_bits(s_local) == expected_bits),
            );
        };
        check_c32_pattern(
            &[
                Complex32::new(m32, m32),
                Complex32::new(-m32, 0.0),
                Complex32::new(0.0, -m32),
                Complex32::new(0.0, -m32),
                Complex32::new(m32, m32),
                Complex32::new(-m32, 0.0),
                Complex32::new(0.0, 0.0),
                Complex32::new(0.0, 0.0),
            ],
            Complex32::new(0.0, 0.0),
        );
        check_c32_pattern(
            &[
                Complex32::new(m32, m32),
                Complex32::new(0.0, -m32),
                Complex32::new(-m32, 0.0),
                Complex32::new(-m32, 0.0),
                Complex32::new(0.0, m32),
            ],
            Complex32::new(-m32, m32),
        );
        check_c32_pattern(
            &[
                Complex32::new(l32, l32),
                Complex32::new(0.0, 0.0),
                Complex32::new(-l32, -l32),
                Complex32::new(-h32, -h32),
                Complex32::new(h32, h32),
                Complex32::new(m32, m32),
            ],
            Complex32::new(m32, m32),
        );
        check_c32_pattern(
            &[
                Complex32::new(l32, l32),
                Complex32::new(0.0, 0.0),
                Complex32::new(-l32, -l32),
                Complex32::new(-h32, -h32),
                Complex32::new(h32, h32),
                Complex32::new(m32, m32),
                Complex32::new(-m32, -m32),
                Complex32::new(0.0, 0.0),
            ],
            Complex32::new(0.0, 0.0),
        );
    }

    // NaN wins over infinity in the norm policy.
    let calls = Cell::new(0usize);
    let result = norm_by(&array.view(), |_| {
        let k = calls.get();
        calls.set(k + 1);
        match k {
            0 => f64::INFINITY,
            1 => f64::NAN,
            _ => 1.0,
        }
    });
    check_all(
        communicator,
        matches!(result, Ok(value) if value.is_nan()) && calls.get() == local_input_count,
    );

    // Finite complex components can still have an infinite magnitude.
    let result = norm_by(&array.view(), |_| Complex64::new(f64::MAX, f64::MAX));
    check_all(
        communicator,
        matches!(result, Ok(value) if value.is_infinite() && value.is_sign_positive()),
    );

    let result = norm_by(&array.view(), |_| -0.0_f64);
    check_all(
        communicator,
        matches!(result, Ok(value) if value == 0.0 && value.is_sign_positive()),
    );

    let empty =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::new([0]).unwrap(), 1_i64).unwrap();
    let calls = Cell::new(0usize);
    let result = norm_by(&empty.view(), |value| {
        calls.set(calls.get() + 1);
        *value as f64
    });
    check_all(
        communicator,
        matches!(result, Ok(value) if value == 0.0 && value.is_sign_positive()) && calls.get() == 0,
    );

    // Rank-local scales differ by 2^rank. The squared norm is
    // sum_r 4^r * 30 = 10 * (4^P - 1).
    let grid = *topology.process_grid();
    let scaled_pencil =
        Pencil::<2, 2>::new(Arc::clone(topology), [2 * grid[0], 2 * grid[1]], [0, 1]).unwrap();
    let mut scaled =
        PencilArray::<f64, 2, 2>::from_elem(Arc::clone(&scaled_pencil), ExtraShape::scalar(), 0.0)
            .unwrap();
    for (k, value) in scaled.as_mut_slice().iter_mut().enumerate() {
        *value = 2f64.powi(rank as i32) * (k + 1) as f64;
    }
    let expected = (10.0 * (4f64.powi(size as i32) - 1.0)).sqrt();
    let calls = Cell::new(0usize);
    let mapped = norm_by(&scaled.view(), |value| {
        calls.set(calls.get() + 1);
        *value
    });
    let direct = l2_norm(&scaled.view());
    let local_ok = scaled_pencil.local_len() == 4
        && calls.get() == 4
        && match (mapped, direct) {
            (Ok(mapped), Ok(direct)) => {
                (mapped - expected).abs() / expected < 1.0e-12
                    && (direct - expected).abs() / expected < 1.0e-12
                    && (mapped - direct).abs() / expected < 1.0e-12
            }
            _ => false,
        };
    check_all(communicator, local_ok);

    // The direct and mapped forms share their local fold, empty-input rule,
    // and NaN policy.
    let empty_f64 =
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::new([0]).unwrap(), 1.0_f64).unwrap();
    check_all(
        communicator,
        same_extreme(
            global_min(&empty_f64.view()),
            min_by(&empty_f64.view(), |value| *value),
        ) && same_extreme(
            global_max(&empty_f64.view()),
            max_by(&empty_f64.view(), |value| *value),
        ) && any(&empty_f64.view()) == any_by(&empty_f64.view(), |value| *value != 0.0)
            && all(&empty_f64.view()) == all_by(&empty_f64.view(), |value| *value != 0.0),
    );

    let nan = PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), f64::NAN).unwrap();
    check_all(
        communicator,
        same_extreme(global_min(&nan.view()), min_by(&nan.view(), |value| *value))
            && same_extreme(global_max(&nan.view()), max_by(&nan.view(), |value| *value))
            && any(&nan.view()) == any_by(&nan.view(), |value| *value != 0.0)
            && all(&nan.view()) == all_by(&nan.view(), |value| *value != 0.0),
    );
}

fn run_zero_final_broadcast_product_tests(topology: &Arc<MpiTopology<2>>, grid: [usize; 2]) {
    let pencil = Pencil::<2, 2>::new(Arc::clone(topology), grid, [0, 1]).unwrap();
    assert_eq!(pencil.local_len(), 1);
    let communicator = pencil.topology().communicator();

    let large_shape = ExtraShape::new([usize::MAX / 2, 1, 1]).unwrap();
    // ZST storage has no payload allocation; these huge lengths are never traversed.
    let large_storage = vec![(); usize::MAX / 2];
    let three_shape = ExtraShape::new([1, 3, 1]).unwrap();
    let three_storage = [(); 3];
    let zero_shape = ExtraShape::new([1, 1, 0]).unwrap();
    let zero_storage: [(); 0] = [];
    let final_empty = [
        PencilArrayView::from_slice(&pencil, &large_shape, &large_storage).unwrap(),
        PencilArrayView::from_slice(&pencil, &three_shape, &three_storage).unwrap(),
        PencilArrayView::from_slice(&pencil, &zero_shape, &zero_storage).unwrap(),
    ];

    let calls = Cell::new(0usize);
    let mapped3 = map_reduce3(
        communicator,
        &final_empty[0],
        &final_empty[1],
        &final_empty[2],
        0_i64,
        |_, _, _| {
            calls.set(calls.get() + 1);
            1_i64
        },
        |left, right| left + right,
    );
    let map3_empty = mapped3 == Ok(0) && calls.get() == 0;

    let calls = Cell::new(0usize);
    let mapped_many = map_reduce_many(
        communicator,
        &final_empty,
        0_i64,
        |_| {
            calls.set(calls.get() + 1);
            1_i64
        },
        |left, right| left + right,
    );
    let many_empty = mapped_many == Ok(0) && calls.get() == 0;

    let empty_shape = ExtraShape::new([0]).unwrap();
    let empty_storage: [(); 0] = [];
    let empty_view = PencilArrayView::from_slice(&pencil, &empty_shape, &empty_storage).unwrap();
    let sum_calls = Cell::new(0usize);
    let mapped_sum = sum_many_by(communicator, &final_empty, |_| {
        sum_calls.set(sum_calls.get() + 1);
        5_i64
    });
    let sum_oracle_calls = Cell::new(0usize);
    let sum_oracle = sum_by(&empty_view, |_| {
        sum_oracle_calls.set(sum_oracle_calls.get() + 1);
        5_i64
    });
    let sum_empty = mapped_sum == sum_oracle && sum_calls.get() == 0 && sum_oracle_calls.get() == 0;

    let norm_calls = Cell::new(0usize);
    let mapped_norm = norm_many_by(communicator, &final_empty, |_| {
        norm_calls.set(norm_calls.get() + 1);
        5.0_f64
    });
    let norm_oracle_calls = Cell::new(0usize);
    let norm_oracle = norm_by(&empty_view, |_| {
        norm_oracle_calls.set(norm_oracle_calls.get() + 1);
        5.0_f64
    });
    let norm_empty =
        mapped_norm == norm_oracle && norm_calls.get() == 0 && norm_oracle_calls.get() == 0;

    let min_calls = Cell::new(0usize);
    let mapped_min = min_many_by(communicator, &final_empty, |_| {
        min_calls.set(min_calls.get() + 1);
        5_i64
    });
    let min_oracle_calls = Cell::new(0usize);
    let min_oracle = min_by(&empty_view, |_| {
        min_oracle_calls.set(min_oracle_calls.get() + 1);
        5_i64
    });
    let min_empty = mapped_min == min_oracle && min_calls.get() == 0 && min_oracle_calls.get() == 0;

    let max_calls = Cell::new(0usize);
    let mapped_max = max_many_by(communicator, &final_empty, |_| {
        max_calls.set(max_calls.get() + 1);
        5_i64
    });
    let max_oracle_calls = Cell::new(0usize);
    let max_oracle = max_by(&empty_view, |_| {
        max_oracle_calls.set(max_oracle_calls.get() + 1);
        5_i64
    });
    let max_empty = mapped_max == max_oracle && max_calls.get() == 0 && max_oracle_calls.get() == 0;
    check_all(communicator, map3_empty);
    check_all(communicator, many_empty);
    check_all(communicator, sum_empty);
    check_all(communicator, norm_empty);
    check_all(communicator, min_empty);
    check_all(communicator, max_empty);

    let one_shape = ExtraShape::new([1, 1, 1]).unwrap();
    let one_storage = [()];
    let final_overflow = [
        PencilArrayView::from_slice(&pencil, &large_shape, &large_storage).unwrap(),
        PencilArrayView::from_slice(&pencil, &three_shape, &three_storage).unwrap(),
        PencilArrayView::from_slice(&pencil, &one_shape, &one_storage).unwrap(),
    ];
    let calls = Cell::new(0usize);
    let overflow3 = map_reduce3(
        communicator,
        &final_overflow[0],
        &final_overflow[1],
        &final_overflow[2],
        0_i64,
        |_, _, _| {
            calls.set(calls.get() + 1);
            1_i64
        },
        |left, right| left + right,
    );
    let overflow3_rejected = overflow3.is_err() && calls.get() == 0;
    let calls = Cell::new(0usize);
    let overflow_many = map_reduce_many(
        communicator,
        &final_overflow,
        0_i64,
        |_| {
            calls.set(calls.get() + 1);
            1_i64
        },
        |left, right| left + right,
    );
    let overflow_many_rejected = overflow_many.is_err() && calls.get() == 0;

    let two_shape = ExtraShape::new([2, 1, 1]).unwrap();
    let two_storage = [(); 2];
    let incompatible_shape = ExtraShape::new([3, 1, 1]).unwrap();
    let incompatible_storage = [(); 3];
    let incompatible = [
        PencilArrayView::from_slice(&pencil, &two_shape, &two_storage).unwrap(),
        PencilArrayView::from_slice(&pencil, &incompatible_shape, &incompatible_storage).unwrap(),
        PencilArrayView::from_slice(&pencil, &one_shape, &one_storage).unwrap(),
    ];
    let calls = Cell::new(0usize);
    let incompatible3 = map_reduce3(
        communicator,
        &incompatible[0],
        &incompatible[1],
        &incompatible[2],
        0_i64,
        |_, _, _| {
            calls.set(calls.get() + 1);
            1_i64
        },
        |left, right| left + right,
    );
    let incompatible3_rejected =
        incompatible3 == Err(CollectiveError::CollectivePreconditionFailed) && calls.get() == 0;
    let calls = Cell::new(0usize);
    let incompatible_many = map_reduce_many(
        communicator,
        &incompatible,
        0_i64,
        |_| {
            calls.set(calls.get() + 1);
            1_i64
        },
        |left, right| left + right,
    );
    let incompatible_many_rejected =
        incompatible_many == Err(CollectiveError::CollectivePreconditionFailed) && calls.get() == 0;
    check_all(
        communicator,
        overflow3_rejected
            && overflow_many_rejected
            && incompatible3_rejected
            && incompatible_many_rejected,
    );
}

fn run_many_error_precedence_tests(
    topology: &Arc<MpiTopology<2>>,
    pencil: &Arc<Pencil<2, 2>>,
    rank: usize,
    size: usize,
) {
    type ManyMap = fn(&[&i64]) -> i64;
    type ManyReduce = fn(i64, i64) -> i64;

    fn many_array(p: &Arc<Pencil<2, 2>>, dims: &[usize], value: i64) -> PencilArray<i64, 2, 2> {
        PencilArray::from_elem(Arc::clone(p), ExtraShape::new(dims).unwrap(), value).unwrap()
    }
    fn many_map_sum(values: &[&i64]) -> i64 {
        values.iter().map(|value| **value).sum()
    }
    fn many_reduce_sum(left: i64, right: i64) -> i64 {
        left + right
    }

    let communicator = topology.communicator();
    let callback = many_map_sum as ManyMap;
    let reduce = many_reduce_sum as ManyReduce;
    let valid = [
        many_array(pencil, &[1, 2], 1),
        many_array(pencil, &[1, 2], 2),
    ];
    let valid_views = [valid[0].view(), valid[1].view()];
    let expected = 3 * 2 * pencil.global_len() as i64;
    let valid_call =
        || map_reduce_many(communicator, &valid_views, 0_i64, callback, reduce) == Ok(expected);
    if size == 1 {
        check_all(communicator, valid_call());
        return;
    }

    // Rank 0's own preparation fails (its extra shapes [2] and [3] cannot be
    // broadcast), so every rank must return the readiness error, not the
    // descriptor-length mismatch that the differing shapes also produce.
    let incompatible = [many_array(pencil, &[2], 1), many_array(pencil, &[3], 1)];
    let incompatible_views = [incompatible[0].view(), incompatible[1].view()];
    let result = if rank == 0 {
        map_reduce_many(communicator, &incompatible_views, 0_i64, callback, reduce)
    } else {
        map_reduce_many(communicator, &valid_views, 0_i64, callback, reduce)
    };
    check_all(
        communicator,
        matches!(result, Err(CollectiveError::CollectivePreconditionFailed)),
    );
    check_all(communicator, valid_call());

    // Different input counts must be rejected before any preparation, even
    // when the combined expected descriptor length collides. One input
    // descriptor is `2 * (base + extra_dims)` words with `base` = 13 + 2N + 2M
    // + the type and callback name lengths, so one input with `base + 1`
    // dimensions matches two inputs with 0 and 1 dimensions.
    let base_words = 13
        + 2 * 2
        + 2 * 2
        + std::any::type_name::<i64>().len()
        + std::any::type_name::<i64>().len()
        + std::any::type_name::<(ManyMap, ManyReduce)>().len();
    let single = [many_array(pencil, &vec![1; base_words + 1], 1)];
    let single_views = [single[0].view()];
    let pair = [many_array(pencil, &[], 1), many_array(pencil, &[1], 1)];
    let pair_views = [pair[0].view(), pair[1].view()];
    let result = if rank == 0 {
        map_reduce_many(communicator, &single_views, 0_i64, callback, reduce)
    } else {
        map_reduce_many(communicator, &pair_views, 0_i64, callback, reduce)
    };
    check_all(
        communicator,
        matches!(result, Err(CollectiveError::CollectiveDescriptorMismatch)),
    );
    check_all(communicator, valid_call());
}

#[test]
fn reductions_and_logical_gather_cover_permuted_pencils() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();

    check_prepared_sum::<i32>(&world, size);
    check_prepared_sum::<i64>(&world, size);
    check_prepared_sum::<f32>(&world, 0);
    check_prepared_sum::<f64>(&world, 0);
    check_prepared_sum::<Complex32>(&world, 0);
    check_prepared_sum::<Complex64>(&world, 0);

    let grid = match size {
        1 => [1, 1],
        4 => [2, 2],
        6 => [2, 3],
        other => panic!("run with one, four, or six MPI ranks, got {other}"),
    };
    let topology = MpiTopology::<2>::new(&world, grid).unwrap();
    let pencil = Pencil::<2, 2>::new_permuted(
        Arc::clone(&topology),
        [5, 7],
        [1, 0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2, 3]).unwrap();
    let array = regular_array(Arc::clone(&pencil), extra);
    let expected = regular_expected();
    let expected_sum = expected.iter().sum::<i64>();
    let rank = usize::try_from(world.rank()).unwrap();

    let mixed_sum = match rank % 3 {
        0 => array.global_sum(),
        1 => array.view().global_sum(),
        _ => global_sum(&array.view()),
    };
    check_all(&world, mixed_sum == Ok(expected_sum));
    check_all(
        &world,
        global_min(&array.view()) == expected.iter().copied().min().map(Some).map(Ok).unwrap(),
    );
    check_all(
        &world,
        global_max(&array.view()) == expected.iter().copied().max().map(Some).map(Ok).unwrap(),
    );

    let expected_norm = expected
        .iter()
        .map(|&value| (value as f64) * (value as f64))
        .sum::<f64>()
        .sqrt();
    let norm_result = l2_norm(&array.view());
    check_all(
        &world,
        norm_result
            .map(|value| (value - expected_norm).abs() < 1.0e-6)
            .unwrap_or(false),
    );

    let empty =
        PencilArray::from_elem(Arc::clone(&pencil), ExtraShape::new([0]).unwrap(), 1_i64).unwrap();
    check_all(&world, global_sum(&empty.view()) == Ok(0_i64));
    check_all(&world, global_min(&empty.view()) == Ok(None));
    check_all(&world, global_max(&empty.view()) == Ok(None));
    check_all(&world, l2_norm(&empty.view()) == Ok(0.0));
    check_all(&world, all(&empty.view()) == Ok(true));
    check_all(&world, any(&empty.view()) == Ok(false));

    let any_calls = Cell::new(0usize);
    let any_result = any_by(&array.view(), |value| {
        any_calls.set(any_calls.get() + 1);
        *value < 0
    });
    check_all(
        &world,
        any_result == Ok(false) && any_calls.get() == array.len(),
    );
    let all_calls = Cell::new(0usize);
    let all_result = all_by(&array.view(), |value| {
        all_calls.set(all_calls.get() + 1);
        *value >= 0
    });
    check_all(
        &world,
        all_result == Ok(true) && all_calls.get() == array.len(),
    );

    // The first local value already decides these results, but the mapped
    // forms still visit every local value; only the direct forms short-circuit.
    let deciding_any_calls = Cell::new(0usize);
    let deciding_any_result = any_by(&array.view(), |_| {
        deciding_any_calls.set(deciding_any_calls.get() + 1);
        true
    });
    check_all(
        &world,
        deciding_any_result == Ok(true) && deciding_any_calls.get() == array.len(),
    );
    let deciding_all_calls = Cell::new(0usize);
    let deciding_all_result = all_by(&array.view(), |_| {
        deciding_all_calls.set(deciding_all_calls.get() + 1);
        false
    });
    check_all(
        &world,
        deciding_all_result == Ok(false) && deciding_all_calls.get() == array.len(),
    );

    check_all(
        &world,
        sum_by(&array.view(), |value| *value as i32) == Ok(expected_sum as i32),
    );
    let norm_by_result = norm_by(&array.view(), |value| *value as f32);
    let expected_norm_f32 = expected_norm as f32;
    check_all(
        &world,
        norm_by_result
            .map(|value| (value - expected_norm_f32).abs() < 2.0)
            .unwrap_or(false),
    );

    run_gather_tests(&world, rank, size, &pencil, &array, &expected);

    let empty_rank_pencil = Pencil::<2, 2>::new(Arc::clone(&topology), [1, 1], [0, 1]).unwrap();
    let empty_rank_array =
        PencilArray::from_elem(Arc::clone(&empty_rank_pencil), ExtraShape::scalar(), 7_i64)
            .unwrap();
    successful_empty_collective(&world, &empty_rank_array);

    run_cross_api_mismatch(&world, rank, size, &topology, &empty_rank_array);
    run_descriptor_mismatch_suite(&world, rank, size, &pencil, &empty_rank_array);
    run_integer_overflow_tests(&world, rank, size, &topology, &pencil, &empty_rank_array);
    run_complex_sum_tests(&world, rank, size, &pencil, &empty_rank_array);
    run_mapped_reduction_tests(
        &world,
        rank,
        size,
        &topology,
        &pencil,
        &array,
        &empty_rank_array,
    );
    run_many_error_precedence_tests(&topology, &pencil, rank, size);
    run_zero_final_broadcast_product_tests(&topology, grid);
}
