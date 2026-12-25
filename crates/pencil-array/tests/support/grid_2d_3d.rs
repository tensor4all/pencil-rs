use std::{fmt::Debug, sync::Arc};

use pencil_array::{ExtraShape, Pencil, PencilArray, PencilArrayView};

pub fn value_2d_u64(extra: [usize; 2], global: [usize; 2]) -> u64 {
    (extra[0] * 1_000_000 + extra[1] * 10_000 + global[0] * 100 + global[1]) as u64
}

pub fn value_3d(global: [usize; 3]) -> u64 {
    (global[0] * 10_000 + global[1] * 100 + global[2]) as u64
}

pub fn fill_2d<T: Copy>(
    pencil: Arc<Pencil<2, 1>>,
    extra_shape: ExtraShape,
    zero: T,
    value: fn([usize; 2], [usize; 2]) -> T,
) -> PencilArray<T, 2, 1> {
    let mut array = PencilArray::from_elem(Arc::clone(&pencil), extra_shape.clone(), zero).unwrap();
    let shape = pencil.local_shape_logical();
    let dims = extra_shape.dimensions();
    assert_eq!(dims.len(), 2);
    let ranges = pencil.local_ranges();
    for e0 in 0..dims[0] {
        for e1 in 0..dims[1] {
            for x in 0..shape[0] {
                for y in 0..shape[1] {
                    *array.get_local_mut(&[e0, e1], [x, y]).unwrap() =
                        value([e0, e1], [ranges[0].start + x, ranges[1].start + y]);
                }
            }
        }
    }
    array
}

pub fn check_view_2d<T: PartialEq + Debug>(
    view: &PencilArrayView<'_, T, 2, 1>,
    expected: &Pencil<2, 1>,
    expected_extra: [usize; 2],
    value: fn([usize; 2], [usize; 2]) -> T,
) {
    let shape = expected.local_shape_logical();
    assert_eq!(view.extra_shape().dimensions(), &expected_extra);
    let ranges = expected.local_ranges();
    for e0 in 0..expected_extra[0] {
        for e1 in 0..expected_extra[1] {
            for x in 0..shape[0] {
                for y in 0..shape[1] {
                    assert_eq!(
                        view.get_local(&[e0, e1], [x, y]),
                        Some(&value([e0, e1], [ranges[0].start + x, ranges[1].start + y])),
                    );
                }
            }
        }
    }
}

pub fn check_view_3d<T: PartialEq + Debug>(
    view: &PencilArrayView<'_, T, 3, 2>,
    expected: &Pencil<3, 2>,
    value: fn([usize; 3]) -> T,
) {
    assert!(view.extra_shape().dimensions().is_empty());
    let shape = expected.local_shape_logical();
    let ranges = expected.local_ranges();
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            for z in 0..shape[2] {
                let global = [
                    ranges[0].start + x,
                    ranges[1].start + y,
                    ranges[2].start + z,
                ];
                assert_eq!(view.get_local(&[], [x, y, z]), Some(&value(global)));
            }
        }
    }
}
