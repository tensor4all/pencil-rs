use std::sync::Arc;

use mpi::traits::*;
use pencil_array::{
    AxisPermutation, ExtraShape, LocalGrid, MpiTopology, Pencil, PencilArray, PencilArrayView,
};

#[derive(Debug, PartialEq, Eq)]
struct Coordinate(usize);

fn coordinates<const N: usize>(shape: [usize; N]) -> [Vec<Coordinate>; N] {
    std::array::from_fn(|axis| (0..shape[axis]).map(Coordinate).collect())
}

fn expected_memory_points<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
) -> Vec<[usize; N]> {
    let memory_shape = pencil.local_shape_memory();
    let axes_in_memory_order = pencil.permutation().axes().map(|axis| axis.index());
    let mut points = Vec::with_capacity(pencil.local_len());

    for linear in 0..pencil.local_len() {
        let mut remainder = linear;
        let mut memory_indices = [0; N];
        for position in 0..N {
            memory_indices[position] = remainder % memory_shape[position];
            remainder /= memory_shape[position];
        }
        let mut logical_indices = [0; N];
        for (position, &axis) in axes_in_memory_order.iter().enumerate() {
            logical_indices[axis] = pencil.local_ranges()[axis].start + memory_indices[position];
        }
        points.push(logical_indices);
    }
    points
}

fn assert_grid<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    grid: &LocalGrid<'_, Coordinate, N>,
) {
    assert_eq!(
        grid.iter()
            .map(|point| point.map(|coordinate| coordinate.0))
            .collect::<Vec<_>>(),
        expected_memory_points(pencil),
    );
    assert_eq!(grid.iter().len(), pencil.local_len());
    assert!(grid.axis(N).is_none());
    assert!(grid.axis(usize::MAX).is_none());

    if pencil.local_len() == 0 {
        assert!(grid.get_local([0; N]).is_none());
    } else {
        let point = grid.get_local([0; N]).unwrap();
        for (axis, coordinate) in point.into_iter().enumerate() {
            assert_eq!(coordinate.0, pencil.local_ranges()[axis].start);
        }
    }
    assert!(grid.get_local(pencil.local_shape_logical()).is_none());
}

fn physical_offset<const N: usize>(
    memory_shape: [usize; N],
    axes_in_memory_order: [usize; N],
    logical_indices: [usize; N],
) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    for position in 0..N {
        offset += logical_indices[axes_in_memory_order[position]] * stride;
        stride *= memory_shape[position];
    }
    offset
}

#[test]
fn global_access_and_local_grid_are_local_and_follow_memory_order() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let world_size = usize::try_from(world.size()).unwrap();
    let grid2 = match world_size {
        1 => [1, 1],
        4 => [2, 2],
        6 => [2, 3],
        other => panic!("run this test with mpiexec -n 1, -n 4, or -n 6, got {other}"),
    };

    let topology1 = MpiTopology::<1>::new(&world, [world_size]).unwrap();
    let pencil2 = Pencil::<2, 1>::new_permuted(
        Arc::clone(&topology1),
        [world_size * 2 + 1, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let axes2 = coordinates(*pencil2.global_shape());
    let axes2_refs = std::array::from_fn(|axis| axes2[axis].as_slice());
    let grid = pencil2.local_grid(axes2_refs).unwrap();
    assert_grid(pencil2.as_ref(), &grid);
    assert_eq!(grid.axis(0).unwrap().len(), pencil2.local_ranges()[0].len());
    assert_eq!(grid.axis(1).unwrap().len(), pencil2.local_ranges()[1].len());
    let mixed = grid.get_local([1, 2]).unwrap();
    assert_eq!(
        mixed.map(|coordinate| coordinate.0),
        [
            pencil2.local_ranges()[0].start + 1,
            pencil2.local_ranges()[1].start + 2,
        ],
    );

    let extra_shape = ExtraShape::new([2]).unwrap();
    let local_len = pencil2.local_len();
    let mut array = PencilArray::from_vec(
        Arc::clone(&pencil2),
        extra_shape,
        (0..local_len * 2).collect(),
    )
    .unwrap();
    let memory_shape = pencil2.local_shape_memory();
    let axes_in_memory_order = pencil2.permutation().axes().map(|axis| axis.index());
    let mut batches = array.as_slice().chunks_exact(local_len);
    for (extra, batch) in batches.by_ref().enumerate() {
        for (value, point) in batch.iter().zip(grid.iter()) {
            let local =
                std::array::from_fn(|axis| point[axis].0 - pencil2.local_ranges()[axis].start);
            let expected =
                extra * local_len + physical_offset(memory_shape, axes_in_memory_order, local);
            assert_eq!(*value, expected);
        }
    }
    assert!(batches.remainder().is_empty());

    for extra in 0..2 {
        for logical in expected_memory_points(pencil2.as_ref()) {
            let offset = physical_offset(
                memory_shape,
                axes_in_memory_order,
                [
                    logical[0] - pencil2.local_ranges()[0].start,
                    logical[1] - pencil2.local_ranges()[1].start,
                ],
            );
            let expected = extra * local_len + offset;
            assert_eq!(array.get_global(&[extra], logical), Some(&expected));
        }
    }

    let ranges = pencil2.local_ranges();
    let owned_global = [ranges[0].start, ranges[1].start];
    assert!(array.get_global(&[], owned_global).is_none());
    assert!(array.get_global(&[2], owned_global).is_none());
    if ranges[0].start > 0 {
        for extra in 0..2 {
            assert!(
                array
                    .get_global(&[extra], [ranges[0].start - 1, ranges[1].start])
                    .is_none()
            );
        }
    }
    if ranges[0].end < pencil2.global_shape()[0] {
        for extra in 0..2 {
            assert!(
                array
                    .get_global(&[extra], [ranges[0].end, ranges[1].start])
                    .is_none()
            );
        }
    }
    assert!(
        array
            .get_global(&[0], [pencil2.global_shape()[0], 0])
            .is_none()
    );
    if let Some(global) = expected_memory_points(pencil2.as_ref()).first().copied() {
        *array.get_global_mut(&[1], global).unwrap() = 999;
        assert_eq!(array.get_global(&[1], global), Some(&999));
        {
            let view = array.view();
            assert_eq!(view.get_global(&[1], global), Some(&999));
            let view_grid = view.local_grid(axes2_refs).unwrap();
            assert_grid(pencil2.as_ref(), &view_grid);
        }
        {
            let mut view = array.view_mut();
            *view.get_global_mut(&[1], global).unwrap() = 1000;
            assert_eq!(view.get_global(&[1], global), Some(&1000));
            let view_grid = view.local_grid(axes2_refs).unwrap();
            assert_grid(pencil2.as_ref(), &view_grid);
        }
    }
    let array_grid = array.local_grid(axes2_refs).unwrap();
    assert_grid(pencil2.as_ref(), &array_grid);

    let sparse = Pencil::<2, 1>::new(Arc::clone(&topology1), [1, 2], [0]).unwrap();
    let sparse_axes = coordinates(*sparse.global_shape());
    let sparse_refs = std::array::from_fn(|axis| sparse_axes[axis].as_slice());
    let sparse_grid = sparse.local_grid(sparse_refs).unwrap();
    if sparse.local_len() == 0 {
        assert_eq!(sparse_grid.iter().count(), 0);
        let sparse_array = PencilArray::<(), 2, 1>::from_vec(
            Arc::clone(&sparse),
            ExtraShape::scalar(),
            Vec::new(),
        )
        .unwrap();
        assert!(sparse_array.get_global(&[], [0, 0]).is_none());
    }

    let topology2 = MpiTopology::<2>::new(&world, grid2).unwrap();
    for c0 in 0..grid2[0] {
        for c1 in 0..grid2[1] {
            assert_eq!(
                topology2.rank_at([c0, c1]).unwrap(),
                i32::try_from(c0 * grid2[1] + c1).unwrap(),
                "Cartesian rank/coordinate enumeration must remain unchanged"
            );
        }
    }

    let global3 = [5, 3 * grid2[1], 4 * grid2[0]];
    let pencil3 = Pencil::<3, 2>::new_permuted(
        Arc::clone(&topology2),
        global3,
        [2, 0],
        AxisPermutation::new([2, 0, 1]).unwrap(),
    )
    .unwrap();
    let local3 = pencil3.local_shape_logical();
    let local3_spatial_len = local3[0] * local3[1] * local3[2];
    let extra3 = ExtraShape::new([2, 3]).unwrap();
    let memory3_shape = vec![local3[2], local3[0], local3[1], 2, 3];
    let logical3_shape = vec![local3[0], local3[1], local3[2], 2, 3];
    let array3 = PencilArray::from_vec(
        Arc::clone(&pencil3),
        extra3.clone(),
        (0..local3_spatial_len * 6).collect::<Vec<usize>>(),
    )
    .unwrap();
    assert_eq!(array3.memory_shape(), memory3_shape);
    assert_eq!(array3.logical_shape(), logical3_shape);
    let view3 = PencilArrayView::from_slice(pencil3.as_ref(), &extra3, array3.as_slice()).unwrap();
    assert_eq!(view3.memory_shape(), memory3_shape);
    assert_eq!(view3.logical_shape(), logical3_shape);
    let ranges3 = pencil3.local_ranges();
    for e1 in 0..3 {
        for e0 in 0..2 {
            for x in 0..local3[0] {
                for y in 0..local3[1] {
                    for z in 0..local3[2] {
                        let offset = z
                            + local3[2] * (x + local3[0] * y)
                            + local3_spatial_len * (e0 + 2 * e1);
                        let global = [
                            ranges3[0].start + x,
                            ranges3[1].start + y,
                            ranges3[2].start + z,
                        ];
                        assert_eq!(array3.get_local(&[e0, e1], [x, y, z]), Some(&offset));
                        assert_eq!(array3.get_global(&[e0, e1], global), Some(&offset));
                        assert_eq!(view3.get_local(&[e0, e1], [x, y, z]), Some(&offset));
                    }
                }
            }
        }
    }

    // Cyclic [2, 0, 1] 3D gather distinguishes forward and inverse permutations.
    let mut logical3 = PencilArray::from_elem(Arc::clone(&pencil3), extra3, 0_i32).unwrap();
    for e1 in 0..3 {
        for e0 in 0..2 {
            for x in 0..local3[0] {
                for y in 0..local3[1] {
                    for z in 0..local3[2] {
                        let gx = ranges3[0].start + x;
                        let gy = ranges3[1].start + y;
                        let gz = ranges3[2].start + z;
                        *logical3.get_local_mut(&[e0, e1], [x, y, z]).unwrap() =
                            ((e1 * 2 + e0) * 100_000 + gx * 1_000 + gy * 100 + gz) as i32;
                    }
                }
            }
        }
    }
    let gathered3 = pencil_array::gather(&logical3.view(), 0).unwrap();
    if topology2.rank() == 0 {
        let expected = (0..3)
            .flat_map(|e1| {
                (0..2).flat_map(move |e0| {
                    (0..global3[2]).flat_map(move |gz| {
                        (0..global3[1]).flat_map(move |gy| {
                            (0..global3[0]).map(move |gx| {
                                ((e1 * 2 + e0) * 100_000 + gx * 1_000 + gy * 100 + gz) as i32
                            })
                        })
                    })
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(gathered3.as_deref(), Some(expected.as_slice()));
    } else {
        assert!(gathered3.is_none());
    }

    let sparse3 = Pencil::<3, 2>::new_permuted(
        Arc::clone(&topology2),
        [3, 1, 7],
        [1, 2],
        AxisPermutation::new([2, 0, 1]).unwrap(),
    )
    .unwrap();
    if world_size > 1 && topology2.local_coords()[0] == 0 {
        assert_eq!(
            sparse3.local_len(),
            0,
            "floor partition must retain empty ranks"
        );
    }
    let empty3 = PencilArray::<u8, 3, 2>::from_elem(
        Arc::clone(&sparse3),
        ExtraShape::new([2, 0, usize::MAX]).unwrap(),
        0,
    )
    .unwrap();
    assert!(empty3.is_empty());
    assert_eq!(
        empty3.memory_shape(),
        [sparse3.local_shape_memory().as_slice(), &[2, 0, usize::MAX]].concat()
    );
    let axes3 = coordinates(*pencil3.global_shape());
    let axes3_refs = std::array::from_fn(|axis| axes3[axis].as_slice());
    let grid3 = pencil3.local_grid(axes3_refs).unwrap();
    assert_grid(pencil3.as_ref(), &grid3);
    let mut bad_axes3 = axes3_refs;
    bad_axes3[1] = &axes3[1][..axes3[1].len() - 1];
    assert!(pencil3.local_grid(bad_axes3).is_err());

    let pencil4 = Pencil::<4, 2>::new_permuted(
        Arc::clone(&MpiTopology::<2>::new(&world, grid2).unwrap()),
        [3, 4 * grid2[0], 5, 6 * grid2[1]],
        [1, 3],
        AxisPermutation::new([3, 1, 0, 2]).unwrap(),
    )
    .unwrap();
    let axes4 = coordinates(*pencil4.global_shape());
    let axes4_refs = std::array::from_fn(|axis| axes4[axis].as_slice());
    let grid4 = pencil4.local_grid(axes4_refs).unwrap();
    assert_grid(pencil4.as_ref(), &grid4);

    let maximal = Pencil::<1, 1>::new(topology1, [usize::MAX], [0]).unwrap();
    let maximal_array = PencilArray::<(), 1, 1>::from_vec(
        Arc::clone(&maximal),
        ExtraShape::scalar(),
        vec![(); maximal.local_len()],
    )
    .unwrap();
    assert!(maximal_array.get_global(&[], [usize::MAX]).is_none());
    let local_end = maximal.local_ranges()[0].end;
    assert!(maximal_array.get_global(&[], [local_end - 1]).is_some());
}
