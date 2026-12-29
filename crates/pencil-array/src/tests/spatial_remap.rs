use super::{
    OwnerRoutes, RequestRoute, SpatialRemapError, SpatialRemapPlan, affine_coordinate,
    kernel_error, payload_layout, receive_layout,
};
use crate::scalar_kernel::{PartitionKernelError, owner_coordinates, partition_owner};
use mpi::Count;

fn validate_partition_layout(
    counts: &[Count],
    displacements: &[Count],
    logical_len: usize,
) -> Result<usize, SpatialRemapError> {
    crate::spatial_remap_kernel::validate_partition_layout(counts, displacements, logical_len)
        .map_err(kernel_error)
}

fn memory_offset_to_logical<const N: usize, const M: usize>(
    pencil: &crate::Pencil<N, M>,
    memory_linear: usize,
) -> [usize; N] {
    let memory_shape = pencil.local_shape_memory();
    let mut remainder = memory_linear;
    let mut logical = [0usize; N];
    for (memory_axis, axis) in pencil.permutation().axes().iter().enumerate() {
        logical[axis.index()] = remainder % memory_shape[memory_axis];
        remainder /= memory_shape[memory_axis];
    }
    logical
}

fn count_max() -> usize {
    usize::try_from(Count::MAX).unwrap()
}

fn routes_with_counts(counts: &[Count]) -> OwnerRoutes {
    let mut displacements = Vec::new();
    let mut next = 0usize;
    for &count in counts {
        displacements.push(Count::try_from(next).unwrap());
        next += usize::try_from(count).unwrap();
    }
    OwnerRoutes {
        entries: (0..next)
            .map(|index| RequestRoute {
                owner: 0,
                global_index: u64::try_from(index).unwrap(),
                destination_offset: index,
            })
            .collect(),
        counts: counts.to_vec(),
        displacements,
    }
}

#[test]
fn affine_mapping_handles_full_width_offsets_and_signs() {
    let shape = [5usize, 7];
    assert_eq!(
        affine_coordinate([0, 6], shape, &[1, -1], &[i128::MAX, i128::MIN]).unwrap(),
        [2, 6],
    );
    assert_eq!(
        affine_coordinate([4, 3], shape, &[-1, 1], &[i128::MIN, i128::MAX]).unwrap(),
        [3, 4],
    );
    assert!(matches!(
        affine_coordinate([0], [0], &[1], &[0]),
        Err(SpatialRemapError::StructuralInconsistency)
    ));
    assert!(matches!(
        affine_coordinate([0], [5], &[0], &[0]),
        Err(SpatialRemapError::StructuralInconsistency)
    ));
}

#[test]
fn partition_owner_values_and_errors() {
    assert!(matches!(partition_owner(0, 2, 4), Ok(1)));
    assert!(matches!(partition_owner(1, 2, 4), Ok(3)));
    assert!(matches!(partition_owner(5, 10, 3), Ok(1)));
    assert!(matches!(
        partition_owner(0, 4, 0),
        Err(PartitionKernelError::ZeroPartitions)
    ));
    assert!(matches!(
        partition_owner(0, 0, 2),
        Err(PartitionKernelError::CoordinateOutOfBounds)
    ));
    assert!(matches!(
        partition_owner(4, 4, 2),
        Err(PartitionKernelError::CoordinateOutOfBounds)
    ));

    let mut out = [9usize; 2];
    assert!(owner_coordinates(&[4, 1, 6], &[5, 7, 9], &[2, 0], &[3, 2], &mut out).is_ok());
    assert_eq!(out, [2, 1]);
    assert!(matches!(
        owner_coordinates(&[4, 1, 6], &[5, 7, 9], &[3, 0], &[3, 2], &mut out),
        Err(PartitionKernelError::CoordinateOutOfBounds)
    ));
    assert!(matches!(
        owner_coordinates(&[4, 1, 9], &[5, 7, 9], &[2, 0], &[3, 2], &mut out),
        Err(PartitionKernelError::CoordinateOutOfBounds)
    ));
}

#[test]
fn count_layout_checks_packed_nonoverlapping_segments() {
    assert_eq!(
        validate_partition_layout(&[2, 0, 3], &[0, 2, 2], 5).unwrap(),
        5
    );
    assert!(matches!(
        validate_partition_layout(&[2, 2], &[0, 1], 4),
        Err(SpatialRemapError::StructuralInconsistency),
    ));
    assert_eq!(
        validate_partition_layout(&[Count::MAX], &[0], count_max()).unwrap(),
        count_max(),
    );
}

#[test]
fn count_layout_accepts_total_above_count_max() {
    let total = count_max() + 1;
    assert_eq!(
        validate_partition_layout(&[Count::MAX, 1], &[0, Count::MAX], total).unwrap(),
        total,
    );
}

#[test]
fn count_layout_rejects_invalid_metadata() {
    let cases: &[(&[Count], &[Count], usize)] = &[
        (&[1], &[], 0),
        (&[], &[0], 0),
        (&[-1], &[0], 0),
        (&[0], &[-1], 0),
        (&[2], &[1], 4),
        (&[2, 1], &[0, 1], 4),
        (&[1, 2], &[0, 4], 5),
        (&[2], &[0], 3),
    ];
    for &(counts, displacements, logical_len) in cases {
        assert!(
            matches!(
                validate_partition_layout(counts, displacements, logical_len),
                Err(SpatialRemapError::StructuralInconsistency)
                    | Err(SpatialRemapError::MpiCountOverflow),
            ),
            "accepted counts {counts:?} displacements {displacements:?}",
        );
    }
}

#[test]
fn receive_layout_accepts_total_above_count_max() {
    let total = count_max() + 1;
    let layout = receive_layout(&[Count::MAX, 1], total).unwrap();
    assert_eq!(layout.displacements, [0, Count::MAX]);
    assert_eq!(layout.total, total);
}

#[test]
fn receive_layout_rejects_displacement_above_count_max() {
    assert!(matches!(
        receive_layout(&[Count::MAX, 1, 0], count_max() + 1),
        Err(SpatialRemapError::MpiCountOverflow),
    ));
}

fn assert_payload_err<T>(
    route_counts: &[Count],
    recv_counts: &[Count],
    recv_disps: &[Count],
    (src_len, dst_len, extra, peers): (usize, usize, usize, usize),
    check: fn(&SpatialRemapError) -> bool,
) {
    let routes = routes_with_counts(route_counts);
    let err = payload_layout::<T>(
        &routes,
        recv_counts,
        recv_disps,
        src_len,
        dst_len,
        extra,
        peers,
    )
    .unwrap_err();
    assert!(check(&err), "unexpected error: {err:?}");
}

#[test]
fn payload_layout_accepts_aggregate_above_count_max() {
    let extra = Count::MAX as usize / 2 + 1;
    let extra_count = Count::try_from(extra).unwrap();
    let routes = routes_with_counts(&[1, 1]);
    let payload = payload_layout::<u8>(&routes, &[1, 1], &[0, 1], 2, 2, extra, 2).unwrap();
    assert_eq!(
        (payload.send_len, payload.receive_len),
        (count_max() + 1, count_max() + 1)
    );
    assert_eq!(payload.send_counts, [extra_count, extra_count]);
    assert_eq!(payload.send_displacements, [0, extra_count]);
    assert_eq!(payload.receive_counts, [extra_count, extra_count]);
    assert_eq!(payload.receive_displacements, [0, extra_count]);
}

#[test]
fn payload_layout_rejects_peer_count_above_count_max() {
    assert_payload_err::<u8>(&[1], &[1], &[0], (1, 1, count_max() + 1, 1), |e| {
        matches!(e, SpatialRemapError::MpiCountOverflow)
    });
}

#[test]
fn payload_layout_rejects_peer_displacement_above_count_max() {
    let extra = Count::MAX as usize / 2 + 1;
    assert_payload_err::<u8>(&[1, 1, 1], &[1, 1, 1], &[0, 1, 2], (3, 3, extra, 3), |e| {
        matches!(e, SpatialRemapError::MpiCountOverflow)
    });
}

#[test]
fn payload_layout_rejects_byte_count_overflow() {
    assert_payload_err::<u16>(&[1], &[1], &[0], (1, 1, usize::MAX, 1), |e| {
        matches!(e, SpatialRemapError::SizeOverflow)
    });
}

#[test]
fn payload_layout_rejects_element_count_overflow() {
    assert_payload_err::<u8>(
        &[1, 0],
        &[Count::MAX, Count::MAX],
        &[0, Count::MAX],
        (count_max() * 2, 1, usize::MAX / 2 + 1, 2),
        |e| matches!(e, SpatialRemapError::SizeOverflow),
    );
}

#[test]
#[ignore = "MPI contract test; run under mpiexec with --ignored"]
fn mpi_preflight_failure_preserves_all_plan_state() {
    use std::sync::Arc;

    use mpi::{raw::traits::AsRaw, traits::*};

    use crate::{
        AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArrayView, PencilArrayViewMut,
    };

    let universe = mpi::initialize().expect("MPI must not already be initialized");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let source = Pencil::<2, 1>::new(Arc::clone(&topology), [7, 5], [0]).unwrap();
    let destination = Pencil::<2, 1>::new_permuted(
        Arc::clone(&topology),
        [7, 5],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2, 3]).unwrap();
    let signs = [1, -1];
    let offsets = [2, -3];
    let mut plan = SpatialRemapPlan::<i64, 2, 1>::prepare(
        Arc::clone(&source),
        Arc::clone(&destination),
        extra.clone(),
        signs,
        offsets,
        0,
    )
    .unwrap();
    let mut source_data = Vec::with_capacity(source.local_len() * extra.element_count());
    for extra_index in 0..extra.element_count() {
        for memory_index in 0..source.local_len() {
            let local = memory_offset_to_logical(&source, memory_index);
            let global = [
                source.local_ranges()[0].start + local[0],
                source.local_ranges()[1].start + local[1],
            ];
            let global_linear = global[0] * source.global_shape()[1] + global[1];
            source_data.push(
                i64::try_from(extra_index * source.global_len() + global_linear + 1).unwrap(),
            );
        }
    }
    let mut destination_data = vec![91i64; destination.local_len() * extra.element_count()];
    let wrong_destination = Pencil::<2, 1>::new(Arc::clone(&topology), [7, 5], [0]).unwrap();
    let verify_oracle = |actual: &[i64]| {
        for extra_index in 0..extra.element_count() {
            for memory_index in 0..destination.local_len() {
                let local = memory_offset_to_logical(&destination, memory_index);
                let destination_global = [
                    destination.local_ranges()[0].start + local[0],
                    destination.local_ranges()[1].start + local[1],
                ];
                let source_global =
                    affine_coordinate(destination_global, *source.global_shape(), &signs, &offsets)
                        .unwrap();
                let source_linear = source_global[0] * source.global_shape()[1] + source_global[1];
                let expected =
                    i64::try_from(extra_index * source.global_len() + source_linear + 1).unwrap();
                assert_eq!(
                    actual[extra_index * destination.local_len() + memory_index],
                    expected,
                );
            }
        }
    };

    assert!(source_data.iter().all(|value| *value != 0));
    let source_view = PencilArrayView::from_slice(&source, &extra, &source_data).unwrap();
    let destination_view =
        PencilArrayViewMut::from_slice_mut(&destination, &extra, &mut destination_data).unwrap();
    plan.apply_views(source_view, destination_view).unwrap();
    verify_oracle(&destination_data);
    assert!(plan.send_buffer.iter().any(|value| *value != 0));
    assert!(plan.receive_buffer.iter().any(|value| *value != 0));

    let snapshot = |p: &SpatialRemapPlan<i64, 2, 1>| {
        (
            (
                p.send_buffer.clone(),
                p.receive_buffer.clone(),
                p.descriptor.clone(),
                p.request_send_counts.clone(),
                p.request_send_displacements.clone(),
                p.request_receive_counts.clone(),
                p.request_receive_displacements.clone(),
            ),
            (
                p.destination_offsets.clone(),
                p.source_offsets.clone(),
                p.payload.clone(),
                p.extra_shape.clone(),
                p.signs,
                p.offsets,
                p.datatype.as_raw(),
            ),
        )
    };
    let plan_before = snapshot(&plan);
    let source_before = source_data.clone();
    let destination_before = destination_data.clone();

    let source_view = PencilArrayView::from_slice(&source, &extra, &source_data).unwrap();
    let dst_pencil = if topology.rank() == 0 {
        &wrong_destination
    } else {
        &destination
    };
    let destination_view =
        PencilArrayViewMut::from_slice_mut(dst_pencil, &extra, &mut destination_data).unwrap();
    let error = plan.apply_views(source_view, destination_view).unwrap_err();
    if topology.rank() == 0 {
        assert!(matches!(error, SpatialRemapError::LayoutMismatch));
    } else {
        assert!(matches!(
            error,
            SpatialRemapError::CollectivePreconditionFailed
        ));
    }
    assert_eq!(snapshot(&plan), plan_before);
    assert!(Arc::ptr_eq(&plan.source, &source));
    assert!(Arc::ptr_eq(&plan.destination, &destination));
    assert_eq!(source_data, source_before);
    assert_eq!(destination_data, destination_before);

    let source_view = PencilArrayView::from_slice(&source, &extra, &source_data).unwrap();
    let destination_view =
        PencilArrayViewMut::from_slice_mut(&destination, &extra, &mut destination_data).unwrap();
    plan.apply_views(source_view, destination_view).unwrap();
    verify_oracle(&destination_data);
}

fn remapped(
    global: [usize; 3],
    shape: [usize; 3],
    signs: [i8; 3],
    offsets: [i128; 3],
) -> [usize; 3] {
    std::array::from_fn(|axis| {
        let extent = i128::try_from(shape[axis]).unwrap();
        let signed = i128::from(signs[axis]) * i128::try_from(global[axis]).unwrap();
        usize::try_from((signed + offsets[axis].rem_euclid(extent)).rem_euclid(extent)).unwrap()
    })
}

fn box_offset(
    ranges: &[std::ops::Range<usize>; 3],
    permutation: [usize; 3],
    global: [usize; 3],
) -> usize {
    let (mut offset, mut stride) = (0, 1);
    for axis in permutation {
        offset += (global[axis] - ranges[axis].start) * stride;
        stride *= ranges[axis].len();
    }
    offset
}

#[test]
#[ignore = "MPI contract test; run under mpiexec with --ignored"]
fn mpi_prepare_records_descriptor_routes_and_payload() {
    use std::{
        any::type_name,
        mem::{align_of, size_of},
        sync::Arc,
    };

    use mpi::{datatype::Equivalence, traits::*};

    use crate::{
        AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArrayView, PencilArrayViewMut,
    };

    let universe = mpi::initialize().expect("MPI must not already be initialized");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let grid = match size {
        4 => [2, 2],
        6 => [2, 3],
        n => [1, n],
    };
    let topology = MpiTopology::<2>::new(&world, grid).unwrap();
    let shape = [5, 7, 4];
    let source = Pencil::<3, 2>::new_permuted(
        Arc::clone(&topology),
        shape,
        [0, 1],
        AxisPermutation::new([2, 0, 1]).unwrap(),
    )
    .unwrap();
    let destination = Pencil::<3, 2>::new_permuted(
        Arc::clone(&topology),
        shape,
        [1, 2],
        AxisPermutation::new([1, 2, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2, 3]).unwrap();
    let extra_count = extra.element_count();
    let signs = [1, -1, 1];
    let offsets = [-3, i128::MAX, -(1 << 70)];
    let mut plan = SpatialRemapPlan::<i64, 3, 2>::prepare(
        Arc::clone(&source),
        Arc::clone(&destination),
        extra.clone(),
        signs,
        offsets,
        0,
    )
    .unwrap();

    let mut descriptor = vec![2, 0x434d_0001, 0x3601, 3, 2, size as u64];
    descriptor.extend(grid.map(|v| v as u64));
    for p in [&source, &destination] {
        descriptor.extend(p.global_shape().map(|v| v as u64));
        descriptor.extend(p.decomposition().map(|a| a.index() as u64));
        descriptor.extend(p.permutation().axes().map(|a| a.index() as u64));
    }
    descriptor.extend([2, 2, 3]);
    descriptor.extend(signs.map(|s| u64::from(s as u8)));
    for offset in offsets {
        let bits = offset as u128;
        descriptor.extend([bits as u64, (bits >> 64) as u64]);
    }
    descriptor.extend([size_of::<i64>() as u64, align_of::<i64>() as u64]);
    for name in [type_name::<i64>(), type_name::<<i64 as Equivalence>::Out>()] {
        descriptor.push(name.len() as u64);
        descriptor.extend(name.bytes().map(u64::from));
    }
    assert_eq!(plan.descriptor, descriptor);

    let coords: Vec<[usize; 2]> = (0..grid[0])
        .flat_map(|a| (0..grid[1]).map(move |b| [a, b]))
        .collect();
    let rank_coords = |rank: usize| {
        *coords
            .iter()
            .find(|&&c| topology.rank_at(c).unwrap() == rank as i32)
            .unwrap()
    };
    let owner = |global: [usize; 3]| {
        let c = *coords
            .iter()
            .find(|&&c| {
                let ranges = source.ranges_at(c).unwrap();
                (0..3).all(|a| ranges[a].contains(&global[a]))
            })
            .unwrap();
        usize::try_from(topology.rank_at(c).unwrap()).unwrap()
    };
    // Owner-sorted (owner, destination slot, source coordinate) routes of one destination rank.
    let routes_of = |rank: usize| {
        let ranges = destination.ranges_at(rank_coords(rank)).unwrap();
        let memory_shape = destination
            .permutation()
            .permute(std::array::from_fn(|a| ranges[a].len()));
        let len = memory_shape.iter().product::<usize>();
        let mut routes: Vec<(usize, usize, [usize; 3])> = (0..len)
            .map(|slot| {
                let mut rest = slot;
                let mut global = [0; 3];
                for (position, axis) in destination.permutation().axes().iter().enumerate() {
                    global[axis.index()] =
                        ranges[axis.index()].start + rest % memory_shape[position];
                    rest /= memory_shape[position];
                }
                let source_global = remapped(global, shape, signs, offsets);
                (owner(source_global), slot, source_global)
            })
            .collect();
        routes.sort();
        routes
    };

    let me = usize::try_from(world.rank()).unwrap();
    let mine = routes_of(me);
    let mut counts = vec![0; size];
    for &(o, _, _) in &mine {
        counts[o] += 1;
    }
    let displacements: Vec<Count> = counts
        .iter()
        .scan(0, |next, &c| {
            let d = *next;
            *next += c;
            Some(d)
        })
        .collect();
    assert_eq!(plan.request_send_counts, counts);
    assert_eq!(plan.request_send_displacements, displacements);
    assert_eq!(
        plan.destination_offsets,
        mine.iter().map(|r| r.1).collect::<Vec<_>>()
    );

    let source_permutation = source.permutation().axes().map(|a| a.index());
    let incoming: Vec<[usize; 3]> = (0..size)
        .flat_map(|rank| {
            routes_of(rank)
                .into_iter()
                .filter(|r| r.0 == me)
                .map(|r| r.2)
        })
        .collect();
    assert_eq!(
        plan.source_offsets,
        incoming
            .iter()
            .map(|&g| box_offset(source.local_ranges(), source_permutation, g))
            .collect::<Vec<_>>()
    );

    let global_index = |g: [usize; 3]| g[0] + shape[0] * (g[1] + shape[1] * g[2]);
    let value = |e: usize, g: [usize; 3]| i64::try_from(e * 1000 + global_index(g)).unwrap() + 1;
    let mut source_data = vec![0i64; source.local_len() * extra_count];
    for g in &incoming {
        for e in 0..extra_count {
            source_data[e * source.local_len()
                + box_offset(source.local_ranges(), source_permutation, *g)] = value(e, *g);
        }
    }
    let mut destination_data = vec![0i64; destination.local_len() * extra_count];
    let source_view = PencilArrayView::from_slice(&source, &extra, &source_data).unwrap();
    let destination_view =
        PencilArrayViewMut::from_slice_mut(&destination, &extra, &mut destination_data).unwrap();
    plan.apply_views(source_view, destination_view).unwrap();

    let mut packed = Vec::new();
    for rank in 0..size {
        let requests: Vec<[usize; 3]> = routes_of(rank)
            .into_iter()
            .filter(|r| r.0 == me)
            .map(|r| r.2)
            .collect();
        for e in 0..extra_count {
            packed.extend(requests.iter().map(|&g| value(e, g)));
        }
    }
    assert_eq!(&plan.send_buffer[..packed.len()], &packed[..]);
    for &(_, slot, g) in &mine {
        for e in 0..extra_count {
            assert_eq!(
                destination_data[e * destination.local_len() + slot],
                value(e, g)
            );
        }
    }
}
