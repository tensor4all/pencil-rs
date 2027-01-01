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

#[test]
fn word_chunk_and_equality_kernels_handle_boundaries() {
    use crate::preflight_kernel::{word_chunk_bounds, word_chunk_count, words_equal};

    assert_eq!(word_chunk_count(0, 64), 0);
    assert_eq!(word_chunk_count(10, 0), 0);
    assert_eq!(word_chunk_count(1, 64), 1);
    assert_eq!(word_chunk_count(64, 64), 1);
    assert_eq!(word_chunk_count(65, 64), 2);
    assert_eq!(word_chunk_count(128, 64), 2);
    assert_eq!(word_chunk_count(129, 64), 3);

    assert_eq!(word_chunk_bounds(64, 64, 0), (0, 64));
    assert_eq!(word_chunk_bounds(65, 64, 0), (0, 64));
    assert_eq!(word_chunk_bounds(65, 64, 1), (64, 65));
    assert_eq!(word_chunk_bounds(128, 64, 1), (64, 128));

    assert!(words_equal(&[], &[]));
    assert!(words_equal(&[1, 2, 3], &[1, 2, 3]));
    assert!(!words_equal(&[1, 2, 3], &[1, 9, 3]));
    assert!(!words_equal(&[1, 2], &[1, 2, 3]));
}

#[test]
#[ignore = "MPI contract test; run under mpiexec with --ignored"]
fn mpi_wire_calls_match_spatial_remap_plan() {
    use std::sync::Arc;

    use mpi::{datatype::Equivalence, raw::AsRaw, topology::Communicator};
    use num_complex::Complex;

    use crate::{
        CollectiveError, ExtraShape, MpiTopology, Pencil, PencilArray, PencilArrayView,
        PencilArrayViewMut, gather, global_sum,
        preflight::{
            ProtocolWireCall, WORD_CHUNK, agree_words, set_fail_next_collective_reserve,
            set_fail_remap_reserve_stage, take_header_keys, take_protocol_wire_trace,
        },
    };

    #[derive(Copy, Clone)]
    struct ZeroSizedTest;

    // SAFETY: test-only ZST Equivalence for verifying uniform ZST rejection right after descriptor agreement.
    unsafe impl Equivalence for ZeroSizedTest {
        type Out = <u8 as Equivalence>::Out;

        fn equivalent_datatype() -> Self::Out {
            <u8 as Equivalence>::equivalent_datatype()
        }
    }

    let source_text = include_str!("../spatial_remap.rs");
    assert_eq!(
        source_text.matches(concat!("all_to_all", "_into(")).count(),
        1
    );
    assert_eq!(
        source_text
            .matches(concat!("all_to_all_varcount", "_into("))
            .count(),
        2
    );

    let universe = mpi::initialize().expect("MPI must not already be initialized");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let rank0 = world.rank() == 0;
    let grid = match size {
        4 => [2, 2],
        6 => [2, 3],
        n => [1, n],
    };
    let topology = MpiTopology::<2>::new(&world, grid).unwrap();
    let comm = topology.communicator();
    let cart = comm.as_raw();

    let topology1 = MpiTopology::<1>::new(&world, [size]).unwrap();
    let cart1 = topology1.communicator().as_raw();
    let source1 = Pencil::<1, 1>::new(Arc::clone(&topology1), [8], [0]).unwrap();
    let dest1 = Pencil::<1, 1>::new(Arc::clone(&topology1), [8], [0]).unwrap();

    let source = Pencil::<3, 2>::new(Arc::clone(&topology), [4, 5, 6], [0, 1]).unwrap();
    let destination = Pencil::<3, 2>::new(Arc::clone(&topology), [4, 5, 6], [1, 2]).unwrap();
    let alt_shape = Pencil::<3, 2>::new(Arc::clone(&topology), [4, 5, 7], [1, 2]).unwrap();

    let header = |c| ("Allreduce", "MAX", "u64", Some(10usize), c);
    let gate = |c| ("Allreduce", "MIN", "i32", Some(1usize), c);
    let compare_words = |dtype: &'static str, count: usize, c| {
        [
            ("Allreduce", "MIN", dtype, Some(count), c),
            ("Allreduce", "MAX", dtype, Some(count), c),
        ]
    };
    let chunked = |chunk: usize, dtype: &'static str, len: usize, c| -> Vec<ProtocolWireCall> {
        if chunk == 0 || len == 0 {
            return Vec::new();
        }
        let full = (len - 1) / chunk;
        let mut out = Vec::new();
        for _ in 0..full {
            out.extend(compare_words(dtype, chunk, c));
        }
        out.extend(compare_words(dtype, len - full * chunk, c));
        out
    };
    let expected_prepare = |n: usize, m: usize, desc_len: usize, c| -> Vec<ProtocolWireCall> {
        let mut out = vec![header(c)];
        out.extend(chunked(WORD_CHUNK, "u64", n, c));
        out.extend([gate(c), gate(c), gate(c), gate(c)]);
        if m > 0 {
            out.extend(compare_words("u64", m, c));
        }
        out.extend(compare_words("u64", 1, c));
        out.push(gate(c));
        if n > 0 {
            out.extend(compare_words("u64", n, c));
        }
        out.extend([gate(c), gate(c)]);
        out.extend(compare_words("u64", 1, c));
        out.push(gate(c));
        out.extend(chunked(WORD_CHUNK, "u64", desc_len, c));
        out.extend([
            gate(c),
            gate(c),
            ("Alltoall", "-", "Count", Some(1usize), c),
            gate(c),
            gate(c),
            ("Alltoallv", "-", "u64", None, c),
            gate(c),
            gate(c),
            gate(c),
            gate(c),
        ]);
        out
    };
    let expected_apply = |desc_len: usize, c| -> Vec<ProtocolWireCall> {
        let mut out = vec![header(c)];
        out.extend(chunked(WORD_CHUNK, "u64", desc_len, c));
        out.push(gate(c));
        out.push(("Alltoallv", "-", "T", None, c));
        out
    };

    // 1. Short descriptor (< 64 words, N=1 M=1) + exact Plan.trace on prepare and apply_views.
    take_protocol_wire_trace();
    take_header_keys();
    let mut short_plan = SpatialRemapPlan::<i64, 1, 1>::prepare(
        Arc::clone(&source1),
        Arc::clone(&dest1),
        ExtraShape::scalar(),
        [1],
        [0],
        0,
    )
    .unwrap();
    let short_len = short_plan.descriptor.len();
    assert!(short_len < WORD_CHUNK);
    assert_eq!(take_header_keys(), [(2, 0x3601, cart1)]);
    assert_eq!(
        take_protocol_wire_trace(),
        expected_prepare(1, 1, short_len, cart1)
    );

    let src1_data = vec![1i64; source1.local_len()];
    let mut dst1_data = vec![0i64; dest1.local_len()];
    take_protocol_wire_trace();
    take_header_keys();
    short_plan
        .apply_views(
            PencilArrayView::from_slice(&source1, &ExtraShape::scalar(), &src1_data).unwrap(),
            PencilArrayViewMut::from_slice_mut(&dest1, &ExtraShape::scalar(), &mut dst1_data)
                .unwrap(),
        )
        .unwrap();
    assert_eq!(take_header_keys(), [(2, 0x3602, cart1)]);
    assert_eq!(take_protocol_wire_trace(), expected_apply(short_len, cart1));

    // 2. Exact 64-word descriptor (1 full chunk, N=1 M=1).
    let exact_extra = ExtraShape::new(vec![1usize; WORD_CHUNK - short_len]).unwrap();
    take_protocol_wire_trace();
    take_header_keys();
    let exact_plan = SpatialRemapPlan::<i64, 1, 1>::prepare(
        Arc::clone(&source1),
        Arc::clone(&dest1),
        exact_extra,
        [1],
        [0],
        0,
    )
    .unwrap();
    assert_eq!(exact_plan.descriptor.len(), WORD_CHUNK);
    assert_eq!(take_header_keys(), [(2, 0x3601, cart1)]);
    assert_eq!(
        take_protocol_wire_trace(),
        expected_prepare(1, 1, WORD_CHUNK, cart1)
    );

    // 3. Multi-chunk descriptor (> 64 words, N=3 M=2; offsets lie in chunk 1, extra[0] in chunk 0).
    let src_data = vec![1i64; source.local_len()];
    let mut dst_data = vec![0i64; destination.local_len()];
    let multi_extra = ExtraShape::new(vec![1usize; 40]).unwrap();
    take_protocol_wire_trace();
    take_header_keys();
    let mut multi_plan = SpatialRemapPlan::<i64, 3, 2>::prepare(
        Arc::clone(&source),
        Arc::clone(&destination),
        multi_extra.clone(),
        [1, 1, 1],
        [0, 0, 0],
        0,
    )
    .unwrap();
    let multi_len = multi_plan.descriptor.len();
    assert!(multi_len > WORD_CHUNK);
    assert_eq!(take_header_keys(), [(2, 0x3601, cart)]);
    assert_eq!(
        take_protocol_wire_trace(),
        expected_prepare(3, 2, multi_len, cart)
    );

    take_protocol_wire_trace();
    take_header_keys();
    multi_plan
        .apply_views(
            PencilArrayView::from_slice(&source, &multi_extra, &src_data).unwrap(),
            PencilArrayViewMut::from_slice_mut(&destination, &multi_extra, &mut dst_data).unwrap(),
        )
        .unwrap();
    assert_eq!(take_header_keys(), [(2, 0x3602, cart)]);
    assert_eq!(take_protocol_wire_trace(), expected_apply(multi_len, cart));

    // 4. Local invalid sign (all ranks): fails at the `signs` gate after `signWords`.
    take_protocol_wire_trace();
    let bad_sign = SpatialRemapPlan::<i64, 3, 2>::prepare(
        Arc::clone(&source),
        Arc::clone(&destination),
        ExtraShape::scalar(),
        [0, 1, 1],
        [0, 0, 0],
        0,
    );
    assert!(matches!(
        bad_sign,
        Err(SpatialRemapError::InvalidAffineSign { axis: 0, sign: 0 })
    ));
    let mut expected_signs_fail = vec![header(cart)];
    expected_signs_fail.extend(chunked(WORD_CHUNK, "u64", 3, cart));
    expected_signs_fail.push(gate(cart));
    assert_eq!(take_protocol_wire_trace(), expected_signs_fail);

    // 4b. Asymmetric descriptor allocation gate failure (kills buildDescriptor error-mapping mutants).
    take_protocol_wire_trace();
    if rank0 {
        set_fail_remap_reserve_stage(Some("collective descriptor"));
    }
    let desc_alloc_err = SpatialRemapPlan::<i64, 3, 2>::prepare(
        Arc::clone(&source),
        Arc::clone(&destination),
        multi_extra.clone(),
        [1, 1, 1],
        [0, 0, 0],
        0,
    );
    set_fail_remap_reserve_stage(None);
    if rank0 {
        assert!(matches!(
            desc_alloc_err,
            Err(SpatialRemapError::Allocation {
                stage: "collective descriptor",
                elements,
            }) if elements == multi_len
        ));
    } else {
        assert!(matches!(
            desc_alloc_err,
            Err(SpatialRemapError::CollectivePreconditionFailed)
        ));
    }
    let desc_chunk_calls = chunked(WORD_CHUNK, "u64", multi_len, cart).len();
    let expected_build_gate_len =
        expected_prepare(3, 2, multi_len, cart).len() - 10 - desc_chunk_calls;
    assert_eq!(
        take_protocol_wire_trace(),
        expected_prepare(3, 2, multi_len, cart)[..expected_build_gate_len]
    );

    // 4c. Uniform ZST prepare: agrees every descriptor chunk, then rejects locally with UnsupportedDatatype.
    let zst_desc_len = super::descriptor_length::<ZeroSizedTest, 3, 2>(&multi_extra).unwrap();
    assert!(zst_desc_len > WORD_CHUNK);
    take_protocol_wire_trace();
    let zst_err = SpatialRemapPlan::<ZeroSizedTest, 3, 2>::prepare(
        Arc::clone(&source),
        Arc::clone(&destination),
        multi_extra.clone(),
        [1, 1, 1],
        [0, 0, 0],
        ZeroSizedTest,
    );
    assert!(matches!(
        zst_err,
        Err(SpatialRemapError::UnsupportedDatatype)
    ));
    let expected_zst_len = expected_prepare(3, 2, zst_desc_len, cart).len() - 10;
    assert_eq!(
        take_protocol_wire_trace(),
        expected_prepare(3, 2, zst_desc_len, cart)[..expected_zst_len]
    );

    if size > 1 {
        // 5a. Chunk-0 descriptor mismatch on > 64 words: does not short-circuit; runs all chunks.
        let mut extra_chunk0_diff = vec![1usize; 40];
        if rank0 {
            extra_chunk0_diff[0] = 2;
        }
        take_protocol_wire_trace();
        let chunk0_err = SpatialRemapPlan::<i64, 3, 2>::prepare(
            Arc::clone(&source),
            Arc::clone(&destination),
            ExtraShape::new(extra_chunk0_diff).unwrap(),
            [1, 1, 1],
            [0, 0, 0],
            0,
        );
        assert!(matches!(
            chunk0_err,
            Err(SpatialRemapError::CollectiveDescriptorMismatch)
        ));
        let trace_c0 = take_protocol_wire_trace();
        let expected_desc_prefix_len = expected_prepare(3, 2, multi_len, cart).len() - 10; // stops right after descriptor chunks
        assert_eq!(
            trace_c0,
            expected_prepare(3, 2, multi_len, cart)[..expected_desc_prefix_len]
        );

        // 5c. Chunk-1 (tail) descriptor mismatch on > 64 words: offset differs in chunk 1.
        take_protocol_wire_trace();
        let tail_offsets = if rank0 { [0, 0, 1] } else { [0, 0, 0] };
        let chunk1_err = SpatialRemapPlan::<i64, 3, 2>::prepare(
            Arc::clone(&source),
            Arc::clone(&destination),
            multi_extra.clone(),
            [1, 1, 1],
            tail_offsets,
            0,
        );
        assert!(matches!(
            chunk1_err,
            Err(SpatialRemapError::CollectiveDescriptorMismatch)
        ));
        assert_eq!(
            take_protocol_wire_trace(),
            expected_prepare(3, 2, multi_len, cart)[..expected_desc_prefix_len]
        );

        // 5d. Cross-API header mismatch: rank 0 calls prepare while peers call apply_views.
        take_protocol_wire_trace();
        let mixed_err = if rank0 {
            SpatialRemapPlan::<i64, 3, 2>::prepare(
                Arc::clone(&source),
                Arc::clone(&destination),
                ExtraShape::scalar(),
                [1, 1, 1],
                [0, 0, 0],
                0,
            )
            .map(|_| ())
        } else {
            multi_plan.apply_views(
                PencilArrayView::from_slice(&source, &multi_extra, &src_data).unwrap(),
                PencilArrayViewMut::from_slice_mut(&destination, &multi_extra, &mut dst_data)
                    .unwrap(),
            )
        };
        assert!(matches!(
            mixed_err,
            Err(SpatialRemapError::CollectiveDescriptorMismatch)
        ));
        assert_eq!(take_protocol_wire_trace(), [header(cart)]);

        // 5d2. Same-API apply_views header mismatch: two valid plans with differing descriptor lengths.
        let mut scalar_plan = SpatialRemapPlan::<i64, 3, 2>::prepare(
            Arc::clone(&source),
            Arc::clone(&destination),
            ExtraShape::scalar(),
            [1, 1, 1],
            [0, 0, 0],
            0,
        )
        .unwrap();
        assert_ne!(scalar_plan.descriptor.len(), multi_plan.descriptor.len());
        take_protocol_wire_trace();
        let same_api_hdr_err = if rank0 {
            scalar_plan.apply_views(
                PencilArrayView::from_slice(&source, &ExtraShape::scalar(), &src_data).unwrap(),
                PencilArrayViewMut::from_slice_mut(
                    &destination,
                    &ExtraShape::scalar(),
                    &mut dst_data,
                )
                .unwrap(),
            )
        } else {
            multi_plan.apply_views(
                PencilArrayView::from_slice(&source, &multi_extra, &src_data).unwrap(),
                PencilArrayViewMut::from_slice_mut(&destination, &multi_extra, &mut dst_data)
                    .unwrap(),
            )
        };
        assert!(matches!(
            same_api_hdr_err,
            Err(SpatialRemapError::CollectiveDescriptorMismatch)
        ));
        assert_eq!(take_protocol_wire_trace(), [header(cart)]);

        // 5e. apply_views view gate failure: rank 0 passes wrong extra shape.
        take_protocol_wire_trace();
        let wrong_extra = ExtraShape::new([1]).unwrap();
        let view_err = if rank0 {
            multi_plan.apply_views(
                PencilArrayView::from_slice(&source, &wrong_extra, &src_data).unwrap(),
                PencilArrayViewMut::from_slice_mut(&destination, &wrong_extra, &mut dst_data)
                    .unwrap(),
            )
        } else {
            multi_plan.apply_views(
                PencilArrayView::from_slice(&source, &multi_extra, &src_data).unwrap(),
                PencilArrayViewMut::from_slice_mut(&destination, &multi_extra, &mut dst_data)
                    .unwrap(),
            )
        };
        if rank0 {
            assert!(matches!(
                view_err,
                Err(SpatialRemapError::DifferentExtraShape)
            ));
        } else {
            assert!(matches!(
                view_err,
                Err(SpatialRemapError::CollectivePreconditionFailed)
            ));
        }
        let mut expected_views_fail = vec![header(cart)];
        expected_views_fail.extend(chunked(WORD_CHUNK, "u64", multi_len, cart));
        expected_views_fail.push(gate(cart));
        assert_eq!(take_protocol_wire_trace(), expected_views_fail);
    }

    // 6. Plan.key, Plan.layout, and complete Plan.sumTrace via global_sum across int ok (i64/i32),
    // int localSum overflow, int partials reservation failure, f64 ok, Complex<f64> ok, and gather.
    let layout_prefix = |halves: usize, c| -> Vec<ProtocolWireCall> {
        let mut out = vec![header(c), gate(c)];
        out.extend(compare_words("u32", halves, c));
        out.push(gate(c));
        out
    };
    let ints = PencilArray::from_elem(Arc::clone(&source), ExtraShape::scalar(), 1_i64).unwrap();
    take_protocol_wire_trace();
    take_header_keys();
    assert_eq!(global_sum(&ints.view()), Ok(120));
    assert_eq!(take_header_keys(), [(4, 0x4152_0001, cart)]);
    let mut expected_int_ok = layout_prefix(64, cart);
    expected_int_ok.extend([
        gate(cart),
        gate(cart),
        ("Allgather", "-", "i64", Some(1usize), cart),
    ]);
    assert_eq!(take_protocol_wire_trace(), expected_int_ok);

    let ints32 = PencilArray::from_elem(Arc::clone(&source), ExtraShape::scalar(), 1_i32).unwrap();
    take_protocol_wire_trace();
    take_header_keys();
    assert_eq!(global_sum(&ints32.view()), Ok(120));
    assert_eq!(take_header_keys(), [(4, 0x4152_0001, cart)]);
    let mut expected_i32_ok = layout_prefix(64, cart);
    expected_i32_ok.extend([
        gate(cart),
        gate(cart),
        ("Allgather", "-", "i32", Some(1usize), cart),
    ]);
    assert_eq!(take_protocol_wire_trace(), expected_i32_ok);

    let mut overflow_ints =
        PencilArray::from_elem(Arc::clone(&source), ExtraShape::scalar(), 0_i64).unwrap();
    if rank0 && overflow_ints.as_slice().len() >= 2 {
        overflow_ints.as_mut_slice()[0] = i64::MAX;
        overflow_ints.as_mut_slice()[1] = 1;
    }
    take_protocol_wire_trace();
    take_header_keys();
    assert_eq!(
        global_sum(&overflow_ints.view()),
        Err(CollectiveError::IntegerOverflow)
    );
    assert_eq!(take_header_keys(), [(4, 0x4152_0001, cart)]);
    let mut expected_int_overflow = layout_prefix(64, cart);
    expected_int_overflow.extend([gate(cart), ("Allreduce", "MAX", "i32", Some(1usize), cart)]);
    assert_eq!(take_protocol_wire_trace(), expected_int_overflow);

    // Integer partials reservation failure: stops at gate("partials") without issuing Allgather.
    take_protocol_wire_trace();
    take_header_keys();
    if rank0 {
        set_fail_next_collective_reserve(true);
    }
    let partials_alloc_err = global_sum(&ints.view());
    set_fail_next_collective_reserve(false);
    if rank0 {
        assert_eq!(
            partials_alloc_err,
            Err(CollectiveError::AllocationFailed { elements: size })
        );
    } else {
        assert_eq!(
            partials_alloc_err,
            Err(CollectiveError::CollectivePreconditionFailed)
        );
    }
    assert_eq!(take_header_keys(), [(4, 0x4152_0001, cart)]);
    let mut expected_partials_fail = layout_prefix(64, cart);
    expected_partials_fail.extend([gate(cart), gate(cart)]);
    assert_eq!(take_protocol_wire_trace(), expected_partials_fail);

    let floats =
        PencilArray::from_elem(Arc::clone(&source), ExtraShape::scalar(), 1.0_f64).unwrap();
    take_protocol_wire_trace();
    take_header_keys();
    assert_eq!(global_sum(&floats.view()), Ok(120.0));
    assert_eq!(take_header_keys(), [(4, 0x4152_0001, cart)]);
    let mut expected_float_ok = layout_prefix(64, cart);
    expected_float_ok.extend([
        gate(cart),
        ("Allreduce", "SUM", "f64", Some(1usize), cart),
        ("Allreduce", "MAX", "u32", Some(6usize), cart),
    ]);
    assert_eq!(take_protocol_wire_trace(), expected_float_ok);

    let complexes = PencilArray::from_elem(
        Arc::clone(&source),
        ExtraShape::scalar(),
        Complex::new(1.0_f64, 2.0_f64),
    )
    .unwrap();
    take_protocol_wire_trace();
    take_header_keys();
    assert_eq!(
        global_sum(&complexes.view()),
        Ok(Complex::new(120.0_f64, 240.0_f64))
    );
    assert_eq!(take_header_keys(), [(4, 0x4152_0001, cart)]);
    let complex_halves = 64 + 4 * (std::any::type_name::<Complex<f64>>().len() - "f64".len());
    let mut expected_complex_ok = layout_prefix(complex_halves, cart);
    expected_complex_ok.extend([
        gate(cart),
        (
            "Allreduce",
            "SUM",
            std::any::type_name::<Complex<f64>>(),
            Some(1usize),
            cart,
        ),
        ("Allreduce", "MAX", "u32", Some(6usize), cart),
    ]);
    assert_eq!(take_protocol_wire_trace(), expected_complex_ok);

    take_protocol_wire_trace();
    take_header_keys();
    let gathered = gather(&ints.view(), 0).unwrap();
    assert_eq!(gathered.is_some(), rank0);
    assert_eq!(take_header_keys(), [(4, 0x4152_000b, cart)]);

    // 7. Direct agree_words boundaries (0, 64, 65 words) for Plan.chunked / Plan.compareWords.
    take_protocol_wire_trace();
    assert!(agree_words::<_, WORD_CHUNK>(comm, &[]));
    assert!(take_protocol_wire_trace().is_empty());
    assert!(agree_words::<_, WORD_CHUNK>(comm, &[7u64; 64]));
    assert_eq!(
        take_protocol_wire_trace(),
        chunked(WORD_CHUNK, "u64", 64, cart)
    );
    assert!(agree_words::<_, WORD_CHUNK>(comm, &[7u64; 65]));
    assert_eq!(
        take_protocol_wire_trace(),
        chunked(WORD_CHUNK, "u64", 65, cart)
    );

    // 8. Asymmetric shape gate failure on rank 0 -> DifferentShape / CollectivePreconditionFailed.
    if size > 1 {
        take_protocol_wire_trace();
        let dest_for_rank = if rank0 {
            Arc::clone(&alt_shape)
        } else {
            Arc::clone(&destination)
        };
        let shape_err = SpatialRemapPlan::<i64, 3, 2>::prepare(
            Arc::clone(&source),
            dest_for_rank,
            ExtraShape::scalar(),
            [1, 1, 1],
            [0, 0, 0],
            0,
        );
        if rank0 {
            assert!(matches!(shape_err, Err(SpatialRemapError::DifferentShape)));
        } else {
            assert!(matches!(
                shape_err,
                Err(SpatialRemapError::CollectivePreconditionFailed)
            ));
        }
        let mut expected_shape_fail = vec![header(cart)];
        expected_shape_fail.extend(chunked(WORD_CHUNK, "u64", 3, cart));
        expected_shape_fail.extend([gate(cart), gate(cart), gate(cart)]);
        assert_eq!(take_protocol_wire_trace(), expected_shape_fail);
    }
}
