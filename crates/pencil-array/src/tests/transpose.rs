use super::*;

fn column_major_offset<const N: usize>(shape: &[usize; N], indices: &[usize; N]) -> Option<usize> {
    let mut offset = 0usize;
    let mut stride = 1usize;
    for axis in 0..N {
        if indices[axis] >= shape[axis] {
            return None;
        }
        offset = offset.checked_add(indices[axis].checked_mul(stride)?)?;
        if axis + 1 < N {
            stride = stride.checked_mul(shape[axis])?;
        }
    }
    Some(offset)
}

fn column_major_region_index<const N: usize>(
    region: &[Range<usize>; N],
    mut linear: usize,
) -> [usize; N] {
    let mut index = [0; N];
    for axis in 0..N {
        let extent = region[axis].end - region[axis].start;
        assert_ne!(extent, 0, "reference index requires a nonempty region");
        index[axis] = region[axis].start + linear % extent;
        linear /= extent;
    }
    index
}

/// Local pencil metadata that the offset validator needs.
struct RegionMetadata<const N: usize> {
    local_ranges: [Range<usize>; N],
    local_shape_memory: [usize; N],
    permutation: AxisPermutation<N>,
    local_len: usize,
}

/// Element-by-element copy of the pre-metadata validator. It stays test-only
/// so production preflight never scans spatial_len * extra_count elements.
fn validate_region_offsets_reference<const N: usize>(
    local_ranges: &[Range<usize>; N],
    local_shape_memory: &[usize; N],
    permutation: &AxisPermutation<N>,
    local_len: usize,
    storage_len: usize,
    region: &[Range<usize>; N],
    extra_count: usize,
) -> Result<(), TransposeError> {
    if extra_count == 0 {
        return Ok(());
    }
    let spatial_len = region_spatial_len(region)?;
    if spatial_len == 0 {
        return Ok(());
    }

    for extra_linear in 0..extra_count {
        let extra_offset = extra_linear
            .checked_mul(local_len)
            .ok_or(TransposeError::PreparationFailed)?;
        for linear in 0..spatial_len {
            let global = column_major_region_index(region, linear);
            let mut local = [0usize; N];
            for axis in 0..N {
                let range = &local_ranges[axis];
                if global[axis] < range.start || global[axis] >= range.end {
                    return Err(TransposeError::PreparationFailed);
                }
                local[axis] = global[axis] - range.start;
            }
            let memory = permutation.permute(local);
            let spatial_offset = column_major_offset(local_shape_memory, &memory)
                .ok_or(TransposeError::PreparationFailed)?;
            let offset = extra_offset
                .checked_add(spatial_offset)
                .ok_or(TransposeError::PreparationFailed)?;
            if offset >= storage_len {
                return Err(TransposeError::PreparationFailed);
            }
        }
    }
    Ok(())
}

/// Runs both validators, asserts that they agree, and returns the
/// production result.
fn checked_offsets<const N: usize>(
    metadata: &RegionMetadata<N>,
    region: &[Range<usize>; N],
    extra_count: usize,
    storage_len: usize,
) -> Result<(), TransposeError> {
    let actual = validate_region_offsets(
        &metadata.local_ranges,
        &metadata.local_shape_memory,
        &metadata.permutation,
        metadata.local_len,
        storage_len,
        region,
        extra_count,
    );
    let reference = validate_region_offsets_reference(
        &metadata.local_ranges,
        &metadata.local_shape_memory,
        &metadata.permutation,
        metadata.local_len,
        storage_len,
        region,
        extra_count,
    );
    assert_eq!(
        actual,
        reference,
        "region {region:?}, extra_count {extra_count}, storage_len {storage_len}, permutation {:?}",
        metadata.permutation.axes(),
    );
    actual
}

fn all_permutations<const N: usize>() -> Vec<AxisPermutation<N>> {
    fn fill<const N: usize>(
        position: usize,
        current: &mut [usize; N],
        used: &mut [bool; N],
        out: &mut Vec<[usize; N]>,
    ) {
        if position == N {
            out.push(*current);
            return;
        }
        for axis in 0..N {
            if !used[axis] {
                used[axis] = true;
                current[position] = axis;
                fill(position + 1, current, used, out);
                used[axis] = false;
            }
        }
    }
    let mut axes = Vec::new();
    fill(0, &mut [0usize; N], &mut [false; N], &mut axes);
    axes.into_iter()
        .map(|axes| AxisPermutation::new(axes).expect("valid permutation"))
        .collect()
}

fn region_candidates(local: &Range<usize>) -> [Range<usize>; 7] {
    let (start, end) = (local.start, local.end);
    [
        start..end,
        start + 1..end,
        start..end - 1,
        end + 1..end + 1,
        start - 1..end,
        start..end + 1,
        end..start,
    ]
}

fn check_exhaustive_against_reference<const N: usize>() {
    let local_ranges: [Range<usize>; N] = std::array::from_fn(|axis| {
        let start = 3 + 2 * axis;
        start..start + 2 + axis
    });
    let logical_shape: [usize; N] = std::array::from_fn(|axis| 2 + axis);
    let local_len = logical_shape.iter().product::<usize>();
    let candidates: Vec<[Range<usize>; 7]> = local_ranges.iter().map(region_candidates).collect();

    for permutation in all_permutations::<N>() {
        let metadata = RegionMetadata {
            local_ranges: local_ranges.clone(),
            local_shape_memory: permutation.permute(logical_shape),
            permutation,
            local_len,
        };
        for code in 0..7usize.pow(N as u32) {
            let mut remainder = code;
            let region: [Range<usize>; N] = std::array::from_fn(|axis| {
                let choice = remainder % 7;
                remainder /= 7;
                candidates[axis][choice].clone()
            });
            for extra_count in 0..=3 {
                let max_storage = local_len * extra_count + 1;
                for storage_len in 0..=max_storage {
                    let _ = checked_offsets(&metadata, &region, extra_count, storage_len);
                }
            }
        }
    }
}

#[test]
fn region_offsets_match_elementwise_reference() {
    check_exhaustive_against_reference::<1>();
    check_exhaustive_against_reference::<2>();
    check_exhaustive_against_reference::<3>();
}

#[test]
fn region_offsets_preserve_zero_and_empty_cases() {
    let metadata = RegionMetadata {
        local_ranges: [5..8, 0..4],
        local_shape_memory: [4, 3],
        permutation: AxisPermutation::new([1, 0]).expect("valid permutation"),
        local_len: 12,
    };
    let cases = [
        ([6..8, 1..4], 2, 24, Ok(())),
        ([6..8, 1..4], 2, 23, Err(TransposeError::PreparationFailed)),
        ([4..7, 1..4], 2, 24, Err(TransposeError::PreparationFailed)),
        ([9..9, 0..4], 2, 0, Ok(())),
        ([Range { start: 8, end: 7 }, 0..4], 0, 0, Ok(())),
        (
            [9..9, Range { start: 4, end: 3 }],
            1,
            0,
            Err(TransposeError::PreparationFailed),
        ),
    ];
    for (region, extra_count, storage_len, expected) in cases {
        assert_eq!(
            checked_offsets(&metadata, &region, extra_count, storage_len),
            expected,
            "region {region:?}, extra_count {extra_count}, storage_len {storage_len}",
        );
    }
}

fn identity_metadata<const N: usize>(
    local_ranges: [Range<usize>; N],
    local_shape_memory: [usize; N],
    local_len: usize,
) -> RegionMetadata<N> {
    RegionMetadata {
        local_ranges,
        local_shape_memory,
        permutation: AxisPermutation::identity(),
        local_len,
    }
}

// clippy's single_range_in_vec_init misreads one-axis `[Range; 1]` arrays.
#[allow(clippy::single_range_in_vec_init)]
#[test]
fn region_offsets_check_storage_and_usize_boundaries() {
    let maximum = usize::MAX;
    let half = maximum / 2 + 1;

    let tall = identity_metadata([0..half], [half], half);
    assert_eq!(checked_offsets(&tall, &[0..1], 2, half + 1), Ok(()));
    assert_eq!(
        checked_offsets(&tall, &[0..1], 3, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let huge_local = identity_metadata([0..maximum], [maximum], maximum);
    assert_eq!(
        checked_offsets(&huge_local, &[1..2], 2, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let single = identity_metadata([0..1], [1], 1);
    assert_eq!(checked_offsets(&single, &[0..1], 1, 1), Ok(()));
    assert_eq!(
        checked_offsets(&single, &[0..1], 1, 0),
        Err(TransposeError::PreparationFailed),
    );

    let half = maximum / 2;
    let column_major_multiplication =
        identity_metadata([0..half + 1, 0..3], [half + 1, 3], maximum);
    assert_eq!(
        checked_offsets(&column_major_multiplication, &[0..1, 2..3], 1, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let column_major_addition = identity_metadata([0..half, 0..3], [half, 3], maximum);
    assert_eq!(
        checked_offsets(&column_major_addition, &[2..3, 2..3], 1, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let region_product = identity_metadata([0..maximum, 0..2], [maximum, 2], 1);
    assert_eq!(
        checked_offsets(&region_product, &[0..maximum, 0..2], 1, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let zero_extent = identity_metadata([0..2, 0..2], [0, 2], 1);
    assert_eq!(
        checked_offsets(&zero_extent, &[0..1, 0..1], 1, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let short_memory = identity_metadata([0..2, 0..2], [1, 2], 1);
    assert_eq!(
        checked_offsets(&short_memory, &[1..2, 0..1], 1, maximum),
        Err(TransposeError::PreparationFailed),
    );

    let zero_product = identity_metadata([0..maximum, 0..2, 0..0], [maximum, 2, 0], 0);
    assert_eq!(
        checked_offsets(&zero_product, &[0..maximum, 0..2, 0..0], 1, 0),
        Ok(()),
    );
}

#[test]
fn region_offsets_large_region_uses_metadata() {
    let shape = [512usize, 512, 512];
    let local_len = 512usize.pow(3);
    let local_ranges: [Range<usize>; 3] = std::array::from_fn(|axis| 0..shape[axis]);
    let permutation = AxisPermutation::<3>::identity();
    let storage_len = 3 * local_len;
    let region = local_ranges.clone();
    assert_eq!(
        validate_region_offsets(
            &local_ranges,
            &shape,
            &permutation,
            local_len,
            storage_len,
            &region,
            3,
        ),
        Ok(()),
    );
}

/// Element-by-element copy of the pre-optimisation pack mapping. It stays
/// test-only so the odometer walk can be checked against the mapping it
/// replaced.
fn reference_region_offsets<const N: usize>(
    local_ranges: &[Range<usize>; N],
    shape_memory: &[usize; N],
    permutation: &AxisPermutation<N>,
    region: &[Range<usize>; N],
) -> Vec<usize> {
    let spatial_len = region_spatial_len(region).expect("valid region");
    (0..spatial_len)
        .map(|linear| {
            let global = column_major_region_index(region, linear);
            let mut local = [0usize; N];
            for axis in 0..N {
                let range = &local_ranges[axis];
                assert!(range.contains(&global[axis]), "region inside the pencil");
                local[axis] = global[axis] - range.start;
            }
            let memory = permutation.permute(local);
            column_major_offset(shape_memory, &memory).expect("valid memory index")
        })
        .collect()
}

#[test]
fn pack_and_unpack_match_elementwise_reference() {
    let local_ranges: [Range<usize>; 3] = [1..4, 1..3, 2..5];
    let logical_shape: [usize; 3] =
        std::array::from_fn(|axis| local_ranges[axis].end - local_ranges[axis].start);
    let local_len = logical_shape.iter().product::<usize>();

    // Regions start at non-zero global offsets and include a length-1 last
    // axis and empty regions, which pack and unpack skip.
    let send_regions = [
        [1..4, 1..3, 2..5],
        [2..4, 1..3, 2..4],
        [1..2, 2..3, 3..4],
        [2..3, 1..2, 2..2],
    ];
    let receive_regions = [
        [1..3, 1..3, 2..5],
        [2..4, 2..3, 3..5],
        [1..4, 1..2, 3..4],
        [1..3, 1..3, 4..4],
    ];

    let mut peers = Vec::new();
    let mut send_displacement = 0usize;
    let mut receive_displacement = 0usize;
    for (index, (send_region, receive_region)) in
        send_regions.iter().zip(&receive_regions).enumerate()
    {
        let send_spatial_len = region_spatial_len(send_region).expect("valid region");
        let receive_spatial_len = region_spatial_len(receive_region).expect("valid region");
        peers.push(PeerMetadata {
            peer_rank: Count::try_from(index).expect("peer rank fits an MPI count"),
            peer_coordinate: index,
            send_region: send_region.clone(),
            receive_region: receive_region.clone(),
            send_spatial_len,
            receive_spatial_len,
            send_spatial_displacement: send_displacement,
            receive_spatial_displacement: receive_displacement,
        });
        send_displacement += send_spatial_len;
        receive_displacement += receive_spatial_len;
    }

    for permutation in all_permutations::<3>() {
        let shape_memory = permutation.permute(logical_shape);
        let layout = LocalLayout {
            local_ranges: &local_ranges,
            shape_memory,
            permutation: &permutation,
            local_len,
        };
        for extra_count in [1usize, 3] {
            let source: Vec<u32> = (0..u32::try_from(local_len * extra_count).unwrap()).collect();
            let send_len = send_displacement * extra_count;
            let mut send_buffer = vec![0u32; send_len];
            let mut expected_send = vec![0u32; send_len];
            for peer in &peers {
                if peer.send_spatial_len == 0 {
                    continue;
                }
                let offsets = reference_region_offsets(
                    &local_ranges,
                    &shape_memory,
                    &permutation,
                    &peer.send_region,
                );
                for extra_linear in 0..extra_count {
                    for (linear, &offset) in offsets.iter().enumerate() {
                        let payload = peer.send_spatial_displacement * extra_count
                            + extra_linear * peer.send_spatial_len
                            + linear;
                        expected_send[payload] = source[extra_linear * local_len + offset];
                    }
                }
            }
            pack_source_regions(
                &peers,
                &layout,
                &source,
                &mut send_buffer,
                send_len,
                extra_count,
            );
            assert_eq!(
                send_buffer,
                expected_send,
                "pack permutation {:?}, extra_count {extra_count}",
                permutation.axes(),
            );

            let receive_len = receive_displacement * extra_count;
            let receive_buffer: Vec<u32> = (0..u32::try_from(receive_len).unwrap())
                .map(|value| 1000 + value)
                .collect();
            let mut storage = vec![0u32; local_len * extra_count];
            let mut expected_storage = vec![0u32; local_len * extra_count];
            for peer in &peers {
                if peer.receive_spatial_len == 0 {
                    continue;
                }
                let offsets = reference_region_offsets(
                    &local_ranges,
                    &shape_memory,
                    &permutation,
                    &peer.receive_region,
                );
                for extra_linear in 0..extra_count {
                    for (linear, &offset) in offsets.iter().enumerate() {
                        let payload = peer.receive_spatial_displacement * extra_count
                            + extra_linear * peer.receive_spatial_len
                            + linear;
                        expected_storage[extra_linear * local_len + offset] =
                            receive_buffer[payload];
                    }
                }
            }
            unpack_destination_regions(&peers, &layout, &mut storage, &receive_buffer, extra_count);
            assert_eq!(
                storage,
                expected_storage,
                "unpack permutation {:?}, extra_count {extra_count}",
                permutation.axes(),
            );
        }
    }
}

#[test]
fn clipped_strips_preserve_neighbors_batches_and_skipped_slots() {
    let local = [2..13, 3..8, 1..14];
    let len = 11 * 5 * 13;
    for perm in all_permutations::<3>() {
        let shape = perm.permute([11, 5, 13]);
        let layout = LocalLayout {
            local_ranges: &local,
            shape_memory: shape,
            permutation: &perm,
            local_len: len,
        };
        for depth in [0, 1, 3, 4, 7, 8, 9] {
            let region = [3..10, 4..7, 2..2 + depth];
            let offsets = reference_region_offsets(&local, &shape, &perm, &region);
            let peer = PeerMetadata {
                peer_rank: 0,
                peer_coordinate: 0,
                send_region: region.clone(),
                receive_region: region,
                send_spatial_len: offsets.len(),
                receive_spatial_len: offsets.len(),
                send_spatial_displacement: 0,
                receive_spatial_displacement: 0,
            };
            for batch in [0, 1, 3] {
                let source: Vec<_> = (0..batch * len).collect();
                let payload_len = batch * offsets.len();
                for skip in [None, Some(0)] {
                    let mut packed = vec![usize::MAX; payload_len];
                    let mut expected = packed.clone();
                    let mut storage = vec![usize::MAX; batch * len + 7];
                    let mut restored = storage.clone();
                    let received: Vec<_> = (0..payload_len).collect();
                    if skip.is_none() {
                        for b in 0..batch {
                            for (i, &offset) in offsets.iter().enumerate() {
                                let slot = b * offsets.len() + i;
                                expected[slot] = source[b * len + offset];
                                restored[b * len + offset] = received[slot];
                            }
                        }
                    }
                    let peers = std::slice::from_ref(&peer);
                    let identity = [0, 1, 2];
                    pack_source_regions_skipping(
                        peers,
                        skip,
                        &layout,
                        &identity,
                        &source,
                        &mut packed,
                        payload_len,
                        batch,
                    );
                    unpack_destination_regions_skipping(
                        peers,
                        skip,
                        &layout,
                        &identity,
                        &mut storage,
                        &received,
                        batch,
                    );
                    assert_eq!(packed, expected);
                    assert_eq!(storage, restored);
                }
            }
        }
    }
}

#[test]
fn self_region_copy_matches_elementwise_reference() {
    let local_ranges: [Range<usize>; 3] = [1..4, 2..6, 0..3];
    let logical_shape: [usize; 3] =
        std::array::from_fn(|axis| local_ranges[axis].end - local_ranges[axis].start);
    let local_len = logical_shape.iter().product::<usize>();
    // The self peer's send and receive regions are the same global region.
    let region: [Range<usize>; 3] = [2..4, 2..5, 1..3];

    for source_permutation in all_permutations::<3>() {
        let source_shape_memory = source_permutation.permute(logical_shape);
        let source_layout = LocalLayout {
            local_ranges: &local_ranges,
            shape_memory: source_shape_memory,
            permutation: &source_permutation,
            local_len,
        };
        for destination_permutation in all_permutations::<3>() {
            let destination_shape_memory = destination_permutation.permute(logical_shape);
            let destination_layout = LocalLayout {
                local_ranges: &local_ranges,
                shape_memory: destination_shape_memory,
                permutation: &destination_permutation,
                local_len,
            };
            for extra_count in [1usize, 3] {
                let source: Vec<u32> =
                    (0..u32::try_from(local_len * extra_count).unwrap()).collect();
                let mut destination = vec![u32::MAX; local_len * extra_count];
                let mut expected = vec![u32::MAX; local_len * extra_count];
                let source_offsets = reference_region_offsets(
                    &local_ranges,
                    &source_shape_memory,
                    &source_permutation,
                    &region,
                );
                let destination_offsets = reference_region_offsets(
                    &local_ranges,
                    &destination_shape_memory,
                    &destination_permutation,
                    &region,
                );
                for extra_linear in 0..extra_count {
                    for (&source_offset, &destination_offset) in
                        source_offsets.iter().zip(&destination_offsets)
                    {
                        expected[extra_linear * local_len + destination_offset] =
                            source[extra_linear * local_len + source_offset];
                    }
                }
                copy_self_region_regions(
                    &source_layout,
                    &region,
                    &source,
                    &destination_layout,
                    &region,
                    &mut destination,
                    extra_count,
                );
                assert_eq!(
                    destination,
                    expected,
                    "self copy source {:?}, destination {:?}, extra_count {extra_count}",
                    source_permutation.axes(),
                    destination_permutation.axes(),
                );
            }
        }
    }
}

/// A length-1 axis contributes `0 * stride` to the region's span, so its
/// stride is not bounded by `max_offset`. Wrapping that axis must not add
/// the stride to an offset that is already near `usize::MAX`; the old
/// add-then-subtract order overflowed here. A zero-sized element type keeps
/// the huge extent free.
#[test]
fn region_walk_wraps_length_one_axis_without_overflow() {
    let huge = 3 * (1usize << (usize::BITS - 2));
    let local_ranges: [Range<usize>; 3] = [0..huge, 0..1, 0..1];
    let shape_memory = [1, huge, 1];
    let permutation = AxisPermutation::new([1, 0, 2]).expect("valid permutation");
    let layout = LocalLayout {
        local_ranges: &local_ranges,
        shape_memory,
        permutation: &permutation,
        local_len: huge,
    };
    // The region stops one element short of the pencil's end, so
    // max_offset is `huge - 1` while the length-1 axis 1 has stride
    // `huge`. Advancing across that axis adds to `huge - 2`.
    let start = huge - 2;
    let region = [start..huge, 0..1, 0..1];
    let peer = PeerMetadata {
        peer_rank: Count::try_from(0).expect("peer rank fits an MPI count"),
        peer_coordinate: 0,
        send_region: region.clone(),
        receive_region: region,
        send_spatial_len: 2,
        receive_spatial_len: 2,
        send_spatial_displacement: 0,
        receive_spatial_displacement: 0,
    };
    let storage = vec![(); huge];
    let mut send_buffer = vec![(); 2];
    pack_source_regions(&[peer], &layout, &storage, &mut send_buffer, 2, 1);
}

/// One-dimensional peers whose send and receive segments are identical.
/// Each tuple is `(spatial_count, spatial_displacement)`.
#[allow(clippy::single_range_in_vec_init)]
fn count_test_peers(segments: &[(usize, usize)]) -> Vec<PeerMetadata<1>> {
    segments
        .iter()
        .enumerate()
        .map(|(index, &(count, displacement))| PeerMetadata {
            peer_rank: Count::try_from(index).unwrap(),
            peer_coordinate: index,
            send_region: [0..count],
            receive_region: [0..count],
            send_spatial_len: count,
            receive_spatial_len: count,
            send_spatial_displacement: displacement,
            receive_spatial_displacement: displacement,
        })
        .collect()
}

/// Keeps the boundary value on one direction and zeroes the other.
#[allow(clippy::single_range_in_vec_init)]
fn zero_direction(peers: &mut [PeerMetadata<1>], send_side: bool) {
    for peer in peers {
        if send_side {
            peer.receive_region = [0..0];
            peer.receive_spatial_len = 0;
            peer.receive_spatial_displacement = 0;
        } else {
            peer.send_region = [0..0];
            peer.send_spatial_len = 0;
            peer.send_spatial_displacement = 0;
        }
    }
}

/// Runs `prepare_exchange_counts` into fresh storage.
fn prepare_counts<const N: usize>(
    peers: &[PeerMetadata<N>],
    batch: usize,
    coordinate_extent: usize,
    mode: CommunicationMode,
) -> Result<ExchangeCounts, TransposeError> {
    let mut counts = ExchangeCounts::default();
    prepare_exchange_counts(peers, batch, coordinate_extent, mode, &mut counts)?;
    Ok(counts)
}

fn count_values(values: &[usize]) -> Vec<Count> {
    values
        .iter()
        .map(|&value| Count::try_from(value).expect("Count conversion"))
        .collect()
}

fn both_modes() -> [CommunicationMode; 2] {
    [
        CommunicationMode::AllToAllv,
        CommunicationMode::PointToPoint,
    ]
}

fn assert_requirements<const N: usize>(
    peers: &[PeerMetadata<N>],
    batch: usize,
    mode: CommunicationMode,
    expected: Result<(usize, usize), TransposeError>,
) {
    assert_eq!(
        workspace_requirements_for_peers(peers, batch, mode),
        expected.map(|(send_len, receive_len)| TransposeWorkspaceRequirements {
            send_len,
            receive_len,
        }),
    );
}

fn assert_prepared_err<const N: usize>(
    peers: &[PeerMetadata<N>],
    batch: usize,
    coordinate_extent: usize,
    mode: CommunicationMode,
    expected: TransposeError,
) {
    assert_eq!(
        prepare_counts(peers, batch, coordinate_extent, mode).unwrap_err(),
        expected,
    );
}

#[test]
fn count_limits_accept_issue_peer_sizes() {
    let count = usize::try_from(1_500_000_000_u64).unwrap();
    let total = usize::try_from(3_000_000_000_u64).unwrap();
    let peers = count_test_peers(&[(count, 0), (count, count)]);
    for mode in both_modes() {
        assert_requirements(&peers, 1, mode, Ok((total, total)));

        let prepared = prepare_counts(&peers, 1, peers.len(), mode).unwrap();
        assert_eq!(prepared.send_counts, count_values(&[count, count]));
        assert_eq!(prepared.receive_counts, count_values(&[count, count]));
        if mode == CommunicationMode::AllToAllv {
            assert_eq!(prepared.send_displacements, count_values(&[0, count]));
            assert_eq!(prepared.receive_displacements, count_values(&[0, count]));
        } else {
            assert!(prepared.send_displacements.is_empty());
            assert!(prepared.receive_displacements.is_empty());
        }
    }
}

#[test]
fn reused_exchange_counts_hold_only_the_latest_exchange() {
    let mut counts = ExchangeCounts::default();
    let peers = count_test_peers(&[(2, 0), (3, 2)]);
    prepare_exchange_counts(&peers, 1, 2, CommunicationMode::AllToAllv, &mut counts).unwrap();
    let peers = count_test_peers(&[(4, 0)]);
    prepare_exchange_counts(&peers, 1, 1, CommunicationMode::PointToPoint, &mut counts).unwrap();
    assert_eq!(counts.send_counts, count_values(&[4]));
    assert_eq!(counts.receive_counts, count_values(&[4]));
    assert!(counts.send_displacements.is_empty());
    assert!(counts.receive_displacements.is_empty());
}

#[test]
fn count_limits_keep_point_to_point_displacements_in_usize() {
    let count = usize::try_from(1_100_000_000_u64).unwrap();
    let total = 3 * count;
    let peers = count_test_peers(&[(count, 0), (count, count), (count, 2 * count)]);

    assert_requirements(
        &peers,
        1,
        CommunicationMode::PointToPoint,
        Ok((total, total)),
    );
    let prepared = prepare_counts(&peers, 1, peers.len(), CommunicationMode::PointToPoint).unwrap();
    assert_eq!(prepared.send_counts, count_values(&[count, count, count]));
    assert_eq!(
        prepared.receive_counts,
        count_values(&[count, count, count])
    );
    assert!(prepared.send_displacements.is_empty());
    assert!(prepared.receive_displacements.is_empty());

    assert_requirements(
        &peers,
        1,
        CommunicationMode::AllToAllv,
        Err(TransposeError::CountOverflow),
    );
    assert_prepared_err(
        &peers,
        1,
        peers.len(),
        CommunicationMode::AllToAllv,
        TransposeError::CountOverflow,
    );
}

#[test]
fn count_limits_bound_peer_counts_and_arithmetic() {
    let maximum = usize::try_from(Count::MAX).unwrap();
    let above_maximum = maximum + 1;
    let half = usize::MAX / 2 + 1;

    for mode in both_modes() {
        let peers = count_test_peers(&[(maximum, 0)]);
        assert_requirements(&peers, 1, mode, Ok((maximum, maximum)));
        let prepared = prepare_counts(&peers, 1, peers.len(), mode).unwrap();
        assert_eq!(prepared.send_counts, count_values(&[maximum]));
        assert_eq!(prepared.receive_counts, count_values(&[maximum]));
    }

    let overflow_cases: &[(&[(usize, usize)], usize)] = &[
        (&[(above_maximum, 0)], 1),
        (&[(maximum, 0)], 2),
        (&[(half, 0)], 2),
        (&[(0, half)], 2),
        (&[(1, usize::MAX)], 1),
    ];
    for mode in both_modes() {
        for &(segments, batch) in overflow_cases {
            let peers = count_test_peers(segments);
            assert_requirements(&peers, batch, mode, Err(TransposeError::CountOverflow));
            assert_prepared_err(
                &peers,
                batch,
                peers.len(),
                mode,
                TransposeError::CountOverflow,
            );
        }

        let peers = count_test_peers(&[(1, 1)]);
        assert_requirements(&peers, 1, mode, Ok((1, 1)));
        assert_prepared_err(
            &peers,
            1,
            peers.len(),
            mode,
            TransposeError::PreparationFailed,
        );

        let peers = count_test_peers(&[(usize::MAX, usize::MAX)]);
        assert_requirements(&peers, 0, mode, Ok((0, 0)));
        let prepared = prepare_counts(&peers, 0, peers.len(), mode).unwrap();
        assert_eq!(prepared.send_counts, count_values(&[0]));
        assert_eq!(prepared.receive_counts, count_values(&[0]));
        if mode == CommunicationMode::AllToAllv {
            assert_eq!(prepared.send_displacements, count_values(&[0]));
            assert_eq!(prepared.receive_displacements, count_values(&[0]));
        } else {
            assert!(prepared.send_displacements.is_empty());
            assert!(prepared.receive_displacements.is_empty());
        }
    }
}

#[test]
fn count_limits_check_send_and_receive_independently() {
    let maximum = usize::try_from(Count::MAX).unwrap();
    let above_maximum = maximum + 1;
    let half = usize::MAX / 2 + 1;

    for mode in both_modes() {
        for send_side in [true, false] {
            for (segments, batch) in [(vec![(half, 0)], 2usize), (vec![(above_maximum, 0)], 1)] {
                let mut peers = count_test_peers(&segments);
                zero_direction(&mut peers, send_side);
                assert_requirements(&peers, batch, mode, Err(TransposeError::CountOverflow));
                assert_prepared_err(
                    &peers,
                    batch,
                    peers.len(),
                    mode,
                    TransposeError::CountOverflow,
                );
            }

            let mut peers = count_test_peers(&[(1, 1)]);
            zero_direction(&mut peers, send_side);
            let (send_len, receive_len) = if send_side { (1, 0) } else { (0, 1) };
            assert_requirements(&peers, 1, mode, Ok((send_len, receive_len)));
            assert_prepared_err(
                &peers,
                1,
                peers.len(),
                mode,
                TransposeError::PreparationFailed,
            );
        }
    }
}

#[test]
fn count_limits_reject_invalid_peer_indices() {
    for mode in both_modes() {
        let mut peers = count_test_peers(&[(1, 0)]);
        peers[0].peer_rank = -1;
        assert_requirements(&peers, 1, mode, Ok((1, 1)));
        assert_prepared_err(
            &peers,
            1,
            peers.len(),
            mode,
            TransposeError::PreparationFailed,
        );

        let mut peers = count_test_peers(&[(1, 0)]);
        peers[0].peer_rank = 1;
        assert_requirements(&peers, 1, mode, Ok((1, 1)));
        assert_prepared_err(
            &peers,
            1,
            peers.len(),
            mode,
            TransposeError::PreparationFailed,
        );

        let mut peers = count_test_peers(&[(1, 0)]);
        peers[0].peer_coordinate = 1;
        assert_requirements(&peers, 1, mode, Ok((1, 1)));
        assert_prepared_err(&peers, 1, 1, mode, TransposeError::PreparationFailed);
    }
}

#[test]
fn checked_count_and_partition_count_boundaries() {
    let maximum = usize::try_from(Count::MAX).unwrap();
    let above_maximum = maximum + 1;

    for mode in both_modes() {
        assert_eq!(checked_count(maximum, 0, mode), Ok(Count::MAX));
        assert_eq!(
            checked_count(above_maximum, 0, mode).unwrap_err(),
            TransposeError::CountOverflow,
        );
        let wide_displacement = checked_count(0, above_maximum, mode);
        if mode == CommunicationMode::AllToAllv {
            assert_eq!(
                wide_displacement.unwrap_err(),
                TransposeError::CountOverflow
            );
        } else {
            assert_eq!(wide_displacement, Ok(0));
        }
        assert_eq!(
            checked_count(1, usize::MAX, mode).unwrap_err(),
            TransposeError::CountOverflow,
        );

        assert_eq!(
            checked_partition_count(maximum, 0, maximum, mode),
            Ok(Count::MAX),
        );
        assert_eq!(
            checked_partition_count(1, maximum, above_maximum, mode),
            Ok(1),
        );
        assert_eq!(
            checked_partition_count(1, maximum, maximum, mode).unwrap_err(),
            TransposeError::PreparationFailed,
        );
        assert_eq!(checked_partition_count(0, maximum, maximum, mode), Ok(0));
        assert_eq!(
            checked_partition_count(0, maximum, maximum - 1, mode).unwrap_err(),
            TransposeError::PreparationFailed,
        );
        let wide_count = checked_partition_count(1, above_maximum, maximum + 2, mode);
        if mode == CommunicationMode::AllToAllv {
            assert_eq!(wide_count.unwrap_err(), TransposeError::CountOverflow);
        } else {
            assert_eq!(wide_count, Ok(1));
        }
        assert_eq!(
            checked_partition_count(1, usize::MAX, usize::MAX, mode).unwrap_err(),
            TransposeError::CountOverflow,
        );
        let wide_zero = checked_partition_count(0, usize::MAX, usize::MAX, mode);
        if mode == CommunicationMode::AllToAllv {
            assert_eq!(wide_zero.unwrap_err(), TransposeError::CountOverflow);
        } else {
            assert_eq!(wide_zero, Ok(0));
        }
        assert_eq!(checked_partition_count(0, 0, 0, mode), Ok(0));
    }
}

#[test]
fn copy_2d_oblivious_recursive_extents_match_reference() {
    // Extents > 16 on all three axes force recursive divide-and-conquer
    // splits across all 3D payload paths and all 3D self-region between paths.
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let local_ranges = [3..23, 5..24, 2..20];
    let region = [5..22, 6..23, 3..20]; // extents [17, 17, 17] (> RECURSION_BASE=16)
    let local_shape_logical = [20usize, 19, 18];
    let local_len: usize = local_shape_logical.iter().product();
    let region_len = region_spatial_len(&region).unwrap();

    let make_layout = |perm_axes: [usize; 3]| {
        let permutation = AxisPermutation::new(perm_axes).unwrap();
        let shape_memory = permutation.permute(local_shape_logical);
        (permutation, shape_memory)
    };

    for src_perm_axes in perms {
        let (src_perm, src_mem) = make_layout(src_perm_axes);
        let src_layout = LocalLayout {
            local_ranges: &local_ranges,
            shape_memory: src_mem,
            permutation: &src_perm,
            local_len,
        };
        let src_walk = region_walk(&src_layout, &region).unwrap();
        let mut src_storage = vec![0usize; local_len];
        for i0 in 0..local_shape_logical[0] {
            for i1 in 0..local_shape_logical[1] {
                for i2 in 0..local_shape_logical[2] {
                    let mem = src_perm.permute([i0, i1, i2]);
                    let off = column_major_offset(&src_mem, &mem).unwrap();
                    src_storage[off] = i0 * 10_000 + i1 * 100 + i2 + 1;
                }
            }
        }

        // Pack into payload and compare every element against column-major region index.
        let mut payload = vec![0usize; region_len];
        copy_region_payload::<usize, 3, true>(&src_walk, &src_storage, &mut payload);
        for (linear, &got) in payload.iter().enumerate() {
            let g = column_major_region_index(&region, linear);
            let l = [
                g[0] - local_ranges[0].start,
                g[1] - local_ranges[1].start,
                g[2] - local_ranges[2].start,
            ];
            let expected = l[0] * 10_000 + l[1] * 100 + l[2] + 1;
            assert_eq!(got, expected, "pack mismatch for perm {src_perm_axes:?}");
        }

        // Unpack into every destination permutation and compare copy_region_between too.
        for dst_perm_axes in perms {
            let (dst_perm, dst_mem) = make_layout(dst_perm_axes);
            let dst_layout = LocalLayout {
                local_ranges: &local_ranges,
                shape_memory: dst_mem,
                permutation: &dst_perm,
                local_len,
            };
            let dst_walk = region_walk(&dst_layout, &region).unwrap();
            let mut unpacked = vec![usize::MAX; local_len];
            copy_region_payload::<usize, 3, false>(&dst_walk, &payload, &mut unpacked);
            let mut direct = vec![usize::MAX; local_len];
            copy_region_between(&src_walk, &dst_walk, &src_storage, &mut direct);
            assert_eq!(
                unpacked, direct,
                "unpack vs between mismatch for {src_perm_axes:?} -> {dst_perm_axes:?}"
            );
            for linear in 0..region_len {
                let g = column_major_region_index(&region, linear);
                let l = [
                    g[0] - local_ranges[0].start,
                    g[1] - local_ranges[1].start,
                    g[2] - local_ranges[2].start,
                ];
                let mem = dst_perm.permute(l);
                let off = column_major_offset(&dst_mem, &mem).unwrap();
                assert_eq!(direct[off], l[0] * 10_000 + l[1] * 100 + l[2] + 1);
            }
        }
    }

    // Extent-1 axis causing two unit strides hits the contiguous copy_run guard.
    let thin_ranges = [0..1, 0..19, 0..18];
    let thin_shape = [1usize, 19, 18];
    let thin_len = 19 * 18;
    let (p0, m0) = (
        AxisPermutation::new([0, 1, 2]).unwrap(),
        AxisPermutation::new([0, 1, 2]).unwrap().permute(thin_shape),
    );
    let (p1, m1) = (
        AxisPermutation::new([0, 2, 1]).unwrap(),
        AxisPermutation::new([0, 2, 1]).unwrap().permute(thin_shape),
    );
    let w0 = region_walk(
        &LocalLayout {
            local_ranges: &thin_ranges,
            shape_memory: m0,
            permutation: &p0,
            local_len: thin_len,
        },
        &thin_ranges,
    )
    .unwrap();
    let w1 = region_walk(
        &LocalLayout {
            local_ranges: &thin_ranges,
            shape_memory: m1,
            permutation: &p1,
            local_len: thin_len,
        },
        &thin_ranges,
    )
    .unwrap();
    assert_eq!(w0.run_stride, 1);
    assert_eq!(w1.run_stride, 1);
    let mut src_thin = vec![0usize; thin_len];
    for y in 0..19 {
        for z in 0..18 {
            let mem = p0.permute([0, y, z]);
            let off = column_major_offset(&m0, &mem).unwrap();
            src_thin[off] = y * 100 + z + 1;
        }
    }
    let mut dst_thin = vec![0usize; thin_len];
    copy_region_between(&w0, &w1, &src_thin, &mut dst_thin);
    for y in 0..19 {
        for z in 0..18 {
            let mem = p1.permute([0, y, z]);
            let off = column_major_offset(&m1, &mem).unwrap();
            assert_eq!(dst_thin[off], y * 100 + z + 1);
        }
    }
}

#[test]
fn distributed_oblivious_copies_use_copy_not_clone_from() {
    #[derive(Copy, Debug, PartialEq, Eq)]
    struct PanicOnCloneFrom(usize);

    #[allow(clippy::non_canonical_clone_impl)]
    impl Clone for PanicOnCloneFrom {
        fn clone(&self) -> Self {
            *self
        }

        fn clone_from(&mut self, _source: &Self) {
            panic!("distributed copy must not invoke Clone::clone_from");
        }
    }

    let shape = [17usize, 17, 17];
    let ranges = [0..17, 0..17, 0..17];
    let len = 17 * 17 * 17;
    let p_src = AxisPermutation::new([1, 0, 2]).unwrap();
    let p_dst = AxisPermutation::new([0, 2, 1]).unwrap();
    let m_src = p_src.permute(shape);
    let m_dst = p_dst.permute(shape);
    let w_src = region_walk(
        &LocalLayout {
            local_ranges: &ranges,
            shape_memory: m_src,
            permutation: &p_src,
            local_len: len,
        },
        &ranges,
    )
    .unwrap();
    let w_dst = region_walk(
        &LocalLayout {
            local_ranges: &ranges,
            shape_memory: m_dst,
            permutation: &p_dst,
            local_len: len,
        },
        &ranges,
    )
    .unwrap();
    assert!(w_src.run_stride > 1 && w_src.stride[1] == 1);
    assert_eq!(w_dst.run_stride, 1);

    let src: Vec<PanicOnCloneFrom> = (0..len).map(PanicOnCloneFrom).collect();
    let mut payload = vec![PanicOnCloneFrom(usize::MAX); len];
    let mut roundtrip = vec![PanicOnCloneFrom(usize::MAX); len];
    let mut unpacked = vec![PanicOnCloneFrom(usize::MAX); len];
    let mut direct = vec![PanicOnCloneFrom(usize::MAX); len];

    // Exercises recursive pack (`w_src`), recursive unpack (`w_src`),
    // contiguous unpack (`w_dst`), and recursive self-copy (`w_src -> w_dst`).
    copy_region_payload::<_, 3, true>(&w_src, &src, &mut payload);
    copy_region_payload::<_, 3, false>(&w_src, &payload, &mut roundtrip);
    assert_eq!(roundtrip, src);
    copy_region_payload::<_, 3, false>(&w_dst, &payload, &mut unpacked);
    copy_region_between(&w_src, &w_dst, &src, &mut direct);
    assert_eq!(direct, unpacked);

    // Also cover the (1, 2) and (2, 1) 3D oblivious `copy_region_between`
    // pairs where neither source nor destination is unit-stride along axis 0.
    let p_y = AxisPermutation::new([1, 2, 0]).unwrap();
    let p_z = AxisPermutation::new([2, 0, 1]).unwrap();
    let m_y = p_y.permute(shape);
    let m_z = p_z.permute(shape);
    let w_y = region_walk(
        &LocalLayout {
            local_ranges: &ranges,
            shape_memory: m_y,
            permutation: &p_y,
            local_len: len,
        },
        &ranges,
    )
    .unwrap();
    let w_z = region_walk(
        &LocalLayout {
            local_ranges: &ranges,
            shape_memory: m_z,
            permutation: &p_z,
            local_len: len,
        },
        &ranges,
    )
    .unwrap();
    assert!(w_y.run_stride > 1 && w_y.stride[1] == 1);
    assert!(w_z.run_stride > 1 && w_z.stride[2] == 1);

    let mut direct_yz = vec![PanicOnCloneFrom(usize::MAX); len];
    let mut direct_zy = vec![PanicOnCloneFrom(usize::MAX); len];
    copy_region_between(&w_y, &w_z, &src, &mut direct_yz);
    copy_region_payload::<_, 3, true>(&w_y, &src, &mut payload);
    copy_region_payload::<_, 3, false>(&w_z, &payload, &mut unpacked);
    assert_eq!(direct_yz, unpacked);

    copy_region_between(&w_z, &w_y, &direct_yz, &mut direct_zy);
    assert_eq!(direct_zy, src);
}

#[test]
fn exchange_counts_reset_invalidates_cached_key() {
    let mut counts = ExchangeCounts::default();
    let peers = count_test_peers(&[(2, 0), (3, 2)]);
    prepare_exchange_counts(&peers, 2, 2, CommunicationMode::AllToAllv, &mut counts).unwrap();
    let prior_send = counts.send_counts.clone();
    let prior_receive = counts.receive_counts.clone();
    let cached_key = ValidatedExchangeKey {
        extra_count: 2,
        source_len: 10,
        destination_len: 10,
        requirements: TransposeWorkspaceRequirements {
            send_len: 10,
            receive_len: 10,
        },
    };
    counts.validated = Some(cached_key);

    // Pre-reset failure (overflow in workspace_requirements_for_peers) leaves prior
    // counts and validated key intact.
    assert!(
        prepare_exchange_counts(
            &peers,
            usize::MAX,
            2,
            CommunicationMode::AllToAllv,
            &mut counts,
        )
        .is_err()
    );
    assert_eq!(counts.validated, Some(cached_key));
    assert_eq!(counts.send_counts, prior_send);
    assert_eq!(counts.receive_counts, prior_receive);

    // Post-reset failure (peer coordinate 1 >= coordinate_extent 1) must clear
    // `validated` automatically without requiring a manual reset.
    assert!(
        prepare_exchange_counts(&peers, 2, 1, CommunicationMode::AllToAllv, &mut counts,).is_err()
    );
    assert_eq!(counts.validated, None);
}

#[test]
fn permuted_wire_order_matches_logical_transfer_across_all_3d_pairs() {
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let src_ranges = [2..9, 1..7, 3..11];
    let dst_ranges = [0..8, 1..9, 2..10];
    let region = [3..8, 2..6, 4..9];
    let src_shape = [7, 6, 8];
    let dst_shape = [8, 8, 8];
    let src_len = 7 * 6 * 8;
    let dst_len = 8 * 8 * 8;
    let payload_len = 5 * 4 * 5;
    let src_data: Vec<usize> = (1..=src_len).collect();

    for sp in perms {
        let p_src = AxisPermutation::new(sp).unwrap();
        let src_layout = LocalLayout {
            local_ranges: &src_ranges,
            shape_memory: p_src.permute(src_shape),
            permutation: &p_src,
            local_len: src_len,
        };
        let w_src_logical = region_walk(&src_layout, &region).unwrap();
        for dp in perms {
            let p_dst = AxisPermutation::new(dp).unwrap();
            let dst_layout = LocalLayout {
                local_ranges: &dst_ranges,
                shape_memory: p_dst.permute(dst_shape),
                permutation: &p_dst,
                local_len: dst_len,
            };
            let w_dst_logical = region_walk(&dst_layout, &region).unwrap();
            let mut expected = vec![0usize; dst_len];
            copy_region_between(&w_src_logical, &w_dst_logical, &src_data, &mut expected);

            let wire_perm = choose_wire_permutation(&p_src, &p_dst);
            let w_src = permuted_region_walk(&src_layout, &region, &wire_perm).unwrap();
            let w_dst = permuted_region_walk(&dst_layout, &region, &wire_perm).unwrap();
            // At least one endpoint must be contiguous (`run_stride == 1`) in wire order.
            assert!(
                w_src.run_stride == 1 || w_dst.run_stride == 1,
                "expected contiguous pack or unpack for {sp:?} -> {dp:?}"
            );
            let mut payload = vec![usize::MAX; payload_len];
            let mut actual = vec![0usize; dst_len];
            copy_region_payload::<_, 3, true>(&w_src, &src_data, &mut payload);
            copy_region_payload::<_, 3, false>(&w_dst, &payload, &mut actual);
            assert_eq!(actual, expected, "mismatch for {sp:?} -> {dp:?}");
        }
    }
}
