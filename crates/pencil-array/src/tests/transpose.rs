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

fn run_validate_region_offsets<const N: usize>(
    metadata: &RegionMetadata<N>,
    region: &[Range<usize>; N],
    extra_count: usize,
    storage_len: usize,
) -> Result<(), TransposeError> {
    validate_region_offsets(
        &metadata.local_ranges,
        &metadata.local_shape_memory,
        &metadata.permutation,
        metadata.local_len,
        storage_len,
        region,
        extra_count,
    )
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
        ([6..9, 1..4], 2, 24, Err(TransposeError::PreparationFailed)),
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
            run_validate_region_offsets(&metadata, &region, extra_count, storage_len),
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
    let half_up = maximum / 2 + 1;
    let half = maximum / 2;

    for (ranges, mem, len, region, extra, storage, want) in [
        (
            [0..half_up],
            [half_up],
            half_up,
            [0..1],
            2,
            half_up + 1,
            Ok(()),
        ),
        (
            [0..half_up],
            [half_up],
            half_up,
            [0..1],
            3,
            maximum,
            Err(TransposeError::PreparationFailed),
        ),
        (
            [0..maximum],
            [maximum],
            maximum,
            [1..2],
            2,
            maximum,
            Err(TransposeError::PreparationFailed),
        ),
        ([0..1], [1], 1, [0..1], 1, 1, Ok(())),
        (
            [0..1],
            [1],
            1,
            [0..1],
            1,
            0,
            Err(TransposeError::PreparationFailed),
        ),
    ] {
        assert_eq!(
            run_validate_region_offsets(
                &identity_metadata(ranges, mem, len),
                &region,
                extra,
                storage
            ),
            want,
        );
    }

    for (ranges, mem, len, region) in [
        ([0..half + 1, 0..3], [half + 1, 3], maximum, [0..1, 2..3]),
        ([0..half, 0..3], [half, 3], maximum, [2..3, 2..3]),
        ([0..maximum, 0..2], [maximum, 2], 1, [0..maximum, 0..2]),
        ([0..2, 0..2], [0, 2], 1, [0..1, 0..1]),
        ([0..2, 0..2], [1, 2], 1, [1..2, 0..1]),
    ] {
        assert_eq!(
            run_validate_region_offsets(&identity_metadata(ranges, mem, len), &region, 1, maximum),
            Err(TransposeError::PreparationFailed),
        );
    }

    let zero_product = identity_metadata([0..maximum, 0..2, 0..0], [maximum, 2, 0], 0);
    assert_eq!(
        run_validate_region_offsets(&zero_product, &[0..maximum, 0..2, 0..0], 1, 0),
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
    let spatial_len = region_spatial_len(&axis_ranges(region)).expect("valid region");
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

/// A unit-test peer table: one segment and both regions per peer, in rank order.
struct TestPeers<const N: usize> {
    segments: Vec<PeerSegment>,
    send: Vec<[AxisRange; N]>,
    receive: Vec<[AxisRange; N]>,
}

impl<const N: usize> TestPeers<N> {
    /// Peers in rank and coordinate order with prefix-sum displacements.
    fn from_regions(
        regions: impl IntoIterator<Item = ([Range<usize>; N], [Range<usize>; N])>,
    ) -> Self {
        let mut peers = Self {
            segments: Vec::new(),
            send: Vec::new(),
            receive: Vec::new(),
        };
        let (mut send_displacement, mut receive_displacement) = (0, 0);
        for (rank, (send, receive)) in regions.into_iter().enumerate() {
            let (send, receive) = (axis_ranges(&send), axis_ranges(&receive));
            let (send_len, receive_len) = (
                region_spatial_len(&send).unwrap(),
                region_spatial_len(&receive).unwrap(),
            );
            peers.segments.push(PeerSegment {
                rank,
                coordinate: rank,
                send_len,
                receive_len,
                send_displacement,
                receive_displacement,
            });
            peers.send.push(send);
            peers.receive.push(receive);
            send_displacement += send_len;
            receive_displacement += receive_len;
        }
        peers
    }
}

fn range_array<const N: usize>(region: &[AxisRange; N]) -> [Range<usize>; N] {
    region.map(|range| range.start..range.end)
}

fn reference_transfer<const PACK: bool>(
    peers: &TestPeers<3>,
    layout: &LocalLayout<'_, 3>,
    extra_count: usize,
    input: &[u32],
    out_len: usize,
) -> Vec<u32> {
    let mut out = vec![0u32; out_len];
    for (i, peer) in peers.segments.iter().enumerate() {
        let (len, disp, region) = if PACK {
            (peer.send_len, peer.send_displacement, &peers.send[i])
        } else {
            (
                peer.receive_len,
                peer.receive_displacement,
                &peers.receive[i],
            )
        };
        if len == 0 {
            continue;
        }
        let offsets = reference_region_offsets(
            layout.local_ranges,
            &layout.shape_memory,
            layout.permutation,
            &range_array(region),
        );
        for extra_linear in 0..extra_count {
            for (linear, &offset) in offsets.iter().enumerate() {
                let payload = disp * extra_count + extra_linear * len + linear;
                let slot = extra_linear * layout.local_len + offset;
                if PACK {
                    out[payload] = input[slot];
                } else {
                    out[slot] = input[payload];
                }
            }
        }
    }
    out
}

#[test]
fn pack_and_unpack_match_elementwise_reference() {
    let local_ranges: [Range<usize>; 3] = [1..4, 1..3, 2..5];
    let logical_shape: [usize; 3] =
        std::array::from_fn(|axis| local_ranges[axis].end - local_ranges[axis].start);
    let local_len = logical_shape.iter().product::<usize>();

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

    let peers = TestPeers::from_regions(send_regions.into_iter().zip(receive_regions));
    let send_disp: usize = peers.segments.iter().map(|peer| peer.send_len).sum();
    let recv_disp: usize = peers.segments.iter().map(|peer| peer.receive_len).sum();

    for permutation in all_permutations::<3>() {
        let layout = LocalLayout {
            local_ranges: &local_ranges,
            shape_memory: permutation.permute(logical_shape),
            permutation: &permutation,
            local_len,
        };
        for extra_count in [1usize, 3] {
            let source: Vec<u32> = (0..u32::try_from(local_len * extra_count).unwrap()).collect();
            let send_len = send_disp * extra_count;
            let mut send_buffer = vec![0u32; send_len];
            let expected_send =
                reference_transfer::<true>(&peers, &layout, extra_count, &source, send_len);
            transfer_region_regions::<_, 3, true>(
                &peers.segments,
                &peers.send,
                None,
                None,
                &layout,
                &[0, 1, 2],
                extra_count,
                &source,
                &mut send_buffer,
                &mut Serial,
            );
            assert_eq!(send_buffer, expected_send);

            let receive_len = recv_disp * extra_count;
            let receive_buffer: Vec<u32> = (0..u32::try_from(receive_len).unwrap())
                .map(|v| 1000 + v)
                .collect();
            let mut storage = vec![0u32; local_len * extra_count];
            let expected_storage = reference_transfer::<false>(
                &peers,
                &layout,
                extra_count,
                &receive_buffer,
                storage.len(),
            );
            transfer_region_regions::<_, 3, false>(
                &peers.segments,
                &peers.receive,
                None,
                None,
                &layout,
                &[0, 1, 2],
                extra_count,
                &receive_buffer,
                &mut storage,
                &mut Serial,
            );
            assert_eq!(storage, expected_storage);
        }
    }
}

/// Four axes have no tiled form, so a storage layout whose axis 0 is not
/// contiguous packs and unpacks strided runs.
#[test]
fn strided_runs_pack_and_unpack_match_reference() {
    let local_ranges: [Range<usize>; 4] = [1..4, 0..3, 2..4, 1..3];
    let shape: [usize; 4] =
        std::array::from_fn(|axis| local_ranges[axis].end - local_ranges[axis].start);
    let local_len: usize = shape.iter().product();
    let regions = [[1..4, 0..2, 2..4, 1..3], [2..4, 2..3, 3..4, 1..2]];
    let peers = TestPeers::from_regions(regions.iter().map(|r| (r.clone(), r.clone())));
    let payload_len: usize = peers.segments.iter().map(|peer| peer.send_len).sum();
    let source: Vec<usize> = (1..=local_len).collect();
    for axes in [[1, 0, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1]] {
        let permutation = AxisPermutation::new(axes).unwrap();
        let layout = LocalLayout {
            local_ranges: &local_ranges,
            shape_memory: permutation.permute(shape),
            permutation: &permutation,
            local_len,
        };
        let mut expected_packed = vec![0usize; payload_len];
        let mut expected_storage = vec![0usize; local_len];
        for (peer, region) in peers.segments.iter().zip(&regions) {
            let offsets =
                reference_region_offsets(&local_ranges, &layout.shape_memory, &permutation, region);
            for (linear, &offset) in offsets.iter().enumerate() {
                expected_packed[peer.send_displacement + linear] = source[offset];
                expected_storage[offset] = source[offset];
            }
        }
        let mut packed = vec![0usize; payload_len];
        let mut storage = vec![0usize; local_len];
        transfer_region_regions::<_, 4, true>(
            &peers.segments,
            &peers.send,
            None,
            None,
            &layout,
            &[0, 1, 2, 3],
            1,
            &source,
            &mut packed,
            &mut Serial,
        );
        transfer_region_regions::<_, 4, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &layout,
            &[0, 1, 2, 3],
            1,
            &packed,
            &mut storage,
            &mut Serial,
        );
        assert_eq!(packed, expected_packed, "{axes:?}");
        assert_eq!(storage, expected_storage, "{axes:?}");
    }

    // Large 4D strided single-batch unpack exercises Exec::copy slab splitting on strided runs
    // when threadteam/parallel is enabled, with non-zero start and sentinel neighbor slots.
    let big_local: [Range<usize>; 4] = [0..34, 0..18, 0..8, 0..10];
    let big_shape = [34, 18, 8, 10];
    let big_len: usize = big_shape.iter().product();
    let big_region = [1..33, 1..17, 0..8, 1..9];
    let big_peers = TestPeers::from_regions([(big_region.clone(), big_region.clone())]);
    let big_payload_len = big_peers.segments[0].send_len;
    assert!(big_payload_len >= 32 * 1024);
    let perm = AxisPermutation::new([1, 0, 2, 3]).unwrap();
    let big_layout = LocalLayout {
        local_ranges: &big_local,
        shape_memory: perm.permute(big_shape),
        permutation: &perm,
        local_len: big_len,
    };
    let big_offsets =
        reference_region_offsets(&big_local, &big_layout.shape_memory, &perm, &big_region);
    let big_src: Vec<usize> = (1..=big_len).collect();
    let mut big_packed = vec![0usize; big_payload_len];
    let mut big_expected = vec![usize::MAX; big_len];
    for (linear, &off) in big_offsets.iter().enumerate() {
        big_expected[off] = big_src[off];
        big_packed[linear] = big_src[off];
    }
    let mut actual_packed = vec![0usize; big_payload_len];
    transfer_region_regions::<_, 4, true>(
        &big_peers.segments,
        &big_peers.send,
        None,
        None,
        &big_layout,
        &[0, 1, 2, 3],
        1,
        &big_src,
        &mut actual_packed,
        &mut Serial,
    );
    assert_eq!(actual_packed, big_packed);

    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
    let mut big_storage = vec![usize::MAX; big_len];
    transfer_region_regions::<_, 4, false>(
        &big_peers.segments,
        &big_peers.receive,
        None,
        None,
        &big_layout,
        &[0, 1, 2, 3],
        1,
        &actual_packed,
        &mut big_storage,
        &mut exec,
    );
    assert_eq!(big_storage, big_expected);
}

/// Multi-chunk dense copies (> 512 elements with run_len < 512 and run_len > 512), wide
/// cache-oblivious tiles (> 16 extent), and Exec::copy single-batch slab splitting and multi-batch
/// unpacking through `transfer_region_regions`.
#[test]
fn transfer_regions_dense_chunks_oblivious_and_parallel_slabs() {
    // 1. Multi-chunk dense copies: 257x3 (run_len = 257 < 512 -> chunks 512 + 259) and
    //    513x2 (run_len = 513 > 512 -> chunks 513 + 513), with sentinel neighbors preserved.
    for (local, region) in [
        ([0..257, 0..5], [0..257, 1..4]),
        ([0..513, 0..4], [0..513, 1..3]),
    ] {
        let shape = [local[0].end - local[0].start, local[1].end - local[1].start];
        let local_len = shape[0] * shape[1];
        let perm = AxisPermutation::identity();
        let layout = LocalLayout {
            local_ranges: &local,
            shape_memory: shape,
            permutation: &perm,
            local_len,
        };
        let offsets = reference_region_offsets(&local, &shape, &perm, &region);
        let peers = TestPeers::from_regions([(region.clone(), region)]);
        let source: Vec<usize> = (10..10 + local_len).collect();
        let expected_packed: Vec<usize> = offsets.iter().map(|&o| source[o]).collect();
        let mut expected_storage = vec![usize::MAX; local_len];
        for (i, &o) in offsets.iter().enumerate() {
            expected_storage[o] = expected_packed[i];
        }
        let mut packed = vec![usize::MAX; offsets.len()];
        let mut storage = vec![usize::MAX; local_len];
        transfer_region_regions::<_, 2, true>(
            &peers.segments,
            &peers.send,
            None,
            None,
            &layout,
            &[0, 1],
            1,
            &source,
            &mut packed,
            &mut Serial,
        );
        transfer_region_regions::<_, 2, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &layout,
            &[0, 1],
            1,
            &packed,
            &mut storage,
            &mut Serial,
        );
        assert_eq!(packed, expected_packed);
        assert_eq!(storage, expected_storage);
    }

    // 2. Wide cache-oblivious tiles (> 16 extent) in 2D and 3D.
    {
        let local = [1..21, 2..23];
        let shape = [20, 21];
        let local_len = 20 * 21;
        let region = [2..19, 3..21]; // 17 x 18
        let perm = AxisPermutation::new([1, 0]).unwrap();
        let layout = LocalLayout {
            local_ranges: &local,
            shape_memory: perm.permute(shape),
            permutation: &perm,
            local_len,
        };
        let offsets = reference_region_offsets(&local, &layout.shape_memory, &perm, &region);
        let peers = TestPeers::from_regions([(region.clone(), region)]);
        let source: Vec<usize> = (1..=local_len).collect();
        let expected_packed: Vec<usize> = offsets.iter().map(|&o| source[o]).collect();
        let mut expected_storage = vec![usize::MAX; local_len];
        for (i, &o) in offsets.iter().enumerate() {
            expected_storage[o] = expected_packed[i];
        }
        let mut packed = vec![usize::MAX; offsets.len()];
        let mut storage = vec![usize::MAX; local_len];
        transfer_region_regions::<_, 2, true>(
            &peers.segments,
            &peers.send,
            None,
            None,
            &layout,
            &[0, 1],
            1,
            &source,
            &mut packed,
            &mut Serial,
        );
        transfer_region_regions::<_, 2, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &layout,
            &[0, 1],
            1,
            &packed,
            &mut storage,
            &mut Serial,
        );
        assert_eq!(packed, expected_packed);
        assert_eq!(storage, expected_storage);
    }

    // 3. Exec::copy single-batch slab splitting (256x256 full and offset sub-region, both axis
    //    orders so both axis = 1 and axis = 0 split) and multi-batch parallel unpack.
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    for (local, region, axes) in [
        ([0..256, 0..256], [0..256, 0..256], [0, 1]),
        ([0..256, 0..256], [0..256, 0..256], [1, 0]),
        ([0..260, 0..262], [2..258, 3..259], [0, 1]),
        ([0..260, 0..262], [2..258, 3..259], [1, 0]),
    ] {
        let shape = [local[0].end - local[0].start, local[1].end - local[1].start];
        let local_len = shape[0] * shape[1];
        let perm = AxisPermutation::new(axes).unwrap();
        let layout = LocalLayout {
            local_ranges: &local,
            shape_memory: perm.permute(shape),
            permutation: &perm,
            local_len,
        };
        let offsets = reference_region_offsets(&local, &layout.shape_memory, &perm, &region);
        let peers = TestPeers::from_regions([(region.clone(), region)]);
        let source: Vec<usize> = (1..=local_len).collect();
        let mut packed = vec![usize::MAX; offsets.len()];
        let mut expected_storage = vec![usize::MAX; local_len];
        for &o in &offsets {
            expected_storage[o] = source[o];
        }
        transfer_region_regions::<_, 2, true>(
            &peers.segments,
            &peers.send,
            None,
            None,
            &layout,
            &[0, 1],
            1,
            &source,
            &mut packed,
            &mut Serial,
        );
        let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        let mut storage = vec![usize::MAX; local_len];
        transfer_region_regions::<_, 2, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &layout,
            &[0, 1],
            1,
            &packed,
            &mut storage,
            &mut exec,
        );
        assert_eq!(storage, expected_storage, "{axes:?} {local:?}");
    }

    // 3D non-square single-batch Exec::copy slab splitting (64x32x16 = 32768 elements) ensures
    // packed_walk_strides uses every axis extent, not just extent[0].
    {
        let local = [0..66, 0..34, 0..18];
        let region = [1..65, 1..33, 1..17];
        let shape = [66, 34, 18];
        let local_len = 66 * 34 * 18;
        let perm = AxisPermutation::new([1, 0, 2]).unwrap();
        let layout = LocalLayout {
            local_ranges: &local,
            shape_memory: perm.permute(shape),
            permutation: &perm,
            local_len,
        };
        let offsets = reference_region_offsets(&local, &layout.shape_memory, &perm, &region);
        let peers = TestPeers::from_regions([(region.clone(), region)]);
        let source: Vec<usize> = (1..=local_len).collect();
        let mut packed = vec![usize::MAX; offsets.len()];
        let mut expected_storage = vec![usize::MAX; local_len];
        for &o in &offsets {
            expected_storage[o] = source[o];
        }
        transfer_region_regions::<_, 3, true>(
            &peers.segments,
            &peers.send,
            None,
            None,
            &layout,
            &[0, 1, 2],
            1,
            &source,
            &mut packed,
            &mut Serial,
        );
        let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        let mut storage = vec![usize::MAX; local_len];
        transfer_region_regions::<_, 3, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &layout,
            &[0, 1, 2],
            1,
            &packed,
            &mut storage,
            &mut exec,
        );
        assert_eq!(storage, expected_storage);
    }

    // Multi-batch Exec::copy (extra_count = 2, 128x128 -> 32768 elements).
    {
        let local = [0..130, 0..130];
        let region = [1..129, 1..129];
        let shape = [130, 130];
        let local_len = 130 * 130;
        let perm = AxisPermutation::new([1, 0]).unwrap();
        let layout = LocalLayout {
            local_ranges: &local,
            shape_memory: perm.permute(shape),
            permutation: &perm,
            local_len,
        };
        let offsets = reference_region_offsets(&local, &layout.shape_memory, &perm, &region);
        let peers = TestPeers::from_regions([(region.clone(), region)]);
        let extra_count = 2usize;
        let payload_len = offsets.len() * extra_count;
        let received: Vec<usize> = (1..=payload_len).collect();
        let mut expected = vec![usize::MAX; local_len * extra_count];
        for b in 0..extra_count {
            for (i, &o) in offsets.iter().enumerate() {
                expected[b * local_len + o] = received[b * offsets.len() + i];
            }
        }
        let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        let mut storage = vec![usize::MAX; local_len * extra_count];
        transfer_region_regions::<_, 2, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &layout,
            &[0, 1],
            extra_count,
            &received,
            &mut storage,
            &mut exec,
        );
        assert_eq!(storage, expected);
    }
}

/// Multi-chunk dense copies (> 512 elements), wide cache-oblivious tiles (> 16 extent), and
/// Exec::copy single-batch slab splitting and multi-batch copies through
/// `copy_self_region_regions`.
#[test]
fn self_copy_dense_chunks_oblivious_and_parallel_slabs() {
    // 1. Multi-chunk dense self-copies: 257x3 and 513x2.
    for (src_local, dst_local, region) in [
        ([0..257, 0..5], [0..257, 0..6], [0..257, 1..4]),
        ([0..513, 0..4], [0..513, 0..5], [0..513, 1..3]),
    ] {
        let src_shape = [
            src_local[0].end - src_local[0].start,
            src_local[1].end - src_local[1].start,
        ];
        let dst_shape = [
            dst_local[0].end - dst_local[0].start,
            dst_local[1].end - dst_local[1].start,
        ];
        let src_len = src_shape[0] * src_shape[1];
        let dst_len = dst_shape[0] * dst_shape[1];
        let perm = AxisPermutation::identity();
        let src_layout = LocalLayout {
            local_ranges: &src_local,
            shape_memory: src_shape,
            permutation: &perm,
            local_len: src_len,
        };
        let dst_layout = LocalLayout {
            local_ranges: &dst_local,
            shape_memory: dst_shape,
            permutation: &perm,
            local_len: dst_len,
        };
        let src_offsets = reference_region_offsets(&src_local, &src_shape, &perm, &region);
        let dst_offsets = reference_region_offsets(&dst_local, &dst_shape, &perm, &region);
        let source: Vec<usize> = (1..=src_len).collect();
        let mut expected = vec![usize::MAX; dst_len];
        for (&so, &doff) in src_offsets.iter().zip(&dst_offsets) {
            expected[doff] = source[so];
        }
        let mut dst = vec![usize::MAX; dst_len];
        let region_ar = axis_ranges(&region);
        copy_self_region_regions(
            (&src_layout, &region_ar),
            &source,
            (&dst_layout, &region_ar),
            &mut dst,
            1,
            &mut Serial,
        );
        assert_eq!(dst, expected);
    }

    // 2. Wide cache-oblivious tiles (> 16 extent): 17x18 permuted self-copy.
    {
        let src_local = [1..21, 2..23];
        let dst_local = [0..22, 1..24];
        let region = [2..19, 3..21]; // 17 x 18
        let src_shape = [20, 21];
        let dst_shape = [22, 23];
        let src_len = 20 * 21;
        let dst_len = 22 * 23;
        let p_src = AxisPermutation::identity();
        let p_dst = AxisPermutation::new([1, 0]).unwrap();
        let src_layout = LocalLayout {
            local_ranges: &src_local,
            shape_memory: src_shape,
            permutation: &p_src,
            local_len: src_len,
        };
        let dst_layout = LocalLayout {
            local_ranges: &dst_local,
            shape_memory: p_dst.permute(dst_shape),
            permutation: &p_dst,
            local_len: dst_len,
        };
        let src_offsets = reference_region_offsets(&src_local, &src_shape, &p_src, &region);
        let dst_offsets =
            reference_region_offsets(&dst_local, &dst_layout.shape_memory, &p_dst, &region);
        let source: Vec<usize> = (1..=src_len).collect();
        let mut expected = vec![usize::MAX; dst_len];
        for (&so, &doff) in src_offsets.iter().zip(&dst_offsets) {
            expected[doff] = source[so];
        }
        let mut dst = vec![usize::MAX; dst_len];
        let region_ar = axis_ranges(&region);
        copy_self_region_regions(
            (&src_layout, &region_ar),
            &source,
            (&dst_layout, &region_ar),
            &mut dst,
            1,
            &mut Serial,
        );
        assert_eq!(dst, expected);
    }

    // 3. Exec::copy single-batch slab splitting (256x256 full and offset sub-regions, identity and
    //    transposed permutations so both axis = 1 and axis = 0 split) and multi-batch self-copy.
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    for (src_local, dst_local, region, src_axes, dst_axes) in [
        (
            [0..256, 0..256],
            [0..256, 0..256],
            [0..256, 0..256],
            [0, 1],
            [0, 1],
        ),
        (
            [0..256, 0..256],
            [0..256, 0..256],
            [0..256, 0..256],
            [0, 1],
            [1, 0],
        ),
        (
            [0..262, 0..261],
            [0..260, 0..264],
            [2..258, 3..259],
            [0, 1],
            [0, 1],
        ),
        (
            [0..262, 0..261],
            [0..260, 0..264],
            [2..258, 3..259],
            [0, 1],
            [1, 0],
        ),
        (
            [0..262, 0..261],
            [0..260, 0..264],
            [2..258, 3..259],
            [1, 0],
            [0, 1],
        ),
    ] {
        let src_shape = [
            src_local[0].end - src_local[0].start,
            src_local[1].end - src_local[1].start,
        ];
        let dst_shape = [
            dst_local[0].end - dst_local[0].start,
            dst_local[1].end - dst_local[1].start,
        ];
        let src_len = src_shape[0] * src_shape[1];
        let dst_len = dst_shape[0] * dst_shape[1];
        let p_src = AxisPermutation::new(src_axes).unwrap();
        let p_dst = AxisPermutation::new(dst_axes).unwrap();
        let src_layout = LocalLayout {
            local_ranges: &src_local,
            shape_memory: p_src.permute(src_shape),
            permutation: &p_src,
            local_len: src_len,
        };
        let dst_layout = LocalLayout {
            local_ranges: &dst_local,
            shape_memory: p_dst.permute(dst_shape),
            permutation: &p_dst,
            local_len: dst_len,
        };
        let src_offsets =
            reference_region_offsets(&src_local, &src_layout.shape_memory, &p_src, &region);
        let dst_offsets =
            reference_region_offsets(&dst_local, &dst_layout.shape_memory, &p_dst, &region);
        let source: Vec<usize> = (1..=src_len).collect();
        let mut expected = vec![usize::MAX; dst_len];
        for (&so, &doff) in src_offsets.iter().zip(&dst_offsets) {
            expected[doff] = source[so];
        }
        let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        let mut dst = vec![usize::MAX; dst_len];
        let region_ar = axis_ranges(&region);
        copy_self_region_regions(
            (&src_layout, &region_ar),
            &source,
            (&dst_layout, &region_ar),
            &mut dst,
            1,
            &mut exec,
        );
        assert_eq!(dst, expected, "{src_axes:?} -> {dst_axes:?}");
    }

    // Multi-batch Exec::copy (extra_count = 2, 128x128 -> 32768 elements).
    {
        let local = [0..130, 0..130];
        let region = [1..129, 1..129];
        let shape = [130, 130];
        let local_len = 130 * 130;
        let p_src = AxisPermutation::identity();
        let p_dst = AxisPermutation::new([1, 0]).unwrap();
        let src_layout = LocalLayout {
            local_ranges: &local,
            shape_memory: shape,
            permutation: &p_src,
            local_len,
        };
        let dst_layout = LocalLayout {
            local_ranges: &local,
            shape_memory: p_dst.permute(shape),
            permutation: &p_dst,
            local_len,
        };
        let src_offsets = reference_region_offsets(&local, &shape, &p_src, &region);
        let dst_offsets =
            reference_region_offsets(&local, &dst_layout.shape_memory, &p_dst, &region);
        let extra_count = 2usize;
        let source: Vec<usize> = (1..=local_len * extra_count).collect();
        let mut expected = vec![usize::MAX; local_len * extra_count];
        for b in 0..extra_count {
            for (&so, &doff) in src_offsets.iter().zip(&dst_offsets) {
                expected[b * local_len + doff] = source[b * local_len + so];
            }
        }
        let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();
        let mut dst = vec![usize::MAX; local_len * extra_count];
        let region_ar = axis_ranges(&region);
        copy_self_region_regions(
            (&src_layout, &region_ar),
            &source,
            (&dst_layout, &region_ar),
            &mut dst,
            extra_count,
            &mut exec,
        );
        assert_eq!(dst, expected);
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
            let peers = TestPeers::from_regions([(region.clone(), region)]);
            assert_eq!(peers.segments[0].send_len, offsets.len());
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
                    let identity = [0, 1, 2];
                    transfer_region_regions::<_, 3, true>(
                        &peers.segments,
                        &peers.send,
                        skip,
                        None,
                        &layout,
                        &identity,
                        batch,
                        &source,
                        &mut packed,
                        &mut Serial,
                    );
                    transfer_region_regions::<_, 3, false>(
                        &peers.segments,
                        &peers.receive,
                        skip,
                        None,
                        &layout,
                        &identity,
                        batch,
                        &received,
                        &mut storage,
                        &mut Serial,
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

    let perms = all_permutations::<3>();
    for src_perm in &perms {
        let src_layout = LocalLayout {
            local_ranges: &local_ranges,
            shape_memory: src_perm.permute(logical_shape),
            permutation: src_perm,
            local_len,
        };
        let src_offs =
            reference_region_offsets(&local_ranges, &src_layout.shape_memory, src_perm, &region);
        for dst_perm in &perms {
            let dst_layout = LocalLayout {
                local_ranges: &local_ranges,
                shape_memory: dst_perm.permute(logical_shape),
                permutation: dst_perm,
                local_len,
            };
            let dst_offs = reference_region_offsets(
                &local_ranges,
                &dst_layout.shape_memory,
                dst_perm,
                &region,
            );
            for extra_count in [1usize, 3] {
                let source: Vec<u32> =
                    (0..u32::try_from(local_len * extra_count).unwrap()).collect();
                let mut destination = vec![u32::MAX; local_len * extra_count];
                let mut expected = destination.clone();
                for e in 0..extra_count {
                    for (&so, &doff) in src_offs.iter().zip(&dst_offs) {
                        expected[e * local_len + doff] = source[e * local_len + so];
                    }
                }
                copy_self_region_regions(
                    (&src_layout, &axis_ranges(&region)),
                    &source,
                    (&dst_layout, &axis_ranges(&region)),
                    &mut destination,
                    extra_count,
                    &mut Serial,
                );
                assert_eq!(destination, expected);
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
    let peers = TestPeers::from_regions([(region.clone(), region)]);
    assert_eq!(peers.segments[0].send_len, 2);
    let storage = vec![(); huge];
    let mut send_buffer = vec![(); 2];
    transfer_region_regions::<_, 3, true>(
        &peers.segments,
        &peers.send,
        None,
        None,
        &layout,
        &[0, 1, 2],
        1,
        &storage,
        &mut send_buffer,
        &mut Serial,
    );
}

/// Peers whose send and receive segments are identical, in rank and coordinate order.
/// Each tuple is `(spatial_count, spatial_displacement)`.
fn count_test_peers(segments: &[(usize, usize)]) -> Vec<PeerSegment> {
    segments
        .iter()
        .enumerate()
        .map(|(index, &(count, displacement))| PeerSegment {
            rank: index,
            coordinate: index,
            send_len: count,
            receive_len: count,
            send_displacement: displacement,
            receive_displacement: displacement,
        })
        .collect()
}

/// Keeps the boundary value on one direction and zeroes the other.
fn zero_direction(peers: &mut [PeerSegment], send_side: bool) {
    for peer in peers {
        if send_side {
            peer.receive_len = 0;
            peer.receive_displacement = 0;
        } else {
            peer.send_len = 0;
            peer.send_displacement = 0;
        }
    }
}

/// Runs `prepare_exchange_counts` into fresh storage after the requirements, with the last peer
/// as the self peer and the requirements as the storage lengths.
fn prepare_counts(
    peers: &[PeerSegment],
    batch: usize,
    coordinate_extent: usize,
    mode: CommunicationMode,
) -> Result<ExchangeCounts, TransposeError> {
    let requirements = workspace_requirements_for_peers(peers, batch, mode)?;
    let key = ExchangeKey {
        extra_count: batch,
        source_len: requirements.send_len,
        destination_len: requirements.receive_len,
    };
    let mut counts = ExchangeCounts::default();
    prepare_exchange_counts(
        peers,
        key,
        coordinate_extent,
        mode,
        peers.len() - 1,
        requirements,
        &mut counts,
    )?;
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

fn assert_requirements(
    peers: &[PeerSegment],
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

fn assert_prepared_err(
    peers: &[PeerSegment],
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

/// Alltoallv moves the self peer's data by the direct copy, so its counts end zeroed.
fn assert_exchange_mode(
    counts: &ExchangeCounts,
    mode: CommunicationMode,
    expected_counts: &[usize],
    expected_disps: &[usize],
) {
    let mut expected = count_values(expected_counts);
    let disps = if mode == CommunicationMode::AllToAllv {
        *expected.last_mut().unwrap() = 0;
        count_values(expected_disps)
    } else {
        Vec::new()
    };
    assert_eq!(counts.send_counts, expected);
    assert_eq!(counts.receive_counts, expected);
    assert_eq!(counts.send_displacements, disps);
    assert_eq!(counts.receive_displacements, disps);
}

fn assert_count_overflow(peers: &[PeerSegment], batch: usize, mode: CommunicationMode) {
    assert_requirements(peers, batch, mode, Err(TransposeError::CountOverflow));
    assert_prepared_err(
        peers,
        batch,
        peers.len(),
        mode,
        TransposeError::CountOverflow,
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
        assert_exchange_mode(&prepared, mode, &[count, count], &[0, count]);
    }
}

#[test]
fn reused_exchange_counts_hold_only_the_latest_exchange() {
    let mut counts = ExchangeCounts::default();
    let peers = count_test_peers(&[(2, 0), (3, 2)]);
    let requirements = TransposeWorkspaceRequirements {
        send_len: 5,
        receive_len: 5,
    };
    let key = |len| ExchangeKey {
        extra_count: 1,
        source_len: len,
        destination_len: len,
    };
    prepare_exchange_counts(
        &peers,
        key(5),
        2,
        CommunicationMode::AllToAllv,
        1,
        requirements,
        &mut counts,
    )
    .unwrap();
    let peers = count_test_peers(&[(4, 0)]);
    let requirements = TransposeWorkspaceRequirements {
        send_len: 4,
        receive_len: 4,
    };
    prepare_exchange_counts(
        &peers,
        key(4),
        1,
        CommunicationMode::PointToPoint,
        0,
        requirements,
        &mut counts,
    )
    .unwrap();
    assert_exchange_mode(&counts, CommunicationMode::PointToPoint, &[4], &[0]);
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
    assert_exchange_mode(
        &prepared,
        CommunicationMode::PointToPoint,
        &[count, count, count],
        &[],
    );
    assert_count_overflow(&peers, 1, CommunicationMode::AllToAllv);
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
        assert_exchange_mode(&prepared, mode, &[maximum], &[0]);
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
            assert_count_overflow(&count_test_peers(segments), batch, mode);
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
        assert_exchange_mode(&prepared, mode, &[0], &[0]);
    }
}

#[test]
fn count_limits_check_send_and_receive_independently() {
    let above_maximum = usize::try_from(Count::MAX).unwrap() + 1;
    let half = usize::MAX / 2 + 1;

    for mode in both_modes() {
        for send_side in [true, false] {
            for (segments, batch) in [(&[(half, 0)][..], 2usize), (&[(above_maximum, 0)], 1)] {
                let mut peers = count_test_peers(segments);
                zero_direction(&mut peers, send_side);
                assert_count_overflow(&peers, batch, mode);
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
        for (rank, coord) in [(usize::MAX, 0), (1, 0), (0, 1)] {
            let mut peers = count_test_peers(&[(1, 0)]);
            peers[0].rank = rank;
            peers[0].coordinate = coord;
            assert_requirements(&peers, 1, mode, Ok((1, 1)));
            assert_prepared_err(&peers, 1, 1, mode, TransposeError::PreparationFailed);
        }
    }
}

#[test]
fn checked_count_and_partition_count_boundaries() {
    use TransposeError::{CountOverflow, PreparationFailed};
    let maximum = usize::try_from(Count::MAX).unwrap();
    let above_maximum = maximum + 1;

    for mode in both_modes() {
        // Only Alltoallv passes the displacement to MPI.
        let wide = |ok| {
            if mode == CommunicationMode::AllToAllv {
                Err(CountOverflow)
            } else {
                ok
            }
        };
        let requirements = |segments: &[(usize, usize)]| {
            workspace_requirements_for_peers(&count_test_peers(segments), 1, mode)
                .map(|req| (req.send_len, req.receive_len))
        };
        assert_eq!(requirements(&[(maximum, 0)]), Ok((maximum, maximum)));
        assert_eq!(requirements(&[(above_maximum, 0)]), Err(CountOverflow));
        assert_eq!(requirements(&[(0, above_maximum)]), wide(Ok((0, 0))));
        assert_eq!(requirements(&[(1, usize::MAX)]), Err(CountOverflow));
        assert_eq!(
            requirements(&[(1, 0), (maximum, 1)]),
            Ok((above_maximum, above_maximum))
        );

        // Each partition must end inside the requirements, which sum the counts.
        let prepared = |segments: &[(usize, usize)]| {
            let peers = count_test_peers(segments);
            prepare_counts(&peers, 1, peers.len(), mode).map(|_| ())
        };
        for (segments, want) in [
            (&[(maximum, 0)][..], Ok(())),
            (&[(1, 0), (maximum, 1)], Ok(())),
            (&[(1, 0), (maximum, 2)], Err(PreparationFailed)),
            (&[(1, 1)], Err(PreparationFailed)),
            (&[(0, 0)], Ok(())),
            (&[(0, maximum)], Err(PreparationFailed)),
            (
                &[(0, above_maximum)],
                if mode == CommunicationMode::AllToAllv {
                    Err(CountOverflow)
                } else {
                    Err(PreparationFailed)
                },
            ),
            (&[(1, usize::MAX)], Err(CountOverflow)),
        ] {
            assert_eq!(prepared(segments), want, "{segments:?}");
        }
    }
}

fn make_3d_walk(
    ranges: &[Range<usize>; 3],
    shape: [usize; 3],
    perm: &AxisPermutation<3>,
    region: &[Range<usize>; 3],
) -> RegionWalk<3> {
    let layout = LocalLayout {
        local_ranges: ranges,
        shape_memory: perm.permute(shape),
        permutation: perm,
        local_len: shape.iter().product(),
    };
    region_walk(&layout, &axis_ranges(region)).unwrap()
}

#[test]
fn copy_2d_oblivious_recursive_extents_match_reference() {
    // Extents > 16 on all three axes force recursive divide-and-conquer
    // splits across all 3D payload paths and all 3D self-region between paths.
    let perms = all_permutations::<3>();
    let local_ranges = [3..23, 5..24, 2..20];
    let region = [5..22, 6..23, 3..20]; // extents [17, 17, 17] (> RECURSION_BASE=16)
    let local_shape_logical = [20usize, 19, 18];
    let local_len: usize = local_shape_logical.iter().product();
    let region_len = region_spatial_len(&axis_ranges(&region)).unwrap();

    for src_perm in &perms {
        let src_mem = src_perm.permute(local_shape_logical);
        let src_walk = make_3d_walk(&local_ranges, local_shape_logical, src_perm, &region);
        let mut src_storage = vec![0usize; local_len];
        for i0 in 0..local_shape_logical[0] {
            for i1 in 0..local_shape_logical[1] {
                for i2 in 0..local_shape_logical[2] {
                    let off =
                        column_major_offset(&src_mem, &src_perm.permute([i0, i1, i2])).unwrap();
                    src_storage[off] = i0 * 10_000 + i1 * 100 + i2 + 1;
                }
            }
        }

        // Pack into payload and compare every element against column-major region index.
        let mut payload = vec![0usize; region_len];
        copy_region_payload::<usize, 3, true>(&src_walk, &src_storage, &mut payload);
        for (linear, &got) in payload.iter().enumerate() {
            let g = column_major_region_index(&region, linear);
            let l: [usize; 3] = std::array::from_fn(|a| g[a] - local_ranges[a].start);
            assert_eq!(
                got,
                l[0] * 10_000 + l[1] * 100 + l[2] + 1,
                "pack mismatch for perm {:?}",
                src_perm.axes()
            );
        }

        for dst_perm in &perms {
            let dst_mem = dst_perm.permute(local_shape_logical);
            let dst_walk = make_3d_walk(&local_ranges, local_shape_logical, dst_perm, &region);
            let mut unpacked = vec![usize::MAX; local_len];
            copy_region_payload::<usize, 3, false>(&dst_walk, &payload, &mut unpacked);
            let mut direct = vec![usize::MAX; local_len];
            copy_region_between(&src_walk, &dst_walk, &src_storage, &mut direct);
            assert_eq!(
                unpacked,
                direct,
                "unpack vs between mismatch for {:?} -> {:?}",
                src_perm.axes(),
                dst_perm.axes()
            );
            for linear in 0..region_len {
                let g = column_major_region_index(&region, linear);
                let l: [usize; 3] = std::array::from_fn(|a| g[a] - local_ranges[a].start);
                let off = column_major_offset(&dst_mem, &dst_perm.permute(l)).unwrap();
                assert_eq!(direct[off], l[0] * 10_000 + l[1] * 100 + l[2] + 1);
            }
        }
    }

    // Extent-1 axis causing two unit strides hits the contiguous copy_run guard.
    let thin_ranges = [0..1, 0..19, 0..18];
    let thin_shape = [1usize, 19, 18];
    let thin_len = 19 * 18;
    let p0 = AxisPermutation::new([0, 1, 2]).unwrap();
    let p1 = AxisPermutation::new([0, 2, 1]).unwrap();
    let (m0, m1) = (p0.permute(thin_shape), p1.permute(thin_shape));
    let w0 = make_3d_walk(&thin_ranges, thin_shape, &p0, &thin_ranges);
    let w1 = make_3d_walk(&thin_ranges, thin_shape, &p1, &thin_ranges);
    assert_eq!((w0.run_stride, w1.run_stride), (1, 1));
    let mut src_thin = vec![0usize; thin_len];
    for y in 0..19 {
        for z in 0..18 {
            src_thin[column_major_offset(&m0, &p0.permute([0, y, z])).unwrap()] = y * 100 + z + 1;
        }
    }
    let mut dst_thin = vec![0usize; thin_len];
    copy_region_between(&w0, &w1, &src_thin, &mut dst_thin);
    for y in 0..19 {
        for z in 0..18 {
            assert_eq!(
                dst_thin[column_major_offset(&m1, &p1.permute([0, y, z])).unwrap()],
                y * 100 + z + 1
            );
        }
    }

    let r2 = [0..19, 0..23];
    let (p2_id, p2_tr) = (
        AxisPermutation::identity(),
        AxisPermutation::new([1, 0]).unwrap(),
    );
    let w2_id = region_walk(
        &LocalLayout {
            local_ranges: &r2,
            shape_memory: [19, 23],
            permutation: &p2_id,
            local_len: 19 * 23,
        },
        &axis_ranges(&r2),
    )
    .unwrap();
    let w2_tr = region_walk(
        &LocalLayout {
            local_ranges: &r2,
            shape_memory: [23, 19],
            permutation: &p2_tr,
            local_len: 19 * 23,
        },
        &axis_ranges(&r2),
    )
    .unwrap();
    let src2: Vec<usize> = (1..=19 * 23).collect();
    let (mut packed2, mut unpacked2, mut between2) =
        (vec![0; 19 * 23], vec![0; 19 * 23], vec![0; 19 * 23]);
    copy_region_payload::<usize, 2, true>(&w2_tr, &src2, &mut packed2);
    copy_region_payload::<usize, 2, false>(&w2_tr, &packed2, &mut unpacked2);
    copy_region_between(&w2_tr, &w2_id, &src2, &mut between2);
    assert_eq!(unpacked2, src2);
    assert_eq!(between2, packed2);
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
    let walk = |axes: [usize; 3]| {
        make_3d_walk(
            &ranges,
            shape,
            &AxisPermutation::new(axes).unwrap(),
            &ranges,
        )
    };
    let (w_src, w_dst, w_y, w_z) = (
        walk([1, 0, 2]),
        walk([0, 2, 1]),
        walk([1, 2, 0]),
        walk([2, 0, 1]),
    );
    assert!(w_src.run_stride > 1 && w_src.stride[1] == 1);
    assert_eq!(w_dst.run_stride, 1);
    assert!(w_y.run_stride > 1 && w_y.stride[1] == 1);
    assert!(w_z.run_stride > 1 && w_z.stride[2] == 1);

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
    let requirements = TransposeWorkspaceRequirements {
        send_len: 10,
        receive_len: 10,
    };
    let key = ExchangeKey {
        extra_count: 2,
        source_len: 10,
        destination_len: 10,
    };
    prepare_exchange_counts(
        &peers,
        key,
        2,
        CommunicationMode::AllToAllv,
        1,
        requirements,
        &mut counts,
    )
    .unwrap();
    counts.validated = Some(key);

    // A failure after the reset (peer coordinate 1 >= coordinate_extent 1) must
    // clear `validated` automatically without requiring a manual reset.
    assert_eq!(
        prepare_exchange_counts(
            &peers,
            key,
            1,
            CommunicationMode::AllToAllv,
            1,
            requirements,
            &mut counts,
        ),
        Err(TransposeError::PreparationFailed)
    );
    assert_eq!(counts.validated, None);
}

#[test]
fn permuted_wire_order_matches_logical_transfer_across_all_3d_pairs() {
    let perms = all_permutations::<3>();
    let src_ranges = [2..9, 1..7, 3..11];
    let dst_ranges = [0..8, 1..9, 2..10];
    let region = [3..8, 2..6, 4..9];
    let (src_shape, dst_shape) = ([7, 6, 8], [8, 8, 8]);
    let (src_len, dst_len, payload_len) = (7 * 6 * 8, 8 * 8 * 8, 5 * 4 * 5);
    let src_data: Vec<usize> = (1..=src_len).collect();

    for p_src in &perms {
        let src_layout = LocalLayout {
            local_ranges: &src_ranges,
            shape_memory: p_src.permute(src_shape),
            permutation: p_src,
            local_len: src_len,
        };
        let src_offsets =
            reference_region_offsets(&src_ranges, &src_layout.shape_memory, p_src, &region);
        for p_dst in &perms {
            let dst_layout = LocalLayout {
                local_ranges: &dst_ranges,
                shape_memory: p_dst.permute(dst_shape),
                permutation: p_dst,
                local_len: dst_len,
            };
            let dst_offsets =
                reference_region_offsets(&dst_ranges, &dst_layout.shape_memory, p_dst, &region);
            let mut expected = vec![0usize; dst_len];
            for (&so, &doff) in src_offsets.iter().zip(&dst_offsets) {
                expected[doff] = src_data[so];
            }

            let wire_perm = choose_wire_permutation(p_src, p_dst);
            let w_src =
                permuted_region_walk(&src_layout, &axis_ranges(&region), &wire_perm).unwrap();
            let w_dst =
                permuted_region_walk(&dst_layout, &axis_ranges(&region), &wire_perm).unwrap();
            assert!(
                w_src.run_stride == 1 || w_dst.run_stride == 1,
                "expected contiguous pack or unpack for {:?} -> {:?}",
                p_src.axes(),
                p_dst.axes()
            );
            let peers = TestPeers::from_regions([(region.clone(), region.clone())]);
            let mut payload = vec![usize::MAX; payload_len];
            let mut actual = vec![0usize; dst_len];
            transfer_region_regions::<_, 3, true>(
                &peers.segments,
                &peers.send,
                None,
                None,
                &src_layout,
                &wire_perm,
                1,
                &src_data,
                &mut payload,
                &mut Serial,
            );
            transfer_region_regions::<_, 3, false>(
                &peers.segments,
                &peers.receive,
                None,
                None,
                &dst_layout,
                &wire_perm,
                1,
                &payload,
                &mut actual,
                &mut Serial,
            );
            assert_eq!(
                actual,
                expected,
                "mismatch for {:?} -> {:?}",
                p_src.axes(),
                p_dst.axes()
            );
        }
    }
}

/// The execution descriptor of the iterator chain that `execute_descriptor_word` replaced: the
/// head words, the plan descriptor, each extra shape with its rank, the element size and
/// alignment, then each type name's byte length and bytes packed eight per little-endian word.
fn reference_execute_descriptor(
    operation: u64,
    (n, m): (usize, usize),
    plan: &[u64],
    extras: [&[usize]; 2],
    (size, align): (usize, usize),
    names: [&str; 2],
) -> Vec<u64> {
    let mut words = vec![DESCRIPTOR_SCHEMA, operation, n as u64, m as u64];
    words.extend_from_slice(plan);
    for extra in extras {
        words.push(extra.len() as u64);
        words.extend(extra.iter().map(|&extent| extent as u64));
    }
    words.extend([size as u64, align as u64]);
    for name in names {
        words.push(name.len() as u64);
        words.extend(name.as_bytes().chunks(8).map(|bytes| {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(word)
        }));
    }
    words
}

#[test]
fn execute_descriptor_words_match_the_reference_layout() {
    let plan: Vec<u64> = (100..130).collect();
    let names = [
        "",
        "u8",
        "f64sssss",
        "num_complex::Complex<f64>",
        "a::b::C<0123456789abcdef>",
    ];
    for plan in [&plan[..0], &plan[..1], &plan[..]] {
        for extras in [
            [&[][..], &[][..]],
            [&[3, 4][..], &[5][..]],
            [&[7; 9][..], &[0][..]],
        ] {
            for element in names {
                for output in names {
                    let len = transpose_kernel::execute_descriptor_len(
                        plan.len(),
                        extras[0].len(),
                        extras[1].len(),
                        element.len(),
                        output.len(),
                    );
                    let words: Vec<u64> = (0..len)
                        .map(|index| {
                            transpose_kernel::execute_descriptor_word(
                                index,
                                0x10004,
                                3,
                                2,
                                plan,
                                extras[0],
                                extras[1],
                                16,
                                8,
                                element.as_bytes(),
                                output.as_bytes(),
                            )
                        })
                        .collect();
                    let expected = reference_execute_descriptor(
                        0x10004,
                        (3, 2),
                        plan,
                        extras,
                        (16, 8),
                        [element, output],
                    );
                    assert_eq!(words, expected, "{element:?} {output:?} {extras:?}");
                    assert_eq!(
                        transpose_kernel::execute_header(0x10004, 3, 2, len),
                        [DESCRIPTOR_SCHEMA, 0x10004, 3, 2, expected.len() as u64]
                    );
                }
            }
        }
    }
}

/// Two-dimensional plans over every rank of the world, decomposing axis 0 into axis 1.
fn world_plans(
    world: &mpi::topology::SimpleCommunicator,
) -> ([Arc<Pencil<2, 1>>; 2], [TransposePlanCore<2, 1>; 2]) {
    let topology = crate::MpiTopology::<1>::new(world, [world.size() as usize]).unwrap();
    let source = Pencil::new(Arc::clone(&topology), [6, 8], [0]).unwrap();
    let destination = Pencil::new(topology, [6, 8], [1]).unwrap();
    let core =
        |mode| TransposePlanCore::new(Arc::clone(&source), Arc::clone(&destination), mode).unwrap();
    let cores = [
        core(CommunicationMode::AllToAllv),
        core(CommunicationMode::PointToPoint),
    ];
    ([source, destination], cores)
}

fn cached_key<const N: usize, const M: usize>(
    core: &TransposePlanCore<N, M>,
) -> Option<ExchangeKey> {
    core.counts.lock().unwrap().validated
}

/// Each peer's send and receive counts for `extra` elements per point; Alltoallv zeroes the self
/// counts.
fn assert_counts(core: &TransposePlanCore<2, 1>, counts: &ExchangeCounts, extra: usize) {
    let self_rank = core.segments[core.self_peer_index].rank;
    for peer in &core.segments {
        let zeroed = core.mode == CommunicationMode::AllToAllv && peer.rank == self_rank;
        let scaled = |len: usize| if zeroed { 0 } else { (len * extra) as Count };
        assert_eq!(counts.send_counts[peer.rank], scaled(peer.send_len));
        assert_eq!(counts.receive_counts[peer.rank], scaled(peer.receive_len));
    }
}

/// The peer table of a plan: peer `j` has rank and coordinate `j`, this rank's source box
/// intersected with peer `j`'s destination box and the converse, their sizes and their prefix sums
/// in coordinate order; the workspace lengths are the local lengths times the extra count.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn plan_peers_follow_the_regions() {
    let universe = mpi::initialize().unwrap();
    let ([source, destination], cores) = world_plans(&universe.world());
    let pairs = |ranges: [Range<usize>; 2]| ranges.map(|range| (range.start, range.end));
    let inter = |a: [(usize, usize); 2], b: [(usize, usize); 2]| {
        std::array::from_fn::<_, 2, _>(|axis| {
            let start = a[axis].0.max(b[axis].0);
            (start, a[axis].1.min(b[axis].1).max(start))
        })
    };
    let size = |region: [(usize, usize); 2]| region.iter().map(|(s, e)| e - s).product::<usize>();
    let stored = |region: &[AxisRange; 2]| region.map(|range| (range.start, range.end));
    for core in cores {
        assert_eq!(core.segments.len(), universe.world().size() as usize);
        let (mut send_displacement, mut receive_displacement) = (0, 0);
        for (j, peer) in core.segments.iter().enumerate() {
            let send = inter(
                pairs(source.local_ranges().clone()),
                pairs(destination.ranges_at([j]).unwrap()),
            );
            let receive = inter(
                pairs(source.ranges_at([j]).unwrap()),
                pairs(destination.local_ranges().clone()),
            );
            assert_eq!(stored(&core.send_regions()[j]), send);
            assert_eq!(stored(&core.receive_regions()[j]), receive);
            assert_eq!((peer.rank, peer.coordinate), (j, j));
            assert_eq!(
                (peer.send_len, peer.receive_len),
                (size(send), size(receive))
            );
            assert_eq!(
                (peer.send_displacement, peer.receive_displacement),
                (send_displacement, receive_displacement)
            );
            send_displacement += size(send);
            receive_displacement += size(receive);
        }
        assert_eq!(
            (send_displacement, receive_displacement),
            (source.local_len(), destination.local_len())
        );
        let requirements = core
            .workspace_requirements(&ExtraShape::new([3]).unwrap())
            .unwrap();
        assert_eq!(
            (requirements.send_len, requirements.receive_len),
            (source.local_len() * 3, destination.local_len() * 3)
        );
    }
}

/// `prepare_common` on one plan: exact requirements and per-rank counts, the workspace check, a
/// cache hit, and the cached key after hits, early errors and errors after the reset.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn prepare_common_counts_checks_and_cache() {
    let universe = mpi::initialize().unwrap();
    let ([source, destination], cores) = world_plans(&universe.world());
    for mut core in cores {
        let check = core.mode == CommunicationMode::AllToAllv;
        let extra = ExtraShape::new([3]).unwrap();
        let (src, dst) = (source.local_len() * 3, destination.local_len() * 3);
        let key = ExchangeKey {
            extra_count: 3,
            source_len: src,
            destination_len: dst,
        };
        let full = TransposeWorkspace::from_vecs(vec![0u8; src], vec![0u8; dst]);
        assert_eq!(cached_key(&core), None);
        {
            let prepared = core.prepare_common(&extra, src, dst, &full).unwrap();
            assert_eq!(
                (
                    prepared.requirements.send_len,
                    prepared.requirements.receive_len
                ),
                (src, dst)
            );
            let counts = &prepared.counts;
            assert_counts(&core, counts, 3);
            for peer in &core.segments {
                if check {
                    assert_eq!(
                        counts.send_displacements[peer.rank],
                        (peer.send_displacement * 3) as Count
                    );
                    assert_eq!(
                        counts.receive_displacements[peer.rank],
                        (peer.receive_displacement * 3) as Count
                    );
                } else {
                    assert!(counts.send_displacements.is_empty());
                }
            }
        }
        assert_eq!(cached_key(&core), Some(key));

        // A hit checks only the workspace and keeps the key, also when the workspace is short.
        let short = |send: usize, receive: usize| {
            TransposeWorkspace::from_vecs(vec![0u8; send], vec![0u8; receive])
        };
        let too_small = |send_len, receive_len| TransposeError::WorkspaceTooSmall {
            send_required: src,
            send_len,
            receive_required: dst,
            receive_len,
        };
        assert!(core.prepare_common(&extra, src, dst, &full).is_ok());
        if src > 0 {
            let err = core
                .prepare_common(&extra, src, dst, &short(src - 1, dst))
                .unwrap_err();
            assert_eq!(err, too_small(src - 1, dst));
        }
        if dst > 0 {
            let err = core
                .prepare_common(&extra, src, dst, &short(src, dst - 1))
                .unwrap_err();
            assert_eq!(err, too_small(src, dst - 1));
        }
        assert_eq!(cached_key(&core), Some(key));

        // A miss whose workspace check fails keeps the key.
        let two = ExtraShape::new([2]).unwrap();
        let (src2, dst2) = (source.local_len() * 2, destination.local_len() * 2);
        if src2 > 0 {
            let err = core
                .prepare_common(&two, src2, dst2, &short(src2 - 1, dst2))
                .unwrap_err();
            assert!(matches!(err, TransposeError::WorkspaceTooSmall { .. }));
        }
        assert_eq!(cached_key(&core), Some(key));

        // A miss whose counts overflow fails before the reset and keeps the key and the counts.
        let vectors = |core: &TransposePlanCore<2, 1>| {
            let counts = core.counts.lock().unwrap();
            [
                counts.send_counts.clone(),
                counts.receive_counts.clone(),
                counts.send_displacements.clone(),
                counts.receive_displacements.clone(),
            ]
        };
        let before = vectors(&core);
        let huge = ExtraShape::new([usize::MAX]).unwrap();
        assert_eq!(
            core.prepare_common(&huge, src, dst, &full).unwrap_err(),
            TransposeError::CountOverflow
        );
        assert_eq!(cached_key(&core), Some(key));
        assert_eq!(vectors(&core), before);

        // Storage lengths that are not the requirements fail after the reset, which clears the key.
        let wide = short(src + 3, dst);
        assert_eq!(
            core.prepare_common(&extra, src + 3, dst, &wide)
                .unwrap_err(),
            TransposeError::PreparationFailed
        );
        assert_eq!(cached_key(&core), None);

        // Two peers on one rank make a count vector miss a rank.
        if core.segments.len() > 1 {
            let saved = core.segments[1].rank;
            core.segments[1].rank = core.segments[0].rank;
            assert_eq!(
                core.prepare_common(&extra, src, dst, &full).unwrap_err(),
                TransposeError::PreparationFailed
            );
            core.segments[1].rank = saved;
        }
        // A send region outside the local box fails the region check.
        let saved = core.regions[0];
        let width = source.global_shape()[0];
        core.regions[0] = saved.map(|range| AxisRange {
            start: range.start + width,
            end: range.end + width,
        });
        if core.segments[0].send_len > 0 {
            assert_eq!(
                core.prepare_common(&extra, src, dst, &full).unwrap_err(),
                TransposeError::PreparationFailed
            );
            assert_eq!(cached_key(&core), None);
        }
        core.regions[0] = saved;
        assert!(core.prepare_common(&extra, src, dst, &full).is_ok());
        assert_eq!(cached_key(&core), Some(key));
    }
}

/// `prepare_execution`: the source layout, the destination layout and the extra shapes are
/// checked in that order before `prepare_common`.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn prepare_execution_checks_layouts_in_order() {
    let universe = mpi::initialize().unwrap();
    let ([source, destination], cores) = world_plans(&universe.world());
    let extra = ExtraShape::new([2]).unwrap();
    let wide = ExtraShape::new([2, 1]).unwrap();
    let array = |pencil: &Arc<Pencil<2, 1>>, extra: &ExtraShape| {
        crate::PencilArray::from_elem(Arc::clone(pencil), extra.clone(), 0u8).unwrap()
    };
    for core in cores {
        let req = core.workspace_requirements(&extra).unwrap();
        let ws = TransposeWorkspace::from_vecs(vec![0u8; req.send_len], vec![0u8; req.receive_len]);
        let (src, mut dst) = (array(&source, &extra), array(&destination, &extra));
        let (mut wrong_src, wrong_dst) = (array(&destination, &extra), array(&source, &extra));
        let run = |s: &crate::PencilArray<u8, 2, 1>, d: &mut crate::PencilArray<u8, 2, 1>| {
            core.prepare_execution(&s.view(), &d.view_mut(), &ws)
                .map(|prepared| prepared.requirements)
        };
        assert_eq!(run(&src, &mut dst), Ok(req));
        assert_eq!(
            run(&wrong_src, &mut dst),
            Err(TransposeError::SourceLayoutMismatch)
        );
        let mut wrong = wrong_dst;
        assert_eq!(
            run(&src, &mut wrong),
            Err(TransposeError::DestinationLayoutMismatch)
        );
        assert_eq!(
            run(&wrong_src, &mut wrong),
            Err(TransposeError::SourceLayoutMismatch)
        );
        let mut wide_dst = array(&destination, &wide);
        assert_eq!(
            run(&src, &mut wide_dst),
            Err(TransposeError::ExtraShapeMismatch)
        );
        wrong_src = array(&destination, &wide);
        assert_eq!(
            run(&wrong_src, &mut wide_dst),
            Err(TransposeError::SourceLayoutMismatch)
        );
        let empty = TransposeWorkspace::<u8>::from_vecs(Vec::new(), Vec::new());
        let result = core
            .prepare_execution(&src.view(), &dst.view_mut(), &empty)
            .map(|prepared| prepared.requirements);
        if req.send_len + req.receive_len > 0 {
            assert!(matches!(
                result,
                Err(TransposeError::WorkspaceTooSmall { .. })
            ));
        }
        // Another extra shape misses the cached key and refills the counts.
        let three = ExtraShape::new([3]).unwrap();
        let req3 = core.workspace_requirements(&three).unwrap();
        let ws3 =
            TransposeWorkspace::from_vecs(vec![0u8; req3.send_len], vec![0u8; req3.receive_len]);
        let (src3, mut dst3) = (array(&source, &three), array(&destination, &three));
        let prepared = core
            .prepare_execution(&src3.view(), &dst3.view_mut(), &ws3)
            .unwrap();
        assert_eq!(prepared.requirements, req3);
        assert_counts(&core, &prepared.counts, 3);
    }
}

/// `prepare_in_place`: a poisoned array, then the active layout, then the registered
/// destination, before `prepare_common` on both layouts' storage lengths.
#[test]
#[ignore = "run in an isolated MPI test process"]
fn prepare_in_place_checks_state_and_layouts() {
    let universe = mpi::initialize().unwrap();
    let ([source, destination], cores) = world_plans(&universe.world());
    let extra = ExtraShape::new([2]).unwrap();
    let many = |pencils: Vec<&Arc<Pencil<2, 1>>>, active| {
        let pencils: Vec<_> = pencils.into_iter().map(Arc::clone).collect();
        ManyPencilArray::from_elem(pencils, active, extra.clone(), 0u8).unwrap()
    };
    for core in cores {
        let req = core.workspace_requirements(&extra).unwrap();
        let ws = TransposeWorkspace::from_vecs(vec![0u8; req.send_len], vec![0u8; req.receive_len]);
        let run = |array: &ManyPencilArray<u8, 2, 1>| {
            core.prepare_in_place(array, &ws)
                .map(|prepared| (prepared.destination_index, prepared.exchange.requirements))
        };
        assert_eq!(run(&many(vec![&source, &destination], 0)), Ok((1, req)));
        assert_eq!(run(&many(vec![&destination, &source], 1)), Ok((0, req)));
        assert_eq!(
            run(&many(vec![&source, &destination], 1)),
            Err(TransposeError::SourceLayoutMismatch)
        );
        assert_eq!(
            run(&many(vec![&source], 0)),
            Err(TransposeError::DestinationLayoutMismatch)
        );
        assert_eq!(
            run(&many(vec![&destination], 0)),
            Err(TransposeError::SourceLayoutMismatch)
        );
        let mut poisoned = many(vec![&source, &destination], 0);
        // The write guard ends without a commit: the array stays poisoned.
        let _ = poisoned.begin_in_place_write().unwrap();
        assert_eq!(
            run(&poisoned),
            Err(TransposeError::Array(ArrayError::Poisoned))
        );
        // Another extra shape misses the cached key and refills the counts; the hit after it checks
        // the workspace.
        let three = ExtraShape::new([3]).unwrap();
        let req3 = core.workspace_requirements(&three).unwrap();
        let ws3 =
            TransposeWorkspace::from_vecs(vec![0u8; req3.send_len], vec![0u8; req3.receive_len]);
        let array3 = ManyPencilArray::from_elem(
            vec![Arc::clone(&source), Arc::clone(&destination)],
            0,
            three,
            0u8,
        )
        .unwrap();
        {
            let prepared = core.prepare_in_place(&array3, &ws3).unwrap();
            assert_eq!(prepared.exchange.requirements, req3);
            assert_counts(&core, &prepared.exchange.counts, 3);
        }
        let empty = TransposeWorkspace::<u8>::from_vecs(Vec::new(), Vec::new());
        if req3.send_len + req3.receive_len > 0 {
            assert!(matches!(
                core.prepare_in_place(&array3, &empty).map(|_| ()),
                Err(TransposeError::WorkspaceTooSmall { .. })
            ));
        }
    }
}

/// `transfer_region_regions` and `copy_self_region_regions`: distinct send/receive displacements,
/// `extra_count = 0`, empty peer skipping, `skip_self`, `packed_self`, and both `Serial` and
/// `Exec<'_>` (multi-batch and single-batch parallel slab-split).
#[test]
fn transfer_region_segments_skip_packed_self_and_parallel_unpack() {
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();

    // 4 peers where peer 0 has send_len != receive_len so peer 1 (self) has distinct
    // send_displacement (6) and receive_displacement (12), peer 2 is empty, and peer 3 is non-self.
    let src_local = [0..5, 0..6]; // local_len = 30
    let dst_local = [0..5, 0..6]; // local_len = 30
    let perm_src = AxisPermutation::identity();
    let perm_dst = AxisPermutation::new([1, 0]).unwrap();
    let src_layout = LocalLayout {
        local_ranges: &src_local,
        shape_memory: [5, 6],
        permutation: &perm_src,
        local_len: 30,
    };
    let dst_layout = LocalLayout {
        local_ranges: &dst_local,
        shape_memory: perm_dst.permute([5, 6]),
        permutation: &perm_dst,
        local_len: 30,
    };
    let wire_perm = [1, 0];
    // Peer 0 has send_len != receive_len so peer 1 (self) has distinct send_disp (6) and recv_disp (12).
    let peers = TestPeers::from_regions([
        ([0..2, 0..3], [0..3, 0..4]), // peer 0: send 6, recv 12
        ([2..4, 0..3], [0..3, 4..6]), // peer 1 (self): send 6 (disp 6), recv 6 (disp 12)
        ([4..4, 0..3], [4..4, 0..3]), // peer 2: empty
        ([4..5, 0..6], [3..5, 0..6]), // peer 3: send 6 (disp 12), recv 12 (disp 18)
    ]);
    assert_eq!(peers.segments[1].send_len, 6);
    assert_eq!(peers.segments[1].receive_len, 6);
    assert_eq!(peers.segments[1].send_displacement, 6);
    assert_eq!(peers.segments[1].receive_displacement, 12);
    let total_send: usize = peers.segments.iter().map(|p| p.send_len).sum();
    let total_recv: usize = peers.segments.iter().map(|p| p.receive_len).sum();
    let extra = 3usize;
    let source: Vec<u64> = (100..(100 + 30 * extra) as u64).collect();
    let send_sentinel = u64::MAX - 1;
    let dst_sentinel = u64::MAX - 2;

    // 1. extra_count = 0 writes nothing on pack, unpack, or self-copy.
    {
        let mut send0 = vec![send_sentinel; 8];
        transfer_region_regions::<_, 2, true>(
            &peers.segments,
            &peers.send,
            None,
            None,
            &src_layout,
            &wire_perm,
            0,
            &source,
            &mut send0,
            &mut Serial,
        );
        assert!(send0.iter().all(|&v| v == send_sentinel));

        let mut dst0 = vec![dst_sentinel; 8];
        transfer_region_regions::<_, 2, false>(
            &peers.segments,
            &peers.receive,
            None,
            None,
            &dst_layout,
            &wire_perm,
            0,
            &send0,
            &mut dst0,
            &mut Serial,
        );
        assert!(dst0.iter().all(|&v| v == dst_sentinel));

        copy_self_region_regions(
            (&src_layout, &peers.send[1]),
            &source,
            (&dst_layout, &peers.receive[1]),
            &mut dst0,
            0,
            &mut Serial,
        );
        assert!(dst0.iter().all(|&v| v == dst_sentinel));
    }

    // 2. Pack with skip_self = Some(1) vs None: exact sendSegStart and wire_perm order.
    let expected_pack = |skip: Option<usize>| {
        let mut buf = vec![send_sentinel; total_send * extra + 4];
        for (peer, reg) in peers.segments.iter().zip(&peers.send) {
            if peer.send_len == 0 || skip == Some(peer.coordinate) {
                continue;
            }
            let r = range_array(reg);
            let mut perm_local = [0..0, 0..0];
            let mut perm_reg = [0..0, 0..0];
            for d in 0..2 {
                perm_local[d] = src_local[wire_perm[d]].clone();
                perm_reg[d] = r[wire_perm[d]].clone();
            }
            let p_eff = AxisPermutation::new([1, 0]).unwrap(); // wire_perm composed with identity
            let offs =
                reference_region_offsets(&perm_local, &src_layout.shape_memory, &p_eff, &perm_reg);
            let seg_start = peer.send_displacement * extra;
            for b in 0..extra {
                for (s, &off) in offs.iter().enumerate() {
                    buf[seg_start + b * peer.send_len + s] = source[b * 30 + off];
                }
            }
        }
        buf
    };
    let mut send_skip = vec![send_sentinel; total_send * extra + 4];
    transfer_region_regions::<_, 2, true>(
        &peers.segments,
        &peers.send,
        Some(1),
        None,
        &src_layout,
        &wire_perm,
        extra,
        &source,
        &mut send_skip,
        &mut Serial,
    );
    assert_eq!(send_skip, expected_pack(Some(1)));
    assert!(
        send_skip[6 * extra..12 * extra]
            .iter()
            .all(|&v| v == send_sentinel)
    );

    let mut send_all = vec![send_sentinel; total_send * extra + 4];
    transfer_region_regions::<_, 2, true>(
        &peers.segments,
        &peers.send,
        None,
        None,
        &src_layout,
        &wire_perm,
        extra,
        &source,
        &mut send_all,
        &mut Serial,
    );
    assert_eq!(send_all, expected_pack(None));

    // 3. Unpack with packed_self = Some((1, &send_all)) and poison in receive's self segment
    //    (proves self reads send_all at send_displacement*extra, non-self reads receive at recv_displacement*extra).
    let mut receive = vec![0u64; total_recv * extra];
    for (i, slot) in receive.iter_mut().enumerate() {
        *slot = 5000 + i as u64;
    }
    for slot in &mut receive[12 * extra..18 * extra] {
        *slot = u64::MAX; // poison self receive segment
    }
    let expected_unpack_in_place = {
        let mut dst = vec![dst_sentinel; 30 * extra + 5];
        for (peer, reg) in peers.segments.iter().zip(&peers.receive) {
            if peer.receive_len == 0 {
                continue;
            }
            let r = range_array(reg);
            let mut perm_local = [0..0, 0..0];
            let mut perm_reg = [0..0, 0..0];
            for d in 0..2 {
                perm_local[d] = dst_local[wire_perm[d]].clone();
                perm_reg[d] = r[wire_perm[d]].clone();
            }
            // perm_dst is [1, 0], wire_perm is [1, 0], so combined permutation is identity [0, 1].
            let p_eff = AxisPermutation::identity();
            let offs =
                reference_region_offsets(&perm_local, &dst_layout.shape_memory, &p_eff, &perm_reg);
            let (src_buf, disp) = if peer.coordinate == 1 {
                (&send_all[..], peer.send_displacement)
            } else {
                (&receive[..], peer.receive_displacement)
            };
            let seg_start = disp * extra;
            for b in 0..extra {
                for (s, &off) in offs.iter().enumerate() {
                    dst[b * 30 + off] = src_buf[seg_start + b * peer.receive_len + s];
                }
            }
        }
        dst
    };
    for use_exec in [false, true] {
        let mut dst = vec![dst_sentinel; 30 * extra + 5];
        if use_exec {
            transfer_region_regions::<_, 2, false>(
                &peers.segments,
                &peers.receive,
                None,
                Some((1, &send_all)),
                &dst_layout,
                &wire_perm,
                extra,
                &receive,
                &mut dst,
                &mut exec,
            );
        } else {
            transfer_region_regions::<_, 2, false>(
                &peers.segments,
                &peers.receive,
                None,
                Some((1, &send_all)),
                &dst_layout,
                &wire_perm,
                extra,
                &receive,
                &mut dst,
                &mut Serial,
            );
        }
        assert_eq!(dst, expected_unpack_in_place);
        assert!(dst[30 * extra..].iter().all(|&v| v == dst_sentinel));
    }

    // 4. Single-batch large Exec::copy parallel slab-split with nonzero send_displacement != receive_displacement
    //    on packed_self AND non-self peer (130x260 = 33,800 >= 2 * 16,384).
    {
        let big_local = [0..130, 0..260];
        let big_perm = AxisPermutation::new([1, 0]).unwrap();
        let big_layout = LocalLayout {
            local_ranges: &big_local,
            shape_memory: big_perm.permute([130, 260]),
            permutation: &big_perm,
            local_len: 130 * 260,
        };
        // Peer 0: small send (10), big recv (130*130=16900).
        // Peer 1 (self): big send (130*130=16900, disp=10), big recv (130*130=16900, disp=16900).
        // Wait: to hit >= 32768 elements on a single peer slab-split, make peer 1 have 130*256 = 33280!
        let big_peers = TestPeers::from_regions([
            ([0..1, 0..10], [0..130, 0..4]),      // peer 0: send 10, recv 520
            ([0..130, 4..260], [0..130, 4..260]), // peer 1 (self): send=recv=33280, send_disp=10, recv_disp=520
        ]);
        let send_total = 10 + 130 * 256;
        let recv_total = 520 + 130 * 256;
        let send_big: Vec<u64> = (1..=send_total as u64).collect();
        let mut recv_big: Vec<u64> = (100_000..100_000 + recv_total as u64).collect();
        for v in &mut recv_big[520..] {
            *v = u64::MAX; // poison self receive segment
        }
        let mut dst_serial = vec![dst_sentinel; 130 * 260 + 3];
        let mut dst_exec = vec![dst_sentinel; 130 * 260 + 3];
        transfer_region_regions::<_, 2, false>(
            &big_peers.segments,
            &big_peers.receive,
            None,
            Some((1, &send_big)),
            &big_layout,
            &[0, 1],
            1,
            &recv_big,
            &mut dst_serial,
            &mut Serial,
        );
        transfer_region_regions::<_, 2, false>(
            &big_peers.segments,
            &big_peers.receive,
            None,
            Some((1, &send_big)),
            &big_layout,
            &[0, 1],
            1,
            &recv_big,
            &mut dst_exec,
            &mut exec,
        );
        assert_eq!(dst_exec, dst_serial);
        assert!(!dst_exec[..130 * 260].contains(&u64::MAX));
        assert!(dst_exec[130 * 260..].iter().all(|&v| v == dst_sentinel));

        // 5. `copy_self_region_regions`: empty region skipped, multi-batch Serial+Exec, and
        //    single-batch 130x260 Exec slab-split.
        let empty_reg = axis_ranges(&[0..0, 0..4]);
        let mut dst_empty = vec![dst_sentinel; 30];
        copy_self_region_regions(
            (&src_layout, &empty_reg),
            &source,
            (&dst_layout, &empty_reg),
            &mut dst_empty,
            1,
            &mut Serial,
        );
        assert!(dst_empty.iter().all(|&v| v == dst_sentinel));

        let self_reg = axis_ranges(&[1..4, 2..5]);
        let s_offs = reference_region_offsets(
            &src_local,
            &src_layout.shape_memory,
            &perm_src,
            &[1..4, 2..5],
        );
        let d_offs = reference_region_offsets(
            &dst_local,
            &dst_layout.shape_memory,
            &perm_dst,
            &[1..4, 2..5],
        );
        let mut expected_self = vec![dst_sentinel; 30 * extra + 3];
        for b in 0..extra {
            for (&so, &doff) in s_offs.iter().zip(&d_offs) {
                expected_self[b * 30 + doff] = source[b * 30 + so];
            }
        }
        for use_exec in [false, true] {
            let mut dst = vec![dst_sentinel; 30 * extra + 3];
            if use_exec {
                copy_self_region_regions(
                    (&src_layout, &self_reg),
                    &source,
                    (&dst_layout, &self_reg),
                    &mut dst,
                    extra,
                    &mut exec,
                );
            } else {
                copy_self_region_regions(
                    (&src_layout, &self_reg),
                    &source,
                    (&dst_layout, &self_reg),
                    &mut dst,
                    extra,
                    &mut Serial,
                );
            }
            assert_eq!(dst, expected_self);
        }

        let big_src_perm = AxisPermutation::identity();
        let big_src_layout = LocalLayout {
            local_ranges: &big_local,
            shape_memory: [130, 260],
            permutation: &big_src_perm,
            local_len: 130 * 260,
        };
        let big_self_reg = axis_ranges(&[0..130, 4..260]);
        let big_self_src: Vec<u64> = (1..=(130 * 260) as u64).collect();
        let mut self_s = vec![dst_sentinel; 130 * 260 + 2];
        let mut self_e = vec![dst_sentinel; 130 * 260 + 2];
        copy_self_region_regions(
            (&big_src_layout, &big_self_reg),
            &big_self_src,
            (&big_layout, &big_self_reg),
            &mut self_s,
            1,
            &mut Serial,
        );
        copy_self_region_regions(
            (&big_src_layout, &big_self_reg),
            &big_self_src,
            (&big_layout, &big_self_reg),
            &mut self_e,
            1,
            &mut exec,
        );
        assert_eq!(self_e, self_s);
        assert!(self_e[130 * 260..].iter().all(|&v| v == dst_sentinel));
    }
}

/// `pack_source` (F13 self-send-segment skip vs pack), `unpack_views`, `unpack_in_place`, and
/// `timed_finish_in_place` (including `begin_in_place_write` poisoning on panic) across both
/// `Serial` and `Exec<'_>` (multi-batch and single-batch slab-split).
#[test]
#[ignore = "run in an isolated MPI test process"]
fn pack_unpack_and_finish_in_place_follow_exchange_and_poison_contracts() {
    struct PanicUnpack;
    impl<T: Copy> Unpack<T> for PanicUnpack {
        fn copy<const N: usize>(&mut self, _region: Region<'_, T, N>, _dst: &mut [T]) {
            panic!("forced unpack panic");
        }
    }

    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let mut exec = threadteam::Exec::new(&pool, pool.width().get()).unwrap();

    // Small multi-batch plan + large single-batch plan (to hit Exec::copy slab-split >= 32768).
    let ([source, destination], cores) = world_plans(&world);
    let big_topo = crate::MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    let big_src = Pencil::new(
        Arc::clone(&big_topo),
        [132 * world.size() as usize, 260 * world.size() as usize],
        [0],
    )
    .unwrap();
    let big_dst = Pencil::new(
        big_topo,
        [132 * world.size() as usize, 260 * world.size() as usize],
        [1],
    )
    .unwrap();
    let big_core = TransposePlanCore::new(
        Arc::clone(&big_src),
        Arc::clone(&big_dst),
        CommunicationMode::AllToAllv,
    )
    .unwrap();

    let reference_wire_offsets =
        |pencil: &Pencil<2, 1>, reg: &[AxisRange; 2], wire_perm: &[usize; 2]| {
            let local = pencil.local_ranges();
            let r = range_array(reg);
            let perm = pencil.permutation();
            let mut p_local = [0..0, 0..0];
            let mut p_reg = [0..0, 0..0];
            let mut inv_w = [0usize; 2];
            for (i, &a) in wire_perm.iter().enumerate() {
                inv_w[a] = i;
                p_local[i] = local[a].clone();
                p_reg[i] = r[a].clone();
            }
            let mut eff_perm = [0usize; 2];
            for (i, a) in perm.axes().iter().enumerate() {
                eff_perm[i] = inv_w[a.index()];
            }
            let eff = AxisPermutation::new(eff_perm).unwrap();
            reference_region_offsets(&p_local, &pencil.local_shape_memory(), &eff, &p_reg)
        };

    for core in &cores {
        let extra = ExtraShape::new([3]).unwrap();
        let extra_count = extra.element_count();
        let req = core.workspace_requirements(&extra).unwrap();
        let src_len = core.source.local_len();
        let dst_len = core.destination.local_len();
        let source_buf: Vec<u64> = (1..=(src_len * extra_count) as u64)
            .map(|v| v * 17 + 3)
            .collect();
        let sentinel = u64::MAX - 7;

        // 1. `pack_source` with `skip_self = true` leaves self send segment untouched (F13).
        let mut send_skip = vec![sentinel; req.send_len];
        core.pack_source(true, &source_buf, &mut send_skip, req.send_len, extra_count);
        let self_seg = core.segments[core.self_peer_index];
        let self_start = self_seg.send_displacement * extra_count;
        let self_end = self_start + self_seg.send_len * extra_count;
        assert!(
            send_skip[self_start..self_end]
                .iter()
                .all(|&v| v == sentinel)
        );
        for (idx, (peer, reg)) in core.segments.iter().zip(core.send_regions()).enumerate() {
            if idx == core.self_peer_index || peer.send_len == 0 {
                continue;
            }
            let offs = reference_wire_offsets(&core.source, reg, &core.wire_perm);
            let seg = peer.send_displacement * extra_count;
            for b in 0..extra_count {
                for (s, &off) in offs.iter().enumerate() {
                    assert_eq!(
                        send_skip[seg + b * peer.send_len + s],
                        source_buf[b * src_len + off]
                    );
                }
            }
        }

        // 2. `pack_source` with `skip_self = false` packs EVERY peer including self.
        let mut send_all = vec![sentinel; req.send_len];
        core.pack_source(false, &source_buf, &mut send_all, req.send_len, extra_count);
        for (peer, reg) in core.segments.iter().zip(core.send_regions()) {
            if peer.send_len == 0 {
                continue;
            }
            let offs = reference_wire_offsets(&core.source, reg, &core.wire_perm);
            let seg = peer.send_displacement * extra_count;
            for b in 0..extra_count {
                for (s, &off) in offs.iter().enumerate() {
                    assert_eq!(
                        send_all[seg + b * peer.send_len + s],
                        source_buf[b * src_len + off]
                    );
                }
            }
        }

        // Build receive buffer with distinct non-self values and POISON in the self receive segment.
        let mut receive_buf: Vec<u64> = (1..=req.receive_len as u64)
            .map(|v| 100_000 + v * 13)
            .collect();
        let self_rstart = self_seg.receive_displacement * extra_count;
        let self_rend = self_rstart + self_seg.receive_len * extra_count;
        for slot in &mut receive_buf[self_rstart..self_rend] {
            *slot = u64::MAX;
        }

        // Expected destination buffer for both `unpack_views` and `unpack_in_place` (with tail).
        let mut expected_dst = vec![sentinel; dst_len * extra_count + 5];
        for (idx, (peer, reg)) in core.segments.iter().zip(core.receive_regions()).enumerate() {
            if peer.receive_len == 0 {
                continue;
            }
            if idx == core.self_peer_index {
                let s_offs = reference_region_offsets(
                    core.source.local_ranges(),
                    &core.source.local_shape_memory(),
                    core.source.permutation(),
                    &range_array(&core.send_regions()[idx]),
                );
                let d_offs = reference_region_offsets(
                    core.destination.local_ranges(),
                    &core.destination.local_shape_memory(),
                    core.destination.permutation(),
                    &range_array(reg),
                );
                for b in 0..extra_count {
                    for (&so, &doff) in s_offs.iter().zip(&d_offs) {
                        expected_dst[b * dst_len + doff] = source_buf[b * src_len + so];
                    }
                }
            } else {
                let offs = reference_wire_offsets(&core.destination, reg, &core.wire_perm);
                let seg = peer.receive_displacement * extra_count;
                for b in 0..extra_count {
                    for (s, &off) in offs.iter().enumerate() {
                        expected_dst[b * dst_len + off] =
                            receive_buf[seg + b * peer.receive_len + s];
                    }
                }
            }
        }

        // 3. `unpack_views`: Serial and Exec both match `expected_dst` and preserve tail.
        let mut dst_views_s = vec![sentinel; dst_len * extra_count + 5];
        core.unpack_views(
            &source_buf,
            &mut dst_views_s,
            &receive_buf,
            extra_count,
            Serial,
        );
        assert_eq!(dst_views_s, expected_dst);

        let mut dst_views_e = vec![sentinel; dst_len * extra_count + 5];
        core.unpack_views(
            &source_buf,
            &mut dst_views_e,
            &receive_buf,
            extra_count,
            exec.reborrow(),
        );
        assert_eq!(dst_views_e, expected_dst);

        // 4. `unpack_in_place`: Serial and Exec read self from `send_all` and non-self from `receive_buf`.
        let mut dst_ip_s = vec![sentinel; dst_len * extra_count + 5];
        core.unpack_in_place(&mut dst_ip_s, &send_all, &receive_buf, extra_count, Serial);
        assert_eq!(dst_ip_s, expected_dst);

        let mut dst_ip_e = vec![sentinel; dst_len * extra_count + 5];
        core.unpack_in_place(
            &mut dst_ip_e,
            &send_all,
            &receive_buf,
            extra_count,
            exec.reborrow(),
        );
        assert_eq!(dst_ip_e, expected_dst);

        // 5. `timed_finish_in_place`: Serial & Exec commit destination layout and write storage;
        //    a panic inside `Unpack::copy` leaves the array poisoned (`begin_in_place_write`).
        let ws = TransposeWorkspace::from_vecs(send_all.clone(), receive_buf.clone());
        for use_exec in [false, true] {
            let mut array = ManyPencilArray::from_elem(
                vec![Arc::clone(&source), Arc::clone(&destination)],
                0,
                extra.clone(),
                sentinel,
            )
            .unwrap();
            let prepared = core.prepare_in_place(&array, &ws).unwrap();
            let expected_idx = prepared.destination_index;
            if use_exec {
                core.timed_finish_in_place(&mut array, &prepared, &ws, None, exec.reborrow());
            } else {
                core.timed_finish_in_place(&mut array, &prepared, &ws, None, Serial);
            }
            assert_eq!(array.active_index(), Ok(expected_idx));
            assert_eq!(
                array.active_view().unwrap().as_slice(),
                &expected_dst[..dst_len * extra_count]
            );
        }

        // Poison transition through `timed_finish_in_place`:
        let mut poison_array = ManyPencilArray::from_elem(
            vec![Arc::clone(&source), Arc::clone(&destination)],
            0,
            extra.clone(),
            sentinel,
        )
        .unwrap();
        let prepared = core.prepare_in_place(&poison_array, &ws).unwrap();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            core.timed_finish_in_place(&mut poison_array, &prepared, &ws, None, PanicUnpack);
        }));
        assert!(panic_res.is_err());
        assert_eq!(poison_array.active_index(), Err(ArrayError::Poisoned));
    }

    // 6. Single-batch large `Exec::copy` slab-split directly through `unpack_views`,
    //    `unpack_in_place`, and `timed_finish_in_place` (extra = 1, local_len >= 34,320).
    {
        let extra1 = ExtraShape::scalar();
        let req1 = big_core.workspace_requirements(&extra1).unwrap();
        let src_len = big_core.source.local_len();
        let dst_len = big_core.destination.local_len();
        let src_big: Vec<u64> = (1..=src_len as u64).map(|v| v * 31 + 5).collect();
        let mut send_big = vec![u64::MAX; req1.send_len];
        big_core.pack_source(false, &src_big, &mut send_big, req1.send_len, 1);
        let mut recv_big: Vec<u64> = (1..=req1.receive_len as u64)
            .map(|v| 9_000_000 + v)
            .collect();
        let self_seg = big_core.segments[big_core.self_peer_index];
        for slot in &mut recv_big
            [self_seg.receive_displacement..self_seg.receive_displacement + self_seg.receive_len]
        {
            *slot = u64::MAX;
        }
        let mut dst_s = vec![0u64; dst_len];
        let mut dst_e = vec![0u64; dst_len];
        big_core.unpack_views(&src_big, &mut dst_s, &recv_big, 1, Serial);
        big_core.unpack_views(&src_big, &mut dst_e, &recv_big, 1, exec.reborrow());
        assert_eq!(dst_e, dst_s);
        assert!(!dst_e.contains(&u64::MAX));

        let mut ip_s = vec![0u64; dst_len];
        let mut ip_e = vec![0u64; dst_len];
        big_core.unpack_in_place(&mut ip_s, &send_big, &recv_big, 1, Serial);
        big_core.unpack_in_place(&mut ip_e, &send_big, &recv_big, 1, exec.reborrow());
        assert_eq!(ip_e, dst_s);
        assert_eq!(ip_s, dst_s);

        let ws1 = TransposeWorkspace::from_vecs(send_big, recv_big);
        let mut big_arr = ManyPencilArray::from_elem(
            vec![Arc::clone(&big_src), Arc::clone(&big_dst)],
            0,
            extra1,
            0u64,
        )
        .unwrap();
        let prep1 = big_core.prepare_in_place(&big_arr, &ws1).unwrap();
        big_core.timed_finish_in_place(&mut big_arr, &prep1, &ws1, None, exec.reborrow());
        assert_eq!(big_arr.active_index(), Ok(prep1.destination_index));
        assert_eq!(big_arr.active_view().unwrap().as_slice(), &dst_s[..]);
    }
}
