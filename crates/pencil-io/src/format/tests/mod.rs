use super::*;

#[cfg(feature = "mpi")]
fn pack_i32(values: impl IntoIterator<Item = i32>, count: usize, label: &str) -> Vec<u8> {
    // Independent of the `IoElement` codec under test.
    let packed: Vec<u8> = values.into_iter().flat_map(i32::to_le_bytes).collect();
    assert_eq!(packed.len(), count * i32::WIDTH, "{label}");
    packed
}

#[cfg(feature = "mpi")]
fn decode_i32_at(packed: &[u8], flat: usize) -> i32 {
    i32::from_le_bytes(
        packed[flat * i32::WIDTH..][..i32::WIDTH]
            .try_into()
            .unwrap(),
    )
}

#[cfg(feature = "mpi")]
impl<T> crate::index_decode_kernel::MemberSlicesMut<T> for &mut [&mut [T]] {
    fn member_mut(&mut self, index: usize) -> &mut [T] {
        self[index]
    }
}

#[test]
fn float_codec_preserves_ieee_bits() {
    assert_eq!(
        (f32::CODE, f32::WIDTH, f64::CODE, f64::WIDTH),
        (9, 4, 10, 8)
    );
    // Signed zero, subnormal, infinities, and signalling/quiet NaN payloads.
    for bits in [
        0, 1, 0x80000000, 0x7f800000, 0xff800000, 0x7f800001, 0x7fc01234,
    ] {
        let mut bytes = Vec::new();
        f32::from_bits(bits).encode_le(&mut bytes);
        assert_eq!(
            (bytes.as_slice(), f32::decode_le(&bytes).to_bits()),
            (&bits.to_le_bytes()[..], bits)
        );
    }
    for bits in [
        0,
        1,
        0x8000000000000000,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff0000000000001,
        0x7ff8000000001234,
    ] {
        let mut bytes = Vec::new();
        f64::from_bits(bits).encode_le(&mut bytes);
        assert_eq!(
            (bytes.as_slice(), f64::decode_le(&bytes).to_bits()),
            (&bits.to_le_bytes()[..], bits)
        );
    }
}

#[cfg(feature = "mpi")]
#[test]
fn canonical_dims_put_extra_before_spatial_up_to_the_rank_limit() {
    assert_eq!(
        canonical_dims_with(&[5, 6], &[2, 3, 4]).unwrap(),
        [5, 6, 2, 3, 4]
    );
    assert!(matches!(
        canonical_dims_with(&[1; 1024], &[1]),
        Err(IoError::SizeLimit {
            what: "logical rank"
        })
    ));
}

#[cfg(feature = "mpi")]
#[test]
fn column_major_decode_uses_spatial_then_extra_prefix_strides() {
    // v4 canonical dims are [spatial..., extra...] column-major, so axis 0 is
    // fastest and the logical flat index is x + 2*y + 6*z + 24*e0 + 48*e1.
    let logical_spatial = [2usize, 3, 4];
    let extra = [2usize, 3];
    // memory_to_logical = [1, 2, 0] makes the physical spatial order [y, z, x]
    // with extents [3, 4, 2].
    let physical_spatial = [3usize, 4, 2];
    let elements = 144usize;
    let tag = |x: usize, y: usize, z: usize, e0: usize, e1: usize| -> i32 {
        (x + 10 * y + 100 * z + 1000 * e0 + 10000 * e1) as i32
    };

    // Independent column-major payload: x is fastest, e1 outermost.
    let coords = || {
        (0..extra[1]).flat_map(move |e1| {
            (0..extra[0]).flat_map(move |e0| {
                (0..logical_spatial[2]).flat_map(move |z| {
                    (0..logical_spatial[1])
                        .flat_map(move |y| (0..logical_spatial[0]).map(move |x| (x, y, z, e0, e1)))
                })
            })
        })
    };
    let packed = pack_i32(
        coords().map(|(x, y, z, e0, e1)| tag(x, y, z, e0, e1)),
        elements,
        "CM_IO_V4_PHYSICAL_DECODE staging",
    );

    let plan = prepare_physical_decode_with::<i32, 3>(
        &extra,
        &logical_spatial,
        &physical_spatial,
        [1, 2, 0],
        elements,
        &packed,
    )
    .expect("physical decode plan");
    let mut destination = vec![i32::MIN; elements];
    plan.decode_into(&packed, &mut destination);

    for (x, y, z, e0, e1) in coords() {
        // Logical column-major prefix strides from [x, y, z, e0, e1], without production offset helpers.
        let logical_offset = x + 2 * y + 6 * z + 24 * e0 + 48 * e1;
        // Physical order is [y, z, x, e0, e1] column-major.
        let physical_offset = y + 3 * z + 12 * x + 24 * e0 + 48 * e1;
        let expected = decode_i32_at(&packed, logical_offset);
        assert_eq!(
            expected,
            tag(x, y, z, e0, e1),
            "CM_IO_V4_PHYSICAL_DECODE payload"
        );
        assert_eq!(
            destination[physical_offset], expected,
            "CM_IO_V4_PHYSICAL_DECODE x={x} y={y} z={z} e0={e0} e1={e1}: \
             logical offset {logical_offset} must land at physical offset {physical_offset}"
        );
    }

    // The same layout with `i64` values whose eight bytes all differ.
    let wide = |c: (usize, usize, usize, usize, usize)| {
        -((tag(c.0, c.1, c.2, c.3, c.4) as i64) << 40 | 0x0102_0304)
    };
    let packed: Vec<u8> = coords().map(wide).flat_map(i64::to_le_bytes).collect();
    let plan = prepare_physical_decode_with::<i64, 3>(
        &extra,
        &logical_spatial,
        &physical_spatial,
        [1, 2, 0],
        elements,
        &packed,
    )
    .expect("i64 physical decode plan");
    let mut destination = vec![i64::MIN; elements];
    plan.decode_into(&packed, &mut destination);
    for c @ (x, y, z, e0, e1) in coords() {
        assert_eq!(
            destination[y + 3 * z + 12 * x + 24 * e0 + 48 * e1],
            wide(c),
            "CM_IO_V4_PHYSICAL_DECODE i64 x={x} y={y} z={z} e0={e0} e1={e1}"
        );
    }
}

#[cfg(feature = "mpi")]
#[test]
fn physical_decode_members_follow_the_combined_member_axis() {
    // v4 combined logical shape [x, y, member] = [2, 3, 2] column-major, read
    // into memory shape [y, x] of [1, 0], split into two member slices.
    let packed = pack_i32(0..12i32, 12, "CM_IO_V4_MEMBER_DECODE simple staging");
    let plan = prepare_physical_decode_with::<i32, 2>(&[2], &[2, 3], &[3, 2], [1, 0], 12, &packed)
        .expect("member decode plan");

    let mut first = [-1i32; 6];
    let mut second = [-1i32; 6];
    plan.decode_into_members(
        &packed,
        &mut &mut [&mut first[..], &mut second[..]][..],
        2,
        6,
    );

    for (member, storage) in [&first, &second].into_iter().enumerate() {
        for x in 0..2usize {
            for y in 0..3usize {
                assert_eq!(
                    storage[y + 3 * x],
                    (x + 2 * y + 6 * member) as i32,
                    "CM_IO_V4_MEMBER_DECODE member={member} x={x} y={y}"
                );
            }
        }
    }

    // The same two members with `i64` values whose eight bytes all differ.
    let wide = |flat: usize| -((flat as i64 + 1) << 40 | 0x0102_0304);
    let packed: Vec<u8> = (0..12).map(wide).flat_map(i64::to_le_bytes).collect();
    let plan = prepare_physical_decode_with::<i64, 2>(&[2], &[2, 3], &[3, 2], [1, 0], 12, &packed)
        .expect("i64 member decode plan");
    let mut first = [-1i64; 6];
    let mut second = [-1i64; 6];
    plan.decode_into_members(
        &packed,
        &mut &mut [&mut first[..], &mut second[..]][..],
        2,
        6,
    );
    for (member, storage) in [&first, &second].into_iter().enumerate() {
        for x in 0..2usize {
            for y in 0..3usize {
                assert_eq!(
                    storage[y + 3 * x],
                    wide(x + 2 * y + 6 * member),
                    "CM_IO_V4_MEMBER_DECODE i64 member={member} x={x} y={y}"
                );
            }
        }
    }

    // Multi-extra collection keeps member axis last: combined [x, y, e0, e1, member] = [2, 3, 3, 2, 4].
    let extra = [3usize, 2, 4];
    let (elements, per_member) = (144usize, 36usize);
    let tag = |x: usize, y: usize, e0: usize, e1: usize, member: usize| -> i32 {
        (x + 10 * y + 100 * e0 + 1000 * e1 + 10000 * member) as i32
    };
    let coords = || {
        (0..extra[2]).flat_map(move |member| {
            (0..extra[1]).flat_map(move |e1| {
                (0..extra[0]).flat_map(move |e0| {
                    (0..3usize).flat_map(move |y| (0..2usize).map(move |x| (x, y, e0, e1, member)))
                })
            })
        })
    };
    let packed = pack_i32(
        coords().map(|(x, y, e0, e1, member)| tag(x, y, e0, e1, member)),
        elements,
        "CM_IO_V4_MEMBER_DECODE staging",
    );

    let plan =
        prepare_physical_decode_with::<i32, 2>(&extra, &[2, 3], &[3, 2], [1, 0], elements, &packed)
            .expect("multi-extra member decode plan");
    let mut members = [[-1i32; 36]; 4];
    let mut slices: Vec<&mut [i32]> = members.iter_mut().map(|member| &mut member[..]).collect();
    plan.decode_into_members(&packed, &mut slices.as_mut_slice(), 4, per_member);

    for (x, y, e0, e1, member) in coords() {
        let logical_flat = x + 2 * y + 6 * e0 + 18 * e1 + per_member * member;
        let expected = decode_i32_at(&packed, logical_flat);
        assert_eq!(
            expected,
            tag(x, y, e0, e1, member),
            "CM_IO_V4_MEMBER_DECODE payload member={member} e0={e0} e1={e1}"
        );
        // Inside one member the memory order [y, x, e0, e1] is column-major, so y is fastest.
        let memory_flat = y + 3 * x + 6 * e0 + 18 * e1;
        assert_eq!(
            members[member][memory_flat], expected,
            "CM_IO_V4_MEMBER_DECODE multi-extra member={member} x={x} y={y} e0={e0} e1={e1}"
        );
    }
}

#[cfg(feature = "mpi")]
#[test]
fn native_subarray_reverses_logical_axes_and_checks_words_in_order() {
    // Logical [x, y, e0, e1] with global [4, 6], local [2, 5] from (1, 1) and extra [2, 3]:
    // native C order is e1, e0, y, x, then the 8-byte element axis.
    let sub = native_subarray(5, &[4, 6], &[2, 3], &[2, 5], &[1..3, 1..6], 8).unwrap();
    assert_eq!(sub.global, [3, 2, 6, 4, 8]);
    assert_eq!(sub.local, [3, 2, 5, 2, 8]);
    assert_eq!(sub.starts, [0, 0, 1, 1, 0]);

    // Per native position the global, local and start words, then the element width.
    let big = i32::MAX as usize + 1;
    let what = |global: [usize; 2], extra: &[usize], local: [usize; 2], start: usize, width| {
        match native_subarray(
            3 + extra.len(),
            &global,
            extra,
            &local,
            &[0..1, start..start],
            width,
        ) {
            Err(IoError::SizeLimit { what }) => what,
            Err(other) => panic!("unexpected error {other:?}"),
            Ok(_) => "ok",
        }
    };
    assert_eq!(what([4, 6], &[], [2, 5], 0, 8), "ok");
    assert_eq!(what([big, 6], &[], [2, big], 0, 8), "MPI local dimension");
    assert_eq!(what([4, big], &[], [2, big], 0, 8), "MPI global dimension");
    assert_eq!(what([big, 6], &[], [2, 5], big, 8), "MPI subarray start");
    assert_eq!(what([4, 6], &[], [big, 5], 0, 8), "MPI local dimension");
    assert_eq!(
        what([4, 6], &[2, big], [2, 5], big, 8),
        "MPI global dimension"
    );
    assert_eq!(what([4, 6], &[], [2, 5], 0, big), "MPI element width");
}

#[cfg(all(test, feature = "mpi"))]
#[test]
fn physical_decode_length_mismatch_preserves_destination() {
    // Logical and physical shape [2] with the identity axis map.
    let plan = || PhysicalDecodePlan::<i32, 1> {
        logical_dims: vec![2],
        physical_dims: vec![2],
        physical_indices: vec![0],
        logical_spatial: [0],
        memory_to_logical: [0],
        elements: 2,
        bytes: 8,
        _element: std::marker::PhantomData,
    };

    for (bytes, destination_len) in [(7usize, 2usize), (9, 2), (8, 1), (8, 3)] {
        let packed = vec![0u8; bytes];
        let mut destination = vec![-999i32; destination_len];
        let before = destination.clone();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            plan().decode_into(&packed, &mut destination);
        }));
        assert!(
            outcome.is_err(),
            "mismatched {bytes}-byte staging and {destination_len}-element destination must panic"
        );
        assert_eq!(
            destination, before,
            "mismatched {bytes}-byte staging and {destination_len}-element destination wrote"
        );
    }
}

#[cfg(all(test, feature = "mpi"))]
#[test]
fn member_decode_preparation_rejects_bad_staging_and_overflow() {
    let bytes = 12 * i32::WIDTH;
    let packed = vec![0u8; bytes];
    let short = &packed[..bytes - i32::WIDTH];
    assert!(matches!(
        prepare_physical_decode_with::<i32, 2>(&[2], &[2, 3], &[3, 2], [1, 0], 12, short),
        Err(IoError::InvalidFile {
            reason: "local staging length"
        })
    ));

    // #193: the zero-first count makes the old overflow-before-zero fixture a
    // valid empty decode, while a zero-less shape still overflows.
    let zero_after_overflow = [i32::MAX as usize, i32::MAX as usize, i32::MAX as usize, 0];
    let mut destination: Vec<i32> = Vec::new();
    let plan = prepare_physical_decode_with::<i32, 2>(
        &zero_after_overflow,
        &[2, 3],
        &[3, 2],
        [1, 0],
        0,
        &[],
    )
    .expect("a zero extent must empty the payload before an overflowing prefix");
    plan.decode_into(&[], &mut destination);
    assert!(destination.is_empty());

    let overflow = [i32::MAX as usize, i32::MAX as usize, i32::MAX as usize, 5];
    assert!(matches!(
        prepare_physical_decode_with::<i32, 2>(&overflow, &[2, 3], &[3, 2], [1, 0], 0, &[]),
        Err(IoError::SizeLimit {
            what: "element count"
        })
    ));
}

#[cfg(all(test, feature = "mpi"))]
#[test]
fn empty_extra_extent_is_a_valid_zero_element_decode() {
    // A trailing zero extra extent empties the payload even though both spatial
    // extents are large. The canonical [extra..., spatial...] product reaches
    // the zero without overflowing, so the shape is valid input; counting in
    // the v4 [spatial..., extra...] order would compute 2^64 first.
    let extra = [1usize << 24, 0];
    let spatial = [1usize << 20, 1usize << 20];
    assert_eq!(
        element_count(&[extra[0], extra[1], spatial[0], spatial[1]]).ok(),
        Some(0),
        "CM_IO_V4_EMPTY_DECODE canonical product stops at the zero extent"
    );

    let plan =
        match prepare_physical_decode_with::<i32, 2>(&extra, &spatial, &spatial, [1, 0], 0, &[]) {
            Ok(plan) => plan,
            Err(error) => panic!(
                "CM_IO_V4_EMPTY_DECODE zero-element shape with empty staging must prepare, \
             got {error:?}"
            ),
        };

    let before: Vec<i32> = Vec::new();
    let mut destination = before.clone();
    plan.decode_into(&[], &mut destination);
    assert_eq!(destination, before, "CM_IO_V4_EMPTY_DECODE destination");
}

// A 2^32 global extent has no `usize` representation on a 32-bit target, so
// this fixture is 64-bit only.
#[cfg(all(feature = "hdf5", target_pointer_width = "64"))]
#[test]
fn hdf5_acceptance_distinguishes_a_global_zero_from_an_extra_zero() {
    use crate::hdf5_schema::{Metadata, ShapeMetadata, ShapeRule, metadata_acceptance};

    let global_with_zero = [1u64 << 32, 1u64 << 32, 0];
    let expected = Metadata::expected(3, 10, 8, 0, &[], &[1usize << 32, 1usize << 32, 0]);
    let accepted = metadata_acceptance(
        &expected,
        ShapeMetadata {
            extra: &[],
            global: &global_with_zero,
            grid: &[1],
            permutation: &[0, 1, 2],
            spatial_rank: 3,
            width: 8,
            rule: ShapeRule::Bytes,
        },
    );
    assert!(accepted.is_ok(), "a zero global extent must be accepted");

    let global_overflow = [1u64 << 32, 1u64 << 32];
    let expected = Metadata::expected(2, 10, 8, 1, &[0], &[1usize << 32, 1usize << 32]);
    let rejected = metadata_acceptance(
        &expected,
        ShapeMetadata {
            extra: &[0],
            global: &global_overflow,
            grid: &[1],
            permutation: &[0, 1],
            spatial_rank: 2,
            width: 8,
            rule: ShapeRule::Bytes,
        },
    );
    assert!(
        rejected.is_err(),
        "an extra zero must not rescue an overflowing global shape"
    );
}

/// The catalog leaf rule: version-only expectations, `ShapeRule::Bytes` at the scalar width and
/// the spatial rank of the stored global shape.
#[cfg(feature = "hdf5")]
#[test]
fn hdf5_catalog_acceptance_checks_payload_bytes_shape_and_writer_provenance() {
    use crate::hdf5_schema::{Metadata, ShapeMetadata, ShapeRule, metadata_acceptance};

    let expected = Metadata::version_only();
    let accepts = |global: &[u64], extra: &[u64], grid: &[u64], permutation: &[u64], width| {
        metadata_acceptance(
            &expected,
            ShapeMetadata {
                extra,
                global,
                grid,
                permutation,
                spatial_rank: global.len(),
                width,
                rule: ShapeRule::Bytes,
            },
        )
        .is_ok()
    };
    assert!(accepts(&[4, 5], &[3], &[2, 1], &[1, 0], 8));
    assert!(
        accepts(&[0, 5], &[], &[1], &[0, 1], 16),
        "an empty payload fits"
    );
    assert!(accepts(&[1 << 30, 1 << 30], &[1], &[1], &[0, 1], 8));
    assert!(
        !accepts(&[1 << 30, 1 << 30], &[2], &[1], &[0, 1], 8),
        "payload bytes"
    );
    assert!(
        !accepts(&[1 << 32, 1 << 32], &[], &[1], &[0, 1], 8),
        "element count"
    );
    assert!(!accepts(&[], &[2], &[1], &[], 8), "empty global shape");
    assert!(!accepts(&[4, 5], &[], &[], &[0, 1], 8), "empty writer grid");
    assert!(
        !accepts(&[4, 5], &[], &[1, 1, 1], &[0, 1], 8),
        "writer grid rank"
    );
    assert!(!accepts(&[4, 5], &[], &[0], &[0, 1], 8), "zero writer grid");
    assert!(
        !accepts(&[4, 5], &[], &[u64::MAX, 2], &[0, 1], 8),
        "writer grid product"
    );
    assert!(!accepts(&[4, 5], &[], &[1], &[0, 0], 8), "repeated axis");
    assert!(
        !accepts(&[4, 5], &[], &[1], &[0, 2], 8),
        "axis out of range"
    );
    let rank_513 = vec![1u64; 513];
    let rank_512 = vec![1u64; 512];
    let perm_513: Vec<u64> = (0..513).collect();
    assert!(
        !accepts(&rank_513, &rank_512, &[1], &perm_513, 8),
        "combined rank over 1024"
    );
}

#[cfg(feature = "parallel-hdf5")]
#[test]
fn hdf5_metadata_matches_view_checks_all_five_scalars() {
    use crate::hdf5_schema::Metadata;

    let expected = Metadata::expected(2, 10, 8, 1, &[3], &[4, 5]);
    assert!(expected.matches_view(&[4], &[2], &[10], &[8], &[1]));
    assert!(
        !expected.matches_view(&[3], &[2], &[10], &[8], &[1]),
        "version"
    );
    assert!(
        !expected.matches_view(&[4, 4], &[2], &[10], &[8], &[1]),
        "version length"
    );
    assert!(
        !expected.matches_view(&[], &[2], &[10], &[8], &[1]),
        "empty version"
    );
    assert!(
        !expected.matches_view(&[4], &[3], &[10], &[8], &[1]),
        "rank"
    );
    assert!(
        !expected.matches_view(&[4], &[2], &[7], &[8], &[1]),
        "type code"
    );
    assert!(
        !expected.matches_view(&[4], &[2], &[10], &[4], &[1]),
        "width"
    );
    assert!(
        !expected.matches_view(&[4], &[2], &[10], &[8], &[0]),
        "extra rank"
    );
}
