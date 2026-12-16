use super::*;

#[cfg(test)]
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
        assert_eq!(bytes, bits.to_le_bytes());
        assert_eq!(f32::decode_le(&bytes).to_bits(), bits);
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
        assert_eq!(bytes, bits.to_le_bytes());
        assert_eq!(f64::decode_le(&bytes).to_bits(), bits);
    }
}

#[cfg(all(test, feature = "mpi"))]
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
    // Distinct digits per axis make every swapped or row-major stride visible.
    let tag = |x: usize, y: usize, z: usize, e0: usize, e1: usize| -> i32 {
        (x + 10 * y + 100 * z + 1000 * e0 + 10000 * e1) as i32
    };

    // Independent column-major payload: x is fastest, e1 outermost.
    let mut packed = Vec::with_capacity(elements * i32::WIDTH);
    for e1 in 0..extra[1] {
        for e0 in 0..extra[0] {
            for z in 0..logical_spatial[2] {
                for y in 0..logical_spatial[1] {
                    for x in 0..logical_spatial[0] {
                        tag(x, y, z, e0, e1).encode_le(&mut packed);
                    }
                }
            }
        }
    }
    assert_eq!(
        packed.len(),
        elements * i32::WIDTH,
        "CM_IO_V4_PHYSICAL_DECODE staging"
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

    for e1 in 0..extra[1] {
        for e0 in 0..extra[0] {
            for x in 0..logical_spatial[0] {
                for y in 0..logical_spatial[1] {
                    for z in 0..logical_spatial[2] {
                        // Logical column-major prefix strides from the canonical
                        // [x, y, z, e0, e1] extents, computed here without any
                        // production offset helper.
                        let logical_offset = x + 2 * y + 6 * z + 24 * e0 + 48 * e1;
                        // Physical order is [y, z, x, e0, e1] column-major.
                        let physical_offset = y + 3 * z + 12 * x + 24 * e0 + 48 * e1;
                        let expected =
                            i32::decode_le(&packed[logical_offset * i32::WIDTH..][..i32::WIDTH]);
                        assert_eq!(
                            expected,
                            tag(x, y, z, e0, e1),
                            "CM_IO_V4_PHYSICAL_DECODE payload"
                        );
                        assert_eq!(
                            destination[physical_offset], expected,
                            "CM_IO_V4_PHYSICAL_DECODE x={x} y={y} z={z} e0={e0} e1={e1}: \
                             logical offset {logical_offset} must land at physical offset \
                             {physical_offset}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "mpi"))]
#[test]
fn physical_decode_members_follow_the_combined_member_axis() {
    // v4 combined logical shape [x, y, member] = [2, 3, 2] column-major, read
    // into the memory shape [y, x] of the [1, 0] permutation, split into two
    // member slices: canonical flat x + 2*y + 6*member, memory flat y + 3*x.
    let bytes = 12 * i32::WIDTH;
    let mut packed = Vec::with_capacity(bytes);
    for value in 0..12i32 {
        value.encode_le(&mut packed);
    }
    let plan = prepare_physical_decode_with::<i32, 2>(&[2], &[2, 3], &[3, 2], [1, 0], 12, &packed)
        .expect("member decode plan");

    let mut first = [-1i32; 6];
    let mut second = [-1i32; 6];
    plan.decode_into_members(&packed, [&mut first[..], &mut second[..]], 6);

    for member in 0..2usize {
        let storage = if member == 0 { &first } else { &second };
        for x in 0..2usize {
            for y in 0..3usize {
                let logical_flat = x + 2 * y + 6 * member;
                assert_eq!(
                    storage[y + 3 * x],
                    logical_flat as i32,
                    "CM_IO_V4_MEMBER_DECODE member={member} x={x} y={y}"
                );
            }
        }
    }

    // A multi-extra collection keeps the member axis last: combined
    // [x, y, e0, e1, member] = [2, 3, 3, 2, 4]. The member count (4) differs
    // from both the first extra (3) and the first spatial extent (2), so neither
    // the first extra nor logical_dims[0] can stand in for the member axis.
    let extra = [3usize, 2, 4];
    let elements = 144usize;
    let per_member = 36usize;
    let tag = |x: usize, y: usize, e0: usize, e1: usize, member: usize| -> i32 {
        (x + 10 * y + 100 * e0 + 1000 * e1 + 10000 * member) as i32
    };

    // Independent column-major payload: x fastest, member outermost.
    let mut packed = Vec::with_capacity(elements * i32::WIDTH);
    for member in 0..extra[2] {
        for e1 in 0..extra[1] {
            for e0 in 0..extra[0] {
                for y in 0..3usize {
                    for x in 0..2usize {
                        tag(x, y, e0, e1, member).encode_le(&mut packed);
                    }
                }
            }
        }
    }
    assert_eq!(
        packed.len(),
        elements * i32::WIDTH,
        "CM_IO_V4_MEMBER_DECODE staging"
    );

    let plan =
        prepare_physical_decode_with::<i32, 2>(&extra, &[2, 3], &[3, 2], [1, 0], elements, &packed)
            .expect("multi-extra member decode plan");
    let mut members = [[-1i32; 36]; 4];
    plan.decode_into_members(
        &packed,
        members.iter_mut().map(|member| &mut member[..]),
        per_member,
    );

    for (member, storage) in members.iter().enumerate() {
        for e1 in 0..extra[1] {
            for e0 in 0..extra[0] {
                for x in 0..2usize {
                    for y in 0..3usize {
                        let logical_flat = x + 2 * y + 6 * e0 + 18 * e1 + per_member * member;
                        let expected =
                            i32::decode_le(&packed[logical_flat * i32::WIDTH..][..i32::WIDTH]);
                        assert_eq!(
                            expected,
                            tag(x, y, e0, e1, member),
                            "CM_IO_V4_MEMBER_DECODE payload member={member} e0={e0} e1={e1}"
                        );
                        // Inside one member the memory order [y, x, e0, e1] is
                        // column-major, so y is the fastest axis.
                        let memory_flat = y + 3 * x + 6 * e0 + 18 * e1;
                        assert_eq!(
                            storage[memory_flat], expected,
                            "CM_IO_V4_MEMBER_DECODE multi-extra member={member} x={x} y={y} \
                             e0={e0} e1={e1}"
                        );
                    }
                }
            }
        }
    }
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
        extra_rank: 0,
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

#[cfg(any(feature = "mpi", feature = "hdf5"))]
#[test]
fn shape_acceptance_is_zero_first_like_the_element_count() {
    // #188/#193: one zero dimension makes the global shape empty before any
    // earlier partial product can overflow. Without a zero, the same extents
    // still overflow u64 and stay rejected.
    assert!(
        crate::format_kernel::valid_shape(&[1u64 << 32, 1u64 << 32, 0]),
        "a zero global extent after an overflowing partial product must be accepted"
    );
    assert!(
        !crate::format_kernel::valid_shape(&[1u64 << 32, 1u64 << 32]),
        "a global shape without a zero extent must keep the overflow rejection"
    );
    assert!(
        !crate::format_kernel::valid_shape(&[]),
        "an empty global shape stays invalid"
    );
}

// A 2^32 global extent has no `usize` representation on a 32-bit target, so
// this fixture is 64-bit only; the u64 shapes above stay portable.
#[cfg(all(feature = "hdf5", target_pointer_width = "64"))]
#[test]
fn hdf5_acceptance_distinguishes_a_global_zero_from_an_extra_zero() {
    use crate::hdf5_schema::{Metadata, ShapeMetadata, ShapeRule, metadata_acceptance};

    // The same native dataspace can be described as global [2^32, 2^32, 0] or
    // as global [2^32, 2^32] plus extra [0]. A zero in the global shape makes
    // the global product empty; an extra zero cannot rescue a global product
    // that overflows without one. Both catalog shape rules must agree.
    for rule in [ShapeRule::Bytes, ShapeRule::BytesFromWidth] {
        let global_with_zero = [1u64 << 32, 1u64 << 32, 0];
        let expected = Metadata::expected(3, 10, 8, 0, &[], &[1usize << 32, 1usize << 32, 0]);
        let accepted = metadata_acceptance(
            &expected,
            None,
            Some(ShapeMetadata {
                extra: &[],
                global: &global_with_zero,
                grid: &[1],
                permutation: &[0, 1, 2],
                spatial_rank: 3,
                width: 8,
                rule,
            }),
        );
        assert!(
            accepted.is_ok(),
            "{}: a zero global extent must be accepted",
            match rule {
                ShapeRule::Bytes => "catalog",
                ShapeRule::BytesFromWidth => "session catalog",
                _ => "unexpected rule",
            }
        );

        let global_overflow = [1u64 << 32, 1u64 << 32];
        let expected = Metadata::expected(2, 10, 8, 1, &[0], &[1usize << 32, 1usize << 32]);
        let rejected = metadata_acceptance(
            &expected,
            None,
            Some(ShapeMetadata {
                extra: &[0],
                global: &global_overflow,
                grid: &[1],
                permutation: &[0, 1],
                spatial_rank: 2,
                width: 8,
                rule,
            }),
        );
        assert!(
            rejected.is_err(),
            "an extra zero must not rescue an overflowing global shape"
        );
    }
}
