use proptest::prelude::*;

use super::{column_major_offset, local_ranges_for, partition_range, shape_from_ranges};
use crate::{GeometryError, SpatialAxis};

#[test]
fn partition_matches_floor_rule_without_multiplication_overflow() {
    for (n, p, c, w) in [(10, 3, 0, 0..3), (10, 3, 1, 3..6), (10, 3, 2, 6..10)] {
        assert_eq!(partition_range(n, p, c), Ok(w));
    }
    assert_eq!(
        partition_range(usize::MAX, 2, 1),
        Ok(usize::MAX / 2..usize::MAX)
    );
}

#[test]
fn partition_allows_empty_ranges_and_rejects_invalid_parts() {
    for (c, w) in [(0, 0..0), (1, 0..1), (2, 1..1), (3, 1..2)] {
        assert_eq!(partition_range(2, 4, c), Ok(w));
    }
    assert_eq!(partition_range(2, 0, 0), Err(GeometryError::ZeroPartitions));
    let oob = GeometryError::ProcessCoordinateOutOfBounds {
        axis: 0,
        coordinate: 2,
        extent: 2,
    };
    assert_eq!(partition_range(2, 2, 2), Err(oob));
}

#[test]
fn partition_handles_maximum_partition_counts_and_empty_domains() {
    let m = usize::MAX;
    for (n, p, c, w) in [
        (0, m, m - 1, 0..0),
        (m, m, m - 1, m - 1..m),
        (m - 2, m - 1, m - 2, m - 3..m - 2),
    ] {
        assert_eq!(partition_range(n, p, c), Ok(w));
    }
}

fn axes_2_0() -> [SpatialAxis; 2] {
    [2, 0].map(|a| SpatialAxis::new::<3>(a).unwrap())
}

#[test]
fn local_ranges_respect_unsorted_decomposition() {
    assert_eq!(
        local_ranges_for([9, 5, 8], [2, 3], [1, 2], axes_2_0()),
        Ok([6..9, 0..5, 4..8])
    );
}

#[test]
fn shape_from_ranges_preserves_axis_order() {
    assert_eq!(shape_from_ranges(&[2..5, 0..7, 9..11]), [3, 7, 2]);
}

#[test]
fn local_ranges_report_the_failing_topology_axis() {
    let oob = GeometryError::ProcessCoordinateOutOfBounds {
        axis: 1,
        coordinate: 3,
        extent: 3,
    };
    assert_eq!(
        local_ranges_for([9, 5, 8], [2, 3], [0, 3], axes_2_0()),
        Err(oob)
    );
    let zero = GeometryError::ZeroProcessExtent { axis: 1 };
    assert_eq!(
        local_ranges_for([9, 5, 8], [2, 0], [0, 0], axes_2_0()),
        Err(zero)
    );
}

#[test]
fn column_major_offsets_validate_rank_bounds_and_overflow() {
    use GeometryError::*;
    let m = usize::MAX;
    for (s, i, w) in [
        (&[][..], &[][..], Ok(0)),
        (&[2, 3, 4], &[1, 2, 3], Ok(23)),
        (&[2, 3, 4], &[1, 0, 0], Ok(1)),
        (&[2, 3, 4], &[0, 1, 0], Ok(2)),
        (&[2, 3, 4], &[0, 0, 1], Ok(6)),
        (
            &[2, 3],
            &[1],
            Err(RankMismatch {
                shape_rank: 2,
                index_rank: 1,
            }),
        ),
        (
            &[2, 3],
            &[2, 0],
            Err(LocalIndexOutOfBounds {
                axis: 0,
                index: 2,
                extent: 2,
            }),
        ),
        (&[m, 2], &[m - 1, 1], Err(SizeOverflow)),
        (&[m, m], &[1, 1], Err(SizeOverflow)),
        (
            &[2, 0],
            &[0, 0],
            Err(LocalIndexOutOfBounds {
                axis: 1,
                index: 0,
                extent: 0,
            }),
        ),
    ] {
        assert_eq!(column_major_offset(s, i), w);
    }
}

proptest! {
    #[test]
    fn partitions_cover_the_domain_with_balanced_contiguous_ranges(
        length in any::<usize>(),
        parts in 1usize..32,
    ) {
        let mut boundary = 0;
        let mut total = 0usize;
        for coordinate in 0..parts {
            let range = partition_range(length, parts, coordinate).unwrap();
            prop_assert_eq!(range.start, boundary);
            prop_assert!(range.len() == length / parts || range.len() == length / parts + 1);
            total = total.checked_add(range.len()).unwrap();
            boundary = range.end;
        }
        prop_assert_eq!(total, length);
        prop_assert_eq!(boundary, length);
    }

    #[test]
    fn column_major_offsets_follow_nested_loop_order(shape in proptest::array::uniform3(1usize..8)) {
        let mut expected = 0;
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    prop_assert_eq!(column_major_offset(&shape, &[i, j, k]).unwrap(), expected);
                    expected += 1;
                }
            }
        }
    }
}
