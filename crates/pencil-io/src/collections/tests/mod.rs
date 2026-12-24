//! Portable-32 policy for [`check_mpi_global_payload`].
//!
//! Pure unit tests simulating a 32-bit host by passing `u32::MAX` as `word_max`
//! (`usize::MAX` on 32-bit). Wire order is `[spatial..., extra..., count]`.

use super::{PayloadKind, check_mpi_global_payload};
use crate::IoError;

const PORTABLE_32_WORD_MAX: u64 = u32::MAX as u64;
const ALL_OPS: [(&str, PayloadKind); 3] = [
    ("anonymous write", PayloadKind::Write),
    ("anonymous read", PayloadKind::Read),
    ("named record", PayloadKind::Named),
];

fn expect_case(
    case: &str,
    operation: PayloadKind,
    global: &[usize],
    extra: &[usize],
    width: usize,
    word_max: u64,
    expected_limit: Option<&'static str>,
) {
    let result = check_mpi_global_payload(operation, global, extra, width, word_max);
    match (expected_limit, result) {
        (None, Ok(())) => {}
        (None, Err(error)) => panic!("{case}: expected Ok, got Err({error:?})"),
        (Some(what), Err(IoError::SizeLimit { what: actual })) => {
            assert_eq!(actual, what, "{case}: unexpected SizeLimit what");
        }
        (Some(what), other) => {
            panic!("{case}: expected IoError::SizeLimit {{ what: {what:?} }}, got {other:?}");
        }
    }
}

#[test]
fn named_mpi_rejects_word_overflow_before_zero() {
    // Prefix 2 * 1 * 65536 * 32768 = 2^32 crosses 32-bit usize before trailing zero;
    // named scanner rejects it, while u64 anonymous wire prefix accepts the zero-extent payload.
    for (label, op, limit) in [
        (
            "named record",
            PayloadKind::Named,
            Some("global element count"),
        ),
        ("anonymous write", PayloadKind::Write, None),
        ("anonymous read", PayloadKind::Read, None),
    ] {
        expect_case(
            label,
            op,
            &[2, 1],
            &[65536, 32768, 0, 2],
            4,
            PORTABLE_32_WORD_MAX,
            limit,
        );
    }
}

#[test]
fn anonymous_mpi_read_accepts_u64_global_payload() {
    // Reader keeps u64 global count (2^32 bytes and 2^32 elements accepted);
    // 32-bit writer reports byte limit and named scanner reports byte or element limit.
    for (global, width, named_what) in [
        (&[32768usize, 32768][..], 2, "global payload bytes"),
        (&[32768, 65536][..], 1, "global element count"),
    ] {
        for (label, op, limit) in [
            ("anonymous read", PayloadKind::Read, None),
            (
                "anonymous write",
                PayloadKind::Write,
                Some("global payload bytes"),
            ),
            ("named record", PayloadKind::Named, Some(named_what)),
        ] {
            expect_case(label, op, global, &[2], width, PORTABLE_32_WORD_MAX, limit);
        }
    }
}

#[test]
fn mpi_collection_preserves_wire_overflow_and_valid_empty() {
    // u64 fold overflowing mid-way stays an element-count error despite trailing zero.
    expect_case(
        "anonymous read",
        PayloadKind::Read,
        &[65536, 65536, 65536, 65536],
        &[65536, 0],
        1,
        PORTABLE_32_WORD_MAX,
        Some("global element count"),
    );
    // Leading zero extra extent makes payload validly empty for all operations.
    for (label, op) in ALL_OPS {
        expect_case(
            label,
            op,
            &[2, 3],
            &[0, 65536, 65536, 2],
            4,
            PORTABLE_32_WORD_MAX,
            None,
        );
    }
    // 2^62 elements fit u64, but * 4 bytes overflows u64 even at 64-bit word_max.
    expect_case(
        "anonymous read",
        PayloadKind::Read,
        &[65536, 65536],
        &[1073741824],
        4,
        u64::MAX,
        Some("global payload bytes"),
    );
}
