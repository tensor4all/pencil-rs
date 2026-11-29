//! Portable-32 policy for [`check_mpi_global_payload`].
//!
//! These are pure unit tests: no MPI initialization, no allocation and no file
//! access. A 32-bit host is simulated by passing `u32::MAX` as `word_max`
//! (production passes `usize::MAX`, which is `u32::MAX` there). Every input
//! extent is representable in a 32-bit `usize`; this is not a native 32-bit MPI
//! measurement.
//!
//! Wire order is `[spatial..., extra..., count]`, matching
//! `prepare_metadata`'s `first.global_shape()` followed by the combined
//! `[extra..., count]` dims.

use super::{
    MPI_NAMED_APPEND_OPTIONS, MPI_NAMED_READ_OPTIONS, MPI_NAMED_WRITE_OPTIONS, MPI_READ,
    MPI_READ_OPTIONS, MPI_WRITE, MPI_WRITE_OPTIONS, check_mpi_global_payload,
};
use crate::IoError;

const PORTABLE_32_WORD_MAX: u64 = u32::MAX as u64;

const NAMED_OPS: [(&str, u64); 3] = [
    ("named write", MPI_NAMED_WRITE_OPTIONS),
    ("named append", MPI_NAMED_APPEND_OPTIONS),
    ("named read", MPI_NAMED_READ_OPTIONS),
];

const ANONYMOUS_OPS: [(&str, u64); 4] = [
    ("anonymous write", MPI_WRITE),
    ("anonymous write options", MPI_WRITE_OPTIONS),
    ("anonymous read", MPI_READ),
    ("anonymous read options", MPI_READ_OPTIONS),
];

const ANONYMOUS_READ_OPS: [(&str, u64); 2] = [
    ("anonymous read", MPI_READ),
    ("anonymous read options", MPI_READ_OPTIONS),
];

const ANONYMOUS_WRITE_OPS: [(&str, u64); 2] = [
    ("anonymous write", MPI_WRITE),
    ("anonymous write options", MPI_WRITE_OPTIONS),
];

fn expect_ok(case: &str, result: Result<(), IoError>) {
    if let Err(error) = result {
        panic!("{case}: expected Ok, got Err({error:?})");
    }
}

fn expect_size_limit(case: &str, result: Result<(), IoError>, what: &'static str) {
    match result {
        Ok(()) => panic!("{case}: expected IoError::SizeLimit {{ what: {what:?} }}, got Ok"),
        Err(IoError::SizeLimit { what: actual }) => {
            assert_eq!(actual, what, "{case}: unexpected SizeLimit what");
        }
        Err(other) => {
            panic!("{case}: expected IoError::SizeLimit {{ what: {what:?} }}, got {other:?}");
        }
    }
}

#[test]
fn named_mpi_rejects_word_overflow_before_zero() {
    // Wire-order prefix 2 * 1 * 65536 * 32768 = 2^32 crosses the 32-bit usize
    // word before the trailing zero extent is reached. The named record keeps
    // the wire values as u64, but its scanner converts them to native `usize`
    // and folds checked, so on a 32-bit host the intermediate product overflows
    // before the zero. The zero must not hide the earlier overflow.
    let global: &[usize] = &[2, 1];
    let combined_extra: &[usize] = &[65536, 32768, 0, 2];
    for (label, operation) in NAMED_OPS {
        expect_size_limit(
            label,
            check_mpi_global_payload(operation, global, combined_extra, 4, PORTABLE_32_WORD_MAX),
            "global element count",
        );
    }

    // Contrast: the anonymous wire prefix is u64, so the same [.., 0, 2] shape
    // is a legal zero-extent (empty) payload for every anonymous operation.
    for (label, operation) in ANONYMOUS_OPS {
        expect_ok(
            label,
            check_mpi_global_payload(operation, global, combined_extra, 4, PORTABLE_32_WORD_MAX),
        );
    }
}

#[test]
fn anonymous_mpi_read_accepts_u64_global_payload() {
    // 32768 * 32768 * 2 elements * 2 bytes = 2^32 payload bytes: it exceeds a
    // 32-bit size_t but is a legal u64 payload. The reader's global
    // representation is u64, so `word_max` is not a cap on the read global
    // element count; local/rank limits are separate (four 2^30-byte chunks,
    // each <= c_int).
    let global: &[usize] = &[32768, 32768];
    let combined_extra: &[usize] = &[2];
    for (label, operation) in ANONYMOUS_READ_OPS {
        expect_ok(
            label,
            check_mpi_global_payload(operation, global, combined_extra, 2, PORTABLE_32_WORD_MAX),
        );
    }

    // Writers and named records keep their own representation, so the same
    // payload is still rejected as exceeding a 32-bit byte count.
    for (label, operation) in ANONYMOUS_WRITE_OPS.into_iter().chain(NAMED_OPS) {
        expect_size_limit(
            label,
            check_mpi_global_payload(operation, global, combined_extra, 2, PORTABLE_32_WORD_MAX),
            "global payload bytes",
        );
    }

    // 32768 * 65536 * 2 elements = 2^32 elements: the reader keeps the u64
    // global count and does not apply `word_max` to it (local/rank limits are
    // separate), so the read is accepted and this is not a read-side
    // element-count hole. Writers keep the 32-bit byte count and report the
    // payload bytes. A named scanner converts the wire u64 extents to usize and
    // its checked fold rejects them; the `SizeLimit` label asserted here is the
    // collection preflight helper's contract, not the scanner's own label, and
    // the scanner may first convert the payload bytes to usize, so it need not
    // return the same label.
    let wide_global: &[usize] = &[32768, 65536];
    let wide_extra: &[usize] = &[2];
    for (label, operation) in ANONYMOUS_READ_OPS {
        expect_ok(
            label,
            check_mpi_global_payload(operation, wide_global, wide_extra, 1, PORTABLE_32_WORD_MAX),
        );
    }
    for (label, operation) in ANONYMOUS_WRITE_OPS {
        expect_size_limit(
            label,
            check_mpi_global_payload(operation, wide_global, wide_extra, 1, PORTABLE_32_WORD_MAX),
            "global payload bytes",
        );
    }
    for (label, operation) in NAMED_OPS {
        expect_size_limit(
            label,
            check_mpi_global_payload(operation, wide_global, wide_extra, 1, PORTABLE_32_WORD_MAX),
            "global element count",
        );
    }
}

#[test]
fn mpi_collection_preserves_wire_overflow_and_valid_empty() {
    // A u64 fold that overflows mid-way stays an element-count error even
    // though a later zero extent would make the mathematical product zero.
    let overflowing: &[usize] = &[65536, 65536, 65536, 65536];
    let zero_last: &[usize] = &[65536, 0];
    for (label, operation) in ANONYMOUS_READ_OPS {
        expect_size_limit(
            label,
            check_mpi_global_payload(operation, overflowing, zero_last, 1, PORTABLE_32_WORD_MAX),
            "global element count",
        );
    }

    // Reaching the zero first stays a valid empty payload for every operation.
    // The zero is the first extra extent, not a spatial extent: a Pencil rejects
    // zero spatial extents, so the spatial shape stays positive and the counted
    // shape is constructible.
    let empty_global: &[usize] = &[2, 3];
    let empty_extra: &[usize] = &[0, 65536, 65536, 2];
    for (label, operation) in ANONYMOUS_OPS.into_iter().chain(NAMED_OPS) {
        expect_ok(
            label,
            check_mpi_global_payload(
                operation,
                empty_global,
                empty_extra,
                4,
                PORTABLE_32_WORD_MAX,
            ),
        );
    }

    // 65536 * 65536 * 1073741824 elements = 2^62 is a legal u64 element count,
    // but 2^62 * 4 bytes overflows u64: an anonymous read still rejects the
    // global payload bytes. `u64::MAX` is the 64-bit production word limit, so
    // the element-count bound does not mask the byte-product overflow.
    let u64_elements: &[usize] = &[65536, 65536];
    let u64_extra: &[usize] = &[1073741824];
    for (label, operation) in ANONYMOUS_READ_OPS {
        expect_size_limit(
            label,
            check_mpi_global_payload(operation, u64_elements, u64_extra, 4, u64::MAX),
            "global payload bytes",
        );
    }
}
