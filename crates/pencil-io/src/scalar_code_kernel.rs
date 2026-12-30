//! Standalone on-disk scalar code/width table (`PencilSpec.Impl.ScalarCodeKernel`).

/// The canonical width of a supported on-disk scalar `code`, or `None`.
pub const fn scalar_width(code: u64) -> Option<usize> {
    match code {
        5 => Some(4),
        7 => Some(8),
        9 => Some(4),
        10 => Some(8),
        11 => Some(8),
        12 => Some(16),
        _ => None,
    }
}

/// Appends the 4 little-endian two's-complement bytes of `value` to `out`
/// (`IoElement::encode_le` for `i32`).
#[inline]
pub fn encode_i32_le(value: i32, out: &mut Vec<u8>) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Appends the 8 little-endian two's-complement bytes of `value` to `out`
/// (`IoElement::encode_le` for `i64`).
#[inline]
pub fn encode_i64_le(value: i64, out: &mut Vec<u8>) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// The `i32` whose little-endian two's-complement bytes are `bytes[..4]`
/// (`IoElement::decode_le` for `i32`; callers pass exactly 4 bytes). Indexing
/// the last byte first lets the optimizer drop the other bounds checks.
#[inline]
pub fn decode_i32_le(bytes: &[u8]) -> i32 {
    let last = bytes[3];
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], last])
}

/// The `i64` whose little-endian two's-complement bytes are `bytes[..8]`
/// (`IoElement::decode_le` for `i64`; callers pass exactly 8 bytes).
#[inline]
pub fn decode_i64_le(bytes: &[u8]) -> i64 {
    let last = bytes[7];
    i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], last,
    ])
}
