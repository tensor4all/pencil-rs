//! Little-endian wire words, the named MPI report and container headers, the
//! MPI v1 header checks and subarray limits, the named MPI record layout,
//! header and acceptance rules, and the MPI collection payload limits of
//! `pencil-io`.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/MpiProtocolKernel.lean`.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MpiProtocolKernelError {
    InvalidMagic,
    InvalidVersion,
    InvalidHeaderDimensions,
    InvalidHeaderLength,
    InvalidHeader,
    RankLimit,
    LocalByteLimit,
    IntOverflow,
    GlobalElementLimit,
    GlobalPayloadLimit,
    OutOfBounds,
}

/// The fixed fields of an MPI v1 header prefix, before validation.
#[derive(Clone, Copy)]
pub struct V1PrefixFields {
    pub header_len: u64,
    pub n: u64,
    pub type_code: u64,
    pub width: u64,
    pub extra_rank: u64,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub grid_rank: u64,
}

/// The lengths and end offset of a structurally valid named MPI record header.
#[derive(Clone, Copy)]
pub struct NamedRecordHeader {
    pub name_len: usize,
    pub metadata_len: usize,
    pub payload_len: usize,
    pub end_offset: usize,
    pub body_len: usize,
}

/// Which counts one collection payload check holds to `word_max`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GlobalPayloadKind {
    /// An anonymous writer keeps the final element and byte counts.
    Write,
    /// An anonymous reader keeps only the `u64` global count.
    Read,
    /// A named record keeps every wire prefix and the final payload bytes.
    Named,
}

/// How this version treats a named record's scalar code and width.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NamedRecordScalar {
    Supported,
    /// A retired code stored with its historical width.
    Retired,
}

/// An accepted named record: its payload bytes and scalar status.
#[derive(Clone, Copy)]
pub struct NamedRecordCheck {
    pub payload_bytes: usize,
    pub scalar: NamedRecordScalar,
}

const V1_MAGIC: [u8; 8] = *b"PENCILIO";
const NAMED_MAGIC: [u8; 8] = *b"PIONAM04";
const RECORD_MAGIC: [u8; 8] = *b"PIOREC04";
const FORMAT_VERSION: u64 = 4;
const V1_PREFIX_BYTES: u64 = 96;
const NAMED_CONTAINER_BYTES: u64 = 32;
const NAMED_RECORD_HEADER_BYTES: u64 = 72;
const MAX_HEADER_BYTES: u64 = 1024 * 1024;
const MAX_NAME: u64 = 1024;
const MAX_PROTOCOL_RANK: usize = 1024;

// Callers keep `offset + 8 <= bytes.len()`. Indexing the last byte first lets
// the optimizer drop the other seven bounds checks.
fn le_word(bytes: &[u8], offset: usize) -> u64 {
    let last = bytes[offset + 7];
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        last,
    ])
}

// Callers keep `offset + 8 <= bytes.len()`; the last byte goes first, as in
// `le_word`.
fn put_word(bytes: &mut [u8], offset: usize, value: u64) {
    let word = value.to_le_bytes();
    bytes[offset + 7] = word[7];
    bytes[offset] = word[0];
    bytes[offset + 1] = word[1];
    bytes[offset + 2] = word[2];
    bytes[offset + 3] = word[3];
    bytes[offset + 4] = word[4];
    bytes[offset + 5] = word[5];
    bytes[offset + 6] = word[6];
}

fn word_fits(bytes: &[u8], offset: usize) -> bool {
    offset <= bytes.len() && bytes.len() - offset >= 8
}

pub fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    if !word_fits(bytes, offset) {
        return None;
    }
    Some(le_word(bytes, offset))
}

/// Leaves `bytes` unchanged on `OutOfBounds`.
pub fn write_u64_le(
    bytes: &mut [u8],
    offset: usize,
    value: u64,
) -> Result<(), MpiProtocolKernelError> {
    if !word_fits(bytes, offset) {
        return Err(MpiProtocolKernelError::OutOfBounds);
    }
    put_word(bytes, offset, value);
    Ok(())
}

pub fn encode_named_report(fields: [u64; 5]) -> [u8; 40] {
    let mut report = [0u8; 40];
    put_word(&mut report, 0, fields[0]);
    put_word(&mut report, 8, fields[1]);
    put_word(&mut report, 16, fields[2]);
    put_word(&mut report, 24, fields[3]);
    put_word(&mut report, 32, fields[4]);
    report
}

pub fn decode_named_report(report: &[u8; 40]) -> [u64; 5] {
    [
        le_word(report, 0),
        le_word(report, 8),
        le_word(report, 16),
        le_word(report, 24),
        le_word(report, 32),
    ]
}

/// Magic, version, header size and a zero reserved word.
pub fn named_container_header() -> [u8; 32] {
    let mut header = [0u8; 32];
    put_word(&mut header, 0, u64::from_le_bytes(NAMED_MAGIC));
    put_word(&mut header, 8, FORMAT_VERSION);
    put_word(&mut header, 16, NAMED_CONTAINER_BYTES);
    header
}

pub fn valid_named_container_header(header: &[u8; 32]) -> bool {
    le_word(header, 0) == u64::from_le_bytes(NAMED_MAGIC)
        && le_word(header, 8) == FORMAT_VERSION
        && le_word(header, 16) == NAMED_CONTAINER_BYTES
        && le_word(header, 24) == 0
}

pub fn check_v1_magic_and_version(prefix: &[u8; 96]) -> Result<(), MpiProtocolKernelError> {
    if le_word(prefix, 0) != u64::from_le_bytes(V1_MAGIC) {
        return Err(MpiProtocolKernelError::InvalidMagic);
    }
    if le_word(prefix, 8) != FORMAT_VERSION {
        return Err(MpiProtocolKernelError::InvalidVersion);
    }
    Ok(())
}

pub fn read_v1_commit_word(prefix: &[u8; 96]) -> u64 {
    le_word(prefix, 24)
}

pub fn read_v1_prefix_fields(prefix: &[u8; 96]) -> V1PrefixFields {
    V1PrefixFields {
        header_len: le_word(prefix, 16),
        n: le_word(prefix, 32),
        type_code: le_word(prefix, 40),
        width: le_word(prefix, 48),
        extra_rank: le_word(prefix, 56),
        payload_offset: le_word(prefix, 64),
        payload_bytes: le_word(prefix, 72),
        grid_rank: le_word(prefix, 80),
    }
}

pub fn check_v1_reserved(prefix: &[u8; 96]) -> bool {
    le_word(prefix, 88) == 0
}

/// The prefix plus the `global`, `extra`, writer-grid and permutation words.
pub fn v1_expected_header_len(
    n: u64,
    extra_rank: u64,
    grid_rank: u64,
) -> Result<u64, MpiProtocolKernelError> {
    let count = match n.checked_add(extra_rank) {
        Some(count) => count,
        None => return Err(MpiProtocolKernelError::InvalidHeaderDimensions),
    };
    let count = match count.checked_add(grid_rank) {
        Some(count) => count,
        None => return Err(MpiProtocolKernelError::InvalidHeaderDimensions),
    };
    let count = match count.checked_add(n) {
        Some(count) => count,
        None => return Err(MpiProtocolKernelError::InvalidHeaderDimensions),
    };
    let bytes = match count.checked_mul(8) {
        Some(bytes) => bytes,
        None => return Err(MpiProtocolKernelError::InvalidHeaderLength),
    };
    match bytes.checked_add(V1_PREFIX_BYTES) {
        Some(bytes) => Ok(bytes),
        None => Err(MpiProtocolKernelError::InvalidHeaderLength),
    }
}

/// A declared length that does not fit `usize` is `InvalidHeader`; one outside
/// the prefix/maximum bounds or past the file end is `InvalidHeaderLength`.
// Pinned Aeneas does not model `RangeInclusive::contains`.
#[allow(clippy::manual_range_contains)]
pub fn v1_declared_header_len(
    declared: u64,
    file_size: u64,
) -> Result<usize, MpiProtocolKernelError> {
    if declared > usize::MAX as u64 {
        return Err(MpiProtocolKernelError::InvalidHeader);
    }
    if declared < V1_PREFIX_BYTES || declared > MAX_HEADER_BYTES || declared > file_size {
        return Err(MpiProtocolKernelError::InvalidHeaderLength);
    }
    Ok(declared as usize)
}

/// True when the payload ends exactly at the file end.
pub fn check_payload_tail(payload_offset: u64, payload_bytes: u64, file_size: u64) -> bool {
    match payload_offset.checked_add(payload_bytes) {
        Some(end) => end == file_size,
        None => false,
    }
}

pub fn checked_local_byte_count(
    elements: usize,
    width: usize,
    limit: usize,
) -> Result<usize, MpiProtocolKernelError> {
    match elements.checked_mul(width) {
        Some(bytes) => {
            if bytes > limit {
                Err(MpiProtocolKernelError::LocalByteLimit)
            } else {
                Ok(bytes)
            }
        }
        None => Err(MpiProtocolKernelError::LocalByteLimit),
    }
}

/// The subarray rank: the spatial and extra axes plus the byte axis.
pub fn mpi_subarray_rank(
    spatial_rank: usize,
    extra_rank: usize,
) -> Result<usize, MpiProtocolKernelError> {
    let axes = match spatial_rank.checked_add(extra_rank) {
        Some(axes) => axes,
        None => return Err(MpiProtocolKernelError::RankLimit),
    };
    if axes >= MAX_PROTOCOL_RANK {
        return Err(MpiProtocolKernelError::RankLimit);
    }
    Ok(axes + 1)
}

pub fn checked_mpi_c_int(value: usize) -> Result<i32, MpiProtocolKernelError> {
    if value > i32::MAX as usize {
        return Err(MpiProtocolKernelError::IntOverflow);
    }
    Ok(value as i32)
}

/// Checks the declared spatial/extra ranks and the metadata length they imply,
/// returning the combined rank.
pub fn named_record_layout(
    spatial: usize,
    extra_rank: usize,
    metadata_len: usize,
) -> Option<usize> {
    if spatial == 0 || spatial > MAX_PROTOCOL_RANK || extra_rank > MAX_PROTOCOL_RANK {
        return None;
    }
    let rank = spatial + extra_rank;
    if rank > MAX_PROTOCOL_RANK || metadata_len != 16 + rank * 8 {
        return None;
    }
    Some(rank)
}

/// Parses one 72-byte record header at `cursor`. The scalar type and width
/// words are left to the caller.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn parse_named_record_header(
    rh: &[u8; 72],
    cursor: usize,
    file_size: usize,
) -> Option<NamedRecordHeader> {
    if le_word(rh, 0) != u64::from_le_bytes(RECORD_MAGIC)
        || le_word(rh, 8) != FORMAT_VERSION
        || le_word(rh, 64) != 0
    {
        return None;
    }
    let name_len = le_word(rh, 16);
    let metadata_len = le_word(rh, 24);
    let payload_len = le_word(rh, 32);
    let total = le_word(rh, 40);
    if name_len == 0 || name_len > MAX_NAME || metadata_len > MAX_HEADER_BYTES {
        return None;
    }
    // The name and metadata bounds keep this sum far below `u64::MAX`.
    let body_len = name_len + metadata_len;
    let minimum = match (NAMED_RECORD_HEADER_BYTES + body_len).checked_add(payload_len) {
        Some(minimum) => minimum,
        None => return None,
    };
    let minimum = match minimum.checked_add(8) {
        Some(minimum) => minimum,
        None => return None,
    };
    if minimum != total {
        return None;
    }
    let end_offset = match (cursor as u64).checked_add(total) {
        Some(end) => end,
        None => return None,
    };
    // `end_offset <= file_size` makes every length below fit `usize`.
    if end_offset > file_size as u64 || end_offset > i64::MAX as u64 {
        return None;
    }
    Some(NamedRecordHeader {
        name_len: name_len as usize,
        metadata_len: metadata_len as usize,
        payload_len: payload_len as usize,
        end_offset: end_offset as usize,
        body_len: body_len as usize,
    })
}

// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn checked_product(start: usize, values: &[usize]) -> Option<usize> {
    let mut product = start;
    let mut axis = 0;
    while axis < values.len() {
        product = match product.checked_mul(values[axis]) {
            Some(next) => next,
            None => return None,
        };
        axis += 1;
    }
    Some(product)
}

/// Accepts a record with a valid layout and name, a checked left-to-right
/// element product, a known scalar status and `elements * width` bytes. A
/// `declared_payload` must equal those bytes; `None` derives it instead.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn check_named_record(
    width: usize,
    metadata_len: usize,
    declared_payload: Option<usize>,
    global: &[usize],
    extra: &[usize],
    name_valid: bool,
    scalar_status: Option<NamedRecordScalar>,
) -> Option<NamedRecordCheck> {
    if named_record_layout(global.len(), extra.len(), metadata_len).is_none() || !name_valid {
        return None;
    }
    let elements = match checked_product(1, global) {
        Some(elements) => elements,
        None => return None,
    };
    let elements = match checked_product(elements, extra) {
        Some(elements) => elements,
        None => return None,
    };
    let scalar = match scalar_status {
        Some(scalar) => scalar,
        None => return None,
    };
    let payload_bytes = match elements.checked_mul(width) {
        Some(bytes) => bytes,
        None => return None,
    };
    let declared_matches = match declared_payload {
        Some(declared) => declared == payload_bytes,
        None => true,
    };
    if !declared_matches {
        return None;
    }
    Some(NamedRecordCheck {
        payload_bytes,
        scalar,
    })
}

// Every `u64` prefix stays within `cap`; an overflow is also a failure.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn checked_prefix_u64(start: u64, values: &[usize], cap: u64) -> Option<u64> {
    let mut product = start;
    let mut axis = 0;
    while axis < values.len() {
        product = match product.checked_mul(values[axis] as u64) {
            Some(next) => next,
            None => return None,
        };
        if product > cap {
            return None;
        }
        axis += 1;
    }
    Some(product)
}

/// Folds `[global..., combined_extra...]` left to right as `u64`, so an
/// overflowing prefix is reported before a later zero extent can hide it.
///
/// Named records keep every prefix and the final element and byte counts
/// within `word_max`; anonymous writers keep the final counts; anonymous
/// readers reject only a `u64` overflow.
pub fn check_mpi_global_payload(
    kind: GlobalPayloadKind,
    global: &[usize],
    combined_extra: &[usize],
    width: usize,
    word_max: u64,
) -> Result<(), MpiProtocolKernelError> {
    let cap = match kind {
        GlobalPayloadKind::Named => word_max,
        GlobalPayloadKind::Write | GlobalPayloadKind::Read => u64::MAX,
    };
    let elements = match checked_prefix_u64(1, global, cap) {
        Some(elements) => elements,
        None => return Err(MpiProtocolKernelError::GlobalElementLimit),
    };
    let elements = match checked_prefix_u64(elements, combined_extra, cap) {
        Some(elements) => elements,
        None => return Err(MpiProtocolKernelError::GlobalElementLimit),
    };
    let bytes = match elements.checked_mul(width as u64) {
        Some(bytes) => bytes,
        None => return Err(MpiProtocolKernelError::GlobalPayloadLimit),
    };
    match kind {
        GlobalPayloadKind::Read => Ok(()),
        GlobalPayloadKind::Write | GlobalPayloadKind::Named => {
            if elements > word_max || bytes > word_max {
                Err(MpiProtocolKernelError::GlobalPayloadLimit)
            } else {
                Ok(())
            }
        }
    }
}
