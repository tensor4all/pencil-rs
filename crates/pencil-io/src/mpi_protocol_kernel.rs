//! Standalone MPI wire, record, chunked, raw, options, and catalog kernels (`PencilSpec.Impl.MpiProtocolKernel`).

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
    InvalidChunkedMetadata,
    RawGlobalPayload,
    RawPayloadEnd,
    RawOffset,
    InvalidComponentWidth,
    LengthNotMultiple,
    DescriptorSizeLimit,
    CatalogBytesLimit,
}

/// The fixed fields of an MPI v1 header prefix, before validation.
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
pub struct NamedRecordHeader {
    pub name_len: usize,
    pub metadata_len: usize,
    pub payload_len: usize,
    pub end_offset: usize,
    pub body_len: usize,
}

/// Which counts one collection payload check holds to `word_max`.
pub enum GlobalPayloadKind {
    Write,
    Read,
    Named,
}

/// How this version treats a stored scalar code and width.
pub enum StoredScalarStatus {
    Supported,
    Retired,
    Unknown,
}

/// How this version treats a named record's scalar code and width.
pub enum NamedRecordScalar {
    Supported,
    Retired,
}

/// Classifies one stored scalar `width` from the canonical supported width (`0` when the code is
/// not supported) and the retired width (`0` when the code is not retired). Supported codes must
/// match the canonical width; a retired code is `Retired`, but with `strict` it is `Retired` only
/// at its historical width (named records) and `Unknown` otherwise.
pub fn scalar_status(
    supported_width: u64,
    retired_width: u64,
    width: u64,
    strict: bool,
) -> StoredScalarStatus {
    if supported_width != 0 && width == supported_width {
        StoredScalarStatus::Supported
    } else if retired_width != 0 {
        if strict && width != retired_width {
            StoredScalarStatus::Unknown
        } else {
            StoredScalarStatus::Retired
        }
    } else {
        StoredScalarStatus::Unknown
    }
}

/// An accepted named record: its payload bytes and scalar status.
pub struct NamedRecordCheck {
    pub payload_bytes: u64,
    pub scalar: NamedRecordScalar,
}

pub const V1_MAGIC: [u8; 8] = *b"PENCILIO";
const NAMED_MAGIC: [u8; 8] = *b"PIONAM04";
pub const RECORD_MAGIC: [u8; 8] = *b"PIOREC04";
const FORMAT_VERSION: u64 = 4;
pub const V1_PREFIX_BYTES: u64 = 96;
pub const NAMED_CONTAINER_BYTES: u64 = 32;
pub const NAMED_RECORD_HEADER_BYTES: u64 = 72;
const MAX_HEADER_BYTES: u64 = 1024 * 1024;
pub const MAX_NAME: u64 = 1024;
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

pub fn v1_ranks_valid(n: u64, extra_rank: u64, grid_rank: u64, catalog: bool) -> bool {
    let max = MAX_PROTOCOL_RANK as u64;
    if n > max || extra_rank > max {
        return false;
    }
    let base = (n + extra_rank <= max) & (grid_rank <= max);
    if catalog {
        base & (n != 0) & (grid_rank != 0)
    } else {
        base & (grid_rank <= n)
    }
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

/// A declared length that does not fit `usize` is `InvalidHeader`; one outside the
/// prefix/maximum bounds or past the file end is `InvalidHeaderLength`.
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

/// The first MPI byte-subarray word above `c_int`.
pub enum SubarrayWordError {
    GlobalDimension,
    LocalDimension,
    Start,
    ElementWidth,
}

/// Writes the MPI byte-subarray words in native C order. Native position `p` below
/// `global.len() + extra.len()` is logical axis `global.len() + extra.len() - 1 - p` of
/// `[spatial..., extra...]`: spatial axis `a` gives `global[a]`, `local[a]` and `starts[a]`, extra
/// axis `e` gives `extra[e]`, `extra[e]` and 0. The last position is the element byte axis
/// (`width`, `width`, 0). Words are checked against `c_int` per position in the order global,
/// local, start, and the width last, so `Err` names the first failing word. Each output has
/// `global.len() + extra.len() + 1` words.
#[allow(clippy::too_many_arguments)]
pub fn mpi_subarray_words(
    global: &[usize],
    extra: &[usize],
    local: &[usize],
    starts: &[usize],
    width: usize,
    global_out: &mut [i32],
    local_out: &mut [i32],
    starts_out: &mut [i32],
) -> Result<(), SubarrayWordError> {
    let spatial = global.len();
    let total = spatial + extra.len();
    let mut pos = 0;
    while pos < total {
        let logical = total - 1 - pos;
        let (g, l, s) = if logical < spatial {
            (global[logical], local[logical], starts[logical])
        } else {
            let e = extra[logical - spatial];
            (e, e, 0)
        };
        let g = match checked_mpi_c_int(g) {
            Ok(word) => word,
            Err(_) => return Err(SubarrayWordError::GlobalDimension),
        };
        let l = match checked_mpi_c_int(l) {
            Ok(word) => word,
            Err(_) => return Err(SubarrayWordError::LocalDimension),
        };
        let s = match checked_mpi_c_int(s) {
            Ok(word) => word,
            Err(_) => return Err(SubarrayWordError::Start),
        };
        global_out[pos] = g;
        local_out[pos] = l;
        starts_out[pos] = s;
        pos += 1;
    }
    let width = match checked_mpi_c_int(width) {
        Ok(word) => word,
        Err(_) => return Err(SubarrayWordError::ElementWidth),
    };
    global_out[total] = width;
    local_out[total] = width;
    starts_out[total] = 0;
    Ok(())
}

/// A rank skips the native subarray when it has no local bytes or an extra extent is zero.
pub fn subarray_empty(local_bytes: usize, extra: &[usize]) -> bool {
    if local_bytes == 0 {
        return true;
    }
    let mut axis = 0;
    while axis < extra.len() {
        if extra[axis] == 0 {
            return true;
        }
        axis += 1;
    }
    false
}

/// Checks the declared spatial/extra ranks and the metadata length they imply, returning the
/// combined rank.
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

/// Parses one 72-byte record header at `cursor`. The scalar type and width words are left to
/// the caller.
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

/// Accepts a record with a valid layout and name, a checked left-to-right `u64` element product, a
/// known scalar status and `elements * width` bytes in `u64` on every target. A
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
    let elements = match checked_prefix_u64(1, global, u64::MAX) {
        Some(elements) => elements,
        None => return None,
    };
    let elements = match checked_prefix_u64(elements, extra, u64::MAX) {
        Some(elements) => elements,
        None => return None,
    };
    let scalar = match scalar_status {
        Some(scalar) => scalar,
        None => return None,
    };
    let payload_bytes = match elements.checked_mul(width as u64) {
        Some(bytes) => bytes,
        None => return None,
    };
    let declared_matches = match declared_payload {
        Some(declared) => declared as u64 == payload_bytes,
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

/// Folds `[global..., combined_extra...]` left to right as `u64`, so an overflowing prefix is
/// reported before a later zero extent can hide it. Named records keep every prefix and the
/// final element and byte counts within `word_max`; anonymous writers keep the final counts;
/// anonymous readers reject only a `u64` overflow.
pub fn check_mpi_global_payload(
    kind: GlobalPayloadKind,
    global: &[usize],
    combined_extra: &[usize],
    width: usize,
    word_max: u64,
) -> Result<(), MpiProtocolKernelError> {
    let (cap, enforce) = match kind {
        GlobalPayloadKind::Named => (word_max, true),
        GlobalPayloadKind::Write => (u64::MAX, true),
        GlobalPayloadKind::Read => (u64::MAX, false),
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
    if enforce && (elements > word_max || bytes > word_max) {
        Err(MpiProtocolKernelError::GlobalPayloadLimit)
    } else {
        Ok(())
    }
}

// Chunked MPI (`PNCHUNK4`) framing and raw MPI payload checks.

pub const CHUNKED_MAGIC: [u8; 8] = *b"PNCHUNK4";
pub const CHUNKED_VERSION: u64 = 4;
pub const CHUNKED_PREFIX_BYTES: usize = 96;

/// The chunked header length and the payload end offset.
pub struct ChunkedHeaderGeometry {
    pub header_len: usize,
    pub end: usize,
}

/// The raw payload start as an `MPI_Offset` and its end.
pub struct RawPayloadBounds {
    pub offset: i64,
    pub end: u64,
}

fn has_zero_usize(values: &[usize]) -> bool {
    let mut axis = 0;
    while axis < values.len() {
        if values[axis] == 0 {
            return true;
        }
        axis += 1;
    }
    false
}

/// A zero extent makes the product zero, even after an overflowing prefix.
fn product_zero_first_usize(values: &[usize]) -> Option<usize> {
    if has_zero_usize(values) {
        return Some(0);
    }
    checked_product(1, values)
}

fn axes_distinct_in_range(axes: &[usize], n: usize) -> bool {
    let mut seen = [false; MAX_PROTOCOL_RANK];
    let mut i = 0;
    while i < axes.len() {
        let axis = axes[i];
        if axis >= n || axis >= MAX_PROTOCOL_RANK || seen[axis] {
            return false;
        }
        seen[axis] = true;
        i += 1;
    }
    true
}

// Callers keep `start + width <= bytes.len()`.
fn reverse_one_chunk(bytes: &mut [u8], start: usize, width: usize) {
    let mut low = start;
    let mut high = start + width;
    while high - low > 1 {
        high -= 1;
        bytes.swap(low, high);
        low += 1;
    }
}

/// Checks the identity and declared length of a chunked prefix and returns that length.
// Pinned Aeneas does not model `RangeInclusive::contains`.
#[allow(clippy::manual_range_contains)]
pub fn chunked_validate_prefix(
    prefix: &[u8],
    file_size: usize,
) -> Result<usize, MpiProtocolKernelError> {
    if prefix.len() != CHUNKED_PREFIX_BYTES
        || le_word(prefix, 0) != u64::from_le_bytes(CHUNKED_MAGIC)
        || le_word(prefix, 8) != CHUNKED_VERSION
    {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    let len = le_word(prefix, 16);
    if len > usize::MAX as u64
        || len < CHUNKED_PREFIX_BYTES as u64
        || len > MAX_HEADER_BYTES
        || len > file_size as u64
    {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    Ok(len as usize)
}

/// Checks the identity, header length and file size words of a full chunked header and returns
/// its `(type_code, width)` words.
pub fn chunked_parse_scalar_header(
    bytes: &[u8],
    file_size: usize,
) -> Result<(u64, u64), MpiProtocolKernelError> {
    if bytes.len() < CHUNKED_PREFIX_BYTES
        || le_word(bytes, 0) != u64::from_le_bytes(CHUNKED_MAGIC)
        || le_word(bytes, 8) != CHUNKED_VERSION
        || le_word(bytes, 16) != bytes.len() as u64
        || le_word(bytes, 24) != file_size as u64
    {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    let type_code = le_word(bytes, 32);
    let width = le_word(bytes, 40);
    if type_code > usize::MAX as u64 || width > usize::MAX as u64 {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    Ok((type_code, width))
}

/// Reads the spatial, extra and grid ranks. The caller decodes the scalar type first, so a
/// retired type wins over a rank above the limit.
pub fn chunked_parse_ranks(bytes: &[u8]) -> Result<(usize, usize, usize), MpiProtocolKernelError> {
    if bytes.len() < CHUNKED_PREFIX_BYTES {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    let n = le_word(bytes, 48);
    let e = le_word(bytes, 56);
    let m = le_word(bytes, 64);
    let limit = MAX_PROTOCOL_RANK as u64;
    if n > limit || e > limit || m > limit {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    Ok((n as usize, e as usize, m as usize))
}

/// The dataset shape, process grid, decomposition and permutation rules, and a grid product
/// equal to the communicator size.
fn chunked_layout_valid(
    global: &[usize],
    extra: &[usize],
    grid: &[usize],
    decomp: &[usize],
    perm: &[usize],
    ranks: usize,
) -> bool {
    let n = global.len();
    let m = grid.len();
    if n == 0 || n > MAX_PROTOCOL_RANK || extra.len() > MAX_PROTOCOL_RANK - n || m == 0 || m > n {
        return false;
    }
    if decomp.len() != m || perm.len() != n || has_zero_usize(global) || has_zero_usize(grid) {
        return false;
    }
    match checked_product(1, grid) {
        Some(product) => {
            product == ranks && axes_distinct_in_range(decomp, n) && axes_distinct_in_range(perm, n)
        }
        None => false,
    }
}

/// Twelve fixed words, the shape, grid and axis words, and one record of coordinates, ranges,
/// count and offset per rank, at most 1 MiB.
// Callers keep `n, e, m <= 1024`, so only the rank records can overflow.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn chunked_header_len(n: usize, e: usize, m: usize, ranks: usize) -> Option<usize> {
    let records = match ranks.checked_mul(m + 2 * n + 2) {
        Some(records) => records,
        None => return None,
    };
    let words = match (12 + 2 * n + e + 2 * m).checked_add(records) {
        Some(words) => words,
        None => return None,
    };
    let len = match words.checked_mul(8) {
        Some(len) => len,
        None => return None,
    };
    if len as u64 > MAX_HEADER_BYTES {
        return None;
    }
    Some(len)
}

/// The payload end, within `i64`. The global product is checked before a zero extra extent can
/// hide its overflow.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn chunked_payload_end(
    header_len: usize,
    global: &[usize],
    extra: &[usize],
    width: usize,
) -> Option<usize> {
    let global_elements = match checked_product(1, global) {
        Some(elements) => elements,
        None => return None,
    };
    let extra_elements = match product_zero_first_usize(extra) {
        Some(elements) => elements,
        None => return None,
    };
    let total = match global_elements.checked_mul(extra_elements) {
        Some(total) => total,
        None => return None,
    };
    let total = match total.checked_mul(width) {
        Some(total) => total,
        None => return None,
    };
    let end = match header_len.checked_add(total) {
        Some(end) => end,
        None => return None,
    };
    if end as u64 > i64::MAX as u64 {
        return None;
    }
    Some(end)
}

/// Validates the layout and sizes the header and payload. The caller compares the grid with the
/// communicator's Cartesian layout: equal products do not imply equal grids.
#[allow(clippy::too_many_arguments)]
pub fn chunked_header_geometry(
    global: &[usize],
    extra: &[usize],
    grid: &[usize],
    decomp: &[usize],
    perm: &[usize],
    ranks: usize,
    width: usize,
) -> Result<ChunkedHeaderGeometry, MpiProtocolKernelError> {
    if !chunked_layout_valid(global, extra, grid, decomp, perm, ranks) {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    let header_len = match chunked_header_len(global.len(), extra.len(), grid.len(), ranks) {
        Some(len) => len,
        None => return Err(MpiProtocolKernelError::InvalidChunkedMetadata),
    };
    match chunked_payload_end(header_len, global, extra, width) {
        Some(end) => Ok(ChunkedHeaderGeometry { header_len, end }),
        None => Err(MpiProtocolKernelError::InvalidChunkedMetadata),
    }
}

/// The next rank's payload offset.
pub fn chunked_rank_step(
    offset: usize,
    count: usize,
    width: usize,
) -> Result<usize, MpiProtocolKernelError> {
    let bytes = count
        .checked_mul(width)
        .ok_or(MpiProtocolKernelError::InvalidChunkedMetadata)?;
    offset
        .checked_add(bytes)
        .ok_or(MpiProtocolKernelError::InvalidChunkedMetadata)
}

/// The raw payload bytes, then its end, start and end against `i64`.
pub fn raw_payload_bounds(
    global_elements: usize,
    extra_elements: usize,
    width: usize,
    byte_offset: u64,
) -> Result<RawPayloadBounds, MpiProtocolKernelError> {
    let payload = match (global_elements as u64).checked_mul(extra_elements as u64) {
        Some(elements) => match elements.checked_mul(width as u64) {
            Some(payload) => payload,
            None => return Err(MpiProtocolKernelError::RawGlobalPayload),
        },
        None => return Err(MpiProtocolKernelError::RawGlobalPayload),
    };
    let end = match byte_offset.checked_add(payload) {
        Some(end) => end,
        None => return Err(MpiProtocolKernelError::RawPayloadEnd),
    };
    if byte_offset > i64::MAX as u64 {
        return Err(MpiProtocolKernelError::RawOffset);
    }
    if end > i64::MAX as u64 {
        return Err(MpiProtocolKernelError::RawPayloadEnd);
    }
    Ok(RawPayloadBounds {
        offset: byte_offset as i64,
        end,
    })
}

pub fn raw_file_size_sufficient(file_size: i64, end: u64) -> bool {
    file_size >= 0 && file_size as u64 >= end
}

/// The width of one real component: half of a complex scalar.
pub fn raw_component_width(type_code: u64, width: usize) -> Result<usize, MpiProtocolKernelError> {
    if width == 0 {
        return Err(MpiProtocolKernelError::InvalidComponentWidth);
    }
    if type_code == 11 || type_code == 12 {
        if !width.is_multiple_of(2) {
            return Err(MpiProtocolKernelError::InvalidComponentWidth);
        }
        return Ok(width / 2);
    }
    Ok(width)
}

// Callers keep `start + 4 <= bytes.len()`. Constant offsets with the last byte
// read first let the optimizer drop the other bounds checks.
fn reverse4(bytes: &mut [u8], start: usize) {
    let b3 = bytes[start + 3];
    let b0 = bytes[start];
    let b1 = bytes[start + 1];
    let b2 = bytes[start + 2];
    bytes[start + 3] = b0;
    bytes[start] = b3;
    bytes[start + 1] = b2;
    bytes[start + 2] = b1;
}

// Callers keep `start + 8 <= bytes.len()`; the last byte goes first, as in
// `reverse4`.
fn reverse8(bytes: &mut [u8], start: usize) {
    let b7 = bytes[start + 7];
    let b0 = bytes[start];
    let b1 = bytes[start + 1];
    let b2 = bytes[start + 2];
    let b3 = bytes[start + 3];
    let b4 = bytes[start + 4];
    let b5 = bytes[start + 5];
    let b6 = bytes[start + 6];
    bytes[start + 7] = b0;
    bytes[start] = b7;
    bytes[start + 1] = b6;
    bytes[start + 2] = b5;
    bytes[start + 3] = b4;
    bytes[start + 4] = b3;
    bytes[start + 5] = b2;
    bytes[start + 6] = b1;
}

// Callers keep `bytes.len()` a multiple of 4.
fn reverse_chunks4(bytes: &mut [u8]) {
    let mut start = 0;
    while start < bytes.len() {
        reverse4(bytes, start);
        start += 4;
    }
}

// Callers keep `bytes.len()` a multiple of 8.
fn reverse_chunks8(bytes: &mut [u8]) {
    let mut start = 0;
    while start < bytes.len() {
        reverse8(bytes, start);
        start += 8;
    }
}

// Callers keep `0 < width` and `bytes.len()` a multiple of `width`.
fn reverse_chunks(bytes: &mut [u8], width: usize) {
    let mut start = 0;
    while start < bytes.len() {
        reverse_one_chunk(bytes, start, width);
        start += width;
    }
}

/// Reverses the bytes of each `component_width` chunk. Leaves `bytes` unchanged on error.
pub fn swap_component_endianness(
    bytes: &mut [u8],
    component_width: usize,
) -> Result<(), MpiProtocolKernelError> {
    if component_width == 0 {
        return Err(MpiProtocolKernelError::InvalidComponentWidth);
    }
    if !bytes.len().is_multiple_of(component_width) {
        return Err(MpiProtocolKernelError::LengthNotMultiple);
    }
    // Every `f32` and `f64` component, real or complex, takes a fixed-width path.
    if component_width == 8 {
        reverse_chunks8(bytes);
    } else if component_width == 4 {
        reverse_chunks4(bytes);
    } else {
        reverse_chunks(bytes, component_width);
    }
    Ok(())
}

/// Stages raw payload bytes in place: little-endian bytes stay as read; big-endian bytes have
/// each `raw_component_width` component reversed, with that kernel's and
/// `swap_component_endianness`'s errors (bytes unchanged on error).
pub fn stage_raw_payload(
    bytes: &mut [u8],
    big_endian: bool,
    type_code: u64,
    width: usize,
) -> Result<(), MpiProtocolKernelError> {
    if !big_endian {
        return Ok(());
    }
    match raw_component_width(type_code, width) {
        Ok(component_width) => swap_component_endianness(bytes, component_width),
        Err(error) => Err(error),
    }
}

// MPI-IO options descriptors and the named MPI key, catalog and status rules.

pub const MAX_OPTIONS_DESCRIPTOR_BYTES: usize = 64 * 1024;

pub const STATUS_CONTAINER_HEADER: u64 = 1;
pub const STATUS_CONTAINER_SIZE: u64 = 2;
pub const STATUS_RECORD_LIMIT: u64 = 3;
pub const STATUS_METADATA_READ: u64 = 4;
pub const STATUS_ALLOCATION: u64 = 5;
pub const STATUS_DIMENSIONS_ALLOCATION: u64 = 6;
pub const STATUS_INDEX_ALLOCATION: u64 = 7;
pub const STATUS_CATALOG_BYTES: u64 = 8;
pub const STATUS_CATALOG_ENCODING: u64 = 9;
/// Status of a record whose scalar type code this version no longer reads; the low 32 bits
/// carry the code so the failure names it.
pub const STATUS_UNSUPPORTED_SCALAR: u64 = 1 << 32;

/// A decoded named scan failure status.
pub enum NamedFailureKind {
    UnsupportedScalar { code: u64 },
    ContainerHeader,
    ContainerSize,
    RecordLimit,
    MetadataRead,
    Allocation,
    DimensionsAllocation,
    IndexAllocation,
    CatalogBytes,
    CatalogEncoding,
}

fn contains_nul_u8(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0 {
            return true;
        }
        i += 1;
    }
    false
}

/// Byte-lexicographic `left < right`, the order of Rust `str`.
fn bytes_lex_lt(left: &[u8], right: &[u8]) -> bool {
    let mut i = 0;
    while i < left.len() && i < right.len() {
        if left[i] != right[i] {
            return left[i] < right[i];
        }
        i += 1;
    }
    left.len() < right.len()
}

/// The mode and hint-count words plus one word per `extra` value.
pub fn options_descriptor_base_size(extra_len: usize) -> Result<usize, MpiProtocolKernelError> {
    let words = match extra_len.checked_mul(8) {
        Some(words) => words,
        None => return Err(MpiProtocolKernelError::DescriptorSizeLimit),
    };
    match words.checked_add(16) {
        Some(size) => {
            if size <= MAX_OPTIONS_DESCRIPTOR_BYTES {
                Ok(size)
            } else {
                Err(MpiProtocolKernelError::DescriptorSizeLimit)
            }
        }
        None => Err(MpiProtocolKernelError::DescriptorSizeLimit),
    }
}

/// Adds one hint's two length words and its key and value bytes.
pub fn options_descriptor_add_hint(
    current: usize,
    key_len: usize,
    val_len: usize,
) -> Result<usize, MpiProtocolKernelError> {
    let size = match current.checked_add(16) {
        Some(size) => size,
        None => return Err(MpiProtocolKernelError::DescriptorSizeLimit),
    };
    let size = match size.checked_add(key_len) {
        Some(size) => size,
        None => return Err(MpiProtocolKernelError::DescriptorSizeLimit),
    };
    match size.checked_add(val_len) {
        Some(size) => {
            if size <= MAX_OPTIONS_DESCRIPTOR_BYTES {
                Ok(size)
            } else {
                Err(MpiProtocolKernelError::DescriptorSizeLimit)
            }
        }
        None => Err(MpiProtocolKernelError::DescriptorSizeLimit),
    }
}

/// A non-empty key and value below the native limits, without NUL, and a key strictly after the
/// previous one.
pub fn valid_mpi_hint_bytes(
    key: &[u8],
    value: &[u8],
    max_key: usize,
    max_val: usize,
    has_prev: bool,
    prev_key: &[u8],
) -> bool {
    !key.is_empty()
        && !value.is_empty()
        && key.len() < max_key
        && value.len() < max_val
        && !contains_nul_u8(key)
        && !contains_nul_u8(value)
        && (!has_prev || bytes_lex_lt(prev_key, key))
}

/// The key and value bytes of MPI hint `index`.
pub trait OptionHints {
    fn key(&self, index: usize) -> &[u8];
    fn value(&self, index: usize) -> &[u8];
}

fn add_hint_sizes<H: OptionHints>(
    base: usize,
    hints: &H,
    count: usize,
) -> Result<usize, MpiProtocolKernelError> {
    let mut size = base;
    let mut index = 0;
    while index < count {
        size = options_descriptor_add_hint(size, hints.key(index).len(), hints.value(index).len())?;
        index += 1;
    }
    Ok(size)
}

/// The options descriptor length: the base words, then each of `count` hints in order.
pub fn options_descriptor_size<H: OptionHints>(
    extra_len: usize,
    hints: &H,
    count: usize,
) -> Result<usize, MpiProtocolKernelError> {
    match options_descriptor_base_size(extra_len) {
        Ok(base) => add_hint_sizes(base, hints, count),
        Err(e) => Err(e),
    }
}

// Callers keep `at + src.len() <= out.len()`. Copying through the checked
// subslice lets the optimizer drop the per-byte bounds checks.
fn put_bytes(out: &mut [u8], at: usize, src: &[u8]) -> usize {
    let end = at + src.len();
    let dst = &mut out[at..end];
    let mut i = 0;
    while i < src.len() {
        dst[i] = src[i];
        i += 1;
    }
    end
}

// `put_word` through a checked subslice, which lets the optimizer merge the
// eight stores; callers keep `at + 8 <= out.len()`.
fn put_word_at(out: &mut [u8], at: usize, value: u64) {
    let word = value.to_le_bytes();
    let dst = &mut out[at..at + 8];
    dst[0] = word[0];
    dst[1] = word[1];
    dst[2] = word[2];
    dst[3] = word[3];
    dst[4] = word[4];
    dst[5] = word[5];
    dst[6] = word[6];
    dst[7] = word[7];
}

fn put_extra_words(out: &mut [u8], at: usize, extra: &[u64]) -> usize {
    let mut at = at;
    let mut i = 0;
    while i < extra.len() {
        put_word_at(out, at, extra[i]);
        at += 8;
        i += 1;
    }
    at
}

// Checks each hint against the key before it, then writes its key length, key,
// value length and value; stops at the first invalid hint.
fn put_hints<H: OptionHints>(
    out: &mut [u8],
    at: usize,
    hints: &H,
    count: usize,
    max_key: usize,
    max_val: usize,
) -> bool {
    let mut at = at;
    let mut index = 0;
    while index < count {
        let key = hints.key(index);
        let value = hints.value(index);
        let prev = if index > 0 { index - 1 } else { 0 };
        if !valid_mpi_hint_bytes(key, value, max_key, max_val, index > 0, hints.key(prev)) {
            return false;
        }
        put_word_at(out, at, key.len() as u64);
        at = put_bytes(out, at + 8, key);
        put_word_at(out, at, value.len() as u64);
        at = put_bytes(out, at + 8, value);
        index += 1;
    }
    true
}

/// Writes the options descriptor: the mode and hint-count words, the `extra` words, then each
/// hint's key length, key, value length and value. Returns false at the first hint that fails
/// `valid_mpi_hint_bytes` against the key before it. `out` has the length of
/// `options_descriptor_size`.
pub fn write_options_descriptor<H: OptionHints>(
    out: &mut [u8],
    mode: u64,
    extra: &[u64],
    hints: &H,
    count: usize,
    max_key: usize,
    max_val: usize,
) -> bool {
    put_word_at(out, 0, mode);
    put_word_at(out, 8, count as u64);
    let at = put_extra_words(out, 16, extra);
    put_hints(out, at, hints, count, max_key, max_val)
}

/// The length and NUL rules of a dataset name; the caller checks UTF-8.
pub fn valid_named_key_structure(bytes: &[u8]) -> bool {
    !bytes.is_empty() && (bytes.len() as u64) <= MAX_NAME && !contains_nul_u8(bytes)
}

/// Adds one catalog entry: six words, the name, and one word per axis.
pub fn named_catalog_add_entry_len(
    current: u64,
    name_len: usize,
    global_len: usize,
    extra_len: usize,
) -> Result<u64, MpiProtocolKernelError> {
    let rank = match global_len.checked_add(extra_len) {
        Some(rank) => rank,
        None => return Err(MpiProtocolKernelError::CatalogBytesLimit),
    };
    let fields = match 48u64.checked_add(name_len as u64) {
        Some(fields) => fields,
        None => return Err(MpiProtocolKernelError::CatalogBytesLimit),
    };
    let words = match (rank as u64).checked_mul(8) {
        Some(words) => words,
        None => return Err(MpiProtocolKernelError::CatalogBytesLimit),
    };
    let fields = match fields.checked_add(words) {
        Some(fields) => fields,
        None => return Err(MpiProtocolKernelError::CatalogBytesLimit),
    };
    match current.checked_add(fields) {
        Some(total) => Ok(total),
        None => Err(MpiProtocolKernelError::CatalogBytesLimit),
    }
}

pub fn checked_catalog_len_usize(total: u64) -> Result<usize, MpiProtocolKernelError> {
    if total > usize::MAX as u64 {
        return Err(MpiProtocolKernelError::CatalogBytesLimit);
    }
    Ok(total as usize)
}

pub fn valid_named_catalog_report(fields: &[u64; 5], size: usize, max_records: usize) -> bool {
    let (len, count, tail) = (fields[1], fields[2], fields[3]);
    let (max_u, s) = (usize::MAX as u64, size as u64);
    let base = (len <= max_u)
        & (count <= max_u)
        & (count <= max_records as u64)
        & (tail >= NAMED_CONTAINER_BYTES)
        & (tail <= s)
        & (fields[4] == s);
    if count == 0 {
        base & (len == 0) & (tail == NAMED_CONTAINER_BYTES)
    } else {
        base & (count <= len / 48)
    }
}

/// Bit 32 marks an unsupported scalar whose code is the low 32 bits; the other failures are the
/// exact values `1..=9`.
pub fn decode_named_failure_status(status: u64) -> Option<NamedFailureKind> {
    if status & STATUS_UNSUPPORTED_SCALAR == STATUS_UNSUPPORTED_SCALAR {
        return Some(NamedFailureKind::UnsupportedScalar {
            code: status & u32::MAX as u64,
        });
    }
    match status {
        STATUS_CONTAINER_HEADER => Some(NamedFailureKind::ContainerHeader),
        STATUS_CONTAINER_SIZE => Some(NamedFailureKind::ContainerSize),
        STATUS_RECORD_LIMIT => Some(NamedFailureKind::RecordLimit),
        STATUS_METADATA_READ => Some(NamedFailureKind::MetadataRead),
        STATUS_ALLOCATION => Some(NamedFailureKind::Allocation),
        STATUS_DIMENSIONS_ALLOCATION => Some(NamedFailureKind::DimensionsAllocation),
        STATUS_INDEX_ALLOCATION => Some(NamedFailureKind::IndexAllocation),
        STATUS_CATALOG_BYTES => Some(NamedFailureKind::CatalogBytes),
        STATUS_CATALOG_ENCODING => Some(NamedFailureKind::CatalogEncoding),
        _ => None,
    }
}

/// The number of catalog broadcasts of a named scan: one for an empty catalog, otherwise one per
/// started `chunk` (positive) of `len` bytes.
pub fn catalog_chunk_count(len: usize, chunk: usize) -> usize {
    if len == 0 { 1 } else { (len - 1) / chunk + 1 }
}

/// The payload element count of a named record: the checked product of the zero-first counts of
/// its `global` and `extra` dims.
pub fn checked_element_product(global_elements: usize, extra_elements: usize) -> Option<usize> {
    global_elements.checked_mul(extra_elements)
}

/// Whether a named record of `elements` payload elements has a checked wire-order prefix product
/// of `global` then `extra`, as the scanner reads it; only a zero count can hide an overflow.
pub fn zero_record_prefix_ok(elements: usize, global: &[usize], extra: &[usize]) -> bool {
    if elements != 0 {
        return true;
    }
    match checked_product(1, global) {
        Some(prefix) => checked_product(prefix, extra).is_some(),
        None => false,
    }
}

/// The next value of the process-wide session counter, or `None` when it is exhausted.
pub fn next_session_counter(counter: u64) -> Option<u64> {
    counter.checked_add(1)
}

/// The session id that root broadcast: `0` is the agreed exhaustion signal.
pub fn agreed_session_id(id: u64) -> Option<u64> {
    if id == 0 { None } else { Some(id) }
}

/// Whether a session operation may start after its entry agreement.
pub enum SessionEntry {
    Proceed,
    Closed,
    Poisoned,
}

/// `close` always proceeds; any other operation rejects a closed session, then a poisoned one.
pub fn session_entry(close: bool, closed: bool, poisoned: bool) -> SessionEntry {
    if close {
        SessionEntry::Proceed
    } else if closed {
        SessionEntry::Closed
    } else if poisoned {
        SessionEntry::Poisoned
    } else {
        SessionEntry::Proceed
    }
}

/// Whether a finished session operation poisons the session: a failed view reset always does,
/// and after a mutation a primary failure does too.
pub fn session_finish_poison(primary_failed: bool, reset_failed: bool, mutated: bool) -> bool {
    reset_failed || (mutated && (primary_failed || reset_failed))
}

/// The result of a named record write after its cleanup.
pub enum RecordCommitOutcome {
    Committed,
    Primary,
    Cleanup,
    CommitUncertain,
}

/// The primary error wins; a cleanup failure after an attempted commit marker leaves the commit
/// uncertain, before it the cleanup error is returned.
pub fn record_commit_outcome(
    primary_failed: bool,
    cleanup_failed: bool,
    marker_attempted: bool,
) -> RecordCommitOutcome {
    if primary_failed {
        RecordCommitOutcome::Primary
    } else if cleanup_failed {
        if marker_attempted {
            RecordCommitOutcome::CommitUncertain
        } else {
            RecordCommitOutcome::Cleanup
        }
    } else {
        RecordCommitOutcome::Committed
    }
}

/// Why a named container cannot take another record.
pub enum AppendTargetError {
    InvalidTail,
    DuplicateName,
    RecordLimit,
}

/// A named container is complete when its committed records end at its size.
pub fn complete_tail(tail: usize, size: usize) -> bool {
    tail == size
}

/// The names of a container's committed records, each compared by the caller with the name to
/// append.
pub trait RecordNames {
    fn matches(&self, index: usize) -> bool;
}

fn any_name_matches<N: RecordNames>(names: &N, records: usize) -> bool {
    let mut index = 0;
    while index < records {
        if names.matches(index) {
            return true;
        }
        index += 1;
    }
    false
}

/// The check before an append: a complete tail, then a name none of the `records` committed
/// records has, then room under the optional record limit.
pub fn check_append_target<N: RecordNames>(
    tail: usize,
    size: usize,
    names: &N,
    records: usize,
    max_records: Option<usize>,
) -> Result<(), AppendTargetError> {
    if !complete_tail(tail, size) {
        return Err(AppendTargetError::InvalidTail);
    }
    if any_name_matches(names, records) {
        return Err(AppendTargetError::DuplicateName);
    }
    match max_records {
        Some(max) => {
            if records == max {
                Err(AppendTargetError::RecordLimit)
            } else {
                Ok(())
            }
        }
        None => Ok(()),
    }
}

/// A collection's members, compared by `prepare_metadata` with member zero on this rank.
pub trait MemberCompatibility {
    fn compatible(&self, index: usize) -> bool;
}

/// The first of `count` members that is not compatible with member zero, or `u64::MAX` when
/// every member is.
pub fn first_incompatible<C: MemberCompatibility>(members: &C, count: usize) -> u64 {
    let mut index = 0;
    while index < count {
        if !members.compatible(index) {
            return index as u64;
        }
        index += 1;
    }
    u64::MAX
}

// Named MPI record keys, failure statuses and lookups (#445, 8b).

fn utf8_continuation(byte: u8) -> bool {
    byte & 0xc0 == 0x80
}

/// The length (1 to 4) of the well-formed UTF-8 sequence that starts at `bytes[at]`, or 0. Overlong
/// forms, surrogates and scalars above U+10FFFF are rejected. Callers keep `at < bytes.len()`.
// Pinned Aeneas does not model `RangeInclusive::contains`.
#[allow(clippy::manual_range_contains)]
fn utf8_sequence_len(bytes: &[u8], at: usize) -> usize {
    let lead = bytes[at];
    let left = bytes.len() - at;
    if lead & 0x80 == 0 {
        1
    } else if lead & 0xe0 == 0xc0 {
        if left > 1 && utf8_continuation(bytes[at + 1]) {
            let scalar = (((lead & 0x1f) as u32) << 6) | ((bytes[at + 1] & 0x3f) as u32);
            if scalar >= 0x80 { 2 } else { 0 }
        } else {
            0
        }
    } else if lead & 0xf0 == 0xe0 {
        if left > 2 && utf8_continuation(bytes[at + 1]) && utf8_continuation(bytes[at + 2]) {
            let scalar = (((lead & 0x0f) as u32) << 12)
                | (((bytes[at + 1] & 0x3f) as u32) << 6)
                | ((bytes[at + 2] & 0x3f) as u32);
            if scalar >= 0x800 && (scalar < 0xd800 || scalar > 0xdfff) {
                3
            } else {
                0
            }
        } else {
            0
        }
    } else if lead & 0xf8 == 0xf0 {
        if left > 3
            && utf8_continuation(bytes[at + 1])
            && utf8_continuation(bytes[at + 2])
            && utf8_continuation(bytes[at + 3])
        {
            let scalar = (((lead & 0x07) as u32) << 18)
                | (((bytes[at + 1] & 0x3f) as u32) << 12)
                | (((bytes[at + 2] & 0x3f) as u32) << 6)
                | ((bytes[at + 3] & 0x3f) as u32);
            if scalar >= 0x10000 && scalar <= 0x10ffff {
                4
            } else {
                0
            }
        } else {
            0
        }
    } else {
        0
    }
}

/// Whether `bytes` is well-formed UTF-8, as `str::from_utf8` decides.
pub fn valid_utf8(bytes: &[u8]) -> bool {
    let mut at = 0;
    while at < bytes.len() {
        let len = utf8_sequence_len(bytes, at);
        if len == 0 {
            return false;
        }
        at += len;
    }
    true
}

/// The status word of a committed record whose scalar `code` this version no longer reads.
pub fn unsupported_scalar_status(code: u64) -> u64 {
    STATUS_UNSUPPORTED_SCALAR | code
}

// #445 PR 8e1: the allgather total, the gathered-chunk comparison, the primary descriptor, the
// descriptor operation of `write_mpi`/`read_mpi` and the collection member comparison.

/// Why `allgather_total` rejects a per-rank length.
pub enum AllgatherLimitError {
    /// The total does not fit `u64`.
    Overflow,
    /// The total is above `MAX_ALLGATHER_BYTES`.
    Limit,
}

pub const MAX_ALLGATHER_BYTES: u64 = 64 * 1024 * 1024;

/// The bytes an allgather of `len` bytes from each of `ranks` ranks receives.
pub fn allgather_total(len: usize, ranks: u64) -> Result<usize, AllgatherLimitError> {
    match (len as u64).checked_mul(ranks) {
        Some(total) => {
            if total <= MAX_ALLGATHER_BYTES {
                Ok(total as usize)
            } else {
                Err(AllgatherLimitError::Limit)
            }
        }
        None => Err(AllgatherLimitError::Overflow),
    }
}

// Callers keep `at + bytes.len() <= gathered.len()`.
fn chunk_equal(gathered: &[u8], at: usize, bytes: &[u8]) -> bool {
    &gathered[at..at + bytes.len()] == bytes
}

/// `gathered.chunks_exact(bytes.len()).all(|chunk| chunk == bytes)`: every whole chunk equals the
/// non-empty `bytes`; a partial last chunk is ignored.
pub fn gathered_chunks_equal(gathered: &[u8], bytes: &[u8]) -> bool {
    let count = gathered.len() / bytes.len();
    let mut chunk = 0;
    while chunk < count {
        if !chunk_equal(gathered, chunk * bytes.len(), bytes) {
            return false;
        }
        chunk += 1;
    }
    true
}

/// Why `write_primary_descriptor` rejects a call.
pub enum PrimaryDescriptorError {
    /// The descriptor does not fit the buffer.
    SizeLimit,
}

/// `build_descriptor`'s path check before the descriptor buffer exists: whether the path has a NUL
/// byte.
pub fn primary_path_has_nul(path: &[u8]) -> bool {
    path.contains(&0)
}

pub const IO_NAMESPACE: u64 = 0x494f_0000;

/// `Descriptor::push_bytes`: appends `src` after the first `len` bytes of `out`, or `SizeLimit`
/// when it does not fit.
pub fn primary_descriptor_push(
    out: &mut [u8],
    len: usize,
    src: &[u8],
) -> Result<usize, PrimaryDescriptorError> {
    match len.checked_add(src.len()) {
        Some(end) => {
            if end <= out.len() {
                Ok(put_bytes(out, len, src))
            } else {
                Err(PrimaryDescriptorError::SizeLimit)
            }
        }
        None => Err(PrimaryDescriptorError::SizeLimit),
    }
}

fn primary_push_words(
    out: &mut [u8],
    len: usize,
    values: &[u64],
) -> Result<usize, PrimaryDescriptorError> {
    let mut len = len;
    let mut i = 0;
    while i < values.len() {
        len = primary_descriptor_push(out, len, &values[i].to_le_bytes())?;
        i += 1;
    }
    Ok(len)
}

fn primary_push_usizes(
    out: &mut [u8],
    len: usize,
    values: &[usize],
) -> Result<usize, PrimaryDescriptorError> {
    let mut len = len;
    let mut i = 0;
    while i < values.len() {
        len = primary_descriptor_push(out, len, &(values[i] as u64).to_le_bytes())?;
        i += 1;
    }
    Ok(len)
}

/// `build_descriptor` after `path_bytes` and `primary_path_has_nul`: writes from byte 0 of `out`
/// the namespace, operation, format version, spatial rank, topology rank, type code, width and
/// extra rank, then the shape, extra shape, process grid, decomposition and permutation, then the
/// path length (each a little-endian `u64`), then the path. Returns the length, or `SizeLimit` at
/// the first field that does not fit `out`.
#[allow(clippy::too_many_arguments)]
pub fn write_primary_descriptor(
    out: &mut [u8],
    path: &[u8],
    operation: u64,
    shape: &[usize],
    extra: &[usize],
    grid: &[usize],
    decomposition: &[usize],
    permutation: &[usize],
    type_code: u64,
    width: usize,
) -> Result<usize, PrimaryDescriptorError> {
    let header = [
        IO_NAMESPACE,
        operation,
        FORMAT_VERSION,
        shape.len() as u64,
        grid.len() as u64,
        type_code,
        width as u64,
        extra.len() as u64,
    ];
    let mut len = primary_push_words(out, 0, &header)?;
    len = primary_push_usizes(out, len, shape)?;
    len = primary_push_usizes(out, len, extra)?;
    len = primary_push_usizes(out, len, grid)?;
    len = primary_push_usizes(out, len, decomposition)?;
    len = primary_push_usizes(out, len, permutation)?;
    len = primary_descriptor_push(out, len, &(path.len() as u64).to_le_bytes())?;
    primary_descriptor_push(out, len, path)
}

/// The descriptor operation of `write_mpi_inner` (`write`) and `read_mpi_inner`: 1 and 2, or 41
/// and 42 with options.
pub fn mpi_call_operation(write: bool, options: bool) -> u64 {
    if write {
        if options { 41 } else { 1 }
    } else if options {
        42
    } else {
        2
    }
}

/// `prepare_metadata`'s comparison of one collection member with member zero: the caller's
/// communicator handle (`same_communicator`), `Pencil::same_layout` (`same_layout`), the extra
/// shape and the local length.
pub fn member_compatible(
    same_communicator: bool,
    same_layout: bool,
    first_extra: &[usize],
    extra: &[usize],
    first_len: usize,
    len: usize,
) -> bool {
    same_communicator && same_layout && first_extra == extra && first_len == len
}

// ---------------------------------------------------------------------------
// MPI v1 header decisions (#445, PR 8e2). The wrapper passes the results of the
// kernels in other files (`schema_kernel`, `format_kernel`, scalar tables).
// ---------------------------------------------------------------------------

/// A defect found by one of the MPI v1 header decisions.
pub enum V1HeaderCheckError {
    RankBound,
    HeaderDimensions,
    HeaderLength,
    PayloadOffset,
    TypeDescriptor,
    RetiredScalar,
    HeaderMetadata,
    PayloadElements,
    PayloadBytes,
    TypeOrRank,
    ExtraShape,
    GlobalShape,
    ExpectedPayload,
    PayloadSize,
    GridOverflow,
}

/// `read_mpi_inner`'s first gate: the file holds a whole v1 prefix.
pub fn v1_prefix_in_file(file_size: u64) -> bool {
    file_size >= V1_PREFIX_BYTES
}

/// `read_mpi_inner`'s gate after the prefix: the declared header ends inside the file.
pub fn v1_header_in_file(header_len: u64, file_size: u64) -> bool {
    header_len <= file_size
}

/// `Header::parse_prefix` after the identity check: the ranks (with the caller's
/// `combined_rank_in_range` result), the exact header length, then the payload offset and the
/// scalar type (from the caller's scalar table widths), the type first for a catalog.
pub fn v1_prefix_check(
    f: &V1PrefixFields,
    combined_rank_ok: bool,
    supported_width: u64,
    retired_width: u64,
    catalog: bool,
) -> Result<(), V1HeaderCheckError> {
    if !combined_rank_ok || !v1_ranks_valid(f.n, f.extra_rank, f.grid_rank, catalog) {
        return Err(V1HeaderCheckError::RankBound);
    }
    let expected = match v1_expected_header_len(f.n, f.extra_rank, f.grid_rank) {
        Ok(len) => len,
        Err(MpiProtocolKernelError::InvalidHeaderDimensions) => {
            return Err(V1HeaderCheckError::HeaderDimensions);
        }
        Err(_) => return Err(V1HeaderCheckError::HeaderLength),
    };
    if f.header_len != expected || f.header_len > MAX_HEADER_BYTES {
        return Err(V1HeaderCheckError::HeaderLength);
    }
    let offset_ok = f.payload_offset == f.header_len;
    let status = scalar_status(supported_width, retired_width, f.width, false);
    if !catalog && !offset_ok {
        return Err(V1HeaderCheckError::PayloadOffset);
    }
    match status {
        StoredScalarStatus::Supported => {}
        StoredScalarStatus::Retired => return Err(V1HeaderCheckError::RetiredScalar),
        StoredScalarStatus::Unknown => return Err(V1HeaderCheckError::TypeDescriptor),
    }
    if !offset_ok {
        return Err(V1HeaderCheckError::PayloadOffset);
    }
    Ok(())
}

/// `Header::validate_arrays` from the `valid_shape`, `check_writer_grid` and `is_permutation`
/// verdicts and the zero-first element count of `global ++ extra`: the array structure first,
/// then the element count, then the payload size in bytes.
pub fn v1_arrays_check(
    shape_ok: bool,
    grid_ok: bool,
    permutation_ok: bool,
    elements: Option<u64>,
    width: u64,
    payload_bytes: u64,
) -> Result<(), V1HeaderCheckError> {
    if !shape_ok || !grid_ok || !permutation_ok {
        return Err(V1HeaderCheckError::HeaderMetadata);
    }
    match elements {
        None => Err(V1HeaderCheckError::PayloadElements),
        Some(elements) => match elements.checked_mul(width) {
            Some(bytes) => {
                if bytes == payload_bytes {
                    Ok(())
                } else {
                    Err(V1HeaderCheckError::PayloadBytes)
                }
            }
            None => Err(V1HeaderCheckError::PayloadBytes),
        },
    }
}

/// `Header::matches_view`: the spatial rank, type code and width, then the extra shape and the
/// global shape (the caller's `same_extents` verdicts), then the payload size the view expects
/// from the zero-first element count of the stored `global ++ extra`.
#[allow(clippy::too_many_arguments)]
pub fn v1_view_check(
    stored_rank: usize,
    rank: usize,
    stored_code: u64,
    code: u64,
    stored_width: usize,
    width: usize,
    extra_same: bool,
    global_same: bool,
    elements: Option<u64>,
    payload_bytes: u64,
) -> Result<(), V1HeaderCheckError> {
    if stored_rank != rank || stored_code != code || stored_width != width {
        return Err(V1HeaderCheckError::TypeOrRank);
    }
    if !extra_same {
        return Err(V1HeaderCheckError::ExtraShape);
    }
    if !global_same {
        return Err(V1HeaderCheckError::GlobalShape);
    }
    let expected = match elements {
        Some(elements) => elements.checked_mul(width as u64),
        None => None,
    };
    match expected {
        Some(expected) => {
            if expected == payload_bytes {
                Ok(())
            } else {
                Err(V1HeaderCheckError::PayloadSize)
            }
        }
        None => Err(V1HeaderCheckError::ExpectedPayload),
    }
}

/// `read_mpi_catalog`'s native file size as `usize`, or `None` when it is negative or does not
/// fit `usize` (a 32-bit target).
pub fn v1_catalog_size(native: i64) -> Option<usize> {
    if native < 0 {
        return None;
    }
    let size = native as u64;
    if size > usize::MAX as u64 {
        return None;
    }
    Some(size as usize)
}

/// `Header::validate_catalog_arrays` from the same verdicts as `v1_arrays_check`, with the
/// writer-grid overflow apart and the spatial rank: writer-grid overflow first, then an
/// element-count overflow of `global ++ extra` or of a non-empty `global`, then any other shape,
/// permutation, writer-grid or payload-size defect.
#[allow(clippy::too_many_arguments)]
pub fn v1_catalog_arrays_check(
    global_len: usize,
    shape_ok: bool,
    grid_overflow: bool,
    grid_ok: bool,
    permutation_ok: bool,
    elements: Option<u64>,
    width: u64,
    payload_bytes: u64,
) -> Result<(), V1HeaderCheckError> {
    if grid_overflow {
        return Err(V1HeaderCheckError::GridOverflow);
    }
    let elements = match elements {
        Some(elements) => elements,
        None => return Err(V1HeaderCheckError::PayloadElements),
    };
    if global_len != 0 && !shape_ok {
        return Err(V1HeaderCheckError::PayloadElements);
    }
    let payload_ok = match elements.checked_mul(width) {
        Some(bytes) => bytes == payload_bytes,
        None => false,
    };
    if !shape_ok || !permutation_ok || !grid_ok || !payload_ok {
        return Err(V1HeaderCheckError::HeaderMetadata);
    }
    Ok(())
}

// Chunked header table (#445, 8c). `chunked.rs::header` validates the layout with
// `chunked_header_geometry` and streams each rank's coordinates and `pencil_array::partition_range`
// bounds through `ChunkedRanks`, keeping only one rank's coordinates live at a time.

/// Rank coordinates and decomposed-axis partition ranges for a chunked header.
pub trait ChunkedRanks {
    /// Loads `rank`'s coordinates, returning `false` if their count mismatches `grid.len()` or any
    /// coordinate is negative.
    fn load_rank(&mut self, rank: usize) -> bool;
    /// Coordinate `grid_axis` of the currently loaded rank.
    fn coord(&self, grid_axis: usize) -> usize;
    /// Partition `(start, end)` of decomposed axis `grid_axis` of the currently loaded rank, or
    /// `None` if its coordinate is out of range.
    fn part(&self, grid_axis: usize) -> Option<(usize, usize)>;
}

/// The calling rank's payload element count and byte offset from [`chunked_header_table`].
pub struct ChunkedHeaderRank {
    pub count: usize,
    pub offset: usize,
}

/// Writes `values` as little-endian words from byte `pos`.
// Callers keep `pos + 8 * values.len() <= bytes.len()`.
fn put_usize_words(bytes: &mut [u8], pos: usize, values: &[usize]) {
    let mut i = 0;
    while i < values.len() {
        put_word_at(bytes, pos + 8 * i, values[i] as u64);
        i += 1;
    }
}

/// Writes the `m` coordinates of the currently loaded rank as little-endian words from byte `pos`.
// Callers keep `pos + 8 * m <= bytes.len()`.
fn put_rank_coords<R: ChunkedRanks>(bytes: &mut [u8], pos: usize, source: &R, m: usize) {
    let mut j = 0;
    while j < m {
        put_word_at(bytes, pos + 8 * j, source.coord(j) as u64);
        j += 1;
    }
}

/// The range of spatial `axis` on the currently loaded rank: `source.part(j)` for the first grid
/// axis `j` with `decomp[j] == axis`, or the whole axis.
// Callers keep `axis < global.len()`.
fn chunked_axis_range<R: ChunkedRanks>(
    global: &[usize],
    decomp: &[usize],
    source: &R,
    axis: usize,
) -> Option<(usize, usize)> {
    let mut j = 0;
    while j < decomp.len() {
        if decomp[j] == axis {
            return source.part(j);
        }
        j += 1;
    }
    Some((0, global[axis]))
}

/// Writes the `start, end` words of every axis range of the currently loaded rank from byte `pos`
/// and returns `extra_elements` times the range lengths, or `None` on an invalid partition or
/// overflow.
// Callers keep `pos + 16 * global.len() <= bytes.len()`.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
fn chunked_rank_ranges<R: ChunkedRanks>(
    bytes: &mut [u8],
    pos: usize,
    global: &[usize],
    decomp: &[usize],
    source: &R,
    extra_elements: usize,
) -> Option<usize> {
    let mut count = extra_elements;
    let mut axis = 0;
    while axis < global.len() {
        let (start, end) = match chunked_axis_range(global, decomp, source, axis) {
            Some(range) => range,
            None => return None,
        };
        put_word_at(bytes, pos + 16 * axis, start as u64);
        put_word_at(bytes, pos + 16 * axis + 8, end as u64);
        let len = end.saturating_sub(start);
        count = match count.checked_mul(len) {
            Some(count) => count,
            None => return None,
        };
        axis += 1;
    }
    Some(count)
}

/// Writes the rank records from byte `pos`: for each rank `r < ranks`, loads rank `r` through
/// `source`, writes its `m = decomp.len()` coordinates, its axis ranges, its element count and its
/// payload offset, the first offset being `header_len`. Returns `(payload_end, my_count,
/// my_offset)` recording `my_rank`'s count and offset, or `None` on an invalid rank/partition or
/// overflow.
// Callers keep `pos + 8 * ranks * (m + 2 * global.len() + 2) <= bytes.len()`.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::too_many_arguments, clippy::question_mark)]
fn chunked_rank_records<R: ChunkedRanks>(
    bytes: &mut [u8],
    pos: usize,
    global: &[usize],
    decomp: &[usize],
    ranks: usize,
    my_rank: usize,
    extra_elements: usize,
    width: usize,
    header_len: usize,
    source: &mut R,
) -> Option<(usize, usize, usize)> {
    let m = decomp.len();
    let mut pos = pos;
    let mut offset = header_len;
    let mut my_count = 0;
    let mut my_offset = 0;
    let mut rank = 0;
    while rank < ranks {
        if !source.load_rank(rank) {
            return None;
        }
        put_rank_coords(bytes, pos, source, m);
        pos += 8 * m;
        let count = match chunked_rank_ranges(bytes, pos, global, decomp, source, extra_elements) {
            Some(count) => count,
            None => return None,
        };
        pos += 16 * global.len();
        put_word_at(bytes, pos, count as u64);
        put_word_at(bytes, pos + 8, offset as u64);
        pos += 16;
        if rank == my_rank {
            my_count = count;
            my_offset = offset;
        }
        offset = match chunked_rank_step(offset, count, width) {
            Ok(next) => next,
            Err(_) => return None,
        };
        rank += 1;
    }
    Some((offset, my_count, my_offset))
}

/// Writes a chunked header into `bytes`, which holds exactly its words: magic, version, header
/// length, payload `end`, `type_code`, `width`, the ranks of `global`, `extra` and `grid`,
/// `ranks`, the commit word 1 and a reserved 0; then the `global`, `extra`, `grid`, `decomp` and
/// `perm` words and the rank records of `chunked_rank_records`. Returns `my_rank`'s element count
/// and payload offset. An invalid rank/partition, overflow, or a payload that does not end at
/// `end` is `InvalidChunkedMetadata`.
// Callers keep `bytes.len()` the `header_len` of `chunked_header_geometry` for these slices and
// `ranks`, `decomp.len() == grid.len()`, `perm.len() == global.len()` and `my_rank < ranks`.
#[allow(clippy::too_many_arguments)]
pub fn chunked_header_table<R: ChunkedRanks>(
    bytes: &mut [u8],
    type_code: u64,
    width: usize,
    global: &[usize],
    extra: &[usize],
    grid: &[usize],
    decomp: &[usize],
    perm: &[usize],
    ranks: usize,
    my_rank: usize,
    end: usize,
    source: &mut R,
) -> Result<ChunkedHeaderRank, MpiProtocolKernelError> {
    let (n, e, m) = (global.len(), extra.len(), grid.len());
    let header_len = bytes.len();
    put_word_at(bytes, 0, u64::from_le_bytes(CHUNKED_MAGIC));
    put_word_at(bytes, 8, CHUNKED_VERSION);
    put_word_at(bytes, 16, header_len as u64);
    put_word_at(bytes, 24, end as u64);
    put_word_at(bytes, 32, type_code);
    put_word_at(bytes, 40, width as u64);
    put_word_at(bytes, 48, n as u64);
    put_word_at(bytes, 56, e as u64);
    put_word_at(bytes, 64, m as u64);
    put_word_at(bytes, 72, ranks as u64);
    put_word_at(bytes, 80, 1);
    put_word_at(bytes, 88, 0);
    put_usize_words(bytes, 96, global);
    put_usize_words(bytes, 96 + 8 * n, extra);
    put_usize_words(bytes, 96 + 8 * (n + e), grid);
    put_usize_words(bytes, 96 + 8 * (n + e + m), decomp);
    put_usize_words(bytes, 96 + 8 * (n + e + 2 * m), perm);
    let extra_elements = match product_zero_first_usize(extra) {
        Some(elements) => elements,
        None => return Err(MpiProtocolKernelError::InvalidChunkedMetadata),
    };
    let (last, count, offset) = match chunked_rank_records(
        bytes,
        96 + 8 * (2 * n + e + 2 * m),
        global,
        decomp,
        ranks,
        my_rank,
        extra_elements,
        width,
        header_len,
        source,
    ) {
        Some(result) => result,
        None => return Err(MpiProtocolKernelError::InvalidChunkedMetadata),
    };
    if last != end {
        return Err(MpiProtocolKernelError::InvalidChunkedMetadata);
    }
    Ok(ChunkedHeaderRank { count, offset })
}

// ---------------------------------------------------------------------------
// Collective I/O agreement protocols (#445, PR 11d).
// ---------------------------------------------------------------------------

pub const AGREEMENT_CHUNK_BYTES: usize = 512;
pub const CATALOG_NAMESPACE: u64 = 0x494f_0000_0003;
pub const MAX_CATALOG_PATH_BYTES: usize = 64 * 1024;

/// The `MPI_MIN` word of `agree_phase` and `catalog::agree_path`'s validity gate: `1` for local
/// success and `0` for local failure.
pub fn phase_word(local_ok: bool) -> i32 {
    i32::from(local_ok)
}

/// Whether the `MPI_MIN` word of `agree_phase` reports that every rank succeeded.
pub fn phase_passed(reduced: i32) -> bool {
    reduced == 1
}

/// Whether the lane-wise `MPI_MIN` and `MPI_MAX` words of `agree_values` agree.
pub fn values_equal_u64(minimum: &[u64], maximum: &[u64]) -> bool {
    minimum == maximum
}

/// Whether the lane-wise `MPI_MIN` and `MPI_MAX` bytes of one `agree_byte_content` chunk agree.
pub fn bytes_equal_u8(minimum: &[u8], maximum: &[u8]) -> bool {
    minimum == maximum
}

/// Number of `AGREEMENT_CHUNK_BYTES`-byte chunks in `agree_byte_content` without `usize` overflow.
pub fn agreement_chunk_count(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (len - 1) / AGREEMENT_CHUNK_BYTES + 1
    }
}

/// Byte range `[start, end)` of chunk `chunk` in `agree_byte_content`, for
/// `chunk < agreement_chunk_count(len)`.
pub fn agreement_chunk_bounds(len: usize, chunk: usize) -> (usize, usize) {
    let start = chunk * AGREEMENT_CHUNK_BYTES;
    let rem = len - start;
    let chunk_len = if rem < AGREEMENT_CHUNK_BYTES {
        rem
    } else {
        AGREEMENT_CHUNK_BYTES
    };
    (start, start + chunk_len)
}

/// The five fixed header words of `descriptor_agreement`.
pub fn primary_fixed_header(operation: u64, local_len: usize, local_valid: bool) -> [u64; 5] {
    [
        IO_NAMESPACE,
        operation,
        FORMAT_VERSION,
        local_len as u64,
        if local_valid { 1 } else { 0 },
    ]
}

/// The five fixed header words of `catalog::catalog_header`.
pub fn catalog_fixed_header(operation: u64) -> [u64; 5] {
    [CATALOG_NAMESPACE, operation, FORMAT_VERSION, 0, 0]
}

/// `catalog::agree_path`'s local path check: non-empty, at most `MAX_CATALOG_PATH_BYTES`, no NUL.
pub fn valid_catalog_path(path: &[u8]) -> bool {
    !path.is_empty() && path.len() <= MAX_CATALOG_PATH_BYTES && !path.contains(&0)
}

// ---------------------------------------------------------------------------
// Collective I/O agreement entry and collection preparation protocols (#445, PR 11e).
// ---------------------------------------------------------------------------

/// Classification of one rank's local preparation outcome before `agree_mpi_preparation_with`.
pub enum PreparationLocal {
    Ok,
    OtherError,
    PriorityLimit,
}

/// Outcome of `agree_mpi_preparation_with`'s `MPI_MAX` reduction.
pub enum PreparationOutcome {
    Ok,
    PriorityLimit,
    Precondition,
}

/// The `MPI_MAX` word of `agree_mpi_preparation_with`: `0` (ok), `1` (other error), `2` (priority
/// limit).
pub fn preparation_state_word(local: PreparationLocal) -> i32 {
    match local {
        PreparationLocal::Ok => 0,
        PreparationLocal::OtherError => 1,
        PreparationLocal::PriorityLimit => 2,
    }
}

/// Decodes the `MPI_MAX`-reduced word of `agree_mpi_preparation_with`.
pub fn preparation_outcome(reduced: i32) -> PreparationOutcome {
    match reduced {
        0 => PreparationOutcome::Ok,
        2 => PreparationOutcome::PriorityLimit,
        _ => PreparationOutcome::Precondition,
    }
}

/// The five fixed header words of `collections::header`.
pub fn collection_fixed_header(operation: u64, count: usize) -> [u64; 5] {
    [IO_NAMESPACE, operation, FORMAT_VERSION, count as u64, 1]
}

/// Whether `collections::header` rejects the collection as empty (`count == 0`).
pub fn collection_is_empty(count: usize) -> bool {
    count == 0
}

/// Decodes the `MPI_MIN`-reduced `first_incompatible` word: `None` when every rank reported
/// `u64::MAX`, else `Some(reduced as usize)`.
pub fn incompatible_index(reduced: u64) -> Option<usize> {
    if reduced == u64::MAX {
        None
    } else {
        Some(reduced as usize)
    }
}

// #445 PR 8b2: named MPI catalog encoding/decoding, root container scan, and name lookup.

/// The fields of a container's committed records for catalog sizing and encoding.
pub trait CatalogRecords {
    fn name(&self, index: usize) -> &[u8];
    fn typ(&self, index: usize) -> u64;
    fn width(&self, index: usize) -> usize;
    fn global(&self, index: usize) -> &[usize];
    fn extra(&self, index: usize) -> &[usize];
    fn payload_offset(&self, index: usize) -> usize;
}

/// The total byte length of `count` encoded catalog records, checked against `u64` and `usize`.
#[allow(clippy::question_mark)]
pub fn named_catalog_len<R: CatalogRecords>(
    records: &R,
    count: usize,
) -> Result<usize, MpiProtocolKernelError> {
    let mut total = 0u64;
    let mut index = 0;
    while index < count {
        total = match named_catalog_add_entry_len(
            total,
            records.name(index).len(),
            records.global(index).len(),
            records.extra(index).len(),
        ) {
            Ok(next) => next,
            Err(e) => return Err(e),
        };
        index += 1;
    }
    checked_catalog_len_usize(total)
}

/// Append-only byte sink for catalog encoding (`Vec<u8>::extend_from_slice` in `encode_catalog`).
pub trait CatalogByteSink {
    fn push_bytes(&mut self, bytes: &[u8]);
}

/// Appends one little-endian `u64` word to `out`.
#[inline]
pub fn catalog_put_u64<W: CatalogByteSink>(out: &mut W, value: u64) {
    let bytes = value.to_le_bytes();
    out.push_bytes(&bytes);
}

/// Appends `values` as little-endian `u64` words to `out`.
#[inline]
pub fn catalog_put_usizes<W: CatalogByteSink>(out: &mut W, values: &[usize]) {
    let mut i = 0;
    while i < values.len() {
        catalog_put_u64(out, values[i] as u64);
        i += 1;
    }
}

/// Appends the six fixed little-endian `u64` header words of one catalog entry to `out`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn catalog_put_header<W: CatalogByteSink>(
    out: &mut W,
    name_len: usize,
    typ: u64,
    width: usize,
    global_len: usize,
    extra_len: usize,
    payload_offset: usize,
) {
    catalog_put_u64(out, name_len as u64);
    catalog_put_u64(out, typ);
    catalog_put_u64(out, width as u64);
    catalog_put_u64(out, global_len as u64);
    catalog_put_u64(out, extra_len as u64);
    catalog_put_u64(out, payload_offset as u64);
}

/// Appends one catalog entry (six header words, name bytes, global dims, extra dims) to `out`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn catalog_put_entry<W: CatalogByteSink>(
    out: &mut W,
    name: &[u8],
    typ: u64,
    width: usize,
    global: &[usize],
    extra: &[usize],
    payload_offset: usize,
) {
    catalog_put_header(
        out,
        name.len(),
        typ,
        width,
        global.len(),
        extra.len(),
        payload_offset,
    );
    out.push_bytes(name);
    catalog_put_usizes(out, global);
    catalog_put_usizes(out, extra);
}

/// Encodes `count` catalog records into `out` (reserved to `named_catalog_len`).
pub fn write_named_catalog<W: CatalogByteSink, R: CatalogRecords>(
    out: &mut W,
    records: &R,
    count: usize,
) {
    let mut index = 0;
    while index < count {
        catalog_put_entry(
            out,
            records.name(index),
            records.typ(index),
            records.width(index),
            records.global(index),
            records.extra(index),
            records.payload_offset(index),
        );
        index += 1;
    }
}

/// The parsed header fields and byte positions of one catalog entry (`NamedScan.readEntry`).
pub struct CatalogEntryHeader {
    pub name_start: usize,
    pub name_len: usize,
    pub typ: u64,
    pub width: u64,
    pub spatial: usize,
    pub extra_rank: usize,
    pub dims_start: usize,
    pub payload_offset: u64,
    pub next_at: usize,
}

/// Reads one little-endian `u64` word at `at` and returns `(word, at + 8)`.
#[inline(always)]
pub fn catalog_get_u64(bytes: &[u8], at: usize) -> Option<(u64, usize)> {
    if bytes.len() < 8 || at > bytes.len() - 8 {
        return None;
    }
    let last = bytes[at + 7];
    let word = u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        last,
    ]);
    Some((word, at + 8))
}

/// Reads `dst.len()` little-endian `u64` words from `bytes` starting at `at` into `dst`, returning
/// the byte offset after the last word, or `None` if fewer bytes remain or any word exceeds
/// `usize::MAX`.
#[inline(always)]
#[allow(clippy::question_mark)]
pub fn catalog_read_usizes(bytes: &[u8], at: usize, dst: &mut [usize]) -> Option<usize> {
    let mut pos = at;
    let mut i = 0;
    while i < dst.len() {
        let (word, next) = match catalog_get_u64(bytes, pos) {
            Some(pair) => pair,
            None => return None,
        };
        if word <= usize::MAX as u64 {
            dst[i] = word as usize;
            pos = next;
            i += 1;
        } else {
            return None;
        }
    }
    Some(pos)
}

/// Reads one catalog entry at `at` without extra structural filtering, matching
/// `NamedScan.readEntry`.
#[inline]
#[allow(clippy::question_mark)]
pub fn catalog_read_entry(bytes: &[u8], at: usize) -> Option<CatalogEntryHeader> {
    let (nl_u64, at) = match catalog_get_u64(bytes, at) {
        Some(pair) => pair,
        None => return None,
    };
    let (typ, at) = match catalog_get_u64(bytes, at) {
        Some(pair) => pair,
        None => return None,
    };
    let (width, at) = match catalog_get_u64(bytes, at) {
        Some(pair) => pair,
        None => return None,
    };
    let (spatial_u64, at) = match catalog_get_u64(bytes, at) {
        Some(pair) => pair,
        None => return None,
    };
    let (extra_u64, at) = match catalog_get_u64(bytes, at) {
        Some(pair) => pair,
        None => return None,
    };
    let (payload_offset, at) = match catalog_get_u64(bytes, at) {
        Some(pair) => pair,
        None => return None,
    };
    let rem_after_header = (bytes.len() - at) as u64;
    if nl_u64 > rem_after_header {
        return None;
    }
    let name_len = nl_u64 as usize;
    let name_start = at;
    let dims_start = at + name_len;
    let rem_words = ((bytes.len() - dims_start) as u64) / 8;
    if spatial_u64 > rem_words || extra_u64 > rem_words - spatial_u64 {
        return None;
    }
    let spatial = spatial_u64 as usize;
    let extra_rank = extra_u64 as usize;
    let next_at = dims_start + (spatial + extra_rank) * 8;
    Some(CatalogEntryHeader {
        name_start,
        name_len,
        typ,
        width,
        spatial,
        extra_rank,
        dims_start,
        payload_offset,
        next_at,
    })
}

/// Checks a decoded catalog entry's `payload_offset` against `start` and returns the next record
/// offset (`payload_offset + payload + 8`) when it fits `size` and `i64`.
#[allow(clippy::question_mark)]
pub fn catalog_next_offset(
    size: usize,
    start: usize,
    name_len: usize,
    metadata_len: usize,
    payload_offset: usize,
    payload: u64,
) -> Option<usize> {
    let header_len = match (NAMED_RECORD_HEADER_BYTES as usize).checked_add(name_len) {
        Some(n) => match n.checked_add(metadata_len) {
            Some(n) => n,
            None => return None,
        },
        None => return None,
    };
    match payload_offset.checked_sub(header_len) {
        Some(expected) => {
            if expected != start {
                return None;
            }
        }
        None => return None,
    }
    if payload > usize::MAX as u64 {
        return None;
    }
    let end = match payload_offset.checked_add(payload as usize) {
        Some(n) => match n.checked_add(8) {
            Some(n) => n,
            None => return None,
        },
        None => return None,
    };
    if end <= size && (end as u64) <= i64::MAX as u64 {
        Some(end)
    } else {
        None
    }
}

/// Host callbacks for `decode_named_catalog_from`: record validation (`named_mpi::accept_record`)
/// and storage of each accepted entry.
pub trait CatalogDecodeSink {
    fn accept_record(
        &self,
        name: &[u8],
        typ: u64,
        width: usize,
        metadata_len: usize,
        global: &[usize],
        extra: &[usize],
    ) -> Option<u64>;

    fn push_record(
        &mut self,
        name: &[u8],
        typ: u64,
        width: usize,
        global: &[usize],
        extra: &[usize],
        payload_offset: usize,
    ) -> bool;
}

/// Decodes `count` catalog entries from `bytes` starting at byte offset `at` and container offset
/// `start`, requiring the final byte offset to equal `bytes.len()` and the final container offset
/// to equal `tail`.
pub fn decode_named_catalog_from<S: CatalogDecodeSink>(
    bytes: &[u8],
    count: usize,
    at: usize,
    start: usize,
    tail: usize,
    size: usize,
    sink: &mut S,
) -> bool {
    let mut at = at;
    let mut start = start;
    let mut remaining = count;
    let mut dims = [0usize; MAX_PROTOCOL_RANK];
    while remaining > 0 {
        let entry = match catalog_read_entry(bytes, at) {
            Some(entry) => entry,
            None => return false,
        };
        if entry.width > usize::MAX as u64 || entry.payload_offset > usize::MAX as u64 {
            return false;
        }
        let rank_sum = match entry.spatial.checked_add(entry.extra_rank) {
            Some(n) => n,
            None => return false,
        };
        let rank_bytes = match rank_sum.checked_mul(8) {
            Some(n) => n,
            None => return false,
        };
        let metadata_len = match 16usize.checked_add(rank_bytes) {
            Some(n) => n,
            None => return false,
        };
        let rank = match named_record_layout(entry.spatial, entry.extra_rank, metadata_len) {
            Some(rank) => rank,
            None => return false,
        };
        if rank > dims.len() {
            return false;
        }
        if catalog_read_usizes(bytes, entry.dims_start, &mut dims[..rank]).is_none() {
            return false;
        }
        let name = &bytes[entry.name_start..entry.name_start + entry.name_len];
        let width = entry.width as usize;
        let payload_offset = entry.payload_offset as usize;
        let global = &dims[..entry.spatial];
        let extra = &dims[entry.spatial..rank];
        let payload = match sink.accept_record(name, entry.typ, width, metadata_len, global, extra)
        {
            Some(payload) => payload,
            None => return false,
        };
        let next_start = match catalog_next_offset(
            size,
            start,
            entry.name_len,
            metadata_len,
            payload_offset,
            payload,
        ) {
            Some(next) => next,
            None => return false,
        };
        if !sink.push_record(name, entry.typ, width, global, extra, payload_offset) {
            return false;
        }
        at = entry.next_at;
        start = next_start;
        remaining -= 1;
    }
    at == bytes.len() && start == tail
}

/// Decodes a broadcast named catalog from byte 0 starting at `NAMED_CONTAINER_BYTES` (32).
pub fn decode_named_catalog<S: CatalogDecodeSink>(
    bytes: &[u8],
    count: usize,
    tail: usize,
    size: usize,
    sink: &mut S,
) -> bool {
    decode_named_catalog_from(
        bytes,
        count,
        0,
        NAMED_CONTAINER_BYTES as usize,
        tail,
        size,
        sink,
    )
}

/// Outcome of inspecting one candidate record at offset `p` during `scan_root`.
pub enum ScanInspectOutcome {
    Stop,
    Fail(u64),
    Advance {
        name_len: usize,
        typ: u64,
        width: usize,
        spatial: usize,
        extra_rank: usize,
        payload_offset: usize,
        next_offset: usize,
    },
}

/// Host callbacks for `named_scan_root`: independent reads, duplicate-name tracking, host-owned
/// dimension storage (`prepare_dims` + `push_dim`), record validation (`named_mpi::check_record`),
/// and index storage.
pub trait NamedScanHost {
    fn read_container_header(&mut self, buf: &mut [u8; 32]) -> bool;
    fn read_record_header(&mut self, offset: usize, buf: &mut [u8; 72]) -> bool;
    /// Allocates and reads `body_len` bytes at `offset`. Returns `0` on success,
    /// `STATUS_ALLOCATION` on allocation failure, or `STATUS_METADATA_READ` on read failure.
    fn read_record_body(&mut self, offset: usize, body_len: usize) -> u64;
    fn record_body(&self) -> &[u8];
    fn seen_name(&self, name_len: usize) -> bool;
    fn prepare_dims(&mut self, rank: usize) -> bool;
    fn push_dim(&mut self, value: usize);
    #[allow(clippy::too_many_arguments)]
    fn check_record(
        &self,
        name_len: usize,
        typ: u64,
        width: usize,
        metadata_len: usize,
        payload: usize,
        spatial: usize,
        extra_rank: usize,
    ) -> Option<NamedRecordScalar>;
    fn read_commit_marker(&mut self, offset: usize, buf: &mut [u8; 8]) -> bool;
    fn push_record(
        &mut self,
        name_len: usize,
        typ: u64,
        width: usize,
        spatial: usize,
        extra_rank: usize,
        payload_offset: usize,
    ) -> bool;
}

#[inline(always)]
#[allow(clippy::question_mark, clippy::collapsible_match)]
fn parse_named_record_ranks(body: &[u8], nl: usize, ml: usize) -> Option<(usize, usize, usize)> {
    if nl > body.len() {
        return None;
    }
    let meta = &body[nl..];
    let nr = match catalog_get_u64(meta, 0) {
        Some((x, _)) => {
            if x > 0 && x <= MAX_PROTOCOL_RANK as u64 {
                x as usize
            } else {
                return None;
            }
        }
        None => return None,
    };
    let er = match catalog_get_u64(meta, 8) {
        Some((x, _)) => {
            if x <= MAX_PROTOCOL_RANK as u64 {
                x as usize
            } else {
                return None;
            }
        }
        None => return None,
    };
    let rank = match named_record_layout(nr, er, ml) {
        Some(rank) => rank,
        None => return None,
    };
    Some((nr, er, rank))
}

#[inline(always)]
fn read_named_record_dims<H: NamedScanHost>(host: &mut H, nl: usize, rank: usize) -> bool {
    let mut dim_idx = 0;
    let mut dim_off = 16;
    let mut ok = true;
    while ok && dim_idx < rank {
        let body = host.record_body();
        if nl > body.len() {
            ok = false;
        } else {
            match catalog_get_u64(&body[nl..], dim_off) {
                Some((word, next)) => {
                    if word <= usize::MAX as u64 {
                        host.push_dim(word as usize);
                        dim_off = next;
                        dim_idx += 1;
                    } else {
                        ok = false;
                    }
                }
                None => ok = false,
            }
        }
    }
    ok
}

/// Inspects one candidate record at offset `p` in a container of `size` bytes.
#[inline(always)]
#[allow(clippy::collapsible_match)]
pub fn named_scan_inspect<H: NamedScanHost>(
    host: &mut H,
    size: usize,
    p: usize,
    commit_marker: u64,
) -> ScanInspectOutcome {
    if p > size || size - p < NAMED_RECORD_HEADER_BYTES as usize {
        return ScanInspectOutcome::Stop;
    }
    let mut rh = [0u8; 72];
    if !host.read_record_header(p, &mut rh) {
        return ScanInspectOutcome::Fail(STATUS_METADATA_READ);
    }
    let record_header = match parse_named_record_header(&rh, p, size) {
        Some(h) => h,
        None => return ScanInspectOutcome::Stop,
    };
    let nl = record_header.name_len;
    let ml = record_header.metadata_len;
    let payload = record_header.payload_len;
    let end = record_header.end_offset;
    let body_len = record_header.body_len;
    let body_status = host.read_record_body(p + NAMED_RECORD_HEADER_BYTES as usize, body_len);
    if body_status != 0 {
        return ScanInspectOutcome::Fail(body_status);
    }
    if host.record_body().len() != body_len {
        return ScanInspectOutcome::Fail(STATUS_METADATA_READ);
    }
    if host.seen_name(nl) {
        return ScanInspectOutcome::Stop;
    }
    let (nr, er, rank) = match parse_named_record_ranks(host.record_body(), nl, ml) {
        Some(ranks) => ranks,
        None => return ScanInspectOutcome::Stop,
    };
    if !host.prepare_dims(rank) {
        return ScanInspectOutcome::Fail(STATUS_DIMENSIONS_ALLOCATION);
    }
    if !read_named_record_dims(host, nl, rank) {
        return ScanInspectOutcome::Stop;
    }
    let typ = match catalog_get_u64(&rh, 48) {
        Some((x, _)) => x,
        None => return ScanInspectOutcome::Stop,
    };
    let width = match catalog_get_u64(&rh, 56) {
        Some((x, _)) => {
            if x <= usize::MAX as u64 {
                x as usize
            } else {
                return ScanInspectOutcome::Stop;
            }
        }
        None => return ScanInspectOutcome::Stop,
    };
    let scalar = match host.check_record(nl, typ, width, ml, payload, nr, er) {
        Some(scalar) => scalar,
        None => return ScanInspectOutcome::Stop,
    };
    let mut marker = [0u8; 8];
    if !host.read_commit_marker(end - 8, &mut marker) {
        return ScanInspectOutcome::Fail(STATUS_METADATA_READ);
    }
    if u64::from_le_bytes(marker) != commit_marker {
        return ScanInspectOutcome::Stop;
    }
    match scalar {
        NamedRecordScalar::Retired => {
            return ScanInspectOutcome::Fail(unsupported_scalar_status(typ));
        }
        NamedRecordScalar::Supported => {}
    }
    ScanInspectOutcome::Advance {
        name_len: nl,
        typ,
        width,
        spatial: nr,
        extra_rank: er,
        payload_offset: p + NAMED_RECORD_HEADER_BYTES as usize + nl + ml,
        next_offset: end,
    }
}

/// Runs one step of `scan_root`: inspects `p`, and on `Advance` pushes the record to `host` and
/// returns `Ok(Some(next_offset))`.
#[inline(always)]
pub fn named_scan_step<H: NamedScanHost>(
    host: &mut H,
    size: usize,
    p: usize,
    commit_marker: u64,
) -> Result<Option<usize>, u64> {
    match named_scan_inspect(host, size, p, commit_marker) {
        ScanInspectOutcome::Stop => Ok(None),
        ScanInspectOutcome::Fail(status) => Err(status),
        ScanInspectOutcome::Advance {
            name_len,
            typ,
            width,
            spatial,
            extra_rank,
            payload_offset,
            next_offset,
        } => {
            if !host.push_record(name_len, typ, width, spatial, extra_rank, payload_offset) {
                return Err(STATUS_INDEX_ALLOCATION);
            }
            Ok(Some(next_offset))
        }
    }
}

/// Scans committed records from `start_p` up to `max_records`, returning the committed tail offset.
#[inline(always)]
pub fn named_scan_loop<H: NamedScanHost>(
    host: &mut H,
    size: usize,
    max_records: usize,
    start_p: usize,
    commit_marker: u64,
) -> Result<usize, u64> {
    let mut p = start_p;
    let mut remaining = max_records;
    while p < size {
        if remaining == 0 {
            return Err(STATUS_RECORD_LIMIT);
        }
        match named_scan_step(host, size, p, commit_marker) {
            Ok(Some(next)) => {
                p = next;
                remaining -= 1;
            }
            Ok(None) => return Ok(p),
            Err(status) => return Err(status),
        }
    }
    Ok(p)
}

/// Validates the container header and runs `named_scan_loop` from `NAMED_CONTAINER_BYTES` (32).
#[inline(always)]
pub fn named_scan_root<H: NamedScanHost>(
    host: &mut H,
    size: usize,
    max_records: usize,
    commit_marker: u64,
) -> Result<usize, u64> {
    if size < NAMED_CONTAINER_BYTES as usize {
        return Err(STATUS_CONTAINER_HEADER);
    }
    let mut header = [0u8; 32];
    if !host.read_container_header(&mut header) {
        return Err(STATUS_METADATA_READ);
    }
    if !valid_named_container_header(&header) {
        return Err(STATUS_CONTAINER_HEADER);
    }
    named_scan_loop(
        host,
        size,
        max_records,
        NAMED_CONTAINER_BYTES as usize,
        commit_marker,
    )
}

/// The first index in `0..records` whose name matches, or `None`.
pub fn find_record_by_name<N: RecordNames>(names: &N, records: usize) -> Option<usize> {
    let mut index = 0;
    while index < records {
        if names.matches(index) {
            return Some(index);
        }
        index += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// Named MPI record metadata match (`named_mpi::find_matching_record`, #445, PR 11f).
// ---------------------------------------------------------------------------

/// Compares a located named MPI record's scalar type, width, global shape, and extra shape
/// against the caller's target in `named_mpi::find_matching_record`.
#[allow(clippy::too_many_arguments)]
pub fn named_record_metadata_matches(
    rec_typ: u64,
    rec_width: usize,
    rec_global: &[usize],
    rec_extra: &[usize],
    expected_typ: u64,
    expected_width: usize,
    expected_global: &[usize],
    expected_extra: &[usize],
) -> bool {
    rec_typ == expected_typ
        && rec_width == expected_width
        && rec_global == expected_global
        && rec_extra == expected_extra
}

// ---------------------------------------------------------------------------
// Collective boolean state decoding (#445, PR 11b1).
// ---------------------------------------------------------------------------

/// Decodes `(all_ok, mixed)` from the `MPI_Allreduce(MIN)` and `MPI_Allreduce(MAX)` words of
/// `phase_word(local_ok)`: `(true, false)` for all-ok, `(false, false)` for all-failed, and
/// `(false, true)` for mixed outcomes.
#[inline(always)]
pub fn collective_state_flags(minimum: i32, maximum: i32) -> (bool, bool) {
    (minimum == 1, maximum == 1 && minimum == 0)
}
