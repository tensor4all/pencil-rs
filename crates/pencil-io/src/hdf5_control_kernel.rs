//! Standalone parallel HDF5 chunk/filter and session path kernels (`PencilSpec.Impl.Hdf5ControlKernel`).

pub const HDF5_MAX_RANK: usize = 32;
pub const MAX_HDF5_DEPTH: usize = 32;
pub const MAX_HDF5_PATH: usize = 4096;
pub const MAX_HDF5_COMPONENT: usize = 255;

pub enum Hdf5ControlKernelError {
    OutputTooSmall,
}

/// Every chunk extent fits `1..=u32::MAX` and one chunk of `width`-byte elements stays below 4
/// GiB.
fn chunks_valid(chunks: &[usize], width: usize) -> bool {
    let mut bytes = width as u64;
    let mut axis = 0;
    while axis < chunks.len() {
        let x = chunks[axis];
        if x == 0 || x as u64 > u32::MAX as u64 {
            return false;
        }
        bytes = match bytes.checked_mul(x as u64) {
            Some(next) => next,
            None => return false,
        };
        axis += 1;
    }
    bytes < (1u64 << 32)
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

// Callers keep `start + len <= bytes.len()`.
fn is_dot_or_dotdot(bytes: &[u8], start: usize, len: usize) -> bool {
    (len == 1 && bytes[start] == b'.')
        || (len == 2 && bytes[start] == b'.' && bytes[start + 1] == b'.')
}

// Callers keep `start + len <= bytes.len()`.
fn valid_component(bytes: &[u8], start: usize, len: usize) -> bool {
    len != 0 && len <= MAX_HDF5_COMPONENT && !is_dot_or_dotdot(bytes, start, len)
}

/// The lowercase hexadecimal digit of a nibble below 16.
fn hex_digit(nibble: u8) -> u8 {
    if nibble < 10 {
        b'0' + nibble
    } else {
        b'a' - 10 + nibble
    }
}

/// Appends the two lowercase hexadecimal digits of every byte of `name`, high nibble first: the
/// HDF5 link component of a named dataset. Callers reserve `2 * name.len()` more bytes first.
pub fn push_hex_link(name: &[u8], out: &mut Vec<u8>) {
    let mut index = 0;
    while index < name.len() {
        out.push(hex_digit(name[index] >> 4));
        out.push(hex_digit(name[index] & 15));
        index += 1;
    }
}

/// Splits at every `/` byte; UTF-8 never encodes `/` inside another character.
fn valid_hdf5_components(path: &[u8]) -> bool {
    let mut components = 1;
    let mut start = 0;
    let mut i = 0;
    while i < path.len() {
        if path[i] == b'/' {
            if components == MAX_HDF5_DEPTH || !valid_component(path, start, i - start) {
                return false;
            }
            components += 1;
            start = i + 1;
        }
        i += 1;
    }
    valid_component(path, start, path.len() - start)
}

/// The backend's chunk and filter acceptance rule.
#[allow(clippy::too_many_arguments)]
pub fn validate_hdf5_controls(
    has_chunks: bool,
    chunks: &[usize],
    rank: usize,
    width: usize,
    shuffle: bool,
    has_deflate: bool,
    deflate_level: u8,
    collective: bool,
) -> bool {
    let filtered = shuffle || has_deflate;
    if has_chunks
        && (chunks.len() != rank || chunks.len() > HDF5_MAX_RANK || !chunks_valid(chunks, width))
    {
        return false;
    }
    if filtered && !has_chunks {
        return false;
    }
    if has_deflate && deflate_level > 9 {
        return false;
    }
    !(filtered && !collective && has_chunks)
}

/// Writes `[2, shuffle, deflate + 1 or 0, chunks.len(), chunks...]` and returns its length.
/// Leaves `out` unchanged on `OutputTooSmall`.
pub fn encode_hdf5_control_words(
    chunks: &[usize],
    shuffle: bool,
    has_deflate: bool,
    deflate_level: u8,
    out: &mut [u64],
) -> Result<usize, Hdf5ControlKernelError> {
    let len = match chunks.len().checked_add(4) {
        Some(len) => len,
        None => return Err(Hdf5ControlKernelError::OutputTooSmall),
    };
    if len > out.len() {
        return Err(Hdf5ControlKernelError::OutputTooSmall);
    }
    out[0] = 2;
    out[1] = if shuffle { 1 } else { 0 };
    out[2] = if has_deflate {
        deflate_level as u64 + 1
    } else {
        0
    };
    out[3] = chunks.len() as u64;
    let mut axis = 0;
    while axis < chunks.len() {
        out[axis + 4] = chunks[axis] as u64;
        axis += 1;
    }
    Ok(len)
}

/// A non-empty path of at most `MAX_HDF5_PATH` bytes without NUL, split at `/` into at most
/// `MAX_HDF5_DEPTH` components of `1..=MAX_HDF5_COMPONENT` bytes, none of them `.` or `..`.
pub fn valid_hdf5_path_bytes(path: &[u8]) -> bool {
    !path.is_empty()
        && path.len() <= MAX_HDF5_PATH
        && !contains_nul_u8(path)
        && valid_hdf5_components(path)
}

// ---------------------------------------------------------------------------
// Collective HDF5 session descriptor bound (#445, PR 11e).
// ---------------------------------------------------------------------------

/// Maximum byte length of a collective HDF5 session descriptor (64 KiB).
pub const MAX_SESSION_DESCRIPTOR_BYTES: usize = 64 * 1024;

/// Whether one rank's session descriptor byte length fits `MAX_SESSION_DESCRIPTOR_BYTES`.
pub fn session_descriptor_within_bound(len: usize) -> bool {
    len <= MAX_SESSION_DESCRIPTOR_BYTES
}

// ---------------------------------------------------------------------------
// Named HDF5 link absence and original-name equality (#445, PR 11f).
// ---------------------------------------------------------------------------

/// Collective decision for `hdf5_io::check_named_absent`.
pub enum NamedLinkAbsence {
    Absent,
    Duplicate,
    Mixed,
}

/// Classifies `(all_exist, mixed)` from `collective_state` in `check_named_absent`.
pub fn classify_named_link_absence(all_exist: bool, mixed: bool) -> NamedLinkAbsence {
    if mixed {
        NamedLinkAbsence::Mixed
    } else if all_exist {
        NamedLinkAbsence::Duplicate
    } else {
        NamedLinkAbsence::Absent
    }
}

/// Byte-slice equality for HDF5 original-name validation (`validate_and_open_dataset`).
pub fn named_bytes_equal(actual: &[u8], expected: &[u8]) -> bool {
    actual == expected
}

// ---------------------------------------------------------------------------
// Collective HDF5 session tree-walk budget kernels (#445, PR 11b1).
// ---------------------------------------------------------------------------

/// Maximum objects admitted during an HDF5 session tree walk (`PublicHdf5TreeLimits.objects`).
pub const MAX_TREE_OBJECTS: usize = 65_536;

/// Maximum aggregate path and metadata bytes admitted during an HDF5 session tree walk
/// (`PublicHdf5TreeLimits.bytes`).
pub const MAX_TREE_BYTES: usize = 16 * 1024 * 1024;

/// Whether a group's child count fits within the remaining `max_objects` tree budget.
#[inline(always)]
pub fn tree_child_count_within_bound(count: u64, seen_len: usize, max_objects: usize) -> bool {
    seen_len <= max_objects && count <= (max_objects - seen_len) as u64
}

/// Whether one visited object can be admitted into the seen-identity set under `max_objects`.
#[inline(always)]
pub fn tree_admit_object(seen_len: usize, fresh: bool, max_objects: usize) -> bool {
    seen_len < max_objects && fresh
}

/// Adds `add` bytes to the running tree byte budget `used` and checks `<= max_bytes`.
#[inline(always)]
pub fn tree_add_bytes(used: usize, add: usize, max_bytes: usize) -> Option<usize> {
    match used.checked_add(add) {
        Some(next) if next <= max_bytes => Some(next),
        _ => None,
    }
}
