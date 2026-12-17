//! The parallel HDF5 chunk and filter control checks, their agreed control
//! words, and the session path rules of `pencil-io`.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/Hdf5ControlKernel.lean`.

pub const HDF5_MAX_RANK: usize = 32;
pub const MAX_HDF5_DEPTH: usize = 32;
pub const MAX_HDF5_PATH: usize = 4096;
pub const MAX_HDF5_COMPONENT: usize = 255;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Hdf5ControlKernelError {
    OutputTooSmall,
}

/// Every chunk extent fits `1..=u32::MAX` and one chunk of `width`-byte
/// elements stays below 4 GiB.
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

/// Writes `[2, shuffle, deflate + 1 or 0, chunks.len(), chunks...]` and returns
/// its length. Leaves `out` unchanged on `OutputTooSmall`.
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

/// A non-empty path of at most `MAX_HDF5_PATH` bytes without NUL, split at
/// `/` into at most `MAX_HDF5_DEPTH` components of `1..=MAX_HDF5_COMPONENT`
/// bytes, none of them `.` or `..`.
pub fn valid_hdf5_path_bytes(path: &[u8]) -> bool {
    !path.is_empty()
        && path.len() <= MAX_HDF5_PATH
        && !contains_nul_u8(path)
        && valid_hdf5_components(path)
}
