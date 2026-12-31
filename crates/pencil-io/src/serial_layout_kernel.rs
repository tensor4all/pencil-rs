//! Standalone HDF5 rank, element-count, payload-byte, retired-scalar and axis-slot kernels
//! (`PencilSpec.Impl.SerialLayoutKernel`).

pub const SERIAL_MAX_RANK: usize = 32;
pub const FORMAT_VERSION: u64 = 4;

pub enum SerialLayoutKernelError {
    InvalidRank,
    GlobalElementLimit,
    SliceLengthMismatch,
    SerialPayloadBytes,
    RetiredScalar,
}

/// Where a native (C-order) axis comes from in the logical `[spatial..., extra...]` axis list.
pub enum NativeAxisSlot {
    Spatial { axis: usize },
    Extra { axis: usize },
}

/// One canonical little-endian scalar encoder (`IoElement::encode_le`, implemented for every
/// `IoElement` in `format.rs`): appends the `width` bytes of `self` to `out`.
pub trait LeEncode {
    fn encode_le(self, out: &mut Vec<u8>);
}

/// One canonical little-endian scalar decoder (`IoElement::decode_le`, implemented for every
/// `IoElement` in `format.rs`).
pub trait LeDecode {
    fn decode_le(bytes: &[u8]) -> Self;
}

/// Appends the encoding of every value in order: the serial HDF5 payload.
pub fn serial_pack<T: LeEncode + Copy>(values: &[T], out: &mut Vec<u8>) {
    let mut index = 0;
    while index < values.len() {
        values[index].encode_le(out);
        index += 1;
    }
}

/// Decodes the `width` bytes at `index * width` of `packed` into `destination[index]` for every
/// slot. Callers pass `packed.len() == destination.len() * width`.
pub fn serial_unpack<T: LeDecode>(packed: &[u8], width: usize, destination: &mut [T]) {
    let mut index = 0;
    while index < destination.len() {
        let start = index * width;
        destination[index] = T::decode_le(&packed[start..start + width]);
        index += 1;
    }
}

/// A scalar metadata expectation: the stored attribute is exactly `[expected]`.
pub fn scalar_matches(read: &[u64], expected: u64) -> bool {
    read.len() == 1 && read[0] == expected
}

/// `metadata_acceptance`'s payload size check: the zero-first element count exists and, under the
/// byte rule, its product with a nonzero `width` fits `u64`; a zero byte width always fits.
pub fn shape_bytes_fit(elements: Option<u64>, bytes_rule: bool, width: u64) -> bool {
    if bytes_rule && width == 0 {
        return true;
    }
    match elements {
        None => false,
        Some(elements) => {
            if !bytes_rule {
                return true;
            }
            elements.checked_mul(width).is_some()
        }
    }
}

/// The HDF5 readers' version check of a stored `version` attribute, and their rejection of a
/// `retired` scalar code: only a current-version dataset reports it.
pub fn check_retired_scalar(
    version: &[u64],
    retired: bool,
) -> Result<bool, SerialLayoutKernelError> {
    let version_ok = version.len() == 1 && version[0] == FORMAT_VERSION;
    if version_ok && retired {
        return Err(SerialLayoutKernelError::RetiredScalar);
    }
    Ok(version_ok)
}

/// At least one global axis and at most `SERIAL_MAX_RANK` axes in total.
pub fn validate_serial_rank(
    global_rank: usize,
    extra_rank: usize,
) -> Result<(), SerialLayoutKernelError> {
    if global_rank != 0
        && global_rank <= SERIAL_MAX_RANK
        && extra_rank <= SERIAL_MAX_RANK - global_rank
    {
        Ok(())
    } else {
        Err(SerialLayoutKernelError::InvalidRank)
    }
}

pub fn checked_combined_elements(
    global_elements: usize,
    extra_elements: usize,
) -> Result<usize, SerialLayoutKernelError> {
    global_elements
        .checked_mul(extra_elements)
        .ok_or(SerialLayoutKernelError::GlobalElementLimit)
}

/// The slice length must equal the element count, and its bytes must fit `isize`.
pub fn validate_serial_payload_bytes(
    elements: usize,
    len: usize,
    width: usize,
) -> Result<usize, SerialLayoutKernelError> {
    if elements != len {
        return Err(SerialLayoutKernelError::SliceLengthMismatch);
    }
    match len.checked_mul(width) {
        Some(bytes) => {
            if bytes <= isize::MAX as usize {
                Ok(bytes)
            } else {
                Err(SerialLayoutKernelError::SerialPayloadBytes)
            }
        }
        None => Err(SerialLayoutKernelError::SerialPayloadBytes),
    }
}

/// The logical axis at native position `native_pos`: the column-major payload varies logical
/// axis 0 fastest, while MPI subarrays and HDF5 dataspaces list the fastest axis last, so
/// native order is the reversed logical order.
// Pinned Aeneas does not model `?` on `Option`.
#[allow(clippy::question_mark)]
pub fn native_axis_slot(
    spatial_rank: usize,
    extra_rank: usize,
    native_pos: usize,
) -> Option<NativeAxisSlot> {
    let total = match spatial_rank.checked_add(extra_rank) {
        Some(total) => total,
        None => return None,
    };
    if native_pos >= total {
        return None;
    }
    let logical = total - 1 - native_pos;
    if logical < spatial_rank {
        Some(NativeAxisSlot::Spatial { axis: logical })
    } else {
        Some(NativeAxisSlot::Extra {
            axis: logical - spatial_rank,
        })
    }
}
