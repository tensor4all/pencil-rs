//! Standalone HDF5 rank, element-count, payload-byte and retired-scalar kernels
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
