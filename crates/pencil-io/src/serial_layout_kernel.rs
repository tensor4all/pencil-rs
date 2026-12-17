//! The serial HDF5 logical rank, combined element count and payload byte
//! checks of `pencil-io`.
//!
//! Standalone (no external crates, no `#[cfg]`) so Charon and Aeneas extract
//! it into `spec/lean/PencilSpec/Impl/SerialLayoutKernel.lean`.

pub const SERIAL_MAX_RANK: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SerialLayoutKernelError {
    InvalidRank,
    GlobalElementLimit,
    SliceLengthMismatch,
    SerialPayloadBytes,
}

/// At least one global axis and at most `SERIAL_MAX_RANK` axes in total.
pub fn validate_serial_rank(
    global_rank: usize,
    extra_rank: usize,
) -> Result<(), SerialLayoutKernelError> {
    if global_rank == 0 {
        return Err(SerialLayoutKernelError::InvalidRank);
    }
    match global_rank.checked_add(extra_rank) {
        Some(rank) => {
            if rank <= SERIAL_MAX_RANK {
                Ok(())
            } else {
                Err(SerialLayoutKernelError::InvalidRank)
            }
        }
        None => Err(SerialLayoutKernelError::InvalidRank),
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

/// The slice length must equal the element count, and its bytes must fit
/// `isize`.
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
