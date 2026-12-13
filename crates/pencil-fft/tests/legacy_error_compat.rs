//! Preserve exhaustive matches on the distributed and transpose errors.
#![cfg(feature = "distributed")]

use pencil_array::TransposeError;
use pencil_fft::FftError;

#[allow(dead_code)]
fn exhaustive_ffterror(error: FftError) {
    match error {
        FftError::InvalidDimensions => (),
        FftError::InvalidInputLayout => (),
        FftError::InputLayoutMismatch => (),
        FftError::OutputLayoutMismatch => (),
        FftError::ExtraShapeMismatch => (),
        FftError::WorkspaceMismatch => (),
        FftError::WorkspaceTooSmall { .. } => (),
        FftError::CollectiveDescriptorMismatch => (),
        FftError::CollectivePreconditionFailed => (),
        FftError::PreparationFailed => (),
        FftError::AllocationFailed { .. } => (),
        FftError::Pencil(_) => (),
        FftError::Array(_) => (),
        FftError::Transpose(_) => (),
        FftError::LocalTranspose(_) => (),
    }
}

#[allow(dead_code)]
fn exhaustive_transposeerror(error: TransposeError) {
    match error {
        TransposeError::IncompatibleTopology => (),
        TransposeError::IncompatibleGlobalShape => (),
        TransposeError::UnsupportedDecompositionChange => (),
        TransposeError::SourceLayoutMismatch => (),
        TransposeError::DestinationLayoutMismatch => (),
        TransposeError::ExtraShapeMismatch => (),
        TransposeError::WorkspaceTooSmall { .. } => (),
        TransposeError::CountOverflow => (),
        TransposeError::PreparationFailed => (),
        TransposeError::CollectiveDescriptorMismatch => (),
        TransposeError::CollectivePreconditionFailed => (),
        TransposeError::Array(_) => (),
    }
}
