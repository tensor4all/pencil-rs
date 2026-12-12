//! Exhaustive-match compatibility and default-backend checks for the retained
//! local R2R/DHT error surfaces.
use pencil_fft::{BackendKind, LocalDhtPlan, LocalR2rError, LocalR2rPlan, R2rKind};

fn r2r(error: LocalR2rError) -> &'static str {
    match error {
        LocalR2rError::InvalidLength => "invalid",
        LocalR2rError::LengthOverflow => "overflow",
        LocalR2rError::NonIntegralBatch => "batch",
        LocalR2rError::BufferLengthMismatch => "buffers",
        LocalR2rError::ComplexLineTooSmall { .. } => "complex",
        LocalR2rError::ScratchTooSmall { .. } => "scratch",
    }
}

#[test]
fn legacy_local_error_surfaces_are_closed_and_defaults_are_rust() {
    assert_eq!(r2r(LocalR2rError::InvalidLength), "invalid");
    assert_eq!(
        LocalR2rPlan::<f64>::new(2, R2rKind::DctI)
            .unwrap()
            .backend_kind(),
        BackendKind::RustFft
    );
    assert_eq!(
        LocalDhtPlan::<f64>::new(1).unwrap().backend_kind(),
        BackendKind::RustFft
    );
}
