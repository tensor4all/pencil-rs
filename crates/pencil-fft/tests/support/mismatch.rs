use pencil_fft::{FftError, MpiFftError};

pub(crate) fn assert_descriptor_mismatch<T>(result: Result<T, MpiFftError>, case: &str) {
    match result {
        Err(MpiFftError::Fft(FftError::CollectiveDescriptorMismatch)) => {}
        Err(error) => panic!("{case}: expected CollectiveDescriptorMismatch, got Err({error:?})"),
        Ok(_) => panic!("{case}: expected CollectiveDescriptorMismatch, got Ok"),
    }
}
