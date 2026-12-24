use std::num::NonZeroUsize;

use pencil_fft::{CpuEngine, Fftw, FftwPlanning};

pub(crate) fn fftw_engine(planning: FftwPlanning, threads: usize) -> CpuEngine {
    let threads = NonZeroUsize::new(threads).expect("a positive FFTW thread count");
    let fftw = Fftw::load(planning, threads)
        .expect("the host must provide both FFTW precisions and their thread runtime");
    let mut engine = CpuEngine::serial();
    fftw.install(&mut engine);
    let installed =
        Fftw::installed(&engine).expect("a provider installed by Fftw must read back as Fftw");
    assert_eq!(installed.planning(), planning, "planning mode round trip");
    assert_eq!(installed.threads(), threads, "thread count round trip");
    engine
}
