use std::num::NonZeroUsize;

use pencil_fft::{CpuEngine, Fftw, FftwPlanning};
use tenferro_cpu::Pool;

pub(crate) fn fftw_engine(planning: FftwPlanning, threads: usize) -> CpuEngine {
    fftw_engine_with_width(planning, threads, 1)
}

pub(crate) fn fftw_engine_with_width(
    planning: FftwPlanning,
    fftw_threads: usize,
    width: usize,
) -> CpuEngine {
    let threads = NonZeroUsize::new(fftw_threads).expect("a positive FFTW thread count");
    let fftw = Fftw::load(planning, threads)
        .expect("the host must provide both FFTW precisions and their thread runtime");
    let mut engine = if width == 1 {
        CpuEngine::serial()
    } else {
        let pool = Pool::builder().threads(width).build().unwrap();
        let engine = CpuEngine::try_new(pool).expect("reserve threadteam workers");
        assert!(engine.has_team());
        engine
    };
    assert_eq!(engine.num_threads(), width);
    fftw.install(&mut engine);
    let installed =
        Fftw::installed(&engine).expect("a provider installed by Fftw must read back as Fftw");
    assert_eq!(installed.planning(), planning, "planning mode round trip");
    assert_eq!(installed.threads(), threads, "thread count round trip");
    engine
}
