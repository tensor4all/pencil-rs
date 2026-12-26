use std::fmt::Debug;

use mpi::datatype::Equivalence;
use pencil_array::PencilArray;
use pencil_fft::{
    CpuEngine, MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions, MpiFftWorkspace,
    R2rScalar,
};

fn expect_overlap_rejected<T: Debug>(res: Result<T, MpiFftError>, expected: &str, case: &str) {
    match res {
        Err(MpiFftError::Unsupported(reason)) => assert_eq!(reason, expected, "{case}"),
        other => panic!("{case}: expected Unsupported({expected:?}), got {other:?}"),
    }
}

pub(crate) fn assert_in_place_overlap_rejected<T, const N: usize, const M: usize>(
    plan: &MpiFftPlan<T, T, N, M>,
    carrier: &mut MpiFftInPlaceArray<T, N, M>,
    ws: &mut MpiFftWorkspace<T, N, M>,
    case: &str,
    engine: &mut CpuEngine,
) where
    T: R2rScalar + Equivalence + PartialEq + Debug,
{
    let mut run = MpiFftRunOptions::default();
    run.overlap = true;
    let before = carrier.view().expect("carrier view").as_slice().to_vec();
    expect_overlap_rejected(
        plan.forward_in_place(carrier, ws, &run, engine),
        "MpiFftRunOptions::overlap with an in-place run",
        case,
    );
    assert_eq!(
        carrier.view().expect("carrier view").as_slice(),
        before,
        "{case}"
    );
}

pub(crate) fn assert_non_p2p_overlap_rejected<T, const N: usize, const M: usize>(
    plan: &MpiFftPlan<T, T, N, M>,
    src: &PencilArray<T, N, M>,
    dst: &mut PencilArray<T, N, M>,
    ws: &mut MpiFftWorkspace<T, N, M>,
    case: &str,
    engine: &mut CpuEngine,
) where
    T: R2rScalar + Equivalence + PartialEq + Debug,
{
    let mut run = MpiFftRunOptions::default();
    run.overlap = true;
    let (src_before, dst_before) = (src.as_slice().to_vec(), dst.as_slice().to_vec());
    expect_overlap_rejected(
        plan.forward_into(src, dst, ws, &run, engine),
        "MpiFftRunOptions::overlap without point-to-point transitions",
        case,
    );
    assert_eq!(src.as_slice(), src_before, "{case}");
    assert_eq!(dst.as_slice(), dst_before, "{case}");
}
