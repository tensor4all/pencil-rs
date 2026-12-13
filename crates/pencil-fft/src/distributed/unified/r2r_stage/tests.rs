use super::*;

#[test]
fn dct_i_rejects_length_one_even_without_local_elements() {
    let fold = Fold { dims: [0, 1, 0] };
    let exec = LocalExec::adopt(CpuEngine::serial());
    let ops = [(fold, R2rOp::R2r(R2rKind::DctI))];
    assert!(matches!(
        R2rStages::<f64>::prepare(&exec, ops.into_iter(), R2rNorm::None),
        Err(MpiFftError::InvalidShape)
    ));
}

#[test]
fn scaled_dct_ii_runs_strided_lines_across_a_slab_boundary() {
    let exec = LocalExec::adopt(CpuEngine::serial());
    for [stride, n, blocks] in [[2, 3, 1], [3, 3, 5], [1, 3, LANES + 1]] {
        let fold = Fold {
            dims: [stride, n, blocks],
        };
        let ops = [(fold, R2rOp::R2r(R2rKind::DctII))];
        let mut stages =
            R2rStages::<f64>::prepare(&exec, ops.into_iter(), R2rNorm::Inverse).unwrap();
        assert!(stages.input.len() <= n * LANES && stages.output.len() <= n * LANES);
        let mut input = vec![0.0; fold.len().unwrap()];
        let mut expected = input.clone();
        for lane in 0..stride * blocks {
            let offset = lane / stride * n * stride + lane % stride;
            let value = (lane + 1) as f64;
            input[offset + stride] = value;
            expected[offset] = value / 3.0;
            expected[offset + 2 * stride] = -value / 3.0;
        }
        let mut out = vec![f64::NAN; input.len()];
        stages
            .run(
                &exec,
                0,
                fold,
                RunDirection::Forward,
                StageBuffers::Split(&input, &mut out),
            )
            .unwrap();
        for (actual, exact) in out.iter().zip(expected) {
            assert!((actual - exact).abs() < 1e-12, "{actual} vs {exact}");
        }
        stages
            .run(
                &exec,
                0,
                fold,
                RunDirection::Inverse,
                StageBuffers::InPlace(&mut out),
            )
            .unwrap();
        for (actual, exact) in out.iter().zip(input) {
            assert!(
                (actual - exact / 6.0).abs() < 1e-12,
                "{actual} vs {exact}/6"
            );
        }
    }
}
