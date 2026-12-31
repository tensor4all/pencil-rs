use std::f64::consts::PI;

use tenferro_cpu::CpuEngine;
use tenferro_fft::FftExecutor;

use super::super::check_stage_lengths;
use super::*;

/// `build_core`'s local preparation of an R2R plan: the length loop, then the warm-up.
fn prepare(
    exec: &mut LocalExec<'_>,
    ops: &[(Fold, R2rOp)],
    norm: R2rNorm,
) -> Result<R2rStages, MpiFftError> {
    let required =
        check_stage_lengths::<4>(ops.iter().map(|&(fold, op)| (fold, op.logical_len(fold))))?;
    R2rStages::prepare::<f64>(exec, ops.iter().copied(), norm, required)
}

/// The unnormalized FFTW-convention line transform of `op` (`R2rNorm::None`).
fn reference(op: R2rOp, x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let half = |i: usize| i as f64 + 0.5;
    let sum = |f: &dyn Fn(usize) -> f64| (0..n).map(f).sum::<f64>();
    (0..n)
        .map(|k| {
            let kf = k as f64;
            match op {
                R2rOp::R2r(R2rKind::DctI) => {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    x[0] + sign * x[n - 1]
                        + 2.0
                            * (1..n - 1)
                                .map(|j| x[j] * (PI * (j * k) as f64 / (nf - 1.0)).cos())
                                .sum::<f64>()
                }
                R2rOp::R2r(R2rKind::DctII) => 2.0 * sum(&|j| x[j] * (PI * half(j) * kf / nf).cos()),
                R2rOp::R2r(R2rKind::DctIII) => {
                    x[0] + 2.0
                        * (1..n)
                            .map(|j| x[j] * (PI * j as f64 * half(k) / nf).cos())
                            .sum::<f64>()
                }
                R2rOp::R2r(R2rKind::DctIV) => {
                    2.0 * sum(&|j| x[j] * (PI * half(j) * half(k) / nf).cos())
                }
                R2rOp::R2r(R2rKind::DstI) => {
                    2.0 * sum(&|j| x[j] * (PI * (j + 1) as f64 * (kf + 1.0) / (nf + 1.0)).sin())
                }
                R2rOp::R2r(R2rKind::DstII) => {
                    2.0 * sum(&|j| x[j] * (PI * half(j) * (kf + 1.0) / nf).sin())
                }
                R2rOp::R2r(R2rKind::DstIII) => {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    sign * x[n - 1]
                        + 2.0
                            * (0..n - 1)
                                .map(|j| x[j] * (PI * (j + 1) as f64 * half(k) / nf).sin())
                                .sum::<f64>()
                }
                R2rOp::R2r(R2rKind::DstIV) => {
                    2.0 * sum(&|j| x[j] * (PI * half(j) * half(k) / nf).sin())
                }
                R2rOp::Dht => sum(&|j| {
                    let angle = 2.0 * PI * (j * k) as f64 / nf;
                    x[j] * (angle.cos() + angle.sin())
                }),
            }
        })
        .collect()
}

/// `R2rOp::for_direction` (`route_kernel::effective_kind`): forward keeps the kind and the inverse
/// runs tenferro's `inverse_kind`; `R2R_KINDS` lists the kinds by discriminant.
#[test]
fn stage_kinds_follow_tenferro_inverse_kinds() {
    for (index, kind) in R2R_KINDS.into_iter().enumerate() {
        assert_eq!(kind as usize, index);
        let op = R2rOp::R2r(kind);
        assert_eq!(op.for_direction(RunDirection::Forward), op);
        assert_eq!(
            op.for_direction(RunDirection::Inverse),
            R2rOp::R2r(kind.inverse_kind())
        );
    }
    for direction in [RunDirection::Forward, RunDirection::Inverse] {
        assert_eq!(R2rOp::Dht.for_direction(direction), R2rOp::Dht);
    }
}

/// `R2rStages::run`: each direction runs its kind (tenferro's inverse kind for the inverse; the
/// Hartley transform for both) on every strided line of a `[2, 4, 3]` fold, from a separate
/// source and in place; `R2rNorm::Inverse` divides by the kind's normalization factor
/// (`2(n - 1)` for DCT-I, `2(n + 1)` for DST-I, `2n` for the other kinds, `n` for Hartley).
#[test]
fn stages_run_each_kind_and_its_inverse_along_the_fold() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let mut exec = LocalExec::new(&mut executor, &mut engine);
    let fold = Fold { dims: [2, 4, 3] };
    let input: Vec<f64> = (0..24)
        .map(|i| f64::from((i * 7 % 11) as u8) - 3.0)
        .collect();
    for op in R2R_KINDS.map(R2rOp::R2r).into_iter().chain([R2rOp::Dht]) {
        let factor = match op {
            R2rOp::R2r(R2rKind::DctI) => 6.0,
            R2rOp::R2r(R2rKind::DstI) => 10.0,
            R2rOp::R2r(_) => 8.0,
            R2rOp::Dht => 4.0,
        };
        for (norm, scale) in [(R2rNorm::None, 1.0), (R2rNorm::Inverse, factor)] {
            let stages = prepare(&mut exec, &[(fold, op)], norm).unwrap();
            for (direction, applied) in [
                (RunDirection::Forward, op),
                (
                    RunDirection::Inverse,
                    match op {
                        R2rOp::R2r(kind) => R2rOp::R2r(kind.inverse_kind()),
                        R2rOp::Dht => R2rOp::Dht,
                    },
                ),
            ] {
                let mut split = vec![f64::NAN; input.len()];
                stages
                    .run(
                        &mut exec,
                        0,
                        fold,
                        direction,
                        StageBuffers::Split(&input, &mut split),
                    )
                    .unwrap();
                let mut in_place = input.clone();
                stages
                    .run(
                        &mut exec,
                        0,
                        fold,
                        direction,
                        StageBuffers::InPlace(&mut in_place),
                    )
                    .unwrap();
                for lead in 0..2 {
                    for trail in 0..3 {
                        let at = |j: usize| lead + 2 * j + 8 * trail;
                        let line: Vec<f64> = (0..4).map(|j| input[at(j)]).collect();
                        for (k, exact) in reference(applied, &line).into_iter().enumerate() {
                            let exact = exact / scale;
                            for (buffers, out) in [("split", &split), ("in place", &in_place)] {
                                let actual = out[at(k)];
                                assert!(
                                    (actual - exact).abs() < 1e-9,
                                    "{op:?} {norm:?} {direction:?} {buffers} line ({lead}, {trail})[{k}]: {actual} vs {exact}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The length loop (`check_stage_lengths`, `route_kernel::stage_lengths`): the first stage whose
/// line is rejected (`InvalidShape`) or whose fold length overflows (`PreparationFailed`) fails, a
/// Hartley line has no length condition, and the warm-up runs on the largest fold.
#[test]
fn stage_lengths_fail_at_the_first_rejected_stage() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let mut exec = LocalExec::new(&mut executor, &mut engine);
    let overflow = (
        Fold {
            dims: [usize::MAX, 2, 1],
        },
        R2rOp::R2r(R2rKind::DctII),
    );
    let dct_i_one = (Fold { dims: [1, 1, 1] }, R2rOp::R2r(R2rKind::DctI));
    let dst_i_max = (
        Fold {
            dims: [0, usize::MAX, 0],
        },
        R2rOp::R2r(R2rKind::DstI),
    );
    let hartley_one = (Fold { dims: [1, 1, 1] }, R2rOp::Dht);
    let mut run = |ops: &[(Fold, R2rOp)]| prepare(&mut exec, ops, R2rNorm::None).map(|_| ());
    assert!(matches!(
        run(&[overflow, dct_i_one]),
        Err(MpiFftError::Fft(FftError::PreparationFailed))
    ));
    assert!(matches!(
        run(&[dct_i_one, overflow]),
        Err(MpiFftError::InvalidShape)
    ));
    assert!(matches!(
        run(&[hartley_one, dst_i_max]),
        Err(MpiFftError::InvalidShape)
    ));
    run(&[hartley_one]).unwrap();
    run(&[(Fold { dims: [1, 1, 1] }, R2rOp::R2r(R2rKind::DctII))]).unwrap();
    let wide = (Fold { dims: [3, 4, 1] }, R2rOp::R2r(R2rKind::DctII));
    let narrow = (Fold { dims: [1, 6, 1] }, R2rOp::R2r(R2rKind::DstIII));
    run(&[wide, narrow, hartley_one]).unwrap();
    // A broken engine fails every local call, so only a warm-up that runs reaches it.
    let mut broken = CpuEngine::serial();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        broken.with_exec(|_| panic!("breaks the engine"))
    }));
    assert!(unwind.is_err() && broken.is_broken());
    let mut exec = LocalExec::new(&mut executor, &mut broken);
    let mut run = |ops: &[(Fold, R2rOp)]| prepare(&mut exec, ops, R2rNorm::None).map(|_| ());
    run(&[(Fold { dims: [0, 4, 1] }, wide.1)]).unwrap();
    assert!(run(&[wide, narrow]).is_err());
}

#[test]
fn dct_i_rejects_length_one_even_without_local_elements() {
    let fold = Fold { dims: [0, 1, 0] };
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let mut exec = LocalExec::new(&mut executor, &mut engine);
    let ops = [(fold, R2rOp::R2r(R2rKind::DctI))];
    assert!(matches!(
        prepare(&mut exec, &ops, R2rNorm::None),
        Err(MpiFftError::InvalidShape)
    ));
}

#[test]
fn scaled_dct_ii_runs_leading_and_strided_lines() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let mut exec = LocalExec::new(&mut executor, &mut engine);
    for [stride, n, blocks] in [[2, 3, 1], [3, 3, 5], [1, 3, 9]] {
        let fold = Fold {
            dims: [stride, n, blocks],
        };
        let ops = [(fold, R2rOp::R2r(R2rKind::DctII))];
        let stages = prepare(&mut exec, &ops, R2rNorm::Inverse).unwrap();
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
                &mut exec,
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
                &mut exec,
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
