#[path = "reference/equal_shape.rs"]
mod equal_shape;

use num_complex::Complex;
use std::{env, fs, path::PathBuf};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftnOptions};
use tenferro_tensor::{Dest, Tensor};

const CASES: &[&str] = &[
    "2d_3x1",
    "2d_3x2",
    "3d_3x1x4_extra2x3",
    "3d_3x1x5_extra2x3",
    "4d_2x1x3x3_extra2",
    "4d_2x3x2x3_sel0",
    "4d_2x3x2x3_sel0-2",
    "4d_2x3x2x3_sel0-3",
    "3d_2x3x4_extra2_sel0-2",
    "3d_2x3x4_extra2x3_sel1-2",
    "3d_2x3x4_extra2x3_sel2",
    "3d_2x3x1_extra2x3_sel2",
];

fn dimensions(text: &str, key: &str) -> Vec<usize> {
    text.lines()
        .map(str::split_whitespace)
        .find(|w| w.clone().next() == Some(key))
        .unwrap()
        .skip(1)
        .map(|n| n.parse().unwrap())
        .collect()
}

fn section(text: &str, name: &str, kind: &str, len: usize) -> Vec<f64> {
    let header = format!("section {name} {kind} {len}");
    let mut lines = text.lines().skip_while(|&line| line != header);
    assert_eq!(lines.next(), Some(header.as_str()));
    let width = if kind == "complex" { 2 } else { 1 };
    let mut out = Vec::with_capacity(len * width);
    for _ in 0..len {
        let values: Vec<f64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|n| n.parse().unwrap())
            .collect();
        assert_eq!(values.len(), width);
        out.extend(values);
    }
    assert_eq!(lines.next(), Some("end"));
    out
}

fn compare(actual: impl Iterator<Item = f64>, expected: &[f64], abs: f64, rel: f64, label: &str) {
    let actual: Vec<_> = actual.collect();
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= abs + rel * a.abs().max(e.abs()),
            "{label}[{i}]: {a} != {e}"
        );
    }
}

macro_rules! replay {
    ($name:ident, $real:ty, $abs:expr, $rel:expr) => {
        fn $name(text: &str, engine: &mut CpuEngine) {
            assert!(text.starts_with("PENCIL_FFTW_REFERENCE 8\n"));
            assert!(
                text.lines()
                    .any(|l| l == concat!("precision ", stringify!($real)))
            );
            let mut shape = dimensions(text, "original_shape");
            shape.extend(dimensions(text, "extra_shape"));
            let mut axes = dimensions(text, "selected_axes");
            let reduced = *axes.iter().min().unwrap();
            // Fixture format 8 reduces the smallest selected axis; tenferro reduces the last listed.
            axes.retain(|&a| a != reduced);
            axes.push(reduced);
            let opts = FftnOptions::default()
                .shape(Some(axes.iter().map(|&a| shape[a]).collect()))
                .axes(axes.iter().map(|&a| a as isize).collect());
            let mut half = shape.clone();
            half[reduced] = shape[reduced] / 2 + 1;
            let n = shape.iter().product();
            let m = half.iter().product();
            let x = Tensor::from_vec_col_major(
                shape.clone(),
                section(text, "input", "real", n)
                    .into_iter()
                    .map(|x| x as $real)
                    .collect(),
            )
            .unwrap();
            let y = Tensor::from_vec_col_major(
                half.clone(),
                section(text, "inverse_input", "complex", m)
                    .chunks_exact(2)
                    .map(|v| Complex::new(v[0] as $real, v[1] as $real))
                    .collect(),
            )
            .unwrap();
            let mut fft = FftExecutor::default();
            let scale: usize = axes.iter().map(|&a| shape[a]).product();
            for (norm, divisor) in [(FftNorm::Backward, 1.), (FftNorm::Forward, scale as f64)] {
                let mut spectrum = Tensor::from_vec_col_major(
                    half.clone(),
                    vec![Complex::<$real>::new(<$real>::NAN, <$real>::NAN); m],
                )
                .unwrap();
                fft.rfftn_into(
                    &x,
                    &opts.clone().norm(norm),
                    engine,
                    Dest::overwrite(&mut spectrum),
                )
                .unwrap();
                let expected: Vec<_> = section(text, "forward_expected", "complex", m)
                    .iter()
                    .map(|v| v / divisor)
                    .collect();
                compare(
                    spectrum
                        .as_slice::<Complex<$real>>()
                        .unwrap()
                        .iter()
                        .flat_map(|v| [v.re as f64, v.im as f64]),
                    &expected,
                    $abs,
                    $rel,
                    "rfftn",
                );
            }
            for (norm, label) in [
                (FftNorm::Backward, "inverse_expected"),
                (FftNorm::Forward, "backward_expected"),
            ] {
                let mut real =
                    Tensor::from_vec_col_major(shape.clone(), vec![<$real>::NAN; n]).unwrap();
                fft.irfftn_into(
                    &y,
                    &opts.clone().norm(norm),
                    engine,
                    Dest::overwrite(&mut real),
                )
                .unwrap();
                compare(
                    real.as_slice::<$real>().unwrap().iter().map(|&v| v as f64),
                    &section(text, label, "real", n),
                    $abs,
                    $rel,
                    label,
                );
            }
        }
    };
}
replay!(single, f32, 2e-4, 2e-5);
replay!(double, f64, 2e-10, 2e-12);

fn main() {
    let mut args = env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .expect("expected fixture directory from tools/fftw-reference/generate.jl"),
    );
    let mut engine = CpuEngine::serial();
    #[cfg(feature = "fftw")]
    {
        let threads = args
            .next()
            .expect("expected FFTW thread count")
            .parse()
            .unwrap();
        tenferro_fft::Fftw::load(tenferro_fft::FftwPlanning::Estimate, threads)
            .unwrap()
            .install(&mut engine);
    }
    assert!(args.next().is_none(), "unexpected argument");
    for case in CASES {
        for (prec, check) in [("f32", single as fn(&str, &mut CpuEngine)), ("f64", double)] {
            let path = dir.join(format!("r2c_{case}_{prec}.txt"));
            eprintln!("replaying {}", path.display());
            check(&fs::read_to_string(path).unwrap(), &mut engine);
        }
    }
    println!("PASS: {} real Fourier fixtures", 2 * CASES.len());
    for (prec, check) in [
        ("f32", equal_shape::single as fn(&str, &mut CpuEngine)),
        ("f64", equal_shape::double),
    ] {
        for name in equal_shape::COMPLEX_CASES
            .iter()
            .map(|s| s.to_string())
            .chain(
                equal_shape::SEPARABLE_CASES
                    .iter()
                    .flat_map(|s| [format!("{s}_real"), format!("{s}_complex")]),
            )
        {
            let path = dir.join(format!("{name}_{prec}.txt"));
            eprintln!("replaying {}", path.display());
            check(&fs::read_to_string(path).unwrap(), &mut engine);
        }
    }
    println!(
        "PASS: C2C ({} fixtures), R2R/DHT ({} fixtures, {})",
        2 * equal_shape::COMPLEX_CASES.len(),
        4 * equal_shape::SEPARABLE_CASES.len(),
        if cfg!(feature = "fftw") {
            "expected Unsupported"
        } else {
            "numerical comparison"
        }
    );
}
