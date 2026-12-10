use super::{compare, dimensions, section};
use num_complex::Complex;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtnOptions, FftExecutor, FftNorm, FftnOptions, R2rKind, R2rNorm, R2rnOptions};
use tenferro_tensor::{Dest, Tensor};

pub const COMPLEX_CASES: &[&str] = &[
    "c2c_2d_3x4",
    "c2c_3d_3x2x5",
    "c2c_4d_2x1x3x4",
    "c2c_4d_2x3x2x3_sel0-3",
];
pub const SEPARABLE_CASES: &[&str] = &[
    "r2r_2d_3x4_dcti-dctii",
    "r2r_2d_3x4_dctiii-dctiv",
    "r2r_2d_3x4_dsti-dstii",
    "r2r_2d_3x4_dstiii-dstiv",
    "r2r_3d_3x2x4_extra2x3_dctii-none-dstii",
    "dht_2d_3x4_dht-dht",
    "dht_3d_3x2x4_extra2x3_dht-none-dht",
    "dht_4d_2x3x2x3_dht-none-none-dht",
];
fn kind(s: &str) -> R2rKind {
    match s {
        "dcti" => R2rKind::DctI,
        "dctii" => R2rKind::DctII,
        "dctiii" => R2rKind::DctIII,
        "dctiv" => R2rKind::DctIV,
        "dsti" => R2rKind::DstI,
        "dstii" => R2rKind::DstII,
        "dstiii" => R2rKind::DstIII,
        "dstiv" => R2rKind::DstIV,
        _ => panic!("unexpected R2R kind {s}"),
    }
}
macro_rules! replay {
    ($name:ident,$real:ty,$abs:expr,$rel:expr) => {
        pub fn $name(text: &str, engine: &mut CpuEngine) {
            let mut shape = dimensions(text, "original_shape");
            shape.extend(dimensions(text, "extra_shape"));
            let n = shape.iter().product();
            let axes: Vec<_> = dimensions(text, "selected_axes")
                .iter()
                .map(|&a| a as isize)
                .collect();
            let field = |key: &str| {
                text.lines()
                    .find_map(|line| line.strip_prefix(key))
                    .unwrap()
            };
            let operation = field("kind ");
            let element = field("element_kind ");
            assert!(text.starts_with("PENCIL_FFTW_REFERENCE 8\n"));
            assert_eq!(field("precision "), stringify!($real));
            let tensor = |values: Vec<f64>| match element {
                "real" => Tensor::from_vec_col_major(
                    shape.clone(),
                    values.into_iter().map(|v| v as $real).collect(),
                )
                .unwrap(),
                "complex" => Tensor::from_vec_col_major(
                    shape.clone(),
                    values
                        .chunks_exact(2)
                        .map(|v| Complex::<$real>::new(v[0] as $real, v[1] as $real))
                        .collect(),
                )
                .unwrap(),
                _ => panic!("unknown element type {element}"),
            };
            let mut fft = FftExecutor::default();
            for (input, expected) in [
                ("input", "forward_expected"),
                ("inverse_input", "backward_expected"),
                ("inverse_input", "inverse_expected"),
            ] {
                let x = tensor(section(text, input, element, n));
                let values = section(text, expected, element, n);
                let mut y = tensor(vec![f64::NAN; values.len()]);
                let inv = expected == "inverse_expected";
                let norm = if inv { R2rNorm::Inverse } else { R2rNorm::None };
                let result = match operation {
                    "c2c" => {
                        let opts = FftnOptions::default().axes(axes.clone());
                        if input == "input" {
                            fft.fftn_into(&x, &opts, engine, Dest::overwrite(&mut y))
                        } else {
                            fft.ifftn_into(
                                &x,
                                &opts.norm(if inv {
                                    FftNorm::Backward
                                } else {
                                    FftNorm::Forward
                                }),
                                engine,
                                Dest::overwrite(&mut y),
                            )
                        }
                    }
                    "dht" => fft.dhtn_into(
                        &x,
                        &DhtnOptions::default().axes(axes.clone()).norm(norm),
                        engine,
                        Dest::overwrite(&mut y),
                    ),
                    "r2r" => {
                        let kinds = field("axis_kinds ")
                            .split_whitespace()
                            .filter(|s| *s != "none")
                            .map(kind)
                            .map(|k| {
                                if input == "input" {
                                    k
                                } else {
                                    k.inverse_kind()
                                }
                            })
                            .collect();
                        fft.r2rn_into(
                            &x,
                            &R2rnOptions::default()
                                .axes(axes.clone())
                                .kinds(kinds)
                                .norm(norm),
                            engine,
                            Dest::overwrite(&mut y),
                        )
                    }
                    _ => panic!("unknown operation {operation}"),
                };
                #[cfg(feature = "fftw")]
                if operation != "c2c" {
                    assert_eq!(
                        result.unwrap_err().kind(),
                        tenferro_tensor::ErrorKind::Unsupported
                    );
                    continue;
                }
                result.unwrap();
                if element == "real" {
                    compare(
                        y.as_slice::<$real>().unwrap().iter().map(|&v| v as f64),
                        &values,
                        $abs,
                        $rel,
                        expected,
                    )
                } else {
                    compare(
                        y.as_slice::<Complex<$real>>()
                            .unwrap()
                            .iter()
                            .flat_map(|v| [v.re as f64, v.im as f64]),
                        &values,
                        $abs,
                        $rel,
                        expected,
                    )
                }
            }
        }
    };
}
replay!(single, f32, 2e-4, 2e-5);
replay!(double, f64, 2e-10, 2e-12);
