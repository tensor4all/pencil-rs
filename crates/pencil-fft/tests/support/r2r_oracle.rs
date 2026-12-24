use std::f64::consts::{PI, TAU};

use pencil_fft::Complex;
use tenferro_fft::R2rKind;

fn paired_kind(kind: R2rKind) -> R2rKind {
    match kind {
        R2rKind::DctII => R2rKind::DctIII,
        R2rKind::DctIII => R2rKind::DctII,
        R2rKind::DstII => R2rKind::DstIII,
        R2rKind::DstIII => R2rKind::DstII,
        other => other,
    }
}

fn logical_scale(kind: R2rKind, length: usize) -> f64 {
    match kind {
        R2rKind::DctI => (2 * (length - 1)) as f64,
        R2rKind::DstI => (2 * (length + 1)) as f64,
        _ => (2 * length) as f64,
    }
}

fn coefficient(kind: R2rKind, s: usize, t: usize, n: usize) -> f64 {
    let (sf, tf, nf) = (s as f64, t as f64, n as f64);
    match kind {
        R2rKind::DctI if s == 0 || s == n - 1 => {
            if s == n - 1 && t % 2 == 1 {
                -1.0
            } else {
                1.0
            }
        }
        R2rKind::DctI => 2.0 * (PI * sf * tf / (nf - 1.0)).cos(),
        R2rKind::DctII => 2.0 * (PI * (sf + 0.5) * tf / nf).cos(),
        R2rKind::DctIII if s == 0 => 1.0,
        R2rKind::DctIII => 2.0 * (PI * sf * (tf + 0.5) / nf).cos(),
        R2rKind::DctIV => 2.0 * (PI * (sf + 0.5) * (tf + 0.5) / nf).cos(),
        R2rKind::DstI => 2.0 * (PI * (sf + 1.0) * (tf + 1.0) / (nf + 1.0)).sin(),
        R2rKind::DstII => 2.0 * (PI * (sf + 0.5) * (tf + 1.0) / nf).sin(),
        R2rKind::DstIII if s == n - 1 => {
            if t.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        }
        R2rKind::DstIII => 2.0 * (PI * (sf + 1.0) * (tf + 0.5) / nf).sin(),
        R2rKind::DstIV => 2.0 * (PI * (sf + 0.5) * (tf + 0.5) / nf).sin(),
    }
}

pub(crate) fn product(values: &[usize]) -> usize {
    values.iter().copied().product()
}

pub(crate) fn unravel(mut linear: usize, shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .map(|&ext| {
            let v = linear % ext;
            linear /= ext;
            v
        })
        .collect()
}

pub(crate) fn row_offset(shape: &[usize], indices: &[usize]) -> usize {
    shape
        .iter()
        .zip(indices)
        .fold((0, 1), |(off, st), (&ext, &idx)| (off + st * idx, st * ext))
        .0
}

pub(crate) fn r2r_factor<const N: usize>(shape: [usize; N], kinds: [Option<R2rKind>; N]) -> f64 {
    kinds
        .iter()
        .enumerate()
        .filter_map(|(a, k)| k.map(|k| logical_scale(k, shape[a])))
        .product()
}

pub(crate) fn dht_factor<const N: usize>(shape: [usize; N], selected: [bool; N]) -> f64 {
    (0..N)
        .filter(|&a| selected[a])
        .map(|a| shape[a])
        .product::<usize>() as f64
}

fn separable_oracle<const N: usize>(
    input: &[Complex<f64>],
    shape: [usize; N],
    extra: &[usize],
    selected: [bool; N],
    factor: f64,
    axis_coeff: impl Fn(usize, usize, usize) -> f64,
) -> Vec<Complex<f64>> {
    let spatial_count = product(&shape);
    let mut full = shape.to_vec();
    full.extend(extra);
    let mut result = vec![Complex::new(0.0, 0.0); product(&full)];
    for (dst_lin, out) in result.iter_mut().enumerate() {
        let dst = unravel(dst_lin, &full);
        let mut sum = Complex::new(0.0, 0.0);
        for src_lin in 0..spatial_count {
            let src = unravel(src_lin, &shape);
            let mut w = 1.0;
            for a in 0..N {
                if selected[a] {
                    w *= axis_coeff(a, src[a], dst[a]);
                } else if src[a] != dst[a] {
                    w = 0.0;
                    break;
                }
            }
            if w != 0.0 {
                let mut idx = src;
                idx.extend(&dst[N..]);
                let v = input[row_offset(&full, &idx)];
                sum.re += v.re * w;
                sum.im += v.im * w;
            }
        }
        *out = Complex::new(sum.re / factor, sum.im / factor);
    }
    result
}

pub(crate) fn tensor_oracle<const N: usize>(
    input: &[Complex<f64>],
    shape: [usize; N],
    extra: &[usize],
    kinds: [Option<R2rKind>; N],
    reverse: bool,
    normalize: bool,
) -> Vec<Complex<f64>> {
    let factor = if normalize {
        r2r_factor(shape, kinds)
    } else {
        1.0
    };
    separable_oracle(
        input,
        shape,
        extra,
        kinds.map(|k| k.is_some()),
        factor,
        |a, s, t| {
            let k = kinds[a].unwrap();
            coefficient(if reverse { paired_kind(k) } else { k }, s, t, shape[a])
        },
    )
}

pub(crate) fn dht_oracle<const N: usize>(
    input: &[Complex<f64>],
    shape: [usize; N],
    extra: &[usize],
    selected: [bool; N],
    normalize: bool,
) -> Vec<Complex<f64>> {
    let scale = if normalize {
        dht_factor(shape, selected)
    } else {
        1.0
    };
    separable_oracle(input, shape, extra, selected, scale, |a, s, t| {
        let angle = TAU * s as f64 * t as f64 / shape[a] as f64;
        angle.cos() + angle.sin()
    })
}
