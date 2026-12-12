//! Independent directional MPI regression for the unified distributed plans
//! (one MPI initialization).
//!
//! Every expectation is a direct separable sum over the global grid: no FFT
//! backend and no second plan is used as an oracle. The forward direction is
//! the negative-sign transform and the inverse direction is the positive-sign
//! one, with the normalization chosen at construction, so a plan carries no
//! per-axis or mixed sign at all.
#[cfg(feature = "distributed")]
mod checks {
    use mpi::datatype::Equivalence;
    use mpi::topology::Communicator;
    use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    use pencil_fft::{
        Complex, DistributedLayout, FftNorm, FftReal, FftnOptions, MpiFftPlan, MpiFftRunOptions,
        TransposeMethod,
    };
    use std::sync::Arc;
    use tenferro_tensor::TensorScalar;
    type C = Complex<f64>;
    trait Real: FftReal + Equivalence + TensorScalar {
        fn cast(x: f64) -> Self;
        fn value(x: Self) -> f64;
    }
    impl Real for f32 {
        fn cast(x: f64) -> Self {
            x as Self
        }
        fn value(x: Self) -> f64 {
            x as f64
        }
    }
    impl Real for f64 {
        fn cast(x: f64) -> Self {
            x
        }
        fn value(x: Self) -> f64 {
            x
        }
    }
    fn near<R: Real>(case: &str, a: Complex<R>, b: C) {
        let tol = if std::mem::size_of::<R>() == 4 {
            2e-4
        } else {
            2e-11
        };
        assert!(
            (R::value(a.re) - b.re).abs() < tol * (1. + b.norm())
                && (R::value(a.im) - b.im).abs() < tol * (1. + b.norm()),
            "{case}: {a:?} != {b:?}"
        );
    }
    fn convert<R: Real>(a: C) -> Complex<R> {
        Complex::new(R::cast(a.re), R::cast(a.im))
    }
    fn coord(s: [usize; 3], i: usize) -> [usize; 3] {
        [i / (s[1] * s[2]), i / s[2] % s[1], i % s[2]]
    }
    fn index(s: [usize; 3], q: [usize; 3]) -> usize {
        (q[0] * s[1] + q[1]) * s[2] + q[2]
    }
    fn values(s: [usize; 3], e: usize, inverse: bool, real: bool) -> Vec<C> {
        (0..s.iter().product())
            .map(|i| {
                let t = (i + 13 * e + usize::from(inverse) * 31) as f64;
                C::new(
                    (t * 0.71).sin() + t * 0.013,
                    if real { 0. } else { (t * 0.37).cos() - 0.2 },
                )
            })
            .collect()
    }
    /// The product of the transformed extents.
    fn lengths(s: [usize; 3], selected: [bool; 3]) -> f64 {
        (0..3)
            .filter(|&a| selected[a])
            .map(|a| s[a] as f64)
            .product::<f64>()
            .max(1.0)
    }
    /// The forward normalization divisor and the factor that scales the input
    /// field in the inverse direction.
    fn scales(norm: FftNorm, lengths: f64) -> (f64, f64) {
        match norm {
            FftNorm::Backward => (1.0, 1.0),
            FftNorm::Forward => (lengths, lengths),
            FftNorm::Ortho => (lengths.sqrt(), lengths.sqrt()),
        }
    }
    /// Direct separable sums; no FFT backend or distributed result is an oracle.
    fn direct(mut v: Vec<C>, s: [usize; 3], selected: [bool; 3], inverse: bool) -> Vec<C> {
        for a in 0..3 {
            if !selected[a] {
                continue;
            }
            let mut out = v.clone();
            for (i, slot) in out.iter_mut().enumerate() {
                let mut q = coord(s, i);
                let k = q[a];
                let n = s[a] as f64;
                *slot = C::new(0., 0.);
                for j in 0..s[a] {
                    q[a] = j;
                    let theta = std::f64::consts::TAU * j as f64 * k as f64 / n;
                    let sign = if inverse { 1. } else { -1. };
                    *slot += v[index(s, q)] * C::from_polar(1., sign * theta);
                }
            }
            v = out;
        }
        v
    }
    fn fill_complex<R: Real, const M: usize>(
        array: &mut PencilArray<Complex<R>, 3, M>,
        s: [usize; 3],
        want: &dyn Fn(usize) -> Vec<C>,
    ) where
        Complex<R>: Equivalence + TensorScalar,
    {
        for e in 0..2 {
            for (i, x) in want(e).into_iter().enumerate() {
                if let Some(slot) = array.get_global_mut(&[e], coord(s, i)) {
                    *slot = convert(x);
                }
            }
        }
    }
    /// Closes over the reader of one array's logical global indices.
    fn check_complex<R: Real>(
        case: &str,
        s: [usize; 3],
        want: &dyn Fn(usize) -> Vec<C>,
        mut get: impl FnMut(usize, [usize; 3]) -> Option<Complex<R>>,
    ) {
        for e in 0..2 {
            for (i, x) in want(e).into_iter().enumerate() {
                if let Some(slot) = get(e, coord(s, i)) {
                    near(case, slot, x);
                }
            }
        }
    }
    fn real<R: Real>(top: &Arc<MpiTopology<1>>, layout: DistributedLayout)
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        // The real axis is the last spatial axis, so its half spectrum is the
        // last axis of the reduced shape.
        let s = [3, 2, 4];
        let reduced = [s[0], s[1], s[2] / 2 + 1];
        let selected = [true; 3];
        let extra = ExtraShape::new([2]).unwrap();
        let run = MpiFftRunOptions::default();
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let (forward_divisor, inverse_scale) = scales(norm, lengths(s, selected));
            let r2c = MpiFftPlan::<R, Complex<R>, 3, 1>::rfftn(
                Pencil::new_default(Arc::clone(top), s).unwrap(),
                extra.clone(),
                &FftnOptions::default().norm(norm),
                layout,
            )
            .unwrap();
            let mut input =
                PencilArray::from_elem(r2c.input_pencil().clone(), extra.clone(), R::cast(0.))
                    .unwrap();
            for e in 0..2 {
                for (i, x) in values(s, e, false, true).into_iter().enumerate() {
                    if let Some(slot) = input.get_global_mut(&[e], coord(s, i)) {
                        *slot = R::cast(x.re);
                    }
                }
            }
            let mut spectrum = PencilArray::from_elem(
                r2c.output_pencil().clone(),
                extra.clone(),
                Complex::new(R::cast(0.), R::cast(0.)),
            )
            .unwrap();
            let mut ws = r2c.allocate_workspace().unwrap();
            r2c.forward_into(&input, &mut spectrum, &mut ws, &run)
                .unwrap();
            check_complex::<R>(
                &format!("r2c forward {norm:?}"),
                reduced,
                &|e| {
                    let full = direct(values(s, e, false, true), s, selected, false);
                    (0..reduced.iter().product::<usize>())
                        .map(|i| full[index(s, coord(reduced, i))] / forward_divisor)
                        .collect()
                },
                |e, i| spectrum.get_global(&[e], i).copied(),
            );
            // The same plan's inverse carries the positive sign and the norm.
            let mut restored =
                PencilArray::from_elem(r2c.input_pencil().clone(), extra.clone(), R::cast(0.))
                    .unwrap();
            r2c.inverse_into(&spectrum, &mut restored, &mut ws, &run)
                .unwrap();
            for e in 0..2 {
                for (i, x) in values(s, e, false, true).into_iter().enumerate() {
                    if let Some(slot) = restored.get_global(&[e], coord(s, i)) {
                        near(
                            &format!("r2c inverse {norm:?}"),
                            Complex::new(*slot, R::cast(0.)),
                            C::new(x.re, 0.),
                        );
                    }
                }
            }
            // A standalone complex-to-real plan on the exact spectrum.
            let c2r = MpiFftPlan::<Complex<R>, R, 3, 1>::irfftn(
                Pencil::new_default(Arc::clone(top), reduced).unwrap(),
                extra.clone(),
                &FftnOptions::default().shape(Some(s.to_vec())).norm(norm),
                layout,
            )
            .unwrap();
            let mut half = PencilArray::from_elem(
                c2r.input_pencil().clone(),
                extra.clone(),
                Complex::new(R::cast(0.), R::cast(0.)),
            )
            .unwrap();
            // The exact half spectrum of the real signal: a genuine spectrum, so
            // the DC and Nyquist bins satisfy the plan's constraint.
            fill_complex(&mut half, reduced, &|e| {
                let full = direct(values(s, e, false, true), s, selected, false);
                (0..reduced.iter().product::<usize>())
                    .map(|i| full[index(s, coord(reduced, i))])
                    .collect()
            });
            let mut output =
                PencilArray::from_elem(c2r.output_pencil().clone(), extra.clone(), R::cast(0.))
                    .unwrap();
            let mut ws = c2r.allocate_workspace().unwrap();
            c2r.forward_into(&half, &mut output, &mut ws, &run).unwrap();
            for e in 0..2 {
                for (i, x) in values(s, e, false, true).into_iter().enumerate() {
                    if let Some(slot) = output.get_global(&[e], coord(s, i)) {
                        near(
                            &format!("c2r forward {norm:?}"),
                            Complex::new(*slot, R::cast(0.)),
                            C::new(x.re * inverse_scale, 0.),
                        );
                    }
                }
            }
        }
    }
    fn complex<R: Real>(top: &Arc<MpiTopology<1>>, layout: DistributedLayout)
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        let s = [2, 3, 4];
        let extra = ExtraShape::new([2]).unwrap();
        let run = MpiFftRunOptions::default();
        for (axes, selected) in [
            (vec![], [true; 3]),
            (vec![2, 0], [true, false, true]),
            (vec![1], [false, true, false]),
        ] {
            let lengths = lengths(s, selected);
            for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
                let (forward_divisor, inverse_scale) = scales(norm, lengths);
                let options = FftnOptions::default().axes(axes.clone()).norm(norm);
                let plan = MpiFftPlan::<Complex<R>, Complex<R>, 3, 1>::fftn(
                    Pencil::new_default(Arc::clone(top), s).unwrap(),
                    extra.clone(),
                    &options,
                    layout,
                )
                .unwrap();
                let mut input = PencilArray::from_elem(
                    plan.input_pencil().clone(),
                    extra.clone(),
                    Complex::new(R::cast(0.), R::cast(0.)),
                )
                .unwrap();
                fill_complex(&mut input, s, &|e| values(s, e, false, false));
                let before = input.as_slice().to_vec();
                let mut output = PencilArray::from_elem(
                    plan.output_pencil().clone(),
                    extra.clone(),
                    Complex::new(R::cast(0.), R::cast(0.)),
                )
                .unwrap();
                let mut ws = plan.allocate_workspace().unwrap();
                plan.forward_into(&input, &mut output, &mut ws, &run)
                    .unwrap();
                assert_eq!(input.as_slice(), before);
                check_complex::<R>(
                    &format!("c2c forward {norm:?} axes={axes:?}"),
                    s,
                    &|e| {
                        direct(values(s, e, false, false), s, selected, false)
                            .into_iter()
                            .map(|x| x / forward_divisor)
                            .collect()
                    },
                    |e, i| output.get_global(&[e], i).copied(),
                );
                // The same plan's inverse carries the positive sign and the
                // normalization, so a forward/inverse pair is the identity.
                let mut restored = PencilArray::from_elem(
                    plan.input_pencil().clone(),
                    extra.clone(),
                    Complex::new(R::cast(0.), R::cast(0.)),
                )
                .unwrap();
                plan.inverse_into(&output, &mut restored, &mut ws, &run)
                    .unwrap();
                check_complex::<R>(
                    &format!("c2c round trip {norm:?} axes={axes:?}"),
                    s,
                    &|e| values(s, e, false, false),
                    |e, i| restored.get_global(&[e], i).copied(),
                );
                // The inverse of the exact unnormalized spectrum returns the
                // input scaled by the inverse factor of this norm.
                let mut exact = PencilArray::from_elem(
                    plan.output_pencil().clone(),
                    extra.clone(),
                    Complex::new(R::cast(0.), R::cast(0.)),
                )
                .unwrap();
                fill_complex(&mut exact, s, &|e| {
                    direct(values(s, e, false, false), s, selected, false)
                });
                let mut backward = PencilArray::from_elem(
                    plan.input_pencil().clone(),
                    extra.clone(),
                    Complex::new(R::cast(0.), R::cast(0.)),
                )
                .unwrap();
                plan.inverse_into(&exact, &mut backward, &mut ws, &run)
                    .unwrap();
                check_complex::<R>(
                    &format!("c2c inverse {norm:?} axes={axes:?}"),
                    s,
                    &|e| {
                        values(s, e, false, false)
                            .into_iter()
                            .map(|x| x * inverse_scale)
                            .collect()
                    },
                    |e, i| backward.get_global(&[e], i).copied(),
                );
                // In place: the carrier follows the same route and numbers.
                let mut carrier = plan.allocate_in_place().unwrap();
                carrier
                    .view_mut()
                    .unwrap()
                    .as_mut_slice()
                    .copy_from_slice(&before);
                let mut in_place = plan.allocate_in_place_workspace().unwrap();
                plan.forward_in_place(&mut carrier, &mut in_place, &run)
                    .unwrap();
                let view = carrier.view().unwrap();
                check_complex::<R>(
                    &format!("c2c in place forward {norm:?} axes={axes:?}"),
                    s,
                    &|e| {
                        direct(values(s, e, false, false), s, selected, false)
                            .into_iter()
                            .map(|x| x / forward_divisor)
                            .collect()
                    },
                    |e, i| view.get_global(&[e], i).copied(),
                );
                plan.inverse_in_place(&mut carrier, &mut in_place, &run)
                    .unwrap();
                let view = carrier.view().unwrap();
                check_complex::<R>(
                    &format!("c2c in place round trip {norm:?} axes={axes:?}"),
                    s,
                    &|e| values(s, e, false, false),
                    |e, i| view.get_global(&[e], i).copied(),
                );
            }
        }
    }
    pub fn main() {
        let u = mpi::initialize().unwrap();
        let world = u.world();
        let n = world.size() as usize;
        let top = MpiTopology::new(&world, [n]).unwrap();
        for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
            for permute_dims in [false, true] {
                let layout = DistributedLayout {
                    transpose_method: method,
                    permute_dims,
                };
                complex::<f32>(&top, layout);
                complex::<f64>(&top, layout);
                real::<f32>(&top, layout);
                real::<f64>(&top, layout);
            }
        }
        if world.rank() == 0 {
            println!("mpi_directions: PASSED ({n} ranks)");
        }
    }
}
#[cfg(feature = "distributed")]
fn main() {
    checks::main();
}
#[cfg(not(feature = "distributed"))]
fn main() {
    eprintln!("requires --features system");
}
