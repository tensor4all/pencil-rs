//! Independent directional MPI regression for the unified distributed plans
//! (one MPI initialization).
//!
//! Every expectation is a direct separable sum over the global grid: no FFT
//! backend and no second plan is used as an oracle.
#[cfg(feature = "distributed")]
mod checks {
    use mpi::datatype::Equivalence;
    use mpi::topology::Communicator;
    use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    use pencil_fft::{
        Complex, CpuEngine, DistributedLayout, FftNorm, FftReal, FftnOptions, MpiFftInPlaceArray,
        MpiFftPlan, MpiFftRunOptions, TransposeMethod,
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
        let bound = tol * (1. + b.norm());
        assert!(
            (R::value(a.re) - b.re).abs() < bound && (R::value(a.im) - b.im).abs() < bound,
            "{case}: {a:?} != {b:?}"
        );
    }
    fn coord(s: [usize; 3], i: usize) -> [usize; 3] {
        [i / (s[1] * s[2]), i / s[2] % s[1], i % s[2]]
    }
    fn index(s: [usize; 3], q: [usize; 3]) -> usize {
        (q[0] * s[1] + q[1]) * s[2] + q[2]
    }
    fn values(s: [usize; 3], e: usize, real: bool) -> Vec<C> {
        (0..s.iter().product())
            .map(|i| {
                let t = (i + 13 * e) as f64;
                C::new(
                    (t * 0.71).sin() + t * 0.013,
                    if real { 0. } else { (t * 0.37).cos() - 0.2 },
                )
            })
            .collect()
    }
    fn scale_of(norm: FftNorm, s: [usize; 3], selected: [bool; 3]) -> f64 {
        let len = (0..3)
            .filter(|&a| selected[a])
            .map(|a| s[a] as f64)
            .product::<f64>()
            .max(1.0);
        match norm {
            FftNorm::Backward => 1.0,
            FftNorm::Forward => len,
            FftNorm::Ortho => len.sqrt(),
        }
    }
    fn direct(mut v: Vec<C>, s: [usize; 3], selected: [bool; 3]) -> Vec<C> {
        for (a, &sel) in selected.iter().enumerate() {
            if !sel {
                continue;
            }
            let mut out = v.clone();
            for (i, slot) in out.iter_mut().enumerate() {
                let mut q = coord(s, i);
                let (k, n) = (q[a] as f64, s[a] as f64);
                *slot = (0..s[a])
                    .map(|j| {
                        q[a] = j;
                        v[index(s, q)]
                            * C::from_polar(1., -std::f64::consts::TAU * j as f64 * k / n)
                    })
                    .sum();
            }
            v = out;
        }
        v
    }
    fn arr_zero<T: Clone>(pencil: &Arc<Pencil<3, 1>>, zero: T) -> PencilArray<T, 3, 1> {
        PencilArray::from_elem(Arc::clone(pencil), ExtraShape::new([2]).unwrap(), zero).unwrap()
    }
    fn make_complex<R: Real>(
        pencil: &Arc<Pencil<3, 1>>,
        s: [usize; 3],
        want: impl Fn(usize) -> Vec<C>,
    ) -> PencilArray<Complex<R>, 3, 1> {
        let mut array = arr_zero(pencil, Complex::new(R::cast(0.), R::cast(0.)));
        for e in 0..2 {
            for (i, x) in want(e).into_iter().enumerate() {
                if let Some(slot) = array.get_global_mut(&[e], coord(s, i)) {
                    *slot = Complex::new(R::cast(x.re), R::cast(x.im));
                }
            }
        }
        array
    }
    fn check_complex<R: Real>(
        case: &str,
        s: [usize; 3],
        want: impl Fn(usize) -> Vec<C>,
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
    fn check_arr<R: Real>(
        case: &str,
        array: &PencilArray<Complex<R>, 3, 1>,
        s: [usize; 3],
        want: impl Fn(usize) -> Vec<C>,
    ) {
        check_complex(case, s, want, |e, i| array.get_global(&[e], i).copied());
    }
    fn check_carrier<R: Real>(
        case: &str,
        carrier: &MpiFftInPlaceArray<Complex<R>, 3, 1>,
        s: [usize; 3],
        want: impl Fn(usize) -> Vec<C>,
    ) {
        let view = carrier.view().unwrap();
        check_complex(case, s, want, |e, i| view.get_global(&[e], i).copied());
    }
    fn check_real<R: Real>(case: &str, array: &PencilArray<R, 3, 1>, s: [usize; 3], scale: f64) {
        check_complex::<R>(
            case,
            s,
            |e| values(s, e, true).into_iter().map(|x| x * scale).collect(),
            |e, i| {
                array
                    .get_global(&[e], i)
                    .map(|&v| Complex::new(v, R::cast(0.)))
            },
        );
    }
    fn real<R: Real>(top: &Arc<MpiTopology<1>>, layout: DistributedLayout, engine: &mut CpuEngine)
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        let (s, reduced, selected) = ([3, 2, 4], [3, 2, 3], [true; 3]);
        let (extra, run) = (ExtraShape::new([2]).unwrap(), MpiFftRunOptions::default());
        let zero_c = Complex::new(R::cast(0.), R::cast(0.));
        let half_spec = |e: usize, div: f64| -> Vec<C> {
            let full = direct(values(s, e, true), s, selected);
            (0..reduced.iter().product::<usize>())
                .map(|i| full[index(s, coord(reduced, i))] / div)
                .collect()
        };
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let scale = scale_of(norm, s, selected);
            let r2c = MpiFftPlan::<R, Complex<R>, 3, 1>::rfftn(
                Pencil::new_default(Arc::clone(top), s).unwrap(),
                extra.clone(),
                &FftnOptions::default().norm(norm),
                layout,
                Ok(engine),
            )
            .unwrap();
            let mut input = arr_zero(r2c.input_pencil(), R::cast(0.));
            for e in 0..2 {
                for (i, x) in values(s, e, true).into_iter().enumerate() {
                    if let Some(slot) = input.get_global_mut(&[e], coord(s, i)) {
                        *slot = R::cast(x.re);
                    }
                }
            }
            let mut spectrum = arr_zero(r2c.output_pencil(), zero_c);
            let mut restored = arr_zero(r2c.input_pencil(), R::cast(0.));
            let mut ws = r2c.allocate_workspace().unwrap();
            r2c.forward_into(&input, &mut spectrum, &mut ws, &run, engine)
                .unwrap();
            check_arr(&format!("r2c forward {norm:?}"), &spectrum, reduced, |e| {
                half_spec(e, scale)
            });
            r2c.inverse_into(&spectrum, &mut restored, &mut ws, &run, engine)
                .unwrap();
            check_real(&format!("r2c inverse {norm:?}"), &restored, s, 1.0);

            let c2r = MpiFftPlan::<Complex<R>, R, 3, 1>::irfftn(
                Pencil::new_default(Arc::clone(top), reduced).unwrap(),
                extra.clone(),
                &FftnOptions::default().shape(Some(s.to_vec())).norm(norm),
                layout,
                Ok(engine),
            )
            .unwrap();
            let half = make_complex(c2r.input_pencil(), reduced, |e| half_spec(e, 1.0));
            let mut output = arr_zero(c2r.output_pencil(), R::cast(0.));
            let mut ws = c2r.allocate_workspace().unwrap();
            c2r.forward_into(&half, &mut output, &mut ws, &run, engine)
                .unwrap();
            check_real(&format!("c2r forward {norm:?}"), &output, s, scale);
        }
    }
    fn complex<R: Real>(
        top: &Arc<MpiTopology<1>>,
        layout: DistributedLayout,
        engine: &mut CpuEngine,
    ) where
        Complex<R>: Equivalence + TensorScalar,
    {
        let (s, extra, run) = (
            [2, 3, 4],
            ExtraShape::new([2]).unwrap(),
            MpiFftRunOptions::default(),
        );
        let zero_c = Complex::new(R::cast(0.), R::cast(0.));
        for (axes, selected) in [
            (vec![], [true; 3]),
            (vec![2, 0], [true, false, true]),
            (vec![1], [false, true, false]),
        ] {
            for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
                let scale = scale_of(norm, s, selected);
                let tag = format!("{norm:?} axes={axes:?}");
                let plan = MpiFftPlan::<Complex<R>, Complex<R>, 3, 1>::fftn(
                    Pencil::new_default(Arc::clone(top), s).unwrap(),
                    extra.clone(),
                    &FftnOptions::default().axes(axes.clone()).norm(norm),
                    layout,
                    Ok(engine),
                )
                .unwrap();
                let raw = |e| values(s, e, false);
                let fwd = |e| {
                    direct(raw(e), s, selected)
                        .into_iter()
                        .map(|x| x / scale)
                        .collect()
                };
                let input = make_complex(plan.input_pencil(), s, raw);
                let before = input.as_slice().to_vec();
                let mut output = arr_zero(plan.output_pencil(), zero_c);
                let mut restored = arr_zero(plan.input_pencil(), zero_c);
                let mut ws = plan.allocate_workspace().unwrap();
                plan.forward_into(&input, &mut output, &mut ws, &run, engine)
                    .unwrap();
                assert_eq!(input.as_slice(), before);
                check_arr(&format!("c2c forward {tag}"), &output, s, fwd);
                plan.inverse_into(&output, &mut restored, &mut ws, &run, engine)
                    .unwrap();
                check_arr(&format!("c2c round trip {tag}"), &restored, s, raw);
                restored.as_mut_slice().fill(zero_c);
                let exact = make_complex(plan.output_pencil(), s, |e| direct(raw(e), s, selected));
                plan.inverse_into(&exact, &mut restored, &mut ws, &run, engine)
                    .unwrap();
                check_arr(&format!("c2c inverse {tag}"), &restored, s, |e| {
                    raw(e).into_iter().map(|x| x * scale).collect()
                });
                let mut carrier = plan.allocate_in_place().unwrap();
                let mut in_place = plan.allocate_in_place_workspace().unwrap();
                carrier
                    .view_mut()
                    .unwrap()
                    .as_mut_slice()
                    .copy_from_slice(&before);
                plan.forward_in_place(&mut carrier, &mut in_place, &run, engine)
                    .unwrap();
                check_carrier(&format!("c2c in place forward {tag}"), &carrier, s, fwd);
                plan.inverse_in_place(&mut carrier, &mut in_place, &run, engine)
                    .unwrap();
                check_carrier(&format!("c2c in place round trip {tag}"), &carrier, s, raw);
            }
        }
    }
    pub fn main() {
        let u = mpi::initialize().unwrap();
        let world = u.world();
        let n = world.size() as usize;
        let top = MpiTopology::new(&world, [n]).unwrap();
        let mut engine = CpuEngine::serial();
        for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
            for permute_dims in [false, true] {
                let layout = DistributedLayout {
                    transpose_method,
                    permute_dims,
                };
                complex::<f32>(&top, layout, &mut engine);
                complex::<f64>(&top, layout, &mut engine);
                real::<f32>(&top, layout, &mut engine);
                real::<f64>(&top, layout, &mut engine);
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
