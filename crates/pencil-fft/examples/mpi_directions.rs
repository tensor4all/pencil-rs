//! Independent directional MPI regression for unified distributed plans (one MPI
//! init; direct separable global-grid oracle, no FFT backend or second plan).
#[cfg(feature = "distributed")]
mod checks {
    use mpi::datatype::Equivalence;
    use mpi::topology::Communicator;
    use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray, PencilArrayView};
    use pencil_fft::{
        Complex, DistributedLayout, FftNorm, FftReal, FftnOptions, MpiFftPlan, MpiFftRunOptions,
        TransposeMethod,
    };
    use std::sync::Arc;
    use tenferro_tensor::TensorScalar;
    type C = Complex<f64>;
    const NORMS: [FftNorm; 3] = [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho];
    trait Real: FftReal + Equivalence + TensorScalar {
        fn cast(x: f64) -> Self;
        fn value(x: Self) -> f64;
        fn zero_c() -> Complex<Self> {
            Complex::new(Self::cast(0.), Self::cast(0.))
        }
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
    fn extra() -> ExtraShape {
        ExtraShape::new([2]).unwrap()
    }
    fn arr_zero<T: Clone>(p: &Arc<Pencil<3, 1>>, z: T) -> PencilArray<T, 3, 1> {
        PencilArray::from_elem(Arc::clone(p), extra(), z).unwrap()
    }
    fn make_arr<T: Clone>(
        p: &Arc<Pencil<3, 1>>,
        z: T,
        s: [usize; 3],
        f: impl Fn(usize, usize) -> T,
    ) -> PencilArray<T, 3, 1> {
        let mut a = arr_zero(p, z);
        for e in 0..2 {
            for i in 0..s.iter().product() {
                if let Some(slot) = a.get_global_mut(&[e], coord(s, i)) {
                    *slot = f(e, i);
                }
            }
        }
        a
    }
    fn make_complex<R: Real>(
        p: &Arc<Pencil<3, 1>>,
        s: [usize; 3],
        want: impl Fn(usize) -> Vec<C>,
    ) -> PencilArray<Complex<R>, 3, 1> {
        let w = [want(0), want(1)];
        make_arr(p, R::zero_c(), s, |e, i| {
            Complex::new(R::cast(w[e][i].re), R::cast(w[e][i].im))
        })
    }
    fn check_view<R: Real>(
        case: &str,
        v: PencilArrayView<'_, Complex<R>, 3, 1>,
        s: [usize; 3],
        want: impl Fn(usize) -> Vec<C>,
    ) {
        for e in 0..2 {
            for (i, x) in want(e).into_iter().enumerate() {
                if let Some(&slot) = v.get_global(&[e], coord(s, i)) {
                    near(case, slot, x);
                }
            }
        }
    }
    fn check_real<R: Real>(case: &str, a: &PencilArray<R, 3, 1>, s: [usize; 3], scale: f64) {
        for e in 0..2 {
            for (i, x) in values(s, e, true).into_iter().enumerate() {
                if let Some(&v) = a.get_global(&[e], coord(s, i)) {
                    near(case, Complex::new(v, R::cast(0.)), x * scale);
                }
            }
        }
    }
    fn real<R: Real>(top: &Arc<MpiTopology<1>>, layout: DistributedLayout)
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        let (s, red, sel, run) = ([3, 2, 4], [3, 2, 3], [true; 3], MpiFftRunOptions::default());
        let half_spec = |e: usize, div: f64| -> Vec<C> {
            let full = direct(values(s, e, true), s, sel);
            (0..red.iter().product())
                .map(|i| full[index(s, coord(red, i))] / div)
                .collect()
        };
        let p_in = Pencil::new_default(Arc::clone(top), s).unwrap();
        let p_red = Pencil::new_default(Arc::clone(top), red).unwrap();
        let raw = [values(s, 0, true), values(s, 1, true)];
        let input = make_arr(&p_in, R::cast(0.), s, |e, i| R::cast(raw[e][i].re));
        let half = make_complex(&p_red, red, |e| half_spec(e, 1.0));
        for norm in NORMS {
            let (scale, opt) = (scale_of(norm, s, sel), FftnOptions::default().norm(norm));
            let r2c = MpiFftPlan::<R, Complex<R>, 3, 1>::rfftn(p_in.clone(), extra(), &opt, layout)
                .unwrap();
            let mut spec = arr_zero(r2c.output_pencil(), R::zero_c());
            let mut out = arr_zero(r2c.input_pencil(), R::cast(0.));
            let mut ws = r2c.allocate_workspace().unwrap();
            r2c.forward_into(&input, &mut spec, &mut ws, &run).unwrap();
            check_view(&format!("r2c forward {norm:?}"), spec.view(), red, |e| {
                half_spec(e, scale)
            });
            r2c.inverse_into(&spec, &mut out, &mut ws, &run).unwrap();
            check_real(&format!("r2c inverse {norm:?}"), &out, s, 1.0);
            let opt = opt.shape(Some(s.to_vec()));
            let c2r =
                MpiFftPlan::<Complex<R>, R, 3, 1>::irfftn(p_red.clone(), extra(), &opt, layout)
                    .unwrap();
            let mut out = arr_zero(c2r.output_pencil(), R::cast(0.));
            let mut ws = c2r.allocate_workspace().unwrap();
            c2r.forward_into(&half, &mut out, &mut ws, &run).unwrap();
            check_real(&format!("c2r forward {norm:?}"), &out, s, scale);
        }
    }
    fn run_c2c<R: Real>(
        p_in: &Arc<Pencil<3, 1>>,
        input: &PencilArray<Complex<R>, 3, 1>,
        before: &[Complex<R>],
        axes: Vec<isize>,
        sel: [bool; 3],
        norm: FftNorm,
        layout: DistributedLayout,
    ) where
        Complex<R>: Equivalence + TensorScalar,
    {
        let (s, run) = ([2, 3, 4], MpiFftRunOptions::default());
        let (scale, tag) = (scale_of(norm, s, sel), format!("{norm:?} axes={axes:?}"));
        let opt = FftnOptions::default().axes(axes).norm(norm);
        let plan =
            MpiFftPlan::<Complex<R>, Complex<R>, 3, 1>::fftn(p_in.clone(), extra(), &opt, layout)
                .unwrap();
        let raw = |e| values(s, e, false);
        let fwd = |e| {
            direct(raw(e), s, sel)
                .into_iter()
                .map(|x| x / scale)
                .collect()
        };
        let mut out = arr_zero(plan.output_pencil(), R::zero_c());
        let mut rest = arr_zero(plan.input_pencil(), R::zero_c());
        let mut ws = plan.allocate_workspace().unwrap();
        plan.forward_into(input, &mut out, &mut ws, &run).unwrap();
        assert_eq!(input.as_slice(), before);
        check_view(&format!("c2c forward {tag}"), out.view(), s, fwd);
        plan.inverse_into(&out, &mut rest, &mut ws, &run).unwrap();
        check_view(&format!("c2c round trip {tag}"), rest.view(), s, raw);
        rest.as_mut_slice().fill(R::zero_c());
        let exact = make_complex(plan.output_pencil(), s, |e| direct(raw(e), s, sel));
        plan.inverse_into(&exact, &mut rest, &mut ws, &run).unwrap();
        check_view(&format!("c2c inverse {tag}"), rest.view(), s, |e| {
            raw(e).into_iter().map(|x| x * scale).collect()
        });
        let mut car = plan.allocate_in_place().unwrap();
        let mut ip = plan.allocate_in_place_workspace().unwrap();
        car.view_mut()
            .unwrap()
            .as_mut_slice()
            .copy_from_slice(before);
        plan.forward_in_place(&mut car, &mut ip, &run).unwrap();
        check_view(
            &format!("c2c in place forward {tag}"),
            car.view().unwrap(),
            s,
            fwd,
        );
        plan.inverse_in_place(&mut car, &mut ip, &run).unwrap();
        check_view(
            &format!("c2c in place round trip {tag}"),
            car.view().unwrap(),
            s,
            raw,
        );
    }
    fn complex<R: Real>(top: &Arc<MpiTopology<1>>, layout: DistributedLayout)
    where
        Complex<R>: Equivalence + TensorScalar,
    {
        let p_in = Pencil::new_default(Arc::clone(top), [2, 3, 4]).unwrap();
        let input = make_complex(&p_in, [2, 3, 4], |e| values([2, 3, 4], e, false));
        let before = input.as_slice().to_vec();
        for (axes, sel) in [
            (vec![], [true; 3]),
            (vec![2, 0], [true, false, true]),
            (vec![1], [false, true, false]),
        ] {
            for norm in NORMS {
                run_c2c(&p_in, &input, &before, axes.clone(), sel, norm, layout);
            }
        }
    }
    pub fn main() {
        let u = mpi::initialize().unwrap();
        let world = u.world();
        let n = world.size() as usize;
        let top = MpiTopology::new(&world, [n]).unwrap();
        for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
            for permute_dims in [false, true] {
                let layout = DistributedLayout {
                    transpose_method,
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
