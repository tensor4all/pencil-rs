use std::sync::Arc;

use mpi::datatype::Equivalence;
use pencil_array::{Pencil, PencilArray};
use pencil_fft::{CpuEngine, MpiFftPlan, MpiFftRunOptions, R2rScalar};

use crate::counting_alloc::measure;

pub(crate) fn measure_forwards<T, const RUNS: usize, const N: usize, const M: usize>(
    plan: &MpiFftPlan<T, T, N, M>,
    engine: &mut CpuEngine,
) -> [usize; RUNS]
where
    T: R2rScalar + Equivalence + Default,
{
    let (extra, zero, run) = (
        plan.extra_shape().clone(),
        T::default(),
        MpiFftRunOptions::default(),
    );
    let arr = |p: &Arc<Pencil<N, M>>, msg| {
        PencilArray::from_elem(Arc::clone(p), extra.clone(), zero).expect(msg)
    };
    let (src, mut dst) = (
        arr(plan.input_pencil(), "source"),
        arr(plan.output_pencil(), "destination"),
    );
    let mut ws = plan.allocate_workspace().expect("workspace");
    std::array::from_fn(|_| {
        measure(|| {
            plan.forward_into(&src, &mut dst, &mut ws, &run, engine)
                .expect("forward");
        })
    })
}

pub(crate) fn measure_real_same_rounds<T, const N: usize, const M: usize>(
    plan: &MpiFftPlan<T, T, N, M>,
    engine: &mut CpuEngine,
    inverse_first: bool,
    separate_in_place_ws: bool,
    sample: impl Fn(usize) -> T,
) -> [[usize; 4]; 2]
where
    T: R2rScalar + Equivalence + Default,
{
    let (extra, run) = (plan.extra_shape().clone(), MpiFftRunOptions::default());
    let arr = |p: &Arc<Pencil<N, M>>, val, msg| {
        PencilArray::from_elem(Arc::clone(p), extra.clone(), val).expect(msg)
    };
    let mut src = arr(plan.input_pencil(), T::default(), "source");
    for (i, v) in src.as_mut_slice().iter_mut().enumerate() {
        *v = sample(i);
    }
    let mut dst = arr(plan.output_pencil(), sample(0), "destination");
    let mut back = arr(plan.input_pencil(), T::default(), "scratch");
    let mut ws = plan.allocate_workspace().expect("workspace");
    let mut ip_only =
        separate_in_place_ws.then(|| plan.allocate_in_place_workspace().expect("in-place ws"));
    let mut carrier = plan.allocate_in_place().expect("carrier");
    carrier
        .view_mut()
        .expect("view")
        .as_mut_slice()
        .copy_from_slice(src.as_slice());
    std::array::from_fn(|_| {
        let first = measure(|| {
            if inverse_first {
                plan.inverse_into(&dst, &mut back, &mut ws, &run, engine)
                    .unwrap();
            } else {
                plan.forward_into(&src, &mut dst, &mut ws, &run, engine)
                    .unwrap();
            }
        });
        let second = measure(|| {
            if inverse_first {
                plan.forward_into(&back, &mut dst, &mut ws, &run, engine)
                    .unwrap();
            } else {
                plan.inverse_into(&dst, &mut back, &mut ws, &run, engine)
                    .unwrap();
            }
        });
        let ip_ws = ip_only.as_mut().unwrap_or(&mut ws);
        [
            first,
            second,
            measure(|| {
                plan.forward_in_place(&mut carrier, ip_ws, &run, engine)
                    .unwrap();
            }),
            measure(|| {
                plan.inverse_in_place(&mut carrier, ip_ws, &run, engine)
                    .unwrap();
            }),
        ]
    })
}
