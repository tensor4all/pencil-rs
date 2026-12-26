#![cfg(feature = "distributed")]

use std::sync::Arc;

use mpi::{Threading, topology::Communicator};
use pencil_array::{
    AllToAllvTransposePlan, AxisPermutation, ExtraShape, LocalTransposePlan, ManyPencilArray,
    MpiTopology, Pencil, PencilArray, PointToPointTransposePlan, TransposeWorkspace,
};
use pencil_fft::{
    CollectionError, Complex, CpuEngine, DhtnOptions, DistributedLayout, FftError, FftnOptions,
    MpiFftError, MpiFftPlan, MpiFftRunOptions, R2rnOptions, TransposeMethod,
};
use tenferro_cpu::Pool;
use tenferro_fft::R2rKind;

type C = Complex<f64>;
type Plan = MpiFftPlan<C, C, 2, 1>;
const SHAPE: [usize; 2] = [256, 512];

fn filled<T: Clone>(pencil: &Arc<Pencil<2, 1>>, value: T) -> PencilArray<T, 2, 1> {
    PencilArray::from_elem(Arc::clone(pencil), ExtraShape::scalar(), value).unwrap()
}

fn assert_engine_error(rank: i32, error: MpiFftError) {
    if rank == 0 {
        assert!(matches!(error, MpiFftError::BrokenEngine), "{error:?}");
    } else {
        assert!(
            matches!(
                error,
                MpiFftError::Fft(FftError::CollectivePreconditionFailed)
            ),
            "{error:?}"
        );
    }
}

fn assert_collection_error(rank: i32, error: CollectionError<MpiFftError>) {
    let CollectionError::Member { index: 0, error } = error else {
        panic!("expected engine rejection at member zero, got {error:?}");
    };
    assert_engine_error(rank, error);
}

fn complex_cases(
    rank: i32,
    input: Arc<Pencil<2, 1>>,
    engine: &mut CpuEngine,
    other: &mut CpuEngine,
) {
    let layout = DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims: true,
    };
    let build = |e: &mut CpuEngine| {
        Plan::fftn(
            Arc::clone(&input),
            ExtraShape::scalar(),
            &FftnOptions::default(),
            layout,
            Ok(e),
        )
    };
    let mut bad = CpuEngine::serial();
    if rank == 0 {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = bad.with_exec(|_| panic!("break test engine"));
        }));
        assert!(panic.is_err() && bad.is_broken());
    }
    assert_engine_error(rank, build(&mut bad).err().expect("broken engine accepted"));
    let plan = build(engine).unwrap();
    let mut ws = plan.allocate_workspace().unwrap();
    let mut run = MpiFftRunOptions::default();
    run.overlap = true;
    let value = C::new(1.0 + f64::from(rank), -0.25);
    let sentinel = C::new(13.0, 7.0);
    let src = [filled(&input, value), filled(&input, -value)];
    let mut dst = [
        filled(plan.output_pencil(), sentinel),
        filled(plan.output_pencil(), sentinel),
    ];
    assert_engine_error(
        rank,
        plan.forward_into(&src[0], &mut dst[0], &mut ws, &run, &mut bad)
            .unwrap_err(),
    );
    for n in [0, 2] {
        assert_collection_error(
            rank,
            plan.forward_many_into(&src[..n], &mut dst[..n], &mut ws, &run, &mut bad)
                .unwrap_err(),
        );
    }
    assert!(matches!(
        plan.forward_many_into(&[], &mut [], &mut ws, &run, engine),
        Err(CollectionError::Empty)
    ));
    for i in 0..2 {
        assert!(src[i].as_slice().iter().all(|&v| v == [value, -value][i]));
        assert!(dst[i].as_slice().iter().all(|&v| v == sentinel));
    }
    plan.forward_many_into(&src, &mut dst, &mut ws, &run, engine)
        .unwrap();
    let mut back = [filled(&input, sentinel), filled(&input, sentinel)];
    plan.inverse_many_into(&dst, &mut back, &mut ws, &run, other)
        .unwrap();
    for i in 0..2 {
        for (x, y) in src[i].as_slice().iter().zip(back[i].as_slice()) {
            assert!((*x - *y).norm() < 1e-11);
        }
    }

    let run = MpiFftRunOptions::default();
    let mut carriers = [
        plan.allocate_in_place().unwrap(),
        plan.allocate_in_place().unwrap(),
    ];
    for carrier in &mut carriers {
        carrier.view_mut().unwrap().as_mut_slice().fill(value);
    }
    assert_engine_error(
        rank,
        plan.forward_in_place(&mut carriers[0], &mut ws, &run, &mut bad)
            .unwrap_err(),
    );
    for n in [0, 2] {
        assert_collection_error(
            rank,
            plan.forward_many_in_place(&mut carriers[..n], &mut ws, &run, &mut bad)
                .unwrap_err(),
        );
    }
    for carrier in &carriers {
        assert!(
            carrier
                .view()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&x| x == value)
        );
    }
    plan.forward_many_in_place(&mut carriers, &mut ws, &run, engine)
        .unwrap();
    plan.inverse_many_in_place(&mut carriers, &mut ws, &run, other)
        .unwrap();
    for carrier in &carriers {
        assert!(
            carrier
                .view()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&x| (x - value).norm() < 1e-11)
        );
    }
}

fn real_cases(input: Arc<Pencil<2, 1>>, engine: &mut CpuEngine, other: &mut CpuEngine) {
    let layout = DistributedLayout::default();
    let run = MpiFftRunOptions::default();
    let mut src = filled(&input, 0.0);
    for (i, x) in src.as_mut_slice().iter_mut().enumerate() {
        *x = (i as f64 * 0.13).sin();
    }
    let mut back = filled(&input, 0.0);
    let assert_roundtrip = |data: &[f64]| {
        for (&x, &y) in src.as_slice().iter().zip(data) {
            assert!((x - y).abs() < 1e-11, "{x} != {y}");
        }
    };
    let options = FftnOptions::default().axes(vec![0]);
    let r2c = MpiFftPlan::<f64, C, 2, 1>::rfftn(
        Arc::clone(&input),
        ExtraShape::scalar(),
        &options,
        layout,
        Ok(engine),
    )
    .unwrap();
    let mut half = filled(r2c.output_pencil(), C::default());
    assert!(half.len() >= 32_768);
    let mut ws = r2c.allocate_workspace().unwrap();
    r2c.forward_into(&src, &mut half, &mut ws, &run, engine)
        .unwrap();
    r2c.inverse_into(&half, &mut back, &mut ws, &run, other)
        .unwrap();
    assert_roundtrip(back.as_slice());

    let c2r = MpiFftPlan::<C, f64, 2, 1>::irfftn(
        Arc::clone(r2c.output_pencil()),
        ExtraShape::scalar(),
        &options.shape(Some(vec![SHAPE[0]])),
        layout,
        Ok(engine),
    )
    .unwrap();
    let mut ws = c2r.allocate_workspace().unwrap();
    back.as_mut_slice().fill(f64::NAN);
    c2r.forward_into(&half, &mut back, &mut ws, &run, engine)
        .unwrap();
    assert_roundtrip(back.as_slice());
    let mut actual = filled(c2r.input_pencil(), C::default());
    c2r.inverse_into(&src, &mut actual, &mut ws, &run, other)
        .unwrap();
    assert_eq!(actual.as_slice(), half.as_slice());

    let r2r = MpiFftPlan::<f64, f64, 2, 1>::r2rn(
        Arc::clone(&input),
        ExtraShape::scalar(),
        &R2rnOptions::default()
            .axes(vec![0])
            .kinds(vec![R2rKind::DctII]),
        layout,
        Ok(engine),
    )
    .unwrap();
    let dht = MpiFftPlan::<f64, f64, 2, 1>::dhtn(
        input,
        ExtraShape::scalar(),
        &DhtnOptions::default().axes(vec![0]),
        layout,
        Ok(engine),
    )
    .unwrap();
    let mut serial = CpuEngine::serial();
    for plan in [r2r, dht] {
        let mut ws = plan.allocate_workspace().unwrap();
        let mut out = filled(plan.output_pencil(), f64::NAN);
        let mut expected = filled(plan.output_pencil(), f64::NAN);
        plan.forward_into(&src, &mut out, &mut ws, &run, engine)
            .unwrap();
        plan.forward_into(&src, &mut expected, &mut ws, &run, &mut serial)
            .unwrap();
        assert_eq!(out.as_slice(), expected.as_slice());
        plan.inverse_into(&out, &mut back, &mut ws, &run, other)
            .unwrap();
        let mut reference = filled(plan.input_pencil(), f64::NAN);
        plan.inverse_into(&expected, &mut reference, &mut ws, &run, &mut serial)
            .unwrap();
        assert_eq!(back.as_slice(), reference.as_slice());
    }
}

const PARITY_SHAPE: [usize; 3] = [65, 65, 67];

fn parity_value(rank: i32, index: usize) -> u64 {
    (u64::try_from(rank).unwrap() << 32) ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn parity_many(
    source: &Arc<Pencil<3, 1>>,
    dest: &Arc<Pencil<3, 1>>,
    extra: &ExtraShape,
    values: &[u64],
) -> ManyPencilArray<u64, 3, 1> {
    let required = source.local_len().max(dest.local_len()) * extra.element_count();
    let mut storage = values.to_vec();
    storage.resize(required, u64::MAX);
    ManyPencilArray::from_vec(
        vec![Arc::clone(source), Arc::clone(dest)],
        0,
        extra.clone(),
        storage,
    )
    .unwrap()
}

fn local_parity(
    engine: &mut CpuEngine,
    source: &Arc<Pencil<3, 1>>,
    dest: &Arc<Pencil<3, 1>>,
    extra: &ExtraShape,
    values: &[u64],
) {
    let plan = LocalTransposePlan::new(Arc::clone(source), Arc::clone(dest)).unwrap();
    let src = PencilArray::from_vec(Arc::clone(source), extra.clone(), values.to_vec()).unwrap();
    let mut reference = PencilArray::from_elem(Arc::clone(dest), extra.clone(), 0u64).unwrap();
    plan.execute_views(src.view(), reference.view_mut())
        .unwrap();
    let mut actual = PencilArray::from_elem(Arc::clone(dest), extra.clone(), u64::MAX).unwrap();
    let exec = engine.exec().unwrap().into_token();
    plan.execute_views_with_exec(src.view(), actual.view_mut(), exec)
        .unwrap();
    assert_eq!(actual.as_slice(), reference.as_slice());

    let required = source.local_len() * extra.element_count();
    let mut expected = parity_many(source, dest, extra, values);
    let mut ws = TransposeWorkspace::from_vecs(vec![0u64; required], Vec::new());
    plan.execute_in_place_with_transpose_workspace(&mut expected, &mut ws)
        .unwrap();
    let expected = expected.active_view().unwrap();
    let mut actual_many = parity_many(source, dest, extra, values);
    let mut ws = TransposeWorkspace::from_vecs(vec![0u64; required], Vec::new());
    let exec = engine.exec().unwrap().into_token();
    plan.execute_in_place_with_exec(&mut actual_many, &mut ws, exec)
        .unwrap();
    assert_eq!(
        actual_many.active_view().unwrap().as_slice(),
        expected.as_slice()
    );
}

macro_rules! distributed_parity {
    ($engine:expr, $plan:expr, $source:expr, $dest:expr, $extra:expr, $values:expr) => {{
        let plan = $plan;
        let (source, dest, extra, values) = ($source, $dest, $extra, $values);
        let src =
            PencilArray::from_vec(Arc::clone(source), extra.clone(), values.to_vec()).unwrap();
        let req = plan.workspace_requirements(extra).unwrap();
        let ws =
            || TransposeWorkspace::from_vecs(vec![0u64; req.send_len], vec![0u64; req.receive_len]);
        let mut expected = PencilArray::from_elem(Arc::clone(dest), extra.clone(), 0u64).unwrap();
        plan.execute_views(src.view(), expected.view_mut(), &mut ws())
            .unwrap();
        let mut actual = PencilArray::from_elem(Arc::clone(dest), extra.clone(), u64::MAX).unwrap();
        let exec = $engine.exec().unwrap().into_token();
        plan.execute_views_with_exec(src.view(), actual.view_mut(), &mut ws(), exec)
            .unwrap();
        assert_eq!(actual.as_slice(), expected.as_slice());
        let mut timed = PencilArray::from_elem(Arc::clone(dest), extra.clone(), u64::MAX).unwrap();
        let exec = $engine.exec().unwrap().into_token();
        plan.execute_views_with_timing_and_exec(src.view(), timed.view_mut(), &mut ws(), exec)
            .unwrap();
        assert_eq!(timed.as_slice(), expected.as_slice());

        let mut expected_many = parity_many(source, dest, extra, values);
        plan.execute_in_place(&mut expected_many, &mut ws())
            .unwrap();
        let expected = expected_many.active_view().unwrap();
        let mut actual_many = parity_many(source, dest, extra, values);
        let exec = $engine.exec().unwrap().into_token();
        plan.execute_in_place_with_exec(&mut actual_many, &mut ws(), exec)
            .unwrap();
        assert_eq!(
            actual_many.active_view().unwrap().as_slice(),
            expected.as_slice()
        );
        let mut timed_many = parity_many(source, dest, extra, values);
        let exec = $engine.exec().unwrap().into_token();
        plan.execute_in_place_with_timing_and_exec(&mut timed_many, &mut ws(), exec)
            .unwrap();
        assert_eq!(
            timed_many.active_view().unwrap().as_slice(),
            expected.as_slice()
        );
    }};
}

fn transpose_parity(engine: &mut CpuEngine, world: &mpi::topology::SimpleCommunicator) {
    let topology = MpiTopology::<1>::new(world, [2]).unwrap();
    let rank = world.rank();
    let source = Pencil::<3, 1>::new_default(Arc::clone(&topology), PARITY_SHAPE).unwrap();
    for (axes, extra) in [
        ([2, 0, 1], ExtraShape::scalar()),
        ([1, 2, 0], ExtraShape::scalar()),
        ([1, 0, 2], ExtraShape::scalar()),
        ([2, 0, 1], ExtraShape::new([2, 3]).unwrap()),
    ] {
        let perm = AxisPermutation::new(axes).unwrap();
        let local_dest = source.with_permutation(perm.clone()).unwrap();
        let dist_dest =
            Pencil::new_permuted(Arc::clone(&topology), PARITY_SHAPE, [0], perm).unwrap();
        let values: Vec<u64> = (0..source.local_len() * extra.element_count())
            .map(|i| parity_value(rank, i))
            .collect();
        local_parity(engine, &source, &local_dest, &extra, &values);
        let all = AllToAllvTransposePlan::new(Arc::clone(&source), Arc::clone(&dist_dest)).unwrap();
        distributed_parity!(engine, &all, &source, &dist_dest, &extra, &values);
        let p2p =
            PointToPointTransposePlan::new(Arc::clone(&source), Arc::clone(&dist_dest)).unwrap();
        distributed_parity!(engine, &p2p, &source, &dist_dest, &extra, &values);
    }
}

#[test]
fn distributed_unified_hybrid_one_mpi_binary() {
    let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled).unwrap();
    assert!(provided >= Threading::Funneled);
    let world = universe.world();
    assert_eq!(world.size(), 2);
    let topology = MpiTopology::<1>::new(&world, [2]).unwrap();
    let input = Pencil::new_default(topology, SHAPE).unwrap();
    let pool = Pool::builder().threads(2).build().unwrap();
    let mut team = CpuEngine::try_new(pool).unwrap();
    assert!(team.has_team());
    assert_eq!(team.num_threads(), 2);
    let mut serial = CpuEngine::serial();
    let rank = world.rank();
    if std::env::var_os("PENCIL_FFT_HYBRID_WIDE_TEAM").is_some() {
        for (rank0, rank1) in [(3usize, 4usize), (4, 3)] {
            let width = if rank == 0 { rank0 } else { rank1 };
            let pool = Pool::builder().threads(width).build().unwrap();
            let mut wide = CpuEngine::try_new(pool).unwrap();
            assert!(wide.has_team());
            assert_eq!(wide.num_threads(), width);
            transpose_parity(&mut wide, &world);
        }
    }
    let (engine, other) = if world.rank() == 0 {
        (&mut serial, &mut team)
    } else {
        (&mut team, &mut serial)
    };
    transpose_parity(engine, &world);
    transpose_parity(other, &world);
    engine.set_buffer_pool_limit_bytes(42 << 20);
    complex_cases(world.rank(), Arc::clone(&input), engine, other);
    real_cases(input, engine, other);
    assert_eq!(engine.buffer_pool_limit_bytes(), 42 << 20);
}
