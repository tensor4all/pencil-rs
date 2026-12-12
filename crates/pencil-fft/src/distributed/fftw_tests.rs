use std::{cell::Cell, sync::Arc, time::Duration};

use crate::{
    BackendInitError, BackendKind, DhtPlan, FftwError, PlanOptions, PlanningRigor, R2rKind, R2rPlan,
};
use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology};

thread_local! {
    static FACTORY_COUNT: Cell<usize> = const { Cell::new(0) };
    static FAIL_NEXT: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn before_factory() -> Result<(), FftwError> {
    FACTORY_COUNT.with(|count| count.set(count.get() + 1));
    if FAIL_NEXT.with(|fail| fail.replace(false)) {
        Err(FftwError::Load("injected consumer factory failure".into()))
    } else {
        Ok(())
    }
}

fn count() -> usize {
    FACTORY_COUNT.with(Cell::get)
}
fn reset() {
    FACTORY_COUNT.with(|count| count.set(0));
    FAIL_NEXT.with(|fail| fail.set(false));
}
fn opts(rigor: PlanningRigor, limit: Option<Duration>) -> PlanOptions {
    PlanOptions::new(rigor, limit).unwrap()
}

#[test]
fn backend_descriptor_flags() {
    assert_eq!(super::DESCRIPTOR_SCHEMA, 5);
    assert_eq!(super::BACKEND_DESCRIPTOR_WORDS, 8);
    assert_eq!(
        super::BackendChoice::RustFft.descriptor_words::<f64>(),
        [0; 8]
    );
    let options = opts(PlanningRigor::Measure, Some(Duration::new(2, 17)))
        .with_threads(2)
        .unwrap();
    for (wisdom, conserve, packed) in [
        (false, false, 0),
        (true, false, 1),
        (false, true, 2),
        (true, true, 3),
    ] {
        let backend = super::BackendChoice::Fftw(
            options
                .with_wisdom_only(wisdom)
                .with_conserve_memory(conserve),
        );
        assert_eq!(
            backend.descriptor_words::<f64>(),
            [1, 8, PlanningRigor::Measure as u64, 1, 2, 17, 2, packed]
        );
        assert_eq!(backend.descriptor_words::<f32>()[1], 4);
    }
}

#[test]
fn native_operation_words_do_not_collide() {
    let mut words: std::collections::BTreeMap<u64, &str> = (121..=126)
        .map(|word| (word, "collections reservation"))
        .collect();
    for source in [
        include_str!("../distributed.rs"),
        include_str!("r2r.rs"),
        include_str!("unified.rs"),
    ] {
        for line in source.lines().filter(|line| {
            line.starts_with("const OPERATION_") || line.starts_with("pub(super) const OPERATION_")
        }) {
            let (name, value) = line.split_once(" = ").expect("literal operation word");
            let word: u64 = value.trim_end_matches(';').parse().unwrap();
            assert!(
                words.insert(word, name).is_none(),
                "operation word collision: {line}"
            );
        }
    }
    for word in [129, 130] {
        let name = words.get(&word).expect("native r2r/dht reservation");
        assert!(
            name.contains("NATIVE"),
            "{name} is not a native reservation"
        );
    }
}

#[test]
#[ignore = "requires explicit native FFTW MPI run"]
fn fftw_descriptor_and_factory_preflight_r2r_dht() {
    let _lock = super::MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let extra = ExtraShape::scalar();
    let shape = [4 * size, 3];
    let rank = world.rank();
    let native = opts(PlanningRigor::Estimate, Some(Duration::new(2, 17)));
    let kinds = [Some(R2rKind::DctII); 2];

    // Check each counter immediately: constructing an array of results first
    // would reset counters before the assertions and hide premature planning.
    if size > 1 {
        for case in 0..6 {
            reset();
            let result: Result<(), String> = match case {
                0 if rank != 0 => R2rPlan::<f64, 2, 1>::from_shape(
                    Arc::clone(&topology),
                    shape,
                    extra.clone(),
                    kinds,
                )
                .map(|_| ())
                .map_err(|e| format!("{e:?}")),
                1 if rank == 0 => R2rPlan::<f32, 2, 1>::from_shape_with_fftw(
                    Arc::clone(&topology),
                    shape,
                    extra.clone(),
                    kinds,
                    native,
                )
                .map(|_| ())
                .map_err(|e| format!("{e:?}")),
                _ => {
                    let peer = match case {
                        2 => opts(PlanningRigor::Measure, Some(Duration::new(2, 17))),
                        3 => opts(PlanningRigor::Estimate, None),
                        4 => opts(PlanningRigor::Estimate, Some(Duration::new(2, 18))),
                        5 => opts(PlanningRigor::Estimate, Some(Duration::new(3, 17))),
                        _ => native,
                    };
                    let options = if rank == 0 { native } else { peer };
                    if case == 5 {
                        DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
                            Arc::clone(&topology),
                            shape,
                            extra.clone(),
                            options,
                        )
                        .map(|_| ())
                        .map_err(|e| format!("{e:?}"))
                    } else {
                        R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
                            Arc::clone(&topology),
                            shape,
                            extra.clone(),
                            kinds,
                            options,
                        )
                        .map(|_| ())
                        .map_err(|e| format!("{e:?}"))
                    }
                }
            };
            assert!(
                result.is_err(),
                "descriptor case {case} unexpectedly agreed"
            );
            assert_eq!(
                count(),
                0,
                "case {case} planned before descriptor agreement"
            );
        }
    }
    eprintln!(
        "FFTW runtime f32: {}",
        crate::runtime_version::<f32>().unwrap()
    );
    eprintln!(
        "FFTW runtime f64: {}",
        crate::runtime_version::<f64>().unwrap()
    );

    macro_rules! injected {
        ($make:expr) => {{
            reset();
            FAIL_NEXT.with(|fail| fail.set(rank == 0));
            let result = $make;
            if rank == 0 {
                assert!(
                    matches!(result, Err(BackendInitError::Native(FftwError::Load(_)))),
                    "{result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(BackendInitError::PeerPreflight)),
                    "{result:?}"
                );
            }
            assert!(count() > 0);
            reset();
            let recovered = $make.unwrap();
            assert_eq!(recovered.backend_kind(), BackendKind::Fftw);
            assert!(count() > 0);
        }};
    }
    if size > 1 {
        let mismatched_threads = native.with_threads(if rank == 0 { 1 } else { 2 }).unwrap();
        macro_rules! reject_before_factory {
            ($make:expr) => {{
                reset();
                assert!($make.is_err());
                assert_eq!(count(), 0, "descriptor mismatch reached native factory");
            }};
        }
        reject_before_factory!(R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(&topology),
            shape,
            extra.clone(),
            kinds,
            mismatched_threads
        ));
        reject_before_factory!(DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(&topology),
            shape,
            extra.clone(),
            mismatched_threads
        ));
        for wisdom in [false, true] {
            let flag_opts =
                PlanOptions::new(PlanningRigor::Estimate, Some(Duration::from_millis(1)))
                    .unwrap()
                    .with_threads(2)
                    .unwrap()
                    .with_wisdom_only(wisdom && rank == 1)
                    .with_conserve_memory(!wisdom && rank == 1);
            reject_before_factory!(R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
                Arc::clone(&topology),
                shape,
                extra.clone(),
                kinds,
                flag_opts
            ));
            reject_before_factory!(DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
                Arc::clone(&topology),
                shape,
                extra.clone(),
                flag_opts
            ));
        }

        let retry = R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(&topology),
            shape,
            extra.clone(),
            kinds,
            native.with_threads(2).unwrap(),
        )
        .unwrap();
        let input = retry.allocate_input().unwrap();
        let mut output = retry.allocate_output().unwrap();
        let mut workspace = retry.allocate_workspace().unwrap();
        retry.forward(&input, &mut output, &mut workspace).unwrap();
        retry.forward(&input, &mut output, &mut workspace).unwrap();
        let dht_retry = DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
            Arc::clone(&topology),
            shape,
            extra.clone(),
            native.with_threads(2).unwrap(),
        )
        .unwrap();
        let dht_input = dht_retry.allocate_input().unwrap();
        let mut dht_output = dht_retry.allocate_output().unwrap();
        let mut dht_workspace = dht_retry.allocate_workspace().unwrap();
        dht_retry
            .forward(&dht_input, &mut dht_output, &mut dht_workspace)
            .unwrap();
        world.barrier();
    }
    let native = native.with_threads(2).unwrap();
    injected!(R2rPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(&topology),
        shape,
        extra.clone(),
        kinds,
        native
    ));
    injected!(DhtPlan::<f64, 2, 1>::from_shape_with_fftw(
        Arc::clone(&topology),
        shape,
        extra.clone(),
        native
    ));
    if rank == 0 {
        println!("PASSED fftw_descriptor_and_factory_preflight_r2r_dht ranks={size}");
    }
}
