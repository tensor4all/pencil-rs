use super::*;
use crate::R2rKind;
use mpi::topology::Communicator;

#[test]
fn axis_selection_validates_and_ignores_input_order() {
    let selection = AxisSelection::<4>::from_indices([3, 0]).unwrap();
    assert!(selection.contains(0));
    assert!(selection.contains(3));
    assert!(!selection.contains(1));
    assert_eq!(selection, AxisSelection::<4>::from_indices([0, 3]).unwrap());
    assert!(AxisSelection::<4>::from_indices([3, 3]).is_err());
    assert!(AxisSelection::<4>::from_indices([4]).is_err());
    assert!(AxisSelection::<4>::empty().is_empty());
    assert!(AxisSelection::<4>::all().is_all());
}

#[test]
fn protocol_words_and_minimal_descriptor_length_are_stable() {
    let scalar_len = descriptor_len::<2, 1>(&ExtraShape::scalar()).unwrap();
    let batched_len = descriptor_len::<4, 2>(&ExtraShape::new([2, 3]).unwrap()).unwrap();
    assert_eq!(scalar_len, 10);
    assert_eq!(batched_len, 17);
    assert_eq!(
        batched_len - descriptor_len::<4, 2>(&ExtraShape::scalar()).unwrap(),
        2,
    );
    assert_eq!(
        (
            TransposeMethod::AllToAllv.descriptor_word(),
            TransposeMethod::PointToPoint.descriptor_word(),
        ),
        (0, 1),
    );
}

#[test]
fn in_place_operation_words_are_reserved_after_out_of_place_words() {
    assert_eq!(
        (
            OPERATION_R2R_PLAN,
            OPERATION_R2R_FORWARD,
            OPERATION_R2R_INVERSE,
            OPERATION_R2R_BACKWARD,
            OPERATION_R2R_FORWARD_IN_PLACE,
            OPERATION_R2R_INVERSE_IN_PLACE,
            OPERATION_R2R_BACKWARD_IN_PLACE,
        ),
        (18, 19, 20, 21, 22, 23, 24)
    );
    assert_eq!(
        (
            OPERATION_DHT_PLAN,
            OPERATION_DHT_FORWARD,
            OPERATION_DHT_INVERSE,
            OPERATION_DHT_BACKWARD,
            OPERATION_DHT_FORWARD_IN_PLACE,
            OPERATION_DHT_INVERSE_IN_PLACE,
            OPERATION_DHT_BACKWARD_IN_PLACE,
        ),
        (28, 29, 30, 31, 32, 33, 34)
    );
}

#[test]
fn in_place_transaction_poison_survives_error_and_panic() {
    let _mpi_test_lock = super::MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    {
        let topology = MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
        match std::env::var_os("PENCIL_COLLECTION_PANIC_SUBPROCESS") {
            Some(value) if value == "unified" => {
                super::unified::collections::panic_regression(&topology)
            }
            Some(_) => super::collections::panic_regression(&topology),
            None => {}
        }
        super::collections::regression_cases(&topology);
    }
}

#[test]
#[ignore = "MPI route construction must run in its own multi-rank process"]
fn column_major_r2r_and_dht_routes_match_selected_axes() {
    let _mpi_test_lock = super::MPI_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    assert!(matches!(world.size(), 4 | 6), "run with 4 or 6 MPI ranks");
    let topology = MpiTopology::<2>::new(&world, [2, world.size() as usize / 2]).unwrap();
    let selection = AxisSelection::from_indices([3, 1]).unwrap();
    let real_shape = [4, 5, 6, 7];
    let extra = ExtraShape::new([2]).unwrap();

    let r2r = R2rPlan::<f64, 4, 2>::from_shape_with_layout(
        Arc::clone(&topology),
        real_shape,
        extra.clone(),
        [None, Some(R2rKind::DctII), None, Some(R2rKind::DstIV)],
        DistributedLayout::default(),
    )
    .unwrap();
    assert_eq!(
        r2r.output_pencil()
            .permutation()
            .axes()
            .map(|axis| axis.index()),
        [3, 1, 0, 2]
    );

    let dht = DhtPlan::<f64, 4, 2>::from_shape_with_selection_and_layout(
        Arc::clone(&topology),
        real_shape,
        extra,
        selection,
        DistributedLayout::default(),
    )
    .unwrap();
    assert_eq!(
        dht.output_pencil()
            .permutation()
            .axes()
            .map(|axis| axis.index()),
        [3, 1, 0, 2]
    );
    let empty = DhtPlan::<f64, 4, 2>::from_shape_with_selection_and_layout(
        topology,
        real_shape,
        ExtraShape::scalar(),
        AxisSelection::empty(),
        DistributedLayout {
            permute_dims: false,
            ..DistributedLayout::default()
        },
    )
    .unwrap();
    assert!(empty.input_pencil().same_layout(empty.output_pencil()));
}
