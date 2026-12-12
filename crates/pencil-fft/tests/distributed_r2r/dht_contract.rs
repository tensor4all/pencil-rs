//! DHT collective/negative contracts and the empty-selection no-op, retained
//! from the legacy distributed C2C contract test and the column-major real
//! contract test when those files went away in #236.

use std::sync::Arc;

use mpi::traits::*;
use pencil_array::{ArrayError, ExtraShape, MpiTopology};
use pencil_fft::{
    AxisSelection, DhtPlan, DistributedLayout, FftError, R2rError, R2rKind, R2rPlan, R2rState,
    TransposeMethod,
};

/// Every DHT rejection is collective-safe: it names the offending rank's
/// contract violation and leaves the shared array and workspace bytes intact.
pub(super) fn negative_dht_collective_cases(
    world: &mpi::topology::SimpleCommunicator,
    topology: &Arc<MpiTopology<1>>,
) {
    let rank = world.rank();
    let size = world.size();
    let shape = [3, 4];
    let extra = ExtraShape::scalar();

    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        let plan = DhtPlan::<f64, 2, 1>::from_shape_with_method(
            Arc::clone(topology),
            shape,
            extra.clone(),
            method,
        )
        .unwrap();

        let mut wrong_state = plan.allocate_in_place().unwrap();
        let mut wrong_state_workspace = plan.allocate_in_place_workspace().unwrap();
        for inverse in [true, false] {
            let array_before = format!("{wrong_state:?}");
            let workspace_before = format!("{wrong_state_workspace:?}");
            let result = if inverse {
                plan.inverse_in_place(&mut wrong_state, &mut wrong_state_workspace)
            } else {
                plan.backward_in_place(&mut wrong_state, &mut wrong_state_workspace)
            };
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::InputLayoutMismatch))
            ));
            assert_eq!(wrong_state.state(), R2rState::Input);
            assert_eq!(format!("{wrong_state:?}"), array_before);
            assert_eq!(format!("{wrong_state_workspace:?}"), workspace_before);
        }
        plan.forward_in_place(&mut wrong_state, &mut wrong_state_workspace)
            .unwrap();
        assert_eq!(wrong_state.state(), R2rState::Output);
        let output_before = format!("{wrong_state:?}");
        assert!(matches!(
            plan.forward_in_place(&mut wrong_state, &mut wrong_state_workspace),
            Err(R2rError::Fft(FftError::InputLayoutMismatch))
        ));
        assert_eq!(format!("{wrong_state:?}"), output_before);
        plan.inverse_in_place(&mut wrong_state, &mut wrong_state_workspace)
            .unwrap();
        plan.forward_in_place(&mut wrong_state, &mut wrong_state_workspace)
            .unwrap();
        plan.backward_in_place(&mut wrong_state, &mut wrong_state_workspace)
            .unwrap();
        assert_eq!(wrong_state.state(), R2rState::Input);
        world.barrier();

        let foreign_plan = DhtPlan::<f64, 2, 1>::from_shape_with_method(
            Arc::clone(topology),
            shape,
            extra.clone(),
            method,
        )
        .unwrap();
        let mut valid_array = plan.allocate_in_place().unwrap();
        let mut valid_workspace = plan.allocate_in_place_workspace().unwrap();
        let mut foreign_array = foreign_plan.allocate_in_place().unwrap();
        let valid_before = format!("{valid_array:?}");
        let foreign_before = format!("{foreign_array:?}");
        let workspace_before = format!("{valid_workspace:?}");
        let result = if rank == 0 {
            plan.forward_in_place(&mut foreign_array, &mut valid_workspace)
        } else {
            plan.forward_in_place(&mut valid_array, &mut valid_workspace)
        };
        if rank == 0 {
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::Array(
                    ArrayError::IncompatiblePencils
                )))
            ));
        } else {
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::CollectivePreconditionFailed))
            ));
        }
        assert_eq!(format!("{valid_array:?}"), valid_before);
        assert_eq!(format!("{foreign_array:?}"), foreign_before);
        assert_eq!(format!("{valid_workspace:?}"), workspace_before);
        plan.forward_in_place(&mut valid_array, &mut valid_workspace)
            .unwrap();
        plan.inverse_in_place(&mut valid_array, &mut valid_workspace)
            .unwrap();
        world.barrier();

        let mut valid_array = plan.allocate_in_place().unwrap();
        let mut valid_workspace = plan.allocate_in_place_workspace().unwrap();
        let mut foreign_workspace = foreign_plan.allocate_in_place_workspace().unwrap();
        let array_before = format!("{valid_array:?}");
        let valid_workspace_before = format!("{valid_workspace:?}");
        let foreign_workspace_before = format!("{foreign_workspace:?}");
        let result = if rank == 0 {
            plan.forward_in_place(&mut valid_array, &mut foreign_workspace)
        } else {
            plan.forward_in_place(&mut valid_array, &mut valid_workspace)
        };
        if rank == 0 {
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::WorkspaceMismatch))
            ));
        } else {
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::CollectivePreconditionFailed))
            ));
        }
        assert_eq!(format!("{valid_array:?}"), array_before);
        assert_eq!(format!("{valid_workspace:?}"), valid_workspace_before);
        assert_eq!(format!("{foreign_workspace:?}"), foreign_workspace_before);
        plan.forward_in_place(&mut valid_array, &mut valid_workspace)
            .unwrap();
        plan.inverse_in_place(&mut valid_array, &mut valid_workspace)
            .unwrap();
        world.barrier();

        if size > 1 {
            let r2r = R2rPlan::<f64, 2, 1>::from_shape_with_method(
                Arc::clone(topology),
                shape,
                extra.clone(),
                [Some(R2rKind::DctII), Some(R2rKind::DstIII)],
                method,
            )
            .unwrap();
            let mut dht_array = plan.allocate_in_place().unwrap();
            let mut dht_workspace = plan.allocate_in_place_workspace().unwrap();
            let mut r2r_array = r2r.allocate_in_place().unwrap();
            let mut r2r_workspace = r2r.allocate_in_place_workspace().unwrap();
            let dht_array_before = format!("{dht_array:?}");
            let dht_workspace_before = format!("{dht_workspace:?}");
            let r2r_array_before = format!("{r2r_array:?}");
            let r2r_workspace_before = format!("{r2r_workspace:?}");
            let result = if rank == 0 {
                plan.forward_in_place(&mut dht_array, &mut dht_workspace)
            } else {
                r2r.forward_in_place(&mut r2r_array, &mut r2r_workspace)
            };
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::CollectiveDescriptorMismatch))
            ));
            assert_eq!(format!("{dht_array:?}"), dht_array_before);
            assert_eq!(format!("{dht_workspace:?}"), dht_workspace_before);
            assert_eq!(format!("{r2r_array:?}"), r2r_array_before);
            assert_eq!(format!("{r2r_workspace:?}"), r2r_workspace_before);
            dht_array = plan.allocate_in_place().unwrap();
            r2r_array = r2r.allocate_in_place().unwrap();
            plan.forward_in_place(&mut dht_array, &mut dht_workspace)
                .unwrap();
            plan.inverse_in_place(&mut dht_array, &mut dht_workspace)
                .unwrap();
            r2r.forward_in_place(&mut r2r_array, &mut r2r_workspace)
                .unwrap();
            r2r.inverse_in_place(&mut r2r_array, &mut r2r_workspace)
                .unwrap();
            world.barrier();

            let mut mixed = plan.allocate_in_place().unwrap();
            let mut mixed_workspace = plan.allocate_in_place_workspace().unwrap();
            plan.forward_in_place(&mut mixed, &mut mixed_workspace)
                .unwrap();
            if rank == 0 {
                mixed = plan.allocate_in_place().unwrap();
            }
            let mixed_before = format!("{mixed:?}");
            let mixed_workspace_before = format!("{mixed_workspace:?}");
            let result = if rank == 0 {
                plan.forward_in_place(&mut mixed, &mut mixed_workspace)
            } else {
                plan.inverse_in_place(&mut mixed, &mut mixed_workspace)
            };
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::CollectiveDescriptorMismatch))
            ));
            assert_eq!(format!("{mixed:?}"), mixed_before);
            assert_eq!(format!("{mixed_workspace:?}"), mixed_workspace_before);
            mixed = plan.allocate_in_place().unwrap();
            plan.forward_in_place(&mut mixed, &mut mixed_workspace)
                .unwrap();
            plan.inverse_in_place(&mut mixed, &mut mixed_workspace)
                .unwrap();
            world.barrier();

            let alltoallv = DhtPlan::<f64, 2, 1>::from_shape_with_layout(
                Arc::clone(topology),
                shape,
                extra.clone(),
                DistributedLayout {
                    transpose_method: TransposeMethod::AllToAllv,
                    permute_dims: true,
                },
            )
            .unwrap();
            let point_to_point = DhtPlan::<f64, 2, 1>::from_shape_with_layout(
                Arc::clone(topology),
                shape,
                extra.clone(),
                DistributedLayout {
                    transpose_method: TransposeMethod::PointToPoint,
                    permute_dims: true,
                },
            )
            .unwrap();
            let mut all_array = alltoallv.allocate_in_place().unwrap();
            let mut all_workspace = alltoallv.allocate_in_place_workspace().unwrap();
            let mut p2p_array = point_to_point.allocate_in_place().unwrap();
            let mut p2p_workspace = point_to_point.allocate_in_place_workspace().unwrap();
            let all_array_before = format!("{all_array:?}");
            let all_workspace_before = format!("{all_workspace:?}");
            let p2p_array_before = format!("{p2p_array:?}");
            let p2p_workspace_before = format!("{p2p_workspace:?}");
            let result = if rank == 0 {
                alltoallv.forward_in_place(&mut all_array, &mut all_workspace)
            } else {
                point_to_point.forward_in_place(&mut p2p_array, &mut p2p_workspace)
            };
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::CollectiveDescriptorMismatch))
            ));
            assert_eq!(format!("{all_array:?}"), all_array_before);
            assert_eq!(format!("{all_workspace:?}"), all_workspace_before);
            assert_eq!(format!("{p2p_array:?}"), p2p_array_before);
            assert_eq!(format!("{p2p_workspace:?}"), p2p_workspace_before);
            all_array = alltoallv.allocate_in_place().unwrap();
            alltoallv
                .forward_in_place(&mut all_array, &mut all_workspace)
                .unwrap();
            alltoallv
                .inverse_in_place(&mut all_array, &mut all_workspace)
                .unwrap();
            world.barrier();

            let permuted = DhtPlan::<f64, 2, 1>::from_shape_with_layout(
                Arc::clone(topology),
                shape,
                extra.clone(),
                DistributedLayout {
                    transpose_method: TransposeMethod::AllToAllv,
                    permute_dims: true,
                },
            )
            .unwrap();
            let strided = DhtPlan::<f64, 2, 1>::from_shape_with_layout(
                Arc::clone(topology),
                shape,
                extra.clone(),
                DistributedLayout {
                    transpose_method: TransposeMethod::AllToAllv,
                    permute_dims: false,
                },
            )
            .unwrap();
            let mut permuted_array = permuted.allocate_in_place().unwrap();
            let mut permuted_workspace = permuted.allocate_in_place_workspace().unwrap();
            let mut strided_array = strided.allocate_in_place().unwrap();
            let mut strided_workspace = strided.allocate_in_place_workspace().unwrap();
            let permuted_array_before = format!("{permuted_array:?}");
            let permuted_workspace_before = format!("{permuted_workspace:?}");
            let strided_array_before = format!("{strided_array:?}");
            let strided_workspace_before = format!("{strided_workspace:?}");
            let result = if rank == 0 {
                permuted.forward_in_place(&mut permuted_array, &mut permuted_workspace)
            } else {
                strided.forward_in_place(&mut strided_array, &mut strided_workspace)
            };
            assert!(matches!(
                result,
                Err(R2rError::Fft(FftError::CollectiveDescriptorMismatch))
            ));
            assert_eq!(format!("{permuted_array:?}"), permuted_array_before);
            assert_eq!(format!("{permuted_workspace:?}"), permuted_workspace_before);
            assert_eq!(format!("{strided_array:?}"), strided_array_before);
            assert_eq!(format!("{strided_workspace:?}"), strided_workspace_before);
            permuted_array = permuted.allocate_in_place().unwrap();
            permuted
                .forward_in_place(&mut permuted_array, &mut permuted_workspace)
                .unwrap();
            permuted
                .inverse_in_place(&mut permuted_array, &mut permuted_workspace)
                .unwrap();
            world.barrier();
        }
    }
}

/// An empty selection is a validated no-op: the input and output pencils keep
/// the same layout and every value survives all three directions.
pub(super) fn empty_selection_is_a_valid_noop(topology: &Arc<MpiTopology<1>>) {
    for transpose_method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        let plan = DhtPlan::<f64, 2, 1>::from_shape_with_selection_and_layout(
            Arc::clone(topology),
            [5, 4],
            ExtraShape::scalar(),
            AxisSelection::empty(),
            DistributedLayout {
                transpose_method,
                permute_dims: false,
            },
        )
        .expect("empty DHT selection is a validated no-op");
        assert!(plan.input_pencil().same_layout(plan.output_pencil()));
        let mut input = plan.allocate_input().unwrap();
        for (index, value) in input.as_mut_slice().iter_mut().enumerate() {
            *value = index as f64 + 0.25;
        }
        let before = input.as_slice().to_vec();
        let mut output = plan.allocate_output().unwrap();
        let mut workspace = plan.allocate_workspace().unwrap();
        plan.forward(&input, &mut output, &mut workspace).unwrap();
        assert_eq!(
            output.as_slice(),
            before,
            "an empty DHT selection preserves every value"
        );
        assert_eq!(input.as_slice(), before.as_slice());
        let mut in_place = plan.allocate_in_place().unwrap();
        in_place
            .view_mut()
            .unwrap()
            .as_mut_slice()
            .copy_from_slice(&before);
        let mut in_place_workspace = plan.allocate_in_place_workspace().unwrap();
        plan.forward_in_place(&mut in_place, &mut in_place_workspace)
            .unwrap();
        assert_eq!(
            in_place.view().unwrap().as_slice(),
            before.as_slice(),
            "an empty DHT selection preserves every value in place"
        );
        topology.communicator().barrier();
    }
}
