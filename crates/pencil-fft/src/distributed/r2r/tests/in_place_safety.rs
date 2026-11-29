use super::*;

pub(super) fn run() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    assert_eq!(world.size(), 1, "run this unit test with one MPI rank");
    let topology = MpiTopology::<1>::new(&world, [1]).unwrap();

    for method in [TransposeMethod::AllToAllv, TransposeMethod::PointToPoint] {
        let plan = R2rPlan::<f64, 2, 1>::from_shape_with_method(
            Arc::clone(&topology),
            [2, 3],
            ExtraShape::scalar(),
            [Some(R2rKind::DctII), Some(R2rKind::DstIII)],
            method,
        )
        .unwrap();

        let mut short_array = plan.allocate_in_place().unwrap();
        let mut short_workspace = plan.allocate_in_place_workspace().unwrap();
        short_workspace.embedding_line.clear();
        let array_before = format!("{short_array:?}");
        let workspace_before = format!("{short_workspace:?}");
        let short_result = plan.forward_in_place(&mut short_array, &mut short_workspace);
        assert!(
            matches!(
                &short_result,
                Err(R2rError::Fft(FftError::WorkspaceTooSmall { .. }))
            ),
            "short workspace result: {short_result:?}"
        );
        assert_eq!(short_array.state(), super::super::super::R2rState::Input);
        assert_eq!(format!("{short_array:?}"), array_before);
        assert_eq!(format!("{short_workspace:?}"), workspace_before);

        for panic_failure in [false, true] {
            let mut array = plan.allocate_in_place().unwrap();
            let mut workspace = plan.allocate_in_place_workspace().unwrap();
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                run_r2r_in_place_transaction(
                    &mut array,
                    &mut workspace,
                    super::super::super::R2rState::Output,
                    |array, workspace| {
                        assert_eq!(array.state(), super::super::super::R2rState::Poisoned);
                        array.array.active_view_mut().unwrap().as_mut_slice()[0] = 7.0;
                        workspace.embedding_line[0].re = 9.0;
                        if panic_failure {
                            panic!("R2R in-place test panic after start");
                        }
                        Err(FftError::PreparationFailed.into())
                    },
                )
            }));
            if panic_failure {
                assert!(result.is_err());
            } else {
                assert!(matches!(
                    result,
                    Ok(Err(R2rError::Fft(FftError::PreparationFailed)))
                ));
            }
            assert_poisoned(&plan, &mut array, &mut workspace);
        }

        // Keep the injected axis contiguous so LocalR2rPlan owns the strict
        // NonIntegralBatch assertion rather than the strided-route preflight.
        let contiguous_layout = DistributedLayout {
            transpose_method: method,
            permute_dims: false,
        };
        let mut forward_plan = R2rPlan::<f64, 2, 1>::from_shape_with_layout(
            Arc::clone(&topology),
            [2, 3],
            ExtraShape::scalar(),
            [Some(R2rKind::DctII), Some(R2rKind::DstIII)],
            contiguous_layout,
        )
        .unwrap();
        Arc::get_mut(&mut forward_plan.core)
            .unwrap()
            .stages
            .first_mut()
            .unwrap()
            .local = R2rLocal::Transform(LocalR2rPlan::new(4, R2rKind::DctII).unwrap());
        let mut forward_array = forward_plan.allocate_in_place().unwrap();
        let mut forward_workspace = forward_plan.allocate_in_place_workspace().unwrap();
        assert!(matches!(
            forward_plan.forward_in_place(&mut forward_array, &mut forward_workspace),
            Err(R2rError::LocalR2r(LocalR2rError::NonIntegralBatch))
        ));
        assert_poisoned(&forward_plan, &mut forward_array, &mut forward_workspace);

        let mut backward_plan = R2rPlan::<f64, 2, 1>::from_shape_with_layout(
            Arc::clone(&topology),
            [2, 3],
            ExtraShape::scalar(),
            [Some(R2rKind::DctII), Some(R2rKind::DstIII)],
            contiguous_layout,
        )
        .unwrap();
        Arc::get_mut(&mut backward_plan.core)
            .unwrap()
            .stages
            .first_mut()
            .unwrap()
            .local = R2rLocal::Transform(LocalR2rPlan::new(4, R2rKind::DctII).unwrap());
        let mut backward_array = backward_plan.allocate_in_place().unwrap();
        backward_array
            .array
            .overwrite_with(backward_plan.output_pencil().as_ref(), |mut view| {
                view.as_mut_slice().fill(1.0);
                Ok::<_, ()>(())
            })
            .unwrap();
        backward_array.state = super::super::super::R2rState::Output;
        let mut backward_workspace = backward_plan.allocate_in_place_workspace().unwrap();
        assert!(matches!(
            backward_plan.backward_in_place(&mut backward_array, &mut backward_workspace),
            Err(R2rError::LocalR2r(LocalR2rError::NonIntegralBatch))
        ));
        assert_poisoned(&backward_plan, &mut backward_array, &mut backward_workspace);

        dht_public_in_place_error_contracts(&topology, method);
    }
}
