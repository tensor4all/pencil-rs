//! Distributed R2R/DHT collective contracts that are not about numerics: the
//! empty axis list, and every rejection, which is agreed across ranks and
//! leaves caller data untouched.

use super::{
    FftError, check_slice, dht_oracle, fill_slice, fill_view, mismatch::assert_descriptor_mismatch,
    overlap, value_tensor,
};
use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    CpuEngine, DhtnOptions, DistributedLayout, MpiFftError, MpiFftPlan, MpiFftRunOptions, R2rNorm,
    R2rnOptions, TransposeMethod,
};
use std::sync::Arc;
use tenferro_fft::R2rKind;

fn point_to_point(permute_dims: bool) -> DistributedLayout {
    DistributedLayout {
        transpose_method: TransposeMethod::PointToPoint,
        permute_dims,
    }
}

/// An empty axis list selects every axis, so it matches the explicit full list
/// and applies the full Hartley transform in place too.
pub(super) fn empty_axes_select_every_axis(topology: &Arc<MpiTopology<1>>, engine: &mut CpuEngine) {
    const SHAPE: [usize; 3] = [5, 4, 3];
    let extra = ExtraShape::scalar();
    let layout = point_to_point(false);
    let plan = |axes: Vec<isize>, engine: &mut CpuEngine| {
        MpiFftPlan::<f64, f64, 3, 1>::dhtn(
            Pencil::new_default(topology.clone(), SHAPE).unwrap(),
            extra.clone(),
            &DhtnOptions::default().axes(axes),
            layout,
            Ok(engine),
        )
        .unwrap()
    };
    let empty = plan(Vec::new(), engine);
    let full = plan(vec![0, 1, 2], engine);
    assert!(empty.input_pencil().same_layout(full.input_pencil()));
    assert!(empty.output_pencil().same_layout(full.output_pencil()));

    let values = value_tensor::<f64, 3>(SHAPE, extra.dimensions(), 4.0);
    let forward = |plan: &MpiFftPlan<f64, f64, 3, 1>, engine: &mut CpuEngine| {
        let mut source =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 0.0).unwrap();
        fill_slice(source.as_mut_slice(), plan.input_pencil(), &extra, &values);
        let mut output =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 0.0).unwrap();
        let mut workspace = plan.allocate_workspace().unwrap();
        plan.forward_into(
            &source,
            &mut output,
            &mut workspace,
            &MpiFftRunOptions::default(),
            engine,
        )
        .unwrap();
        output
    };
    let expected = dht_oracle(&values, SHAPE, extra.dimensions(), [true; 3], false);
    let empty_output = forward(&empty, engine);
    let full_output = forward(&full, engine);
    assert_eq!(
        empty_output.as_slice(),
        full_output.as_slice(),
        "an empty axis list selects every axis"
    );
    check_slice(
        empty_output.as_slice(),
        empty_output.pencil(),
        &extra,
        &expected,
        "empty DHT axis list",
    );

    let mut carrier = empty.allocate_in_place().unwrap();
    {
        let mut view = carrier.view_mut().unwrap();
        fill_view(&mut view, &values);
    }
    let mut in_place = empty.allocate_in_place_workspace().unwrap();
    empty
        .forward_in_place(
            &mut carrier,
            &mut in_place,
            &MpiFftRunOptions::default(),
            engine,
        )
        .unwrap();
    let actual = carrier.view().unwrap();
    check_slice(
        actual.as_slice(),
        actual.pencil(),
        actual.extra_shape(),
        &expected,
        "empty DHT axis list in place",
    );
    topology.communicator().barrier();
}

/// Every R2R/DHT rejection is collective-safe: it names the offending rank's
/// contract violation and leaves the caller's arrays untouched.
pub(super) fn negative_collective_cases(
    world: &mpi::topology::SimpleCommunicator,
    topology: &Arc<MpiTopology<1>>,
    engine: &mut CpuEngine,
) {
    let rank = world.rank();
    let size = world.size();
    const SHAPE: [usize; 2] = [3, 4];
    let extra = ExtraShape::scalar();

    for layout in [point_to_point(true), DistributedLayout::default()] {
        let hartley = |shape: [usize; 2], engine: &mut CpuEngine| {
            MpiFftPlan::<f64, f64, 2, 1>::dhtn(
                Pencil::new_default(topology.clone(), shape).unwrap(),
                extra.clone(),
                &DhtnOptions::default().axes(vec![0]),
                layout,
                Ok(engine),
            )
            .unwrap()
        };
        let plan = hartley(SHAPE, engine);
        let mut workspace = plan.allocate_in_place_workspace().unwrap();
        let run = MpiFftRunOptions::default();

        let mut carrier = plan.allocate_in_place().unwrap();
        let before = carrier.view().unwrap().as_slice().to_vec();
        assert!(matches!(
            plan.inverse_in_place(&mut carrier, &mut workspace, &run, engine),
            Err(MpiFftError::InvalidCarrierState)
        ));
        assert_eq!(carrier.view().unwrap().as_slice(), before.as_slice());
        plan.forward_in_place(&mut carrier, &mut workspace, &run, engine)
            .unwrap();
        let output_before = carrier.view().unwrap().as_slice().to_vec();
        assert!(matches!(
            plan.forward_in_place(&mut carrier, &mut workspace, &run, engine),
            Err(MpiFftError::InvalidCarrierState)
        ));
        assert_eq!(carrier.view().unwrap().as_slice(), output_before.as_slice());
        plan.inverse_in_place(&mut carrier, &mut workspace, &run, engine)
            .unwrap();
        world.barrier();

        let foreign = hartley(SHAPE, engine);
        let mut foreign_carrier = foreign.allocate_in_place().unwrap();
        let foreign_before = foreign_carrier.view().unwrap().as_slice().to_vec();
        let mut foreign_workspace = foreign.allocate_in_place_workspace().unwrap();
        for use_foreign_carrier in [true, false] {
            let mut valid = plan.allocate_in_place().unwrap();
            let valid_before = valid.view().unwrap().as_slice().to_vec();
            let result = match (rank == 0, use_foreign_carrier) {
                (true, true) => {
                    plan.forward_in_place(&mut foreign_carrier, &mut workspace, &run, engine)
                }
                (true, false) => {
                    plan.forward_in_place(&mut valid, &mut foreign_workspace, &run, engine)
                }
                (false, _) => plan.forward_in_place(&mut valid, &mut workspace, &run, engine),
            };
            assert!(if rank == 0 {
                matches!(result, Err(MpiFftError::Fft(FftError::WorkspaceMismatch)))
            } else {
                matches!(
                    result,
                    Err(MpiFftError::Fft(FftError::CollectivePreconditionFailed))
                )
            });
            assert_eq!(valid.view().unwrap().as_slice(), valid_before.as_slice());
            assert_eq!(
                foreign_carrier.view().unwrap().as_slice(),
                foreign_before.as_slice()
            );
            plan.forward_in_place(&mut valid, &mut workspace, &run, engine)
                .unwrap();
            if use_foreign_carrier {
                plan.inverse_in_place(&mut valid, &mut workspace, &run, engine)
                    .unwrap();
            }
            world.barrier();
        }

        let source =
            PencilArray::from_elem(plan.input_pencil().clone(), extra.clone(), 1.0).unwrap();
        let mut destination =
            PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), 2.0).unwrap();
        let mut out_of_place = plan.allocate_workspace().unwrap();
        if layout.transpose_method == TransposeMethod::AllToAllv {
            overlap::assert_non_p2p_overlap_rejected(
                &plan,
                &source,
                &mut destination,
                &mut out_of_place,
                "DHT AllToAllv overlap",
                engine,
            );
        }
        plan.forward_into(&source, &mut destination, &mut out_of_place, &run, engine)
            .unwrap();
        world.barrier();

        if size > 1 {
            let r2r = |options: &R2rnOptions,
                       shape: [usize; 2],
                       layout: DistributedLayout,
                       engine: &mut CpuEngine| {
                MpiFftPlan::<f64, f64, 2, 1>::r2rn(
                    Pencil::new_default(topology.clone(), shape).unwrap(),
                    extra.clone(),
                    options,
                    layout,
                    Ok(engine),
                )
                .map(|_| ())
            };
            let base = R2rnOptions::default()
                .axes(vec![0, 1])
                .kinds(vec![R2rKind::DctII]);

            assert_descriptor_mismatch(
                if rank == 0 {
                    r2r(&base, SHAPE, layout, engine)
                } else {
                    MpiFftPlan::<f64, f64, 2, 1>::dhtn(
                        Pencil::new_default(topology.clone(), SHAPE).unwrap(),
                        extra.clone(),
                        &DhtnOptions::default().axes(vec![0, 1]),
                        layout,
                        Ok(engine),
                    )
                    .map(|_| ())
                },
                "family",
            );
            let alt_layout = DistributedLayout {
                permute_dims: !layout.permute_dims,
                ..layout
            };
            for (what, peer_opts, peer_shape, peer_layout) in [
                (
                    "kind",
                    base.clone().kinds(vec![R2rKind::DstI]),
                    SHAPE,
                    layout,
                ),
                ("norm", base.clone().norm(R2rNorm::Inverse), SHAPE, layout),
                ("axes", base.clone().axes(vec![0]), SHAPE, layout),
                ("shape", base.clone(), [4, 3], layout),
                ("strided", base.clone(), SHAPE, alt_layout),
            ] {
                let (opts, sh, lay) = if rank == 0 {
                    (&base, SHAPE, layout)
                } else {
                    (&peer_opts, peer_shape, peer_layout)
                };
                assert_descriptor_mismatch(r2r(opts, sh, lay, engine), what);
            }
            world.barrier();

            let mut array = plan.allocate_in_place().unwrap();
            let mut in_place = plan.allocate_in_place_workspace().unwrap();
            plan.forward_in_place(&mut array, &mut in_place, &run, engine)
                .unwrap();
            if rank != 0 {
                array = plan.allocate_in_place().unwrap();
            }
            array.view_mut().unwrap().as_mut_slice().fill(7.0);
            let before = array.view().unwrap().as_slice().to_vec();
            let result = if rank == 0 {
                plan.inverse_in_place(&mut array, &mut in_place, &run, engine)
            } else {
                plan.forward_in_place(&mut array, &mut in_place, &run, engine)
            };
            assert_descriptor_mismatch(result, "in-place direction");
            assert_eq!(array.view().unwrap().as_slice(), before.as_slice());
            world.barrier();
        }
    }
}
