#![cfg(feature = "distributed")]

use std::sync::Arc;

use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology};
use pencil_fft::{AxisR2rKind, AxisTransform, MixedR2cPlan, R2rKind};

#[test]
fn cm_fft_mixed_contract() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();

    let transforms = [
        AxisTransform::Rfft,
        AxisTransform::Fft,
        AxisTransform::R2r(AxisR2rKind::Fftw(R2rKind::DctII)),
    ];
    let plan = MixedR2cPlan::<f64, 3, 1>::from_shape(
        Arc::clone(&topology),
        [4, 5, 6],
        ExtraShape::scalar(),
        transforms,
    );
    assert!(
        plan.is_ok(),
        "CM_FFT_MIXED_CONTRACT: a real boundary at logical axis 0 must accept complex FFT and R2R stages on axes 1 and 2; got {:?}",
        plan.as_ref().err()
    );
    let plan = plan.unwrap();
    assert_eq!(plan.reduction_axis(), 0);
    assert_eq!(*plan.output_pencil().global_shape(), [3, 5, 6]);
    println!(
        "\nCM_FFT_MIXED_CASE=contract_rfft_axis0 rank={} size={}",
        topology.rank(),
        topology.communicator().size()
    );
}
