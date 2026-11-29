#![cfg(feature = "distributed")]

use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil};
use pencil_fft::{C2rPlan, Complex, R2cPlan};

#[test]
fn column_major_real_default_contract() {
    let universe = mpi::initialize().expect("MPI must not already be initialized");
    let world = universe.world();
    let result = {
        println!();
        println!(
            "CM_FFT_REAL_DEFAULT_CASE=default_minimum_axis rank={} size={}",
            world.rank(),
            world.size()
        );
        println!(
            "CM_FFT_REAL_CASE=default_minimum_axis rank={} size={}",
            world.rank(),
            world.size()
        );
        let size = usize::try_from(world.size()).unwrap();
        let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
        let plan =
            R2cPlan::<f64, 3, 1>::from_shape(topology.clone(), [9, 5, 7], ExtraShape::scalar())
                .expect("CM_FFT_REAL_CONTRACT: default real plan must accept a valid input");

        assert_eq!(
            plan.output_pencil().global_shape(),
            &[5, 5, 7],
            "CM_FFT_REAL_CONTRACT: default R2C must reduce the minimum selected logical axis (axis 0)"
        );

        // A standalone C2R starts from canonical complex storage, unlike paired
        // R2C.backward, which consumes the R2C plan's ordered route output.
        assert_eq!(
            plan.output_pencil()
                .permutation()
                .axes()
                .map(|axis| axis.index()),
            [2, 1, 0],
            "CM_FFT_REAL_CONTRACT: full selected forward route ends at its ordered output pencil"
        );
        let mut paired_spectrum = plan.allocate_output().unwrap();
        if let Some(dc) = paired_spectrum.get_global_mut(&[], [0, 0, 0]) {
            *dc = Complex::new(1.0, 0.0);
        }
        let paired_spectrum_before = paired_spectrum.as_slice().to_vec();
        let mut paired_real = plan.allocate_input().unwrap();
        let mut paired_workspace = plan.allocate_workspace().unwrap();
        plan.backward(&paired_spectrum, &mut paired_real, &mut paired_workspace)
            .expect("CM_FFT_REAL_CONTRACT: paired R2C backward must traverse its recorded route");
        assert_eq!(paired_spectrum.as_slice(), paired_spectrum_before);
        assert!(
            paired_real
                .as_slice()
                .iter()
                .all(|&value| (value - 1.0).abs() < 1e-12),
            "CM_FFT_REAL_CONTRACT: a unit DC coefficient independently yields a constant inverse"
        );

        let canonical_shape = [5, 5, 7];
        let standalone = C2rPlan::<f64, 3, 1>::from_shape(
            topology.clone(),
            canonical_shape,
            9,
            ExtraShape::scalar(),
        )
        .expect("CM_FFT_REAL_CONTRACT: standalone C2R must accept canonical input");
        assert_eq!(standalone.input_pencil().global_shape(), &canonical_shape);
        assert!(
            !plan.output_pencil().same_layout(standalone.input_pencil()),
            "CM_FFT_REAL_CONTRACT: paired R2C route input and standalone canonical C2R input are distinct layouts"
        );
        assert_eq!(
            standalone
                .input_pencil()
                .permutation()
                .axes()
                .map(|axis| axis.index()),
            [0, 1, 2],
            "CM_FFT_REAL_CONTRACT: from_shape C2R input uses identity memory order"
        );
        assert_eq!(
            standalone
                .input_pencil()
                .decomposition()
                .map(|axis| axis.index()),
            [2],
            "CM_FFT_REAL_CONTRACT: from_shape C2R input distributes over the trailing M axes"
        );

        let external_canonical = Pencil::new_default(topology.clone(), canonical_shape)
            .expect("CM_FFT_REAL_CONTRACT: independently built canonical pencil must construct");
        assert_eq!(
            external_canonical
                .permutation()
                .axes()
                .map(|axis| axis.index()),
            [0, 1, 2]
        );
        assert_eq!(
            external_canonical.decomposition().map(|axis| axis.index()),
            [2]
        );
        let from_pencil =
            C2rPlan::<f64, 3, 1>::from_pencil(external_canonical, 9, ExtraShape::scalar()).expect(
                "CM_FFT_REAL_CONTRACT: from_pencil must accept an external canonical pencil",
            );
        assert_eq!(from_pencil.input_pencil().global_shape(), &canonical_shape);
        assert_eq!(
            from_pencil
                .input_pencil()
                .permutation()
                .axes()
                .map(|axis| axis.index()),
            [0, 1, 2]
        );
        assert_eq!(
            from_pencil
                .input_pencil()
                .decomposition()
                .map(|axis| axis.index()),
            [2]
        );
        Ok::<(), Box<dyn std::error::Error>>(())
    };
    result.unwrap();
}
