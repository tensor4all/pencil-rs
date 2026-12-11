//! Unified-plan collections, driven from the same MPI process as the legacy
//! families. Values come from the matching single call, so the collection is
//! checked against the plan it wraps instead of a second oracle.

use std::{mem, sync::Arc, time::Duration};

use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::*;

const SHAPE: [usize; 2] = [4, 3];
const MEMBERS: usize = 3;

type ComplexPlan = MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>;
type RealPlan = MpiFftPlan<f64, f64, 2, 1>;
type R2cPlan = MpiFftPlan<f64, Complex<f64>, 2, 1>;
type C2rPlan = MpiFftPlan<Complex<f64>, f64, 2, 1>;

fn fill_complex(array: &mut [Complex<f64>], member: usize) {
    for (index, value) in array.iter_mut().enumerate() {
        *value = Complex::new(
            (index + 1 + member) as f64 / 3.0,
            (index as f64 - member as f64) / 5.0,
        );
    }
}

fn fill_real(array: &mut [f64], member: usize) {
    for (index, value) in array.iter_mut().enumerate() {
        *value = ((index + 2 * member) % 5) as f64 - 1.5;
    }
}

fn complex_arrays(
    pencil: &Arc<Pencil<2, 1>>,
    count: usize,
) -> Vec<PencilArray<Complex<f64>, 2, 1>> {
    (0..count)
        .map(|_| {
            PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), Complex::new(0.0, 0.0))
                .unwrap()
        })
        .collect()
}

fn real_arrays(pencil: &Arc<Pencil<2, 1>>, count: usize) -> Vec<PencilArray<f64, 2, 1>> {
    (0..count)
        .map(|_| PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), 0.0).unwrap())
        .collect()
}

fn complex_inputs(plan: &ComplexPlan) -> Vec<PencilArray<Complex<f64>, 2, 1>> {
    let mut arrays = complex_arrays(plan.input_pencil(), MEMBERS);
    for (member, array) in arrays.iter_mut().enumerate() {
        fill_complex(array.as_mut_slice(), member);
    }
    arrays
}

fn real_inputs(pencil: &Arc<Pencil<2, 1>>) -> Vec<PencilArray<f64, 2, 1>> {
    let mut arrays = real_arrays(pencil, MEMBERS);
    for (member, array) in arrays.iter_mut().enumerate() {
        fill_real(array.as_mut_slice(), member);
    }
    arrays
}

fn snapshot<T: Clone>(arrays: &[PencilArray<T, 2, 1>]) -> Vec<Vec<T>> {
    arrays.iter().map(|a| a.as_slice().to_vec()).collect()
}

/// The collection result must equal the single call it wraps, member by member.
/// Round trips match up to floating error instead of bit for bit.
fn assert_close(actual: &[PencilArray<f64, 2, 1>], expected: &[Vec<f64>], case: &str) {
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.as_slice().len(),
            expected.len(),
            "{case} member {index}"
        );
        for (actual, expected) in actual.as_slice().iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-10 * (1.0 + expected.abs()),
                "{case} member {index}: {actual} != {expected}"
            );
        }
    }
}

fn assert_same<T: PartialEq + std::fmt::Debug>(
    actual: &[PencilArray<T, 2, 1>],
    expected: &[PencilArray<T, 2, 1>],
) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.as_slice(), expected.as_slice(), "member {index}");
    }
}

fn c2c_plan(topology: &Arc<MpiTopology<1>>, layout: DistributedLayout) -> ComplexPlan {
    ComplexPlan::fftn(
        Pencil::new_default(Arc::clone(topology), SHAPE).unwrap(),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        layout,
    )
    .unwrap()
}

fn same_type_c2c(topology: &Arc<MpiTopology<1>>) {
    let plan = c2c_plan(topology, DistributedLayout::default());
    let sources = complex_inputs(&plan);
    let before = snapshot(&sources);
    let mut many = complex_arrays(plan.output_pencil(), MEMBERS);
    let mut singles = complex_arrays(plan.output_pencil(), MEMBERS);
    let mut workspace = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();

    for (source, single) in sources.iter().zip(singles.iter_mut()) {
        plan.forward_into(source, single, &mut workspace, &run)
            .unwrap();
    }
    let report = plan
        .forward_many_into(&sources, &mut many, &mut workspace, &run)
        .unwrap();
    assert_same(&many, &singles);
    assert!(report.timing.is_none(), "an untimed run reports no timing");
    assert_eq!(before, snapshot(&sources), "sources stay unchanged");

    // The timing of a successful collection is the sum of its members' slots,
    // and its total covers the collection's own agreement and preflights.
    let mut timed = MpiFftRunOptions::default();
    timed.timing = true;
    let mut member_slots = Vec::new();
    for (source, single) in sources.iter().zip(singles.iter_mut()) {
        let single = plan
            .forward_into(source, single, &mut workspace, &timed)
            .unwrap();
        member_slots.push(single.timing.unwrap());
    }
    let report = plan
        .forward_many_into(&sources, &mut many, &mut workspace, &timed)
        .unwrap();
    assert_same(&many, &singles);
    let timing = report.timing.expect("a timed collection reports timing");
    for (slot, timing) in timing.stages.iter().enumerate() {
        let fft_calls: u64 = member_slots
            .iter()
            .map(|member| member.stages[slot].fft_calls)
            .sum();
        assert_eq!(timing.fft_calls, fft_calls, "slot {slot} fft calls");
        let transition_calls: u64 = member_slots
            .iter()
            .map(|member| member.stages[slot].transition_calls)
            .sum();
        assert_eq!(
            timing.transition_calls, transition_calls,
            "slot {slot} transition calls"
        );
    }
    let slot_sum: Duration = timing.stages.iter().map(|slot| slot.total).sum();
    assert!(
        timing.total >= slot_sum,
        "the collection total covers every member slot"
    );

    // A rank-local run option is agreed, so this fails instead of half running.
    if topology.communicator().size() > 1 {
        let mismatched = if topology.rank() == 0 { run } else { timed };
        assert!(matches!(
            plan.forward_many_into(&sources, &mut many, &mut workspace, &mismatched),
            Err(CollectionError::HeaderMismatch)
        ));
    }

    // Overlap is a per-run option the collection keeps for every member, and
    // only a point-to-point route accepts it. The default layout is Alltoallv,
    // so it rejects the option with the first member's index instead.
    let mut overlapped = MpiFftRunOptions::default();
    overlapped.overlap = true;
    assert!(matches!(
        plan.forward_many_into(&sources, &mut many, &mut workspace, &overlapped),
        Err(CollectionError::Member {
            index: 0,
            error: MpiFftError::Unsupported(_)
        })
    ));

    let point_to_point = c2c_plan(
        topology,
        DistributedLayout {
            transpose_method: TransposeMethod::PointToPoint,
            permute_dims: false,
        },
    );
    let mut overlapped_many = complex_arrays(point_to_point.output_pencil(), MEMBERS);
    let mut overlapped_singles = complex_arrays(point_to_point.output_pencil(), MEMBERS);
    let mut point_workspace = point_to_point.allocate_workspace().unwrap();
    for (source, single) in sources.iter().zip(overlapped_singles.iter_mut()) {
        point_to_point
            .forward_into(source, single, &mut point_workspace, &run)
            .unwrap();
    }
    point_to_point
        .forward_many_into(
            &sources,
            &mut overlapped_many,
            &mut point_workspace,
            &overlapped,
        )
        .expect("point-to-point plans overlap a collection");
    assert_same(&overlapped_many, &overlapped_singles);
}

fn same_type_in_place(topology: &Arc<MpiTopology<1>>) {
    let plan = RealPlan::dhtn(
        Pencil::new_default(Arc::clone(topology), SHAPE).unwrap(),
        ExtraShape::scalar(),
        &DhtnOptions::default(),
        DistributedLayout::default(),
    )
    .unwrap();
    let mut carriers = (0..MEMBERS)
        .map(|_| plan.allocate_in_place().unwrap())
        .collect::<Vec<_>>();
    for (member, carrier) in carriers.iter_mut().enumerate() {
        fill_real(carrier.view_mut().unwrap().as_mut_slice(), member);
    }
    let mut singles = (0..MEMBERS)
        .map(|_| plan.allocate_in_place().unwrap())
        .collect::<Vec<_>>();
    for (member, single) in singles.iter_mut().enumerate() {
        fill_real(single.view_mut().unwrap().as_mut_slice(), member);
    }
    let mut workspace = plan.allocate_in_place_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    for single in singles.iter_mut() {
        plan.forward_in_place(single, &mut workspace, &run).unwrap();
    }
    plan.forward_many_in_place(&mut carriers, &mut workspace, &run)
        .unwrap();
    for (carrier, single) in carriers.iter().zip(singles.iter()) {
        assert_eq!(
            carrier.view().unwrap().as_slice(),
            single.view().unwrap().as_slice()
        );
    }
    // DHT is self-paired, so the inverse of the collection must match the
    // inverse of the single calls it wraps.
    for single in singles.iter_mut() {
        plan.inverse_in_place(single, &mut workspace, &run).unwrap();
    }
    plan.inverse_many_in_place(&mut carriers, &mut workspace, &run)
        .unwrap();
    for (carrier, single) in carriers.iter().zip(singles.iter()) {
        assert_eq!(
            carrier.view().unwrap().as_slice(),
            single.view().unwrap().as_slice()
        );
    }
}

fn real_families(topology: &Arc<MpiTopology<1>>) {
    let r2c = R2cPlan::rfftn(
        Pencil::new_default(Arc::clone(topology), SHAPE).unwrap(),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout::default(),
    )
    .unwrap();
    let real_sources = real_inputs(r2c.input_pencil());
    let before = snapshot(&real_sources);
    let mut spectra = complex_arrays(r2c.output_pencil(), MEMBERS);
    let mut single_spectra = complex_arrays(r2c.output_pencil(), MEMBERS);
    let mut real_destinations = real_arrays(r2c.input_pencil(), MEMBERS);
    let mut workspace = r2c.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    for ((source, single), destination) in real_sources
        .iter()
        .zip(single_spectra.iter_mut())
        .zip(real_destinations.iter_mut())
    {
        r2c.forward_into(source, single, &mut workspace, &run)
            .unwrap();
        r2c.inverse_into(single, destination, &mut workspace, &run)
            .unwrap();
    }
    r2c.forward_many_into(&real_sources, &mut spectra, &mut workspace, &run)
        .unwrap();
    assert_same(&spectra, &single_spectra);
    assert_eq!(
        before,
        snapshot(&real_sources),
        "R2C sources stay unchanged"
    );
    assert_close(&real_destinations, &before, "R2C round trip");
    r2c.inverse_many_into(&spectra, &mut real_destinations, &mut workspace, &run)
        .unwrap();
    assert_close(&real_destinations, &before, "R2C collection round trip");

    // The standalone complex-to-real plan runs both directions out of place.
    let c2r = C2rPlan::irfftn(
        r2c.output_pencil().clone(),
        ExtraShape::scalar(),
        &FftnOptions::default().shape(Some(SHAPE.to_vec())),
        DistributedLayout::default(),
    )
    .unwrap();
    let inputs = snapshot(&spectra);
    let mut real_many = real_arrays(c2r.output_pencil(), MEMBERS);
    let mut real_singles = real_arrays(c2r.output_pencil(), MEMBERS);
    let mut complex_many = complex_arrays(c2r.input_pencil(), MEMBERS);
    let mut complex_singles = complex_arrays(c2r.input_pencil(), MEMBERS);
    let mut c2r_workspace = c2r.allocate_workspace().unwrap();
    for (spectrum, single) in spectra.iter().zip(real_singles.iter_mut()) {
        c2r.forward_into(spectrum, single, &mut c2r_workspace, &run)
            .unwrap();
    }
    for (real, single) in real_singles.iter().zip(complex_singles.iter_mut()) {
        c2r.inverse_into(real, single, &mut c2r_workspace, &run)
            .unwrap();
    }
    c2r.forward_many_into(&spectra, &mut real_many, &mut c2r_workspace, &run)
        .unwrap();
    assert_same(&real_many, &real_singles);
    c2r.inverse_many_into(&real_many, &mut complex_many, &mut c2r_workspace, &run)
        .unwrap();
    assert_same(&complex_many, &complex_singles);
    assert_eq!(inputs, snapshot(&spectra), "C2R spectra stay unchanged");

    // A non-real constrained bin is rejected at its own index on every rank,
    // before that member's real output is written.
    let mut bad = complex_arrays(c2r.input_pencil(), MEMBERS);
    for (member, spectrum) in bad.iter_mut().enumerate() {
        spectrum
            .as_mut_slice()
            .copy_from_slice(spectra[member].as_slice());
    }
    // The DC bin belongs to one rank only; the spectrum check agrees it across
    // all of them, so this rejection reaches every rank at the same index.
    if let Some(dc) = bad[1].get_global_mut(&[], [0, 0]) {
        *dc = Complex::new(1.0, 1.0e6);
    }
    let written = snapshot(&real_many);
    assert!(matches!(
        c2r.forward_many_into(&bad, &mut real_many, &mut c2r_workspace, &run),
        Err(CollectionError::Member {
            index: 1,
            error: MpiFftError::InvalidSpectrum
        })
    ));
    assert_eq!(
        written[..1],
        snapshot(&real_many)[..1],
        "members before the rejected index keep their output"
    );
}

/// The shared collection contract: empty, asymmetric, indexed preflight and
/// workspace rejection, all before the first write.
fn collection_errors(topology: &Arc<MpiTopology<1>>) {
    let plan = c2c_plan(topology, DistributedLayout::default());
    let sources = complex_inputs(&plan);
    let mut many = complex_arrays(plan.output_pencil(), MEMBERS);
    for (member, destination) in many.iter_mut().enumerate() {
        fill_complex(destination.as_mut_slice(), member);
    }
    let before = snapshot(&many);
    let mut workspace = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();

    let empty: &[PencilArray<Complex<f64>, 2, 1>] = &[];
    assert!(matches!(
        plan.forward_many_into(empty, &mut [], &mut workspace, &run),
        Err(CollectionError::Empty)
    ));
    assert!(matches!(
        plan.forward_many_into(&sources[..2], &mut many, &mut workspace, &run),
        Err(CollectionError::CountMismatch {
            sources: 2,
            destinations: 3
        })
    ));

    // A rejected member is agreed at its own index, and no member is written.
    let bad = PencilArray::from_elem(
        plan.output_pencil().clone(),
        ExtraShape::new(vec![3]).unwrap(),
        Complex::new(77.0, 0.0),
    )
    .unwrap();
    let good = mem::replace(&mut many[MEMBERS - 1], bad);
    assert!(matches!(
        plan.forward_many_into(&sources, &mut many, &mut workspace, &run),
        Err(CollectionError::Member {
            index: 2,
            error: MpiFftError::Fft(FftError::ExtraShapeMismatch)
        })
    ));
    assert_eq!(before[..MEMBERS - 1], snapshot(&many)[..MEMBERS - 1]);
    many[MEMBERS - 1] = good;

    // A workspace of another plan is rejected at the first member too.
    let foreign_plan = c2c_plan(topology, DistributedLayout::default());
    let mut foreign = foreign_plan.allocate_workspace().unwrap();
    assert!(matches!(
        plan.forward_many_into(&sources, &mut many, &mut foreign, &run),
        Err(CollectionError::Member {
            index: 0,
            error: MpiFftError::Fft(FftError::WorkspaceMismatch)
        })
    ));
    assert_eq!(before, snapshot(&many));

    // A one-member collection is still a collection.
    plan.forward_many_into(&sources[..1], &mut many[..1], &mut workspace, &run)
        .expect("a one-member collection runs");
}

pub(crate) fn run(topology: &Arc<MpiTopology<1>>) {
    same_type_c2c(topology);
    same_type_in_place(topology);
    real_families(topology);
    collection_errors(topology);
    println!(
        "COLLECTIONS_UNIFIED_OK rank={} size={}",
        topology.rank(),
        topology.communicator().size()
    );
}
