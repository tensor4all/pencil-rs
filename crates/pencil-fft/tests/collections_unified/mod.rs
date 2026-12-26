//! Check collections against the matching individual calls on the same plan.

#[path = "../support/array.rs"]
mod array;

use std::{mem, sync::Arc, time::Duration};

use array::elem_array;
use mpi::traits::*;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::*;

const SHAPE: [usize; 2] = [4, 3];
const MEMBERS: usize = 3;

type ComplexPlan = MpiFftPlan<Complex<f64>, Complex<f64>, 2, 1>;
type RealPlan = MpiFftPlan<f64, f64, 2, 1>;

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

fn arrays<T: Clone>(pencil: &Arc<Pencil<2, 1>>, zero: T) -> Vec<PencilArray<T, 2, 1>> {
    (0..MEMBERS)
        .map(|_| elem_array(pencil, &ExtraShape::scalar(), zero.clone(), "member"))
        .collect()
}

fn filled<T: Clone>(
    pencil: &Arc<Pencil<2, 1>>,
    zero: T,
    fill: impl Fn(&mut [T], usize),
) -> Vec<PencilArray<T, 2, 1>> {
    let mut members = arrays(pencil, zero);
    for (member, array) in members.iter_mut().enumerate() {
        fill(array.as_mut_slice(), member);
    }
    members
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

fn c2c_plan(
    topology: &Arc<MpiTopology<1>>,
    layout: DistributedLayout,
    engine: &mut CpuEngine,
) -> ComplexPlan {
    ComplexPlan::fftn(
        Pencil::new_default(Arc::clone(topology), SHAPE).unwrap(),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        layout,
        Ok(engine),
    )
    .unwrap()
}

fn same_type_c2c(topology: &Arc<MpiTopology<1>>, engine: &mut CpuEngine) {
    let plan = c2c_plan(topology, DistributedLayout::default(), engine);
    let sources = filled(plan.input_pencil(), Complex::new(0.0, 0.0), fill_complex);
    let before = snapshot(&sources);
    let mut workspace = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();

    macro_rules! check_many {
        ($plan:expr, $ws:expr, $s_opts:expr, $m_opts:expr, $engine:expr) => {{
            let zero = Complex::new(0.0, 0.0);
            let mut many = arrays($plan.output_pencil(), zero);
            let mut singles = arrays($plan.output_pencil(), zero);
            let s_rep: Vec<_> = sources
                .iter()
                .zip(&mut singles)
                .map(|(s, d)| $plan.forward_into(s, d, $ws, $s_opts, $engine).unwrap())
                .collect();
            let rep = $plan
                .forward_many_into(&sources, &mut many, $ws, $m_opts, $engine)
                .unwrap();
            assert_same(&many, &singles);
            (many, singles, s_rep, rep)
        }};
    }

    let (_, _, _, report) = check_many!(plan, &mut workspace, &run, &run, &mut *engine);
    assert!(report.timing.is_none(), "an untimed run reports no timing");
    assert_eq!(before, snapshot(&sources), "sources stay unchanged");

    // The timing of a successful collection is the sum of its members' slots,
    // and its total covers the collection's own agreement and preflights.
    let mut timed = MpiFftRunOptions::default();
    timed.timing = true;
    let (mut many, singles, member_reports, report) =
        check_many!(plan, &mut workspace, &timed, &timed, &mut *engine);
    let timing = report.timing.expect("a timed collection reports timing");
    let member_timings: Vec<_> = member_reports
        .iter()
        .map(|m| m.timing.as_ref().expect("a timed member reports timing"))
        .collect();
    for (slot, timing) in timing.stages.iter().enumerate() {
        let fft_calls: u64 = member_timings
            .iter()
            .map(|m| m.stages[slot].fft_calls)
            .sum();
        assert_eq!(timing.fft_calls, fft_calls, "slot {slot} fft calls");
        let transition_calls: u64 = member_timings
            .iter()
            .map(|m| m.stages[slot].transition_calls)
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

    let mut overlapped = MpiFftRunOptions::default();
    overlapped.overlap = true;
    if topology.communicator().size() > 1 {
        for option in [timed, overlapped] {
            let mismatched = if topology.rank() == 0 { run } else { option };
            assert!(matches!(
                plan.forward_many_into(&sources, &mut many, &mut workspace, &mismatched, engine),
                Err(CollectionError::HeaderMismatch)
            ));
            assert_same(&many, &singles);
        }
    }

    // The default Alltoallv layout rejects agreed overlap before execution.
    assert!(matches!(
        plan.forward_many_into(&sources, &mut many, &mut workspace, &overlapped, engine),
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
        engine,
    );
    let mut point_workspace = point_to_point.allocate_workspace().unwrap();
    check_many!(
        point_to_point,
        &mut point_workspace,
        &run,
        &overlapped,
        &mut *engine
    );
}

fn same_type_in_place(plan: RealPlan, engine: &mut CpuEngine) {
    let make_carriers = || {
        let mut members = (0..MEMBERS)
            .map(|_| plan.allocate_in_place().unwrap())
            .collect::<Vec<_>>();
        for (member, carrier) in members.iter_mut().enumerate() {
            fill_real(carrier.view_mut().unwrap().as_mut_slice(), member);
        }
        members
    };
    let assert_members_match =
        |carriers: &[pencil_fft::MpiFftInPlaceArray<f64, 2, 1>],
         singles: &[pencil_fft::MpiFftInPlaceArray<f64, 2, 1>]| {
            for (carrier, single) in carriers.iter().zip(singles.iter()) {
                assert_eq!(
                    carrier.view().unwrap().as_slice(),
                    single.view().unwrap().as_slice()
                );
            }
        };
    let mut carriers = make_carriers();
    let mut singles = make_carriers();
    let mut workspace = plan.allocate_in_place_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    for single in singles.iter_mut() {
        plan.forward_in_place(single, &mut workspace, &run, engine)
            .unwrap();
    }
    plan.forward_many_in_place(&mut carriers, &mut workspace, &run, engine)
        .unwrap();
    assert_members_match(&carriers, &singles);
    for single in singles.iter_mut() {
        plan.inverse_in_place(single, &mut workspace, &run, engine)
            .unwrap();
    }
    plan.inverse_many_in_place(&mut carriers, &mut workspace, &run, engine)
        .unwrap();
    assert_members_match(&carriers, &singles);
}

fn real_families(topology: &Arc<MpiTopology<1>>, engine: &mut CpuEngine) {
    let r2c = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Pencil::new_default(Arc::clone(topology), SHAPE).unwrap(),
        ExtraShape::scalar(),
        &FftnOptions::default(),
        DistributedLayout::default(),
        Ok(engine),
    )
    .unwrap();
    let real_sources = filled(r2c.input_pencil(), 0.0, fill_real);
    let before = snapshot(&real_sources);
    let mut spectra = arrays(r2c.output_pencil(), Complex::new(0.0, 0.0));
    let mut single_spectra = arrays(r2c.output_pencil(), Complex::new(0.0, 0.0));
    let mut real_destinations = arrays(r2c.input_pencil(), 0.0);
    let mut workspace = r2c.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();
    for ((source, single), destination) in real_sources
        .iter()
        .zip(single_spectra.iter_mut())
        .zip(real_destinations.iter_mut())
    {
        r2c.forward_into(source, single, &mut workspace, &run, engine)
            .unwrap();
        r2c.inverse_into(single, destination, &mut workspace, &run, engine)
            .unwrap();
    }
    r2c.forward_many_into(&real_sources, &mut spectra, &mut workspace, &run, engine)
        .unwrap();
    assert_same(&spectra, &single_spectra);
    assert_eq!(
        before,
        snapshot(&real_sources),
        "R2C sources stay unchanged"
    );
    assert_close(&real_destinations, &before, "R2C round trip");
    r2c.inverse_many_into(
        &spectra,
        &mut real_destinations,
        &mut workspace,
        &run,
        engine,
    )
    .unwrap();
    assert_close(&real_destinations, &before, "R2C collection round trip");

    // The standalone complex-to-real plan runs both directions out of place.
    let c2r = MpiFftPlan::<Complex<f64>, f64, 2, 1>::irfftn(
        r2c.output_pencil().clone(),
        ExtraShape::scalar(),
        &FftnOptions::default().shape(Some(SHAPE.to_vec())),
        DistributedLayout::default(),
        Ok(engine),
    )
    .unwrap();
    let inputs = snapshot(&spectra);
    let mut real_many = arrays(c2r.output_pencil(), 0.0);
    let mut real_singles = arrays(c2r.output_pencil(), 0.0);
    let mut complex_many = arrays(c2r.input_pencil(), Complex::new(0.0, 0.0));
    let mut complex_singles = arrays(c2r.input_pencil(), Complex::new(0.0, 0.0));
    let mut c2r_workspace = c2r.allocate_workspace().unwrap();
    for (spectrum, single) in spectra.iter().zip(real_singles.iter_mut()) {
        c2r.forward_into(spectrum, single, &mut c2r_workspace, &run, engine)
            .unwrap();
    }
    for (real, single) in real_singles.iter().zip(complex_singles.iter_mut()) {
        c2r.inverse_into(real, single, &mut c2r_workspace, &run, engine)
            .unwrap();
    }
    c2r.forward_many_into(&spectra, &mut real_many, &mut c2r_workspace, &run, engine)
        .unwrap();
    assert_same(&real_many, &real_singles);
    c2r.inverse_many_into(
        &real_many,
        &mut complex_many,
        &mut c2r_workspace,
        &run,
        engine,
    )
    .unwrap();
    assert_same(&complex_many, &complex_singles);
    assert_eq!(inputs, snapshot(&spectra), "C2R spectra stay unchanged");

    // A non-real constrained bin is rejected at its own index on every rank,
    // before that member's real output is written.
    let mut bad = arrays(c2r.input_pencil(), Complex::new(0.0, 0.0));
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
        c2r.forward_many_into(&bad, &mut real_many, &mut c2r_workspace, &run, engine),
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
fn collection_errors(topology: &Arc<MpiTopology<1>>, engine: &mut CpuEngine) {
    let plan = c2c_plan(topology, DistributedLayout::default(), engine);
    let sources = filled(plan.input_pencil(), Complex::new(0.0, 0.0), fill_complex);
    let mut many = filled(plan.output_pencil(), Complex::new(0.0, 0.0), fill_complex);
    let before = snapshot(&many);
    let mut workspace = plan.allocate_workspace().unwrap();
    let run = MpiFftRunOptions::default();

    let empty: &[PencilArray<Complex<f64>, 2, 1>] = &[];
    assert!(matches!(
        plan.forward_many_into(empty, &mut [], &mut workspace, &run, engine),
        Err(CollectionError::Empty)
    ));
    assert!(matches!(
        plan.forward_many_into(&sources[..2], &mut many, &mut workspace, &run, engine),
        Err(CollectionError::CountMismatch {
            sources: 2,
            destinations: 3
        })
    ));

    // A rejected member is agreed at its own index, and no member is written.
    let bad = elem_array(
        plan.output_pencil(),
        &ExtraShape::new(vec![3]).unwrap(),
        Complex::new(77.0, 0.0),
        "bad member",
    );
    let good = mem::replace(&mut many[MEMBERS - 1], bad);
    assert!(matches!(
        plan.forward_many_into(&sources, &mut many, &mut workspace, &run, engine),
        Err(CollectionError::Member {
            index: 2,
            error: MpiFftError::Fft(FftError::ExtraShapeMismatch)
        })
    ));
    assert_eq!(before[..MEMBERS - 1], snapshot(&many)[..MEMBERS - 1]);
    many[MEMBERS - 1] = good;

    // A workspace of another plan is rejected at the first member too.
    let foreign_plan = c2c_plan(topology, DistributedLayout::default(), engine);
    let mut foreign = foreign_plan.allocate_workspace().unwrap();
    assert!(matches!(
        plan.forward_many_into(&sources, &mut many, &mut foreign, &run, engine),
        Err(CollectionError::Member {
            index: 0,
            error: MpiFftError::Fft(FftError::WorkspaceMismatch)
        })
    ));
    assert_eq!(before, snapshot(&many));

    // A one-member collection is still a collection.
    plan.forward_many_into(&sources[..1], &mut many[..1], &mut workspace, &run, engine)
        .expect("a one-member collection runs");
}

pub(crate) fn run(topology: &Arc<MpiTopology<1>>) {
    let mut engine = CpuEngine::serial();
    same_type_c2c(topology, &mut engine);
    let input = Pencil::new_default(Arc::clone(topology), SHAPE).unwrap();
    let layout = DistributedLayout::default();
    let dht = RealPlan::dhtn(
        Arc::clone(&input),
        ExtraShape::scalar(),
        &DhtnOptions::default(),
        layout,
        Ok(&mut engine),
    )
    .unwrap();
    same_type_in_place(dht, &mut engine);
    let r2r = RealPlan::r2rn(
        input,
        ExtraShape::scalar(),
        &R2rnOptions::default(),
        layout,
        Ok(&mut engine),
    )
    .unwrap();
    same_type_in_place(r2r, &mut engine);
    real_families(topology, &mut engine);
    collection_errors(topology, &mut engine);
    println!(
        "COLLECTIONS_UNIFIED_OK rank={} size={}",
        topology.rank(),
        topology.communicator().size()
    );
}
