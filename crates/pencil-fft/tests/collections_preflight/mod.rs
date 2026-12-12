use std::sync::Arc;

use mpi::traits::{Communicator, CommunicatorCollectives};
use pencil_array::{ArrayError, ExtraShape, MpiTopology, PencilArray};
use pencil_fft::{
    CollectionError, DhtPlan, DistributedLayout, FftError, R2rError, R2rKind, R2rPlan, R2rState,
    TransposeMethod,
};

fn indexed_origin_peer<E: std::fmt::Debug>(
    result: Result<(), CollectionError<E>>,
    rank: i32,
    expected: usize,
    origin_error: impl FnOnce(&E),
) {
    match (rank == 0, result.unwrap_err()) {
        (true, CollectionError::Member { index, error }) => {
            assert_eq!(index, expected);
            origin_error(&error);
        }
        (false, CollectionError::PeerPreflight { index }) => assert_eq!(index, expected),
        (is_origin, other) => panic!(
            "expected {} indexed preflight error on rank {rank}, got {other:?}",
            if is_origin {
                "origin Member"
            } else {
                "peer PeerPreflight"
            }
        ),
    }
}

pub(super) fn indexed_all_members<E: std::fmt::Debug>(
    result: Result<(), CollectionError<E>>,
    expected: usize,
    member_error: impl FnOnce(&E),
) {
    match result.unwrap_err() {
        CollectionError::Member { index, error } => {
            assert_eq!(index, expected);
            member_error(&error);
        }
        other => panic!("expected local indexed Member error on every rank, got {other:?}"),
    }
}

const SHAPE: [usize; 2] = [4, 3];
const EXTRA: [usize; 1] = [1];

fn mark_real_case(topology: &Arc<MpiTopology<1>>, case: &str) {
    println!();
    println!(
        "CM_FFT_REAL_CASE=collections_{case} rank={} size={}",
        topology.communicator().rank(),
        topology.communicator().size()
    );
}

fn layout() -> DistributedLayout {
    DistributedLayout {
        transpose_method: TransposeMethod::AllToAllv,
        permute_dims: false,
    }
}

fn r2r(topology: &Arc<MpiTopology<1>>, shape: [usize; 2]) -> R2rPlan<f64, 2, 1> {
    R2rPlan::from_shape_with_layout(
        Arc::clone(topology),
        shape,
        ExtraShape::new(EXTRA.to_vec()).unwrap(),
        [Some(R2rKind::DctII); 2],
        layout(),
    )
    .unwrap()
}

fn r2r32(topology: &Arc<MpiTopology<1>>) -> R2rPlan<f32, 2, 1> {
    R2rPlan::from_shape_with_layout(
        Arc::clone(topology),
        SHAPE,
        ExtraShape::new(EXTRA.to_vec()).unwrap(),
        [Some(R2rKind::DctII); 2],
        layout(),
    )
    .unwrap()
}

fn dht(topology: &Arc<MpiTopology<1>>, shape: [usize; 2]) -> DhtPlan<f64, 2, 1> {
    DhtPlan::from_shape_with_layout(
        Arc::clone(topology),
        shape,
        ExtraShape::new(EXTRA.to_vec()).unwrap(),
        layout(),
    )
    .unwrap()
}

fn fill_r(a: &mut PencilArray<f64, 2, 1>, value: f64) {
    let n = a.pencil().local_shape_logical();
    for i in 0..n[0] {
        for j in 0..n[1] {
            *a.get_local_mut(&[0], [i, j]).unwrap() = value + i as f64 + j as f64;
        }
    }
}

fn fill_q(a: &mut PencilArray<f32, 2, 1>, value: f32) {
    let n = a.pencil().local_shape_logical();
    for i in 0..n[0] {
        for j in 0..n[1] {
            *a.get_local_mut(&[0], [i, j]).unwrap() = value + i as f32 - j as f32;
        }
    }
}

fn cross_family_headers(topology: &Arc<MpiTopology<1>>) {
    let comm = topology.communicator();
    if comm.size() == 1 {
        mark_real_case(topology, "cross_family_headers");
        return;
    }
    let rank = comm.rank();
    let r = r2r(topology, SHAPE);
    let h = dht(topology, SHAPE);
    let mut rs = vec![r.allocate_input().unwrap()];
    fill_r(&mut rs[0], 3.0);
    let r_before = rs[0].as_slice().to_vec();
    let mut rd = vec![r.allocate_output().unwrap()];
    let mut rw = r.allocate_workspace().unwrap();
    let mut hs = vec![h.allocate_input().unwrap()];
    fill_r(&mut hs[0], 5.0);
    let h_before = hs[0].as_slice().to_vec();
    let mut hd = vec![h.allocate_output().unwrap()];
    let mut hw = h.allocate_workspace().unwrap();

    // Valid controls prove both family-specific layouts before mixing headers.
    r.forward_many(&rs, &mut rd, &mut rw).unwrap();
    h.forward_many(&hs, &mut hd, &mut hw).unwrap();
    assert_eq!(rs[0].as_slice(), r_before);
    assert_eq!(hs[0].as_slice(), h_before);
    rd[0].as_mut_slice().fill(17.0);
    hd[0].as_mut_slice().fill(23.0);
    let r_output_before = rd[0].as_slice().to_vec();
    let h_output_before = hd[0].as_slice().to_vec();
    let r_workspace_before = format!("{rw:?}");
    let h_workspace_before = format!("{hw:?}");
    if rank == 0 {
        assert!(matches!(
            r.forward_many(&rs, &mut rd, &mut rw),
            Err(CollectionError::HeaderMismatch)
        ));
    } else {
        assert!(matches!(
            h.forward_many(&hs, &mut hd, &mut hw),
            Err(CollectionError::HeaderMismatch)
        ));
    }
    assert_eq!(rs[0].as_slice(), r_before);
    assert_eq!(hs[0].as_slice(), h_before);
    assert_eq!(rd[0].as_slice(), r_output_before);
    assert_eq!(hd[0].as_slice(), h_output_before);
    assert_eq!(format!("{rw:?}"), r_workspace_before);
    assert_eq!(format!("{hw:?}"), h_workspace_before);
    mark_real_case(topology, "cross_family_headers");
}

fn empty_collection(topology: &Arc<MpiTopology<1>>) {
    let plan = r2r(topology, SHAPE);
    let mut control_source = vec![plan.allocate_input().unwrap()];
    fill_r(&mut control_source[0], 4.0);
    let control_before = control_source[0].as_slice().to_vec();
    let mut control_destination = vec![plan.allocate_output().unwrap()];
    let mut control_workspace = plan.allocate_workspace().unwrap();
    plan.forward_many(
        &control_source,
        &mut control_destination,
        &mut control_workspace,
    )
    .unwrap();
    assert_eq!(control_source[0].as_slice(), control_before);

    let empty_source: Vec<PencilArray<f64, 2, 1>> = Vec::new();
    let mut empty_destination: Vec<PencilArray<f64, 2, 1>> = Vec::new();
    let mut workspace = plan.allocate_workspace().unwrap();
    let workspace_before = format!("{workspace:?}");
    assert!(matches!(
        plan.forward_many(&empty_source, &mut empty_destination, &mut workspace),
        Err(CollectionError::Empty)
    ));
    assert!(empty_source.is_empty());
    assert!(empty_destination.is_empty());
    assert_eq!(format!("{workspace:?}"), workspace_before);

    let mut empty_arrays: Vec<pencil_fft::R2rInPlaceArray<f64, 2, 1>> = Vec::new();
    let mut in_place_workspace = plan.allocate_in_place_workspace().unwrap();
    let in_place_workspace_before = format!("{in_place_workspace:?}");
    assert!(matches!(
        plan.forward_many_in_place(&mut empty_arrays, &mut in_place_workspace),
        Err(CollectionError::Empty)
    ));
    assert!(empty_arrays.is_empty());
    assert_eq!(format!("{in_place_workspace:?}"), in_place_workspace_before);
    mark_real_case(topology, "real_empty_collection");
}

fn precision_header_mismatch(topology: &Arc<MpiTopology<1>>) {
    let comm = topology.communicator();
    if comm.size() == 1 {
        return;
    }
    let rank = comm.rank();
    let f32_plan = r2r32(topology);
    let f64_plan = r2r(topology, SHAPE);
    let mut f32_source = vec![f32_plan.allocate_input().unwrap()];
    fill_q(&mut f32_source[0], 2.0);
    let f32_source_before = f32_source[0].as_slice().to_vec();
    let mut f32_destination = vec![f32_plan.allocate_output().unwrap()];
    let mut f32_workspace = f32_plan.allocate_workspace().unwrap();
    let mut f64_source = vec![f64_plan.allocate_input().unwrap()];
    fill_r(&mut f64_source[0], 5.0);
    let f64_source_before = f64_source[0].as_slice().to_vec();
    let mut f64_destination = vec![f64_plan.allocate_output().unwrap()];
    let mut f64_workspace = f64_plan.allocate_workspace().unwrap();

    // Each precision succeeds with valid canonical input before its headers diverge.
    f32_plan
        .forward_many(&f32_source, &mut f32_destination, &mut f32_workspace)
        .unwrap();
    f64_plan
        .forward_many(&f64_source, &mut f64_destination, &mut f64_workspace)
        .unwrap();
    assert_eq!(f32_source[0].as_slice(), f32_source_before);
    assert_eq!(f64_source[0].as_slice(), f64_source_before);

    f32_destination[0].as_mut_slice().fill(19.0);
    f64_destination[0].as_mut_slice().fill(29.0);
    let f32_destination_before = f32_destination[0].as_slice().to_vec();
    let f64_destination_before = f64_destination[0].as_slice().to_vec();
    let f32_workspace_before = format!("{f32_workspace:?}");
    let f64_workspace_before = format!("{f64_workspace:?}");
    let result = if rank == 0 {
        f32_plan.forward_many(&f32_source, &mut f32_destination, &mut f32_workspace)
    } else {
        f64_plan.forward_many(&f64_source, &mut f64_destination, &mut f64_workspace)
    };
    assert!(
        matches!(result, Err(CollectionError::HeaderMismatch)),
        "expected f32/f64 R2R header mismatch on rank {rank}"
    );
    assert_eq!(f32_source[0].as_slice(), f32_source_before);
    assert_eq!(f64_source[0].as_slice(), f64_source_before);
    assert_eq!(f32_destination[0].as_slice(), f32_destination_before);
    assert_eq!(f64_destination[0].as_slice(), f64_destination_before);
    assert_eq!(format!("{f32_workspace:?}"), f32_workspace_before);
    assert_eq!(format!("{f64_workspace:?}"), f64_workspace_before);
    mark_real_case(topology, "precision_header_mismatch");
}

fn operation_mismatch(topology: &Arc<MpiTopology<1>>) {
    if topology.communicator().size() == 1 {
        return;
    }
    let plan = r2r(topology, SHAPE);
    let rank = topology.communicator().rank();
    let source = vec![plan.allocate_input().unwrap()];
    let mut destination = vec![plan.allocate_output().unwrap()];
    destination[0].as_mut_slice().fill(31.0);
    let before = destination[0].as_slice().to_vec();
    let source_before = source[0].as_slice().to_vec();
    let mut ws = plan.allocate_workspace().unwrap();
    let mut arrays = vec![plan.allocate_in_place().unwrap()];
    arrays[0].view_mut().unwrap().as_mut_slice().fill(3.0);
    let ip_before = arrays[0].view().unwrap().as_slice().to_vec();
    let mut ipws = plan.allocate_in_place_workspace().unwrap();
    let ws_before = format!("{ws:?}");
    let ipws_before = format!("{ipws:?}");
    if rank == 0 {
        assert!(matches!(
            plan.forward_many(&source, &mut destination, &mut ws),
            Err(CollectionError::HeaderMismatch)
        ));
    } else {
        assert!(matches!(
            plan.forward_many_in_place(&mut arrays, &mut ipws),
            Err(CollectionError::HeaderMismatch)
        ));
    }
    assert_eq!(before, destination[0].as_slice());
    assert_eq!(source_before, source[0].as_slice());
    assert_eq!(ip_before, arrays[0].view().unwrap().as_slice());
    assert_eq!(ws_before, format!("{ws:?}"));
    assert_eq!(ipws_before, format!("{ipws:?}"));
    // Coordinated retries reuse both workspaces, including each rejected one.
    plan.forward_many(&source, &mut destination, &mut ws)
        .unwrap();
    plan.forward_many_in_place(&mut arrays, &mut ipws).unwrap();
    mark_real_case(topology, "operation_mismatch");
}

fn descriptor_case(
    topology: &Arc<MpiTopology<1>>,
    baseline: R2rPlan<f64, 2, 1>,
    alternative: R2rPlan<f64, 2, 1>,
) {
    let plans = [baseline, alternative];
    let mut sources = plans.each_ref().map(|p| vec![p.allocate_input().unwrap()]);
    let mut destinations = plans.each_ref().map(|p| vec![p.allocate_output().unwrap()]);
    let mut workspaces = plans.each_ref().map(|p| p.allocate_workspace().unwrap());
    for i in 0..2 {
        fill_r(&mut sources[i][0], 3.0);
        destinations[i][0].as_mut_slice().fill(13.0);
    }
    let before_s = sources.each_ref().map(|s| s[0].as_slice().to_vec());
    let before_d = destinations.each_ref().map(|d| d[0].as_slice().to_vec());
    let selected = usize::from(topology.communicator().rank() != 0);
    let ws_before = format!("{:?}", workspaces[selected]);
    assert!(matches!(
        plans[selected].forward_many(
            &sources[selected],
            &mut destinations[selected],
            &mut workspaces[selected]
        ),
        Err(CollectionError::HeaderMismatch)
    ));
    assert_eq!(ws_before, format!("{:?}", workspaces[selected]));
    for i in 0..2 {
        assert_eq!(before_s[i], sources[i][0].as_slice());
        assert_eq!(before_d[i], destinations[i][0].as_slice());
        plans[i]
            .forward_many(&sources[i], &mut destinations[i], &mut workspaces[i])
            .unwrap();
    }
}

fn descriptor_mismatch(topology: &Arc<MpiTopology<1>>) {
    if topology.communicator().size() == 1 {
        return;
    }
    let make = |shape, plan_layout, kinds| {
        R2rPlan::<f64, 2, 1>::from_shape_with_layout(
            Arc::clone(topology),
            shape,
            ExtraShape::new(EXTRA.to_vec()).unwrap(),
            kinds,
            plan_layout,
        )
        .unwrap()
    };
    let dct2 = [Some(R2rKind::DctII); 2];
    let mixed = [Some(R2rKind::DctII), Some(R2rKind::DctIII)];
    // Construct both sides identically on every rank; only the plan used for
    // the collective is selected by rank.
    descriptor_case(
        topology,
        make(SHAPE, layout(), dct2),
        make(
            SHAPE,
            DistributedLayout {
                transpose_method: TransposeMethod::PointToPoint,
                ..layout()
            },
            dct2,
        ),
    );
    descriptor_case(
        topology,
        make(SHAPE, layout(), dct2),
        make(
            SHAPE,
            DistributedLayout {
                permute_dims: true,
                ..layout()
            },
            dct2,
        ),
    );
    descriptor_case(
        topology,
        make(SHAPE, layout(), dct2),
        make(SHAPE, layout(), mixed),
    );
    descriptor_case(
        topology,
        make(SHAPE, layout(), dct2),
        make([3, 4], layout(), dct2),
    );
    topology.communicator().barrier();
    mark_real_case(topology, "descriptor_mismatch");
}

macro_rules! peer_preflight_ip_family {
    ($topology:expr, $view:ident, $view_mut:ident, $good:expr, $foreign:expr, $array_error:pat, $workspace_error:pat) => {{
        let good = $good;
        let foreign = $foreign;
        let rank = $topology.communicator().rank();
        let mut arrays = vec![
            good.allocate_in_place().unwrap(),
            good.allocate_in_place().unwrap(),
        ];
        let old = if rank == 0 {
            std::mem::replace(&mut arrays[1], foreign.allocate_in_place().unwrap())
        } else {
            good.allocate_in_place().unwrap()
        };
        for array in &mut arrays {
            array.$view_mut().unwrap().as_mut_slice().fill(7.0);
        }
        let before = arrays
            .iter()
            .map(|a| a.$view().unwrap().as_slice().to_vec())
            .collect::<Vec<_>>();
        let mut ws = good.allocate_in_place_workspace().unwrap();
        let ws_before = format!("{ws:?}");
        indexed_origin_peer(
            good.forward_many_in_place(&mut arrays, &mut ws),
            rank,
            1,
            |error| assert!(matches!(error, $array_error)),
        );
        assert_eq!(ws_before, format!("{ws:?}"));
        assert_eq!(
            before,
            arrays
                .iter()
                .map(|a| a.$view().unwrap().as_slice().to_vec())
                .collect::<Vec<_>>()
        );
        arrays[1] = old;
        let mut bad_ws = if rank == 0 {
            foreign.allocate_in_place_workspace().unwrap()
        } else {
            good.allocate_in_place_workspace().unwrap()
        };
        let before = arrays
            .iter()
            .map(|a| a.$view().unwrap().as_slice().to_vec())
            .collect::<Vec<_>>();
        let ws_before = format!("{bad_ws:?}");
        indexed_origin_peer(
            good.forward_many_in_place(&mut arrays, &mut bad_ws),
            rank,
            0,
            |error| assert!(matches!(error, $workspace_error)),
        );
        assert_eq!(ws_before, format!("{bad_ws:?}"));
        assert_eq!(
            before,
            arrays
                .iter()
                .map(|a| a.$view().unwrap().as_slice().to_vec())
                .collect::<Vec<_>>()
        );
        good.forward_many_in_place(&mut arrays, &mut ws).unwrap();
        // Retry each rejected workspace with its owning plan, in identical order.
        let mut foreign_arrays = vec![foreign.allocate_in_place().unwrap()];
        let mut foreign_ws = foreign.allocate_in_place_workspace().unwrap();
        if rank == 0 {
            std::mem::swap(&mut bad_ws, &mut foreign_ws);
        }
        foreign
            .forward_many_in_place(&mut foreign_arrays, &mut foreign_ws)
            .unwrap();
        good.inverse_many_in_place(&mut arrays, &mut ws).unwrap();
        if rank != 0 {
            std::mem::swap(&mut bad_ws, &mut ws);
        }
        good.forward_many_in_place(&mut arrays, &mut ws).unwrap();
    }};
}

macro_rules! peer_preflight_family {
    ($topology:expr, $good:expr, $foreign:expr, $output_error:pat, $workspace_error:pat) => {{
        let good = $good;
        let foreign = $foreign;
        let rank = $topology.communicator().rank();
        let mut source = vec![
            good.allocate_input().unwrap(),
            good.allocate_input().unwrap(),
        ];
        for a in &mut source {
            a.as_mut_slice().fill(7.0);
        }
        let mut destination = vec![
            good.allocate_output().unwrap(),
            good.allocate_output().unwrap(),
        ];
        let source_before = source
            .iter()
            .map(|a| a.as_slice().to_vec())
            .collect::<Vec<_>>();
        let old = if rank == 0 {
            std::mem::replace(&mut destination[1], foreign.allocate_output().unwrap())
        } else {
            good.allocate_output().unwrap()
        };
        for a in &mut destination {
            a.as_mut_slice().fill(31.0);
        }
        let before = destination
            .iter()
            .map(|a| a.as_slice().to_vec())
            .collect::<Vec<_>>();
        let mut ws = good.allocate_workspace().unwrap();
        let ws_before = format!("{ws:?}");
        indexed_origin_peer(
            good.forward_many(&source, &mut destination, &mut ws),
            rank,
            1,
            |error| assert!(matches!(error, $output_error)),
        );
        assert_eq!(ws_before, format!("{ws:?}"));
        assert_eq!(
            before,
            destination
                .iter()
                .map(|a| a.as_slice().to_vec())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            source_before,
            source
                .iter()
                .map(|a| a.as_slice().to_vec())
                .collect::<Vec<_>>()
        );
        destination[1] = old;
        let mut bad_ws = if rank == 0 {
            foreign.allocate_workspace().unwrap()
        } else {
            good.allocate_workspace().unwrap()
        };
        let before = destination
            .iter()
            .map(|a| a.as_slice().to_vec())
            .collect::<Vec<_>>();
        let ws_before = format!("{bad_ws:?}");
        indexed_origin_peer(
            good.forward_many(&source, &mut destination, &mut bad_ws),
            rank,
            0,
            |error| assert!(matches!(error, $workspace_error)),
        );
        assert_eq!(ws_before, format!("{bad_ws:?}"));
        assert_eq!(
            before,
            destination
                .iter()
                .map(|a| a.as_slice().to_vec())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            source_before,
            source
                .iter()
                .map(|a| a.as_slice().to_vec())
                .collect::<Vec<_>>()
        );
        good.forward_many(&source, &mut destination, &mut ws)
            .unwrap();
        let foreign_source = vec![foreign.allocate_input().unwrap()];
        let mut foreign_destination = vec![foreign.allocate_output().unwrap()];
        let mut foreign_ws = foreign.allocate_workspace().unwrap();
        if rank == 0 {
            std::mem::swap(&mut bad_ws, &mut foreign_ws);
        }
        foreign
            .forward_many(&foreign_source, &mut foreign_destination, &mut foreign_ws)
            .unwrap();
        if rank != 0 {
            std::mem::swap(&mut bad_ws, &mut ws);
        }
        good.forward_many(&source, &mut destination, &mut ws)
            .unwrap();
    }};
}

fn peer_preflight_families(topology: &Arc<MpiTopology<1>>) {
    if topology.communicator().size() == 1 {
        mark_real_case(topology, "peer_preflight_families");
        return;
    }
    peer_preflight_family!(
        topology,
        r2r(topology, SHAPE),
        r2r(topology, [3, 4]),
        R2rError::Fft(FftError::OutputLayoutMismatch),
        R2rError::Fft(FftError::WorkspaceMismatch)
    );
    peer_preflight_family!(
        topology,
        dht(topology, SHAPE),
        dht(topology, [3, 4]),
        R2rError::Fft(FftError::OutputLayoutMismatch),
        R2rError::Fft(FftError::WorkspaceMismatch)
    );
    peer_preflight_ip_family!(
        topology,
        view,
        view_mut,
        r2r(topology, SHAPE),
        r2r(topology, [3, 4]),
        R2rError::Fft(FftError::Array(ArrayError::IncompatiblePencils)),
        R2rError::Fft(FftError::WorkspaceMismatch)
    );
    peer_preflight_ip_family!(
        topology,
        view,
        view_mut,
        dht(topology, SHAPE),
        dht(topology, [3, 4]),
        R2rError::Fft(FftError::Array(ArrayError::IncompatiblePencils)),
        R2rError::Fft(FftError::WorkspaceMismatch)
    );
    mark_real_case(topology, "peer_preflight_families");
}

pub fn run(topology: &Arc<MpiTopology<1>>) {
    peer_preflight_families(topology);
    empty_collection(topology);
    cross_family_headers(topology);
    operation_mismatch(topology);
    precision_header_mismatch(topology);
    descriptor_mismatch(topology);
    let plan = dht(topology, SHAPE);
    let mut arrays = vec![plan.allocate_in_place().unwrap()];
    arrays[0].view_mut().unwrap().as_mut_slice().fill(1.5);
    let mut workspace = plan.allocate_in_place_workspace().unwrap();
    plan.forward_many_in_place(&mut arrays, &mut workspace)
        .unwrap();
    assert_eq!(arrays[0].state(), R2rState::Output);
    topology.communicator().barrier();
    mark_real_case(topology, "real_preflight");
}
