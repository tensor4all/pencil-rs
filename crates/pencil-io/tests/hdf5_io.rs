#![cfg(feature = "parallel-hdf5")]

use std::path::Path;

use hdf5_metno::{File, H5Type};
use mpi::traits::*;
use num_complex::Complex;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    CatalogError, Hdf5FileSession, Hdf5SessionError, Hdf5WriteOptions, IoError, MpiIoMode,
    MpiIoOptions, ScalarType, read_hdf5, read_hdf5_catalog, read_hdf5_serial, write_hdf5,
    write_hdf5_serial, write_hdf5_with_options,
};

#[path = "support/hdf5_fixtures.rs"]
mod hdf5_fixtures;
#[path = "support/hdf5_v4.rs"]
mod hdf5_v4;
mod support;
use hdf5_fixtures::{h5, mutate_h5_copy, replace_u64_attr, write_v4_attrs};
use support::{
    all_ranks, assert_i32_values, cleanup_owned_temp_dir, owned_temp_dir, record_family_case,
    reset_file, root_absent, root_bytes, root_read, root_status,
    run_decomposition_mismatch_scenario, run_scalar_case,
};

include!("support/commit.rs");
const INCOMPLETE_MARKER: u64 = 0x494e_434f_4d50_4c45;

#[repr(C)]
#[derive(Clone, Copy, H5Type)]
struct WrongCompound {
    r: f32,
    j: f32,
}

#[derive(Clone, Copy)]
enum DatasetKind {
    I32,
    F64,
    WrongCompound,
}

#[allow(clippy::too_many_arguments)]
fn recreate_dataset(
    file: &File,
    size: usize,
    shape: &[usize],
    kind: DatasetKind,
    type_code: u64,
    width: u64,
    extra: &[u64],
    global: &[u64],
) -> Result<(), String> {
    let group = h5(file.group("/pencil_io_v4"))?;
    h5(group.unlink("data"))?;
    let dataset = match kind {
        DatasetKind::I32 => h5(group.new_dataset::<i32>().shape(shape).create("data"))?,
        DatasetKind::F64 => h5(group.new_dataset::<f64>().shape(shape).create("data"))?,
        DatasetKind::WrongCompound => h5(group
            .new_dataset::<WrongCompound>()
            .shape(shape)
            .create("data"))?,
    };
    write_v4_attrs(
        &dataset,
        COMMIT,
        2,
        type_code,
        width,
        extra,
        global,
        &[size as u64, 1],
        &[1, 0],
    )
}

fn prepare_leaf_case<C, F>(world: &C, baseline: &Path, case: &Path, mutate: F)
where
    C: CommunicatorCollectives,
    F: FnOnce(&hdf5_metno::Dataset) -> Result<(), String>,
{
    mutate_h5_copy(world, baseline, case, true, |file| {
        let ds = h5(file.dataset("/pencil_io_v4/data"))?;
        mutate(&ds)
    });
}

fn assert_hdf5_failure<C, F>(
    world: &C,
    path: &Path,
    destination: &mut PencilArray<i32, 2, 2>,
    expected: F,
) where
    C: Communicator + CommunicatorCollectives,
    F: Fn(&IoError) -> bool,
{
    let before = destination.as_slice().to_vec();
    let read = read_hdf5(path, destination.view_mut());
    let ok = match &read {
        Err(error) => expected(error) && destination.as_slice() == before.as_slice(),
        Ok(()) => false,
    };
    assert!(all_ranks(world, ok), "unexpected HDF5 result: {read:?}");
    world.barrier();
}

// N=32 spatial axes plus ExtraShape([1]) make the physical HDF5 dataspace
// rank 33 while each rank owns only one i32 element.
fn issue143_rank33_cases<
    C: mpi::traits::Communicator + mpi::collective::CommunicatorCollectives,
>(
    world: &C,
    directory: &Path,
) -> Vec<String> {
    let mut failures = Vec::new();
    let rec = |failures: &mut Vec<String>, name: &str, ok: bool, detail: String| {
        record_family_case(world, "issue143", failures, name, ok, &detail);
    };
    let is_rank_limit = |e: &IoError| matches!(e, IoError::SizeLimit { what: "HDF5 rank" });

    let size = usize::try_from(world.size()).unwrap();
    let topology = MpiTopology::<1>::new(world, [size]).unwrap();
    let global: [usize; 32] = std::array::from_fn(|axis| if axis == 0 { size } else { 1 });
    let rank33_pencil = Pencil::<32, 1>::new(topology.clone(), global, [0]).unwrap();
    let extra = ExtraShape::new([1]).unwrap();
    let rank33_source =
        PencilArray::from_elem(rank33_pencil.clone(), extra.clone(), 17i32).unwrap();
    assert_eq!(rank33_source.as_slice().len(), 1);

    let rank32_path = directory.join("issue143-rank32-control.h5");
    reset_file(world, &rank32_path);
    let rank32_source =
        PencilArray::from_elem(rank33_pencil.clone(), ExtraShape::scalar(), 13i32).unwrap();
    let rank32_write = write_hdf5(&rank32_path, rank32_source.view());
    world.barrier();
    let mut rank32_destination =
        PencilArray::from_elem(rank33_pencil.clone(), ExtraShape::scalar(), -1i32).unwrap();
    let rank32_read = read_hdf5(&rank32_path, rank32_destination.view_mut());
    rec(
        &mut failures,
        "rank32_write_read_control",
        rank32_write.is_ok()
            && rank32_read.is_ok()
            && rank32_destination.as_slice() == rank32_source.as_slice(),
        format!("write={rank32_write:?} read={rank32_read:?}"),
    );

    let unchunked = Hdf5WriteOptions::default().mode(MpiIoMode::Collective);
    for (file, label, opts) in [
        (
            "issue143-rank33-default.h5",
            "rank33_default_write_preflight_no_file",
            None,
        ),
        (
            "issue143-rank33-unchunked.h5",
            "rank33_unchunked_write_preflight_no_file",
            Some(&unchunked),
        ),
    ] {
        let p = directory.join(file);
        reset_file(world, &p);
        let result = match opts {
            Some(opts) => write_hdf5_with_options(&p, rank33_source.view(), opts),
            None => write_hdf5(&p, rank33_source.view()),
        };
        world.barrier();
        let absent = root_absent(world, &p);
        rec(
            &mut failures,
            label,
            result.as_ref().err().is_some_and(is_rank_limit) && absent,
            format!("{result:?} file_absent={absent}"),
        );
    }

    let read_path = directory.join("issue143-rank33-read.h5");
    reset_file(world, &read_path);
    let valid_pencil = Pencil::<2, 1>::new(topology.clone(), [size, 1], [0]).unwrap();
    let valid_source =
        PencilArray::from_elem(valid_pencil.clone(), ExtraShape::scalar(), 23i32).unwrap();
    write_hdf5(&read_path, valid_source.view()).unwrap();
    world.barrier();
    let mut destination = PencilArray::from_elem(rank33_pencil, extra, -77i32).unwrap();
    let before = destination.as_slice().to_vec();
    let result = read_hdf5(&read_path, destination.view_mut());
    rec(
        &mut failures,
        "rank33_read_preflight_before_dataset_open",
        result.as_ref().err().is_some_and(is_rank_limit) && destination.as_slice() == before,
        format!(
            "{result:?} destination_unchanged={}",
            destination.as_slice() == before
        ),
    );

    let session_path = directory.join("issue143-rank33-session.h5");
    reset_file(world, &session_path);
    let mut session = Hdf5FileSession::create(
        &session_path,
        topology.communicator(),
        &MpiIoOptions::default(),
    )
    .unwrap();
    let result = session.write("rank33", rank33_source.view(), &Hdf5WriteOptions::default());
    rec(
        &mut failures,
        "rank33_session_write_preflight",
        matches!(&result, Err(Hdf5SessionError::Io(e)) if is_rank_limit(e)),
        format!("{result:?}"),
    );
    let empty = session.catalog().is_ok_and(|entries| entries.is_empty());
    rec(
        &mut failures,
        "rank33_session_no_dataset_or_poison",
        empty,
        format!("catalog_empty={empty}"),
    );
    let recovery_source =
        PencilArray::from_elem(valid_pencil, ExtraShape::scalar(), 31i32).unwrap();
    let recovery = session.write(
        "recovery",
        recovery_source.view(),
        &Hdf5WriteOptions::default(),
    );
    rec(
        &mut failures,
        "rank33_session_valid_write_recovery",
        recovery.is_ok(),
        format!("{recovery:?}"),
    );
    let recovered_catalog = session.catalog().is_ok_and(|entries| entries.len() == 1);
    rec(
        &mut failures,
        "rank33_session_recovery_catalog",
        recovered_catalog,
        format!("one_dataset={recovered_catalog}"),
    );
    let closed = session.close();
    rec(
        &mut failures,
        "rank33_session_close",
        closed.is_ok(),
        format!("{closed:?}"),
    );
    failures
}

fn hdf5_launcher_environment_matches(
    launcher_rank: Result<String, std::env::VarError>,
    launcher_size: Result<String, std::env::VarError>,
    world_rank: i32,
    world_size: i32,
) -> bool {
    match (launcher_rank, launcher_size) {
        (Err(std::env::VarError::NotPresent), Err(std::env::VarError::NotPresent)) => true,
        (Ok(rank), Ok(size)) => rank
            .parse::<i32>()
            .ok()
            .zip(size.parse::<i32>().ok())
            .is_some_and(|(rank, size)| rank == world_rank && size == world_size),
        _ => false,
    }
}

#[test]
fn hdf5_launcher_environment_is_optional_but_validated() {
    use std::env::VarError;

    let cases = [
        (
            "両env無しを許容",
            Err(VarError::NotPresent),
            Err(VarError::NotPresent),
            2,
            4,
            true,
        ),
        ("正しい値の一致", Ok("2".into()), Ok("4".into()), 2, 4, true),
        (
            "rankのみ欠落",
            Err(VarError::NotPresent),
            Ok("4".into()),
            2,
            4,
            false,
        ),
        (
            "sizeのみ欠落",
            Ok("2".into()),
            Err(VarError::NotPresent),
            2,
            4,
            false,
        ),
        (
            "rankのparse不正",
            Ok("two".into()),
            Ok("4".into()),
            2,
            4,
            false,
        ),
        (
            "sizeのparse不正",
            Ok("2".into()),
            Ok("four".into()),
            2,
            4,
            false,
        ),
        ("rank不一致", Ok("1".into()), Ok("4".into()), 2, 4, false),
        ("size不一致", Ok("2".into()), Ok("3".into()), 2, 4, false),
        (
            "rankが非Unicode",
            Err(VarError::NotUnicode("rank".into())),
            Ok("4".into()),
            2,
            4,
            false,
        ),
    ];
    for (label, launcher_rank, launcher_size, world_rank, world_size, expected) in cases {
        assert_eq!(
            hdf5_launcher_environment_matches(launcher_rank, launcher_size, world_rank, world_size,),
            expected,
            "{label}"
        );
    }
}

fn hdf5_rank_size<C: Communicator + CommunicatorCollectives>(
    world: &C,
) -> Result<(i32, i32), String> {
    let rank = world.rank();
    let size = world.size();
    let local = hdf5_launcher_environment_matches(
        std::env::var("OMPI_COMM_WORLD_RANK"),
        std::env::var("OMPI_COMM_WORLD_SIZE"),
        rank,
        size,
    );
    if !all_ranks(world, local) {
        return Err(format!(
            "Open MPI world environment disagrees with Rust MPI rank={rank} size={size}"
        ));
    }
    Ok((rank, size))
}

fn root_v4_observation<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<String, String> {
    let bytes = root_bytes(world, || {
        hdf5_v4::observe_single(path).map(String::into_bytes)
    })?;
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

fn for_n3_local(
    ranges: &[std::ops::Range<usize>; 3],
    mut f: impl FnMut(usize, usize, [usize; 3], i32) -> Result<(), String>,
) -> Result<(), String> {
    for e0 in 0..4 {
        for e1 in 0..7 {
            for z in 0..ranges[2].len() {
                for y in 0..ranges[1].len() {
                    for x in 0..ranges[0].len() {
                        let tag = hdf5_v4::tag_n3(
                            e0,
                            e1,
                            ranges[0].start + x,
                            ranges[1].start + y,
                            ranges[2].start + z,
                        );
                        f(e0, e1, [x, y, z], tag)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn serial_n3_values() -> Vec<i32> {
    let mut values = Vec::with_capacity(4 * 7 * 2 * 3 * 5);
    for e1 in 0..7 {
        for e0 in 0..4 {
            for z in 0..5 {
                for y in 0..3 {
                    for x in 0..2 {
                        values.push(hdf5_v4::tag_n3(e0, e1, x, y, z));
                    }
                }
            }
        }
    }
    values
}

fn parallel_hdf5_v4_geometry(
    world: &mpi::topology::SimpleCommunicator,
    directory: &Path,
) -> Result<Option<String>, String> {
    let size = usize::try_from(world.size()).map_err(|error| error.to_string())?;
    let path = directory.join("v4-geometry.h5");
    // Keep the preparation Arc alive through the rank agreement even on a
    // local error path; only the library sees the clone.
    let writer_topology =
        MpiTopology::<3>::new(world, [size, 1, 1]).map_err(|error| error.to_string());
    let prepared = (|| -> Result<PencilArray<i32, 3, 3>, String> {
        let writer_topology = writer_topology.as_ref().map_err(|e| e.to_string())?;
        let writer_pencil = Pencil::<3, 3>::new_permuted(
            writer_topology.clone(),
            [2, 3, 5],
            [2, 0, 1],
            AxisPermutation::new([2, 0, 1]).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let extra = ExtraShape::new([4, 7]).map_err(|e| e.to_string())?;
        let mut source =
            PencilArray::from_elem(writer_pencil, extra, 0i32).map_err(|e| e.to_string())?;
        let mut view = source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for_n3_local(&ranges, |e0, e1, local, tag| {
            *view
                .get_local_mut(&[e0, e1], local)
                .ok_or("v4 writer local index")? = tag;
            Ok(())
        })?;
        Ok(source)
    })();
    if !all_ranks(world, prepared.is_ok()) {
        return Err(prepared
            .err()
            .unwrap_or_else(|| "peer v4 writer preparation failed".into()));
    }
    let source = prepared?;
    let options = Hdf5WriteOptions::default().chunks(vec![1, 3, 2, 4, 5]);
    let write = write_hdf5_with_options(&path, source.view(), &options);
    if !all_ranks(world, write.is_ok()) {
        return Err(format!("v4 geometry write failed: {write:?}"));
    }
    world.barrier();
    let actual = root_v4_observation(world, &path)?;
    if actual != hdf5_v4::expected_single(&[2, 3, 5], &[4, 7], &[1, 3, 2, 4, 5]) {
        return Ok(Some(actual));
    }

    let expected_cm = serial_n3_values();
    root_status(world, || {
        let file = h5(File::open(&path))?;
        let dataset = h5(file.dataset("/pencil_io_v4/data"))?;
        let (dims, maxdims) = hdf5_v4::native_shape(&dataset)?;
        if dims != [7, 4, 5, 3, 2] || maxdims != [Some(7), Some(4), Some(5), Some(3), Some(2)] {
            return Err("v4 native dims/maxdims".to_owned());
        }
        if hdf5_v4::dataset_chunks(&dataset)? != Some(vec![5, 4, 2, 3, 1]) {
            return Err("v4 native chunks".to_owned());
        }
        let global = h5(dataset
            .attr("pencil_io_global_shape")
            .and_then(|a| a.read_raw::<u64>()))?;
        let extra = h5(dataset
            .attr("pencil_io_extra_shape")
            .and_then(|a| a.read_raw::<u64>()))?;
        if global != [2, 3, 5] || extra != [4, 7] {
            return Err("v4 logical attributes".to_owned());
        }
        let raw = h5(dataset.read_raw::<i32>())?;
        if raw.len() != expected_cm.len() {
            return Err("v4 native payload length".to_owned());
        }
        for e0 in 0..4 {
            for e1 in 0..7 {
                for z in 0..5 {
                    for y in 0..3 {
                        for x in 0..2 {
                            let index = hdf5_v4::native_index_n3(e0, e1, x, y, z);
                            if raw.get(index) != Some(&hdf5_v4::tag_n3(e0, e1, x, y, z)) {
                                return Err(format!("v4 native payload index {index}"));
                            }
                        }
                    }
                }
            }
        }
        drop(dataset);
        h5(file.close())
    });
    world.barrier();

    let catalog = read_hdf5_catalog(&path, source.pencil().topology().communicator());
    let catalog_ok = catalog.as_ref().is_ok_and(|entries| {
        entries.len() == 1
            && entries[0].global_shape() == [2, 3, 5]
            && entries[0].extra_shape() == [4, 7]
    });
    if !all_ranks(world, catalog_ok) {
        return Err(format!("v4 catalog: {catalog:?}"));
    }

    read_v4_geometry(
        world,
        &path,
        size,
        -1,
        "peer v4 reader preparation failed",
        "v4 reader coordinates",
    )?;

    let mut serial = vec![-1i32; expected_cm.len()];
    root_status(world, || {
        read_hdf5_serial::<_, i32>(&path, &[2, 3, 5], &[4, 7], &mut serial)
            .map_err(|e| e.to_string())?;
        if let Some(i) = serial.iter().zip(&expected_cm).position(|(a, b)| a != b) {
            return Err(format!("v4 serial payload index {i}"));
        }
        Ok(())
    });
    world.barrier();

    let serial_path = directory.join("v4-geometry-serial.h5");
    root_status(world, || {
        write_hdf5_serial::<_, i32>(&serial_path, &[2, 3, 5], &[4, 7], &expected_cm)
            .map_err(|e| e.to_string())
    });
    world.barrier();
    read_v4_geometry(
        world,
        &serial_path,
        size,
        -2,
        "peer serial reader preparation failed",
        "serial-to-parallel reader coordinates",
    )?;
    Ok(None)
}

fn read_v4_geometry<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
    size: usize,
    fill: i32,
    peer_prep_error: &str,
    coord_error: &str,
) -> Result<(), String> {
    let reader_topology =
        MpiTopology::<3>::new(world, [size, 1, 1]).map_err(|error| error.to_string());
    let reader_prepared = (|| -> Result<PencilArray<i32, 3, 3>, String> {
        let reader_topology = reader_topology.as_ref().map_err(|e| e.to_string())?;
        let reader_pencil = Pencil::<3, 3>::new_permuted(
            reader_topology.clone(),
            [2, 3, 5],
            [0, 1, 2],
            AxisPermutation::new([1, 2, 0]).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let extra = ExtraShape::new([4, 7]).map_err(|e| e.to_string())?;
        PencilArray::from_elem(reader_pencil, extra, fill).map_err(|e| e.to_string())
    })();
    if !all_ranks(world, reader_prepared.is_ok()) {
        return Err(reader_prepared
            .err()
            .unwrap_or_else(|| peer_prep_error.to_owned()));
    }
    let mut destination = reader_prepared?;
    let read = read_hdf5(path, destination.view_mut());
    let ranges = destination.pencil().local_ranges().clone();
    let values_ok = read.is_ok()
        && for_n3_local(&ranges, |e0, e1, local, tag| {
            if destination.view().get_local(&[e0, e1], local) == Some(&tag) {
                Ok(())
            } else {
                Err(String::new())
            }
        })
        .is_ok();
    if !all_ranks(world, values_ok) {
        return Err(coord_error.to_owned());
    }
    Ok(())
}

#[test]
fn parallel_hdf5_preserves_logical_order_and_rejects_bad_files() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-hdf5-test");
    let v4_expected = hdf5_v4::expected_single(&[2, 3, 5], &[4, 7], &[1, 3, 2, 4, 5]);
    let (wire_rank, wire_size) = match hdf5_rank_size(&world) {
        Ok(values) => values,
        Err(error) => {
            cleanup_owned_temp_dir(&world, &directory);
            drop(world);
            drop(universe);
            panic!("HDF5 MPI environment setup failed: {error}");
        }
    };
    const OLD_WIRE: &str = "group:/pencil_io_v1,version:4,native:4,7,2,3,5,chunks:1,3,2,4,5";
    match parallel_hdf5_v4_geometry(&world, &directory) {
        Ok(Some(actual)) => {
            cleanup_owned_temp_dir(&world, &directory);
            drop(world);
            drop(universe);
            if wire_size == 4 && actual == OLD_WIRE {
                panic!(
                    "CM_PARALLEL_HDF5_V4 rank={wire_rank} size={wire_size} actual={actual} expected={v4_expected}"
                );
            }
            panic!(
                "HDF5 v4 geometry mismatch (noncanonical): actual={actual} expected={v4_expected}"
            );
        }
        Ok(None) => {}
        Err(error) => {
            cleanup_owned_temp_dir(&world, &directory);
            drop(world);
            drop(universe);
            panic!("HDF5 v4 geometry setup failed: {error}");
        }
    }

    let writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let writer_pencil = Pencil::<2, 2>::new_permuted(
        writer_topology,
        [4, 5],
        [0, 1],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let mut source = PencilArray::from_elem(writer_pencil, extra.clone(), -1i32).unwrap();
    {
        let mut view = source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for e in 0..2 {
            for x in 0..ranges[0].len() {
                for y in 0..ranges[1].len() {
                    let global_x = ranges[0].start + x;
                    let global_y = ranges[1].start + y;
                    *view.get_local_mut(&[e], [x, y]).unwrap() =
                        (e * 1000 + global_x * 100 + global_y) as i32;
                }
            }
        }
    }
    let path = directory.join("array.h5");
    write_hdf5(&path, source.view()).unwrap();
    world.barrier();

    root_status(&world, || {
        let file = h5(File::open(&path))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        if dataset.shape() != [2, 5, 4] {
            return Err("HDF5 native dims".to_owned());
        }
        let values = h5(dataset.read_raw::<i32>())?;
        let expected: Vec<_> = (0..2)
            .flat_map(|e| (0..5).flat_map(move |y| (0..4).map(move |x| e * 1000 + x * 100 + y)))
            .collect();
        if values != expected {
            return Err("HDF5 logical payload".to_owned());
        }
        drop(dataset);
        h5(file.close())?;
        let mut serial = vec![-1i32; expected.len()];
        read_hdf5_serial(&path, &[4, 5], &[2], &mut serial).map_err(|e| e.to_string())?;
        if serial != expected {
            return Err("parallel-to-serial batched payload".to_owned());
        }
        write_hdf5_serial(directory.join("array-serial.h5"), &[4, 5], &[2], &expected)
            .map_err(|e| e.to_string())
    });
    world.barrier();

    let before_existing = root_read(&world, &path);
    let existing_error = write_hdf5(&path, source.view()).expect_err("exclusive HDF5 write");
    assert!(matches!(
        existing_error,
        IoError::Native {
            operation: "H5Fcreate",
            ..
        }
    ));
    root_status(&world, || {
        let after = std::fs::read(&path).map_err(|error| error.to_string())?;
        if after != before_existing {
            return Err("existing HDF5 file changed".to_owned());
        }
        Ok(())
    });
    world.barrier();

    let reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let reader_pencil = Pencil::<2, 2>::new(reader_topology, [4, 5], [1, 0]).unwrap();
    let mut destination = PencilArray::from_elem(reader_pencil, extra, -777i32).unwrap();
    read_hdf5(&path, destination.view_mut()).unwrap();
    assert_i32_values(&destination);
    destination.as_mut_slice().fill(-111);
    read_hdf5(directory.join("array-serial.h5"), destination.view_mut()).unwrap();
    assert_i32_values(&destination);

    let missing_path = directory.join("missing.h5");
    reset_file(&world, &missing_path);
    let before_missing = destination.as_slice().to_vec();
    let missing_error =
        read_hdf5(&missing_path, destination.view_mut()).expect_err("missing HDF5 read");
    assert!(matches!(
        missing_error,
        IoError::Native {
            operation: "H5Fopen",
            ..
        }
    ));
    assert_eq!(destination.as_slice(), before_missing.as_slice());
    world.barrier();

    let baseline_path = directory.join("baseline.h5");
    root_status(&world, || {
        std::fs::copy(&path, &baseline_path)
            .map(|_| ())
            .map_err(|error| error.to_string())
    });
    world.barrier();
    let case_path = directory.join("case.h5");

    let huge_global = [1u64 << 61, 0];
    let catalog_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();

    // The catalog multiplies the shape product before the width, so a zero
    // extent after a huge axis is valid even though width * 2^61 overflows.
    // The axis itself only fits in a 64-bit usize.
    #[cfg(target_pointer_width = "64")]
    {
        mutate_h5_copy(&world, &baseline_path, &case_path, true, |f| {
            recreate_dataset(
                f,
                size,
                &[0, 1usize << 61],
                DatasetKind::F64,
                ScalarType::F64.code(),
                8,
                &[],
                &huge_global,
            )
        });
        let huge = read_hdf5_catalog(&case_path, catalog_topology.communicator()).unwrap();
        assert_eq!(
            (
                huge[0].scalar_type(),
                huge[0].global_shape(),
                huge[0].extra_shape()
            ),
            (ScalarType::F64, &huge_global[..], &[][..]),
        );
        world.barrier();
    }

    mutate_h5_copy(&world, &baseline_path, &case_path, true, |f| {
        recreate_dataset(
            f,
            size,
            &[0, 0],
            DatasetKind::F64,
            ScalarType::F64.code(),
            8,
            &[],
            &huge_global,
        )
    });
    assert!(matches!(
        read_hdf5_catalog(&case_path, catalog_topology.communicator()),
        Err(CatalogError::Io(IoError::CollectivePrecondition {
            phase: "HDF5 catalog dataset shape"
        }))
    ));
    world.barrier();

    let mismatch = |field: &'static str| move |error: &IoError| matches!(error, IoError::MetadataMismatch { field: found } if *found == field);
    let mut check_leaf = |mutate: &dyn Fn(&hdf5_metno::Dataset) -> Result<(), String>,
                          expected: &dyn Fn(&IoError) -> bool| {
        prepare_leaf_case(&world, &baseline_path, &case_path, mutate);
        assert_hdf5_failure(&world, &case_path, &mut destination, expected);
    };
    for (mutate, field) in [
        (
            (&|d: &hdf5_metno::Dataset| h5(d.delete_attr("pencil_io_width")))
                as &dyn Fn(&hdf5_metno::Dataset) -> Result<(), String>,
            "missing HDF5 attribute",
        ),
        (
            &|d| {
                h5(d.delete_attr("pencil_io_type"))?;
                h5(d.new_attr::<u32>().create("pencil_io_type"))
                    .and_then(|a| h5(a.as_writer().write_scalar(&5u32)))
            },
            "HDF5 attribute type or shape",
        ),
        (
            &|d| replace_u64_attr(d, "pencil_io_width", &[4, 4]),
            "HDF5 attribute type or shape",
        ),
        (
            &|d| {
                replace_u64_attr(d, "pencil_io_commit", &[INCOMPLETE_MARKER])?;
                replace_u64_attr(d, "pencil_io_type", &[99])
            },
            "version, rank, or type",
        ),
        (
            &|d| replace_u64_attr(d, "pencil_io_global_shape", &[4, 4]),
            "shape or writer provenance",
        ),
        (
            &|d| replace_u64_attr(d, "pencil_io_writer_grid", &[1, 1, 1]),
            "shape or writer provenance",
        ),
    ] {
        check_leaf(mutate, &mismatch(field));
    }
    check_leaf(&|d| replace_u64_attr(d, "pencil_io_commit", &[7]), &|e| {
        matches!(
            e,
            IoError::InvalidFile {
                reason: "HDF5 commit marker"
            }
        )
    });
    check_leaf(
        &|d| replace_u64_attr(d, "pencil_io_commit", &[INCOMPLETE_MARKER]),
        &|e| matches!(e, IoError::IncompleteFile),
    );

    for version in [1u64, 2, 3] {
        check_leaf(
            &|d| replace_u64_attr(d, "pencil_io_version", &[version]),
            &mismatch("version, rank, or type"),
        );
        let catalog = read_hdf5_catalog(&case_path, catalog_topology.communicator());
        assert!(
            all_ranks(
                &world,
                matches!(
                    &catalog,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "HDF5 catalog metadata"
                    }))
                )
            ),
            "old leaf version {version} catalog: {catalog:?}"
        );
    }

    prepare_leaf_case(&world, &baseline_path, &case_path, |dataset| {
        replace_u64_attr(dataset, "pencil_io_type", &[99])
    });
    assert!(matches!(
        read_hdf5_catalog(&case_path, catalog_topology.communicator()),
        Err(CatalogError::Io(IoError::CollectivePrecondition {
            phase: "HDF5 catalog scalar type"
        }))
    ));
    world.barrier();

    for code in [1u64, 2, 3, 4, 6, 8] {
        check_leaf(
            &|d| replace_u64_attr(d, "pencil_io_type", &[code]),
            &|e| matches!(e, IoError::UnsupportedScalar { code: found } if *found == code),
        );
        assert!(matches!(
            read_hdf5_catalog(&case_path, catalog_topology.communicator()),
            Err(CatalogError::Io(IoError::UnsupportedScalar { code: found })) if found == code
        ));
    }
    // A retired code in an older leaf fails scalar agreement instead of reporting the scalar.
    prepare_leaf_case(&world, &baseline_path, &case_path, |dataset| {
        replace_u64_attr(dataset, "pencil_io_version", &[3])?;
        replace_u64_attr(dataset, "pencil_io_type", &[8])
    });
    assert!(matches!(
        read_hdf5_catalog(&case_path, catalog_topology.communicator()),
        Err(CatalogError::Io(IoError::CollectivePrecondition {
            phase: "HDF5 catalog scalar type"
        }))
    ));
    world.barrier();

    for (index, group) in ["pencil_io_v1", "pencil_io_v2", "pencil_io_v3"]
        .into_iter()
        .enumerate()
    {
        let old_path = directory.join(format!("old-namespace-{}.h5", index + 1));
        mutate_h5_copy(&world, &baseline_path, &old_path, false, |f| {
            h5(f.relink("pencil_io_v4", group))
        });
        destination.as_mut_slice().fill(-111);
        assert_hdf5_failure(&world, &old_path, &mut destination, |error| {
            matches!(
                error,
                IoError::Native {
                    operation: "HDF5 group open",
                    ..
                }
            )
        });
        let catalog = read_hdf5_catalog(&old_path, catalog_topology.communicator());
        assert!(
            all_ranks(
                &world,
                matches!(
                    &catalog,
                    Err(CatalogError::Io(IoError::CollectivePrecondition {
                        phase: "HDF5 catalog recognized group"
                    }))
                )
            ),
            "old namespace {group} catalog: {catalog:?}"
        );
        world.barrier();
    }

    for (shape, kind, field) in [
        ([2, 5, 4], DatasetKind::F64, "dataset datatype"),
        ([2, 5, 3], DatasetKind::I32, "dataset dimensions"),
    ] {
        mutate_h5_copy(&world, &baseline_path, &case_path, true, |f| {
            recreate_dataset(f, size, &shape, kind, 5, 4, &[2], &[4, 5])
        });
        assert_hdf5_failure(&world, &case_path, &mut destination, mismatch(field));
    }

    read_hdf5(&baseline_path, destination.view_mut()).unwrap();
    assert_i32_values(&destination);
    world.barrier();

    let complex_path = directory.join("complex-f32.h5");
    reset_file(&world, &complex_path);
    let complex_writer_pencil = Pencil::<2, 2>::new_permuted(
        MpiTopology::<2>::new(&world, [size, 1]).unwrap(),
        [4, 5],
        [0, 1],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let complex_source = PencilArray::from_elem(
        complex_writer_pencil,
        ExtraShape::scalar(),
        Complex::new(1.0f32, 2.0),
    )
    .unwrap();
    write_hdf5(&complex_path, complex_source.view()).unwrap();
    world.barrier();
    let complex_baseline = directory.join("complex-baseline.h5");
    root_status(&world, || {
        std::fs::copy(&complex_path, &complex_baseline)
            .map(|_| ())
            .map_err(|error| error.to_string())
    });
    world.barrier();
    let complex_case = directory.join("complex-case.h5");
    mutate_h5_copy(&world, &complex_baseline, &complex_case, true, |f| {
        recreate_dataset(
            f,
            size,
            &[5, 4],
            DatasetKind::WrongCompound,
            11,
            8,
            &[],
            &[4, 5],
        )
    });
    let complex_reader_pencil = Pencil::<2, 2>::new(
        MpiTopology::<2>::new(&world, [1, size]).unwrap(),
        [4, 5],
        [1, 0],
    )
    .unwrap();
    let mut complex_destination = PencilArray::from_elem(
        complex_reader_pencil,
        ExtraShape::scalar(),
        Complex::new(-1.0f32, -1.0),
    )
    .unwrap();
    let before_complex = complex_destination.as_slice().to_vec();
    let complex_error = read_hdf5(&complex_case, complex_destination.view_mut())
        .expect_err("wrong HDF5 compound fields");
    assert!(matches!(
        complex_error,
        IoError::MetadataMismatch {
            field: "dataset datatype"
        }
    ));
    assert_eq!(complex_destination.as_slice(), before_complex.as_slice());
    world.barrier();
    read_hdf5(&complex_baseline, complex_destination.view_mut()).unwrap();
    world.barrier();

    let zero_path = directory.join("zero-extra.h5");
    reset_file(&world, &zero_path);
    let zero_writer_pencil = Pencil::<2, 2>::new(
        MpiTopology::<2>::new(&world, [size, 1]).unwrap(),
        [4, 5],
        [0, 1],
    )
    .unwrap();
    let zero_extra = ExtraShape::new([0]).unwrap();
    let zero_source = PencilArray::from_elem(zero_writer_pencil, zero_extra.clone(), 7i32).unwrap();
    write_hdf5(&zero_path, zero_source.view()).unwrap();
    world.barrier();
    let zero_reader_pencil = Pencil::<2, 2>::new(
        MpiTopology::<2>::new(&world, [1, size]).unwrap(),
        [4, 5],
        [1, 0],
    )
    .unwrap();
    let mut zero_destination =
        PencilArray::from_elem(zero_reader_pencil, zero_extra, -9i32).unwrap();
    read_hdf5(&zero_path, zero_destination.view_mut()).unwrap();
    assert!(zero_destination.as_slice().is_empty());
    world.barrier();
    let zero_serial = directory.join("zero-serial.h5");
    root_status(&world, || {
        read_hdf5_serial::<_, i32>(&zero_path, &[4, 5], &[0], &mut [])
            .map_err(|e| e.to_string())?;
        write_hdf5_serial::<_, i32>(&zero_serial, &[4, 5], &[0], &[]).map_err(|e| e.to_string())
    });
    read_hdf5(&zero_serial, zero_destination.view_mut()).unwrap();

    fn run_hdf5_scalar<T: pencil_io::IoElement + Clone + std::fmt::Debug + PartialEq>(
        world: &mpi::topology::SimpleCommunicator,
        directory: &Path,
        name: &str,
        make: fn(usize, usize) -> T,
    ) {
        run_scalar_case::<_, T, _>(
            world,
            directory,
            name,
            make,
            |path, view| {
                write_hdf5(path, view).unwrap();
                world.barrier();
                root_status(world, || {
                    let expected: Vec<T> = (0usize..5)
                        .flat_map(|y| (0usize..4).map(move |x| make(x, y)))
                        .collect();
                    let mut serial = vec![make(9, 9); 20];
                    read_hdf5_serial(path, &[4, 5], &[], &mut serial).map_err(|e| e.to_string())?;
                    if serial != expected {
                        return Err(format!("parallel-to-serial {name}"));
                    }
                    write_hdf5_serial(path.with_extension("serial.h5"), &[4, 5], &[], &expected)
                        .map_err(|e| e.to_string())
                });
            },
            |path, view| read_hdf5(path.with_extension("serial.h5"), view).unwrap(),
        );
    }
    run_hdf5_scalar(&world, &directory, "i32.h5", |x, y| (x * 100 + y) as i32);
    run_hdf5_scalar(&world, &directory, "i64.h5", |x, y| (x * 100 + y) as i64);
    run_hdf5_scalar(&world, &directory, "f32.h5", |x, y| (x * 100 + y) as f32);
    run_hdf5_scalar(&world, &directory, "f64.h5", |x, y| (x * 100 + y) as f64);
    run_hdf5_scalar(&world, &directory, "complex-f32.h5", |x, y| {
        Complex::new((x * 100 + y) as f32, (x as f32) - (y as f32))
    });
    run_hdf5_scalar(&world, &directory, "complex-f64.h5", |x, y| {
        Complex::new((x * 100 + y) as f64, (x as f64) - (y as f64))
    });

    let mut failures = issue38_decomposition_cases(&world, &directory);
    failures.extend(issue143_rank33_cases(&world, &directory));
    cleanup_owned_temp_dir(&world, &directory);
    if !failures.is_empty() {
        panic!("I/O regressions: {failures:?}");
    }
}

// Issue #38: the default parallel-HDF5 calls must reject a decomposition that
// differs between ranks, and the rejected call must not touch the file or
// destination.
fn issue38_decomposition_cases<C>(world: &C, directory: &Path) -> Vec<String>
where
    C: Communicator + CommunicatorCollectives,
{
    run_decomposition_mismatch_scenario(
        world,
        directory,
        "h5",
        "default_hdf5",
        |path, view| write_hdf5(path, view),
        |path, view| read_hdf5(path, view),
        |error| matches!(error, IoError::CollectiveDescriptorMismatch),
    )
}
