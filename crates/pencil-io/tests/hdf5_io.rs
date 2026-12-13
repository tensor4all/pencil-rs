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

#[path = "support/hdf5_v4.rs"]
mod hdf5_v4;
mod support;
use support::{
    cleanup_owned_temp_dir, owned_temp_dir, reset_file, root_read, root_status,
    run_decomposition_mismatch_scenario, run_scalar_case,
};

const COMMIT_MARKER: u64 = 0x434f_4d4d_4954_5445;
const INCOMPLETE_MARKER: u64 = 0x494e_434f_4d50_4c45;

#[repr(C)]
#[derive(Clone, Copy, H5Type)]
struct WrongCompound {
    r: f32,
    j: f32,
}

fn h5<T>(result: hdf5_metno::Result<T>) -> Result<T, String> {
    result.map_err(|error| error.to_string())
}

fn replace_u64_attr(
    dataset: &hdf5_metno::Dataset,
    name: &str,
    values: &[u64],
) -> Result<(), String> {
    let _ = dataset.delete_attr(name);
    if values.len() == 1 {
        let attr = h5(dataset.new_attr::<u64>().create(name))?;
        h5(attr.as_writer().write_scalar(&values[0]))
    } else {
        let attr = h5(dataset.new_attr::<u64>().shape(values.len()).create(name))?;
        h5(attr.as_writer().write_raw(values))
    }
}

fn write_protocol_attrs(
    dataset: &hdf5_metno::Dataset,
    size: usize,
    type_code: u64,
    width: u64,
    extra: &[u64],
    global: &[u64],
) -> Result<(), String> {
    replace_u64_attr(dataset, "pencil_io_version", &[4])?;
    replace_u64_attr(dataset, "pencil_io_commit", &[COMMIT_MARKER])?;
    replace_u64_attr(dataset, "pencil_io_n", &[2])?;
    replace_u64_attr(dataset, "pencil_io_type", &[type_code])?;
    replace_u64_attr(dataset, "pencil_io_width", &[width])?;
    replace_u64_attr(dataset, "pencil_io_extra_rank", &[extra.len() as u64])?;
    if !extra.is_empty() {
        replace_u64_attr(dataset, "pencil_io_extra_shape", extra)?;
    }
    replace_u64_attr(dataset, "pencil_io_global_shape", global)?;
    replace_u64_attr(dataset, "pencil_io_writer_grid", &[size as u64, 1])?;
    replace_u64_attr(dataset, "pencil_io_writer_permutation", &[1, 0])
}

#[allow(clippy::too_many_arguments)]
fn recreate_dataset(
    path: &Path,
    size: usize,
    shape: &[usize],
    kind: DatasetKind,
    type_code: u64,
    width: u64,
    extra: &[u64],
    global: &[u64],
) -> Result<(), String> {
    let file = h5(File::open_rw(path))?;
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
    write_protocol_attrs(&dataset, size, type_code, width, extra, global)?;
    h5(file.flush())?;
    h5(file.close())
}

#[derive(Clone, Copy)]
enum DatasetKind {
    I32,
    F64,
    WrongCompound,
}

fn prepare_case<C, F>(world: &C, baseline: &Path, case: &Path, mutate: F)
where
    C: CommunicatorCollectives,
    F: FnOnce(&Path) -> Result<(), String>,
{
    root_status(world, || {
        std::fs::copy(baseline, case).map_err(|error| error.to_string())?;
        mutate(case)
    });
    world.barrier();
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
    let mut all_ok = 0;
    world.all_reduce_into(
        &i32::from(ok),
        &mut all_ok,
        mpi::collective::SystemOperation::min(),
    );
    assert_eq!(all_ok, 1, "unexpected HDF5 result: {read:?}");
    world.barrier();
}

fn record_issue143<C: mpi::collective::CommunicatorCollectives>(
    world: &C,
    failures: &mut Vec<String>,
    name: &str,
    ok: bool,
    detail: &str,
) {
    if !ok {
        eprintln!("issue143 {name} rank={}: {detail}", world.rank());
    }
    let local_ok = i32::from(ok);
    let mut all_ok = 0;
    world.all_reduce_into(
        &local_ok,
        &mut all_ok,
        mpi::collective::SystemOperation::min(),
    );
    if world.rank() == 0 {
        eprintln!(
            "issue143 {name}: {}",
            if all_ok == 1 { "PASS" } else { "FAIL" }
        );
    }
    if all_ok == 0 {
        failures.push(name.to_owned());
    }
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
    record_issue143(
        world,
        &mut failures,
        "rank32_write_read_control",
        rank32_write.is_ok()
            && rank32_read.is_ok()
            && rank32_destination.as_slice() == rank32_source.as_slice(),
        &format!("write={rank32_write:?} read={rank32_read:?}"),
    );

    let default_path = directory.join("issue143-rank33-default.h5");
    reset_file(world, &default_path);
    let result = write_hdf5(&default_path, rank33_source.view());
    world.barrier();
    let absent = if world.rank() == 0 {
        default_path
            .try_exists()
            .map(|exists| !exists)
            .unwrap_or(false)
    } else {
        true
    };
    record_issue143(
        world,
        &mut failures,
        "rank33_default_write_preflight_no_file",
        matches!(&result, Err(IoError::SizeLimit { what: "HDF5 rank" })) && absent,
        &format!("{result:?} file_absent={absent}"),
    );

    let unchunked_path = directory.join("issue143-rank33-unchunked.h5");
    reset_file(world, &unchunked_path);
    let unchunked = Hdf5WriteOptions::default().mode(MpiIoMode::Collective);
    let result = write_hdf5_with_options(&unchunked_path, rank33_source.view(), &unchunked);
    world.barrier();
    let absent = if world.rank() == 0 {
        unchunked_path
            .try_exists()
            .map(|exists| !exists)
            .unwrap_or(false)
    } else {
        true
    };
    record_issue143(
        world,
        &mut failures,
        "rank33_unchunked_write_preflight_no_file",
        matches!(&result, Err(IoError::SizeLimit { what: "HDF5 rank" })) && absent,
        &format!("{result:?} file_absent={absent}"),
    );

    let read_path = directory.join("issue143-rank33-read.h5");
    reset_file(world, &read_path);
    let valid_pencil = Pencil::<2, 1>::new(topology.clone(), [size, 1], [0]).unwrap();
    let valid_source = PencilArray::from_elem(valid_pencil, ExtraShape::scalar(), 23i32).unwrap();
    write_hdf5(&read_path, valid_source.view()).unwrap();
    world.barrier();
    let mut destination =
        PencilArray::from_elem(rank33_pencil.clone(), extra.clone(), -77i32).unwrap();
    let before = destination.as_slice().to_vec();
    let result = read_hdf5(&read_path, destination.view_mut());
    record_issue143(
        world,
        &mut failures,
        "rank33_read_preflight_before_dataset_open",
        matches!(&result, Err(IoError::SizeLimit { what: "HDF5 rank" }))
            && destination.as_slice() == before.as_slice(),
        &format!(
            "{result:?} destination_unchanged={}",
            destination.as_slice() == before
        ),
    );

    let session_path = directory.join("issue143-rank33-session.h5");
    reset_file(world, &session_path);
    let comm = topology.communicator();
    let mut session =
        Hdf5FileSession::create(&session_path, comm, &MpiIoOptions::default()).unwrap();
    let result = session.write("rank33", rank33_source.view(), &Hdf5WriteOptions::default());
    record_issue143(
        world,
        &mut failures,
        "rank33_session_write_preflight",
        matches!(
            &result,
            Err(Hdf5SessionError::Io(IoError::SizeLimit {
                what: "HDF5 rank"
            }))
        ),
        &format!("{result:?}"),
    );
    let empty = session.catalog().is_ok_and(|entries| entries.is_empty());
    record_issue143(
        world,
        &mut failures,
        "rank33_session_no_dataset_or_poison",
        empty,
        &format!("catalog_empty={empty}"),
    );
    let recovery_pencil = Pencil::<2, 1>::new(topology.clone(), [size, 1], [0]).unwrap();
    let recovery_source =
        PencilArray::from_elem(recovery_pencil, ExtraShape::scalar(), 31i32).unwrap();
    let recovery = session.write(
        "recovery",
        recovery_source.view(),
        &Hdf5WriteOptions::default(),
    );
    record_issue143(
        world,
        &mut failures,
        "rank33_session_valid_write_recovery",
        recovery.is_ok(),
        &format!("{recovery:?}"),
    );
    let recovered_catalog = session.catalog().is_ok_and(|entries| entries.len() == 1);
    record_issue143(
        world,
        &mut failures,
        "rank33_session_recovery_catalog",
        recovered_catalog,
        &format!("one_dataset={recovered_catalog}"),
    );
    let closed = session.close();
    record_issue143(
        world,
        &mut failures,
        "rank33_session_close",
        closed.is_ok(),
        &format!("{closed:?}"),
    );
    failures
}

fn all_ranks<C: CommunicatorCollectives>(world: &C, ok: bool) -> bool {
    let mut all_ok = 0;
    world.all_reduce_into(
        &i32::from(ok),
        &mut all_ok,
        mpi::collective::SystemOperation::min(),
    );
    all_ok == 1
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
    let mut all_ok = 0;
    world.all_reduce_into(
        &i32::from(local),
        &mut all_ok,
        mpi::collective::SystemOperation::min(),
    );
    if all_ok != 1 {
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
    let prepared = if world.rank() == 0 {
        hdf5_v4::observe_single(path).and_then(|text| {
            let len = i32::try_from(text.len()).map_err(|error| error.to_string())?;
            Ok((text.into_bytes(), len))
        })
    } else {
        Ok((Vec::new(), 0))
    };
    let mut all_ok = 0;
    world.all_reduce_into(
        &i32::from(prepared.is_ok()),
        &mut all_ok,
        mpi::collective::SystemOperation::min(),
    );
    if all_ok != 1 {
        return Err(prepared
            .err()
            .unwrap_or_else(|| "peer root observation failed".to_owned()));
    }
    let (mut bytes, mut len) = prepared.unwrap_or_default();
    world.process_at_rank(0).broadcast_into(&mut len);
    bytes.resize(len as usize, 0);
    world.process_at_rank(0).broadcast_into(&mut bytes[..]);
    String::from_utf8(bytes).map_err(|error| error.to_string())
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
        let writer_topology = writer_topology
            .as_ref()
            .map_err(|error| error.to_string())?;
        let writer_pencil = Pencil::<3, 3>::new_permuted(
            writer_topology.clone(),
            [2, 3, 5],
            [2, 0, 1],
            AxisPermutation::new([2, 0, 1]).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let extra = ExtraShape::new([4, 7]).map_err(|error| error.to_string())?;
        let mut source = PencilArray::from_elem(writer_pencil, extra, 0i32)
            .map_err(|error| error.to_string())?;
        let mut view = source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for e0 in 0..4 {
            for e1 in 0..7 {
                for z in 0..ranges[2].len() {
                    for y in 0..ranges[1].len() {
                        for x in 0..ranges[0].len() {
                            let global_x = ranges[0].start + x;
                            let global_y = ranges[1].start + y;
                            let global_z = ranges[2].start + z;
                            let slot = view
                                .get_local_mut(&[e0, e1], [x, y, z])
                                .ok_or_else(|| "v4 writer local index".to_owned())?;
                            *slot = hdf5_v4::tag_n3(e0, e1, global_x, global_y, global_z);
                        }
                    }
                }
            }
        }
        Ok(source)
    })();
    if !all_ranks(world, prepared.is_ok()) {
        return Err(match prepared {
            Ok(_) => "peer v4 writer preparation failed".to_owned(),
            Err(error) => error,
        });
    }
    let source = prepared?;
    let options = Hdf5WriteOptions::default().chunks(vec![1, 3, 2, 4, 5]);
    let write = write_hdf5_with_options(&path, source.view(), &options);
    let write_ok = write.is_ok();
    if !all_ranks(world, write_ok) {
        return Err(format!("v4 geometry write failed: {write:?}"));
    }
    world.barrier();
    let actual = root_v4_observation(world, &path)?;
    let expected = hdf5_v4::expected_single(&[2, 3, 5], &[4, 7], &[1, 3, 2, 4, 5]);
    if actual != expected {
        return Ok(Some(actual));
    }

    root_status(world, || {
        let file = h5(File::open(&path))?;
        let dataset = h5(file.dataset("/pencil_io_v4/data"))?;
        let (dims, maxdims) = hdf5_v4::native_shape(&dataset)?;
        if dims != [7, 4, 5, 3, 2] {
            return Err("v4 native dims".to_owned());
        }
        if maxdims.as_slice() != [Some(7usize), Some(4), Some(5), Some(3), Some(2)].as_slice() {
            return Err("v4 native maxdims".to_owned());
        }
        let native_chunks = hdf5_v4::dataset_chunks(&dataset)?;
        if native_chunks != Some(vec![5, 4, 2, 3, 1]) {
            return Err("v4 native chunks".to_owned());
        }
        let global = h5(dataset.attr("pencil_io_global_shape"))?
            .read_raw::<u64>()
            .map_err(|error| error.to_string())?;
        let extra = h5(dataset.attr("pencil_io_extra_shape"))?
            .read_raw::<u64>()
            .map_err(|error| error.to_string())?;
        if global.as_slice() != [2u64, 3, 5].as_slice() || extra.as_slice() != [4u64, 7].as_slice()
        {
            return Err("v4 logical attributes".to_owned());
        }
        let raw = h5(dataset.read_raw::<i32>())?;
        if raw.len() != 4 * 7 * 2 * 3 * 5 {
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
            && entries.first().is_some_and(|info| {
                info.global_shape() == [2u64, 3, 5].as_slice()
                    && info.extra_shape() == [4u64, 7].as_slice()
            })
    });
    if !all_ranks(world, catalog_ok) {
        return Err(format!("v4 catalog: {catalog:?}"));
    }

    let reader_topology =
        MpiTopology::<3>::new(world, [size, 1, 1]).map_err(|error| error.to_string());
    let reader_prepared = (|| -> Result<PencilArray<i32, 3, 3>, String> {
        let reader_topology = reader_topology
            .as_ref()
            .map_err(|error| error.to_string())?;
        let reader_pencil = Pencil::<3, 3>::new_permuted(
            reader_topology.clone(),
            [2, 3, 5],
            [0, 1, 2],
            AxisPermutation::new([1, 2, 0]).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let extra = ExtraShape::new([4, 7]).map_err(|error| error.to_string())?;
        PencilArray::from_elem(reader_pencil, extra, -1).map_err(|error| error.to_string())
    })();
    if !all_ranks(world, reader_prepared.is_ok()) {
        return Err(match reader_prepared {
            Ok(_) => "peer v4 reader preparation failed".to_owned(),
            Err(error) => error,
        });
    }
    let mut destination = reader_prepared?;
    let read = read_hdf5(&path, destination.view_mut());
    let mut values_ok = read.is_ok();
    if values_ok {
        let ranges = destination.pencil().local_ranges().clone();
        for e0 in 0..4 {
            for e1 in 0..7 {
                for z in 0..ranges[2].len() {
                    for y in 0..ranges[1].len() {
                        for x in 0..ranges[0].len() {
                            let global_x = ranges[0].start + x;
                            let global_y = ranges[1].start + y;
                            let global_z = ranges[2].start + z;
                            values_ok &= destination.view().get_local(&[e0, e1], [x, y, z])
                                == Some(&hdf5_v4::tag_n3(e0, e1, global_x, global_y, global_z));
                        }
                    }
                }
            }
        }
    }
    if !all_ranks(world, values_ok) {
        return Err("v4 reader coordinates".to_owned());
    }

    let mut serial = vec![-1i32; 4 * 7 * 2 * 3 * 5];
    root_status(world, || {
        read_hdf5_serial::<_, i32>(&path, &[2, 3, 5], &[4, 7], &mut serial)
            .map_err(|error| error.to_string())?;
        let mut index = 0usize;
        for e1 in 0..7 {
            for e0 in 0..4 {
                for z in 0..5 {
                    for y in 0..3 {
                        for x in 0..2 {
                            if serial.get(index) != Some(&hdf5_v4::tag_n3(e0, e1, x, y, z)) {
                                return Err(format!("v4 serial payload index {index}"));
                            }
                            index += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    });
    world.barrier();

    let serial_path = directory.join("v4-geometry-serial.h5");
    root_status(world, || {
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
        write_hdf5_serial::<_, i32>(&serial_path, &[2, 3, 5], &[4, 7], &values)
            .map_err(|error| error.to_string())
    });
    world.barrier();
    let serial_topology =
        MpiTopology::<3>::new(world, [size, 1, 1]).map_err(|error| error.to_string());
    let serial_prepared = (|| -> Result<PencilArray<i32, 3, 3>, String> {
        let reader_topology = serial_topology
            .as_ref()
            .map_err(|error| error.to_string())?;
        let reader_pencil = Pencil::<3, 3>::new_permuted(
            reader_topology.clone(),
            [2, 3, 5],
            [0, 1, 2],
            AxisPermutation::new([1, 2, 0]).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let extra = ExtraShape::new([4, 7]).map_err(|error| error.to_string())?;
        PencilArray::from_elem(reader_pencil, extra, -2).map_err(|error| error.to_string())
    })();
    if !all_ranks(world, serial_prepared.is_ok()) {
        return Err(match serial_prepared {
            Ok(_) => "peer serial reader preparation failed".to_owned(),
            Err(error) => error,
        });
    }
    let mut serial_destination = serial_prepared?;
    let serial_read = read_hdf5(&serial_path, serial_destination.view_mut());
    let mut serial_ok = serial_read.is_ok();
    if serial_ok {
        let ranges = serial_destination.pencil().local_ranges().clone();
        for e0 in 0..4 {
            for e1 in 0..7 {
                for z in 0..ranges[2].len() {
                    for y in 0..ranges[1].len() {
                        for x in 0..ranges[0].len() {
                            let global_x = ranges[0].start + x;
                            let global_y = ranges[1].start + y;
                            let global_z = ranges[2].start + z;
                            serial_ok &= serial_destination.view().get_local(&[e0, e1], [x, y, z])
                                == Some(&hdf5_v4::tag_n3(e0, e1, global_x, global_y, global_z));
                        }
                    }
                }
            }
        }
    }
    if !all_ranks(world, serial_ok) {
        return Err("serial-to-parallel reader coordinates".to_owned());
    }
    Ok(None)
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
        prepare_case(&world, &baseline_path, &case_path, |case| {
            recreate_dataset(
                case,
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
        assert_eq!(huge[0].scalar_type(), ScalarType::F64);
        assert_eq!(huge[0].global_shape(), &huge_global);
        assert_eq!(huge[0].extra_shape(), &[]);
        world.barrier();
    }

    // The same metadata with a different on-disk extent must reach the dataset
    // shape check rather than failing the earlier byte-count validation.
    prepare_case(&world, &baseline_path, &case_path, |case| {
        recreate_dataset(
            case,
            size,
            &[0, 0],
            DatasetKind::F64,
            ScalarType::F64.code(),
            8,
            &[],
            &huge_global,
        )
    });
    let error = read_hdf5_catalog(&case_path, catalog_topology.communicator()).unwrap_err();
    assert!(matches!(
        error,
        CatalogError::Io(IoError::CollectivePrecondition {
            phase: "HDF5 catalog dataset shape"
        })
    ));
    world.barrier();

    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        h5(dataset.delete_attr("pencil_io_width"))?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "missing HDF5 attribute"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        h5(dataset.delete_attr("pencil_io_type"))?;
        let attr = h5(dataset.new_attr::<u32>().create("pencil_io_type"))?;
        h5(attr.as_writer().write_scalar(&5u32))?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "HDF5 attribute type or shape"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_width", &[4, 4])?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "HDF5 attribute type or shape"
            }
        )
    });

    for version in [1u64, 2, 3] {
        prepare_case(&world, &baseline_path, &case_path, |case| {
            let file = h5(File::open_rw(case))?;
            let dataset =
                h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
            replace_u64_attr(&dataset, "pencil_io_version", &[version])?;
            h5(file.flush())?;
            h5(file.close())
        });
        assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
            matches!(
                error,
                IoError::MetadataMismatch {
                    field: "version, rank, or type"
                }
            )
        });
        let catalog = read_hdf5_catalog(&case_path, catalog_topology.communicator());
        let catalog_ok = matches!(
            &catalog,
            Err(CatalogError::Io(IoError::CollectivePrecondition {
                phase: "HDF5 catalog metadata"
            }))
        );
        let catalog_all_ok = all_ranks(&world, catalog_ok);
        assert!(
            catalog_all_ok,
            "old leaf version {version} catalog: {catalog:?}"
        );
    }

    // The parallel catalog validates the scalar descriptor in its own agreed
    // phase before the general metadata agreement; the session keeps its own
    // combined "session catalog scalar metadata" phase.
    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_type", &[99])?;
        h5(file.flush())?;
        h5(file.close())
    });
    let scalar_error = read_hdf5_catalog(&case_path, catalog_topology.communicator()).unwrap_err();
    assert!(matches!(
        scalar_error,
        CatalogError::Io(IoError::CollectivePrecondition {
            phase: "HDF5 catalog scalar type"
        })
    ));
    world.barrier();

    // A retired scalar code is intact metadata about a type this version no
    // longer reads, so both paths name the code instead of calling the file
    // malformed, and the destination stays untouched.
    for code in [1u64, 2, 3, 4, 6, 8] {
        prepare_case(&world, &baseline_path, &case_path, |case| {
            let file = h5(File::open_rw(case))?;
            let dataset =
                h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
            replace_u64_attr(&dataset, "pencil_io_type", &[code])?;
            h5(file.flush())?;
            h5(file.close())
        });
        assert_hdf5_failure(
            &world,
            &case_path,
            &mut destination,
            |error| matches!(error, IoError::UnsupportedScalar { code: found } if *found == code),
        );
        let catalog = read_hdf5_catalog(&case_path, catalog_topology.communicator());
        assert!(
            matches!(
                &catalog,
                Err(CatalogError::Io(IoError::UnsupportedScalar { code: found }))
                    if *found == code
            ),
            "retired catalog code {code}: {catalog:?}"
        );
    }

    // Old namespaces are strict rejections even when their dataset metadata is
    // otherwise v4-valid; the destination stays untouched.
    for (index, group) in ["pencil_io_v1", "pencil_io_v2", "pencil_io_v3"]
        .into_iter()
        .enumerate()
    {
        let old_path = directory.join(format!("old-namespace-{}.h5", index + 1));
        root_status(&world, || {
            std::fs::copy(&baseline_path, &old_path).map_err(|e| e.to_string())?;
            let file = h5(File::open_rw(&old_path))?;
            file.relink("pencil_io_v4", group)
                .map_err(|e| e.to_string())?;
            h5(file.close())
        });
        world.barrier();
        destination.as_mut_slice().fill(-111);
        let before = destination.as_slice().to_vec();
        let read = read_hdf5(&old_path, destination.view_mut());
        let read_ok = matches!(
            &read,
            Err(IoError::Native {
                operation: "HDF5 group open",
                ..
            })
        );
        let unchanged = destination.as_slice() == before.as_slice();
        let read_all_ok = all_ranks(&world, read_ok && unchanged);
        assert!(
            read_all_ok,
            "old namespace {group} read: read_ok={read_ok} unchanged={unchanged} result={read:?}"
        );
        let catalog = read_hdf5_catalog(&old_path, catalog_topology.communicator());
        let catalog_ok = matches!(
            &catalog,
            Err(CatalogError::Io(IoError::CollectivePrecondition {
                phase: "HDF5 catalog recognized group"
            }))
        );
        let catalog_all_ok = all_ranks(&world, catalog_ok);
        assert!(catalog_all_ok, "old namespace {group} catalog: {catalog:?}");
        world.barrier();
    }

    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_commit", &[7])?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "HDF5 commit marker"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_commit", &[INCOMPLETE_MARKER])?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(error, IoError::IncompleteFile)
    });

    // #180: an invalid scalar descriptor remains primary when the same file is
    // also uncommitted. The commit marker is checked by the same gate, but the
    // scalar metadata failure is the scalar-priority error on every rank.
    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_commit", &[INCOMPLETE_MARKER])?;
        replace_u64_attr(&dataset, "pencil_io_type", &[99])?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "version, rank, or type"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_global_shape", &[4, 4])?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "shape or writer provenance"
            }
        )
    });

    // The writer grid rank may not exceed the spatial rank.
    prepare_case(&world, &baseline_path, &case_path, |case| {
        let file = h5(File::open_rw(case))?;
        let dataset =
            h5(file.group("/pencil_io_v4")).and_then(|group| h5(group.dataset("data")))?;
        replace_u64_attr(&dataset, "pencil_io_writer_grid", &[1, 1, 1])?;
        h5(file.flush())?;
        h5(file.close())
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "shape or writer provenance"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |case| {
        recreate_dataset(
            case,
            size,
            &[2, 5, 4],
            DatasetKind::F64,
            5,
            4,
            &[2],
            &[4, 5],
        )
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "dataset datatype"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |case| {
        recreate_dataset(
            case,
            size,
            &[2, 5, 3],
            DatasetKind::I32,
            5,
            4,
            &[2],
            &[4, 5],
        )
    });
    assert_hdf5_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "dataset dimensions"
            }
        )
    });

    read_hdf5(&baseline_path, destination.view_mut()).unwrap();
    assert_i32_values(&destination);
    world.barrier();

    let complex_path = directory.join("complex-f32.h5");
    reset_file(&world, &complex_path);
    let complex_writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let complex_writer_pencil = Pencil::<2, 2>::new_permuted(
        complex_writer_topology,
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
    prepare_case(&world, &complex_baseline, &complex_case, |case| {
        recreate_dataset(
            case,
            size,
            &[5, 4],
            DatasetKind::WrongCompound,
            11,
            8,
            &[],
            &[4, 5],
        )
    });
    let complex_reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let complex_reader_pencil =
        Pencil::<2, 2>::new(complex_reader_topology, [4, 5], [1, 0]).unwrap();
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
    let zero_writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let zero_writer_pencil = Pencil::<2, 2>::new(zero_writer_topology, [4, 5], [0, 1]).unwrap();
    let zero_extra = ExtraShape::new([0]).unwrap();
    let zero_source = PencilArray::from_elem(zero_writer_pencil, zero_extra.clone(), 7i32).unwrap();
    write_hdf5(&zero_path, zero_source.view()).unwrap();
    world.barrier();
    let zero_reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let zero_reader_pencil = Pencil::<2, 2>::new(zero_reader_topology, [4, 5], [1, 0]).unwrap();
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

    macro_rules! scalar_case {
        ($name:literal, $ty:ty, $make:expr) => {
            run_scalar_case::<_, $ty, _>(
                &world,
                &directory,
                $name,
                $make,
                |path, view| {
                    write_hdf5(path, view).unwrap();
                    world.barrier();
                    root_status(&world, || {
                        let expected: Vec<$ty> = (0usize..5)
                            .flat_map(|y| (0usize..4).map(move |x| ($make)(x, y)))
                            .collect();
                        let mut serial = vec![($make)(9usize, 9usize); 20];
                        read_hdf5_serial(path, &[4, 5], &[], &mut serial)
                            .map_err(|e| e.to_string())?;
                        if serial != expected {
                            return Err(format!("parallel-to-serial {}", $name));
                        }
                        write_hdf5_serial(path.with_extension("serial.h5"), &[4, 5], &[], &expected)
                            .map_err(|e| e.to_string())
                    });
                },
                |path, view| read_hdf5(path.with_extension("serial.h5"), view).unwrap(),
            );
        };
    }
    scalar_case!("i32.h5", i32, |x, y| (x * 100 + y) as i32);
    scalar_case!("i64.h5", i64, |x, y| (x * 100 + y) as i64);
    scalar_case!("f32.h5", f32, |x, y| (x * 100 + y) as f32);
    scalar_case!("f64.h5", f64, |x, y| (x * 100 + y) as f64);
    scalar_case!("complex-f32.h5", Complex<f32>, |x, y| Complex::new(
        (x * 100 + y) as f32,
        (x as f32) - (y as f32),
    ));
    scalar_case!("complex-f64.h5", Complex<f64>, |x, y| Complex::new(
        (x * 100 + y) as f64,
        (x as f64) - (y as f64),
    ));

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

fn assert_i32_values(array: &PencilArray<i32, 2, 2>) {
    let view = array.view();
    let ranges = view.pencil().local_ranges().clone();
    for e in 0..2 {
        for x in 0..ranges[0].len() {
            for y in 0..ranges[1].len() {
                let global_x = ranges[0].start + x;
                let global_y = ranges[1].start + y;
                assert_eq!(
                    view.get_local(&[e], [x, y]),
                    Some(&((e * 1000 + global_x * 100 + global_y) as i32))
                );
            }
        }
    }
}
