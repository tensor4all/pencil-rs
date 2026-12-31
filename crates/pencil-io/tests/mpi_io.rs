use std::path::Path;

use mpi::traits::*;
use num_complex::Complex;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    IoError, MpiIoMode, MpiIoOptions, read_mpi, read_mpi_with_options, write_mpi,
    write_mpi_with_options,
};

mod support;
use support::{
    all_ranks, assert_i32_values, cleanup_owned_temp_dir, owned_temp_dir, record_case, reset_file,
    root_absent, root_read, root_status, run_decomposition_mismatch_scenario, run_scalar_case,
};

fn checked_word_range(
    offset: usize,
    len: usize,
    prefix: &str,
) -> Result<std::ops::Range<usize>, String> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| format!("{prefix} offset overflow"))?;
    if end > len {
        return Err(format!("{prefix} offset {offset} outside file"));
    }
    Ok(offset..end)
}

fn patch_u64(bytes: &mut [u8], offset: usize, value: u64) -> Result<(), String> {
    let range = checked_word_range(offset, bytes.len(), "patch")?;
    bytes[range].copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let range = checked_word_range(offset, bytes.len(), "CM_IO_V4_header_field")?;
    Ok(u64::from_le_bytes(bytes[range].try_into().unwrap()))
}

fn verify_v4_image(
    bytes: &[u8],
    expected_header_len: u64,
    expected_payload: &[u8],
) -> Result<(), String> {
    if bytes.get(0..8) != Some(b"PENCILIO") {
        return Err("CM_IO_V4_magic".to_owned());
    }
    if read_u64_le(bytes, 8)? != 4 {
        return Err("CM_IO_V4_version".to_owned());
    }
    if read_u64_le(bytes, 24)? != 0x434f_4d4d_4954_5445u64 {
        return Err("CM_IO_V4_commit_marker".to_owned());
    }
    let header_len = read_u64_le(bytes, 16)?;
    if header_len != expected_header_len {
        return Err(format!(
            "CM_IO_V4_header_length actual={header_len} expected={expected_header_len}"
        ));
    }
    let payload_offset = read_u64_le(bytes, 64)?;
    if payload_offset != header_len {
        return Err(format!(
            "CM_IO_V4_payload_offset actual={payload_offset} expected={header_len}"
        ));
    }
    let payload_bytes = read_u64_le(bytes, 72)?;
    let exp_payload_bytes = expected_payload.len() as u64;
    if payload_bytes != exp_payload_bytes {
        return Err(format!(
            "CM_IO_V4_payload_bytes actual={payload_bytes} expected={exp_payload_bytes}"
        ));
    }
    let expected_file_len = header_len
        .checked_add(payload_bytes)
        .ok_or_else(|| "CM_IO_V4_file_length overflow".to_owned())?;
    if u64::try_from(bytes.len()).ok() != Some(expected_file_len) {
        return Err(format!(
            "CM_IO_V4_file_length actual={} expected={expected_file_len}",
            bytes.len()
        ));
    }
    let actual_payload = bytes
        .get(payload_offset as usize..)
        .ok_or_else(|| "CM_IO_V4_payload bounds".to_owned())?;
    if actual_payload != expected_payload {
        let first = actual_payload
            .iter()
            .zip(expected_payload)
            .position(|(a, b)| a != b);
        return Err(format!(
            "CM_IO_V4_payload first_byte={first:?} actual_len={} expected_len={}",
            actual_payload.len(),
            expected_payload.len()
        ));
    }
    Ok(())
}

fn volume_tag(x: usize, y: usize, z: usize, e0: usize, e1: usize) -> i32 {
    (x + 10 * y + 100 * z + 1000 * e0 + 10000 * e1) as i32
}

fn prepare_case<C, F>(world: &C, baseline: &Path, case: &Path, mutate: F)
where
    C: CommunicatorCollectives,
    F: FnOnce(&mut Vec<u8>) -> Result<(), String>,
{
    root_status(world, || {
        let mut bytes = std::fs::read(baseline).map_err(|error| error.to_string())?;
        mutate(&mut bytes)?;
        std::fs::write(case, bytes).map_err(|error| error.to_string())
    });
    world.barrier();
}

fn assert_mpi_failure<C, F>(
    world: &C,
    path: &Path,
    destination: &mut PencilArray<i32, 2, 2>,
    expected: F,
) where
    C: Communicator + CommunicatorCollectives,
    F: Fn(&IoError) -> bool,
{
    let before = destination.as_slice().to_vec();
    let error = read_mpi(path, destination.view_mut()).expect_err("read must fail");
    assert!(expected(&error), "unexpected MPI error: {error:?}");
    assert_eq!(destination.as_slice(), before.as_slice());
    world.barrier();
}

#[test]
fn mpi_io_preserves_logical_order_and_rejects_bad_files() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    let directory = owned_temp_dir(&world, "pencil-io-test");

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

    let oversized_path = std::path::PathBuf::from("p".repeat(100 * 1024));
    let oversized_write = write_mpi(&oversized_path, source.view());
    assert!(
        matches!(
            &oversized_write,
            Err(IoError::SizeLimit { what: "descriptor" })
        ),
        "oversized write path should fail descriptor preflight, got {oversized_write:?}"
    );
    let oversized_read = read_mpi(&oversized_path, source.view_mut());
    assert!(
        matches!(
            &oversized_read,
            Err(IoError::SizeLimit { what: "descriptor" })
        ),
        "oversized read path should fail descriptor preflight, got {oversized_read:?}"
    );

    let path = directory.join("array.pio");
    write_mpi(&path, source.view()).unwrap();
    world.barrier();

    let baseline = root_read(&world, &path);
    root_status(&world, || {
        let mut expected_payload = Vec::new();
        for e in 0_i32..2 {
            for y in 0_i32..5 {
                for x in 0_i32..4 {
                    expected_payload.extend_from_slice(&(e * 1000 + x * 100 + y).to_le_bytes());
                }
            }
        }
        verify_v4_image(&baseline, 152, &expected_payload)
    });
    world.barrier();

    let before_existing = root_read(&world, &path);
    let existing_error = write_mpi(&path, source.view()).expect_err("exclusive write must fail");
    assert!(matches!(
        existing_error,
        IoError::Mpi {
            operation: "MPI_File_open",
            ..
        }
    ));
    root_status(&world, || {
        let after = std::fs::read(&path).map_err(|error| error.to_string())?;
        if after != before_existing {
            return Err("existing MPI file changed".to_owned());
        }
        Ok(())
    });
    world.barrier();

    let reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let reader_pencil = Pencil::<2, 2>::new(reader_topology, [4, 5], [1, 0]).unwrap();
    let mut destination = PencilArray::from_elem(reader_pencil, extra, -777i32).unwrap();
    read_mpi(&path, destination.view_mut()).unwrap();
    assert_i32_values(&destination);

    // The v4 wire payload is logical column-major: spatial axis 0 is the
    // fastest, then the remaining spatial axes, then the extra axes.  Keep
    // the expected bytes independent of the production pack/layout helpers.
    let volume_path = directory.join("volume-cm-v4.pio");
    reset_file(&world, &volume_path);
    let volume_writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let volume_writer_pencil =
        Pencil::<3, 2>::new(volume_writer_topology, [2, 3, 5], [0, 1]).unwrap();
    let volume_extra = ExtraShape::new([2, 3]).unwrap();
    let mut volume_source =
        PencilArray::from_elem(volume_writer_pencil, volume_extra.clone(), -1i32).unwrap();
    {
        let mut view = volume_source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for e1 in 0..3 {
            for e0 in 0..2 {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        for z in 0..ranges[2].len() {
                            *view.get_local_mut(&[e0, e1], [x, y, z]).unwrap() = volume_tag(
                                ranges[0].start + x,
                                ranges[1].start + y,
                                ranges[2].start + z,
                                e0,
                                e1,
                            );
                        }
                    }
                }
            }
        }
    }
    write_mpi(&volume_path, volume_source.view()).unwrap();
    world.barrier();

    let volume_baseline = root_read(&world, &volume_path);
    root_status(&world, || {
        let mut expected_payload = Vec::new();
        for e1 in 0..3 {
            for e0 in 0..2 {
                for z in 0..5 {
                    for y in 0..3 {
                        for x in 0..2 {
                            expected_payload
                                .extend_from_slice(&volume_tag(x, y, z, e0, e1).to_le_bytes());
                        }
                    }
                }
            }
        }
        verify_v4_image(
            &volume_baseline,
            96 + 8 * (2 * 3 + 2 + 2),
            &expected_payload,
        )
    });
    world.barrier();

    let volume_reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let volume_reader_pencil = Pencil::<3, 2>::new_permuted(
        volume_reader_topology,
        [2, 3, 5],
        [2, 1],
        AxisPermutation::new([1, 2, 0]).unwrap(),
    )
    .unwrap();
    let mut volume_destination =
        PencilArray::from_elem(volume_reader_pencil, volume_extra, -777i32).unwrap();
    read_mpi(&volume_path, volume_destination.view_mut()).unwrap();
    {
        let view = volume_destination.view();
        let ranges = view.pencil().local_ranges().clone();
        let mut mismatch = None;
        'coordinates: for e1 in 0..3 {
            for e0 in 0..2 {
                for z in 0..ranges[2].len() {
                    for y in 0..ranges[1].len() {
                        for x in 0..ranges[0].len() {
                            let (gx, gy, gz) = (
                                ranges[0].start + x,
                                ranges[1].start + y,
                                ranges[2].start + z,
                            );
                            let expected = volume_tag(gx, gy, gz, e0, e1);
                            let actual = view.get_local(&[e0, e1], [x, y, z]);
                            if actual != Some(&expected) {
                                mismatch = Some(format!(
                                    "global=({gx},{gy},{gz},{e0},{e1}) expected={expected} actual={actual:?}"
                                ));
                                break 'coordinates;
                            }
                        }
                    }
                }
            }
        }
        if let Some(detail) = &mismatch {
            eprintln!("CM_IO_V4_coordinate rank={} {detail}", world.rank());
        }
        assert!(all_ranks(&world, mismatch.is_none()), "CM_IO_V4_coordinate");
    }
    world.barrier();

    let missing_path = directory.join("missing.pio");
    reset_file(&world, &missing_path);
    let before_missing = destination.as_slice().to_vec();
    let missing_error = read_mpi(&missing_path, destination.view_mut()).expect_err("missing read");
    assert!(matches!(
        missing_error,
        IoError::Mpi {
            operation: "MPI_File_open",
            ..
        }
    ));
    assert_eq!(destination.as_slice(), before_missing.as_slice());
    world.barrier();

    let baseline_path = directory.join("baseline.pio");
    root_status(&world, || {
        std::fs::write(&baseline_path, &baseline).map_err(|error| error.to_string())
    });
    world.barrier();
    let case_path = directory.join("case.pio");

    let invalid = |reason: &'static str| move |error: &IoError| matches!(error, IoError::InvalidFile { reason: found } if *found == reason);
    let mismatch = |field: &'static str| move |error: &IoError| matches!(error, IoError::MetadataMismatch { field: found } if *found == field);
    let mut check_case = |mutate: &dyn Fn(&mut Vec<u8>) -> Result<(), String>,
                          expected: &dyn Fn(&IoError) -> bool| {
        prepare_case(&world, &baseline_path, &case_path, mutate);
        assert_mpi_failure(&world, &case_path, &mut destination, expected);
    };

    for (mutate, reason) in [
        (
            (&|b: &mut Vec<u8>| {
                b[0] = b'X';
                Ok(())
            }) as &dyn Fn(&mut Vec<u8>) -> Result<(), String>,
            "magic",
        ),
        (&|b| patch_u64(b, 8, 2), "version"),
        (&|b| patch_u64(b, 40, 99), "type descriptor"),
        (
            &|b| {
                b.drain(112..136);
                patch_u64(b, 16, 128)?;
                patch_u64(b, 40, 99)?;
                patch_u64(b, 56, 0)?;
                patch_u64(b, 64, 128)?;
                patch_u64(b, 80, 0)
            },
            "type descriptor",
        ),
        (&|b| patch_u64(b, 88, 1), "reserved field"),
        (&|b| patch_u64(b, 16, 160), "header length"),
        (&|b| patch_u64(b, 64, 160), "payload offset"),
        (
            &|b| {
                patch_u64(b, 64, 160)?;
                patch_u64(b, 40, 99)
            },
            "payload offset",
        ),
        (
            &|b| {
                b.truncate(100);
                Ok(())
            },
            "truncated header",
        ),
        (&|b| patch_u64(b, 112, u64::MAX), "payload element count"),
        (&|b| patch_u64(b, 136, 5), "header metadata"),
        (&|b| patch_u64(b, 120, 0), "header metadata"),
        (
            &|b| {
                patch_u64(b, 80, 3)?;
                b.splice(136..136, 1u64.to_le_bytes());
                patch_u64(b, 16, 160)?;
                patch_u64(b, 64, 160)
            },
            "rank bound",
        ),
        (
            &|b| {
                patch_u64(b, 72, 164)?;
                b.truncate(b.len() - 4);
                Ok(())
            },
            "payload bytes",
        ),
        (&|b| patch_u64(b, 24, 7), "commit marker"),
        (
            &|b| {
                b.truncate(8);
                Ok(())
            },
            "short header",
        ),
        (
            &|b| {
                b.pop();
                Ok(())
            },
            "trailing or truncated payload",
        ),
        (
            &|b| {
                b.push(0);
                Ok(())
            },
            "trailing or truncated payload",
        ),
    ] {
        check_case(mutate, &invalid(reason));
    }
    for (mutate, field) in [
        (
            (&|b: &mut Vec<u8>| {
                patch_u64(b, 96, 3)?;
                patch_u64(b, 72, 2 * 3 * 5 * 4)?;
                b.truncate(152 + 2 * 3 * 5 * 4);
                Ok(())
            }) as &dyn Fn(&mut Vec<u8>) -> Result<(), String>,
            "global shape",
        ),
        (
            &|b| {
                patch_u64(b, 40, 9)?;
                b.truncate(b.len() - 4);
                Ok(())
            },
            "type or rank",
        ),
        (&|b| patch_u64(b, 40, 9), "type or rank"),
        (
            &|b| {
                patch_u64(b, 112, 3)?;
                patch_u64(b, 72, 4 * 5 * 3 * 4)?;
                b.resize(152 + 4 * 5 * 3 * 4, 0);
                Ok(())
            },
            "extra shape",
        ),
    ] {
        check_case(mutate, &mismatch(field));
    }
    check_case(&|b| patch_u64(b, 24, 0x494e_434f_4d50_4c45), &|e| {
        matches!(e, IoError::IncompleteFile)
    });
    for code in [1u64, 2, 3, 4, 6, 8] {
        check_case(
            &|b| patch_u64(b, 40, code),
            &|e| matches!(e, IoError::UnsupportedScalar { code: found } if *found == code),
        );
    }

    // The untouched baseline remains readable after every rejected case.
    read_mpi(&baseline_path, destination.view_mut()).unwrap();
    assert_i32_values(&destination);
    world.barrier();

    let zero_path = directory.join("zero-extra.pio");
    reset_file(&world, &zero_path);
    let zero_extra = ExtraShape::new([0]).unwrap();
    let zero_source = PencilArray::from_elem(
        Pencil::<2, 2>::new(
            MpiTopology::<2>::new(&world, [size, 1]).unwrap(),
            [4, 5],
            [0, 1],
        )
        .unwrap(),
        zero_extra.clone(),
        7i32,
    )
    .unwrap();
    write_mpi(&zero_path, zero_source.view()).unwrap();
    world.barrier();
    let mut zero_destination = PencilArray::from_elem(
        Pencil::<2, 2>::new(
            MpiTopology::<2>::new(&world, [1, size]).unwrap(),
            [4, 5],
            [1, 0],
        )
        .unwrap(),
        zero_extra,
        -9i32,
    )
    .unwrap();
    read_mpi(&zero_path, zero_destination.view_mut()).unwrap();
    assert!(zero_destination.as_slice().is_empty());
    world.barrier();

    fn run_mpi_scalar<T: Clone + std::fmt::Debug + PartialEq + pencil_io::IoElement>(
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
            |path, view| write_mpi(path, view).unwrap(),
            |path, view| read_mpi(path, view).unwrap(),
        );
    }
    run_mpi_scalar(&world, &directory, "i32.pio", |x, y| (x * 100 + y) as i32);
    run_mpi_scalar(&world, &directory, "i64.pio", |x, y| (x * 100 + y) as i64);
    run_mpi_scalar(&world, &directory, "f32.pio", |x, y| (x * 100 + y) as f32);
    run_mpi_scalar(&world, &directory, "f64.pio", |x, y| (x * 100 + y) as f64);
    run_mpi_scalar(&world, &directory, "complex-f32.pio", |x, y| {
        Complex::new((x * 100 + y) as f32, (x as f32) - (y as f32))
    });
    run_mpi_scalar(&world, &directory, "complex-f64.pio", |x, y| {
        Complex::new((x * 100 + y) as f64, (x as f64) - (y as f64))
    });

    // #193 and #186 empty-payload contracts.
    let mut empty_failures = Vec::new();
    macro_rules! rec_empty {
        ($name:expr, $ok:expr, $res:expr) => {
            record_case(
                &world,
                &mut empty_failures,
                $name,
                $ok,
                &format!("{:?}", $res),
            )
        };
    }
    let empty_pencil =
        Pencil::<1, 1>::new(MpiTopology::<1>::new(&world, [size]).unwrap(), [1], [0]).unwrap();
    let zero_tail_extra = ExtraShape::new([i32::MAX as usize, i32::MAX as usize, 5, 0]).unwrap();
    let empty_source =
        PencilArray::from_elem(empty_pencil.clone(), zero_tail_extra.clone(), 7i32).unwrap();
    let zero_tail_path = directory.join("zero-tail.pio");
    reset_file(&world, &zero_tail_path);
    let write = write_mpi(&zero_tail_path, empty_source.view());
    rec_empty!("issue193_write_zero_tail_extra", write.is_ok(), write);
    world.barrier();
    let mut empty_target = PencilArray::from_elem(empty_pencil, zero_tail_extra, -1i32).unwrap();
    let read = read_mpi(&zero_tail_path, empty_target.view_mut());
    rec_empty!(
        "issue193_read_zero_tail_extra",
        read.is_ok() && empty_target.as_slice().is_empty(),
        read
    );

    let payload_extra = ExtraShape::new([0]).unwrap();
    let payload_pencil =
        Pencil::<1, 1>::new(MpiTopology::<1>::new(&world, [size]).unwrap(), [2], [0]).unwrap();
    for (mode, name) in [
        (MpiIoMode::Collective, "empty-collective.pio"),
        (MpiIoMode::Independent, "empty-independent.pio"),
    ] {
        let path = directory.join(name);
        reset_file(&world, &path);
        let options = MpiIoOptions::default().mode(mode);
        let source =
            PencilArray::from_elem(payload_pencil.clone(), payload_extra.clone(), 3i32).unwrap();
        let write = write_mpi_with_options(&path, source.view(), &options);
        rec_empty!(
            &format!("issue186_write_empty_payload_{mode:?}"),
            write.is_ok(),
            write
        );
        world.barrier();
        let mut target =
            PencilArray::from_elem(payload_pencil.clone(), payload_extra.clone(), -1i32).unwrap();
        let read = read_mpi_with_options(&path, target.view_mut(), &options);
        rec_empty!(
            &format!("issue186_read_empty_payload_{mode:?}"),
            read.is_ok() && target.as_slice().is_empty(),
            read
        );
    }

    let mut issue38_failures = run_decomposition_mismatch_scenario(
        &world,
        &directory,
        "pio",
        "default_mpi",
        |path, view| write_mpi(path, view),
        |path, view| read_mpi(path, view),
        |error| matches!(error, IoError::CollectiveDescriptorMismatch),
    );
    issue38_failures.extend(issue38_unit_grid_case(&world, &directory));
    issue38_failures.extend(empty_failures);
    cleanup_owned_temp_dir(&world, &directory);
    assert!(
        issue38_failures.is_empty(),
        "MPI I/O regression failures: {issue38_failures:?}"
    );
}

// Issue #38: the MPI-only unit-grid decomposition contract stays in this caller.
fn issue38_unit_grid_case<C>(world: &C, directory: &Path) -> Vec<String>
where
    C: Communicator + CommunicatorCollectives,
{
    let mut failures = Vec::new();
    let size = usize::try_from(world.size()).unwrap();
    if size == 1 {
        return failures;
    }
    let unit_path = directory.join("issue38-unit-grid.pio");
    reset_file(world, &unit_path);
    let unit_shape = [2 * size, 2, 3];
    let unit_topology = MpiTopology::<2>::new(world, [size, 1]).unwrap();
    let unit_decomposition = if world.rank() == 0 { [0, 1] } else { [0, 2] };
    let unit_pencil =
        Pencil::<3, 2>::new(unit_topology.clone(), unit_shape, unit_decomposition).unwrap();
    let reference = Pencil::<3, 2>::new(unit_topology, unit_shape, [0, 1]).unwrap();
    record_case(
        world,
        &mut failures,
        "unit_grid_axis_decomposition_values_must_match/same_ranges",
        unit_pencil.local_ranges() == reference.local_ranges(),
        &format!(
            "{:?} vs {:?}",
            unit_pencil.local_ranges(),
            reference.local_ranges()
        ),
    );
    let unit_source = PencilArray::from_elem(unit_pencil, ExtraShape::scalar(), 1i32).unwrap();
    let result = write_mpi(&unit_path, unit_source.view());
    world.barrier();
    let absent = root_absent(world, &unit_path);
    record_case(
        world,
        &mut failures,
        "unit_grid_axis_decomposition_values_must_match",
        matches!(result, Err(IoError::CollectiveDescriptorMismatch)) && absent,
        &format!("{result:?} file_absent={absent}"),
    );
    failures
}
