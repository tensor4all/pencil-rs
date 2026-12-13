use std::path::Path;

use mpi::collective::SystemOperation;
use mpi::traits::*;
use num_complex::Complex;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    IoError, MpiIoMode, MpiIoOptions, read_mpi, read_mpi_with_options, write_mpi,
    write_mpi_with_options,
};

mod support;
use support::{
    cleanup_owned_temp_dir, owned_temp_dir, record_case, reset_file, root_read, root_status,
    run_decomposition_mismatch_scenario, run_scalar_case,
};

fn patch_u64(bytes: &mut [u8], offset: usize, value: u64) -> Result<(), String> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| "patch offset overflow".to_owned())?;
    let slot = bytes
        .get_mut(offset..end)
        .ok_or_else(|| format!("patch offset {offset} outside file"))?;
    slot.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| "CM_IO_V4_header_field offset overflow".to_owned())?;
    let slot = bytes
        .get(offset..end)
        .ok_or_else(|| format!("CM_IO_V4_header_field offset {offset} outside file"))?;
    Ok(u64::from_le_bytes(
        slot.try_into().expect("validated eight-byte header field"),
    ))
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
        if baseline.get(0..8) != Some(b"PENCILIO") {
            return Err("MPI magic".to_owned());
        }
        if read_u64_le(&baseline, 8)? != 4 {
            return Err("CM_IO_V4_version".to_owned());
        }
        let marker = baseline
            .get(24..32)
            .ok_or_else(|| "MPI commit marker bounds".to_owned())?;
        if marker != 0x434f_4d4d_4954_5445u64.to_le_bytes() {
            return Err("MPI commit marker".to_owned());
        }
        let mut expected_payload = Vec::new();
        for e in 0..2 {
            for y in 0..5 {
                for x in 0..4 {
                    let value: i32 = e * 1000 + x * 100 + y;
                    expected_payload.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        if baseline.get(152..) != Some(expected_payload.as_slice()) {
            let actual = baseline.get(152..).unwrap_or_default();
            let first = actual
                .iter()
                .zip(expected_payload.iter())
                .position(|(actual, expected)| actual != expected);
            return Err(format!(
                "CM_IO_V4_payload first_byte={first:?} actual_len={} expected_len={}",
                actual.len(),
                expected_payload.len()
            ));
        }
        Ok(())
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
                            let global_x = ranges[0].start + x;
                            let global_y = ranges[1].start + y;
                            let global_z = ranges[2].start + z;
                            *view.get_local_mut(&[e0, e1], [x, y, z]).unwrap() = (global_x
                                + 10 * global_y
                                + 100 * global_z
                                + 1000 * e0
                                + 10000 * e1)
                                as i32;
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
        if volume_baseline.get(0..8) != Some(b"PENCILIO") {
            return Err("CM_IO_V4_magic".to_owned());
        }
        if read_u64_le(&volume_baseline, 8)? != 4 {
            return Err("CM_IO_V4_version".to_owned());
        }
        if read_u64_le(&volume_baseline, 24)? != 0x434f_4d4d_4954_5445u64 {
            return Err("CM_IO_V4_commit_marker".to_owned());
        }
        let header_len = read_u64_le(&volume_baseline, 16)?;
        let expected_header_len = 96 + 8 * (2 * 3 + 2 + 2);
        if header_len != expected_header_len {
            return Err(format!(
                "CM_IO_V4_header_length actual={header_len} expected={expected_header_len}"
            ));
        }
        let payload_offset = read_u64_le(&volume_baseline, 64)?;
        if payload_offset != header_len {
            return Err(format!(
                "CM_IO_V4_payload_offset actual={payload_offset} expected={header_len}"
            ));
        }
        let payload_bytes = read_u64_le(&volume_baseline, 72)?;
        if payload_bytes != 720 {
            return Err(format!(
                "CM_IO_V4_payload_bytes actual={payload_bytes} expected=720"
            ));
        }
        let expected_file_len = header_len
            .checked_add(payload_bytes)
            .ok_or_else(|| "CM_IO_V4_file_length overflow".to_owned())?;
        if u64::try_from(volume_baseline.len()).ok() != Some(expected_file_len) {
            return Err(format!(
                "CM_IO_V4_file_length actual={} expected={expected_file_len}",
                volume_baseline.len()
            ));
        }
        let mut expected_payload = Vec::new();
        for e1 in 0..3 {
            for e0 in 0..2 {
                for z in 0..5 {
                    for y in 0..3 {
                        for x in 0..2 {
                            let value: i32 = x + 10 * y + 100 * z + 1000 * e0 + 10000 * e1;
                            expected_payload.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
        }
        let payload_start = usize::try_from(payload_offset)
            .map_err(|_| "CM_IO_V4_payload_offset does not fit usize".to_owned())?;
        let actual_payload = volume_baseline
            .get(payload_start..)
            .ok_or_else(|| "CM_IO_V4_payload bounds".to_owned())?;
        if actual_payload != expected_payload.as_slice() {
            let first = actual_payload
                .iter()
                .zip(expected_payload.iter())
                .position(|(actual, expected)| actual != expected);
            return Err(format!(
                "CM_IO_V4_payload first_byte={first:?} actual_len={} expected_len={}",
                actual_payload.len(),
                expected_payload.len()
            ));
        }
        Ok(())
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
                            let global_x = ranges[0].start + x;
                            let global_y = ranges[1].start + y;
                            let global_z = ranges[2].start + z;
                            let expected = (global_x
                                + 10 * global_y
                                + 100 * global_z
                                + 1000 * e0
                                + 10000 * e1) as i32;
                            let actual = view.get_local(&[e0, e1], [x, y, z]);
                            if actual != Some(&expected) {
                                mismatch = Some(format!(
                                    "global=({global_x},{global_y},{global_z},{e0},{e1}) expected={expected} actual={actual:?}"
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
        let local_ok = i32::from(mismatch.is_none());
        let mut all_ok = 0;
        world.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
        assert_eq!(all_ok, 1, "CM_IO_V4_coordinate");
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

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        bytes[0] = b'X';
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(error, IoError::InvalidFile { reason: "magic" })
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 8, 2)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(error, IoError::InvalidFile { reason: "version" })
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 40, 99)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "type descriptor"
            }
        )
    });

    // An empty writer grid must not preempt the type check in the prefix.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        bytes.drain(112..136);
        patch_u64(bytes, 16, 128)?;
        patch_u64(bytes, 40, 99)?;
        patch_u64(bytes, 56, 0)?;
        patch_u64(bytes, 64, 128)?;
        patch_u64(bytes, 80, 0)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "type descriptor"
            }
        )
    });

    // The reserved header field must be zero.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 88, 1)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "reserved field"
            }
        )
    });

    // The first writer-grid dimension is provenance metadata and must stay a
    // positive extent even though it is not a reader-layout requirement.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 120, 0)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "header metadata"
            }
        )
    });

    // The writer grid rank may not exceed the spatial rank.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 80, 3)?;
        bytes.splice(136..136, 1u64.to_le_bytes());
        patch_u64(bytes, 16, 160)?;
        patch_u64(bytes, 64, 160)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "rank bound"
            }
        )
    });

    // A valid header with a different logical extent is a metadata mismatch.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 96, 3)?;
        patch_u64(bytes, 72, 2 * 3 * 5 * 4)?;
        bytes.truncate(152 + 2 * 3 * 5 * 4);
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "global shape"
            }
        )
    });

    // A different-type view and a physically short payload can be present at
    // the same time. The header stays structurally consistent (f32 code 9 with
    // the same 4-byte width and payload extent as the stored i32 data), so only
    // the actual file is truncated. The reader compares the logical view with
    // the committed header before it reports the file-length defect, so the
    // type mismatch remains primary.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 40, 9)?;
        bytes.truncate(bytes.len() - 4);
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "type or rank"
            }
        )
    });

    // A declared payload length that disagrees with the declared shape is a
    // structural header defect. It must stay `InvalidFile { reason: "payload
    // bytes" }` even though the file is also short; the view comparison and
    // the actual-file length are later checks.
    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 72, 164)?;
        bytes.truncate(bytes.len() - 4);
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "payload bytes"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 24, 7)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "commit marker"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 24, 0x494e_434f_4d50_4c45)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(error, IoError::IncompleteFile)
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        bytes.truncate(8);
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "short header"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        bytes.pop();
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "trailing or truncated payload"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        bytes.push(0);
        Ok(())
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::InvalidFile {
                reason: "trailing or truncated payload"
            }
        )
    });

    prepare_case(&world, &baseline_path, &case_path, |bytes| {
        patch_u64(bytes, 40, 9)
    });
    assert_mpi_failure(&world, &case_path, &mut destination, |error| {
        matches!(
            error,
            IoError::MetadataMismatch {
                field: "type or rank"
            }
        )
    });

    // A retired scalar code is intact metadata about a type this version no
    // longer reads, so it names the code instead of reporting a type mismatch.
    for code in [1u64, 2, 3, 4, 6, 8] {
        prepare_case(&world, &baseline_path, &case_path, |bytes| {
            patch_u64(bytes, 40, code)
        });
        assert_mpi_failure(
            &world,
            &case_path,
            &mut destination,
            |error| matches!(error, IoError::UnsupportedScalar { code: found } if *found == code),
        );
    }

    // The untouched baseline remains readable after every rejected case.
    read_mpi(&baseline_path, destination.view_mut()).unwrap();
    assert_i32_values(&destination);
    world.barrier();

    let zero_path = directory.join("zero-extra.pio");
    reset_file(&world, &zero_path);
    let zero_writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let zero_writer_pencil = Pencil::<2, 2>::new(zero_writer_topology, [4, 5], [0, 1]).unwrap();
    let zero_extra = ExtraShape::new([0]).unwrap();
    let zero_source = PencilArray::from_elem(zero_writer_pencil, zero_extra.clone(), 7i32).unwrap();
    write_mpi(&zero_path, zero_source.view()).unwrap();
    world.barrier();
    let zero_reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let zero_reader_pencil = Pencil::<2, 2>::new(zero_reader_topology, [4, 5], [1, 0]).unwrap();
    let mut zero_destination =
        PencilArray::from_elem(zero_reader_pencil, zero_extra, -9i32).unwrap();
    read_mpi(&zero_path, zero_destination.view_mut()).unwrap();
    assert!(zero_destination.as_slice().is_empty());
    world.barrier();

    let complex_path = directory.join("complex-f64.pio");
    reset_file(&world, &complex_path);
    let complex_writer_topology = MpiTopology::<2>::new(&world, [size, 1]).unwrap();
    let complex_writer_pencil = Pencil::<2, 2>::new_permuted(
        complex_writer_topology,
        [4, 5],
        [0, 1],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let mut complex_source = PencilArray::from_elem(
        complex_writer_pencil,
        ExtraShape::scalar(),
        Complex::new(0.0, 0.0),
    )
    .unwrap();
    {
        let mut view = complex_source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for x in 0..ranges[0].len() {
            for y in 0..ranges[1].len() {
                let global_x = ranges[0].start + x;
                let global_y = ranges[1].start + y;
                *view.get_local_mut(&[], [x, y]).unwrap() = Complex::new(
                    (global_x * 100 + global_y) as f64,
                    (global_x as f64) - global_y as f64,
                );
            }
        }
    }
    write_mpi(&complex_path, complex_source.view()).unwrap();
    world.barrier();
    let complex_reader_topology = MpiTopology::<2>::new(&world, [1, size]).unwrap();
    let complex_reader_pencil =
        Pencil::<2, 2>::new(complex_reader_topology, [4, 5], [1, 0]).unwrap();
    let mut complex_destination = PencilArray::from_elem(
        complex_reader_pencil,
        ExtraShape::scalar(),
        Complex::new(-1.0, -1.0),
    )
    .unwrap();
    read_mpi(&complex_path, complex_destination.view_mut()).unwrap();
    assert_complex_values(&complex_destination);

    macro_rules! scalar_case {
        ($name:literal, $ty:ty, $make:expr) => {
            run_scalar_case::<_, $ty, _>(
                &world,
                &directory,
                $name,
                $make,
                |path, view| write_mpi(path, view).unwrap(),
                |path, view| read_mpi(path, view).unwrap(),
            );
        };
    }
    scalar_case!("i32.pio", i32, |x, y| (x * 100 + y) as i32);
    scalar_case!("i64.pio", i64, |x, y| (x * 100 + y) as i64);
    scalar_case!("f32.pio", f32, |x, y| (x * 100 + y) as f32);
    scalar_case!("f64.pio", f64, |x, y| (x * 100 + y) as f64);
    scalar_case!("complex-f32.pio", Complex<f32>, |x, y| Complex::new(
        (x * 100 + y) as f32,
        (x as f32) - (y as f32),
    ));
    scalar_case!("complex-f64.pio", Complex<f64>, |x, y| Complex::new(
        (x * 100 + y) as f64,
        (x as f64) - (y as f64),
    ));

    // #193: `format::element_count` must reach a zero extent before an
    // earlier overflowing partial product, so an empty array whose extra shape
    // is `[i32::MAX, i32::MAX, 5, 0]` is written and read instead of rejected
    // with `SizeLimit`.
    let mut empty_failures = Vec::new();
    let empty_topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let empty_pencil = Pencil::<1, 1>::new(empty_topology, [1], [0]).unwrap();
    let zero_tail_extra = ExtraShape::new([i32::MAX as usize, i32::MAX as usize, 5, 0]).unwrap();
    let empty_source =
        PencilArray::from_elem(empty_pencil.clone(), zero_tail_extra.clone(), 7i32).unwrap();
    let zero_tail_path = directory.join("zero-tail.pio");
    reset_file(&world, &zero_tail_path);
    let write = write_mpi(&zero_tail_path, empty_source.view());
    record_case(
        &world,
        &mut empty_failures,
        "issue193_write_zero_tail_extra",
        write.is_ok(),
        &format!("{write:?}"),
    );
    world.barrier();
    let mut empty_target = PencilArray::from_elem(empty_pencil, zero_tail_extra, -1i32).unwrap();
    let read = read_mpi(&zero_tail_path, empty_target.view_mut());
    record_case(
        &world,
        &mut empty_failures,
        "issue193_read_zero_tail_extra",
        read.is_ok() && empty_target.as_slice().is_empty(),
        &format!("{read:?}"),
    );

    // #186: an empty payload goes through the collective and independent
    // write/read entry points with the same pointer rule.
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
        record_case(
            &world,
            &mut empty_failures,
            &format!("issue186_write_empty_payload_{mode:?}"),
            write.is_ok(),
            &format!("{write:?}"),
        );
        world.barrier();
        let mut target =
            PencilArray::from_elem(payload_pencil.clone(), payload_extra.clone(), -1i32).unwrap();
        let read = read_mpi_with_options(&path, target.view_mut(), &options);
        record_case(
            &world,
            &mut empty_failures,
            &format!("issue186_read_empty_payload_{mode:?}"),
            read.is_ok() && target.as_slice().is_empty(),
            &format!("{read:?}"),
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
    if !issue38_failures.is_empty() {
        panic!("MPI I/O regression failures: {issue38_failures:?}");
    }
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
    // The second grid axis has extent one, so `[0, 1]` and `[0, 2]` give every
    // rank the same local ranges; only the decomposition itself differs.
    let unit_path = directory.join("issue38-unit-grid.pio");
    reset_file(world, &unit_path);
    let unit_shape = [2 * size, 2, 3];
    let unit_topology = MpiTopology::<2>::new(world, [size, 1]).unwrap();
    let unit_decomposition = if world.rank() == 0 { [0, 1] } else { [0, 2] };
    let unit_pencil =
        Pencil::<3, 2>::new(unit_topology.clone(), unit_shape, unit_decomposition).unwrap();
    let reference = Pencil::<3, 2>::new(unit_topology, unit_shape, [0, 1]).unwrap();
    let same_ranges = unit_pencil.local_ranges() == reference.local_ranges();
    record_case(
        world,
        &mut failures,
        "unit_grid_axis_decomposition_values_must_match/same_ranges",
        same_ranges,
        &format!(
            "{:?} vs {:?}",
            unit_pencil.local_ranges(),
            reference.local_ranges()
        ),
    );
    let unit_source = PencilArray::from_elem(unit_pencil, ExtraShape::scalar(), 1i32).unwrap();
    let result = write_mpi(&unit_path, unit_source.view());
    let local_ok = matches!(result, Err(IoError::CollectiveDescriptorMismatch));
    world.barrier();
    let absent = if world.rank() == 0 {
        unit_path
            .try_exists()
            .map(|exists| !exists)
            .unwrap_or(false)
    } else {
        true
    };
    record_case(
        world,
        &mut failures,
        "unit_grid_axis_decomposition_values_must_match",
        local_ok && absent,
        &format!("{result:?} file_absent={absent}"),
    );

    failures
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

fn assert_complex_values(array: &PencilArray<Complex<f64>, 2, 2>) {
    let view = array.view();
    let ranges = view.pencil().local_ranges().clone();
    for x in 0..ranges[0].len() {
        for y in 0..ranges[1].len() {
            let global_x = ranges[0].start + x;
            let global_y = ranges[1].start + y;
            assert_eq!(
                view.get_local(&[], [x, y]),
                Some(&Complex::new(
                    (global_x * 100 + global_y) as f64,
                    (global_x as f64) - (global_y as f64),
                )),
            );
        }
    }
}
