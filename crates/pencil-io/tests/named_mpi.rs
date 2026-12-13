use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use mpi::collective::SystemOperation;
use mpi::traits::*;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    CatalogError, IoError, MpiFileSession, MpiIoOptions, MpiSessionError, NamedIoError,
    append_mpi_named, read_mpi_named, read_mpi_named_catalog, write_mpi, write_mpi_named,
};

mod support;
use support::{
    cleanup_owned_temp_dir, decomposition_array, decomposition_values_match,
    mismatched_decomposition, owned_temp_dir, record_case, root_read,
};

fn root_bytes<C: CommunicatorCollectives>(world: &C, path: &Path) -> Vec<u8> {
    let mut n = if world.rank() == 0 {
        std::fs::metadata(path).unwrap().len()
    } else {
        0
    };
    world.process_at_rank(0).broadcast_into(&mut n);
    let mut b = vec![0; n as usize];
    if world.rank() == 0 {
        b = std::fs::read(path).unwrap();
    }
    world.process_at_rank(0).broadcast_into(&mut b);
    b
}
fn reset<C: CommunicatorCollectives>(world: &C, path: &Path) {
    if world.rank() == 0 {
        let _ = std::fs::remove_file(path);
    }
    world.barrier();
}

// Non-panicking root-only observations for the empty-wire block. Read success
// is agreed on every rank; peers never hold or broadcast the file bytes.
fn root_read_status<C: CommunicatorCollectives>(world: &C, path: &Path) -> Result<Vec<u8>, String> {
    let local = if world.rank() == 0 {
        std::fs::read(path).map_err(|error| error.to_string())
    } else {
        Ok(Vec::new())
    };
    let local_ok = i32::from(local.is_ok());
    let mut all_ok = 0;
    world.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        return Err(local
            .err()
            .unwrap_or_else(|| "peer root read failed".to_owned()));
    }
    Ok(local.unwrap_or_default())
}

fn root_try_exists<C: CommunicatorCollectives>(world: &C, path: &Path) -> Result<bool, String> {
    let local = if world.rank() == 0 {
        path.try_exists().map_err(|error| error.to_string())
    } else {
        Ok(false)
    };
    let local_ok = i32::from(local.is_ok());
    let mut all_ok = 0;
    world.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        return Err(local
            .err()
            .unwrap_or_else(|| "peer root existence observation failed".to_owned()));
    }
    let mut exists = i32::from(local.unwrap_or(false));
    world.process_at_rank(0).broadcast_into(&mut exists);
    Ok(exists != 0)
}

fn is_header_error(error: &NamedIoError) -> bool {
    match error {
        NamedIoError::Io(IoError::InvalidFile { reason }) => *reason == "named container header",
        _ => false,
    }
}

fn root_write_status<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
    bytes: &[u8],
) -> Result<(), String> {
    let local = if world.rank() == 0 {
        std::fs::write(path, bytes).map_err(|error| error.to_string())
    } else {
        Ok(())
    };
    let local_ok = i32::from(local.is_ok());
    let mut all_ok = 0;
    world.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        return Err(local
            .err()
            .unwrap_or_else(|| "peer root write failed".to_owned()));
    }
    Ok(())
}

fn install_image<C: CommunicatorCollectives>(world: &C, path: &Path, bytes: &[u8]) {
    if let Err(error) = root_write_status(world, path, bytes) {
        panic!("named wire image install failed: {error}");
    }
    world.barrier();
}

fn wire_rank_size<C: Communicator + CommunicatorCollectives>(
    world: &C,
) -> Result<(i32, i32), String> {
    let rank = world.rank();
    let size = world.size();
    let local = match (
        std::env::var("OMPI_COMM_WORLD_RANK"),
        std::env::var("OMPI_COMM_WORLD_SIZE"),
    ) {
        (Ok(rank), Ok(size)) => rank
            .parse::<i32>()
            .ok()
            .zip(size.parse::<i32>().ok())
            .is_some_and(|(rank, size)| rank == world.rank() && size == world.size()),
        (Err(std::env::VarError::NotPresent), Err(std::env::VarError::NotPresent)) => true,
        _ => false,
    };
    let mut all_ok = 0;
    world.all_reduce_into(&i32::from(local), &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        return Err(format!(
            "Open MPI world environment disagrees with Rust MPI rank={rank} size={size}"
        ));
    }
    Ok((rank, size))
}

// Root observes the leading 48 bytes (container header plus the first record
// magic/version) without panicking. The success agreement comes first, then the
// fixed 48-byte image is broadcast so every rank parses the same native value.
fn named_wire<C: CommunicatorCollectives>(world: &C, path: &Path) -> Result<String, String> {
    let local = if world.rank() == 0 {
        (|| -> Result<[u8; 48], String> {
            let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
            let mut head = [0u8; 48];
            file.read_exact(&mut head)
                .map_err(|error| error.to_string())?;
            Ok(head)
        })()
    } else {
        Ok([0u8; 48])
    };
    let local_ok = i32::from(local.is_ok());
    let mut all_ok = 0;
    world.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        return Err(local
            .err()
            .unwrap_or_else(|| "peer wire observation failed".to_owned()));
    }
    let mut head = local.unwrap_or([0u8; 48]);
    world.process_at_rank(0).broadcast_into(&mut head[..]);
    let mut container_version = [0u8; 8];
    container_version.copy_from_slice(&head[8..16]);
    let mut record_version = [0u8; 8];
    record_version.copy_from_slice(&head[40..48]);
    Ok(format!(
        "{}/{},{}/{}",
        String::from_utf8_lossy(&head[0..8]),
        u64::from_le_bytes(container_version),
        String::from_utf8_lossy(&head[32..40]),
        u64::from_le_bytes(record_version)
    ))
}
fn check<C: CommunicatorCollectives>(world: &C, failures: &mut Vec<String>, name: &str, ok: bool) {
    let x = i32::from(ok);
    let mut all = 0;
    world.all_reduce_into(&x, &mut all, SystemOperation::min());
    if all == 0 {
        failures.push(name.into());
    }
}

fn make_i32<C: Communicator>(
    world: &C,
    grid: [usize; 2],
    shape: [usize; 2],
    extra: [usize; 1],
) -> PencilArray<i32, 2, 2> {
    let p = Pencil::<2, 2>::new(MpiTopology::new(world, grid).unwrap(), shape, [0, 1]).unwrap();
    let mut a = PencilArray::from_elem(p, ExtraShape::new(extra).unwrap(), -1).unwrap();
    let mut v = a.view_mut();
    let r = v.pencil().local_ranges().clone();
    for e in 0..extra[0] {
        for x in 0..r[0].len() {
            for y in 0..r[1].len() {
                *v.get_local_mut(&[e], [x, y]).unwrap() =
                    (e * 10000 + (r[0].start + x) * 100 + r[1].start + y) as i32;
            }
        }
    }
    a
}
fn assert_i32(a: &PencilArray<i32, 2, 2>, extra: usize) {
    let v = a.view();
    let r = v.pencil().local_ranges().clone();
    for e in 0..extra {
        for x in 0..r[0].len() {
            for y in 0..r[1].len() {
                assert_eq!(
                    v.get_local(&[e], [x, y]),
                    Some(&((e * 10000 + (r[0].start + x) * 100 + r[1].start + y) as i32))
                );
            }
        }
    }
}

// Independent v4 parser: no production format helpers.
fn raw_oracle(bytes: &[u8]) {
    fn word(b: &[u8], p: usize) -> usize {
        u64::from_le_bytes(b[p..p + 8].try_into().unwrap()) as usize
    }
    assert_eq!(&bytes[..8], b"PIONAM04");
    assert_eq!(word(bytes, 8), 4);
    assert_eq!(word(bytes, 16), 32);
    let mut p = 32;
    for (key, code, width, dims, extra) in
        [("A", 5, 4, [4, 5], vec![2]), ("B", 10, 8, [3, 4], vec![])]
    {
        assert_eq!(&bytes[p..p + 8], b"PIOREC04");
        assert_eq!(word(bytes, p + 8), 4);
        let nl = word(bytes, p + 16);
        let ml = word(bytes, p + 24);
        let payload = word(bytes, p + 32);
        let total = word(bytes, p + 40);
        assert_eq!(word(bytes, p + 48), code);
        assert_eq!(word(bytes, p + 56), width);
        assert_eq!(word(bytes, p + 64), 0);
        assert_eq!(&bytes[p + 72..p + 72 + nl], key.as_bytes());
        let meta = p + 72 + nl;
        assert_eq!(word(bytes, meta), 2);
        assert_eq!(word(bytes, meta + 8), extra.len());
        assert_eq!(ml, 16 + 8 * (2 + extra.len()));
        for (i, &d) in dims.iter().chain(extra.iter()).enumerate() {
            assert_eq!(word(bytes, meta + 16 + 8 * i), d);
        }
        let data = meta + ml;
        assert_eq!(
            payload,
            dims.iter().product::<usize>() * extra.iter().product::<usize>() * width
        );
        assert_eq!(total, 72 + nl + ml + payload + 8);
        assert_eq!(
            &bytes[p + total - 8..p + total],
            &0x434f_4d4d_4954_5445u64.to_le_bytes()
        );
        if key == "A" {
            let expected: Vec<i32> = (0..2)
                .flat_map(|e| {
                    (0..5).flat_map(move |y| (0..4).map(move |x| e * 10000 + x * 100 + y))
                })
                .collect();
            let actual: Vec<i32> = bytes[data..data + payload]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_le_bytes(*v))
                .collect();
            assert_eq!(actual, expected);
        } else {
            assert!(
                bytes[data..data + payload]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .all(|v| f64::from_le_bytes(*v) == 3.25)
            );
        }
        p += total;
    }
    assert_eq!(p, bytes.len());
}

// Independent sparse v4 fixture: >1 GiB payload, but only bounded header and
// selected payload bytes are ever allocated or read, and none are broadcast.
const LARGE_PAYLOAD: u64 = (1 << 30) + 8;
const LARGE_DATA: u64 = 32 + 72 + 5 + 24;
const LARGE_END: u64 = LARGE_DATA + LARGE_PAYLOAD + 8;

fn sparse_fixture(path: &Path) -> std::io::Result<()> {
    let mut file = std::fs::File::create_new(path)?;
    file.write_all(b"PIONAM04")?;
    for word in [4u64, 32, 0] {
        file.write_all(&word.to_le_bytes())?;
    }
    file.write_all(b"PIOREC04")?;
    for word in [4, 5, 24, LARGE_PAYLOAD, LARGE_END - 32, 5, 4, 0] {
        file.write_all(&word.to_le_bytes())?;
    }
    file.write_all(b"large")?;
    for word in [1u64, 0, LARGE_PAYLOAD / 4] {
        file.write_all(&word.to_le_bytes())?;
    }
    for offset in [LARGE_DATA, LARGE_DATA + LARGE_PAYLOAD / 2, LARGE_END - 16] {
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(b"sentinel")?;
    }
    file.write_all(&0x434f_4d4d_4954_5445u64.to_le_bytes())?;
    file.sync_all()
}

fn sparse_snapshot(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    let mut bytes = vec![0; LARGE_DATA as usize + 32];
    file.read_exact(&mut bytes[..LARGE_DATA as usize])?;
    for (i, offset) in [
        LARGE_DATA,
        LARGE_DATA + LARGE_PAYLOAD / 2,
        LARGE_END - 16,
        LARGE_END - 8,
    ]
    .into_iter()
    .enumerate()
    {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(
            &mut bytes[LARGE_DATA as usize + i * 8..LARGE_DATA as usize + (i + 1) * 8],
        )?;
    }
    Ok(bytes)
}

// Issue #38: the named MPI paths must reject a decomposition that differs
// between ranks, before they touch the container.
fn issue38_named_mpi_cases<C>(world: &C, dir: &Path, failures: &mut Vec<String>)
where
    C: Communicator + CommunicatorCollectives,
{
    let size = usize::try_from(world.size()).unwrap();
    if size == 1 {
        if world.rank() == 0 {
            eprintln!("issue38 skipped: 1 rank");
        }
        return;
    }

    let read_path = dir.join("issue38-named-read.pio");
    reset(world, &read_path);
    let source = decomposition_array(world, [0, 1], None);
    write_mpi_named(&read_path, "field", source.view()).unwrap();
    world.barrier();

    let mut destination = decomposition_array(world, mismatched_decomposition(world), Some(-888));
    let before = destination.as_slice().to_vec();
    let result = read_mpi_named(&read_path, "field", destination.view_mut());
    let ok = matches!(
        result,
        Err(NamedIoError::Io(IoError::CollectiveDescriptorMismatch))
    ) && destination.as_slice() == before.as_slice();
    record_case(
        world,
        failures,
        "default_named_mpi_read_decomposition_mismatch",
        ok,
        &format!("{result:?}"),
    );

    let mut recovered = decomposition_array(world, [1, 0], Some(-888));
    let result = read_mpi_named(&read_path, "field", recovered.view_mut());
    let ok = result.is_ok() && decomposition_values_match(&recovered);
    record_case(
        world,
        failures,
        "default_named_mpi_read_decomposition_mismatch/recovery",
        ok,
        &format!("{result:?}"),
    );

    let before_append = root_read(world, &read_path);
    let source = decomposition_array(world, mismatched_decomposition(world), None);
    let result = append_mpi_named(&read_path, "other", source.view());
    world.barrier();
    let after_append = root_read(world, &read_path);
    let unchanged = world.rank() != 0 || after_append == before_append;
    let ok = matches!(
        result,
        Err(NamedIoError::Io(IoError::CollectiveDescriptorMismatch))
    ) && unchanged;
    record_case(
        world,
        failures,
        "default_named_mpi_append_decomposition_mismatch",
        ok,
        &format!("{result:?} unchanged={unchanged}"),
    );

    let source = decomposition_array(world, [0, 1], None);
    let result = append_mpi_named(&read_path, "other_ok", source.view());
    record_case(
        world,
        failures,
        "default_named_mpi_append_decomposition_mismatch/recovery",
        result.is_ok(),
        &format!("{result:?}"),
    );

    let mut recovered = decomposition_array(world, [0, 1], Some(0));
    let result = read_mpi_named(&read_path, "field", recovered.view_mut());
    let ok = result.is_ok() && decomposition_values_match(&recovered);
    record_case(
        world,
        failures,
        "default_named_mpi_append_decomposition_mismatch/recovery_field",
        ok,
        &format!("{result:?}"),
    );

    let write_path = dir.join("issue38-named-write.pio");
    reset(world, &write_path);
    let source = decomposition_array(world, mismatched_decomposition(world), None);
    let result = write_mpi_named(&write_path, "field", source.view());
    world.barrier();
    let absent = if world.rank() == 0 {
        write_path
            .try_exists()
            .map(|exists| !exists)
            .unwrap_or(false)
    } else {
        true
    };
    let ok = matches!(
        result,
        Err(NamedIoError::Io(IoError::CollectiveDescriptorMismatch))
    ) && absent;
    record_case(
        world,
        failures,
        "default_named_mpi_write_decomposition_mismatch",
        ok,
        &format!("{result:?} file_absent={absent}"),
    );

    let recovery_path = dir.join("issue38-named-write-recovery.pio");
    reset(world, &recovery_path);
    let source = decomposition_array(world, [0, 1], None);
    let result = write_mpi_named(&recovery_path, "field", source.view());
    record_case(
        world,
        failures,
        "default_named_mpi_write_decomposition_mismatch/recovery",
        result.is_ok(),
        &format!("{result:?}"),
    );
}

#[test]
fn named_mpi_matrix() {
    eprintln!("named_mpi:start");
    let universe = mpi::initialize().expect("MPI initialize once");
    let world = universe.world();
    let size = world.size() as usize;
    let dir = owned_temp_dir(&world, "pencil-named-mpi");
    let path = dir.join("named.pio");
    let mut failures = Vec::new();

    let a = make_i32(&world, [size, 1], [4, 5], [2]);
    let agree = |ok: bool| {
        let mut all_ok = 0;
        world.all_reduce_into(&i32::from(ok), &mut all_ok, SystemOperation::min());
        all_ok == 1
    };

    // P1: a record whose wire-order [spatial..., extra...] product overflows
    // before reaching its trailing zero must be rejected before any commit.
    // The writer must not accept it merely because the global and the extra
    // products are computed separately. The legal control reaches its zero
    // before any overflowing partial product.
    let empty_axis = (1usize << (usize::BITS / 2 - 1)) - 1;
    let empty_pencil = Pencil::<2, 2>::new(a.pencil().topology().clone(), [2, 1], [0, 1]).unwrap();
    let empty = PencilArray::from_elem(
        empty_pencil.clone(),
        ExtraShape::new([empty_axis, empty_axis, 3, 0]).unwrap(),
        0i32,
    )
    .unwrap();
    let control = PencilArray::from_elem(
        empty_pencil.clone(),
        ExtraShape::new([empty_axis, empty_axis, 0, 3]).unwrap(),
        -1i32,
    )
    .unwrap();
    let fresh_path = dir.join("empty-wire-fresh.pio");
    let append_path = dir.join("empty-wire-append.pio");
    reset(&world, &fresh_path);
    let fresh = write_mpi_named(&fresh_path, "empty-wire", empty.view());
    let fresh_exists = root_try_exists(&world, &fresh_path);
    reset(&world, &append_path);
    let seed = write_mpi_named(&append_path, "seed", a.view());
    let seed_ok = i32::from(seed.is_ok());
    let mut seed_all = 0;
    world.all_reduce_into(&seed_ok, &mut seed_all, SystemOperation::min());
    if seed_all != 1 {
        panic!("named empty-wire seed setup failed: {seed:?}");
    }
    let append_before = root_read_status(&world, &append_path);
    let append = append_mpi_named(&append_path, "empty-wire", empty.view());
    let append_after = root_read_status(&world, &append_path);
    reset(&world, &fresh_path);
    reset(&world, &append_path);
    if let Err(error) = &fresh_exists {
        panic!("named empty-wire existence observation failed: {error}");
    }
    if let Err(error) = &append_before {
        panic!("named empty-wire byte observation failed: {error}");
    }
    if let Err(error) = &append_after {
        panic!("named empty-wire byte observation failed: {error}");
    }
    let fresh_ok = agree(matches!(
        &fresh,
        Err(NamedIoError::Io(IoError::SizeLimit {
            what: "global element count"
        }))
    ));
    assert!(
        fresh_ok,
        "CM_NAMED_RECORD_PREFIX rank={} actual={:?} expected=SizeLimit",
        world.rank(),
        fresh
    );
    let append_ok = agree(matches!(
        &append,
        Err(NamedIoError::Io(IoError::SizeLimit {
            what: "global element count"
        }))
    ));
    assert!(
        append_ok,
        "CM_NAMED_RECORD_PREFIX rank={} actual={:?} expected=SizeLimit",
        world.rank(),
        append
    );
    let fresh_missing_ok = agree(matches!(&fresh_exists, Ok(false)));
    assert!(
        fresh_missing_ok,
        "rejected fresh empty record must not create the file: {fresh_exists:?}"
    );
    let append_unchanged = if world.rank() == 0 {
        append_before.as_ref().ok() == append_after.as_ref().ok()
    } else {
        true
    };
    let append_unchanged_ok = agree(append_unchanged);
    assert!(
        append_unchanged_ok,
        "rejected empty append must leave every byte unchanged"
    );
    let control_path = dir.join("empty-wire-control.pio");
    reset(&world, &control_path);
    let control_write = write_mpi_named(&control_path, "control", control.view());
    let mut control_read = PencilArray::from_elem(
        empty_pencil,
        ExtraShape::new([empty_axis, empty_axis, 0, 3]).unwrap(),
        -2i32,
    )
    .unwrap();
    let control_load = read_mpi_named(&control_path, "control", control_read.view_mut());
    let control_write_ok = agree(control_write.is_ok());
    let control_load_ok = agree(control_load.is_ok());
    let control_empty_ok = agree(control_read.as_slice().is_empty());
    assert!(
        control_write_ok,
        "legal zero-reached empty record: {control_write:?}"
    );
    assert!(
        control_load_ok,
        "legal empty record round trip: {control_load:?}"
    );
    assert!(control_empty_ok);

    reset(&world, &path);
    let slash = write_mpi_named(&path, "utf8/α", a.view());
    check(
        &world,
        &mut failures,
        "UTF8 slash name should be accepted",
        slash.is_ok(),
    );
    let mut unicode = make_i32(&world, [size, 1], [4, 5], [2]);
    unicode.as_mut_slice().fill(-5);
    read_mpi_named(&path, "utf8/α", unicode.view_mut()).unwrap();
    assert_i32(&unicode, 2);
    reset(&world, &path);
    let a_write = write_mpi_named(&path, "A", a.view());
    let a_write_ok = agree(a_write.is_ok());
    check(&world, &mut failures, "write A", a_write.is_ok());
    if !a_write_ok {
        panic!("named first record write failed before the wire observation: {a_write:?}");
    }
    let (wire_rank, wire_size) =
        wire_rank_size(&world).unwrap_or_else(|error| panic!("named wire setup failed: {error}"));
    let actual = match named_wire(&world, &path) {
        Ok(actual) => actual,
        Err(error) => panic!("named wire observation failed: {error}"),
    };
    if actual != "PIONAM04/4,PIOREC04/4" {
        // Stop every rank before the first failure: close the owned files, drop
        // every MPI object, finalize, and only then assert the native wire
        // value. The panic header is followed directly by the canonical line.
        cleanup_owned_temp_dir(&world, &dir);
        drop(unicode);
        drop(control_read);
        drop(control);
        drop(empty);
        drop(a);
        drop(universe);
        panic!(
            "CM_NAMED_V4_WIRE rank={wire_rank} size={wire_size} actual={actual} expected=PIONAM04/4,PIOREC04/4"
        );
    }
    let baseline = root_bytes(&world, &path);

    let reader_p = Pencil::<2, 2>::new_permuted(
        MpiTopology::new(&world, [1, size]).unwrap(),
        [4, 5],
        [1, 0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let mut ar = PencilArray::from_elem(reader_p, ExtraShape::new([2]).unwrap(), -77).unwrap();
    let read_a = read_mpi_named(&path, "A", ar.view_mut());
    check(&world, &mut failures, "read A changed grid", read_a.is_ok());
    if read_a.is_ok() {
        assert_i32(&ar, 2);
    }

    let bpath = &path;
    let bp =
        Pencil::<2, 2>::new(MpiTopology::new(&world, [size, 1]).unwrap(), [3, 4], [0, 1]).unwrap();
    let b = PencilArray::from_elem(bp, ExtraShape::scalar(), 3.25f64).unwrap();
    check(
        &world,
        &mut failures,
        "append B distinct dtype/global shape",
        append_mpi_named(bpath, "B", b.view()).is_ok(),
    );
    let raw = root_bytes(&world, bpath);
    check(
        &world,
        &mut failures,
        "raw v4 oracle",
        raw.get(0..8) == Some(b"PIONAM04")
            && raw.get(8..16) == Some(&4u64.to_le_bytes())
            && raw.get(32..40) == Some(b"PIOREC04")
            && raw.get(40..48) == Some(&4u64.to_le_bytes()),
    );
    assert_eq!(&raw[..baseline.len()], baseline.as_slice());
    raw_oracle(&raw);
    let brp = Pencil::<2, 2>::new_permuted(
        MpiTopology::new(&world, [1, size]).unwrap(),
        [3, 4],
        [1, 0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let mut br = PencilArray::from_elem(brp, ExtraShape::scalar(), -2f64).unwrap();
    read_mpi_named(&path, "B", br.view_mut()).unwrap();
    assert!(br.as_slice().iter().all(|&v| v == 3.25));
    read_mpi_named(&path, "A", ar.view_mut()).unwrap();
    assert_i32(&ar, 2);
    let before = raw.clone();
    let duplicate = append_mpi_named(&path, "A", a.view());
    // Every rank must call root_bytes unconditionally: its broadcasts and the
    // check() reduction must reach all ranks in the same order even when the
    // rank-local outcome differs.
    let after = root_bytes(&world, &path);
    check(
        &world,
        &mut failures,
        "duplicate rejected",
        matches!(duplicate, Err(NamedIoError::DuplicateName)) && after == before,
    );

    let missing = dir.join("missing.pio");
    reset(&world, &missing);
    let old = ar.as_slice().to_vec();
    let e = read_mpi_named(&missing, "A", ar.view_mut());
    check(
        &world,
        &mut failures,
        "missing and target unchanged",
        matches!(e, Err(NamedIoError::NotFound | NamedIoError::Io(_)))
            && ar.as_slice() == old.as_slice(),
    );

    let mismatch_before = root_bytes(&world, &path);
    let op = if world.rank() == 0 {
        write_mpi(&path, a.view()).map_err(NamedIoError::Io)
    } else {
        append_mpi_named(&path, "X", a.view())
    };
    let after_op = root_bytes(&world, &path);
    check(
        &world,
        &mut failures,
        "old/new operation rank mismatch",
        op.is_err() && after_op == mismatch_before,
    );
    world.barrier();
    let name = if world.rank() == 0 {
        "name-a"
    } else {
        "name-b"
    };
    let mismatch = if size == 1 {
        None
    } else {
        Some(append_mpi_named(&path, name, a.view()))
    };
    let after_mismatch = root_bytes(&world, &path);
    check(
        &world,
        &mut failures,
        "name mismatch recovery",
        size == 1 || (mismatch.unwrap().is_err() && after_mismatch == mismatch_before),
    );
    world.barrier();
    let type_array =
        PencilArray::from_elem(a.pencil().clone(), ExtraShape::new([2]).unwrap(), 1i64).unwrap();
    let layout_array = PencilArray::from_elem(
        Pencil::<2, 2>::new(a.pencil().topology().clone(), [4, 6], [0, 1]).unwrap(),
        ExtraShape::new([2]).unwrap(),
        1i32,
    )
    .unwrap();
    if size > 1 {
        let typ = if world.rank() == 0 {
            append_mpi_named(&path, "type", a.view())
        } else {
            append_mpi_named(&path, "type", type_array.view())
        };
        assert!(typ.is_err());
        let layout = if world.rank() == 0 {
            append_mpi_named(&path, "shape", a.view())
        } else {
            append_mpi_named(&path, "shape", layout_array.view())
        };
        assert!(layout.is_err());
        let key = if world.rank() == 0 { "" } else { "valid" };
        assert!(append_mpi_named(&path, key, a.view()).is_err());
        let other_path = dir.join("other.pio");
        let chosen_path = if world.rank() == 0 {
            &path
        } else {
            &other_path
        };
        assert!(append_mpi_named(chosen_path, "path", a.view()).is_err());
        assert_eq!(root_bytes(&world, &path), mismatch_before);
    }
    check(
        &world,
        &mut failures,
        "append recovery",
        append_mpi_named(&path, "recovery", a.view()).is_ok(),
    );

    // Empty extras/ranks are valid and remain readable.
    let zpath = dir.join("zero.pio");
    reset(&world, &zpath);
    let z = make_i32(&world, [size, 1], [2, 2], [0]);
    let zw = write_mpi_named(&zpath, "zero", z.view());
    check(&world, &mut failures, "empty extras/ranks", zw.is_ok());
    let mut zr = make_i32(&world, [1, size], [2, 2], [0]);
    read_mpi_named(&zpath, "zero", zr.view_mut()).unwrap();
    for name in ["", "bad\0key", &"x".repeat(1025)] {
        let unchanged = root_bytes(&world, &path);
        assert!(matches!(
            append_mpi_named(&path, name, a.view()),
            Err(NamedIoError::InvalidName)
        ));
        assert_eq!(root_bytes(&world, &path), unchanged);
        let before = ar.as_slice().to_vec();
        assert!(read_mpi_named(&path, name, ar.view_mut()).is_err());
        assert_eq!(ar.as_slice(), before);
    }
    let old = ar.as_slice().to_vec();
    assert!(matches!(
        read_mpi_named(&path, "absent", ar.view_mut()),
        Err(NamedIoError::NotFound)
    ));
    assert_eq!(ar.as_slice(), old);
    assert!(read_mpi_named(&path, "B", ar.view_mut()).is_err());
    assert_eq!(ar.as_slice(), old);

    // A malformed/incomplete tail is rejected without changing the file; the first record remains readable.
    if world.rank() == 0 {
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"tail")
            .unwrap();
    }
    world.barrier();
    let malformed = root_bytes(&world, &path);
    let tail = append_mpi_named(&path, "tail", a.view());
    let after_tail = root_bytes(&world, &path);
    check(
        &world,
        &mut failures,
        "malformed tail append rejected unchanged",
        tail.is_err() && after_tail == malformed,
    );
    let mut again = PencilArray::from_elem(
        Pencil::<2, 2>::new(MpiTopology::new(&world, [1, size]).unwrap(), [4, 5], [1, 0]).unwrap(),
        ExtraShape::new([2]).unwrap(),
        0,
    )
    .unwrap();
    let good = read_mpi_named(&path, "A", again.view_mut());
    check(
        &world,
        &mut failures,
        "read A with incomplete tail",
        good.is_ok(),
    );

    assert_i32(&again, 2);
    let bstart = baseline.len();
    let mut bad_tails = Vec::new();
    for (offset, value) in [
        (8, 99),
        (16, u64::MAX),
        (24, u64::MAX),
        (32, 1),
        (40, u64::MAX),
        (48, 99),
        (56, 1),
        (64, 1),
        (73, u64::MAX),
    ] {
        let mut corrupt = raw.clone();
        corrupt[bstart + offset..bstart + offset + 8].copy_from_slice(&value.to_le_bytes());
        bad_tails.push(corrupt);
    }
    for cut in [bstart + 1, bstart + 72, raw.len() - 8, raw.len() - 1] {
        bad_tails.push(raw[..cut].to_vec());
    }
    for corrupt in bad_tails {
        if world.rank() == 0 {
            std::fs::write(&path, &corrupt).unwrap();
        }
        world.barrier();
        read_mpi_named(&path, "A", again.view_mut()).unwrap();
        assert_i32(&again, 2);
        assert!(matches!(
            append_mpi_named(&path, "new", a.view()),
            Err(NamedIoError::InvalidTail)
        ));
        assert_eq!(root_bytes(&world, &path), corrupt);
        let before = again.as_slice().to_vec();
        assert!(read_mpi_named(&path, "B", again.view_mut()).is_err());
        assert_eq!(again.as_slice(), before);
    }
    // A plausible record header whose end cannot fit MPI_Offset is not a
    // committed record, even in a sparse file larger than the former cap.
    if world.rank() == 0 {
        let mut overflow = raw.clone();
        overflow[bstart + 40..bstart + 48].copy_from_slice(&(i64::MAX as u64).to_le_bytes());
        std::fs::write(&path, &overflow).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(1024 * 1024 * 1024 + 1)
            .unwrap();
    }
    world.barrier();
    read_mpi_named(&path, "A", again.view_mut()).unwrap();
    assert_i32(&again, 2);
    assert!(matches!(
        append_mpi_named(&path, "oversized-tail", a.view()),
        Err(NamedIoError::InvalidTail)
    ));
    if world.rank() == 0 {
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            1024 * 1024 * 1024 + 1
        );
    }
    world.barrier();

    let large_path = dir.join("sparse-valid.pio");
    let fixture = if world.rank() == 0 {
        sparse_fixture(&large_path).and_then(|()| sparse_snapshot(&large_path))
    } else {
        Ok(Vec::new())
    };
    let mut fixture_ok = i32::from(fixture.is_ok());
    world.process_at_rank(0).broadcast_into(&mut fixture_ok);
    if fixture_ok == 1 {
        let before = fixture.unwrap();
        let appended = append_mpi_named(&large_path, "small", a.view());
        check(
            &world,
            &mut failures,
            "append beyond 1 GiB",
            appended.is_ok(),
        );
        again.as_mut_slice().fill(-99);
        let read = read_mpi_named(&large_path, "small", again.view_mut());
        check(&world, &mut failures, "read beyond 1 GiB", read.is_ok());
        if read.is_ok() {
            assert_i32(&again, 2);
        }
        check(
            &world,
            &mut failures,
            "large record remains indexed",
            matches!(
                append_mpi_named(&large_path, "large", a.view()),
                Err(NamedIoError::DuplicateName)
            ),
        );
        let unchanged = world.rank() != 0
            || (|| -> std::io::Result<bool> {
                Ok(sparse_snapshot(&large_path)? == before
                    && std::fs::metadata(&large_path)?.len()
                        == LARGE_END + (baseline.len() - 32 + 4) as u64)
            })()
            .unwrap_or(false);
        check(
            &world,
            &mut failures,
            "large metadata and selected bytes unchanged; exact appended size",
            unchanged,
        );
    } else {
        eprintln!("sparse fixture creation failed: {fixture:?}");
        failures.push("sparse fixture creation failed collectively".into());
    }

    // v4 header rejection: an old container magic or version is a typed header
    // error on read, append, catalog and session open, before any payload read.
    let options = MpiIoOptions::default();
    let comm = a.pencil().topology().communicator();
    let mut header_dest =
        PencilArray::from_elem(a.pencil().clone(), ExtraShape::new([2]).unwrap(), -123).unwrap();
    let header_path = dir.join("v4-header-reject.pio");
    let mut header_images: Vec<(String, Vec<u8>)> = Vec::new();
    for (index, magic) in [b"PIONAM01", b"PIONAM02", b"PIONAM03"]
        .into_iter()
        .enumerate()
    {
        let mut image = raw.clone();
        image[..8].copy_from_slice(magic);
        header_images.push((format!("old file magic {}", index + 1), image));
    }
    for version in [1u64, 2, 3] {
        let mut image = raw.clone();
        image[8..16].copy_from_slice(&version.to_le_bytes());
        header_images.push((format!("old version {version}"), image));
    }
    for (label, image) in header_images {
        install_image(&world, &header_path, &image);
        header_dest.as_mut_slice().fill(-123);
        let sentinel = header_dest.as_slice().to_vec();
        let read = read_mpi_named(&header_path, "A", header_dest.view_mut());
        let read_ok = read.as_ref().err().is_some_and(is_header_error)
            && header_dest.as_slice() == sentinel.as_slice();
        check(&world, &mut failures, &format!("{label}: read A"), read_ok);
        let append = append_mpi_named(&header_path, "new", a.view());
        let append_ok = append.as_ref().err().is_some_and(is_header_error);
        check(
            &world,
            &mut failures,
            &format!("{label}: append"),
            append_ok,
        );
        let catalog = read_mpi_named_catalog(&header_path, comm);
        let catalog_ok = match &catalog {
            Err(CatalogError::Io(IoError::InvalidFile { reason })) => {
                *reason == "named container header"
            }
            _ => false,
        };
        check(
            &world,
            &mut failures,
            &format!("{label}: catalog"),
            catalog_ok,
        );
        let read_open = match MpiFileSession::open_read(comm, &header_path, &options) {
            Ok(mut session) => {
                let _ = session.close();
                false
            }
            Err(MpiSessionError::Named(error)) => is_header_error(&error),
            Err(_) => false,
        };
        check(
            &world,
            &mut failures,
            &format!("{label}: open_read"),
            read_open,
        );
        let append_open = match MpiFileSession::open_append(comm, &header_path, &options) {
            Ok(mut session) => {
                let _ = session.close();
                false
            }
            Err(MpiSessionError::Named(error)) => is_header_error(&error),
            Err(_) => false,
        };
        check(
            &world,
            &mut failures,
            &format!("{label}: open_append"),
            append_open,
        );
    }

    // A v4 container whose second record alone carries the old record version:
    // the first record stays readable, the second is NotFound into a
    // type/shape-matching sentinel, strict catalogs and append/open_append are
    // InvalidTail, and open_read keeps the committed prefix.
    let second_old_path = dir.join("v4-second-old-version.pio");
    let mut second_old = raw.clone();
    second_old[bstart + 8..bstart + 16].copy_from_slice(&2u64.to_le_bytes());
    install_image(&world, &second_old_path, &second_old);
    header_dest.as_mut_slice().fill(-123);
    let first_read = read_mpi_named(&second_old_path, "A", header_dest.view_mut());
    let first_ok = first_read.is_ok() && header_dest.as_slice() == a.as_slice();
    check(
        &world,
        &mut failures,
        "old second record: first record known values",
        first_ok,
    );
    br.as_mut_slice().fill(-2.0);
    let second_before = br.as_slice().to_vec();
    let second_read = read_mpi_named(&second_old_path, "B", br.view_mut());
    let second_ok = matches!(second_read, Err(NamedIoError::NotFound))
        && br.as_slice() == second_before.as_slice();
    check(
        &world,
        &mut failures,
        "old second record: NotFound and destination unchanged",
        second_ok,
    );
    let catalog = read_mpi_named_catalog(&second_old_path, comm);
    check(
        &world,
        &mut failures,
        "old second record: path catalog",
        matches!(catalog, Err(CatalogError::InvalidTail)),
    );
    let append = append_mpi_named(&second_old_path, "new", a.view());
    check(
        &world,
        &mut failures,
        "old second record: path append",
        matches!(append, Err(NamedIoError::InvalidTail)),
    );
    let append_open = match MpiFileSession::open_append(comm, &second_old_path, &options) {
        Ok(mut session) => {
            let _ = session.close();
            false
        }
        Err(MpiSessionError::Named(error)) => matches!(error, NamedIoError::InvalidTail),
        Err(_) => false,
    };
    check(
        &world,
        &mut failures,
        "old second record: open_append",
        append_open,
    );
    header_dest.as_mut_slice().fill(-123);
    let prefix = match MpiFileSession::open_read(comm, &second_old_path, &options) {
        Ok(mut session) => {
            let read = session.read_named("A", header_dest.view_mut());
            let read_ok = read.is_ok() && header_dest.as_slice() == a.as_slice();
            let catalog = session.catalog();
            let close = session.close();
            (
                read_ok,
                matches!(
                    catalog,
                    Err(MpiSessionError::Named(NamedIoError::InvalidTail))
                ),
                close.is_ok(),
            )
        }
        Err(_) => (false, false, false),
    };
    check(
        &world,
        &mut failures,
        "old second record: open_read prefix",
        prefix.0,
    );
    check(
        &world,
        &mut failures,
        "old second record: session catalog",
        prefix.1,
    );
    check(
        &world,
        &mut failures,
        "old second record: session close",
        prefix.2,
    );

    issue38_named_mpi_cases(&world, &dir, &mut failures);
    cleanup_owned_temp_dir(&world, &dir);
    if !failures.is_empty() {
        panic!("named MPI failures: {failures:?}");
    }
    world.barrier();
    if world.rank() == 0 {
        eprintln!("\nNAMED_MPI_PASSED ranks={}", world.size());
    }
    world.barrier();
}
