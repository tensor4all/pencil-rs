use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mpi::collective::{CommunicatorCollectives, Root, SystemOperation};
use mpi::traits::Communicator;
use pencil_array::{
    AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray, PencilArrayView,
    PencilArrayViewMut,
};

// Each test binary uses only the helpers it needs.
#[allow(dead_code)]
pub(crate) fn all_ranks<C: CommunicatorCollectives>(world: &C, ok: bool) -> bool {
    let mut all_ok = 0;
    world.all_reduce_into(&i32::from(ok), &mut all_ok, SystemOperation::min());
    all_ok == 1
}

#[allow(dead_code)]
fn root_result<C, T, F>(world: &C, peer_err: &str, operation: F) -> Result<T, String>
where
    C: CommunicatorCollectives,
    T: Default,
    F: FnOnce() -> Result<T, String>,
{
    let local = if world.rank() == 0 {
        operation()
    } else {
        Ok(T::default())
    };
    if !all_ranks(world, local.is_ok()) {
        return Err(local.err().unwrap_or_else(|| peer_err.to_owned()));
    }
    Ok(local.unwrap_or_default())
}

#[allow(dead_code)]
pub(crate) fn root_status<C, F>(world: &C, operation: F)
where
    C: CommunicatorCollectives,
    F: FnOnce() -> Result<(), String>,
{
    if let Err(error) = root_result(world, "", operation) {
        panic!("root operation failed: {error}");
    }
}

#[allow(dead_code)]
pub(crate) fn root_read_status<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<Vec<u8>, String> {
    root_result(world, "peer root read failed", || {
        std::fs::read(path).map_err(|error| error.to_string())
    })
}

#[allow(dead_code)]
pub(crate) fn root_read<C: CommunicatorCollectives>(world: &C, path: &Path) -> Vec<u8> {
    root_read_status(world, path).unwrap_or_else(|error| panic!("root file read failed: {error}"))
}

#[allow(dead_code)]
pub(crate) fn root_write<C: CommunicatorCollectives>(world: &C, path: &Path, bytes: &[u8]) {
    root_status(world, || {
        std::fs::write(path, bytes).map_err(|error| error.to_string())
    });
    world.barrier();
}

#[allow(dead_code)]
pub(crate) fn root_try_exists<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<bool, String> {
    let local = root_result(world, "peer root existence observation failed", || {
        path.try_exists().map_err(|error| error.to_string())
    })?;
    let mut exists = i32::from(local);
    world.process_at_rank(0).broadcast_into(&mut exists);
    Ok(exists != 0)
}

#[allow(dead_code)]
pub(crate) fn root_bytes<C, F>(world: &C, op: F) -> Result<Vec<u8>, String>
where
    C: CommunicatorCollectives,
    F: FnOnce() -> Result<Vec<u8>, String>,
{
    let (mut bytes, mut len) = root_result(world, "peer root read failed", || {
        op().and_then(|bytes| {
            let len = i32::try_from(bytes.len()).map_err(|error| error.to_string())?;
            Ok((bytes, len))
        })
    })?;
    world.process_at_rank(0).broadcast_into(&mut len);
    bytes.resize(len as usize, 0);
    world.process_at_rank(0).broadcast_into(&mut bytes[..]);
    Ok(bytes)
}

#[allow(dead_code)]
pub(crate) fn root_image_status<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<Vec<u8>, String> {
    root_bytes(world, || {
        std::fs::read(path).map_err(|error| error.to_string())
    })
}

#[allow(dead_code)]
pub(crate) fn root_image<C: CommunicatorCollectives>(world: &C, path: &Path) -> Vec<u8> {
    root_image_status(world, path)
        .unwrap_or_else(|error| panic!("root image observation failed: {error}"))
}

#[allow(dead_code)]
pub(crate) fn u64_word(bytes: &[u8], index: usize) -> u64 {
    u64::from_le_bytes(bytes[index * 8..(index + 1) * 8].try_into().unwrap())
}

#[allow(dead_code)]
pub(crate) fn put_u64_word(bytes: &mut [u8], index: usize, value: u64) {
    bytes[index * 8..(index + 1) * 8].copy_from_slice(&value.to_le_bytes());
}

#[allow(dead_code)]
pub(crate) fn views<T, const N: usize, const M: usize>(
    arrays: &[PencilArray<T, N, M>],
) -> Vec<PencilArrayView<'_, T, N, M>> {
    arrays.iter().map(PencilArray::view).collect()
}

#[allow(dead_code)]
pub(crate) fn views_mut<T, const N: usize, const M: usize>(
    arrays: &mut [PencilArray<T, N, M>],
) -> Vec<PencilArrayViewMut<'_, T, N, M>> {
    arrays.iter_mut().map(PencilArray::view_mut).collect()
}

#[allow(dead_code)]
pub(crate) fn assert_eq_slices<T: PartialEq + Debug, const N: usize, const M: usize>(
    actual: &[PencilArray<T, N, M>],
    expected: &[PencilArray<T, N, M>],
) {
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.as_slice(), b.as_slice());
    }
}

#[allow(dead_code)]
pub(crate) fn assert_eq_saved<T: PartialEq + Debug, const N: usize, const M: usize>(
    actual: &[PencilArray<T, N, M>],
    expected: &[Vec<T>],
) {
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.as_slice(), b.as_slice());
    }
}

#[allow(dead_code)]
pub(crate) fn wire_rank_size<C: Communicator + CommunicatorCollectives>(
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
    if !all_ranks(world, local) {
        return Err(format!(
            "Open MPI world environment disagrees with Rust MPI rank={rank} size={size}"
        ));
    }
    Ok((rank, size))
}

#[allow(dead_code)]
pub(crate) fn make_i32<C: Communicator>(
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
                    (e * 10_000 + (r[0].start + x) * 100 + r[1].start + y) as i32;
            }
        }
    }
    a
}

#[allow(dead_code)]
pub(crate) fn assert_i32(a: &PencilArray<i32, 2, 2>, extra: usize) {
    let v = a.view();
    let r = v.pencil().local_ranges().clone();
    for e in 0..extra {
        for x in 0..r[0].len() {
            for y in 0..r[1].len() {
                assert_eq!(
                    v.get_local(&[e], [x, y]),
                    Some(&((e * 10_000 + (r[0].start + x) * 100 + r[1].start + y) as i32))
                );
            }
        }
    }
}

#[allow(dead_code)]
pub(crate) fn assert_i32_values(array: &PencilArray<i32, 2, 2>) {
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

#[allow(dead_code)]
pub(crate) fn root_absent<C: Communicator>(world: &C, path: &Path) -> bool {
    world.rank() != 0 || path.try_exists().map(|exists| !exists).unwrap_or(false)
}

#[allow(dead_code)]
pub(crate) fn reset_file<C>(world: &C, path: &Path)
where
    C: CommunicatorCollectives,
{
    root_status(world, || match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.to_string()),
    });
    world.barrier();
}

#[allow(dead_code)]
pub(crate) fn run_scalar_case<C, T, F>(
    world: &C,
    directory: &Path,
    name: &str,
    make_value: F,
    write: impl FnOnce(&Path, PencilArrayView<'_, T, 2, 2>),
    read: impl FnOnce(&Path, PencilArrayViewMut<'_, T, 2, 2>),
) where
    C: Communicator + CommunicatorCollectives,
    T: Clone + Debug + PartialEq,
    F: Fn(usize, usize) -> T,
{
    let size = usize::try_from(world.size()).unwrap();
    let path = directory.join(name);
    reset_file(world, &path);
    let writer_topology = MpiTopology::<2>::new(world, [size, 1]).unwrap();
    let writer_pencil = Pencil::<2, 2>::new_permuted(
        writer_topology,
        [4, 5],
        [0, 1],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let mut source =
        PencilArray::from_elem(writer_pencil, ExtraShape::scalar(), make_value(0, 0)).unwrap();
    {
        let mut view = source.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for x in 0..ranges[0].len() {
            for y in 0..ranges[1].len() {
                *view.get_local_mut(&[], [x, y]).unwrap() =
                    make_value(ranges[0].start + x, ranges[1].start + y);
            }
        }
    }
    write(&path, source.view());
    world.barrier();
    let reader_topology = MpiTopology::<2>::new(world, [1, size]).unwrap();
    let reader_pencil = Pencil::<2, 2>::new(reader_topology, [4, 5], [1, 0]).unwrap();
    let mut destination =
        PencilArray::from_elem(reader_pencil, ExtraShape::scalar(), make_value(9, 9)).unwrap();
    read(&path, destination.view_mut());
    let view = destination.view();
    let ranges = view.pencil().local_ranges().clone();
    for x in 0..ranges[0].len() {
        for y in 0..ranges[1].len() {
            assert_eq!(
                view.get_local(&[], [x, y]),
                Some(&make_value(ranges[0].start + x, ranges[1].start + y)),
            );
        }
    }
    world.barrier();
}

/// Builds the Issue #38 fixture: grid `[size, 1]`, global shape `[2*size, 2*size]`.
///
/// `fill = None` stores the canonical value `x * (2*size) + y` at global
/// coordinate `(x, y)`; `fill = Some(value)` stores `value` everywhere.
#[allow(dead_code)]
pub(crate) fn decomposition_array<C>(
    world: &C,
    decomposition: [usize; 2],
    fill: Option<i32>,
) -> PencilArray<i32, 2, 2>
where
    C: Communicator,
{
    let size = usize::try_from(world.size()).expect("world size fits usize");
    let extent = 2 * size;
    let topology = MpiTopology::<2>::new(world, [size, 1]).unwrap();
    let pencil = Pencil::<2, 2>::new(topology, [extent, extent], decomposition).unwrap();
    let mut array =
        PencilArray::from_elem(pencil, ExtraShape::scalar(), fill.unwrap_or_default()).unwrap();
    if fill.is_none() {
        let mut view = array.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for x in 0..ranges[0].len() {
            for y in 0..ranges[1].len() {
                let value = ((ranges[0].start + x) * extent + ranges[1].start + y) as i32;
                *view.get_local_mut(&[], [x, y]).unwrap() = value;
            }
        }
    }
    array
}

/// Returns the Issue #38 mismatched decomposition for the calling rank.
#[allow(dead_code)]
pub(crate) fn mismatched_decomposition<C>(world: &C) -> [usize; 2]
where
    C: Communicator,
{
    if world.rank() == 0 { [0, 1] } else { [1, 0] }
}

/// Returns whether every locally owned element holds the canonical value.
#[allow(dead_code)]
pub(crate) fn decomposition_values_match(array: &PencilArray<i32, 2, 2>) -> bool {
    let view = array.view();
    let ranges = view.pencil().local_ranges().clone();
    let extent = view.pencil().global_shape()[0];
    let mut ok = true;
    for x in 0..ranges[0].len() {
        for y in 0..ranges[1].len() {
            let value = ((ranges[0].start + x) * extent + ranges[1].start + y) as i32;
            ok &= view.get_local(&[], [x, y]) == Some(&value);
        }
    }
    ok
}

/// Reports one rank-local observation, then records a collective failure name.
#[allow(dead_code)]
pub(crate) fn record_family_case<C>(
    world: &C,
    family: &str,
    failures: &mut Vec<String>,
    name: &str,
    ok: bool,
    detail: &str,
) where
    C: CommunicatorCollectives,
{
    if !ok {
        let rank = world.rank();
        eprintln!("{family} {name} rank={rank}: {detail}");
    }
    let passed = all_ranks(world, ok);
    if world.rank() == 0 {
        eprintln!("{family} {name}: {}", if passed { "PASS" } else { "FAIL" });
    }
    if !passed {
        failures.push(name.to_owned());
    }
}

#[allow(dead_code)]
pub(crate) fn record_case<C>(
    world: &C,
    failures: &mut Vec<String>,
    name: &str,
    ok: bool,
    detail: &str,
) where
    C: CommunicatorCollectives,
{
    record_family_case(world, "issue38", failures, name, ok, detail);
}

#[allow(dead_code)]
pub(crate) fn run_decomposition_mismatch_scenario<C, W, R, E, P>(
    world: &C,
    directory: &Path,
    extension: &str,
    diagnostic_prefix: &str,
    write: W,
    read: R,
    is_descriptor_mismatch: P,
) -> Vec<String>
where
    C: Communicator + CommunicatorCollectives,
    W: for<'a> Fn(&Path, PencilArrayView<'a, i32, 2, 2>) -> Result<(), E>,
    R: for<'a> Fn(&Path, PencilArrayViewMut<'a, i32, 2, 2>) -> Result<(), E>,
    E: Debug,
    P: Fn(&E) -> bool,
{
    let mut failures = Vec::new();
    let size = usize::try_from(world.size()).unwrap();
    if size == 1 {
        if world.rank() == 0 {
            eprintln!("issue38 skipped: 1 rank");
        }
        return failures;
    }

    let read_path = directory
        .join("issue38-default-read")
        .with_extension(extension);
    reset_file(world, &read_path);
    let source = decomposition_array(world, [0, 1], None);
    write(&read_path, source.view()).unwrap();
    world.barrier();

    let mut destination = decomposition_array(world, mismatched_decomposition(world), Some(-888));
    let before = destination.as_slice().to_vec();
    let result = read(&read_path, destination.view_mut());
    let ok = result.as_ref().is_err_and(&is_descriptor_mismatch)
        && destination.as_slice() == before.as_slice();
    record_case(
        world,
        &mut failures,
        &format!("{diagnostic_prefix}_read_decomposition_mismatch"),
        ok,
        &format!("{result:?}"),
    );

    let mut recovered = decomposition_array(world, [1, 0], Some(-888));
    let result = read(&read_path, recovered.view_mut());
    let ok = result.is_ok() && decomposition_values_match(&recovered);
    record_case(
        world,
        &mut failures,
        &format!("{diagnostic_prefix}_read_decomposition_mismatch/recovery"),
        ok,
        &format!("{result:?}"),
    );

    let write_path = directory
        .join("issue38-default-write")
        .with_extension(extension);
    reset_file(world, &write_path);
    let source = decomposition_array(world, mismatched_decomposition(world), None);
    let result = write(&write_path, source.view());
    let local_ok = result.as_ref().is_err_and(&is_descriptor_mismatch);
    world.barrier();
    let absent = if world.rank() == 0 {
        write_path
            .try_exists()
            .map(|exists| !exists)
            .unwrap_or(false)
    } else {
        true
    };
    record_case(
        world,
        &mut failures,
        &format!("{diagnostic_prefix}_write_decomposition_mismatch"),
        local_ok && absent,
        &format!("{result:?} file_absent={absent}"),
    );

    let recovery_path = directory
        .join("issue38-default-write-recovery")
        .with_extension(extension);
    reset_file(world, &recovery_path);
    let source = decomposition_array(world, [0, 1], None);
    let result = write(&recovery_path, source.view());
    record_case(
        world,
        &mut failures,
        &format!("{diagnostic_prefix}_write_decomposition_mismatch/recovery"),
        result.is_ok(),
        &format!("{result:?}"),
    );

    failures
}

fn agree_broadcast_status<C, T, F>(world: &C, label: &str, op: F) -> T
where
    C: CommunicatorCollectives,
    T: Default,
    F: FnOnce() -> Result<T, String>,
{
    let res = if world.rank() == 0 {
        op()
    } else {
        Ok(T::default())
    };
    let mut status = i32::from(res.is_ok());
    world.process_at_rank(0).broadcast_into(&mut status);
    let mut all_ok = 0;
    world.all_reduce_into(&status, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        panic!(
            "owned test directory {label} failed: {}",
            res.err().unwrap_or_default()
        );
    }
    res.unwrap_or_default()
}

pub(crate) fn owned_temp_dir<C>(world: &C, prefix: &str) -> PathBuf
where
    C: Communicator + CommunicatorCollectives,
{
    let mut path =
        agree_broadcast_status(world, "setup", || create_unique_dir(prefix)).into_bytes();
    let mut length = i32::try_from(path.len()).expect("temporary path fits MPI count");
    world.process_at_rank(0).broadcast_into(&mut length);
    path.resize(
        usize::try_from(length).expect("temporary path length is non-negative"),
        0,
    );
    world.process_at_rank(0).broadcast_into(&mut path[..]);
    PathBuf::from(String::from_utf8(path).expect("temporary path is UTF-8"))
}

pub(crate) fn cleanup_owned_temp_dir<C>(world: &C, path: &Path)
where
    C: Communicator + CommunicatorCollectives,
{
    world.barrier();
    agree_broadcast_status(world, "cleanup", || {
        std::fs::remove_dir_all(path).map_err(|error| error.to_string())
    });
    world.barrier();
}

fn create_unique_dir(prefix: &str) -> Result<String, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let pid = std::process::id();
    let mut attempt = 0u64;
    loop {
        let path = std::env::temp_dir().join(format!("{prefix}-{nanos}-{pid}-{attempt}"));
        match std::fs::create_dir(&path) {
            Ok(()) => {
                return path.to_str().map(str::to_owned).ok_or_else(|| {
                    let _ = std::fs::remove_dir_all(&path);
                    "temporary path is not valid UTF-8".to_owned()
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                attempt = attempt.saturating_add(1);
            }
            Err(error) => return Err(error.to_string()),
        }
    }
}
