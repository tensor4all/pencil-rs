use std::sync::Arc;

use mpi::traits::*;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{CollectionIoError, IoError, read_mpi_collection, write_mpi_collection};
mod support;
use support::{assert_eq_saved, views as member_views, views_mut as member_views_mut};

fn collection_arrays<const D: usize>(
    pencil: &Arc<Pencil<D, 2>>,
    extra: &ExtraShape,
    count: usize,
    value: i32,
) -> Vec<PencilArray<i32, D, 2>> {
    (0..count)
        .map(|_| PencilArray::from_elem(Arc::clone(pencil), extra.clone(), value).unwrap())
        .collect()
}

fn fill_3d_members(
    arrays: &mut [PencilArray<i32, 3, 2>],
    e0_max: usize,
    e1_max: usize,
    val: fn(usize, usize, usize, usize, usize, usize) -> i32,
) {
    for (member, array) in arrays.iter_mut().enumerate() {
        let mut view = array.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for e0 in 0..e0_max {
            for e1 in 0..e1_max {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        for z in 0..ranges[2].len() {
                            *view.get_local_mut(&[e0, e1], [x, y, z]).unwrap() = val(
                                member,
                                e0,
                                e1,
                                ranges[0].start + x,
                                ranges[1].start + y,
                                ranges[2].start + z,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn check_3d_members(
    arrays: &[PencilArray<i32, 3, 2>],
    e0_max: usize,
    e1_max: usize,
    val: fn(usize, usize, usize, usize, usize, usize) -> i32,
) -> bool {
    let mut ok = true;
    for (member, array) in arrays.iter().enumerate() {
        let view = array.view();
        let ranges = view.pencil().local_ranges().clone();
        for e0 in 0..e0_max {
            for e1 in 0..e1_max {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        for z in 0..ranges[2].len() {
                            let expected = val(
                                member,
                                e0,
                                e1,
                                ranges[0].start + x,
                                ranges[1].start + y,
                                ranges[2].start + z,
                            );
                            ok &= view.get_local(&[e0, e1], [x, y, z]) == Some(&expected);
                        }
                    }
                }
            }
        }
    }
    ok
}

fn assert_size_limit(
    world: &mpi::topology::SimpleCommunicator,
    result: &Result<(), CollectionIoError>,
) {
    let expected_error = matches!(
        result,
        Err(CollectionIoError::Io(IoError::SizeLimit {
            what: "global element count"
        }))
    );
    assert!(
        support::all_ranks(world, expected_error),
        "CM_COLLECTION_EMPTY_WIRE assertion failed: expected SizeLimit(global element count), got {result:?}"
    );
}

#[test]
fn collections_are_single_payloads_and_atomic_reads() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let dir = support::owned_temp_dir(&world, "io-collections");
    let topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let pencil = Pencil::<2, 2>::new(topology.clone(), [3, 5], [0, 1]).unwrap();
    let reader = Pencil::<2, 2>::new_permuted(
        topology.clone(),
        [3, 5],
        [0, 1],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let comm = topology.communicator();

    // The member axis is the slowest wire axis: metadata is [extra..., count]
    // and the payload repeats spatial coordinates for member, e1, e0, z, y, x.
    {
        const COUNT: usize = 4;
        let member_extra = ExtraShape::new([3, 2]).unwrap();
        let writer_pencil = Pencil::<3, 2>::new(topology.clone(), [2, 3, 5], [0, 1]).unwrap();
        let permuted_reader = Pencil::<3, 2>::new_permuted(
            topology.clone(),
            [2, 3, 5],
            [0, 1],
            AxisPermutation::new([1, 2, 0]).unwrap(),
        )
        .unwrap();
        let mut source = collection_arrays(&writer_pencil, &member_extra, COUNT, 0);
        fill_3d_members(&mut source, 3, 2, member_last_value);
        let path = dir.join("member-last-collection.pio");
        write_mpi_collection(&path, comm, &member_views(&source)).unwrap();
        world.barrier();
        let bytes = support::root_read(&world, &path);
        let oracle = member_last_oracle(COUNT);
        support::root_status(&world, || {
            check_member_last_collection(&bytes, &[world.size() as u64, 1], &oracle)
        });
        world.barrier();
        let mut dest = collection_arrays(&permuted_reader, &member_extra, COUNT, -1);
        read_mpi_collection(&path, comm, &mut member_views_mut(&mut dest)).unwrap();
        assert!(
            support::all_ranks(&world, check_3d_members(&dest, 3, 2, member_last_value)),
            "CM_COLLECTION_COORDS assertion failed: member-last read coordinates"
        );
    }

    // Every rank reports the first member that differs from member zero.
    {
        let other = Pencil::<2, 2>::new(topology.clone(), [4, 5], [0, 1]).unwrap();
        let first = PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), 1).unwrap();
        let wrong = PencilArray::from_elem(other, ExtraShape::scalar(), 2).unwrap();
        let path = dir.join("incompatible-member.pio");
        let result = write_mpi_collection(&path, comm, &[first.view(), first.view(), wrong.view()]);
        assert!(
            support::all_ranks(
                &world,
                matches!(result, Err(CollectionIoError::Incompatible { index: 2 }))
            ),
            "CM_COLLECTION_INCOMPATIBLE assertion failed: {result:?}"
        );

        // Each comparison on its own: the layout (a permuted member of the same
        // length), the extra shape (same length, and both empty) and the caller's
        // communicator, which rejects member zero.
        let extra = |dims: &[usize]| {
            PencilArray::from_elem(pencil.clone(), ExtraShape::new(dims).unwrap(), 3).unwrap()
        };
        let (wide, tall, flat) = (extra(&[2, 1]), extra(&[1, 2]), extra(&[2]));
        let (empty, other_empty) = (extra(&[0, 1]), extra(&[0, 2]));
        let permuted = PencilArray::from_elem(reader.clone(), ExtraShape::scalar(), 1).unwrap();
        let other = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
        for (comm, members, index) in [
            (comm, vec![first.view(), permuted.view()], 1),
            (comm, vec![wide.view(), wide.view(), tall.view()], 2),
            (comm, vec![wide.view(), flat.view()], 1),
            (comm, vec![empty.view(), other_empty.view()], 1),
            (other.communicator(), vec![first.view()], 0),
        ] {
            let result = write_mpi_collection(&path, comm, &members);
            assert!(
                support::all_ranks(
                    &world,
                    matches!(result, Err(CollectionIoError::Incompatible { index: i }) if i == index)
                ),
                "CM_COLLECTION_INCOMPATIBLE assertion failed: member {index}: {result:?}"
            );
        }
    }

    // A zero extent after an overflowing prefix must still be an empty wire,
    // and the checked global count must reject it before a file is mutated.
    {
        const A: usize = i32::MAX as usize;
        let member_extra = ExtraShape::new([A, A, 3, 0]).unwrap();
        let overflow_pencil = Pencil::<2, 2>::new(topology.clone(), [2, 1], [0, 1]).unwrap();
        let empty: Vec<i32> = Vec::new();
        let source: Vec<_> = (0..2)
            .map(|_| {
                PencilArray::from_vec(overflow_pencil.clone(), member_extra.clone(), empty.clone())
                    .unwrap()
            })
            .collect();
        let views = member_views(&source);
        let fresh = dir.join("empty-wire-overflow-fresh.pio");
        support::reset_file(&world, &fresh);
        let result = write_mpi_collection(&fresh, comm, &views);
        assert_size_limit(&world, &result);
        world.barrier();
        support::root_status(&world, || {
            if fresh.exists() {
                Err("CM_COLLECTION_EMPTY_WIRE assertion failed: fresh path was created".to_owned())
            } else {
                Ok(())
            }
        });
        let existing = dir.join("empty-wire-overflow-existing.pio");
        support::reset_file(&world, &existing);
        support::root_status(&world, || {
            std::fs::write(&existing, b"collection-empty-wire-existing")
                .map_err(|error| error.to_string())
        });
        world.barrier();
        let before = support::root_read(&world, &existing);
        let result = write_mpi_collection(&existing, comm, &views);
        assert_size_limit(&world, &result);
        world.barrier();
        let after = support::root_read(&world, &existing);
        support::root_status(&world, || {
            if after != before {
                Err(
                    "CM_COLLECTION_EMPTY_WIRE assertion failed: existing file bytes changed"
                        .to_owned(),
                )
            } else {
                Ok(())
            }
        });
    }

    // `i64` members whose eight bytes all differ round-trip through the collection commit.
    {
        let wide = |c: usize, x: usize, y: usize| {
            -(((c * 100 + x * 10 + y + 1) as i64) << 40 | 0x0102_0304)
        };
        let mut source: Vec<_> = (0..2)
            .map(|_| PencilArray::from_elem(pencil.clone(), ExtraShape::scalar(), 0i64).unwrap())
            .collect();
        for (c, a) in source.iter_mut().enumerate() {
            let mut v = a.view_mut();
            let r = v.pencil().local_ranges().clone();
            for x in 0..r[0].len() {
                for y in 0..r[1].len() {
                    *v.get_local_mut(&[], [x, y]).unwrap() =
                        wide(c, x + r[0].start, y + r[1].start);
                }
            }
        }
        let path = dir.join("collection-i64.pio");
        write_mpi_collection(&path, comm, &member_views(&source)).unwrap();
        let mut dest: Vec<_> = (0..2)
            .map(|_| PencilArray::from_elem(reader.clone(), ExtraShape::scalar(), -1i64).unwrap())
            .collect();
        read_mpi_collection(&path, comm, &mut member_views_mut(&mut dest)).unwrap();
        let mut local_ok = true;
        for (c, a) in dest.iter().enumerate() {
            let v = a.view();
            let r = v.pencil().local_ranges();
            for x in 0..r[0].len() {
                for y in 0..r[1].len() {
                    local_ok &=
                        v.get_local(&[], [x, y]) == Some(&wide(c, x + r[0].start, y + r[1].start));
                }
            }
        }
        assert!(
            support::all_ranks(&world, local_ok),
            "CM_COLLECTION_COORDS assertion failed: i64 read coordinates"
        );
    }

    let tag2d = |c: usize, e: usize, x: usize, y: usize| (c * 1000 + e * 100 + x * 5 + y) as i32;
    for count in [1, 2, 3] {
        let extra = ExtraShape::new([2]).unwrap();
        let mut source = collection_arrays(&pencil, &extra, count, 0);
        for (c, a) in source.iter_mut().enumerate() {
            let mut v = a.view_mut();
            let r = v.pencil().local_ranges().clone();
            for e in 0..2 {
                for x in 0..r[0].len() {
                    for y in 0..r[1].len() {
                        *v.get_local_mut(&[e], [x, y]).unwrap() =
                            tag2d(c, e, x + r[0].start, y + r[1].start);
                    }
                }
            }
        }
        let preserved: Vec<_> = source.iter().map(|a| a.as_slice().to_vec()).collect();
        let views = member_views(&source);
        let mut dest = collection_arrays(&reader, &extra, count, -9);
        let path = dir.join(format!("collection-{count}.pio"));
        write_mpi_collection(&path, comm, &views).unwrap();
        let oracle: Vec<i32> = (0..count)
            .flat_map(|c| {
                (0..2).flat_map(move |e| {
                    (0..5).flat_map(move |y| (0..3).map(move |x| tag2d(c, e, x, y)))
                })
            })
            .collect();
        world.barrier();
        let bytes = support::root_read(&world, &path);
        support::root_status(&world, || {
            if bytes.len() < 72 {
                return Err("CM_COLLECTION_PAYLOAD assertion failed: short header".to_owned());
            }
            let offset = u64::from_le_bytes(bytes[64..72].try_into().unwrap()) as usize;
            if offset > bytes.len() {
                return Err(format!(
                    "CM_COLLECTION_PAYLOAD assertion failed: payload offset {offset} beyond {}",
                    bytes.len()
                ));
            }
            let actual: Vec<_> = bytes[offset..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            if actual != oracle {
                let i = actual
                    .iter()
                    .zip(&oracle)
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                return Err(format!(
                    "CM_COLLECTION_PAYLOAD assertion failed: first mismatch {i} actual {:?} expected {:?}",
                    actual.get(i),
                    oracle.get(i)
                ));
            }
            Ok(())
        });
        world.barrier();
        read_mpi_collection(&path, comm, &mut member_views_mut(&mut dest)).unwrap();
        let mut local_ok = true;
        for (c, a) in dest.iter().enumerate() {
            let v = a.view();
            let r = v.pencil().local_ranges();
            for e in 0..2 {
                for x in 0..r[0].len() {
                    for y in 0..r[1].len() {
                        local_ok &= v.get_local(&[e], [x, y])
                            == Some(&tag2d(c, e, x + r[0].start, y + r[1].start));
                    }
                }
            }
        }
        assert!(
            support::all_ranks(&world, local_ok),
            "CM_COLLECTION_COORDS assertion failed: 2D read coordinates"
        );
        if world.size() > 1 {
            let n = if world.rank() == 0 { count - 1 } else { count };
            assert!(write_mpi_collection(dir.join("count-bad.pio"), comm, &views[..n]).is_err());
            let mismatch = if world.rank() == 0 {
                pencil_io::read_mpi(&path, dest[0].view_mut()).is_err()
            } else {
                read_mpi_collection(&path, comm, &mut member_views_mut(&mut dest)).is_err()
            };
            assert!(mismatch);
        }
        let bad = PencilArray::from_elem(
            pencil.clone(),
            ExtraShape::new([if world.rank() == 0 { 3 } else { 2 }]).unwrap(),
            0i32,
        )
        .unwrap();
        assert!(
            write_mpi_collection(
                dir.join("member-bad.pio"),
                comm,
                &[source[0].view(), bad.view()]
            )
            .is_err()
        );
        assert!(write_mpi_collection::<_, i32, 2, 2>(&path, comm, &[]).is_err());
        #[cfg(feature = "parallel-hdf5")]
        let file_values: Vec<_> = dest.iter().map(|a| a.as_slice().to_vec()).collect();
        for a in &mut dest {
            a.as_mut_slice().fill(-321);
        }
        let sentinel: Vec<_> = dest.iter().map(|a| a.as_slice().to_vec()).collect();
        let mut bad_destination = PencilArray::from_elem(
            reader.clone(),
            ExtraShape::new([if world.rank() == 0 { 3 } else { 2 }]).unwrap(),
            -777i32,
        )
        .unwrap();
        let bad_before = bad_destination.as_slice().to_vec();
        let mut bad_views = member_views_mut(&mut dest);
        bad_views.pop();
        bad_views.push(bad_destination.view_mut());
        assert!(read_mpi_collection(&path, comm, &mut bad_views).is_err());
        assert_eq!(bad_destination.as_slice(), bad_before);
        assert_eq_saved(&dest, &sentinel);
        assert!(
            read_mpi_collection(dir.join("missing"), comm, &mut member_views_mut(&mut dest))
                .is_err()
        );
        assert_eq_saved(&dest, &sentinel);
        assert_eq_saved(&source, &preserved);
        #[cfg(feature = "parallel-hdf5")]
        {
            let hpath = dir.join(format!("collection-{count}.h5"));
            pencil_io::write_hdf5_collection(&hpath, comm, &views).unwrap();
            world.barrier();
            support::root_status(&world, || {
                let file = hdf5_metno::File::open(&hpath).map_err(|e| e.to_string())?;
                let dataset = file
                    .dataset("/pencil_io_v4/data")
                    .map_err(|e| e.to_string())?;
                if dataset.shape() != vec![count, 2, 5, 3] {
                    return Err("collection native shape".to_owned());
                }
                if dataset.read_raw::<i32>().map_err(|e| e.to_string())? != oracle {
                    return Err("collection native payload".to_owned());
                }
                file.close().map_err(|e| e.to_string())
            });
            world.barrier();
            for a in &mut dest {
                a.as_mut_slice().fill(-1);
            }
            pencil_io::read_hdf5_collection(&hpath, comm, &mut member_views_mut(&mut dest))
                .unwrap();
            assert_eq_saved(&dest, &file_values);
            assert!(
                pencil_io::read_hdf5_collection(
                    dir.join("missing.h5"),
                    comm,
                    &mut member_views_mut(&mut dest)
                )
                .is_err()
            );
            assert_eq_saved(&dest, &file_values);
        }
    }

    // Multiple extra axes and a non-self-inverse three-axis permutation.
    {
        const COUNT: usize = 3;
        let extra = ExtraShape::new([2, 3]).unwrap();
        let writer_pencil = Pencil::<3, 2>::new(topology.clone(), [2, 3, 5], [0, 1]).unwrap();
        let permuted_reader = Pencil::<3, 2>::new_permuted(
            topology.clone(),
            [2, 3, 5],
            [0, 1],
            AxisPermutation::new([1, 2, 0]).unwrap(),
        )
        .unwrap();
        let mut source = collection_arrays(&writer_pencil, &extra, COUNT, 0);
        fill_3d_members(&mut source, 2, 3, permuted_collection_value);
        let mut dest = collection_arrays(&permuted_reader, &extra, COUNT, -11);
        let path = dir.join("permuted-collection.pio");
        write_mpi_collection(&path, comm, &member_views(&source)).unwrap();
        read_mpi_collection(&path, comm, &mut member_views_mut(&mut dest)).unwrap();
        assert!(check_3d_members(&dest, 2, 3, permuted_collection_value));
        #[cfg(feature = "parallel-hdf5")]
        {
            let hpath = dir.join("permuted-collection.h5");
            pencil_io::write_hdf5_collection(&hpath, comm, &member_views(&source)).unwrap();
            for a in &mut dest {
                a.as_mut_slice().fill(-12);
            }
            pencil_io::read_hdf5_collection(&hpath, comm, &mut member_views_mut(&mut dest))
                .unwrap();
            assert!(check_3d_members(&dest, 2, 3, permuted_collection_value));
        }
    }

    // A zero extra extent produces an empty collection payload on every path.
    {
        let extra = ExtraShape::new([0]).unwrap();
        let count = 2;
        let source = collection_arrays(&pencil, &extra, count, 7);
        let mut dest = collection_arrays(&reader, &extra, count, -9);
        let path = dir.join("zero-collection.pio");
        write_mpi_collection(&path, comm, &member_views(&source)).unwrap();
        read_mpi_collection(&path, comm, &mut member_views_mut(&mut dest)).unwrap();
        assert!(dest.iter().all(|a| a.is_empty()));
        #[cfg(feature = "parallel-hdf5")]
        {
            let hpath = dir.join("zero-collection.h5");
            pencil_io::write_hdf5_collection(&hpath, comm, &member_views(&source)).unwrap();
            pencil_io::read_hdf5_collection(&hpath, comm, &mut member_views_mut(&mut dest))
                .unwrap();
            assert!(dest.iter().all(|a| a.is_empty()));
        }
    }
    // A malformed existing payload must preserve every member, not only the first.
    let mut dest = collection_arrays(&reader, &ExtraShape::new([2]).unwrap(), 3, -123);
    let corrupt = dir.join("collection-3.pio");
    support::root_status(&world, || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&corrupt)
            .and_then(|file| file.set_len(100))
            .map_err(|error| error.to_string())
    });
    world.barrier();
    assert!(read_mpi_collection(&corrupt, comm, &mut member_views_mut(&mut dest)).is_err());
    assert!(dest.iter().all(|a| a.as_slice().iter().all(|&x| x == -123)));
    support::cleanup_owned_temp_dir(&world, &dir);
}

fn permuted_collection_value(
    component: usize,
    e: usize,
    f: usize,
    x: usize,
    y: usize,
    z: usize,
) -> i32 {
    (component * 1_000_000 + e * 100_000 + f * 10_000 + x * 100 + y * 10 + z) as i32
}

fn member_last_value(member: usize, e0: usize, e1: usize, x: usize, y: usize, z: usize) -> i32 {
    (x + 10 * y + 100 * z + 1000 * e0 + 10_000 * e1 + 1_000_000 * member) as i32
}

fn member_last_oracle(count: usize) -> Vec<i32> {
    let mut oracle = Vec::with_capacity(count * 3 * 2 * 2 * 3 * 5);
    for member in 0..count {
        for e1 in 0..2 {
            for e0 in 0..3 {
                for z in 0..5 {
                    for y in 0..3 {
                        for x in 0..2 {
                            oracle.push(member_last_value(member, e0, e1, x, y, z));
                        }
                    }
                }
            }
        }
    }
    oracle
}

fn check_member_last_collection(bytes: &[u8], grid: &[u64], oracle: &[i32]) -> Result<(), String> {
    const HEADER_BYTES: usize = 184;
    const PAYLOAD_BYTES: usize = 2880;
    const FILE_BYTES: usize = 3064;
    if bytes.len() != FILE_BYTES {
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: file length actual {} expected {FILE_BYTES}",
            bytes.len()
        ));
    }
    if &bytes[..8] != b"PENCILIO" {
        return Err("CM_COLLECTION_HEADER assertion failed: magic".to_owned());
    }
    let u64_at = |offset: usize| u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    for (offset, expected, label) in [
        (8, 4, "version"),
        (16, HEADER_BYTES as u64, "header length"),
        (24, 0x434f_4d4d_4954_5445, "commit"),
        (32, 3, "spatial rank"),
        (40, 5, "scalar code"),
        (48, 4, "scalar width"),
        (56, 3, "extra rank"),
        (64, HEADER_BYTES as u64, "payload offset"),
        (72, PAYLOAD_BYTES as u64, "payload bytes"),
        (80, 2, "process grid rank"),
        (88, 0, "reserved"),
    ] {
        let actual = u64_at(offset);
        if actual != expected {
            return Err(format!(
                "CM_COLLECTION_HEADER assertion failed: {label} actual {actual} expected {expected}"
            ));
        }
    }
    for (start, len, expected, label) in [
        (96, 3, &[2u64, 3, 5][..], "global"),
        (120, 3, &[3, 2, 4], "extra"),
        (144, 2, grid, "grid"),
        (160, 3, &[0, 1, 2], "writer permutation"),
    ] {
        let actual: Vec<_> = (0..len).map(|i| u64_at(start + i * 8)).collect();
        if actual != expected {
            return Err(format!(
                "CM_COLLECTION_HEADER assertion failed: {label} actual {actual:?} expected {expected:?}"
            ));
        }
    }
    let payload = &bytes[HEADER_BYTES..];
    let expected: Vec<u8> = oracle.iter().flat_map(|v| v.to_le_bytes()).collect();
    if payload != expected.as_slice() {
        let i = payload
            .iter()
            .zip(&expected)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: payload first mismatch byte {i} actual {} expected {}",
            payload[i], expected[i]
        ));
    }
    Ok(())
}
