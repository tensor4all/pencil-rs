use mpi::collective::SystemOperation;
use mpi::traits::*;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{CollectionIoError, IoError, read_mpi_collection, write_mpi_collection};
mod support;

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
        let mut source: Vec<_> = (0..COUNT)
            .map(|_| {
                PencilArray::from_elem(writer_pencil.clone(), member_extra.clone(), 0i32).unwrap()
            })
            .collect();
        for (member, array) in source.iter_mut().enumerate() {
            let mut view = array.view_mut();
            let ranges = view.pencil().local_ranges().clone();
            for e0 in 0..3 {
                for e1 in 0..2 {
                    for x in 0..ranges[0].len() {
                        for y in 0..ranges[1].len() {
                            for z in 0..ranges[2].len() {
                                *view.get_local_mut(&[e0, e1], [x, y, z]).unwrap() =
                                    member_last_value(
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
        let path = dir.join("member-last-collection.pio");
        write_mpi_collection(
            &path,
            comm,
            &source.iter().map(|a| a.view()).collect::<Vec<_>>(),
        )
        .unwrap();
        world.barrier();
        let bytes = support::root_read(&world, &path);
        let oracle = member_last_oracle(COUNT);
        support::root_status(&world, || {
            check_member_last_collection(&bytes, &[world.size() as u64, 1], &oracle)
        });
        world.barrier();
        let mut dest: Vec<_> = (0..COUNT)
            .map(|_| {
                PencilArray::from_elem(permuted_reader.clone(), member_extra.clone(), -1i32)
                    .unwrap()
            })
            .collect();
        read_mpi_collection(
            &path,
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut local_ok = true;
        for (member, array) in dest.iter().enumerate() {
            let view = array.view();
            let ranges = view.pencil().local_ranges().clone();
            for e0 in 0..3 {
                for e1 in 0..2 {
                    for x in 0..ranges[0].len() {
                        for y in 0..ranges[1].len() {
                            for z in 0..ranges[2].len() {
                                let expected = member_last_value(
                                    member,
                                    e0,
                                    e1,
                                    ranges[0].start + x,
                                    ranges[1].start + y,
                                    ranges[2].start + z,
                                );
                                local_ok &= view.get_local(&[e0, e1], [x, y, z]) == Some(&expected);
                            }
                        }
                    }
                }
            }
        }
        let mut all_ok = 0;
        world.all_reduce_into(&i32::from(local_ok), &mut all_ok, SystemOperation::min());
        assert_eq!(
            all_ok, 1,
            "CM_COLLECTION_COORDS assertion failed: member-last read coordinates"
        );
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
        let views: Vec<_> = source.iter().map(|a| a.view()).collect();
        let fresh = dir.join("empty-wire-overflow-fresh.pio");
        support::reset_file(&world, &fresh);
        let result = write_mpi_collection(&fresh, comm, &views);
        let expected_error = matches!(
            &result,
            Err(CollectionIoError::Io(IoError::SizeLimit {
                what: "global element count"
            }))
        );
        let mut all_expected = 0;
        world.all_reduce_into(
            &i32::from(expected_error),
            &mut all_expected,
            SystemOperation::min(),
        );
        assert_eq!(
            all_expected, 1,
            "CM_COLLECTION_EMPTY_WIRE assertion failed: expected SizeLimit(global element count), got {result:?}"
        );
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
        let expected_error = matches!(
            &result,
            Err(CollectionIoError::Io(IoError::SizeLimit {
                what: "global element count"
            }))
        );
        let mut all_expected = 0;
        world.all_reduce_into(
            &i32::from(expected_error),
            &mut all_expected,
            SystemOperation::min(),
        );
        assert_eq!(
            all_expected, 1,
            "CM_COLLECTION_EMPTY_WIRE assertion failed: expected SizeLimit(global element count), got {result:?}"
        );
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

    for count in [1, 2, 3] {
        let mut source: Vec<_> = (0..count)
            .map(|_| {
                PencilArray::from_elem(pencil.clone(), ExtraShape::new([2]).unwrap(), 0i32).unwrap()
            })
            .collect();
        for (c, a) in source.iter_mut().enumerate() {
            let mut v = a.view_mut();
            let r = v.pencil().local_ranges().clone();
            for e in 0..2 {
                for x in 0..r[0].len() {
                    for y in 0..r[1].len() {
                        *v.get_local_mut(&[e], [x, y]).unwrap() =
                            (c * 1000 + e * 100 + (x + r[0].start) * 5 + y + r[1].start) as i32;
                    }
                }
            }
        }
        let preserved: Vec<_> = source.iter().map(|a| a.as_slice().to_vec()).collect();
        let views: Vec<_> = source.iter().map(|a| a.view()).collect();
        let mut dest: Vec<_> = (0..count)
            .map(|_| {
                PencilArray::from_elem(reader.clone(), ExtraShape::new([2]).unwrap(), -9i32)
                    .unwrap()
            })
            .collect();
        let path = dir.join(format!("collection-{count}.pio"));
        write_mpi_collection(&path, comm, &views).unwrap();
        let oracle: Vec<i32> = (0..count)
            .flat_map(|c| {
                (0..2).flat_map(move |e| {
                    (0..5).flat_map(move |y| {
                        (0..3).map(move |x| (c * 1000 + e * 100 + x * 5 + y) as i32)
                    })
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
                let index = actual
                    .iter()
                    .zip(&oracle)
                    .position(|(actual, oracle)| actual != oracle)
                    .unwrap_or(0);
                return Err(format!(
                    "CM_COLLECTION_PAYLOAD assertion failed: first mismatch {index} actual {:?} expected {:?}",
                    actual.get(index),
                    oracle.get(index)
                ));
            }
            Ok(())
        });
        world.barrier();
        read_mpi_collection(
            &path,
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut local_ok = true;
        for (c, a) in dest.iter().enumerate() {
            let v = a.view();
            let r = v.pencil().local_ranges();
            for e in 0..2 {
                for x in 0..r[0].len() {
                    for y in 0..r[1].len() {
                        let expected =
                            (c * 1000 + e * 100 + (x + r[0].start) * 5 + y + r[1].start) as i32;
                        local_ok &= v.get_local(&[e], [x, y]) == Some(&expected);
                    }
                }
            }
        }
        let mut all_ok = 0;
        world.all_reduce_into(&i32::from(local_ok), &mut all_ok, SystemOperation::min());
        assert_eq!(
            all_ok, 1,
            "CM_COLLECTION_COORDS assertion failed: 2D read coordinates"
        );
        if world.size() > 1 {
            let n = if world.rank() == 0 { count - 1 } else { count };
            assert!(write_mpi_collection(dir.join("count-bad.pio"), comm, &views[..n]).is_err());
            let mismatch = if world.rank() == 0 {
                pencil_io::read_mpi(&path, dest[0].view_mut()).is_err()
            } else {
                read_mpi_collection(
                    &path,
                    comm,
                    &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
                )
                .is_err()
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
        // Replace the last member with a differently shaped one on rank 0, so a
        // later member is rejected before the first destination is touched.
        let mut bad_views: Vec<_> = dest.iter_mut().map(|a| a.view_mut()).collect();
        bad_views.pop();
        bad_views.push(bad_destination.view_mut());
        assert!(read_mpi_collection(&path, comm, &mut bad_views).is_err());
        assert_eq!(bad_destination.as_slice(), bad_before);
        for (a, b) in dest.iter().zip(&sentinel) {
            assert_eq!(a.as_slice(), b);
        }
        assert!(
            read_mpi_collection(
                dir.join("missing"),
                comm,
                &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>()
            )
            .is_err()
        );
        for (a, b) in dest.iter().zip(&sentinel) {
            assert_eq!(a.as_slice(), b);
        }
        for (a, b) in source.iter().zip(&preserved) {
            assert_eq!(a.as_slice(), b);
        }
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
                let raw = dataset.read_raw::<i32>().map_err(|e| e.to_string())?;
                if raw != oracle {
                    return Err("collection native payload".to_owned());
                }
                file.close().map_err(|e| e.to_string())
            });
            world.barrier();
            for a in &mut dest {
                a.as_mut_slice().fill(-1);
            }
            pencil_io::read_hdf5_collection(
                &hpath,
                comm,
                &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            )
            .unwrap();
            for (a, b) in dest.iter().zip(&file_values) {
                assert_eq!(a.as_slice(), b);
            }
            assert!(
                pencil_io::read_hdf5_collection(
                    dir.join("missing.h5"),
                    comm,
                    &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>()
                )
                .is_err()
            );
            for (a, b) in dest.iter().zip(&file_values) {
                assert_eq!(a.as_slice(), b);
            }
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
        let mut source: Vec<_> = (0..COUNT)
            .map(|_| PencilArray::from_elem(writer_pencil.clone(), extra.clone(), 0i32).unwrap())
            .collect();
        fill_permuted_collection(&mut source);
        let mut dest: Vec<_> = (0..COUNT)
            .map(|_| {
                PencilArray::from_elem(permuted_reader.clone(), extra.clone(), -11i32).unwrap()
            })
            .collect();
        let path = dir.join("permuted-collection.pio");
        write_mpi_collection(
            &path,
            comm,
            &source.iter().map(|a| a.view()).collect::<Vec<_>>(),
        )
        .unwrap();
        read_mpi_collection(
            &path,
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        )
        .unwrap();
        assert_permuted_collection(&dest);
        #[cfg(feature = "parallel-hdf5")]
        {
            let hpath = dir.join("permuted-collection.h5");
            pencil_io::write_hdf5_collection(
                &hpath,
                comm,
                &source.iter().map(|a| a.view()).collect::<Vec<_>>(),
            )
            .unwrap();
            for a in &mut dest {
                a.as_mut_slice().fill(-12);
            }
            pencil_io::read_hdf5_collection(
                &hpath,
                comm,
                &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            )
            .unwrap();
            assert_permuted_collection(&dest);
        }
    }

    // A zero extra extent produces an empty collection payload on every path.
    {
        let extra = ExtraShape::new([0]).unwrap();
        let count = 2;
        let source: Vec<_> = (0..count)
            .map(|_| PencilArray::from_elem(pencil.clone(), extra.clone(), 7i32).unwrap())
            .collect();
        let mut dest: Vec<_> = (0..count)
            .map(|_| PencilArray::from_elem(reader.clone(), extra.clone(), -9i32).unwrap())
            .collect();
        let path = dir.join("zero-collection.pio");
        write_mpi_collection(
            &path,
            comm,
            &source.iter().map(|a| a.view()).collect::<Vec<_>>(),
        )
        .unwrap();
        read_mpi_collection(
            &path,
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(dest.iter().all(|a| a.is_empty()));
        #[cfg(feature = "parallel-hdf5")]
        {
            let hpath = dir.join("zero-collection.h5");
            pencil_io::write_hdf5_collection(
                &hpath,
                comm,
                &source.iter().map(|a| a.view()).collect::<Vec<_>>(),
            )
            .unwrap();
            pencil_io::read_hdf5_collection(
                &hpath,
                comm,
                &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            )
            .unwrap();
            assert!(dest.iter().all(|a| a.is_empty()));
        }
    }
    // A malformed existing payload must preserve every member, not only the first.
    let mut dest: Vec<_> = (0..3)
        .map(|_| {
            PencilArray::from_elem(reader.clone(), ExtraShape::new([2]).unwrap(), -123i32).unwrap()
        })
        .collect();
    let corrupt = dir.join("collection-3.pio");
    support::root_status(&world, || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&corrupt)
            .and_then(|file| file.set_len(100))
            .map_err(|error| error.to_string())
    });
    world.barrier();
    assert!(
        read_mpi_collection(
            &corrupt,
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>()
        )
        .is_err()
    );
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

fn fill_permuted_collection(source: &mut [PencilArray<i32, 3, 2>]) {
    for (component, array) in source.iter_mut().enumerate() {
        let mut view = array.view_mut();
        let ranges = view.pencil().local_ranges().clone();
        for e in 0..2 {
            for f in 0..3 {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        for z in 0..ranges[2].len() {
                            *view.get_local_mut(&[e, f], [x, y, z]).unwrap() =
                                permuted_collection_value(
                                    component,
                                    e,
                                    f,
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

fn assert_permuted_collection(dest: &[PencilArray<i32, 3, 2>]) {
    for (component, array) in dest.iter().enumerate() {
        let view = array.view();
        let ranges = view.pencil().local_ranges().clone();
        for e in 0..2 {
            for f in 0..3 {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        for z in 0..ranges[2].len() {
                            assert_eq!(
                                view.get_local(&[e, f], [x, y, z]),
                                Some(&permuted_collection_value(
                                    component,
                                    e,
                                    f,
                                    ranges[0].start + x,
                                    ranges[1].start + y,
                                    ranges[2].start + z,
                                ))
                            );
                        }
                    }
                }
            }
        }
    }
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
    let values = |start: usize, len: usize| {
        (0..len)
            .map(|index| u64_at(start + index * 8))
            .collect::<Vec<_>>()
    };
    let global = values(96, 3);
    if global != [2, 3, 5] {
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: global actual {global:?} expected [2, 3, 5]"
        ));
    }
    let extra = values(120, 3);
    if extra != [3, 2, 4] {
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: extra actual {extra:?} expected [3, 2, 4]"
        ));
    }
    let actual_grid = values(144, 2);
    if actual_grid != grid {
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: grid actual {actual_grid:?} expected {grid:?}"
        ));
    }
    let permutation = values(160, 3);
    if permutation != [0, 1, 2] {
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: writer permutation actual {permutation:?} expected [0, 1, 2]"
        ));
    }
    let payload = &bytes[HEADER_BYTES..];
    let expected = oracle
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    if payload != expected.as_slice() {
        let index = payload
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual != expected)
            .unwrap_or(0);
        return Err(format!(
            "CM_COLLECTION_HEADER assertion failed: payload first mismatch byte {index} actual {} expected {}",
            payload[index], expected[index]
        ));
    }
    for member in 0..4 {
        let start = member * 720;
        let end = start + 720;
        if payload[start..end] != expected[start..end] {
            return Err(format!(
                "CM_COLLECTION_HEADER assertion failed: member {member} 720-byte block"
            ));
        }
    }
    Ok(())
}
