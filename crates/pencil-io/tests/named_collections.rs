use mpi::collective::{CommunicatorCollectives, Root, SystemOperation};
use mpi::traits::*;
use num_complex::Complex;
use pencil_array::{AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::IoElement;
use pencil_io::{
    CollectionIoError, IoError, MpiIoOptions, append_mpi_named_collection,
    read_mpi_named_collection, write_mpi_named_collection,
};
#[cfg(feature = "parallel-hdf5")]
use pencil_io::{
    Hdf5ReadOptions, Hdf5WriteOptions, append_hdf5_named_collection, read_hdf5_named_collection,
    write_hdf5_named_collection,
};
mod support;

fn all_ranks_ok<C: CommunicatorCollectives>(world: &C, ok: bool) -> bool {
    let mut all_ok = 0;
    world.all_reduce_into(&i32::from(ok), &mut all_ok, SystemOperation::min());
    all_ok == 1
}

// Root reads the image without unwrapping and broadcasts it once the success
// agreement has reached every rank, so a root-only failure cannot strand a
// peer inside a later collective.
fn root_image<C: CommunicatorCollectives>(world: &C, path: &std::path::Path) -> Vec<u8> {
    let prepared = if world.rank() == 0 {
        std::fs::read(path)
            .map_err(|error| error.to_string())
            .and_then(|bytes| {
                let len = i32::try_from(bytes.len()).map_err(|error| error.to_string())?;
                Ok((bytes, len))
            })
    } else {
        Ok((Vec::new(), 0))
    };
    let local_ok = i32::from(prepared.is_ok());
    let mut all_ok = 0;
    world.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        panic!(
            "collection image observation failed: {}",
            prepared.err().unwrap_or_default()
        );
    }
    let (mut bytes, mut len) = prepared.unwrap_or_default();
    world.process_at_rank(0).broadcast_into(&mut len);
    bytes.resize(len as usize, 0);
    world.process_at_rank(0).broadcast_into(&mut bytes[..]);
    bytes
}

#[test]
fn named_collections_mpi_roundtrip_append_and_collective_validation() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    named_collections_cover_all_scalar_types(&world);
    let dir = support::owned_temp_dir(&world, "io-named-collections");
    let topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let pencil = Pencil::<2, 2>::new(topology.clone(), [3, 5], [0, 1]).unwrap();
    let comm = topology.communicator();
    let options = MpiIoOptions::default();
    let mut source: Vec<_> = (0..2)
        .map(|_| PencilArray::from_elem(pencil.clone(), ExtraShape::new([2]).unwrap(), 0i32))
        .collect::<Result<_, _>>()
        .unwrap();
    for (component, a) in source.iter_mut().enumerate() {
        let ranges = a.pencil().local_ranges().clone();
        for e in 0..2 {
            for x in 0..ranges[0].len() {
                for y in 0..ranges[1].len() {
                    *a.view_mut().get_local_mut(&[e], [x, y]).unwrap() = (component * 10_000
                        + e * 1_000
                        + (ranges[0].start + x) * 100
                        + ranges[1].start
                        + y)
                        as i32;
                }
            }
        }
    }
    let views: Vec<_> = source.iter().map(|a| a.view()).collect();
    let path = dir.join("named.pio");

    write_mpi_named_collection(&path, "first", comm, &views, &options).unwrap();
    append_mpi_named_collection(&path, "second", comm, &views, &options).unwrap();
    let empty_path = dir.join("empty.pio");
    assert!(write_mpi_named_collection(&empty_path, "empty", comm, &views[..0], &options).is_err());
    world.barrier();
    assert!(!empty_path.exists());
    write_mpi_named_collection(&empty_path, "empty", comm, &views, &options).unwrap();
    if world.size() > 1 {
        let n = if world.rank() == 0 { 1 } else { 2 };
        let count_bad = dir.join("count-bad.pio");
        assert!(
            write_mpi_named_collection(&count_bad, "bad", comm, &views[..n], &options).is_err()
        );
        world.barrier();
        assert!(!count_bad.exists());
        world.barrier();
        write_mpi_named_collection(&count_bad, "good", comm, &views, &options).unwrap();
    }
    let bad = PencilArray::from_elem(
        pencil.clone(),
        ExtraShape::new([if world.rank() == 0 { 3 } else { 2 }]).unwrap(),
        0i32,
    )
    .unwrap();
    let member_bad = dir.join("member-bad.pio");
    assert!(
        write_mpi_named_collection(
            &member_bad,
            "bad",
            comm,
            &[source[0].view(), bad.view()],
            &options
        )
        .is_err()
    );
    world.barrier();
    assert!(!member_bad.exists());
    world.barrier();
    write_mpi_named_collection(&member_bad, "good", comm, &views, &options).unwrap();

    let mut dest: Vec<_> = (0..2)
        .map(|_| PencilArray::from_elem(pencil.clone(), ExtraShape::new([2]).unwrap(), -7))
        .collect::<Result<_, _>>()
        .unwrap();
    read_mpi_named_collection(
        &path,
        "second",
        comm,
        &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        &options,
    )
    .unwrap();
    assert_eq!(dest[0].as_slice(), source[0].as_slice());
    assert_eq!(dest[1].as_slice(), source[1].as_slice());

    let legacy = dir.join("collection-options.pio");
    let independent = MpiIoOptions::default().mode(pencil_io::MpiIoMode::Independent);
    pencil_io::write_mpi_collection_with_options(&legacy, comm, &views, &independent).unwrap();
    for member in &mut dest {
        member.as_mut_slice().fill(-8);
    }
    pencil_io::read_mpi_collection_with_options(
        &legacy,
        comm,
        &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        &independent,
    )
    .unwrap();
    for (actual, expected) in dest.iter().zip(&source) {
        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    let before: Vec<_> = dest.iter().map(|a| a.as_slice().to_vec()).collect();
    assert!(
        read_mpi_named_collection(
            &path,
            "missing",
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            &options,
        )
        .is_err()
    );
    assert!(dest.iter().zip(before).all(|(a, b)| a.as_slice() == b));

    let mut invalid =
        PencilArray::from_elem(pencil.clone(), ExtraShape::new([3]).unwrap(), -11i32).unwrap();
    let invalid_before = invalid.as_slice().to_vec();
    assert!(
        read_mpi_named_collection(
            &path,
            "second",
            comm,
            &mut [dest[0].view_mut(), invalid.view_mut()],
            &options,
        )
        .is_err()
    );
    assert_eq!(invalid.as_slice(), invalid_before.as_slice());
    write_mpi_named_collection(dir.join("read-retry.pio"), "retry", comm, &views, &options)
        .unwrap();

    // Name disagreement and operation disagreement must not create or mutate a file.
    if world.size() > 1 {
        let mismatch = dir.join("name-mismatch.pio");
        assert!(
            write_mpi_named_collection(
                &mismatch,
                format!("name-{}", world.rank()),
                comm,
                &views,
                &options,
            )
            .is_err()
        );
        world.barrier();
        assert!(!mismatch.exists());
        world.barrier();
        write_mpi_named_collection(&mismatch, "retry", comm, &views, &options).unwrap();

        let controls = dir.join("controls-mismatch.pio");
        let mixed = if world.rank() == 0 {
            MpiIoOptions::default().mode(pencil_io::MpiIoMode::Independent)
        } else {
            MpiIoOptions::default().hint("cb_buffer_size", "2097152")
        };
        assert!(write_mpi_named_collection(&controls, "mixed", comm, &views, &mixed).is_err());
        world.barrier();
        assert!(!controls.exists());
        world.barrier();
        write_mpi_named_collection(&controls, "retry", comm, &views, &options).unwrap();

        let opcode = dir.join("opcode-mismatch.pio");
        let result = if world.rank() == 0 {
            write_mpi_named_collection(&opcode, "x", comm, &views, &options)
        } else {
            append_mpi_named_collection(&opcode, "x", comm, &views, &options)
        };
        assert!(result.is_err());
        world.barrier();
        assert!(!opcode.exists());
        world.barrier();
        write_mpi_named_collection(&opcode, "retry", comm, &views, &options).unwrap();
    }

    // An invalid option keeps the collection-level `Io` variant (not
    // `Named`) on every named-collection entry point; a valid retry succeeds.
    let bad = MpiIoOptions::default().hint("", "bad");
    let option_path = dir.join("option-variant.pio");
    assert_invalid_option_error(
        world.rank(),
        "mpi named collection write",
        write_mpi_named_collection(&option_path, "bad", comm, &views, &bad),
    );
    world.barrier();
    assert!(!option_path.exists());
    world.barrier();
    write_mpi_named_collection(&option_path, "first", comm, &views, &options).unwrap();
    assert_invalid_option_error(
        world.rank(),
        "mpi named collection append",
        append_mpi_named_collection(&option_path, "bad", comm, &views, &bad),
    );
    append_mpi_named_collection(&option_path, "second", comm, &views, &options).unwrap();
    for a in &mut dest {
        a.as_mut_slice().fill(-4);
    }
    assert_invalid_option_error(
        world.rank(),
        "mpi named collection read",
        read_mpi_named_collection(
            &option_path,
            "second",
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            &bad,
        ),
    );
    assert!(dest.iter().all(|a| a.as_slice().iter().all(|x| *x == -4)));
    read_mpi_named_collection(
        &option_path,
        "second",
        comm,
        &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
        &options,
    )
    .unwrap();
    for (actual, expected) in dest.iter().zip(&source) {
        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    // COUNT=3 with an asymmetric extra [2,4]: the combined extra is [2,4,3],
    // every member is one outermost raw block, and the reader can use another
    // grid/permutation while every logical coordinate is checked.
    let asym_topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let asym_pencil = Pencil::<2, 2>::new(asym_topology.clone(), [3, 5], [0, 1]).unwrap();
    let asym_comm = asym_topology.communicator();
    let mut asym: Vec<_> = (0..3)
        .map(|_| {
            PencilArray::from_elem(asym_pencil.clone(), ExtraShape::new([2, 4]).unwrap(), 0i32)
                .unwrap()
        })
        .collect();
    for (member, a) in asym.iter_mut().enumerate() {
        let ranges = a.pencil().local_ranges().clone();
        for e0 in 0..2 {
            for e1 in 0..4 {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        *a.view_mut().get_local_mut(&[e0, e1], [x, y]).unwrap() = (member * 100_000
                            + e1 * 1_000
                            + e0 * 100
                            + (ranges[0].start + x) * 10
                            + ranges[1].start
                            + y)
                            as i32;
                    }
                }
            }
        }
    }
    let asym_views: Vec<_> = asym.iter().map(|a| a.view()).collect();
    let asym_path = dir.join("named-asym.pio");
    let write_result =
        write_mpi_named_collection(&asym_path, "asym", asym_comm, &asym_views, &options);
    let append_result =
        append_mpi_named_collection(&asym_path, "asym2", asym_comm, &asym_views, &options);
    let catalog_result = pencil_io::read_mpi_named_catalog(&asym_path, asym_comm);
    let catalog_ok = write_result.is_ok()
        && append_result.is_ok()
        && catalog_result.as_ref().is_ok_and(|records| {
            records.len() == 2
                && records.first().is_some_and(|info| {
                    info.name() == Some("asym")
                        && info.global_shape() == [3u64, 5].as_slice()
                        && info.extra_shape() == [2u64, 4, 3].as_slice()
                        && info.scalar_type() == pencil_io::ScalarType::I32
                })
                && records.get(1).is_some_and(|info| {
                    info.name() == Some("asym2") && info.extra_shape() == [2u64, 4, 3].as_slice()
                })
        });
    assert!(
        all_ranks_ok(&world, catalog_ok),
        "asymmetric collection fields: write={write_result:?} append={append_result:?} catalog={catalog_result:?}"
    );

    // Independent raw oracle: container, both record headers/offsets/lengths,
    // both commit words, and the member-outermost payload order.
    let raw = root_image(&world, &asym_path);
    let word = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
    assert_eq!(&raw[..8], b"PIONAM04");
    assert_eq!(word(8), 4);
    assert_eq!(word(16), 32);
    let expected_payload: Vec<i32> = (0..3)
        .flat_map(|member| {
            (0..4).flat_map(move |e1| {
                (0..2).flat_map(move |e0| {
                    (0..5).flat_map(move |y| {
                        (0..3).map(move |x| member * 100_000 + e1 * 1_000 + e0 * 100 + x * 10 + y)
                    })
                })
            })
        })
        .collect();
    let mut at = 32usize;
    for (index, name) in ["asym", "asym2"].into_iter().enumerate() {
        assert_eq!(&raw[at..at + 8], b"PIOREC04");
        assert_eq!(word(at + 8), 4);
        let name_len = word(at + 16) as usize;
        let metadata_len = word(at + 24) as usize;
        let payload = word(at + 32) as usize;
        let total = word(at + 40) as usize;
        assert_eq!(word(at + 48), pencil_io::ScalarType::I32.code());
        assert_eq!(word(at + 56), 4);
        assert_eq!(&raw[at + 72..at + 72 + name_len], name.as_bytes());
        let metadata = at + 72 + name_len;
        assert_eq!(word(metadata), 2);
        assert_eq!(word(metadata + 8), 3);
        assert_eq!(metadata_len, 16 + 8 * 5);
        for (slot, dimension) in [3u64, 5, 2, 4, 3].into_iter().enumerate() {
            assert_eq!(word(metadata + 16 + 8 * slot), dimension);
        }
        assert_eq!(payload, 3 * 5 * 2 * 4 * 3 * 4);
        assert_eq!(total, 72 + name_len + metadata_len + payload + 8);
        let data = metadata + metadata_len;
        assert_eq!(
            &raw[at + total - 8..at + total],
            &0x434f_4d4d_4954_5445u64.to_le_bytes()
        );
        if index == 0 {
            let actual: Vec<i32> = raw[data..data + payload]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| i32::from_le_bytes(*chunk))
                .collect();
            assert_eq!(actual, expected_payload);
        }
        at += total;
    }
    assert_eq!(at, raw.len());

    // Read through a different grid and permutation, checking every local
    // coordinate of all three members and both extra axes.
    let reader_topology = MpiTopology::<2>::new(&world, [1, world.size() as usize]).unwrap();
    let reader_pencil = Pencil::<2, 2>::new_permuted(
        reader_topology.clone(),
        [3, 5],
        [1, 0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let mut asym_read: Vec<_> = (0..3)
        .map(|_| {
            PencilArray::from_elem(
                reader_pencil.clone(),
                ExtraShape::new([2, 4]).unwrap(),
                -9i32,
            )
            .unwrap()
        })
        .collect();
    let read_result = read_mpi_named_collection(
        &asym_path,
        "asym",
        reader_pencil.topology().communicator(),
        &mut asym_read
            .iter_mut()
            .map(|a| a.view_mut())
            .collect::<Vec<_>>(),
        &options,
    );
    for (member, a) in asym_read.iter().enumerate() {
        let ranges = a.pencil().local_ranges().clone();
        let mut values_ok = true;
        for e0 in 0..2 {
            for e1 in 0..4 {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        values_ok &= a.view().get_local(&[e0, e1], [x, y])
                            == Some(
                                &((member * 100_000
                                    + e1 * 1_000
                                    + e0 * 100
                                    + (ranges[0].start + x) * 10
                                    + ranges[1].start
                                    + y) as i32),
                            );
                    }
                }
            }
        }
        assert!(
            all_ranks_ok(&world, read_result.is_ok() && values_ok),
            "asymmetric collection member {member} coordinates: read={read_result:?}"
        );
    }

    #[cfg(feature = "parallel-hdf5")]
    {
        let hpath = dir.join("named.h5");
        let wo = Hdf5WriteOptions::default()
            .chunks(vec![2, 1, 3, 5])
            .shuffle(true)
            .deflate(1);
        let ro = Hdf5ReadOptions::default();
        let legacy = dir.join("collection-options.h5");
        pencil_io::write_hdf5_collection_with_options(&legacy, comm, &views, &wo).unwrap();
        for member in &mut dest {
            member.as_mut_slice().fill(-8);
        }
        pencil_io::read_hdf5_collection_with_options(
            &legacy,
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            &ro,
        )
        .unwrap();
        for (actual, expected) in dest.iter().zip(&source) {
            assert_eq!(actual.as_slice(), expected.as_slice());
        }
        write_hdf5_named_collection(&hpath, "first", comm, &views, &wo).unwrap();
        append_hdf5_named_collection(&hpath, "second", comm, &views, &wo).unwrap();
        for a in &mut dest {
            a.as_mut_slice().fill(-9);
        }
        read_hdf5_named_collection(
            &hpath,
            "second",
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            &ro,
        )
        .unwrap();
        assert_eq!(dest[0].as_slice(), source[0].as_slice());
        assert_eq!(dest[1].as_slice(), source[1].as_slice());

        // Collection members are stored as one dataset and can be read with a
        // different process grid and axis permutation.
        let reader_p = Pencil::<2, 2>::new_permuted(
            MpiTopology::new(&world, [1, world.size() as usize]).unwrap(),
            [3, 5],
            [1, 0],
            AxisPermutation::new([1, 0]).unwrap(),
        )
        .unwrap();
        let mut changed: Vec<_> = (0..2)
            .map(|_| PencilArray::from_elem(reader_p.clone(), ExtraShape::new([2]).unwrap(), -8))
            .collect::<Result<_, _>>()
            .unwrap();
        read_hdf5_named_collection(
            &hpath,
            "first",
            reader_p.topology().communicator(),
            &mut changed.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            &ro,
        )
        .unwrap();
        for (component, a) in changed.iter().enumerate() {
            let ranges = a.pencil().local_ranges().clone();
            for e in 0..2 {
                for x in 0..ranges[0].len() {
                    for y in 0..ranges[1].len() {
                        assert_eq!(
                            *a.view().get_local(&[e], [x, y]).unwrap(),
                            (component * 10_000
                                + e * 1_000
                                + (ranges[0].start + x) * 100
                                + ranges[1].start
                                + y) as i32
                        );
                    }
                }
            }
        }

        // COUNT=3 / extra=[4,7] native geometry and member-outermost payload.
        // Keep the writer preparation Arc through the rank agreement; the
        // library only sees a clone.
        let h5_topology = MpiTopology::<3>::new(&world, [world.size() as usize, 1, 1])
            .map_err(|error| error.to_string());
        let h5_prepared = (|| -> Result<_, String> {
            let topology = h5_topology.as_ref().map_err(|error| error.to_string())?;
            let pencil = Pencil::<3, 3>::new(topology.clone(), [2, 3, 5], [2, 0, 1])
                .map_err(|error| error.to_string())?;
            let extra = ExtraShape::new([4, 7]).map_err(|error| error.to_string())?;
            let members = (0..3)
                .map(|_| {
                    PencilArray::from_elem(pencil.clone(), extra.clone(), 0i32)
                        .map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((pencil, members))
        })();
        assert!(
            all_ranks_ok(&world, h5_prepared.is_ok()),
            "hdf5 count3 writer preparation: {:?}",
            h5_prepared.as_ref().err()
        );
        let (h5_pencil, mut h5_members) = h5_prepared.unwrap();
        let mut fill_ok = true;
        for (member, a) in h5_members.iter_mut().enumerate() {
            let ranges = a.pencil().local_ranges().clone();
            let mut view = a.view_mut();
            for e0 in 0..4 {
                for e1 in 0..7 {
                    for z in 0..ranges[2].len() {
                        for y in 0..ranges[1].len() {
                            for x in 0..ranges[0].len() {
                                let tag =
                                    (((((member * 7 + e1) * 4 + e0) * 5 + ranges[2].start + z) * 3
                                        + ranges[1].start
                                        + y)
                                        * 2
                                        + ranges[0].start
                                        + x) as i32;
                                if let Some(slot) = view.get_local_mut(&[e0, e1], [x, y, z]) {
                                    *slot = tag;
                                } else {
                                    fill_ok = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            all_ranks_ok(&world, fill_ok),
            "hdf5 count3 writer local indices"
        );
        let h5_views: Vec<_> = h5_members.iter().map(|a| a.view()).collect();
        let h5_path = dir.join("named-asym3.h5");
        let h5_comm = h5_pencil.topology().communicator();
        let h5_written = write_hdf5_named_collection(
            &h5_path,
            "asym3",
            h5_comm,
            &h5_views,
            &Hdf5WriteOptions::default(),
        );
        assert!(
            all_ranks_ok(&world, h5_written.is_ok()),
            "hdf5 count3 write: {h5_written:?}"
        );
        world.barrier();
        support::root_status(&world, || {
            let file = hdf5_metno::File::open(&h5_path).map_err(|e| e.to_string())?;
            let group = file
                .group("pencil_io_named_v4")
                .map_err(|e| e.to_string())?;
            let names = group.member_names().map_err(|e| e.to_string())?;
            if names.len() != 1 {
                return Err("count3 named link count".to_owned());
            }
            let dataset = group
                .dataset(names[0].as_str())
                .map_err(|e| e.to_string())?;
            if dataset.shape() != [3, 7, 4, 5, 3, 2] {
                return Err("count3 native shape".to_owned());
            }
            let raw = dataset.read_raw::<i32>().map_err(|e| e.to_string())?;
            for member in 0..3 {
                for e1 in 0..7 {
                    for e0 in 0..4 {
                        for z in 0..5 {
                            for y in 0..3 {
                                for x in 0..2 {
                                    let index =
                                        (((((member * 7 + e1) * 4 + e0) * 5 + z) * 3 + y) * 2 + x)
                                            as usize;
                                    let tag = index as i32;
                                    if raw.get(index) != Some(&tag) {
                                        return Err(format!("count3 payload {index}"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            drop(dataset);
            drop(group);
            file.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let h5_catalog = pencil_io::read_hdf5_catalog(&h5_path, h5_comm);
        let h5_catalog_ok = h5_catalog.as_ref().is_ok_and(|entries| {
            entries.len() == 1
                && entries.first().is_some_and(|info| {
                    info.name() == Some("asym3")
                        && info.global_shape() == [2u64, 3, 5].as_slice()
                        && info.extra_shape() == [4u64, 7, 3].as_slice()
                })
        });
        assert!(
            all_ranks_ok(&world, h5_catalog_ok),
            "hdf5 count3 catalog: {h5_catalog:?}"
        );

        // The writer decomposes z on grid slot 0 ([size, 1, 1]); switch the
        // reader to an x split on the same slot and keep the preparation Arc
        // until the member agreement below.
        let reader_topology = MpiTopology::<3>::new(&world, [world.size() as usize, 1, 1])
            .map_err(|error| error.to_string());
        let reader_prepared = (|| -> Result<Vec<PencilArray<i32, 3, 3>>, String> {
            let topology = reader_topology
                .as_ref()
                .map_err(|error| error.to_string())?;
            let pencil = Pencil::<3, 3>::new_permuted(
                topology.clone(),
                [2, 3, 5],
                [0, 1, 2],
                AxisPermutation::new([1, 2, 0]).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
            let extra = ExtraShape::new([4, 7]).map_err(|error| error.to_string())?;
            (0..3)
                .map(|_| {
                    PencilArray::from_elem(pencil.clone(), extra.clone(), -9)
                        .map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()
        })();
        assert!(
            all_ranks_ok(&world, reader_prepared.is_ok()),
            "hdf5 count3 reader preparation: {:?}",
            reader_prepared.as_ref().err()
        );
        let mut reader_members = reader_prepared.unwrap();
        let reader_topology = reader_topology.map_err(|error| error.to_string()).unwrap();
        let reader_comm = reader_topology.communicator();
        let reader_result = read_hdf5_named_collection(
            &h5_path,
            "asym3",
            reader_comm,
            &mut reader_members
                .iter_mut()
                .map(|a| a.view_mut())
                .collect::<Vec<_>>(),
            &Hdf5ReadOptions::default(),
        );
        assert!(
            all_ranks_ok(&world, reader_result.is_ok()),
            "hdf5 count3 reader: {reader_result:?}"
        );
        for (member, a) in reader_members.iter().enumerate() {
            let ranges = a.pencil().local_ranges().clone();
            let mut values_ok = true;
            for e0 in 0..4 {
                for e1 in 0..7 {
                    for z in 0..ranges[2].len() {
                        for y in 0..ranges[1].len() {
                            for x in 0..ranges[0].len() {
                                let tag =
                                    (((((member * 7 + e1) * 4 + e0) * 5 + ranges[2].start + z) * 3
                                        + ranges[1].start
                                        + y)
                                        * 2
                                        + ranges[0].start
                                        + x) as i32;
                                values_ok &= a.view().get_local(&[e0, e1], [x, y, z]) == Some(&tag);
                            }
                        }
                    }
                }
            }
            assert!(
                all_ranks_ok(&world, values_ok),
                "hdf5 count3 reader member {member}"
            );
        }

        let hbad_write = Hdf5WriteOptions::default().hint("", "bad");
        let hbad_read = Hdf5ReadOptions::default().hint("", "bad");
        let hoption = dir.join("option-variant.h5");
        assert_invalid_option_error(
            world.rank(),
            "hdf5 named collection write",
            write_hdf5_named_collection(&hoption, "bad", comm, &views, &hbad_write),
        );
        world.barrier();
        assert!(!hoption.exists());
        world.barrier();
        write_hdf5_named_collection(&hoption, "first", comm, &views, &wo).unwrap();
        assert_invalid_option_error(
            world.rank(),
            "hdf5 named collection append",
            append_hdf5_named_collection(&hoption, "bad", comm, &views, &hbad_write),
        );
        append_hdf5_named_collection(&hoption, "second", comm, &views, &wo).unwrap();
        for a in &mut dest {
            a.as_mut_slice().fill(-10);
        }
        assert_invalid_option_error(
            world.rank(),
            "hdf5 named collection read",
            read_hdf5_named_collection(
                &hoption,
                "second",
                comm,
                &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
                &hbad_read,
            ),
        );
        assert!(dest.iter().all(|a| a.as_slice().iter().all(|x| *x == -10)));
        read_hdf5_named_collection(
            &hoption,
            "second",
            comm,
            &mut dest.iter_mut().map(|a| a.view_mut()).collect::<Vec<_>>(),
            &ro,
        )
        .unwrap();
        for (actual, expected) in dest.iter().zip(&source) {
            assert_eq!(actual.as_slice(), expected.as_slice());
        }
    }

    support::cleanup_owned_temp_dir(&world, &dir);
    if world.rank() == 0 {
        println!("NAMED_COLLECTIONS_OK");
    }
}

fn scalar_named_roundtrip<T: IoElement + PartialEq + std::fmt::Debug>(
    world: &mpi::topology::SimpleCommunicator,
    dir: &std::path::Path,
    name: &str,
    value: T,
) {
    let topology = MpiTopology::<2>::new(world, [world.size() as usize, 1]).unwrap();
    let pencil = Pencil::<2, 2>::new(topology, [2, 2], [0, 1]).unwrap();
    let source = PencilArray::from_elem(pencil, ExtraShape::scalar(), value).unwrap();
    let comm = source.pencil().topology().communicator();
    let path = dir.join(name);
    let views = [source.view()];
    write_mpi_named_collection(&path, "scalar", comm, &views, &MpiIoOptions::default()).unwrap();
    let reader_p = Pencil::<2, 2>::new_permuted(
        MpiTopology::new(world, [1, world.size() as usize]).unwrap(),
        [2, 2],
        [1, 0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let zero = T::decode_le(&[0; 16][..T::WIDTH]);
    let mut destination = PencilArray::from_elem(reader_p, ExtraShape::scalar(), zero).unwrap();
    let destination_topology = destination.pencil().topology().clone();
    let destination_comm = destination_topology.communicator();
    read_mpi_named_collection(
        &path,
        "scalar",
        destination_comm,
        &mut [destination.view_mut()],
        &MpiIoOptions::default(),
    )
    .unwrap();
    assert!(destination.as_slice().iter().all(|x| *x == value));

    #[cfg(feature = "parallel-hdf5")]
    {
        let hpath = dir.join(format!("{name}.h5"));
        write_hdf5_named_collection(&hpath, "scalar", comm, &views, &Hdf5WriteOptions::default())
            .unwrap();
        let mut hdest = PencilArray::from_elem(
            Pencil::<2, 2>::new_permuted(
                MpiTopology::new(world, [1, world.size() as usize]).unwrap(),
                [2, 2],
                [1, 0],
                AxisPermutation::new([1, 0]).unwrap(),
            )
            .unwrap(),
            ExtraShape::scalar(),
            zero,
        )
        .unwrap();
        let hdest_topology = hdest.pencil().topology().clone();
        let hdest_comm = hdest_topology.communicator();
        read_hdf5_named_collection(
            &hpath,
            "scalar",
            hdest_comm,
            &mut [hdest.view_mut()],
            &Hdf5ReadOptions::default(),
        )
        .unwrap();
        assert!(hdest.as_slice().iter().all(|x| *x == value));
    }
}

fn named_collections_cover_all_scalar_types(world: &mpi::topology::SimpleCommunicator) {
    let dir = support::owned_temp_dir(world, "io-named-scalars");
    scalar_named_roundtrip(world, &dir, "i8", -3i8);
    scalar_named_roundtrip(world, &dir, "u8", 3u8);
    scalar_named_roundtrip(world, &dir, "i16", -300i16);
    scalar_named_roundtrip(world, &dir, "u16", 300u16);
    scalar_named_roundtrip(world, &dir, "i32", -30_000i32);
    scalar_named_roundtrip(world, &dir, "u32", 30_000u32);
    scalar_named_roundtrip(world, &dir, "i64", -3_000_000i64);
    scalar_named_roundtrip(world, &dir, "u64", 3_000_000u64);
    scalar_named_roundtrip(world, &dir, "f32", 1.25f32);
    scalar_named_roundtrip(world, &dir, "f64", -1.25f64);
    scalar_named_roundtrip(world, &dir, "cf32", Complex::new(1.0f32, -2.0));
    scalar_named_roundtrip(world, &dir, "cf64", Complex::new(1.0f64, -2.0));
    support::cleanup_owned_temp_dir(world, &dir);
}

fn assert_invalid_option_error(rank: i32, label: &str, result: Result<(), CollectionIoError>) {
    match result {
        Err(CollectionIoError::Io(IoError::InvalidInput(_))) => {}
        other => panic!(
            "rank {rank}: {label}: expected CollectionIoError::Io(IoError::InvalidInput(_)), got {other:?}"
        ),
    }
}
