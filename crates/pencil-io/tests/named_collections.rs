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
use support::{
    all_ranks as all_ranks_ok, assert_eq_saved, assert_eq_slices, root_image, views, views_mut,
};

fn assert_rejected_write_then_recover(
    world: &mpi::topology::SimpleCommunicator,
    path: &std::path::Path,
    comm: &mpi::topology::CartesianCommunicator,
    views: &[pencil_array::PencilArrayView<'_, i32, 2, 2>],
    options: &MpiIoOptions,
    rejected: Result<(), CollectionIoError>,
) {
    assert!(rejected.is_err());
    world.barrier();
    assert!(!path.exists());
    world.barrier();
    write_mpi_named_collection(path, "good", comm, views, options).unwrap();
}

fn make_members<const N: usize, const M: usize>(
    pencil: &std::sync::Arc<Pencil<N, M>>,
    extra: &[usize],
    count: usize,
    fill: i32,
) -> Vec<PencilArray<i32, N, M>> {
    let extra = ExtraShape::new(extra).unwrap();
    (0..count)
        .map(|_| PencilArray::from_elem(pencil.clone(), extra.clone(), fill).unwrap())
        .collect()
}

fn base2_tag(component: usize, e: usize, x: usize, y: usize) -> i32 {
    (component * 10_000 + e * 1_000 + x * 100 + y) as i32
}

fn asym_tag(member: usize, e0: usize, e1: usize, x: usize, y: usize) -> i32 {
    (member * 100_000 + e1 * 1_000 + e0 * 100 + x * 10 + y) as i32
}

fn for_asym_local(
    member: usize,
    ranges: &[std::ops::Range<usize>; 2],
    mut f: impl FnMut([usize; 2], [usize; 2], i32) -> bool,
) -> bool {
    let mut ok = true;
    for e0 in 0..2 {
        for e1 in 0..4 {
            for x in 0..ranges[0].len() {
                for y in 0..ranges[1].len() {
                    let tag = asym_tag(member, e0, e1, ranges[0].start + x, ranges[1].start + y);
                    ok &= f([e0, e1], [x, y], tag);
                }
            }
        }
    }
    ok
}

#[cfg(feature = "parallel-hdf5")]
fn h5_count3_tag(member: usize, e0: usize, e1: usize, x: usize, y: usize, z: usize) -> i32 {
    (((((member * 7 + e1) * 4 + e0) * 5 + z) * 3 + y) * 2 + x) as i32
}

#[cfg(feature = "parallel-hdf5")]
fn for_count3_local(
    member: usize,
    ranges: &[std::ops::Range<usize>; 3],
    mut f: impl FnMut([usize; 2], [usize; 3], i32) -> bool,
) -> bool {
    let mut ok = true;
    for e0 in 0..4 {
        for e1 in 0..7 {
            for z in 0..ranges[2].len() {
                for y in 0..ranges[1].len() {
                    for x in 0..ranges[0].len() {
                        let tag = h5_count3_tag(
                            member,
                            e0,
                            e1,
                            ranges[0].start + x,
                            ranges[1].start + y,
                            ranges[2].start + z,
                        );
                        ok &= f([e0, e1], [x, y, z], tag);
                    }
                }
            }
        }
    }
    ok
}

macro_rules! check_option_cycle {
    ($world:expr, $path:expr, $label:literal, $sentinel:expr, $comm:expr, $views:expr, $source:expr, $dest:expr,
     $bad_w:expr, $good_w:expr, $bad_r:expr, $good_r:expr, $write:ident, $append:ident, $read:ident) => {{
        assert_invalid_option_error(
            $world.rank(),
            concat!($label, " write"),
            $write($path, "bad", $comm, $views, $bad_w),
        );
        $world.barrier();
        assert!(!$path.exists());
        $world.barrier();
        $write($path, "first", $comm, $views, $good_w).unwrap();
        assert_invalid_option_error(
            $world.rank(),
            concat!($label, " append"),
            $append($path, "bad", $comm, $views, $bad_w),
        );
        $append($path, "second", $comm, $views, $good_w).unwrap();
        for a in $dest.iter_mut() {
            a.as_mut_slice().fill($sentinel);
        }
        assert_invalid_option_error(
            $world.rank(),
            concat!($label, " read"),
            $read($path, "second", $comm, &mut views_mut($dest), $bad_r),
        );
        assert!(
            $dest
                .iter()
                .all(|a| a.as_slice().iter().all(|x| *x == $sentinel))
        );
        $read($path, "second", $comm, &mut views_mut($dest), $good_r).unwrap();
        assert_eq_slices($dest, $source);
    }};
}

#[test]
fn named_collections_mpi_roundtrip_append_and_collective_validation() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    macro_rules! assert_all {
        ($cond:expr $(, $($msg:tt)+)?) => {{
            let ok = all_ranks_ok(&world, $cond);
            assert!(ok $(, $($msg)+)?);
        }};
    }
    named_collections_cover_all_scalar_types(&world);
    let dir = support::owned_temp_dir(&world, "io-named-collections");
    let topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let pencil = Pencil::<2, 2>::new(topology.clone(), [3, 5], [0, 1]).unwrap();
    let comm = topology.communicator();
    let options = MpiIoOptions::default();
    let mut source = make_members(&pencil, &[2], 2, 0);
    for (component, a) in source.iter_mut().enumerate() {
        let ranges = a.pencil().local_ranges().clone();
        for e in 0..2 {
            for x in 0..ranges[0].len() {
                for y in 0..ranges[1].len() {
                    *a.view_mut().get_local_mut(&[e], [x, y]).unwrap() =
                        base2_tag(component, e, ranges[0].start + x, ranges[1].start + y);
                }
            }
        }
    }
    let src_views = views(&source);
    let path = dir.join("named.pio");

    write_mpi_named_collection(&path, "first", comm, &src_views, &options).unwrap();
    append_mpi_named_collection(&path, "second", comm, &src_views, &options).unwrap();
    let empty_path = dir.join("empty.pio");
    assert_rejected_write_then_recover(
        &world,
        &empty_path,
        comm,
        &src_views,
        &options,
        write_mpi_named_collection(&empty_path, "empty", comm, &src_views[..0], &options),
    );
    if world.size() > 1 {
        let n = if world.rank() == 0 { 1 } else { 2 };
        let count_bad = dir.join("count-bad.pio");
        assert_rejected_write_then_recover(
            &world,
            &count_bad,
            comm,
            &src_views,
            &options,
            write_mpi_named_collection(&count_bad, "bad", comm, &src_views[..n], &options),
        );
    }
    let bad = PencilArray::from_elem(
        pencil.clone(),
        ExtraShape::new([if world.rank() == 0 { 3 } else { 2 }]).unwrap(),
        0i32,
    )
    .unwrap();
    let member_bad = dir.join("member-bad.pio");
    assert_rejected_write_then_recover(
        &world,
        &member_bad,
        comm,
        &src_views,
        &options,
        write_mpi_named_collection(
            &member_bad,
            "bad",
            comm,
            &[source[0].view(), bad.view()],
            &options,
        ),
    );

    let mut dest = make_members(&pencil, &[2], 2, -7);
    read_mpi_named_collection(&path, "second", comm, &mut views_mut(&mut dest), &options).unwrap();
    assert_eq_slices(&dest, &source);

    let check_legacy_roundtrip =
        |dest: &mut [PencilArray<i32, 2, 2>],
         write_op: &mut dyn FnMut(),
         read_op: &mut dyn FnMut(&mut [pencil_array::PencilArrayViewMut<'_, i32, 2, 2>])| {
            write_op();
            for m in dest.iter_mut() {
                m.as_mut_slice().fill(-8);
            }
            read_op(&mut views_mut(dest));
            assert_eq_slices(dest, &source);
        };
    let legacy = dir.join("collection-options.pio");
    let independent = MpiIoOptions::default().mode(pencil_io::MpiIoMode::Independent);
    check_legacy_roundtrip(
        &mut dest,
        &mut || {
            pencil_io::write_mpi_collection_with_options(&legacy, comm, &src_views, &independent)
                .unwrap()
        },
        &mut |v| {
            pencil_io::read_mpi_collection_with_options(&legacy, comm, v, &independent).unwrap()
        },
    );

    let before: Vec<_> = dest.iter().map(|a| a.as_slice().to_vec()).collect();
    assert!(
        read_mpi_named_collection(&path, "missing", comm, &mut views_mut(&mut dest), &options)
            .is_err()
    );
    assert_eq_saved(&dest, &before);

    let mut invalid =
        PencilArray::from_elem(pencil.clone(), ExtraShape::new([3]).unwrap(), -11i32).unwrap();
    let invalid_before = invalid.as_slice().to_vec();
    assert!(
        read_mpi_named_collection(
            &path,
            "second",
            comm,
            &mut [dest[0].view_mut(), invalid.view_mut()],
            &options
        )
        .is_err()
    );
    assert_eq!(invalid.as_slice(), invalid_before.as_slice());
    write_mpi_named_collection(
        dir.join("read-retry.pio"),
        "retry",
        comm,
        &src_views,
        &options,
    )
    .unwrap();

    // Name disagreement and operation disagreement must not create or mutate a file.
    if world.size() > 1 {
        let mismatch = dir.join("name-mismatch.pio");
        assert_rejected_write_then_recover(
            &world,
            &mismatch,
            comm,
            &src_views,
            &options,
            write_mpi_named_collection(
                &mismatch,
                format!("name-{}", world.rank()),
                comm,
                &src_views,
                &options,
            ),
        );

        let controls = dir.join("controls-mismatch.pio");
        let mixed = if world.rank() == 0 {
            MpiIoOptions::default().mode(pencil_io::MpiIoMode::Independent)
        } else {
            MpiIoOptions::default().hint("cb_buffer_size", "2097152")
        };
        assert_rejected_write_then_recover(
            &world,
            &controls,
            comm,
            &src_views,
            &options,
            write_mpi_named_collection(&controls, "mixed", comm, &src_views, &mixed),
        );

        let opcode = dir.join("opcode-mismatch.pio");
        let result = if world.rank() == 0 {
            write_mpi_named_collection(&opcode, "x", comm, &src_views, &options)
        } else {
            append_mpi_named_collection(&opcode, "x", comm, &src_views, &options)
        };
        assert_rejected_write_then_recover(&world, &opcode, comm, &src_views, &options, result);
    }

    let bad = MpiIoOptions::default().hint("", "bad");
    let option_path = dir.join("option-variant.pio");
    check_option_cycle!(
        world,
        &option_path,
        "mpi named collection",
        -4,
        comm,
        &src_views,
        &source,
        &mut dest,
        &bad,
        &options,
        &bad,
        &options,
        write_mpi_named_collection,
        append_mpi_named_collection,
        read_mpi_named_collection
    );

    // COUNT=3 with an asymmetric extra [2,4]: the combined extra is [2,4,3].
    let asym_topology = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let asym_pencil = Pencil::<2, 2>::new(asym_topology.clone(), [3, 5], [0, 1]).unwrap();
    let asym_comm = asym_topology.communicator();
    let mut asym = make_members(&asym_pencil, &[2, 4], 3, 0);
    for (member, a) in asym.iter_mut().enumerate() {
        let ranges = a.pencil().local_ranges().clone();
        for_asym_local(member, &ranges, |ex, loc, tag| {
            *a.view_mut().get_local_mut(&ex, loc).unwrap() = tag;
            true
        });
    }
    let asym_views = views(&asym);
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
                && records[0].name() == Some("asym")
                && records[0].global_shape() == [3, 5]
                && records[0].extra_shape() == [2, 4, 3]
                && records[0].scalar_type() == pencil_io::ScalarType::I32
                && records[1].name() == Some("asym2")
                && records[1].extra_shape() == [2, 4, 3]
        });
    assert_all!(
        catalog_ok,
        "asymmetric collection fields: write={write_result:?} append={append_result:?} catalog={catalog_result:?}"
    );

    // Independent raw oracle: container, both record headers/offsets/lengths,
    // both commit words, and the member-outermost payload order.
    let raw = root_image(&world, &asym_path);
    let word = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
    assert_eq!((&raw[..8], word(8), word(16)), (&b"PIONAM04"[..], 4, 32));
    let expected_payload: Vec<i32> = (0..3)
        .flat_map(|member| {
            (0..4).flat_map(move |e1| {
                (0..2).flat_map(move |e0| {
                    (0..5).flat_map(move |y| (0..3).map(move |x| asym_tag(member, e0, e1, x, y)))
                })
            })
        })
        .collect();
    let mut at = 32usize;
    for (index, name) in ["asym", "asym2"].into_iter().enumerate() {
        assert_eq!((&raw[at..at + 8], word(at + 8)), (&b"PIOREC04"[..], 4));
        let (name_len, metadata_len, payload, total) = (
            word(at + 16) as usize,
            word(at + 24) as usize,
            word(at + 32) as usize,
            word(at + 40) as usize,
        );
        assert_eq!(
            (word(at + 48), word(at + 56)),
            (pencil_io::ScalarType::I32.code(), 4)
        );
        assert_eq!(&raw[at + 72..at + 72 + name_len], name.as_bytes());
        let metadata = at + 72 + name_len;
        assert_eq!(
            (word(metadata), word(metadata + 8), metadata_len),
            (2, 3, 16 + 8 * 5)
        );
        for (slot, dimension) in [3u64, 5, 2, 4, 3].into_iter().enumerate() {
            assert_eq!(word(metadata + 16 + 8 * slot), dimension);
        }
        assert_eq!(
            (payload, total),
            (
                3 * 5 * 2 * 4 * 3 * 4,
                72 + name_len + metadata_len + payload + 8
            )
        );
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

    // Read through a different grid and permutation, checking every local coordinate.
    let reader_pencil = Pencil::<2, 2>::new_permuted(
        MpiTopology::<2>::new(&world, [1, world.size() as usize]).unwrap(),
        [3, 5],
        [1, 0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let mut asym_read = make_members(&reader_pencil, &[2, 4], 3, -9);
    let read_result = read_mpi_named_collection(
        &asym_path,
        "asym",
        reader_pencil.topology().communicator(),
        &mut views_mut(&mut asym_read),
        &options,
    );
    for (member, a) in asym_read.iter().enumerate() {
        let ranges = a.pencil().local_ranges().clone();
        let values_ok = for_asym_local(member, &ranges, |ex, loc, tag| {
            a.view().get_local(&ex, loc) == Some(&tag)
        });
        assert_all!(
            read_result.is_ok() && values_ok,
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
        check_legacy_roundtrip(
            &mut dest,
            &mut || {
                pencil_io::write_hdf5_collection_with_options(&legacy, comm, &src_views, &wo)
                    .unwrap()
            },
            &mut |v| pencil_io::read_hdf5_collection_with_options(&legacy, comm, v, &ro).unwrap(),
        );
        write_hdf5_named_collection(&hpath, "first", comm, &src_views, &wo).unwrap();
        append_hdf5_named_collection(&hpath, "second", comm, &src_views, &wo).unwrap();
        for a in &mut dest {
            a.as_mut_slice().fill(-9);
        }
        read_hdf5_named_collection(&hpath, "second", comm, &mut views_mut(&mut dest), &ro).unwrap();
        assert_eq_slices(&dest, &source);

        let mut changed = make_members(&reader_pencil, &[2], 2, -8);
        read_hdf5_named_collection(
            &hpath,
            "first",
            reader_pencil.topology().communicator(),
            &mut views_mut(&mut changed),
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
                            base2_tag(component, e, ranges[0].start + x, ranges[1].start + y)
                        );
                    }
                }
            }
        }

        // COUNT=3 / extra=[4,7] native geometry and member-outermost payload.
        // Keep the preparation Arc alive through the rank agreement.
        let prepare_count3 =
            |decomp: [usize; 3], perm: Option<[usize; 3]>, fill: i32, label: &str| {
                let topo = MpiTopology::<3>::new(&world, [world.size() as usize, 1, 1])
                    .map_err(|e| e.to_string());
                let prepared = (|| -> Result<_, String> {
                    let t = topo.as_ref().map_err(|e| e.to_string())?;
                    let p = match perm {
                        Some(perm) => Pencil::<3, 3>::new_permuted(
                            t.clone(),
                            [2, 3, 5],
                            decomp,
                            AxisPermutation::new(perm).map_err(|e| e.to_string())?,
                        ),
                        None => Pencil::<3, 3>::new(t.clone(), [2, 3, 5], decomp),
                    }
                    .map_err(|e| e.to_string())?;
                    let extra = ExtraShape::new([4, 7]).map_err(|e| e.to_string())?;
                    let members = (0..3)
                        .map(|_| {
                            PencilArray::from_elem(p.clone(), extra.clone(), fill)
                                .map_err(|e| e.to_string())
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok((p, members))
                })();
                assert_all!(
                    prepared.is_ok(),
                    "hdf5 count3 {label} preparation: {:?}",
                    prepared.as_ref().err()
                );
                prepared.unwrap()
            };
        let (h5_pencil, mut h5_members) = prepare_count3([2, 0, 1], None, 0, "writer");
        let mut fill_ok = true;
        for (member, a) in h5_members.iter_mut().enumerate() {
            let ranges = a.pencil().local_ranges().clone();
            let mut view = a.view_mut();
            fill_ok &= for_count3_local(member, &ranges, |ex, loc, tag| {
                view.get_local_mut(&ex, loc).map(|s| *s = tag).is_some()
            });
        }
        assert_all!(fill_ok, "hdf5 count3 writer local indices");
        let h5_views = views(&h5_members);
        let h5_path = dir.join("named-asym3.h5");
        let h5_comm = h5_pencil.topology().communicator();
        let h5_written = write_hdf5_named_collection(
            &h5_path,
            "asym3",
            h5_comm,
            &h5_views,
            &Hdf5WriteOptions::default(),
        );
        assert_all!(h5_written.is_ok(), "hdf5 count3 write: {h5_written:?}");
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
                                    let tag = h5_count3_tag(member, e0, e1, x, y, z);
                                    let index = tag as usize;
                                    if raw.get(index) != Some(&tag) {
                                        return Err(format!("count3 payload {index}"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            drop((dataset, group));
            file.close().map_err(|e| e.to_string())
        });
        world.barrier();
        let h5_catalog = pencil_io::read_hdf5_catalog(&h5_path, h5_comm);
        let h5_catalog_ok = h5_catalog.as_ref().is_ok_and(|entries| {
            entries.len() == 1
                && entries[0].name() == Some("asym3")
                && entries[0].global_shape() == [2, 3, 5]
                && entries[0].extra_shape() == [4, 7, 3]
        });
        assert_all!(h5_catalog_ok, "hdf5 count3 catalog: {h5_catalog:?}");

        let (reader_p3, mut reader_members) =
            prepare_count3([0, 1, 2], Some([1, 2, 0]), -9, "reader");
        let reader_result = read_hdf5_named_collection(
            &h5_path,
            "asym3",
            reader_p3.topology().communicator(),
            &mut views_mut(&mut reader_members),
            &Hdf5ReadOptions::default(),
        );
        assert_all!(
            reader_result.is_ok(),
            "hdf5 count3 reader: {reader_result:?}"
        );
        for (member, a) in reader_members.iter().enumerate() {
            let ranges = a.pencil().local_ranges().clone();
            let values_ok = for_count3_local(member, &ranges, |ex, loc, tag| {
                a.view().get_local(&ex, loc) == Some(&tag)
            });
            assert_all!(values_ok, "hdf5 count3 reader member {member}");
        }

        let hbad_write = Hdf5WriteOptions::default().hint("", "bad");
        let hbad_read = Hdf5ReadOptions::default().hint("", "bad");
        let hoption = dir.join("option-variant.h5");
        check_option_cycle!(
            world,
            &hoption,
            "hdf5 named collection",
            -10,
            comm,
            &src_views,
            &source,
            &mut dest,
            &hbad_write,
            &wo,
            &hbad_read,
            &ro,
            write_hdf5_named_collection,
            append_hdf5_named_collection,
            read_hdf5_named_collection
        );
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
    let mut destination =
        PencilArray::from_elem(reader_p.clone(), ExtraShape::scalar(), zero).unwrap();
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
        let mut hdest = PencilArray::from_elem(reader_p, ExtraShape::scalar(), zero).unwrap();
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
    scalar_named_roundtrip(world, &dir, "i32", -30_000i32);
    scalar_named_roundtrip(world, &dir, "i64", -3_000_000i64);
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
