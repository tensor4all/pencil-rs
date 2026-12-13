//! One MPI initialization, exercised under 1, 4 and 6 ranks.
use mpi::traits::*;
use pencil_array::{
    AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray, partition_range,
};
use pencil_io::{
    IoElement, IoError, MpiIoMode, MpiIoOptions, read_mpi_chunked, read_mpi_chunked_catalog,
    write_mpi_chunked,
};
use std::{path::Path, sync::Arc};
mod support;
use mpi::collective::SystemOperation;
use support::{cleanup_owned_temp_dir, owned_temp_dir};

struct WireObservation {
    rank: i32,
    size: i32,
    actual: String,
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

fn root_read_status<C: Communicator + CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<Vec<u8>, String> {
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
        return Err(prepared
            .err()
            .unwrap_or_else(|| "peer root read failed".to_owned()));
    }
    let (mut bytes, mut len) = prepared.unwrap_or_default();
    world.process_at_rank(0).broadcast_into(&mut len);
    bytes.resize(len as usize, 0);
    world.process_at_rank(0).broadcast_into(&mut bytes[..]);
    Ok(bytes)
}

fn chunked_wire<C: Communicator + CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<String, String> {
    let bytes = root_read_status(world, path)?;
    let magic = bytes
        .get(..8)
        .ok_or_else(|| "short chunked wire image".to_owned())?;
    let version = bytes
        .get(8..16)
        .and_then(|raw| <[u8; 8]>::try_from(raw).ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| "short chunked wire image".to_owned())?;
    Ok(format!("{}/{}", String::from_utf8_lossy(magic), version))
}

fn replace_checked<C: Communicator + CommunicatorCollectives>(c: &C, p: &Path, b: &[u8]) {
    let local = if c.rank() == 0 {
        std::fs::write(p, b).map_err(|error| error.to_string())
    } else {
        Ok(())
    };
    let local_ok = i32::from(local.is_ok());
    let mut all_ok = 0;
    c.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    if all_ok != 1 {
        panic!(
            "chunked wire image write failed: {}",
            local.err().unwrap_or_default()
        );
    }
    c.barrier();
}

fn agreed<C: Communicator + CommunicatorCollectives>(c: &C, ok: bool) -> bool {
    let mut all_ok = 0;
    c.all_reduce_into(&i32::from(ok), &mut all_ok, SystemOperation::min());
    all_ok == 1
}
fn replace(c: &impl CommunicatorCollectives, p: &Path, b: &[u8]) {
    if c.rank() == 0 {
        std::fs::write(p, b).unwrap();
    }
    c.barrier();
}
fn u(b: &[u8], i: usize) -> usize {
    u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap()) as usize
}
fn array<T: IoElement>(
    t: Arc<MpiTopology<2>>,
    extra: usize,
    v: T,
    perm: [usize; 2],
) -> PencilArray<T, 2, 2> {
    let p = Pencil::new_permuted(t, [3, 5], [0, 1], AxisPermutation::new(perm).unwrap()).unwrap();
    PencilArray::from_elem(p, ExtraShape::new([extra]).unwrap(), v).unwrap()
}
fn scalar<T: IoElement + PartialEq + std::fmt::Debug>(
    world: &mpi::topology::SimpleCommunicator,
    dir: &Path,
    value: impl Fn(usize) -> T,
) {
    let t = MpiTopology::new(world, [world.size() as usize, 1]).unwrap();
    let c = t.communicator();
    for extra in [2, 0] {
        for perm in [[1, 0], [0, 1]] {
            for mode in [MpiIoMode::Collective, MpiIoMode::Independent] {
                let mut src = array(t.clone(), extra, value(0), perm);
                // Values indexed logically make permuted physical order independently visible.
                let r = src.pencil().local_ranges().clone();
                for e in 0..extra {
                    for x in 0..r[0].len() {
                        for y in 0..5 {
                            *src.view_mut().get_local_mut(&[e], [x, y]).unwrap() =
                                value(e * 15 + (r[0].start + x) * 5 + y);
                        }
                    }
                }
                let p = dir.join(format!("{}-{extra}-{perm:?}-{mode:?}", T::CODE));
                let opts = MpiIoOptions::default()
                    .mode(mode)
                    .hint("cb_buffer_size", "1048576");
                let write_result = write_mpi_chunked(&p, src.view(), &opts);
                let mut dst = array(t.clone(), extra, value(99), perm);
                let read_result = read_mpi_chunked(&p, dst.view_mut(), &opts);
                let catalog_result = read_mpi_chunked_catalog(&p, c, &opts);
                let provenance: Vec<_> = [world.size() as u64, 1, perm[0] as u64, perm[1] as u64]
                    .into_iter()
                    .flat_map(u64::to_le_bytes)
                    .collect();
                let check_ok = write_result.is_ok()
                    && read_result.is_ok()
                    && src.as_slice() == dst.as_slice()
                    && catalog_result.as_ref().is_ok_and(|info| {
                        info.name().is_none()
                            && info.global_shape() == [3u64, 5].as_slice()
                            && info.extra_shape() == [extra as u64].as_slice()
                            && info.scalar_type().code() == T::CODE
                            && info.provenance() == provenance.as_slice()
                    });
                assert!(
                    agreed(c, check_ok),
                    "chunked roundtrip values/catalog: write={write_result:?} read={read_result:?} catalog={catalog_result:?}"
                );
                let raw_check = if c.rank() == 0 {
                    std::fs::read(&p)
                        .map_err(|error| error.to_string())
                        .and_then(|b| {
                            if b.len() < 96 {
                                return Err("short chunked image".to_owned());
                            }
                            let mut expected = Vec::new();
                            for rank in 0..c.size() {
                                let coords = c.rank_to_coordinates(rank);
                                let r = partition_range(3, c.size() as usize, coords[0] as usize)
                                    .map_err(|error| error.to_string())?;
                                for e in 0..extra {
                                    if perm == [1, 0] {
                                        // Memory axes [y, x] with y fastest.
                                        for x in r.clone() {
                                            for y in 0..5 {
                                                value(e * 15 + x * 5 + y).encode_le(&mut expected);
                                            }
                                        }
                                    } else {
                                        // Memory axes [x, y] with x fastest.
                                        for y in 0..5 {
                                            for x in r.clone() {
                                                value(e * 15 + x * 5 + y).encode_le(&mut expected);
                                            }
                                        }
                                    }
                                }
                            }
                            let header_ok =
                                &b[..8] == b"PNCHUNK4" && u(&b, 1) == 4 && u(&b, 10) == 1;
                            let payload_ok = b.get(u(&b, 2)..) == Some(expected.as_slice());
                            let end_ok = u(&b, 3) == b.len();
                            Ok(header_ok && payload_ok && end_ok)
                        })
                } else {
                    Ok(true)
                };
                let mut raw_read = 0;
                c.all_reduce_into(
                    &i32::from(raw_check.is_ok()),
                    &mut raw_read,
                    SystemOperation::min(),
                );
                if raw_read != 1 {
                    panic!(
                        "chunked raw oracle observation failed: {:?}",
                        raw_check.err()
                    );
                }
                assert!(
                    agreed(c, raw_check.unwrap_or(false)),
                    "chunked physical CM raw oracle"
                );
                c.barrier();
            }
        }
    }
}
fn total_rank_bound(
    world: &mpi::topology::SimpleCommunicator,
    dir: &Path,
) -> Option<WireObservation> {
    // Each rank count is legal independently, but 2 + 1023 exceeds 1024.
    let t = MpiTopology::new(world, [world.size() as usize, 1]).unwrap();
    let c = t.communicator();
    let pencil = Pencil::new(t.clone(), [3, 5], [0, 1]).unwrap();
    let mut dst = PencilArray::from_elem(
        pencil.clone(),
        ExtraShape::new(vec![1; 1023]).unwrap(),
        99i64,
    )
    .unwrap();
    let opts = MpiIoOptions::default();
    let absent = dir.join("rank-bound-absent");
    let existing = dir.join("rank-bound-existing");
    replace_checked(c, &existing, b"unchanged");
    for path in [&absent, &existing] {
        let write = write_mpi_chunked(path, dst.view(), &opts);
        assert!(agreed(c, write.is_err()), "chunked invalid write rejected");
        let read = read_mpi_chunked(path, dst.view_mut(), &opts);
        assert!(agreed(c, read.is_err()), "chunked invalid read rejected");
    }
    // A single invalid rank must also reject collectively, after common entry.
    if world.size() > 1 {
        let valid = array(t.clone(), 1, 42i64, [0, 1]);
        let src = if c.rank() == 0 {
            dst.view()
        } else {
            valid.view()
        };
        assert!(
            agreed(c, write_mpi_chunked(&absent, src, &opts).is_err()),
            "chunked invalid-rank write rejected"
        );
        let result = if c.rank() == 0 {
            write_mpi_chunked(&absent, dst.view(), &opts)
        } else {
            read_mpi_chunked_catalog(&absent, c, &opts).map(|_| ())
        };
        assert!(
            agreed(
                c,
                matches!(
                    result,
                    Err(pencil_io::IoError::CollectiveDescriptorMismatch)
                )
            ),
            "chunked mixed entry rejected"
        );
    }
    assert!(agreed(c, !absent.exists()), "chunked absent path");
    let existing_local = std::fs::read(&existing).map_err(|error| error.to_string());
    let mut existing_read = 0;
    c.all_reduce_into(
        &i32::from(existing_local.is_ok()),
        &mut existing_read,
        SystemOperation::min(),
    );
    if existing_read != 1 {
        panic!(
            "chunked existing image observation failed: {:?}",
            existing_local.err()
        );
    }
    assert!(
        agreed(
            c,
            existing_local.unwrap_or_default().as_slice() == b"unchanged"
        ),
        "chunked existing image bytes"
    );
    assert!(
        agreed(c, dst.as_slice().iter().all(|&x| x == 99)),
        "chunked rank-bound destination unchanged"
    );

    // The boundary itself is legal. Add one unit extra axis to its otherwise
    // canonical file, shifting the header/end and every block offset together.
    let valid =
        PencilArray::from_elem(pencil, ExtraShape::new(vec![1; 1022]).unwrap(), 42i64).unwrap();
    let path = dir.join("rank-bound-header");
    let first_write = write_mpi_chunked(&path, valid.view(), &opts);
    let mut first_write_all = 0;
    world.all_reduce_into(
        &i32::from(first_write.is_ok()),
        &mut first_write_all,
        SystemOperation::min(),
    );
    if first_write_all != 1 {
        panic!("chunked first successful write failed: {first_write:?}");
    }
    let (rank, size) =
        wire_rank_size(world).unwrap_or_else(|error| panic!("chunked wire setup failed: {error}"));
    let actual = chunked_wire(world, &path)
        .unwrap_or_else(|error| panic!("chunked wire observation failed: {error}"));
    if actual != "PNCHUNK4/4" {
        return Some(WireObservation { rank, size, actual });
    }
    let boundary_catalog = read_mpi_chunked_catalog(&path, c, &opts);
    assert!(
        agreed(c, boundary_catalog.is_ok()),
        "chunked boundary catalog"
    );
    let mutation = if c.rank() == 0 {
        std::fs::read(&path)
            .map_err(|error| error.to_string())
            .and_then(|mut b| {
                let records = 12 + 2 * 2 + 1023 + 2 * 2;
                let needed = (records + c.size() as usize * 8 + 8) * 8;
                if b.len() < needed {
                    return Err("short chunked header".to_owned());
                }
                let header_len = u(&b, 2) + 8;
                let end = b.len() + 8;
                b.splice((12 + 2 + 1022) * 8..(12 + 2 + 1022) * 8, 1u64.to_le_bytes());
                for (i, value) in [(2, header_len), (3, end), (7, 1023)] {
                    b[i * 8..i * 8 + 8].copy_from_slice(&(value as u64).to_le_bytes());
                }
                for rank in 0..c.size() as usize {
                    let i = records + rank * 8 + 7;
                    let offset = u(&b, i) + 8;
                    b[i * 8..i * 8 + 8].copy_from_slice(&(offset as u64).to_le_bytes());
                }
                std::fs::write(&path, b).map_err(|error| error.to_string())
            })
    } else {
        Ok(())
    };
    let mut mutation_ok = 0;
    c.all_reduce_into(
        &i32::from(mutation.is_ok()),
        &mut mutation_ok,
        SystemOperation::min(),
    );
    if mutation_ok != 1 {
        panic!("chunked header mutation failed: {:?}", mutation.err());
    }
    c.barrier();
    let before_local = std::fs::read(&path).map_err(|error| error.to_string());
    let mut before_ok = 0;
    c.all_reduce_into(
        &i32::from(before_local.is_ok()),
        &mut before_ok,
        SystemOperation::min(),
    );
    if before_ok != 1 {
        panic!(
            "chunked mutated image observation failed: {:?}",
            before_local.err()
        );
    }
    let before = before_local.unwrap_or_default();
    let mut valid_dst = valid;
    let valid_read = read_mpi_chunked(&path, valid_dst.view_mut(), &opts);
    let valid_ok = valid_read.is_err() && valid_dst.as_slice().iter().all(|&x| x == 42);
    assert!(agreed(c, valid_ok), "chunked mutated valid read");
    let dst_read = read_mpi_chunked(&path, dst.view_mut(), &opts);
    let dst_ok = dst_read.is_err() && dst.as_slice().iter().all(|&x| x == 99);
    assert!(agreed(c, dst_ok), "chunked mutated destination unchanged");
    let mutated_catalog = read_mpi_chunked_catalog(&path, c, &opts);
    assert!(
        agreed(c, mutated_catalog.is_err()),
        "chunked mutated catalog"
    );
    let after_local = std::fs::read(&path).map_err(|error| error.to_string());
    let mut after_ok = 0;
    c.all_reduce_into(
        &i32::from(after_local.is_ok()),
        &mut after_ok,
        SystemOperation::min(),
    );
    if after_ok != 1 {
        panic!(
            "chunked mutated image observation failed: {:?}",
            after_local.err()
        );
    }
    assert!(
        agreed(c, after_local.unwrap_or_default() == before),
        "chunked mutated image unchanged"
    );
    None
}
#[test]
fn chunked() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let dir = owned_temp_dir(&world, "chunked");
    if let Some(wire) = total_rank_bound(&world, &dir) {
        cleanup_owned_temp_dir(&world, &dir);
        drop(universe);
        panic!(
            "CM_CHUNKED_V4_WIRE rank={} size={} actual={} expected=PNCHUNK4/4",
            wire.rank, wire.size, wire.actual
        );
    }
    macro_rules! real { ($($t:ty),*)=> { $(scalar(&world,&dir,|i|i as $t);)* }; }
    real!(i32, i64, f32, f64);
    scalar(&world, &dir, |i| {
        num_complex::Complex::new(i as f32 + 0.25, -(i as f32) - 0.5)
    });
    scalar(&world, &dir, |i| {
        num_complex::Complex::new(i as f64 + 0.25, -(i as f64) - 0.5)
    });
    let t = MpiTopology::new(&world, [world.size() as usize, 1]).unwrap();
    let c = t.communicator();
    let p = dir.join("corruption");
    let opts = MpiIoOptions::default();
    let src = array(t.clone(), 2, 42i64, [1, 0]);
    write_mpi_chunked(&p, src.view(), &opts).unwrap();
    // Broadcast a pristine image, then corrupt every metadata word, including
    // every rank's coordinates, ranges, local count and byte offset.
    let b = root_read_status(c, &p)
        .unwrap_or_else(|error| panic!("chunked corruption image observation failed: {error}"));
    let mut dst = array(t.clone(), 2, 99i64, [1, 0]);
    for i in 0..u(&b, 2) / 8 {
        for value in [u64::MAX, 0] {
            if value == u(&b, i) as u64 {
                continue;
            }
            let mut bad = b.clone();
            bad[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
            replace(c, &p, &bad);
            assert!(
                read_mpi_chunked(&p, dst.view_mut(), &opts).is_err(),
                "word {i}"
            );
            assert!(dst.as_slice().iter().all(|&x| x == 99));
            assert!(
                read_mpi_chunked_catalog(&p, c, &opts).is_err(),
                "catalog word {i}"
            );
        }
    }
    // Offset overlap, header intrusion, gap, and out-of-bounds.
    let first_offset = 12 + 2 * 2 + 1 + 2 * 2 + 2 + 2 * 2 + 1;
    for off in [8, u(&b, 2) - 1, u(&b, 2) + 1, b.len() + 1] {
        let mut bad = b.clone();
        bad[first_offset * 8..first_offset * 8 + 8].copy_from_slice(&(off as u64).to_le_bytes());
        replace(c, &p, &bad);
        assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
        assert!(dst.as_slice().iter().all(|&x| x == 99));
    }
    for cut in [0, 7, 95, u(&b, 2) - 1, b.len() - 1] {
        replace(c, &p, &b[..cut]);
        assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
        assert!(dst.as_slice().iter().all(|&x| x == 99));
    }
    let mut trailing = b.clone();
    trailing.push(0);
    replace(c, &p, &trailing);
    assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
    replace_checked(c, &p, &b);
    // A retired scalar code is intact metadata about a type this version no
    // longer reads, so it reports the code instead of a malformed header. The
    // fixture is `i64`, so code 8 (`u64`, also 8 bytes) makes an otherwise
    // valid file.
    let mut retired = b.clone();
    retired[4 * 8..5 * 8].copy_from_slice(&8u64.to_le_bytes());
    replace_checked(c, &p, &retired);
    let read = read_mpi_chunked(&p, dst.view_mut(), &opts);
    let read_ok = matches!(&read, Err(IoError::UnsupportedScalar { code: 8 }))
        && dst.as_slice().iter().all(|&x| x == 99);
    assert!(agreed(c, read_ok), "retired code chunked read: {read:?}");
    let catalog = read_mpi_chunked_catalog(&p, c, &opts);
    assert!(
        agreed(
            c,
            matches!(&catalog, Err(IoError::UnsupportedScalar { code: 8 }))
        ),
        "retired code chunked catalog: {catalog:?}"
    );
    // The new magic with an old version and the old magic with the new version
    // are rejected independently, with the destination and data unchanged.
    let mut old_version = b.clone();
    old_version[8..16].copy_from_slice(&3u64.to_le_bytes());
    replace_checked(c, &p, &old_version);
    let read = read_mpi_chunked(&p, dst.view_mut(), &opts);
    let read_ok = matches!(&read, Err(IoError::InvalidFile { .. }))
        && dst.as_slice().iter().all(|&x| x == 99);
    assert!(agreed(c, read_ok), "old version chunked read");
    let catalog = read_mpi_chunked_catalog(&p, c, &opts);
    assert!(
        agreed(c, matches!(&catalog, Err(IoError::InvalidFile { .. }))),
        "old version chunked catalog"
    );
    let mut old_magic = b.clone();
    old_magic[..8].copy_from_slice(b"PNCHUNK3");
    replace_checked(c, &p, &old_magic);
    let read = read_mpi_chunked(&p, dst.view_mut(), &opts);
    let read_ok = matches!(&read, Err(IoError::InvalidFile { .. }))
        && dst.as_slice().iter().all(|&x| x == 99);
    assert!(agreed(c, read_ok), "old magic chunked read");
    let catalog = read_mpi_chunked_catalog(&p, c, &opts);
    assert!(
        agreed(c, matches!(&catalog, Err(IoError::InvalidFile { .. }))),
        "old magic chunked catalog"
    );
    replace_checked(c, &p, &b);
    // A different payload type and a different memory permutation are separate
    // rejections.
    let mut wrong = array(t.clone(), 2, 99f64, [1, 0]);
    assert!(read_mpi_chunked(&p, wrong.view_mut(), &opts).is_err());
    assert!(wrong.as_slice().iter().all(|&x| x == 99.0));
    let mut wrong = array(t.clone(), 2, 99i64, [0, 1]);
    assert!(read_mpi_chunked(&p, wrong.view_mut(), &opts).is_err());
    assert!(wrong.as_slice().iter().all(|&x| x == 99));
    if world.size() > 1 {
        let other = MpiTopology::new(&world, [1, world.size() as usize]).unwrap();
        let same =
            Pencil::new_permuted(other, [3, 5], [1, 0], AxisPermutation::new([1, 0]).unwrap())
                .unwrap();
        assert_eq!(same.local_ranges(), src.pencil().local_ranges());
        let mut wrong = PencilArray::from_elem(same, ExtraShape::new([2]).unwrap(), 99i64).unwrap();
        assert!(read_mpi_chunked(&p, wrong.view_mut(), &opts).is_err());
        assert!(wrong.as_slice().iter().all(|&x| x == 99));
        let one_axis = MpiTopology::new(&world, [world.size() as usize]).unwrap();
        assert!(read_mpi_chunked_catalog(&p, one_axis.communicator(), &opts).is_err());
        let solo = world
            .split_by_color(mpi::topology::Color::with_value(world.rank()))
            .unwrap();
        let solo_topology = MpiTopology::new(&solo, [1, 1]).unwrap();
        assert!(read_mpi_chunked_catalog(&p, solo_topology.communicator(), &opts).is_err());
        let divergent = if c.rank() == 0 {
            MpiIoOptions::default()
        } else {
            MpiIoOptions::default().mode(MpiIoMode::Independent)
        };
        assert!(read_mpi_chunked(&p, dst.view_mut(), &divergent).is_err());
        let divergent = if c.rank() == 0 {
            MpiIoOptions::default()
        } else {
            MpiIoOptions::default().hint("cb_buffer_size", "1048576")
        };
        assert!(read_mpi_chunked(&p, dst.view_mut(), &divergent).is_err());
        // Legacy/new calls must agree on the original communicator before any
        // new-format branch or communicator duplication.
        if c.rank() == 0 {
            assert!(pencil_io::read_mpi(&p, dst.view_mut()).is_err());
        } else {
            assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
        }
        // Different operation and arity must stop at the common entry protocol.
        if c.rank() == 0 {
            assert!(read_mpi_chunked_catalog(&p, c, &opts).is_err());
        } else {
            assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
        }
        let p1 = Pencil::new(t.clone(), [3, 5, 1], [0, 1]).unwrap();
        let mut a1 = PencilArray::from_elem(p1, ExtraShape::new([2]).unwrap(), 99i64).unwrap();
        if world.rank() == 0 {
            assert!(read_mpi_chunked(&p, a1.view_mut(), &opts).is_err());
        } else {
            assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
        }
    }
    assert!(pencil_io::read_mpi(&p, dst.view_mut()).is_err());
    let invalid_options = MpiIoOptions::default().hint("bad\0key", "value");
    let invalid_path = dir.join("must-not-exist");
    assert!(write_mpi_chunked(&invalid_path, src.view(), &invalid_options).is_err());
    assert!(!invalid_path.exists());
    assert!(src.as_slice().iter().all(|&x| x == 42));
    assert!(dst.as_slice().iter().all(|&x| x == 99));
    read_mpi_chunked(&p, dst.view_mut(), &opts).unwrap();
    assert_eq!(dst.as_slice(), src.as_slice());

    let overflow_extent = i32::MAX as usize;
    let empty_extra =
        ExtraShape::new([overflow_extent, overflow_extent, 5, 0]).expect("zero-element extra");
    let empty_src = PencilArray::from_elem(src.pencil().clone(), empty_extra.clone(), 42i64)
        .expect("empty source");
    let mut empty_dst =
        PencilArray::from_elem(dst.pencil().clone(), empty_extra, 99i64).expect("empty dest");
    let mpi_empty_path = dir.join("mpi-empty-overflow-extra");
    let chunked_empty_path = dir.join("chunked-empty-overflow-extra");
    assert!(agreed(
        c,
        pencil_io::write_mpi(&mpi_empty_path, empty_src.view()).is_ok()
    ));
    let chunked_empty_write = write_mpi_chunked(&chunked_empty_path, empty_src.view(), &opts);
    assert!(
        agreed(c, chunked_empty_write.is_ok()),
        "chunked zero-first write failed: {chunked_empty_write:?}"
    );
    let chunked_empty_read = read_mpi_chunked(&chunked_empty_path, empty_dst.view_mut(), &opts);
    assert!(
        agreed(c, chunked_empty_read.is_ok()),
        "chunked zero-first read failed: {chunked_empty_read:?}"
    );
    let chunked_empty_catalog = read_mpi_chunked_catalog(&chunked_empty_path, c, &opts);
    assert!(
        agreed(
            c,
            chunked_empty_catalog.as_ref().is_ok_and(|info| {
                info.extra_shape()
                    == [overflow_extent as u64, overflow_extent as u64, 5, 0].as_slice()
            })
        ),
        "chunked zero-first catalog failed: {chunked_empty_catalog:?}"
    );

    cleanup_owned_temp_dir(&world, &dir);
}
