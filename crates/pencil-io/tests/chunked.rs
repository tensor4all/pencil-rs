//! One MPI initialization, exercised under 1, 4 and 6 ranks.
use mpi::traits::*;
use pencil_array::{
    AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray, partition_range,
};
use pencil_io::{
    IoElement, IoError, MpiIoMode, MpiIoOptions, read_mpi_chunked, read_mpi_chunked_catalog,
    write_mpi_chunked,
};
use std::{fmt::Debug, path::Path, sync::Arc};
mod support;
use support::{
    all_ranks as agreed, cleanup_owned_temp_dir, owned_temp_dir, put_u64_word,
    root_image_status as root_read_status, root_write as replace_checked, u64_word, wire_rank_size,
};

fn observed<C: CommunicatorCollectives, T, E: Debug>(
    world: &C,
    label: &str,
    local: Result<T, E>,
) -> T {
    let ok = agreed(world, local.is_ok());
    match local {
        Ok(value) if ok => value,
        Ok(_) => panic!("{label}: another rank failed"),
        Err(error) => panic!("{label} failed: {error:?}"),
    }
}

struct WireObservation {
    rank: i32,
    size: i32,
    actual: String,
}

fn chunked_wire<C: Communicator + CommunicatorCollectives>(
    world: &C,
    path: &Path,
) -> Result<String, String> {
    let bytes = root_read_status(world, path)?;
    if bytes.len() < 16 {
        return Err("short chunked wire image".to_owned());
    }
    Ok(format!(
        "{}/{}",
        String::from_utf8_lossy(&bytes[..8]),
        u64_word(&bytes, 1)
    ))
}

fn replace(c: &impl CommunicatorCollectives, p: &Path, b: &[u8]) {
    if c.rank() == 0 {
        std::fs::write(p, b).unwrap();
    }
    c.barrier();
}
fn u(b: &[u8], i: usize) -> usize {
    u64_word(b, i) as usize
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
                                        for x in r.clone() {
                                            for y in 0..5 {
                                                value(e * 15 + x * 5 + y).encode_le(&mut expected);
                                            }
                                        }
                                    } else {
                                        for y in 0..5 {
                                            for x in r.clone() {
                                                value(e * 15 + x * 5 + y).encode_le(&mut expected);
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(&b[..8] == b"PNCHUNK4"
                                && u(&b, 1) == 4
                                && u(&b, 10) == 1
                                && b.get(u(&b, 2)..) == Some(expected.as_slice())
                                && u(&b, 3) == b.len())
                        })
                } else {
                    Ok(true)
                };
                let raw_ok = observed(c, "chunked raw oracle observation", raw_check);
                assert!(agreed(c, raw_ok), "chunked physical CM raw oracle");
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
    macro_rules! assert_agreed {
        ($cond:expr, $($msg:tt)+) => {
            assert!(agreed(c, $cond), $($msg)+);
        };
    }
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
        assert_agreed!(
            write_mpi_chunked(path, dst.view(), &opts).is_err(),
            "chunked invalid write rejected"
        );
        assert_agreed!(
            read_mpi_chunked(path, dst.view_mut(), &opts).is_err(),
            "chunked invalid read rejected"
        );
    }
    if world.size() > 1 {
        let valid = array(t.clone(), 1, 42i64, [0, 1]);
        let src = if c.rank() == 0 {
            dst.view()
        } else {
            valid.view()
        };
        assert_agreed!(
            write_mpi_chunked(&absent, src, &opts).is_err(),
            "chunked invalid-rank write rejected"
        );
        let result = if c.rank() == 0 {
            write_mpi_chunked(&absent, dst.view(), &opts)
        } else {
            read_mpi_chunked_catalog(&absent, c, &opts).map(|_| ())
        };
        assert_agreed!(
            matches!(result, Err(IoError::CollectiveDescriptorMismatch)),
            "chunked mixed entry rejected"
        );
    }
    assert_agreed!(!absent.exists(), "chunked absent path");
    let existing_bytes = observed(
        c,
        "chunked existing image observation",
        std::fs::read(&existing).map_err(|e| e.to_string()),
    );
    assert_agreed!(
        existing_bytes == b"unchanged",
        "chunked existing image bytes"
    );
    assert_agreed!(
        dst.as_slice().iter().all(|&x| x == 99),
        "chunked rank-bound destination unchanged"
    );

    // The boundary itself is legal. Add one unit extra axis to its otherwise
    // canonical file, shifting the header/end and every block offset together.
    let valid =
        PencilArray::from_elem(pencil, ExtraShape::new(vec![1; 1022]).unwrap(), 42i64).unwrap();
    let path = dir.join("rank-bound-header");
    observed(
        world,
        "chunked first successful write",
        write_mpi_chunked(&path, valid.view(), &opts),
    );
    let (rank, size) =
        wire_rank_size(world).unwrap_or_else(|e| panic!("chunked wire setup failed: {e}"));
    let actual = chunked_wire(world, &path)
        .unwrap_or_else(|e| panic!("chunked wire observation failed: {e}"));
    if actual != "PNCHUNK4/4" {
        return Some(WireObservation { rank, size, actual });
    }
    assert_agreed!(
        read_mpi_chunked_catalog(&path, c, &opts).is_ok(),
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
                    put_u64_word(&mut b, i, value as u64);
                }
                for rank in 0..c.size() as usize {
                    let i = records + rank * 8 + 7;
                    let next = (u(&b, i) + 8) as u64;
                    put_u64_word(&mut b, i, next);
                }
                std::fs::write(&path, b).map_err(|error| error.to_string())
            })
    } else {
        Ok(())
    };
    observed(c, "chunked header mutation", mutation);
    c.barrier();
    let before = observed(
        c,
        "chunked mutated image observation",
        std::fs::read(&path).map_err(|e| e.to_string()),
    );
    let mut valid_dst = valid;
    let valid_ok = read_mpi_chunked(&path, valid_dst.view_mut(), &opts).is_err()
        && valid_dst.as_slice().iter().all(|&x| x == 42);
    assert_agreed!(valid_ok, "chunked mutated valid read");
    let dst_ok = read_mpi_chunked(&path, dst.view_mut(), &opts).is_err()
        && dst.as_slice().iter().all(|&x| x == 99);
    assert_agreed!(dst_ok, "chunked mutated destination unchanged");
    assert_agreed!(
        read_mpi_chunked_catalog(&path, c, &opts).is_err(),
        "chunked mutated catalog"
    );
    let after = observed(
        c,
        "chunked mutated image observation",
        std::fs::read(&path).map_err(|e| e.to_string()),
    );
    assert_agreed!(after == before, "chunked mutated image unchanged");
    None
}
/// Every header word of a chunked file over `global`, `extra`, the communicator's grid and rank
/// map, `decomp` and `perm`, rebuilt from `partition_range` alone.
fn expected_header(
    c: &mpi::topology::CartesianCommunicator,
    global: &[usize],
    extra: &[usize],
    decomp: &[usize],
    perm: &[usize],
    code: u64,
    width: usize,
) -> Vec<u64> {
    let grid: Vec<usize> = c.get_layout().dims.iter().map(|&d| d as usize).collect();
    let (n, e, m, ranks) = (global.len(), extra.len(), grid.len(), c.size() as usize);
    let len = 8 * (12 + 2 * n + e + 2 * m + ranks * (m + 2 * n + 2));
    let mut w = vec![0, 4, len, 0, code as usize, width, n, e, m, ranks, 1, 0];
    for words in [global, extra, &grid, decomp, perm] {
        w.extend_from_slice(words);
    }
    let mut offset = len;
    for rank in 0..c.size() {
        let coords: Vec<usize> = c
            .rank_to_coordinates(rank)
            .iter()
            .map(|&x| x as usize)
            .collect();
        w.extend_from_slice(&coords);
        let mut count: usize = extra.iter().product();
        for (axis, &g) in global.iter().enumerate() {
            let range = match decomp.iter().position(|&a| a == axis) {
                Some(j) => partition_range(g, grid[j], coords[j]).unwrap(),
                None => 0..g,
            };
            w.extend_from_slice(&[range.start, range.end]);
            count *= range.len();
        }
        w.extend_from_slice(&[count, offset]);
        offset += count * width;
    }
    w[3] = offset;
    let mut words: Vec<u64> = w.into_iter().map(|x| x as u64).collect();
    words[0] = u64::from_le_bytes(*b"PNCHUNK4");
    words
}
/// Writes `pencil` with `extra`, compares every header word with `expected_header` and reads the
/// payload back.
fn header_case<const N: usize, const M: usize>(
    dir: &Path,
    name: &str,
    pencil: Arc<Pencil<N, M>>,
    extra: &[usize],
) {
    let c = pencil.topology().communicator();
    let shape = ExtraShape::new(extra.to_vec()).unwrap();
    let mut src = PencilArray::from_elem(pencil.clone(), shape.clone(), 0i64).unwrap();
    for (i, v) in src.as_mut_slice().iter_mut().enumerate() {
        *v = i64::from(c.rank()) * 1000 + i as i64;
    }
    let path = dir.join(name);
    let opts = MpiIoOptions::default();
    let written = write_mpi_chunked(&path, src.view(), &opts);
    assert!(agreed(c, written.is_ok()), "{name} write: {written:?}");
    let decomp = pencil.decomposition().map(|a| a.index());
    let perm = pencil.permutation().axes().map(|a| a.index());
    let expected = expected_header(
        c,
        pencil.global_shape(),
        extra,
        &decomp,
        &perm,
        i64::CODE,
        i64::WIDTH,
    );
    let bytes = observed(c, "chunked header words image", root_read_status(c, &path));
    assert!(bytes.len() >= 8 * expected.len(), "{name} short header");
    let actual: Vec<u64> = (0..expected.len()).map(|i| u64_word(&bytes, i)).collect();
    assert_eq!(actual, expected, "{name} header words");
    let mut dst = PencilArray::from_elem(pencil.clone(), shape, -1i64).unwrap();
    let read = read_mpi_chunked(&path, dst.view_mut(), &opts);
    assert!(agreed(c, read.is_ok()), "{name} read: {read:?}");
    assert_eq!(dst.as_slice(), src.as_slice(), "{name} readback");
}
/// Header words for undecomposed axes, a grid axis that decomposes a later spatial axis, empty
/// ranks and a zero extra extent.
fn header_words(world: &mpi::topology::SimpleCommunicator, dir: &Path) {
    let size = world.size() as usize;
    let one = MpiTopology::new(world, [size]).unwrap();
    let two = MpiTopology::new(world, [size, 1]).unwrap();
    let permuted = AxisPermutation::new([2, 0, 1]).unwrap();
    header_case(
        dir,
        "header-undecomposed",
        Pencil::new_permuted(one.clone(), [3, 5, 2], [1], permuted).unwrap(),
        &[2],
    );
    header_case(
        dir,
        "header-later-axis",
        Pencil::new(two, [7, 2, 3], [2, 0]).unwrap(),
        &[3],
    );
    header_case(
        dir,
        "header-zero-extra",
        Pencil::new(one, [4, 6], [0]).unwrap(),
        &[0, 2],
    );
}
/// Reads a pre-encoded `i32` file (code 5, width 4, the header of `expected_header` and
/// `to_le_bytes` payloads), so its words do not come from the crate's scalar table.
fn i32_fixture(world: &mpi::topology::SimpleCommunicator, dir: &Path) {
    let t = MpiTopology::new(world, [world.size() as usize]).unwrap();
    let c = t.communicator();
    let pencil = Pencil::new(t.clone(), [7], [0]).unwrap();
    let value = |e: usize, x: usize| (100 * e + x) as i32 - 50;
    let mut words = expected_header(c, &[7], &[2], &[0], &[0], 5, 4);
    let mut bytes: Vec<u8> = words.drain(..).flat_map(u64::to_le_bytes).collect();
    for rank in 0..c.size() {
        let x = c.rank_to_coordinates(rank)[0] as usize;
        let r = partition_range(7, c.size() as usize, x).unwrap();
        for e in 0..2 {
            for x in r.clone() {
                bytes.extend_from_slice(&value(e, x).to_le_bytes());
            }
        }
    }
    let path = dir.join("i32-fixture");
    replace(c, &path, &bytes);
    let opts = MpiIoOptions::default();
    let catalog = read_mpi_chunked_catalog(&path, c, &opts);
    let catalog_ok = catalog.as_ref().is_ok_and(|info| {
        info.scalar_type().code() == 5 && info.global_shape() == [7u64].as_slice()
    });
    assert!(agreed(c, catalog_ok), "i32 fixture catalog: {catalog:?}");
    let mut dst = PencilArray::from_elem(pencil, ExtraShape::new([2]).unwrap(), 0i32).unwrap();
    let read = read_mpi_chunked(&path, dst.view_mut(), &opts);
    let r = dst.pencil().local_ranges()[0].clone();
    let values_ok = read.is_ok()
        && (0..2).all(|e| {
            r.clone()
                .enumerate()
                .all(|(i, x)| dst.view().get_local(&[e], [i]).copied() == Some(value(e, x)))
        });
    assert!(agreed(c, values_ok), "i32 fixture read: {read:?}");
}
#[test]
fn chunked() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let dir = owned_temp_dir(&world, "chunked");
    i32_fixture(&world, &dir);
    if let Some(wire) = total_rank_bound(&world, &dir) {
        cleanup_owned_temp_dir(&world, &dir);
        drop(universe);
        panic!(
            "CM_CHUNKED_V4_WIRE rank={} size={} actual={} expected=PNCHUNK4/4",
            wire.rank, wire.size, wire.actual
        );
    }
    header_words(&world, &dir);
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
    let b = root_read_status(c, &p)
        .unwrap_or_else(|error| panic!("chunked corruption image observation failed: {error}"));
    let mut dst = array(t.clone(), 2, 99i64, [1, 0]);
    let mut check_corrupt = |bytes: &[u8], check_cat: bool| {
        replace(c, &p, bytes);
        assert!(read_mpi_chunked(&p, dst.view_mut(), &opts).is_err());
        assert!(dst.as_slice().iter().all(|&x| x == 99));
        if check_cat {
            assert!(read_mpi_chunked_catalog(&p, c, &opts).is_err());
        }
    };
    for i in 0..u(&b, 2) / 8 {
        for value in [u64::MAX, 0] {
            if value != u64_word(&b, i) {
                let mut bad = b.clone();
                put_u64_word(&mut bad, i, value);
                check_corrupt(&bad, true);
            }
        }
    }
    let first_offset = 12 + 2 * 2 + 1 + 2 * 2 + 2 + 2 * 2 + 1;
    for off in [8, u(&b, 2) - 1, u(&b, 2) + 1, b.len() + 1] {
        let mut bad = b.clone();
        put_u64_word(&mut bad, first_offset, off as u64);
        check_corrupt(&bad, false);
    }
    for cut in [0, 7, 95, u(&b, 2) - 1, b.len() - 1] {
        check_corrupt(&b[..cut], false);
    }
    let mut trailing = b.clone();
    trailing.push(0);
    check_corrupt(&trailing, false);

    for (label, offset, patch, check_err) in [
        (
            "retired code",
            32usize,
            8u64.to_le_bytes(),
            (|e: &IoError| matches!(e, IoError::UnsupportedScalar { code: 8 }))
                as fn(&IoError) -> bool,
        ),
        ("old version", 8, 3u64.to_le_bytes(), |e| {
            matches!(e, IoError::InvalidFile { .. })
        }),
        ("old magic", 0, *b"PNCHUNK3", |e| {
            matches!(e, IoError::InvalidFile { .. })
        }),
    ] {
        let mut patched = b.clone();
        patched[offset..offset + 8].copy_from_slice(&patch);
        replace_checked(c, &p, &patched);
        let read = read_mpi_chunked(&p, dst.view_mut(), &opts);
        let read_ok =
            read.as_ref().err().is_some_and(check_err) && dst.as_slice().iter().all(|&x| x == 99);
        assert!(agreed(c, read_ok), "{label} chunked read: {read:?}");
        let catalog = read_mpi_chunked_catalog(&p, c, &opts);
        assert!(
            agreed(c, catalog.as_ref().err().is_some_and(check_err)),
            "{label} chunked catalog: {catalog:?}"
        );
    }
    replace_checked(c, &p, &b);
    let assert_unchanged_err = |arr: &mut PencilArray<_, 2, 2>, expected: _| {
        assert!(read_mpi_chunked(&p, arr.view_mut(), &opts).is_err());
        assert!(arr.as_slice().iter().all(|&x| x == expected));
    };
    let mut wrong_f64 = array(t.clone(), 2, 99f64, [1, 0]);
    assert_unchanged_err(&mut wrong_f64, 99.0);
    let mut wrong_perm = array(t.clone(), 2, 99i64, [0, 1]);
    assert!(read_mpi_chunked(&p, wrong_perm.view_mut(), &opts).is_err());
    assert!(wrong_perm.as_slice().iter().all(|&x| x == 99));
    if world.size() > 1 {
        let other = MpiTopology::new(&world, [1, world.size() as usize]).unwrap();
        let same =
            Pencil::new_permuted(other, [3, 5], [1, 0], AxisPermutation::new([1, 0]).unwrap())
                .unwrap();
        assert_eq!(same.local_ranges(), src.pencil().local_ranges());
        let mut wrong = PencilArray::from_elem(same, ExtraShape::new([2]).unwrap(), 99i64).unwrap();
        assert!(
            read_mpi_chunked(&p, wrong.view_mut(), &opts).is_err()
                && wrong.as_slice().iter().all(|&x| x == 99)
        );
        let one_axis = MpiTopology::new(&world, [world.size() as usize]).unwrap();
        assert!(read_mpi_chunked_catalog(&p, one_axis.communicator(), &opts).is_err());
        let solo = world
            .split_by_color(mpi::topology::Color::with_value(world.rank()))
            .unwrap();
        let solo_topology = MpiTopology::new(&solo, [1, 1]).unwrap();
        assert!(read_mpi_chunked_catalog(&p, solo_topology.communicator(), &opts).is_err());
        for divergent in [
            if c.rank() == 0 {
                opts.clone()
            } else {
                MpiIoOptions::default().mode(MpiIoMode::Independent)
            },
            if c.rank() == 0 {
                opts.clone()
            } else {
                MpiIoOptions::default().hint("cb_buffer_size", "1048576")
            },
        ] {
            assert!(read_mpi_chunked(&p, dst.view_mut(), &divergent).is_err());
        }
        assert!(
            if c.rank() == 0 {
                pencil_io::read_mpi(&p, dst.view_mut())
            } else {
                read_mpi_chunked(&p, dst.view_mut(), &opts)
            }
            .is_err()
        );
        assert!(
            if c.rank() == 0 {
                read_mpi_chunked_catalog(&p, c, &opts).map(|_| ())
            } else {
                read_mpi_chunked(&p, dst.view_mut(), &opts)
            }
            .is_err()
        );
        let mut a1 = PencilArray::from_elem(
            Pencil::new(t.clone(), [3, 5, 1], [0, 1]).unwrap(),
            ExtraShape::new([2]).unwrap(),
            99i64,
        )
        .unwrap();
        assert!(
            if world.rank() == 0 {
                read_mpi_chunked(&p, a1.view_mut(), &opts)
            } else {
                read_mpi_chunked(&p, dst.view_mut(), &opts)
            }
            .is_err()
        );
    }
    assert!(pencil_io::read_mpi(&p, dst.view_mut()).is_err());
    let invalid_path = dir.join("must-not-exist");
    assert!(
        write_mpi_chunked(
            &invalid_path,
            src.view(),
            &MpiIoOptions::default().hint("bad\0key", "value")
        )
        .is_err()
    );
    assert!(!invalid_path.exists());
    assert!(src.as_slice().iter().all(|&x| x == 42) && dst.as_slice().iter().all(|&x| x == 99));
    read_mpi_chunked(&p, dst.view_mut(), &opts).unwrap();
    assert_eq!(dst.as_slice(), src.as_slice());

    let overflow_extent = i32::MAX as usize;
    let empty_extra = ExtraShape::new([overflow_extent, overflow_extent, 5, 0]).unwrap();
    let empty_src =
        PencilArray::from_elem(src.pencil().clone(), empty_extra.clone(), 42i64).unwrap();
    let mut empty_dst = PencilArray::from_elem(dst.pencil().clone(), empty_extra, 99i64).unwrap();
    let chunked_empty_path = dir.join("chunked-empty-overflow-extra");
    assert!(agreed(
        c,
        pencil_io::write_mpi(dir.join("mpi-empty-overflow-extra"), empty_src.view()).is_ok()
    ));
    assert!(
        agreed(
            c,
            write_mpi_chunked(&chunked_empty_path, empty_src.view(), &opts).is_ok()
        ),
        "chunked zero-first write failed"
    );
    assert!(
        agreed(
            c,
            read_mpi_chunked(&chunked_empty_path, empty_dst.view_mut(), &opts).is_ok()
        ),
        "chunked zero-first read failed"
    );
    let cat_ok = read_mpi_chunked_catalog(&chunked_empty_path, c, &opts).is_ok_and(|info| {
        info.extra_shape() == [overflow_extent as u64, overflow_extent as u64, 5, 0]
    });
    assert!(agreed(c, cat_ok), "chunked zero-first catalog failed");

    cleanup_owned_temp_dir(&world, &dir);
}
