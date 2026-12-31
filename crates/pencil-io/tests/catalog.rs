use std::path::{Path, PathBuf};

use mpi::collective::CommunicatorCollectives;
use mpi::traits::Communicator;
use num_complex::{Complex32, Complex64};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    CatalogError, IoError, NamedIoError, append_mpi_named, read_mpi, read_mpi_catalog,
    read_mpi_named, read_mpi_named_catalog, write_mpi, write_mpi_named,
};
use pencil_io::{MpiFileSession, MpiIoOptions, MpiSessionError, ScalarType, write_mpi_collection};

#[cfg(feature = "parallel-hdf5")]
#[path = "support/hdf5_fixtures.rs"]
mod hdf5_fixtures;
mod support;
use support::{all_ranks, cleanup_owned_temp_dir, owned_temp_dir, root_status};
include!("support/wire_fixture.rs");

fn barrier_file<C: CommunicatorCollectives>(c: &C, path: &Path, bytes: &[u8]) {
    if c.rank() == 0 {
        std::fs::write(path, bytes).unwrap();
    }
    c.barrier();
}

fn array_f32<C: Communicator>(
    c: &C,
    shape: [usize; 2],
    extra: [usize; 1],
) -> PencilArray<f32, 2, 2> {
    let p = Pencil::<2, 2>::new(
        MpiTopology::new(c, [c.size() as usize, 1]).unwrap(),
        shape,
        [0, 1],
    )
    .unwrap();
    PencilArray::from_elem(p, ExtraShape::new(extra).unwrap(), 1.25).unwrap()
}
fn array_f64<C: Communicator>(c: &C, shape: [usize; 2]) -> PencilArray<f64, 2, 2> {
    let p = Pencil::<2, 2>::new(
        MpiTopology::new(c, [c.size() as usize, 1]).unwrap(),
        shape,
        [0, 1],
    )
    .unwrap();
    PencilArray::from_elem(p, ExtraShape::scalar(), 2.5).unwrap()
}
fn u64_at(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}

include!("support/commit.rs");

// Keep these fixtures independent of the array writers: catalog decoding must
// be tested against the on-disk codes, not only against Rust type dispatch.
fn v1_fixture(
    global: &[u64],
    extra: &[u64],
    grid: &[u64],
    perm: &[u64],
    code: u64,
    width: usize,
    payload: usize,
) -> Vec<u8> {
    let header_len = 96 + (global.len() + extra.len() + grid.len() + perm.len()) * 8;
    let mut h = vec![0u8; 96];
    h[..8].copy_from_slice(b"PENCILIO");
    for (p, x) in [
        (8, 4),
        (16, header_len as u64),
        (24, COMMIT),
        (32, global.len() as u64),
        (40, code),
        (48, width as u64),
        (56, extra.len() as u64),
        (64, header_len as u64),
        (72, payload as u64),
        (80, grid.len() as u64),
        (88, 0),
    ] {
        h[p..p + 8].copy_from_slice(&x.to_le_bytes());
    }
    for x in global.iter().chain(extra).chain(grid).chain(perm) {
        h.extend_from_slice(&x.to_le_bytes());
    }
    h.resize(h.len() + payload, 0);
    h
}

fn native_fixture(code: u64, width: usize) -> Vec<u8> {
    native_fixture_grid(&[1], code, width)
}

fn native_fixture_arrays(
    global: &[u64],
    extra: &[u64],
    grid: &[u64],
    perm: &[u64],
    code: u64,
    width: usize,
) -> Vec<u8> {
    // The fixed header and an empty payload extent stay structurally valid so
    // a test can isolate the array-validation precedence.
    v1_fixture(global, extra, grid, perm, code, width, 0)
}

fn native_fixture_grid(grid: &[u64], code: u64, width: usize) -> Vec<u8> {
    let global = [4u64, 5];
    let extra = [3u64, 2];
    let payload = global.iter().chain(extra.iter()).product::<u64>() as usize * width;
    v1_fixture(&global, &extra, grid, &[0, 1], code, width, payload)
}

fn native_rank_fixture(n: usize, er: usize) -> Vec<u8> {
    let global = vec![1u64; n];
    let extra = vec![1u64; er];
    let perm: Vec<u64> = (0..n as u64).collect();
    v1_fixture(&global, &extra, &[1], &perm, ScalarType::F32.code(), 4, 4)
}

/// One committed named v4 record with global `[4, 5]` and extra `[3, 2]`.
fn named_record(name: &[u8], code: u64, width: usize) -> Vec<u8> {
    build_named_record(name, &[4, 5], &[3, 2], code, width, COMMIT)
}

fn named_fixture(code: u64, width: usize) -> Vec<u8> {
    named_container(&[named_record(b"scalar", code, width)])
}

const NAMED_KEY_BYTES: usize = 1_018;

fn raw_named_key(index: usize) -> String {
    let key = format!("{}{index:06}", "p".repeat(NAMED_KEY_BYTES));
    assert_eq!(key.len(), 1_024);
    key
}

fn raw_named_records(count: usize) -> Vec<u8> {
    let mut out = raw_container_header().to_vec();
    out.reserve(count * 1_136);
    for index in 0..count {
        out.extend_from_slice(&build_named_record(
            raw_named_key(index).as_bytes(),
            &[1],
            &[],
            ScalarType::F64.code(),
            8,
            COMMIT,
        ));
    }
    out
}

#[test]
fn catalog_integration() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let topo = MpiTopology::<2>::new(&world, [world.size() as usize, 1]).unwrap();
    let comm = topo.communicator(); // one explicit Cartesian communicator for every catalog call
    let dir = owned_temp_dir(&world, "pencil-io-catalog");
    let p: PathBuf = dir.join("old.pio");

    // v1, f32, and the extra extent are reported verbatim (not flattened).
    let a = array_f32(&world, [4, 5], [3]);
    write_mpi(&p, a.view()).unwrap();
    let v = read_mpi_catalog(&p, comm).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].scalar_type(), ScalarType::F32);
    assert_eq!(v[0].global_shape(), &[4, 5]);
    assert_eq!(v[0].extra_shape(), &[3]);
    assert_eq!(v[0].provenance().len(), 32);

    // Catalog paths use the descriptor bound, not the larger metadata/header bound.
    let long_catalog_path = dir.join(format!("{}.pio", "p".repeat(65_536)));
    assert!(long_catalog_path.to_string_lossy().len() > 64 * 1024);
    assert!(matches!(
        read_mpi_catalog(&long_catalog_path, comm),
        Err(CatalogError::Io(IoError::InvalidPath))
    ));
    assert!(matches!(
        read_mpi_named_catalog(&long_catalog_path, comm),
        Err(CatalogError::Io(IoError::InvalidPath))
    ));
    #[cfg(feature = "parallel-hdf5")]
    assert!(matches!(
        pencil_io::read_hdf5_catalog(&long_catalog_path, comm),
        Err(CatalogError::Io(IoError::InvalidPath))
    ));

    // Combined spatial and extra rank is capped consistently by Header and catalog,
    // independently of the 1 MiB header-byte ceiling.
    let mut rank_target = array_f32(&world, [1, 1], [1]);
    for (n, er, accepted) in [
        (1, 1_022, true),
        (1, 1_023, true),
        (1, 1_024, false),
        (1_000, 1_000, false),
    ] {
        let path = dir.join(format!("rank-{n}-{er}.pio"));
        let fixture = native_rank_fixture(n, er);
        assert!(fixture.len() < 1024 * 1024);
        barrier_file(comm, &path, &fixture);
        let result = read_mpi_catalog(&path, comm);
        assert_eq!(result.is_ok(), accepted, "n={n}, extra={er}");
        if accepted {
            let info = result.unwrap();
            assert_eq!(info[0].global_shape().len(), n);
            assert_eq!(info[0].extra_shape().len(), er);
            assert!(matches!(
                read_mpi(&path, rank_target.view_mut()),
                Err(IoError::MetadataMismatch {
                    field: "type or rank"
                })
            ));
        } else {
            assert!(matches!(
                result,
                Err(CatalogError::Malformed("header bounds"))
            ));
            assert!(matches!(
                read_mpi(&path, rank_target.view_mut()),
                Err(IoError::InvalidFile {
                    reason: "rank bound"
                })
            ));
        }
    }

    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let native = dir.join(OsString::from_vec(b"native-\xff.pio".to_vec()));
        write_mpi(&native, a.view()).unwrap();
        assert_eq!(read_mpi_catalog(&native, comm).unwrap(), v);

        let named = dir.join(OsString::from_vec(b"named-\xff.pio".to_vec()));
        write_mpi_named(&named, "日本", a.view()).unwrap();
        let got = read_mpi_named_catalog(&named, comm).unwrap();
        assert_eq!(got[0].name(), Some("日本"));
        assert_eq!(got[0].global_shape(), &[4, 5]);
        assert_eq!(got[0].extra_shape(), &[3]);
        assert_eq!(got[0].scalar_type(), ScalarType::F32);

        #[cfg(feature = "parallel-hdf5")]
        for named in [false, true] {
            let file = dir.join(OsString::from_vec(if named {
                b"named-\xff.h5".to_vec()
            } else {
                b"native-\xff.h5".to_vec()
            }));
            if named {
                pencil_io::write_hdf5_named(&file, "日本", a.view()).unwrap();
            } else {
                pencil_io::write_hdf5(&file, a.view()).unwrap();
            }
            let got = pencil_io::read_hdf5_catalog(&file, comm).unwrap();
            assert_eq!(got[0].name(), named.then_some("日本"));
            assert_eq!(got[0].global_shape(), &[4, 5]);
            assert_eq!(got[0].extra_shape(), &[3]);
            assert_eq!(got[0].scalar_type(), ScalarType::F32);
        }

        // Equal-length native paths must agree byte-for-byte, not lossily.
        if world.size() > 1 {
            let different = dir.join(OsString::from_vec(b"native-\xfe.pio".to_vec()));
            let local = if world.rank() == 0 {
                &native
            } else {
                &different
            };
            assert!(read_mpi_catalog(local, comm).is_err());
            assert!(read_mpi_named_catalog(local, comm).is_err());
            #[cfg(feature = "parallel-hdf5")]
            assert!(pencil_io::read_hdf5_catalog(local, comm).is_err());
        }
    }

    // Exercise every stable scalar code and width with bytes written directly.
    for (st, code, width) in [
        (ScalarType::I32, 5, 4),
        (ScalarType::I64, 7, 8),
        (ScalarType::F32, 9, 4),
        (ScalarType::F64, 10, 8),
        (ScalarType::ComplexF32, 11, 8),
        (ScalarType::ComplexF64, 12, 16),
    ] {
        assert_eq!((st.code(), st.width()), (code, width));
        let vp = dir.join(format!("scalar-{code}.pio"));
        barrier_file(comm, &vp, &native_fixture(code, width));
        let np = dir.join(format!("scalar-{code}.named"));
        barrier_file(comm, &np, &named_fixture(code, width));
        for info in [
            &read_mpi_catalog(&vp, comm).unwrap()[0],
            &read_mpi_named_catalog(&np, comm).unwrap()[0],
        ] {
            assert_eq!(
                (
                    info.scalar_type(),
                    info.scalar_type().code(),
                    info.scalar_type().width(),
                    info.global_shape(),
                    info.extra_shape()
                ),
                (st, code, width, &[4, 5][..], &[3, 2][..]),
            );
        }
    }
    for (label, code, width) in [("code", 99, 4), ("width", 9, 8)] {
        let vp = dir.join(format!("bad-scalar-{label}.pio"));
        barrier_file(comm, &vp, &native_fixture(code, width));
        assert!(read_mpi_catalog(&vp, comm).is_err());
        let np = dir.join(format!("bad-scalar-{label}.named"));
        barrier_file(comm, &np, &named_fixture(code, width));
        assert!(read_mpi_named_catalog(&np, comm).is_err());
    }

    let mut destination = array_f64(comm, [4, 5]);
    for (code, width) in [(1u64, 1usize), (2, 1), (3, 2), (4, 2), (6, 4), (8, 8)] {
        let vp = dir.join(format!("retired-{code}.pio"));
        barrier_file(comm, &vp, &native_fixture(code, width));
        assert!(matches!(
            read_mpi_catalog(&vp, comm),
            Err(CatalogError::Io(IoError::UnsupportedScalar { code: found })) if found == code
        ));
        let before = destination.as_slice().to_vec();
        assert!(matches!(
            read_mpi(&vp, destination.view_mut()),
            Err(IoError::UnsupportedScalar { code: found }) if found == code
        ));
        assert_eq!(destination.as_slice(), before.as_slice());
        let np = dir.join(format!("retired-{code}.named"));
        barrier_file(comm, &np, &named_fixture(code, width));
        assert!(matches!(
            read_mpi_named_catalog(&np, comm),
            Err(CatalogError::Io(IoError::UnsupportedScalar { code: found })) if found == code
        ));
    }

    // A retired record in the middle of an append container must not read as a
    // missing name or a broken tail. The scan refuses the whole container, so
    // even the earlier record reports the retired code.
    let mixed = named_container(&[
        named_record(b"first", ScalarType::F64.code(), ScalarType::F64.width()),
        named_record(b"retired", 2, 1),
        named_record(b"last", ScalarType::F64.code(), ScalarType::F64.width()),
    ]);
    let mixed_path = dir.join("mixed-retired.named");
    barrier_file(comm, &mixed_path, &mixed);
    for name in ["first", "retired", "last"] {
        let before = destination.as_slice().to_vec();
        let read = read_mpi_named(&mixed_path, name, destination.view_mut());
        assert!(
            matches!(
                &read,
                Err(NamedIoError::Io(IoError::UnsupportedScalar { code: 2 }))
            ),
            "mixed named read of {name}: {read:?}"
        );
        assert_eq!(destination.as_slice(), before.as_slice());
    }
    let named_catalog = read_mpi_named_catalog(&mixed_path, comm);
    assert!(
        matches!(
            &named_catalog,
            Err(CatalogError::Io(IoError::UnsupportedScalar { code: 2 }))
        ),
        "mixed named catalog: {named_catalog:?}"
    );
    {
        // The session validates the committed prefix when it opens, so the
        // retired code is reported there rather than as a missing name.
        let options = MpiIoOptions::default();
        let session = MpiFileSession::open_read(comm, &mixed_path, &options);
        assert!(
            matches!(
                &session,
                Err(MpiSessionError::Named(NamedIoError::Io(
                    IoError::UnsupportedScalar { code: 2 }
                )))
            ),
            "mixed named session open: {:?}",
            session.as_ref().err()
        );
    }

    // An uncommitted retired record is a damaged tail, not a stored scalar: the
    // committed prefix stays readable and only the strict catalog rejects it.
    let mut uncommitted = named_record(b"retired", 2, 1);
    let marker = uncommitted.len() - 8;
    uncommitted[marker..].fill(0);
    let damaged = named_container(&[
        named_record(b"first", ScalarType::F64.code(), ScalarType::F64.width()),
        uncommitted,
    ]);
    let damaged_path = dir.join("damaged-retired.named");
    barrier_file(comm, &damaged_path, &damaged);
    let pencil = Pencil::<2, 2>::new(
        MpiTopology::new(comm, [comm.size() as usize, 1]).unwrap(),
        [4, 5],
        [0, 1],
    )
    .unwrap();
    let mut batched =
        PencilArray::from_elem(pencil, ExtraShape::new([3, 2]).unwrap(), 2.5).unwrap();
    let read = read_mpi_named(&damaged_path, "first", batched.view_mut());
    assert!(
        read.is_ok(),
        "prefix read before a damaged retired tail: {read:?}"
    );
    assert!(batched.as_slice().iter().all(|&x| x == 0.0));
    let session = MpiFileSession::open_read(comm, &damaged_path, &MpiIoOptions::default());
    match session {
        Ok(mut session) => session.close().unwrap(),
        Err(error) => panic!("session open before a damaged retired tail: {error:?}"),
    }
    let strict = read_mpi_named_catalog(&damaged_path, comm);
    assert!(
        matches!(&strict, Err(CatalogError::InvalidTail)),
        "strict catalog of a damaged retired tail: {strict:?}"
    );

    // A writer grid may not have more axes than the spatial rank.
    let bad_grid = dir.join("bad-grid.pio");
    barrier_file(comm, &bad_grid, &native_fixture_grid(&[1, 1, 1], 9, 4));
    assert!(read_mpi_catalog(&bad_grid, comm).is_err());

    // Collections keep the collection extra shape; the member count is not inferred.
    let collection_topo = MpiTopology::new(&world, [world.size() as usize, 1]).unwrap();
    let collection_pencil = Pencil::<2, 2>::new(collection_topo.clone(), [4, 5], [0, 1]).unwrap();
    let members: Vec<_> = (0..2)
        .map(|i| {
            PencilArray::from_elem(collection_pencil.clone(), ExtraShape::new([3]).unwrap(), i)
                .unwrap()
        })
        .collect();
    let collection = dir.join("collection.pio");
    let views: Vec<_> = members.iter().map(|x| x.view()).collect();
    write_mpi_collection(
        &collection,
        collection_pencil.topology().communicator(),
        &views,
    )
    .unwrap();
    let cv = read_mpi_catalog(&collection, collection_pencil.topology().communicator()).unwrap();
    assert_eq!(cv.len(), 1);
    assert_eq!(cv[0].scalar_type(), ScalarType::I32);
    assert_eq!(cv[0].global_shape(), &[4, 5]);
    assert_eq!(cv[0].extra_shape(), &[3, 2]);

    // Complex scalar widths and codes are catalogued without flattening.
    let cp = Pencil::<2, 2>::new(
        MpiTopology::new(&world, [world.size() as usize, 1]).unwrap(),
        [2, 2],
        [0, 1],
    )
    .unwrap();
    let c32 =
        PencilArray::from_elem(cp.clone(), ExtraShape::scalar(), Complex32::new(1.0, 2.0)).unwrap();
    let c64 =
        PencilArray::from_elem(cp.clone(), ExtraShape::scalar(), Complex64::new(3.0, 4.0)).unwrap();
    let c32_path = dir.join("complex32.pio");
    let c64_path = dir.join("complex64.pio");
    write_mpi(&c32_path, c32.view()).unwrap();
    write_mpi(&c64_path, c64.view()).unwrap();
    assert_eq!(
        read_mpi_catalog(&c32_path, cp.topology().communicator()).unwrap()[0].scalar_type(),
        ScalarType::ComplexF32
    );
    assert_eq!(
        read_mpi_catalog(&c64_path, cp.topology().communicator()).unwrap()[0].scalar_type(),
        ScalarType::ComplexF64
    );
    assert_eq!(
        read_mpi_catalog(&c32_path, cp.topology().communicator()).unwrap()[0].extra_shape(),
        &[]
    );

    // Named keys are UTF-8 and may contain slashes; multiple scalar types work.
    let named = dir.join("named.pio");
    write_mpi_named(&named, "日本/速度", a.view()).unwrap();
    let b = array_f64(&world, [2, 3]);
    append_mpi_named(&named, "pressure/f64", b.view()).unwrap();
    let nv = read_mpi_named_catalog(&named, comm).unwrap();
    assert_eq!(
        nv.iter().map(|x| x.name()).collect::<Vec<_>>(),
        vec![Some("日本/速度"), Some("pressure/f64")]
    );
    assert_eq!(nv[0].scalar_type(), ScalarType::F32);
    assert_eq!(nv[1].scalar_type(), ScalarType::F64);

    let long_name = format!("{}/{}é", "a".repeat(510), "b".repeat(511));
    assert_eq!(long_name.len(), 1024);
    let long_path = dir.join("long-name.pio");
    write_mpi_named(&long_path, &long_name, a.view()).unwrap();
    assert_eq!(
        read_mpi_named_catalog(&long_path, comm).unwrap()[0].name(),
        Some(long_name.as_str())
    );

    // A v4 image with only the container magic or only the version regressed to
    // an older value is a typed header rejection, never a payload error.
    for (v, is_magic) in [
        (1u64, true),
        (2, true),
        (3, true),
        (1, false),
        (2, false),
        (3, false),
    ] {
        let (file, offset, patch) = if is_magic {
            (
                format!("named-old-magic-{v}.pio"),
                0usize,
                format!("PIONAM0{v}").into_bytes(),
            )
        } else {
            (
                format!("named-old-version-{v}.pio"),
                8,
                v.to_le_bytes().to_vec(),
            )
        };
        let path = dir.join(file);
        root_status(comm, || {
            let mut bytes = std::fs::read(&named).map_err(|error| error.to_string())?;
            bytes
                .get_mut(offset..offset + 8)
                .ok_or_else(|| "short named image".to_owned())?
                .copy_from_slice(&patch);
            std::fs::write(&path, &bytes).map_err(|error| error.to_string())
        });
        comm.barrier();
        let got = read_mpi_named_catalog(&path, comm);
        assert!(
            all_ranks(
                comm,
                matches!(
                    &got,
                    Err(CatalogError::Io(IoError::InvalidFile {
                        reason: "named container header"
                    }))
                )
            ),
            "old header {v}/{is_magic}: {got:?}"
        );
    }

    // A committed v1 prefix followed by garbage is rejected by the strict catalog.
    let base_v1 = std::fs::read(&p).unwrap();
    let write_patched = |file: &str, edit: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = base_v1.clone();
        edit(&mut bytes);
        let path = dir.join(file);
        barrier_file(comm, &path, &bytes);
        read_mpi_catalog(&path, comm)
    };
    assert!(
        write_patched("bad-tail.pio", &|b| b
            .extend_from_slice(b"uncommitted tail"))
        .is_err()
    );

    // Every v1 fixed-header offset is validated, including reserved bytes.
    for (offset, value, label) in [
        (32, 0u64, "rank"),
        (40, 999, "type"),
        (64, 0, "payload"),
        (88, 1, "reserved"),
    ] {
        let res = write_patched(&format!("bad-{label}.pio"), &|b| {
            b[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        });
        assert!(res.is_err(), "accepted bad {label}");
        if label == "reserved" {
            assert!(matches!(res, Err(CatalogError::Malformed("tail"))));
        }
    }

    const V1_PREFIX_BYTES: usize = 96;
    for (file, expected, patch) in [
        (
            "bad-payload-bytes.pio",
            "tail",
            (&|b: &mut Vec<u8>| {
                let v = u64_at(b, 72) + 8;
                b[72..80].copy_from_slice(&v.to_le_bytes());
            }) as &dyn Fn(&mut Vec<u8>),
        ),
        ("bad-payload-offset.pio", "tail", &|b| {
            let v = u64_at(b, 64) + 8;
            b[64..72].copy_from_slice(&v.to_le_bytes());
        }),
        ("bad-type-and-offset.pio", "type", &|b| {
            b[40..48].copy_from_slice(&999u64.to_le_bytes());
            let v = u64_at(b, 64) + 8;
            b[64..72].copy_from_slice(&v.to_le_bytes());
        }),
        // A declared length beyond the exact one, with a matching offset and file size.
        ("long-header.pio", "header bounds", &|b| {
            let v = u64_at(b, 16) + 8;
            b[16..24].copy_from_slice(&v.to_le_bytes());
            b[64..72].copy_from_slice(&v.to_le_bytes());
            b.extend_from_slice(&[0; 8]);
        }),
        ("truncated-header-bad-type.pio", "header bounds", &|b| {
            b.truncate(V1_PREFIX_BYTES);
            b[40..48].copy_from_slice(&999u64.to_le_bytes());
            assert!(u64_at(b, 16) > V1_PREFIX_BYTES as u64);
        }),
    ] {
        let res = write_patched(file, patch);
        assert!(
            matches!(&res, Err(CatalogError::Malformed(r)) if *r == expected),
            "{file}: {res:?}"
        );
    }

    // #163: compound invalid headers keep origin/dev's `read_mpi_catalog`
    // check order. The magic/version/commit identity check runs before the
    // declared header bound, so an invalid identity dominates a truncated or
    // oversized header length. The zero writer-grid check runs before the type
    // descriptor and the payload offset. Collect every case so one run shows
    // the whole precedence contract.
    let mut precedence_failures = Vec::new();
    let mut check_precedence = |file: &str, label: &str, bytes: &[u8], expected: &'static str| {
        let path = dir.join(file);
        barrier_file(comm, &path, bytes);
        let result = read_mpi_catalog(&path, comm);
        if !matches!(&result, Err(CatalogError::Malformed(reason)) if *reason == expected) {
            precedence_failures.push(format!(
                "{label}: expected Malformed({expected:?}), got {result:?}"
            ));
        }
    };
    let mut truncated_bad_identity = native_fixture_grid(&[1], 9, 4);
    truncated_bad_identity.truncate(V1_PREFIX_BYTES);
    truncated_bad_identity[..8].copy_from_slice(b"BROKEN!!");
    assert!(u64_at(&truncated_bad_identity, 16) > V1_PREFIX_BYTES as u64);
    check_precedence(
        "truncated-header-bad-identity.pio",
        "an invalid identity must dominate a truncated header",
        &truncated_bad_identity,
        "header",
    );

    let mut oversized_bad_identity = native_fixture_grid(&[1], 9, 4);
    oversized_bad_identity[8..16].copy_from_slice(&3u64.to_le_bytes());
    oversized_bad_identity[16..24].copy_from_slice(&((1024 * 1024 + 1) as u64).to_le_bytes());
    assert!(u64_at(&oversized_bad_identity, 16) > oversized_bad_identity.len() as u64);
    check_precedence(
        "oversized-header-bad-identity.pio",
        "an invalid identity must dominate an oversized header",
        &oversized_bad_identity,
        "header",
    );

    let zero_grid_bad_type = native_fixture_grid(&[], 999, 4);
    assert_eq!(
        u64_at(&zero_grid_bad_type, 80),
        0,
        "the fixture must have no writer grid axes"
    );
    check_precedence(
        "zero-grid-bad-type.pio",
        "grid_rank=0 must dominate an invalid type",
        &zero_grid_bad_type,
        "header bounds",
    );

    let mut zero_grid_bad_offset = native_fixture_grid(&[], 9, 4);
    let header_len = u64_at(&zero_grid_bad_offset, 16);
    zero_grid_bad_offset[64..72].copy_from_slice(&(header_len + 8).to_le_bytes());
    check_precedence(
        "zero-grid-bad-offset.pio",
        "grid_rank=0 must dominate an invalid payload offset",
        &zero_grid_bad_offset,
        "header bounds",
    );
    // #163: the shared array validation must keep origin/dev's catalog order
    // as well: writer-grid overflow, then payload-element overflow, then the
    // combined shape/grid/permutation rejection. A generic array defect must
    // not run before a payload-element overflow, and a global-shape overflow
    // must not outrank a writer-grid overflow.
    // The catalog folds global extents before extra extents. A zero extra
    // extent must not turn an overflowing global product into an empty payload
    // match, and the fixture declares no payload (field at offset 72 is zero).
    let zero_extra_global_overflow =
        native_fixture_arrays(&[u64::MAX, 2], &[0], &[1], &[0, 0], 9, 4);
    assert_eq!(
        u64_at(&zero_extra_global_overflow, 72),
        0,
        "the boundary fixture must declare an empty payload"
    );
    let array_cases: [(&str, Vec<u8>, &str); 8] = [
        (
            "writer-grid overflow before an extra-shape overflow",
            native_fixture_arrays(&[4, 5], &[u64::MAX, 2], &[u64::MAX, 2], &[0, 1], 9, 4),
            "grid",
        ),
        (
            "writer-grid overflow before a global-shape overflow",
            native_fixture_arrays(&[u64::MAX, 2], &[3, 2], &[u64::MAX, 2], &[0, 1], 9, 4),
            "grid",
        ),
        (
            "extra-shape overflow before an invalid permutation",
            native_fixture_arrays(&[4, 5], &[u64::MAX, 2], &[1], &[0, 0], 9, 4),
            "shape",
        ),
        (
            "extra-shape overflow before an invalid writer grid",
            native_fixture_arrays(&[4, 5], &[u64::MAX, 2], &[0], &[0, 1], 9, 4),
            "shape",
        ),
        (
            "extra-shape overflow before both a zero grid extent and a bad permutation",
            native_fixture_arrays(&[4, 5], &[u64::MAX, 2], &[0], &[0, 0], 9, 4),
            "shape",
        ),
        (
            "global-shape overflow before an invalid permutation",
            native_fixture_arrays(&[u64::MAX, 2], &[3, 2], &[1], &[0, 0], 9, 4),
            "shape",
        ),
        (
            "zero extra extent after a global-shape overflow",
            zero_extra_global_overflow,
            "shape",
        ),
        (
            "combined shape, grid and permutation defects",
            native_fixture_arrays(&[4, 5], &[3, 2], &[0], &[0, 0], 9, 4),
            "shape/grid/permutation",
        ),
    ];
    for (label, bytes, expected) in array_cases {
        check_precedence(
            &format!("array-precedence-{}.pio", label.replace(' ', "-")),
            label,
            &bytes,
            expected,
        );
    }
    assert!(
        precedence_failures.is_empty(),
        "#163 compound invalid header precedence:\n{}",
        precedence_failures.join("\n")
    );

    // An incomplete or malformed final named record must not be silently dropped.
    for (suffix, tail) in [("incomplete", vec![0u8; 1]), ("header-tail", vec![0u8; 72])] {
        let path = dir.join(format!("named-{suffix}.pio"));
        let mut bytes = std::fs::read(&named).unwrap();
        if suffix == "header-tail" {
            bytes.extend_from_slice(&tail);
            let n = bytes.len();
            bytes[n - 72..n - 64].copy_from_slice(b"bad-head");
        } else {
            bytes.extend_from_slice(&tail);
        }
        barrier_file(comm, &path, &bytes);
        assert!(read_mpi_named_catalog(&path, comm).is_err());
    }

    // Named data recovery intentionally returns its committed prefix.
    let recover = dir.join("recover.pio");
    write_mpi_named(&recover, "ok", a.view()).unwrap();
    if world.rank() == 0 {
        std::fs::OpenOptions::new()
            .append(true)
            .open(&recover)
            .unwrap()
            .write_all(b"broken")
            .unwrap();
    }
    comm.barrier();
    let mut out = array_f32(&world, [4, 5], [3]);
    assert!(read_mpi_named_catalog(&recover, comm).is_err());
    assert!(read_mpi_named(&recover, "ok", out.view_mut()).is_ok());

    // Wrong format and raw bytes never pass a versioned catalog parser.
    let raw = dir.join("raw");
    barrier_file(comm, &raw, &[0u8; 64]);
    assert!(read_mpi_catalog(&raw, comm).is_err());
    assert!(read_mpi_named_catalog(&p, comm).is_err());

    // The operation descriptor is checked before any file header/data access.
    if world.size() > 1 {
        let mismatch = if world.rank() == 0 {
            read_mpi_catalog(&p, comm).is_err()
        } else {
            read_mpi_named_catalog(&p, comm).is_err()
        };
        assert!(mismatch);
    }

    // Metadata-only sparse file: a valid header and payload extent need not contain data bytes.
    let sparse = dir.join("sparse.pio");
    let mut h = std::fs::read(&p).unwrap();
    let payload = u64_at(&h, 72) as usize;
    h.truncate(152);
    if world.rank() == 0 {
        std::fs::write(&sparse, &h).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&sparse)
            .unwrap()
            .set_len((152 + payload) as u64)
            .unwrap();
    }
    comm.barrier();
    assert_eq!(
        read_mpi_catalog(&sparse, comm).unwrap()[0].global_shape(),
        &[4, 5]
    );

    // An empty named container is rejected by the strict path catalog but is a
    // valid empty session catalog.
    let empty_named = dir.join("named-empty.pio");
    root_status(comm, || {
        std::fs::write(&empty_named, named_container(&[])).map_err(|error| error.to_string())
    });
    comm.barrier();
    let strict_empty = read_mpi_named_catalog(&empty_named, comm);
    let strict_ok = matches!(&strict_empty, Err(CatalogError::InvalidTail));
    assert!(
        all_ranks(comm, strict_ok),
        "empty v4 strict path catalog: {strict_empty:?}"
    );
    {
        let options = MpiIoOptions::default();
        let mut session = MpiFileSession::open_read(comm, &empty_named, &options).unwrap();
        let catalog = session.catalog();
        let close = session.close();
        let catalog_ok = matches!(catalog, Ok(records) if records.is_empty()) && close.is_ok();
        assert!(
            all_ranks(comm, catalog_ok),
            "empty v4 session catalog/close"
        );
    }

    // The 65,536-record catalog limit and the unbounded path read bound. Build
    // the raw fixture once on root; every other rank passes an empty slice.
    let include_max = |count: usize| -> Vec<u8> {
        if world.rank() == 0 {
            raw_named_records(count)
        } else {
            Vec::new()
        }
    };
    let max_records = dir.join("named-max-records.pio");
    barrier_file(comm, &max_records, &include_max(65_536));
    let catalog = read_mpi_named_catalog(&max_records, comm).unwrap();
    assert_eq!(catalog.len(), 65_536);
    assert_eq!(catalog[0].name(), Some(raw_named_key(0).as_str()));
    assert_eq!(catalog[65_535].name(), Some(raw_named_key(65_535).as_str()));
    assert_eq!(catalog[0].global_shape(), &[1]);
    assert_eq!(catalog[0].scalar_type(), ScalarType::F64);
    assert!(catalog.iter().enumerate().all(|(index, info)| {
        info.name()
            .is_some_and(|name| name.ends_with(&format!("{index:06}")))
    }));

    let over_records = dir.join("named-over-records.pio");
    barrier_file(comm, &over_records, &include_max(65_537));
    assert!(read_mpi_named_catalog(&over_records, comm).is_err());
    let read_pencil = Pencil::<1, 1>::new(
        MpiTopology::new(&world, [world.size() as usize]).unwrap(),
        [1],
        [0],
    )
    .unwrap();
    let mut destination = PencilArray::from_elem(read_pencil, ExtraShape::scalar(), -1.0).unwrap();
    assert!(read_mpi_named(&over_records, raw_named_key(65_536), destination.view_mut()).is_ok());

    #[cfg(feature = "parallel-hdf5")]
    hdf_cases(&world, comm, &dir, &a);

    if world.rank() == 0 {
        println!("CATALOG_OK");
    }
    comm.barrier();
    cleanup_owned_temp_dir(&world, &dir);
}

#[cfg(feature = "parallel-hdf5")]
fn write_hdf_scalar<T: pencil_io::IoElement + Clone>(
    path: &Path,
    a: &PencilArray<f32, 2, 2>,
    value: T,
    named: bool,
) {
    let x = PencilArray::from_elem(a.pencil().clone(), ExtraShape::new([3, 2]).unwrap(), value)
        .unwrap();
    if named {
        pencil_io::write_hdf5_named(path, "data", x.view()).unwrap();
    } else {
        pencil_io::write_hdf5(path, x.view()).unwrap();
    }
}

#[cfg(feature = "parallel-hdf5")]
fn hdf_cases<C: Communicator>(
    _world: &C,
    comm: &mpi::topology::CartesianCommunicator,
    dir: &Path,
    a: &PencilArray<f32, 2, 2>,
) {
    use hdf5_fixtures::{hostile_link_target, install_hostile_link, replace_u64_attr, with_h5_rw};
    use pencil_io::{append_hdf5_named, read_hdf5_catalog, write_hdf5, write_hdf5_named};
    // An unrelated HDF5 file has no recognized catalog namespace.
    let unknown = dir.join("unknown.h5");
    root_status(comm, || {
        let f = hdf5_metno::File::create(&unknown).map_err(|e| e.to_string())?;
        f.create_group("other").map_err(|e| e.to_string())?;
        f.close().map_err(|e| e.to_string())
    });
    comm.barrier();
    assert!(read_hdf5_catalog(&unknown, comm).is_err());

    // A writer grid may not have more axes than the spatial rank.
    for named in [false, true] {
        let bad = dir.join(if named {
            "bad-grid-named.h5"
        } else {
            "bad-grid.h5"
        });
        if named {
            write_hdf5_named(&bad, "data", a.view()).unwrap();
        } else {
            write_hdf5(&bad, a.view()).unwrap();
        }
        comm.barrier();
        with_h5_rw(comm, &bad, |f| {
            let path = if named {
                "/pencil_io_named_v4/64617461"
            } else {
                "/pencil_io_v4/data"
            };
            let dataset = f.dataset(path).map_err(|e| e.to_string())?;
            replace_u64_attr(&dataset, "pencil_io_writer_grid", &[1, 1, 1])
        });
        assert!(read_hdf5_catalog(&bad, comm).is_err());
    }

    // Every link kind is rejected at both the legacy and named namespace roots
    // and leaves. A valid namespace elsewhere must not mask a bad one.
    let leaf_target = dir.join("leaf-target.h5");
    write_hdf5(&leaf_target, a.view()).unwrap();
    let named_target = dir.join("named-leaf-target.h5");
    write_hdf5_named(&named_target, "data", a.view()).unwrap();
    comm.barrier();
    for named_ns in [false, true] {
        let (ns, target_group, target_dataset, target_file) =
            hostile_link_target(named_ns, &leaf_target, &named_target);
        for kind in [
            "soft-leaf",
            "external-leaf",
            "hard-group-leaf",
            "soft-root",
            "external-root",
            "hard-dataset-root",
        ] {
            let bad = dir.join(format!(
                "malicious-{}-{kind}.h5",
                if named_ns { "named" } else { "legacy" }
            ));
            if named_ns {
                write_hdf5(&bad, a.view()).unwrap();
            } else {
                write_hdf5_named(&bad, "data", a.view()).unwrap();
            }
            with_h5_rw(comm, &bad, |f| {
                install_hostile_link(
                    f,
                    ns,
                    "data",
                    target_file,
                    target_group,
                    target_dataset,
                    kind,
                )
            });
            assert!(read_hdf5_catalog(&bad, comm).is_err());
        }
    }
    let legacy_ext = dir.join("malicious-legacy-external-legacy-leaf.h5");
    write_hdf5_named(&legacy_ext, "data", a.view()).unwrap();
    with_h5_rw(comm, &legacy_ext, |f| {
        install_hostile_link(
            f,
            "pencil_io_v4",
            "data",
            &leaf_target,
            "/pencil_io_v4",
            "/pencil_io_v4/data",
            "external-leaf",
        )
    });
    assert!(read_hdf5_catalog(&legacy_ext, comm).is_err());

    // A valid other namespace cannot hide a malicious root; valid files still recover.
    for (named_valid, bad_ns) in [(true, "pencil_io_v4"), (false, "pencil_io_named_v4")] {
        let bad = dir.join(format!(
            "malicious-with-valid-{}.h5",
            if named_valid { "named" } else { "legacy" }
        ));
        if named_valid {
            write_hdf5_named(&bad, "ok", a.view()).unwrap();
        } else {
            write_hdf5(&bad, a.view()).unwrap();
        }
        with_h5_rw(comm, &bad, |f| {
            f.link_soft("/missing", bad_ns).map_err(|e| e.to_string())
        });
        assert!(read_hdf5_catalog(&bad, comm).is_err());
    }
    // A structurally valid HDF5 container without Pencil metadata is rejected
    // during metadata inspection, before any dataset payload read.
    let missing = dir.join("missing-metadata.h5");
    root_status(comm, || {
        let f = hdf5_metno::File::create(&missing).map_err(|e| e.to_string())?;
        f.create_group("pencil_io_v4")
            .map_err(|e| e.to_string())?
            .new_dataset::<f32>()
            .shape([1])
            .create("data")
            .map_err(|e| e.to_string())?;
        f.close().map_err(|e| e.to_string())
    });
    comm.barrier();
    let missing_result = read_hdf5_catalog(&missing, comm);
    assert!(
        all_ranks(
            comm,
            matches!(
                &missing_result,
                Err(CatalogError::Io(IoError::MetadataMismatch {
                    field: "missing HDF5 attribute"
                }))
            )
        ),
        "missing metadata catalog: {missing_result:?}"
    );

    let old = dir.join("old.h5");
    write_hdf5(&old, a.view()).unwrap();
    let x = read_hdf5_catalog(&old, comm).unwrap();
    assert_eq!(
        (x[0].scalar_type(), x[0].global_shape(), x[0].extra_shape()),
        (ScalarType::F32, &[4, 5][..], &[3][..]),
    );

    fn check_hdf_scalar<T: pencil_io::IoElement>(
        comm: &mpi::topology::CartesianCommunicator,
        dir: &Path,
        a: &PencilArray<f32, 2, 2>,
        st: ScalarType,
        value: T,
    ) {
        let path = dir.join(format!("scalar-{}.h5", st.code()));
        let named_path = dir.join(format!("scalar-named-{}.h5", st.code()));
        write_hdf_scalar(&path, a, value, false);
        write_hdf_scalar(&named_path, a, value, true);
        let got = read_hdf5_catalog(&path, comm).unwrap();
        let named_got = read_hdf5_catalog(&named_path, comm).unwrap();
        assert_eq!(
            (
                got[0].scalar_type(),
                got[0].scalar_type().code(),
                got[0].scalar_type().width(),
                got[0].extra_shape()
            ),
            (st, st.code(), st.width(), &[3, 2][..]),
        );
        assert_eq!(
            (named_got[0].scalar_type(), named_got[0].name()),
            (st, Some("data"))
        );
        root_status(comm, || {
            for (file, dataset) in [
                (&path, "/pencil_io_v4/data"),
                (&named_path, "/pencil_io_named_v4/64617461"),
            ] {
                let f = hdf5_metno::File::open(file).map_err(|e| e.to_string())?;
                let d = f.dataset(dataset).map_err(|e| e.to_string())?;
                for (attr, exp) in [
                    ("pencil_io_type", st.code()),
                    ("pencil_io_width", st.width() as u64),
                ] {
                    let v = d
                        .attr(attr)
                        .and_then(|a| a.read_scalar::<u64>())
                        .map_err(|e| e.to_string())?;
                    if v != exp {
                        return Err(format!("{attr}: {v} != {exp}"));
                    }
                }
                drop(d);
                f.close().map_err(|e| e.to_string())?;
            }
            Ok(())
        });
        comm.barrier();
    }
    check_hdf_scalar(comm, dir, a, ScalarType::I32, -1i32);
    check_hdf_scalar(comm, dir, a, ScalarType::I64, -1i64);
    check_hdf_scalar(comm, dir, a, ScalarType::F32, 1.0f32);
    check_hdf_scalar(comm, dir, a, ScalarType::F64, 1.0f64);
    check_hdf_scalar(
        comm,
        dir,
        a,
        ScalarType::ComplexF32,
        Complex32::new(1.0, 2.0),
    );
    check_hdf_scalar(
        comm,
        dir,
        a,
        ScalarType::ComplexF64,
        Complex64::new(1.0, 2.0),
    );

    for (label, attr, value) in [
        ("code", "pencil_io_type", 99u64),
        ("width", "pencil_io_width", 8u64),
    ] {
        let bad = dir.join(format!("bad-{label}.h5"));
        write_hdf5(&bad, a.view()).unwrap();
        with_h5_rw(comm, &bad, |f| {
            let d = f.dataset("/pencil_io_v4/data").map_err(|e| e.to_string())?;
            replace_u64_attr(&d, attr, &[value])
        });
        assert!(read_hdf5_catalog(&bad, comm).is_err());
    }

    let named = dir.join("named.h5");
    write_hdf5_named(&named, "hdf/日本", a.view()).unwrap();
    let y = read_hdf5_catalog(&named, comm).unwrap();
    assert_eq!(
        y.iter().filter_map(|d| d.name()).collect::<Vec<_>>(),
        vec!["hdf/日本"]
    );
    // Recovery: a valid legacy and named catalog remains readable after the hostile fixtures.
    assert_eq!(
        read_hdf5_catalog(&old, comm).unwrap()[0].scalar_type(),
        ScalarType::F32
    );
    assert_eq!(read_hdf5_catalog(&named, comm).unwrap().len(), 1);

    // A valid first named dataset does not make a corrupted second one invisible.
    let corrupt = dir.join("named-corrupt.h5");
    write_hdf5_named(&corrupt, "first", a.view()).unwrap();
    append_hdf5_named(&corrupt, "second", a.view()).unwrap();
    with_h5_rw(comm, &corrupt, |f| {
        let g = f.group("/pencil_io_named_v4").map_err(|e| e.to_string())?;
        let mut names = g.member_names().map_err(|e| e.to_string())?;
        names.sort();
        let d = g
            .dataset(names.last().ok_or_else(|| "named member".to_owned())?)
            .map_err(|e| e.to_string())?;
        d.attr("pencil_io_commit")
            .and_then(|a| a.as_writer().write_raw(&[0u64]))
            .map_err(|e| e.to_string())
    });
    assert!(read_hdf5_catalog(&corrupt, comm).is_err());
}

use std::io::Write;
