use std::path::{Path, PathBuf};

use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::traits::Communicator;
use num_complex::{Complex32, Complex64};
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_io::{
    CatalogError, IoError, NamedIoError, append_mpi_named, read_mpi, read_mpi_catalog,
    read_mpi_named, read_mpi_named_catalog, write_mpi, write_mpi_named,
};
use pencil_io::{MpiFileSession, MpiIoOptions, MpiSessionError, ScalarType, write_mpi_collection};

mod support;
use support::{cleanup_owned_temp_dir, owned_temp_dir, root_status};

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

// Keep these fixtures independent of the array writers: catalog decoding must
// be tested against the on-disk codes, not only against Rust type dispatch.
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
    let n = global.len();
    let er = extra.len();
    let header_len = 96 + (n + er + grid.len() + perm.len()) * 8;
    let mut h = vec![0u8; 96];
    h[..8].copy_from_slice(b"PENCILIO");
    for (p, x) in [
        (8, 4),
        (16, header_len as u64),
        (24, COMMIT_WORD),
        (32, n as u64),
        (40, code),
        (48, width as u64),
        (56, er as u64),
        (64, header_len as u64),
        (72, 0),
        (80, grid.len() as u64),
        (88, 0),
    ] {
        h[p..p + 8].copy_from_slice(&x.to_le_bytes());
    }
    for x in global.iter().chain(extra).chain(grid).chain(perm) {
        h.extend_from_slice(&x.to_le_bytes());
    }
    h
}

fn native_fixture_grid(grid: &[u64], code: u64, width: usize) -> Vec<u8> {
    let n = 2usize;
    let er = 2usize;
    let global = [4u64, 5];
    let extra = [3u64, 2];
    let perm = [0u64, 1];
    let header_len = 96 + (n + er + grid.len() + n) * 8;
    let payload = global.iter().chain(extra.iter()).product::<u64>() as usize * width;
    let mut h = vec![0u8; 96];
    h[..8].copy_from_slice(b"PENCILIO");
    for (p, x) in [
        (8, 4),
        (16, header_len as u64),
        (24, 0x434f_4d4d_4954_5445u64),
        (32, n as u64),
        (40, code),
        (48, width as u64),
        (56, er as u64),
        (64, header_len as u64),
        (72, payload as u64),
        (80, grid.len() as u64),
        (88, 0),
    ] {
        h[p..p + 8].copy_from_slice(&x.to_le_bytes());
    }
    for x in global
        .into_iter()
        .chain(extra)
        .chain(grid.iter().copied())
        .chain(perm)
    {
        h.extend_from_slice(&x.to_le_bytes());
    }
    h.extend(vec![0; payload]);
    h
}

fn native_rank_fixture(n: usize, er: usize) -> Vec<u8> {
    let grid = [1u64];
    let header_len = 96 + (n + er + grid.len() + n) * 8;
    let mut bytes = vec![0u8; 96];
    bytes[..8].copy_from_slice(b"PENCILIO");
    for (offset, value) in [
        (8, 4),
        (16, header_len as u64),
        (24, COMMIT_WORD),
        (32, n as u64),
        (40, ScalarType::F32.code()),
        (48, 4),
        (56, er as u64),
        (64, header_len as u64),
        (72, 4),
        (80, grid.len() as u64),
        (88, 0),
    ] {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    for value in std::iter::repeat_n(1u64, n + er)
        .chain(grid)
        .chain(0..n as u64)
    {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&[0; 4]);
    bytes
}

/// One committed named v4 record with global `[4, 5]` and extra `[3, 2]`.
fn named_record(name: &[u8], code: u64, width: usize) -> Vec<u8> {
    let mut meta = Vec::new();
    for x in [2u64, 2, 4, 5, 3, 2] {
        meta.extend_from_slice(&x.to_le_bytes());
    }
    let payload = 4 * 5 * 3 * 2 * width;
    let total = 72 + name.len() + meta.len() + payload + 8;
    let mut out = Vec::new();
    out.extend_from_slice(b"PIOREC04");
    for x in [
        4,
        name.len() as u64,
        meta.len() as u64,
        payload as u64,
        total as u64,
        code,
        width as u64,
        0,
    ] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(name);
    out.extend_from_slice(&meta);
    out.extend(vec![0; payload]);
    out.extend_from_slice(&0x434f_4d4d_4954_5445u64.to_le_bytes());
    out
}

/// A named v4 container holding `records` in append order.
fn named_container(records: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PIONAM04");
    for x in [4u64, 32, 0] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for record in records {
        out.extend_from_slice(record);
    }
    out
}

fn named_fixture(code: u64, width: usize) -> Vec<u8> {
    named_container(&[named_record(b"scalar", code, width)])
}

const NAMED_KEY_BYTES: usize = 1_018;
const COMMIT_WORD: u64 = 0x434f_4d4d_4954_5445;

// Raw named-v4 fixture: 1-D global extent 1 (8-byte payload), keys are a
// 1,018-byte common prefix plus six digits. Independent of the production
// writers, as in `named_fixture`.
fn raw_named_record(index: usize) -> Vec<u8> {
    let mut name = vec![b'p'; NAMED_KEY_BYTES];
    name.extend_from_slice(format!("{index:06}").as_bytes());
    assert_eq!(name.len(), 1_024);
    let metadata_len = 16 + 8;
    let payload = 8usize;
    let total = 72 + name.len() + metadata_len + payload + 8;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"PIOREC04");
    for value in [
        4u64,
        name.len() as u64,
        metadata_len as u64,
        payload as u64,
        total as u64,
        ScalarType::F64.code(),
        8,
        0,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&name);
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&COMMIT_WORD.to_le_bytes());
    out
}

fn raw_named_key(index: usize) -> String {
    let mut key = String::from_utf8(vec![b'p'; NAMED_KEY_BYTES]).unwrap();
    key.push_str(&format!("{index:06}"));
    key
}

fn raw_named_records(count: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PIONAM04");
    for value in [4u64, 32, 0] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.reserve(count * 1_136);
    for index in 0..count {
        out.extend_from_slice(&raw_named_record(index));
    }
    out
}

fn raw_empty_named_container() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PIONAM04");
    for value in [4u64, 32, 0] {
        out.extend_from_slice(&value.to_le_bytes());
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
    let long_mpi_catalog = read_mpi_catalog(&long_catalog_path, comm);
    let long_named_catalog = read_mpi_named_catalog(&long_catalog_path, comm);
    #[cfg(feature = "parallel-hdf5")]
    let long_hdf5_catalog = pencil_io::read_hdf5_catalog(&long_catalog_path, comm);
    assert!(
        matches!(
            &long_mpi_catalog,
            Err(CatalogError::Io(IoError::InvalidPath))
        ),
        "read_mpi_catalog: {long_mpi_catalog:?}"
    );
    assert!(
        matches!(
            &long_named_catalog,
            Err(CatalogError::Io(IoError::InvalidPath))
        ),
        "read_mpi_named_catalog: {long_named_catalog:?}"
    );
    #[cfg(feature = "parallel-hdf5")]
    assert!(
        matches!(
            &long_hdf5_catalog,
            Err(CatalogError::Io(IoError::InvalidPath))
        ),
        "read_hdf5_catalog: {long_hdf5_catalog:?}"
    );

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
    let scalars = [
        (ScalarType::I32, 5, 4),
        (ScalarType::I64, 7, 8),
        (ScalarType::F32, 9, 4),
        (ScalarType::F64, 10, 8),
        (ScalarType::ComplexF32, 11, 8),
        (ScalarType::ComplexF64, 12, 16),
    ];
    for (st, code, width) in scalars {
        assert_eq!(st.code(), code);
        assert_eq!(st.width(), width);
        let vp = dir.join(format!("scalar-{}.pio", code));
        barrier_file(comm, &vp, &native_fixture(code, width));
        let got = read_mpi_catalog(&vp, comm).unwrap();
        assert_eq!(got[0].scalar_type(), st);
        assert_eq!(got[0].scalar_type().code(), code);
        assert_eq!(got[0].scalar_type().width(), width);
        assert_eq!(got[0].global_shape(), &[4, 5]);
        assert_eq!(got[0].extra_shape(), &[3, 2]);
        let np = dir.join(format!("scalar-{}.named", code));
        barrier_file(comm, &np, &named_fixture(code, width));
        let named = read_mpi_named_catalog(&np, comm).unwrap();
        assert_eq!(named[0].scalar_type(), st);
        assert_eq!(named[0].scalar_type().code(), code);
        assert_eq!(named[0].scalar_type().width(), width);
        assert_eq!(named[0].global_shape(), &[4, 5]);
        assert_eq!(named[0].extra_shape(), &[3, 2]);
    }
    for (label, code, width) in [("code", 99, 4), ("width", 9, 8)] {
        let vp = dir.join(format!("bad-scalar-{label}.pio"));
        barrier_file(comm, &vp, &native_fixture(code, width));
        assert!(read_mpi_catalog(&vp, comm).is_err());
        let np = dir.join(format!("bad-scalar-{label}.named"));
        barrier_file(comm, &np, &named_fixture(code, width));
        assert!(read_mpi_named_catalog(&np, comm).is_err());
    }

    // The six retired codes stay absent from the public scalar set, so a file
    // that stores one reports the code itself rather than a malformed tail, and
    // the read returns before the destination is written.
    let mut destination = array_f64(comm, [4, 5]);
    for (code, width) in [(1u64, 1usize), (2, 1), (3, 2), (4, 2), (6, 4), (8, 8)] {
        let vp = dir.join(format!("retired-{code}.pio"));
        barrier_file(comm, &vp, &native_fixture(code, width));
        let catalog = read_mpi_catalog(&vp, comm);
        assert!(
            matches!(
                &catalog,
                Err(CatalogError::Io(IoError::UnsupportedScalar { code: found })) if *found == code
            ),
            "retired code {code} catalog: {catalog:?}"
        );
        let before = destination.as_slice().to_vec();
        let read = read_mpi(&vp, destination.view_mut());
        assert!(
            matches!(
                &read,
                Err(IoError::UnsupportedScalar { code: found }) if *found == code
            ),
            "retired code {code} read: {read:?}"
        );
        assert_eq!(destination.as_slice(), before.as_slice());
        let np = dir.join(format!("retired-{code}.named"));
        barrier_file(comm, &np, &named_fixture(code, width));
        let named = read_mpi_named_catalog(&np, comm);
        assert!(
            matches!(
                &named,
                Err(CatalogError::Io(IoError::UnsupportedScalar { code: found })) if *found == code
            ),
            "retired code {code} named catalog: {named:?}"
        );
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
    for (index, magic) in [b"PIONAM01", b"PIONAM02", b"PIONAM03"]
        .into_iter()
        .enumerate()
    {
        let path = dir.join(format!("named-old-magic-{}.pio", index + 1));
        root_status(comm, || {
            let mut bytes = std::fs::read(&named).map_err(|error| error.to_string())?;
            let header = bytes
                .get_mut(..8)
                .ok_or_else(|| "short named image".to_owned())?;
            header.copy_from_slice(magic);
            std::fs::write(&path, &bytes).map_err(|error| error.to_string())
        });
        comm.barrier();
        let got = read_mpi_named_catalog(&path, comm);
        let ok = match &got {
            Err(CatalogError::Io(IoError::InvalidFile { reason })) => {
                *reason == "named container header"
            }
            _ => false,
        };
        let mut all_ok = 0;
        comm.all_reduce_into(&i32::from(ok), &mut all_ok, SystemOperation::min());
        assert!(all_ok == 1, "old container magic {index}: {got:?}");
    }
    for version in [1u64, 2, 3] {
        let path = dir.join(format!("named-old-version-{version}.pio"));
        root_status(comm, || {
            let mut bytes = std::fs::read(&named).map_err(|error| error.to_string())?;
            let header = bytes
                .get_mut(8..16)
                .ok_or_else(|| "short named image".to_owned())?;
            header.copy_from_slice(&version.to_le_bytes());
            std::fs::write(&path, &bytes).map_err(|error| error.to_string())
        });
        comm.barrier();
        let got = read_mpi_named_catalog(&path, comm);
        let ok = match &got {
            Err(CatalogError::Io(IoError::InvalidFile { reason })) => {
                *reason == "named container header"
            }
            _ => false,
        };
        let mut all_ok = 0;
        comm.all_reduce_into(&i32::from(ok), &mut all_ok, SystemOperation::min());
        assert!(all_ok == 1, "old container version {version}: {got:?}");
    }

    // A committed v1 prefix followed by garbage is rejected by the strict catalog.
    let mut bad = std::fs::read(&p).unwrap();
    bad.extend_from_slice(b"uncommitted tail");
    let bad_path = dir.join("bad-tail.pio");
    barrier_file(comm, &bad_path, &bad);
    assert!(read_mpi_catalog(&bad_path, comm).is_err());

    // Every v1 fixed-header offset is validated, including reserved bytes.
    for (offset, value, label) in [
        (32, 0, "rank"),
        (40, 999, "type"),
        (64, 0, "payload"),
        (88, 1, "reserved"),
    ] {
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[offset..offset + 8].copy_from_slice(&(value as u64).to_le_bytes());
        let path = dir.join(format!("bad-{label}.pio"));
        barrier_file(comm, &path, &bytes);
        assert!(
            read_mpi_catalog(&path, comm).is_err(),
            "accepted bad {label}"
        );
    }
    assert!(matches!(
        read_mpi_catalog(dir.join("bad-reserved.pio"), comm),
        Err(CatalogError::Malformed("tail"))
    ));

    // A payload-byte count that does not match the file is a tail error, not a
    // shape/grid/permutation error reached through the header arrays.
    let mut bad_payload = std::fs::read(&p).unwrap();
    let payload_bytes = u64_at(&bad_payload, 72);
    bad_payload[72..80].copy_from_slice(&(payload_bytes + 8).to_le_bytes());
    let bad_payload_path = dir.join("bad-payload-bytes.pio");
    barrier_file(comm, &bad_payload_path, &bad_payload);
    assert!(matches!(
        read_mpi_catalog(&bad_payload_path, comm),
        Err(CatalogError::Malformed("tail"))
    ));

    // A payload offset that does not start immediately after the header is
    // part of the same tail contract; the catalog must not expose the
    // reader-internal "payload offset" reason.
    let mut bad_offset = std::fs::read(&p).unwrap();
    let payload_offset = u64_at(&bad_offset, 64);
    bad_offset[64..72].copy_from_slice(&(payload_offset + 8).to_le_bytes());
    let bad_offset_path = dir.join("bad-payload-offset.pio");
    barrier_file(comm, &bad_offset_path, &bad_offset);
    assert!(matches!(
        read_mpi_catalog(&bad_offset_path, comm),
        Err(CatalogError::Malformed("tail"))
    ));

    // When both the type descriptor and the payload offset are invalid, the
    // catalog keeps its type-first precedence. Sharing the reader's structural
    // validation must not silently adopt the reader's offset-first order.
    let mut bad_type_and_offset = std::fs::read(&p).unwrap();
    bad_type_and_offset[40..48].copy_from_slice(&999u64.to_le_bytes());
    let payload_offset = u64_at(&bad_type_and_offset, 64);
    bad_type_and_offset[64..72].copy_from_slice(&(payload_offset + 8).to_le_bytes());
    let bad_type_and_offset_path = dir.join("bad-type-and-offset.pio");
    barrier_file(comm, &bad_type_and_offset_path, &bad_type_and_offset);
    assert!(matches!(
        read_mpi_catalog(&bad_type_and_offset_path, comm),
        Err(CatalogError::Malformed("type"))
    ));

    // #163: a complete v1 prefix whose declared header length exceeds the file
    // is the "header bounds" defect. The bound is decided before the type
    // descriptor, so a truncated header whose type is also invalid still
    // reports the bounds defect instead of the type.
    const V1_PREFIX_BYTES: usize = 96;
    let mut truncated_bad_type = std::fs::read(&p).unwrap();
    truncated_bad_type.truncate(V1_PREFIX_BYTES);
    truncated_bad_type[40..48].copy_from_slice(&999u64.to_le_bytes());
    assert!(
        u64_at(&truncated_bad_type, 16) > V1_PREFIX_BYTES as u64,
        "the fixture must declare a header longer than the truncated file"
    );
    let truncated_bad_type_path = dir.join("truncated-header-bad-type.pio");
    barrier_file(comm, &truncated_bad_type_path, &truncated_bad_type);
    let truncated_result = read_mpi_catalog(&truncated_bad_type_path, comm);
    assert!(
        matches!(
            truncated_result,
            Err(CatalogError::Malformed("header bounds"))
        ),
        "a truncated header with an invalid type must keep the bounds defect: {truncated_result:?}"
    );

    // #163: compound invalid headers keep origin/dev's `read_mpi_catalog`
    // check order. The magic/version/commit identity check runs before the
    // declared header bound, so an invalid identity dominates a truncated or
    // oversized header length. The zero writer-grid check runs before the type
    // descriptor and the payload offset. Collect every case so one run shows
    // the whole precedence contract.
    let mut precedence_failures = Vec::new();
    let mut truncated_bad_identity = native_fixture_grid(&[1], 9, 4);
    truncated_bad_identity.truncate(V1_PREFIX_BYTES);
    truncated_bad_identity[..8].copy_from_slice(b"BROKEN!!");
    assert!(u64_at(&truncated_bad_identity, 16) > V1_PREFIX_BYTES as u64);
    let truncated_bad_identity_path = dir.join("truncated-header-bad-identity.pio");
    barrier_file(comm, &truncated_bad_identity_path, &truncated_bad_identity);
    let truncated_identity_result = read_mpi_catalog(&truncated_bad_identity_path, comm);
    if !matches!(
        &truncated_identity_result,
        Err(CatalogError::Malformed("header"))
    ) {
        precedence_failures.push(format!(
            "an invalid identity must dominate a truncated header: {truncated_identity_result:?}"
        ));
    }

    let mut oversized_bad_identity = native_fixture_grid(&[1], 9, 4);
    oversized_bad_identity[8..16].copy_from_slice(&3u64.to_le_bytes());
    oversized_bad_identity[16..24].copy_from_slice(&((1024 * 1024 + 1) as u64).to_le_bytes());
    assert!(u64_at(&oversized_bad_identity, 16) > oversized_bad_identity.len() as u64);
    let oversized_bad_identity_path = dir.join("oversized-header-bad-identity.pio");
    barrier_file(comm, &oversized_bad_identity_path, &oversized_bad_identity);
    let oversized_identity_result = read_mpi_catalog(&oversized_bad_identity_path, comm);
    if !matches!(
        &oversized_identity_result,
        Err(CatalogError::Malformed("header"))
    ) {
        precedence_failures.push(format!(
            "an invalid identity must dominate an oversized header: {oversized_identity_result:?}"
        ));
    }

    let zero_grid_bad_type = native_fixture_grid(&[], 999, 4);
    assert_eq!(
        u64_at(&zero_grid_bad_type, 80),
        0,
        "the fixture must have no writer grid axes"
    );
    let zero_grid_bad_type_path = dir.join("zero-grid-bad-type.pio");
    barrier_file(comm, &zero_grid_bad_type_path, &zero_grid_bad_type);
    let zero_grid_type_result = read_mpi_catalog(&zero_grid_bad_type_path, comm);
    if !matches!(
        &zero_grid_type_result,
        Err(CatalogError::Malformed("header bounds"))
    ) {
        precedence_failures.push(format!(
            "grid_rank=0 must dominate an invalid type: {zero_grid_type_result:?}"
        ));
    }

    let mut zero_grid_bad_offset = native_fixture_grid(&[], 9, 4);
    let header_len = u64_at(&zero_grid_bad_offset, 16);
    zero_grid_bad_offset[64..72].copy_from_slice(&(header_len + 8).to_le_bytes());
    let zero_grid_bad_offset_path = dir.join("zero-grid-bad-offset.pio");
    barrier_file(comm, &zero_grid_bad_offset_path, &zero_grid_bad_offset);
    let zero_grid_offset_result = read_mpi_catalog(&zero_grid_bad_offset_path, comm);
    if !matches!(
        &zero_grid_offset_result,
        Err(CatalogError::Malformed("header bounds"))
    ) {
        precedence_failures.push(format!(
            "grid_rank=0 must dominate an invalid payload offset: {zero_grid_offset_result:?}"
        ));
    }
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
        let path = dir.join(format!("array-precedence-{}.pio", label.replace(' ', "-")));
        barrier_file(comm, &path, &bytes);
        let result = read_mpi_catalog(&path, comm);
        if !matches!(&result, Err(CatalogError::Malformed(reason)) if *reason == expected) {
            precedence_failures.push(format!(
                "{label}: expected Malformed({expected:?}), got {result:?}"
            ));
        }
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
        std::fs::write(&empty_named, raw_empty_named_container()).map_err(|error| error.to_string())
    });
    comm.barrier();
    let strict_empty = read_mpi_named_catalog(&empty_named, comm);
    let strict_ok = matches!(&strict_empty, Err(CatalogError::InvalidTail));
    let mut all_ok = 0;
    comm.all_reduce_into(&i32::from(strict_ok), &mut all_ok, SystemOperation::min());
    assert!(
        all_ok == 1,
        "empty v4 strict path catalog: {strict_empty:?}"
    );
    {
        let options = MpiIoOptions::default();
        let mut session = MpiFileSession::open_read(comm, &empty_named, &options).unwrap();
        let catalog = session.catalog();
        let close = session.close();
        let catalog_ok = matches!(catalog, Ok(records) if records.is_empty()) && close.is_ok();
        let mut all_ok = 0;
        comm.all_reduce_into(&i32::from(catalog_ok), &mut all_ok, SystemOperation::min());
        assert!(all_ok == 1, "empty v4 session catalog/close");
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
) {
    let x = PencilArray::from_elem(a.pencil().clone(), ExtraShape::new([3, 2]).unwrap(), value)
        .unwrap();
    pencil_io::write_hdf5(path, x.view()).unwrap();
}

#[cfg(feature = "parallel-hdf5")]
fn write_hdf_scalar_named<T: pencil_io::IoElement + Clone>(
    path: &Path,
    a: &PencilArray<f32, 2, 2>,
    value: T,
) {
    let x = PencilArray::from_elem(a.pencil().clone(), ExtraShape::new([3, 2]).unwrap(), value)
        .unwrap();
    pencil_io::write_hdf5_named(path, "data", x.view()).unwrap();
}

#[cfg(feature = "parallel-hdf5")]
fn hdf_cases<C: Communicator>(
    _world: &C,
    comm: &mpi::topology::CartesianCommunicator,
    dir: &Path,
    a: &PencilArray<f32, 2, 2>,
) {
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
        root_status(comm, || {
            let f = hdf5_metno::File::open_rw(&bad).map_err(|e| e.to_string())?;
            let dataset = if named {
                let group = f.group("pencil_io_named_v4").map_err(|e| e.to_string())?;
                let members = group.member_names().map_err(|e| e.to_string())?;
                if members.len() != 1 {
                    return Err("named member count".to_owned());
                }
                let member = members.first().ok_or_else(|| "named member".to_owned())?;
                group.dataset(member.as_str()).map_err(|e| e.to_string())?
            } else {
                f.dataset("/pencil_io_v4/data").map_err(|e| e.to_string())?
            };
            dataset
                .delete_attr("pencil_io_writer_grid")
                .map_err(|e| e.to_string())?;
            dataset
                .new_attr::<u64>()
                .shape([3usize])
                .create("pencil_io_writer_grid")
                .and_then(|attr| attr.write_raw(&[1u64, 1, 1]))
                .map_err(|e| e.to_string())?;
            f.close().map_err(|e| e.to_string())
        });
        comm.barrier();
        assert!(read_hdf5_catalog(&bad, comm).is_err());
    }

    // Links are not catalog objects: neither namespace roots nor leaf datasets
    // may escape the file/object graph inspected by the catalog reader.
    let leaf_target = dir.join("leaf-target.h5");
    write_hdf5(&leaf_target, a.view()).unwrap();
    let named_target = dir.join("named-leaf-target.h5");
    write_hdf5_named(&named_target, "data", a.view()).unwrap();
    comm.barrier();
    for (label, external) in [("soft", false), ("external", true)] {
        let bad = dir.join(format!("linked-{label}.h5"));
        // Keep a valid writer-generated named dataset as the target of the
        // legacy link; rejection must be because the link is followed, not
        // because its target has no metadata.
        write_hdf5_named(&bad, "data", a.view()).unwrap();
        root_status(comm, || {
            let f = hdf5_metno::File::open_rw(&bad).map_err(|e| e.to_string())?;
            f.create_group("pencil_io_v4").map_err(|e| e.to_string())?;
            if external {
                f.link_external(
                    leaf_target
                        .to_str()
                        .ok_or_else(|| "leaf target path".to_owned())?,
                    "/pencil_io_v4/data",
                    "pencil_io_v4/data",
                )
                .map_err(|e| e.to_string())?;
            } else {
                f.link_soft("/pencil_io_named_v4/64617461", "pencil_io_v4/data")
                    .map_err(|e| e.to_string())?;
            }
            f.close().map_err(|e| e.to_string())
        });
        comm.barrier();
        assert!(read_hdf5_catalog(&bad, comm).is_err());
    }

    // Every link kind is rejected at both the legacy and named namespace roots
    // and leaves. A valid namespace elsewhere must not mask a bad one.
    for named_ns in [false, true] {
        let ns = if named_ns {
            "pencil_io_named_v4"
        } else {
            "pencil_io_v4"
        };
        for kind in [
            "soft-leaf",
            "external-leaf",
            "hard-group-leaf",
            "soft-root",
            "external-root",
            "hard-dataset-root",
        ] {
            let bad = dir.join(format!(
                "malicious-{}-{}.h5",
                if named_ns { "named" } else { "legacy" },
                kind
            ));
            // Populate the opposite namespace through the real writer, so
            // every link target is a valid dataset/group with both attrs.
            if named_ns {
                write_hdf5(&bad, a.view()).unwrap();
            } else {
                write_hdf5_named(&bad, "data", a.view()).unwrap();
            }
            let target_dataset = if named_ns {
                "/pencil_io_v4/data"
            } else {
                "/pencil_io_named_v4/64617461"
            };
            let target_group = if named_ns {
                "/pencil_io_v4"
            } else {
                "/pencil_io_named_v4"
            };
            let target_file = if named_ns {
                &leaf_target
            } else {
                &named_target
            };
            root_status(comm, || {
                let f = hdf5_metno::File::open_rw(&bad).map_err(|e| e.to_string())?;
                match kind {
                    "soft-leaf" => {
                        f.create_group(ns).map_err(|e| e.to_string())?;
                        f.link_soft(target_dataset, &format!("{ns}/data"))
                            .map_err(|e| e.to_string())?;
                    }
                    "external-leaf" => {
                        f.create_group(ns).map_err(|e| e.to_string())?;
                        f.link_external(
                            target_file
                                .to_str()
                                .ok_or_else(|| "target path".to_owned())?,
                            target_dataset,
                            &format!("{ns}/data"),
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    "hard-group-leaf" => {
                        f.create_group(ns).map_err(|e| e.to_string())?;
                        f.link_hard(target_group, &format!("{ns}/data"))
                            .map_err(|e| e.to_string())?;
                    }
                    "soft-root" => f.link_soft(target_group, ns).map_err(|e| e.to_string())?,
                    "external-root" => f
                        .link_external(
                            target_file
                                .to_str()
                                .ok_or_else(|| "target path".to_owned())?,
                            target_group,
                            ns,
                        )
                        .map_err(|e| e.to_string())?,
                    "hard-dataset-root" => {
                        f.link_hard(target_dataset, ns).map_err(|e| e.to_string())?
                    }
                    _ => unreachable!(),
                };
                f.close().map_err(|e| e.to_string())
            });
            comm.barrier();
            assert!(read_hdf5_catalog(&bad, comm).is_err());
        }
    }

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
        root_status(comm, || {
            let f = hdf5_metno::File::open_rw(&bad).map_err(|e| e.to_string())?;
            f.link_soft("/missing", bad_ns).map_err(|e| e.to_string())?;
            f.close().map_err(|e| e.to_string())
        });
        comm.barrier();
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
    let missing_typed = matches!(
        &missing_result,
        Err(CatalogError::Io(IoError::MetadataMismatch {
            field: "missing HDF5 attribute"
        }))
    );
    let local_ok = i32::from(missing_typed);
    let mut all_ok = 0;
    comm.all_reduce_into(&local_ok, &mut all_ok, SystemOperation::min());
    assert_eq!(all_ok, 1, "missing metadata catalog: {missing_result:?}");

    let old = dir.join("old.h5");
    write_hdf5(&old, a.view()).unwrap();
    let x = read_hdf5_catalog(&old, comm).unwrap();
    assert_eq!(x[0].scalar_type(), ScalarType::F32);
    assert_eq!(x[0].global_shape(), &[4, 5]);
    assert_eq!(x[0].extra_shape(), &[3]);

    // HDF5 uses the same twelve catalog codes, including packed complex types.
    macro_rules! hdf_scalar {
        ($code:expr, $value:expr) => {{
            let path = dir.join(format!("scalar-{}.h5", $code.code()));
            write_hdf_scalar(&path, a, $value);
            let named_path = dir.join(format!("scalar-named-{}.h5", $code.code()));
            write_hdf_scalar_named(&named_path, a, $value);
            let got = read_hdf5_catalog(&path, comm).unwrap();
            let named_got = read_hdf5_catalog(&named_path, comm).unwrap();
            assert_eq!(got[0].scalar_type(), $code);
            assert_eq!(got[0].scalar_type().code(), $code.code());
            assert_eq!(got[0].scalar_type().width(), $code.width());
            assert_eq!(got[0].extra_shape(), &[3, 2]);
            assert_eq!(named_got[0].scalar_type(), $code);
            assert_eq!(named_got[0].name(), Some("data"));
            root_status(comm, || {
                for (file, dataset) in [
                    (&path, "/pencil_io_v4/data"),
                    (&named_path, "/pencil_io_named_v4/64617461"),
                ] {
                    let f = hdf5_metno::File::open(file).map_err(|e| e.to_string())?;
                    let d = f.dataset(dataset).map_err(|e| e.to_string())?;
                    let code = d
                        .attr("pencil_io_type")
                        .map_err(|e| e.to_string())?
                        .read_scalar::<u64>()
                        .map_err(|e| e.to_string())?;
                    if code != $code.code() {
                        return Err(format!("scalar type {code}"));
                    }
                    let width = d
                        .attr("pencil_io_width")
                        .map_err(|e| e.to_string())?
                        .read_scalar::<u64>()
                        .map_err(|e| e.to_string())?;
                    if width != $code.width() as u64 {
                        return Err(format!("scalar width {width}"));
                    }
                    drop(d);
                    f.close().map_err(|e| e.to_string())?;
                }
                Ok(())
            });
            comm.barrier();
        }};
    }
    hdf_scalar!(ScalarType::I32, -1i32);
    hdf_scalar!(ScalarType::I64, -1i64);
    hdf_scalar!(ScalarType::F32, 1.0f32);
    hdf_scalar!(ScalarType::F64, 1.0f64);
    hdf_scalar!(ScalarType::ComplexF32, Complex32::new(1.0, 2.0));
    hdf_scalar!(ScalarType::ComplexF64, Complex64::new(1.0, 2.0));

    for (label, attr, value) in [
        ("code", "pencil_io_type", 99u64),
        ("width", "pencil_io_width", 8u64),
    ] {
        let bad = dir.join(format!("bad-{label}.h5"));
        write_hdf5(&bad, a.view()).unwrap();
        root_status(comm, || {
            let f = hdf5_metno::File::open_rw(&bad).map_err(|e| e.to_string())?;
            let d = f
                .group("/pencil_io_v4")
                .map_err(|e| e.to_string())?
                .dataset("data")
                .map_err(|e| e.to_string())?;
            d.attr(attr)
                .map_err(|e| e.to_string())?
                .as_writer()
                .write_raw(&[value])
                .map_err(|e| e.to_string())?;
            f.close().map_err(|e| e.to_string())
        });
        comm.barrier();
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
    root_status(comm, || {
        let f = hdf5_metno::File::open_rw(&corrupt).map_err(|e| e.to_string())?;
        let g = f.group("/pencil_io_named_v4").map_err(|e| e.to_string())?;
        let mut names = g.member_names().map_err(|e| e.to_string())?;
        names.sort();
        let d = g
            .dataset(names.last().ok_or_else(|| "named member".to_owned())?)
            .map_err(|e| e.to_string())?;
        d.attr("pencil_io_commit")
            .map_err(|e| e.to_string())?
            .as_writer()
            .write_raw(&[0u64])
            .map_err(|e| e.to_string())?;
        f.close().map_err(|e| e.to_string())
    });
    comm.barrier();
    assert!(read_hdf5_catalog(&corrupt, comm).is_err());
}

use std::io::Write;
