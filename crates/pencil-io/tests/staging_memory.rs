//! Whole-process Rust live-byte accounting for the public read paths.
//!
//! The measured quantity is the peak of *requested live bytes* handed to the
//! global allocator. It is neither RSS nor the allocation MPI and HDF5 perform
//! natively. A process-wide counter is only meaningful on one rank, so the test
//! refuses to run otherwise.
//!
//! The fixture is large enough that a second payload buffer is visible: E =
//! 2 * 256 * 1024 = 524,288 `Complex<f64>` elements, one payload P = 8 MiB. The
//! old helper keeps the byte staging and a typed `Vec<T>` alive together, so its
//! peak grows by about 2P. The target is one payload plus 1 MiB of slack.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mpi::traits::*;
use num_complex::Complex;
use pencil_array::{
    AxisPermutation, ExtraShape, MpiTopology, Pencil, PencilArray, PencilArrayViewMut,
};
#[cfg(feature = "parallel-hdf5")]
use pencil_io::{
    Hdf5FileSession, Hdf5ReadOptions, Hdf5WriteOptions, read_hdf5, read_hdf5_collection,
    read_hdf5_collection_with_options, read_hdf5_named_collection, write_hdf5,
    write_hdf5_collection, write_hdf5_collection_with_options, write_hdf5_named_collection,
};
use pencil_io::{
    MpiFileSession, MpiIoOptions, RawByteOrder, RawReadOptions, read_mpi, read_mpi_chunked,
    read_mpi_collection, read_mpi_collection_with_options, read_mpi_named,
    read_mpi_named_collection, read_mpi_raw, write_mpi, write_mpi_chunked, write_mpi_collection,
    write_mpi_collection_with_options, write_mpi_named, write_mpi_named_collection,
};

mod support;
use support::{cleanup_owned_temp_dir, owned_temp_dir};

const EXTRA: usize = 2;
const SPATIAL: [usize; 2] = [256, 1024];
const ELEMENTS: usize = EXTRA * SPATIAL[0] * SPATIAL[1];
const WIDTH: usize = 16;
const PAYLOAD_BYTES: usize = ELEMENTS * WIDTH;
const LIMIT_BYTES: usize = PAYLOAD_BYTES + 1024 * 1024;

// Collection fixture: two members of `ExtraShape([1])` whose combined payload
// is exactly `PAYLOAD_BYTES`.
const MEMBERS: usize = 2;
const MEMBER_ELEMENTS: usize = ELEMENTS / MEMBERS;
type Array = PencilArray<Complex<f64>, 2, 2>;
type ViewMut<'a> = PencilArrayViewMut<'a, Complex<f64>, 2, 2>;

// ---------------------------------------------------------------------------
// Allocator accounting
// ---------------------------------------------------------------------------

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

struct AccountedSystem;

#[global_allocator]
static ALLOCATOR: AccountedSystem = AccountedSystem;

fn grow(size: usize) {
    let live = LIVE_BYTES.fetch_add(size, Ordering::SeqCst) + size;
    PEAK_BYTES.fetch_max(live, Ordering::SeqCst);
}

fn shrink(size: usize) {
    LIVE_BYTES.fetch_sub(size, Ordering::SeqCst);
}

// No logging, formatting or container lives here: the hooks run inside the
// allocator and must not allocate themselves.
unsafe impl GlobalAlloc for AccountedSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grow(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            grow(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        shrink(layout.size());
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, new_size) };
        // A failed realloc keeps the old allocation owned by the caller, so the
        // accounting must keep the old size as well.
        if !replacement.is_null() {
            if new_size >= layout.size() {
                grow(new_size - layout.size());
            } else {
                shrink(layout.size() - new_size);
            }
        }
        replacement
    }
}

struct Sample {
    path: &'static str,
    baseline: usize,
    peak: usize,
}

impl Sample {
    fn increment(&self) -> usize {
        self.peak - self.baseline
    }
}

/// Snapshots live bytes, resets the peak to that baseline, runs the read, and
/// snapshots the peak again before anything else can allocate.
fn measure<T>(path: &'static str, operation: impl FnOnce() -> T) -> (T, Sample) {
    // The test binary runs one test on one rank with `--test-threads=1`, so no
    // other Rust allocation can interleave with the measured call.
    let baseline = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(baseline, Ordering::SeqCst);
    let result = operation();
    let peak = PEAK_BYTES.load(Ordering::SeqCst);
    (
        result,
        Sample {
            path,
            baseline,
            peak,
        },
    )
}

fn allocator_self_check() {
    let layout = |size: usize| Layout::from_size_align(size, 8).expect("layout");
    let live = || LIVE_BYTES.load(Ordering::SeqCst);
    let assert_live = |expected: usize, msg: &str| assert_eq!(live(), expected, "{msg}");
    let check_ptr = |ptr: *mut u8, msg: &str| -> *mut u8 {
        assert!(!ptr.is_null(), "{msg}");
        black_box(ptr)
    };

    // An allocation that stays alive across the measured windows, so the
    // measured baseline is not zero and a release is not silently absorbed.
    let retained = vec![0x51u8; 1024];
    let before = live();
    assert!(
        before >= retained.len(),
        "live bytes must already include a retained allocation"
    );

    let l4k = layout(4096);
    // SAFETY: `l4k` has non-zero size 4096 and valid power-of-two alignment.
    let pointer = check_ptr(unsafe { ALLOCATOR.alloc(l4k) }, "alloc returned null");
    assert_live(before + 4096, "alloc must add the requested size");
    assert!(
        PEAK_BYTES.load(Ordering::SeqCst) >= before + 4096,
        "alloc growth must reach the peak"
    );

    let l2k = layout(2048);
    let zeroed = check_ptr(
        // SAFETY: `l2k` has non-zero size 2048 and valid alignment.
        unsafe { ALLOCATOR.alloc_zeroed(l2k) },
        "alloc_zeroed returned null",
    );
    assert_live(
        before + 4096 + 2048,
        "alloc_zeroed must add the requested size",
    );

    let l8k = layout(8192);
    let grown = check_ptr(
        // SAFETY: `pointer` was allocated by `ALLOCATOR` with `l4k`, and new size 8192 is non-zero.
        unsafe { ALLOCATOR.realloc(pointer, l4k, 8192) },
        "growing realloc returned null",
    );
    assert_live(
        before + 8192 + 2048,
        "growing realloc must replace the old size with the new one",
    );

    let l512 = layout(512);
    let shrunk = check_ptr(
        // SAFETY: `grown` was returned by `ALLOCATOR.realloc` with matching layout `l8k`, and 512 > 0.
        unsafe { ALLOCATOR.realloc(grown, l8k, 512) },
        "shrinking realloc returned null",
    );
    assert_live(
        before + 512 + 2048,
        "shrinking realloc must return the difference",
    );

    // SAFETY: `shrunk` is currently live from `ALLOCATOR` with layout `l512`.
    unsafe { ALLOCATOR.dealloc(shrunk, l512) };
    assert_live(before + 2048, "dealloc must subtract the released size");
    // SAFETY: `zeroed` is currently live from `ALLOCATOR` with layout `l2k`.
    unsafe { ALLOCATOR.dealloc(zeroed, l2k) };
    assert_live(before, "the self-check must return to its own baseline");

    let alloc_and_free = |l: Layout| {
        // SAFETY: callers supply non-zero `l4k`/`l512` layouts and deallocate non-null pointers with the same `l`.
        unsafe {
            let p = ALLOCATOR.alloc(l);
            if p.is_null() {
                false
            } else {
                ALLOCATOR.dealloc(p, l);
                true
            }
        }
    };
    let (allocated, large_sample) = measure("allocator_peak", || {
        alloc_and_free(l4k) && alloc_and_free(l512)
    });
    assert!(allocated, "allocator peak self-check allocation failed");
    assert_eq!(
        large_sample.peak,
        large_sample.baseline + l4k.size(),
        "peak must retain largest allocation"
    );
    assert_live(
        large_sample.baseline,
        "large and small allocations must be released",
    );

    let (allocated, small_sample) = measure("allocator_peak_reset", || alloc_and_free(l512));
    assert!(allocated, "allocator reset self-check allocation failed");
    assert_eq!(small_sample.baseline, large_sample.baseline);
    assert_eq!(
        small_sample.peak,
        small_sample.baseline + l512.size(),
        "next measurement must reset previous peak"
    );
    assert!(
        small_sample.peak < large_sample.peak,
        "second measurement must not retain first peak"
    );
    assert_live(small_sample.baseline, "live bytes must return to baseline");
    drop(retained);
}

// ---------------------------------------------------------------------------
// Values and their independent oracle
// ---------------------------------------------------------------------------

// Real and imaginary parts draw from different tables, so a component swap or a
// lost sign cannot pass. Signed zero, subnormals, infinities and NaN payloads
// are all present; the comparison is on `to_bits()`, never on `==`.
const SPECIAL: [(u64, u64); 8] = [
    (0x0000_0000_0000_0000, 0x8000_0000_0000_0000),
    (0x8000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x0000_0000_0000_0001, 0x800f_ffff_ffff_ffff),
    (0x000f_ffff_ffff_ffff, 0x0000_0000_0000_0001),
    (0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000),
    (0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000),
    (0x7ff8_0000_0000_0001, 0x7ff8_0000_0000_00ff),
    (0xfff8_0000_0000_beef, 0x7ff8_dead_beef_0001),
];

const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;

fn payload(flat: usize) -> (u64, u64) {
    if let Some(bits) = SPECIAL.get(flat) {
        return *bits;
    }
    // Both parts stay injective in `flat` (below 2^19), so two distinct logical
    // positions never share a bit pattern.
    let flat = flat as u64;
    let mixed = flat.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (
        0x3ff0_0000_0000_0000 | (flat & MANTISSA),
        0x4000_0000_0000_0000 | (mixed & MANTISSA),
    )
}

fn value_at(e: usize, x: usize, y: usize) -> Complex<f64> {
    let flat = (e * SPATIAL[0] + x) * SPATIAL[1] + y;
    let (re, im) = payload(flat);
    Complex::new(f64::from_bits(re), f64::from_bits(im))
}

/// Reader storage offset for the `[1, 0]` permutation: the memory shape is
/// `[y, x, extra]`, the first physical axis fastest, computed here without any
/// production decoder or inverse permutation.
fn physical_offset(e: usize, x: usize, y: usize) -> usize {
    y + SPATIAL[1] * (x + SPATIAL[0] * e)
}

/// Reader storage offset for the identity `[0, 1]` permutation.
fn identity_offset(e: usize, x: usize, y: usize) -> usize {
    x + SPATIAL[0] * (y + SPATIAL[1] * e)
}

fn verify_values(label: &str, array: &PencilArray<Complex<f64>, 2, 2>) {
    verify_at(label, array, physical_offset);
}

fn verify_identity_values(label: &str, array: &PencilArray<Complex<f64>, 2, 2>) {
    verify_at(label, array, identity_offset);
}

fn assert_complex_bits(actual: Complex<f64>, expected: Complex<f64>, label: &str, coords: &str) {
    assert_eq!(
        actual.re.to_bits(),
        expected.re.to_bits(),
        "{label}: real bits at {coords}"
    );
    assert_eq!(
        actual.im.to_bits(),
        expected.im.to_bits(),
        "{label}: imaginary bits at {coords}"
    );
}

fn verify_at(
    label: &str,
    array: &PencilArray<Complex<f64>, 2, 2>,
    offset: fn(usize, usize, usize) -> usize,
) {
    let storage = array.as_slice();
    assert_eq!(storage.len(), ELEMENTS, "{label}: local element count");
    for e in 0..EXTRA {
        for x in 0..SPATIAL[0] {
            for y in 0..SPATIAL[1] {
                assert_complex_bits(
                    storage[offset(e, x, y)],
                    value_at(e, x, y),
                    label,
                    &format!("e={e} x={x} y={y}"),
                );
            }
        }
    }
}

/// Values of the two-member collection: the extra axis of each member is the
/// member index, so both members hold different bit patterns.
fn verify_collection_values(label: &str, arrays: &[Array; MEMBERS]) {
    for (member, array) in arrays.iter().enumerate() {
        let storage = array.as_slice();
        assert_eq!(
            storage.len(),
            MEMBER_ELEMENTS,
            "{label}: member {member} element count"
        );
        for x in 0..SPATIAL[0] {
            for y in 0..SPATIAL[1] {
                assert_complex_bits(
                    storage[physical_offset(0, x, y)],
                    value_at(member, x, y),
                    label,
                    &format!("member {member} x={x} y={y}"),
                );
            }
        }
    }
}

fn member_views(arrays: &mut [Array; MEMBERS]) -> [ViewMut<'_>; MEMBERS] {
    let [first, second] = arrays;
    [first.view_mut(), second.view_mut()]
}

fn reset_collection(arrays: &mut [Array; MEMBERS]) {
    for array in arrays {
        reset_destination(array);
    }
}

fn reset_destination(destination: &mut PencilArray<Complex<f64>, 2, 2>) {
    let sentinel = Complex::new(
        f64::from_bits(0x7ff8_1234_5678_9abc),
        f64::from_bits(0xfff8_9876_5432_1abc),
    );
    destination.as_mut_slice().fill(sentinel);
}

fn write_big_endian_payload(path: &Path) {
    let mut bytes = Vec::with_capacity(PAYLOAD_BYTES);
    for e in 0..EXTRA {
        for y in 0..SPATIAL[1] {
            for x in 0..SPATIAL[0] {
                let value = value_at(e, x, y);
                bytes.extend_from_slice(&value.re.to_bits().to_be_bytes());
                bytes.extend_from_slice(&value.im.to_bits().to_be_bytes());
            }
        }
    }
    assert_eq!(bytes.len(), PAYLOAD_BYTES);
    std::fs::write(path, &bytes).expect("raw fixture");
}

// ---------------------------------------------------------------------------
// Non-self-inverse three-axis permutation (correctness, outside measurement)
// ---------------------------------------------------------------------------

fn three_axis_permutation_case(world: &mpi::topology::SimpleCommunicator, directory: &Path) {
    let topology = MpiTopology::<2>::new(world, [1, 1]).expect("3-axis topology");
    let extra = ExtraShape::new([2]).expect("extra shape");

    let writer_pencil =
        Pencil::<3, 2>::new(topology.clone(), [2, 3, 5], [0, 1]).expect("writer pencil");
    let mut source =
        PencilArray::from_elem(writer_pencil, extra.clone(), -1i32).expect("writer array");
    assert_eq!(source.as_slice().len(), 60);
    for e in 0..2 {
        for x in 0..2 {
            for y in 0..3 {
                for z in 0..5 {
                    let offset = x + 2 * (y + 3 * (z + 5 * e));
                    source.as_mut_slice()[offset] = oracle(e, x, y, z);
                }
            }
        }
    }

    let path = directory.join("three-axis.pio");
    write_mpi(&path, source.view()).expect("3-axis write");

    let reader_pencil = Pencil::<3, 2>::new_permuted(
        topology,
        [2, 3, 5],
        [0, 1],
        AxisPermutation::new([1, 2, 0]).expect("reader permutation"),
    )
    .expect("reader pencil");
    let mut destination =
        PencilArray::from_elem(reader_pencil, extra, -777i32).expect("reader array");
    read_mpi(&path, destination.view_mut()).expect("3-axis read");

    let storage = destination.as_slice();
    assert_eq!(storage.len(), 60, "reader physical length");
    let mut covered = vec![false; storage.len()];
    for e in 0..2 {
        for x in 0..2 {
            for y in 0..3 {
                for z in 0..5 {
                    // Reader memory shape is [y, z, x, extra].
                    let offset = y + 3 * (z + 5 * (x + 2 * e));
                    assert_eq!(
                        storage[offset],
                        oracle(e, x, y, z),
                        "three-axis value at e={e} x={x} y={y} z={z}"
                    );
                    assert!(
                        !covered[offset],
                        "three-axis offset {offset} must be unique"
                    );
                    covered[offset] = true;
                }
            }
        }
    }
    assert!(
        covered.iter().all(|&seen| seen),
        "every offset must be covered"
    );
}

fn oracle(e: usize, x: usize, y: usize, z: usize) -> i32 {
    1000 * e as i32 + 100 * x as i32 + 10 * y as i32 + z as i32
}

// ---------------------------------------------------------------------------
// The memory test
// ---------------------------------------------------------------------------

fn measured<E: std::fmt::Debug>(
    samples: &mut Vec<Sample>,
    label: &'static str,
    operation: impl FnOnce() -> Result<(), E>,
) {
    let (result, sample) = measure(label, operation);
    match result {
        Ok(()) => samples.push(sample),
        Err(error) => panic!("{label} failed: Err({error:?})"),
    }
}

#[test]
fn staging_peak_is_one_payload() {
    let universe = mpi::initialize().expect("MPI must initialize once");
    let world = universe.world();
    let size = usize::try_from(world.size()).expect("rank count");
    assert_eq!(
        size, 1,
        "staging_memory measures whole-process Rust live bytes, so it requires \
         exactly one MPI rank; CI runs it with `mpiexec -n 1`"
    );

    allocator_self_check();

    let directory = owned_temp_dir(&world, "pencil-staging-memory");
    let topology = MpiTopology::<2>::new(&world, [1, 1]).expect("topology");
    let comm = topology.communicator();
    let extra = ExtraShape::new([EXTRA]).expect("extra shape");

    // Writer fixture: identity permutation, and one rank means local == global.
    let writer_pencil =
        Pencil::<2, 2>::new(topology.clone(), SPATIAL, [0, 1]).expect("writer pencil");
    let mut source = PencilArray::from_elem(writer_pencil, extra.clone(), Complex::new(-1.0, -1.0))
        .expect("writer array");
    assert_eq!(source.as_slice().len(), ELEMENTS);
    for e in 0..EXTRA {
        for x in 0..SPATIAL[0] {
            for y in 0..SPATIAL[1] {
                source.as_mut_slice()[identity_offset(e, x, y)] = value_at(e, x, y);
            }
        }
    }

    // The chunked format stores each rank's physical slice order and the reader
    // must use the identical layout, so this destination keeps `[0, 1]` while
    // the permuted one below is what the other decoders have to undo.
    let mut chunked_destination = PencilArray::from_elem(
        Pencil::<2, 2>::new(topology.clone(), SPATIAL, [0, 1]).expect("chunked reader pencil"),
        extra.clone(),
        Complex::new(-1.0, -1.0),
    )
    .expect("chunked destination");
    assert_eq!(chunked_destination.as_slice().len(), ELEMENTS);

    // Destination: the spatial axes are swapped in memory, so `[1, 0]` is what
    // the decoder has to undo.
    let reader_pencil = Pencil::<2, 2>::new_permuted(
        topology.clone(),
        SPATIAL,
        [0, 1],
        AxisPermutation::new([1, 0]).expect("reader permutation"),
    )
    .expect("reader pencil");
    let mut destination = PencilArray::from_elem(reader_pencil, extra, Complex::new(-1.0, -1.0))
        .expect("destination");
    assert_eq!(destination.as_slice().len(), ELEMENTS);

    // Every fixture, the destination and the open sessions exist before the
    // first baseline is taken.
    let mpi_path = directory.join("staging.pio");
    write_mpi(&mpi_path, source.view()).expect("MPI fixture");

    let raw_path = directory.join("staging.raw");
    write_big_endian_payload(&raw_path);

    let named_path = directory.join("staging-named.pio");
    write_mpi_named(&named_path, "large", source.view()).expect("named MPI fixture");

    let options = MpiIoOptions::default();
    let chunked_path = directory.join("staging-chunked.pio");
    write_mpi_chunked(&chunked_path, source.view(), &options).expect("chunked MPI fixture");

    let session_path = directory.join("staging-session.pio");
    let mut mpi_session =
        MpiFileSession::create(comm, &session_path, &options).expect("MPI session");
    mpi_session
        .write_named("large", source.view())
        .expect("session MPI fixture");

    // Collection fixtures: two members whose combined payload is one P, read
    // through a permuted destination.
    let member_extra = ExtraShape::new([1]).expect("member extra shape");
    let make_collection = |pencil: &Arc<Pencil<2, 2>>| -> [Array; MEMBERS] {
        std::array::from_fn(|_| {
            Array::from_elem(
                Arc::clone(pencil),
                member_extra.clone(),
                Complex::new(-1.0, -1.0),
            )
            .expect("collection array")
        })
    };
    let mut collection_sources = make_collection(source.pencil());
    let mut collection_destinations = make_collection(destination.pencil());
    for (member, array) in collection_sources.iter_mut().enumerate() {
        for x in 0..SPATIAL[0] {
            for y in 0..SPATIAL[1] {
                array.as_mut_slice()[identity_offset(0, x, y)] = value_at(member, x, y);
            }
        }
    }
    assert_eq!(collection_sources[0].as_slice().len(), MEMBER_ELEMENTS);
    let col_views = [collection_sources[0].view(), collection_sources[1].view()];

    let collection_path = directory.join("staging-collection.pio");
    write_mpi_collection(&collection_path, comm, &col_views).expect("MPI collection fixture");

    let collection_options_path = directory.join("staging-collection-options.pio");
    write_mpi_collection_with_options(&collection_options_path, comm, &col_views, &options)
        .expect("option MPI collection fixture");

    let collection_named_path = directory.join("staging-collection-named.pio");
    write_mpi_named_collection(
        &collection_named_path,
        "members",
        comm,
        &col_views,
        &options,
    )
    .expect("named MPI collection fixture");

    #[cfg(feature = "parallel-hdf5")]
    let (
        hdf5_path,
        hdf5_read_options,
        mut hdf5_session,
        hdf5_collection_path,
        hdf5_collection_options_path,
        hdf5_collection_named_path,
    ) = {
        let h_path = directory.join("staging.h5");
        let h_write = Hdf5WriteOptions::default();
        write_hdf5(&h_path, source.view()).expect("HDF5 fixture");
        let mut h_sess = Hdf5FileSession::create(
            directory.join("staging-session.h5"),
            comm,
            &MpiIoOptions::default(),
        )
        .expect("HDF5 session");
        h_sess
            .write("large", source.view(), &h_write)
            .expect("session HDF5 fixture");
        let hc_path = directory.join("staging-collection.h5");
        write_hdf5_collection(&hc_path, comm, &col_views).expect("HDF5 collection fixture");
        let hco_path = directory.join("staging-collection-options.h5");
        write_hdf5_collection_with_options(&hco_path, comm, &col_views, &h_write)
            .expect("option HDF5 collection fixture");
        let hcn_path = directory.join("staging-collection-named.h5");
        write_hdf5_named_collection(&hcn_path, "members", comm, &col_views, &h_write)
            .expect("named HDF5 collection fixture");
        (
            h_path,
            Hdf5ReadOptions::default(),
            h_sess,
            hc_path,
            hco_path,
            hcn_path,
        )
    };

    let mut samples: Vec<Sample> = Vec::new();
    macro_rules! measure_single {
        ($sample:literal, $verify_label:literal, $dst:ident, $verify_fn:ident, $op:expr) => {{
            reset_destination(&mut $dst);
            measured(&mut samples, $sample, || $op);
            $verify_fn($verify_label, &$dst);
        }};
    }
    macro_rules! measure_collection {
        ($sample:literal, $verify_label:literal, |$views:ident| $op:expr) => {{
            reset_collection(&mut collection_destinations);
            measured(&mut samples, $sample, || {
                let mut $views = member_views(&mut collection_destinations);
                $op
            });
            verify_collection_values($verify_label, &collection_destinations);
        }};
    }

    let raw_options = RawReadOptions::default().byte_order(RawByteOrder::Big);
    measure_single!(
        "mpi_io",
        "read_mpi",
        destination,
        verify_values,
        read_mpi(&mpi_path, destination.view_mut())
    );
    measure_single!(
        "mpi_raw",
        "read_mpi_raw",
        destination,
        verify_values,
        read_mpi_raw(&raw_path, destination.view_mut(), raw_options)
    );
    measure_single!(
        "mpi_named",
        "read_mpi_named",
        destination,
        verify_values,
        read_mpi_named(&named_path, "large", destination.view_mut())
    );
    measure_single!(
        "mpi_session",
        "MpiFileSession::read_named",
        destination,
        verify_values,
        mpi_session.read_named("large", destination.view_mut())
    );
    measure_single!(
        "mpi_chunked",
        "read_mpi_chunked",
        chunked_destination,
        verify_identity_values,
        read_mpi_chunked(&chunked_path, chunked_destination.view_mut(), &options)
    );

    measure_collection!("mpi_collection", "read_mpi_collection", |v| {
        read_mpi_collection(&collection_path, comm, &mut v)
    });
    measure_collection!(
        "mpi_collection_options",
        "read_mpi_collection_with_options",
        |v| read_mpi_collection_with_options(&collection_options_path, comm, &mut v, &options)
    );
    measure_collection!("mpi_named_collection", "read_mpi_named_collection", |v| {
        read_mpi_named_collection(&collection_named_path, "members", comm, &mut v, &options)
    });

    #[cfg(feature = "parallel-hdf5")]
    {
        measure_single!(
            "hdf5",
            "read_hdf5",
            destination,
            verify_values,
            read_hdf5(&hdf5_path, destination.view_mut())
        );
        measure_single!(
            "hdf5_session",
            "Hdf5FileSession::read",
            destination,
            verify_values,
            hdf5_session.read("large", destination.view_mut(), &hdf5_read_options)
        );
        measure_collection!("hdf5_collection", "read_hdf5_collection", |v| {
            read_hdf5_collection(&hdf5_collection_path, comm, &mut v)
        });
        measure_collection!(
            "hdf5_collection_options",
            "read_hdf5_collection_with_options",
            |v| read_hdf5_collection_with_options(
                &hdf5_collection_options_path,
                comm,
                &mut v,
                &hdf5_read_options
            )
        );
        measure_collection!("hdf5_named_collection", "read_hdf5_named_collection", |v| {
            read_hdf5_named_collection(
                &hdf5_collection_named_path,
                "members",
                comm,
                &mut v,
                &hdf5_read_options,
            )
        });
    }

    // Sessions close only after every measured read has returned.
    mpi_session.close().expect("MPI session close");
    #[cfg(feature = "parallel-hdf5")]
    hdf5_session.close().expect("HDF5 session close");

    three_axis_permutation_case(&world, &directory);
    cleanup_owned_temp_dir(&world, &directory);

    // Reporting, the path-set check and the limit check all run outside the
    // measured windows.
    for sample in &samples {
        eprintln!(
            "staging_memory: {:<11} baseline={:>9} peak={:>9} increment={:>9} limit={:>9}",
            sample.path,
            sample.baseline,
            sample.peak,
            sample.increment(),
            LIMIT_BYTES,
        );
    }

    let mut measured: Vec<&str> = samples.iter().map(|sample| sample.path).collect();
    measured.sort_unstable();
    let mut expected = vec![
        "mpi_chunked",
        "mpi_collection",
        "mpi_collection_options",
        "mpi_io",
        "mpi_named",
        "mpi_named_collection",
        "mpi_raw",
        "mpi_session",
    ];
    #[cfg(feature = "parallel-hdf5")]
    expected.extend([
        "hdf5",
        "hdf5_collection",
        "hdf5_collection_options",
        "hdf5_named_collection",
        "hdf5_session",
    ]);
    expected.sort_unstable();
    assert_eq!(
        measured, expected,
        "every read path of this feature set must be measured exactly once"
    );

    let oversized: Vec<String> = samples
        .iter()
        .filter(|sample| sample.increment() > LIMIT_BYTES)
        .map(|sample| format!("{}={}", sample.path, sample.increment()))
        .collect();
    assert!(
        oversized.is_empty(),
        "reads keep more than one payload alive (limit {LIMIT_BYTES} bytes): {oversized:?}"
    );
}
