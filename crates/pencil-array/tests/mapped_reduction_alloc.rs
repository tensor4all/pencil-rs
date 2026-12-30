#[path = "support/alloc.rs"]
mod alloc;
#[path = "support/alloc_tls_stats.rs"]
mod alloc_tls_stats;
#[path = "support/mpi_check.rs"]
mod mpi_check;

use std::cell::Cell;
use std::hint::black_box;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::sync::Arc;

use alloc_tls_stats::{InjectionMode, Stats, TlsStats, measure, with_injection};
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::{CartesianCommunicator, Communicator};
use mpi_check::check_all;
use pencil_array::{
    AxisPermutation, CollectiveError, ExtraShape, MpiTopology, Pencil, PencilArray,
    PencilArrayView, global_sum, max_by, max_many_by, min_by, min_many_by, norm_by, norm_many_by,
    sum_by, sum_many_by, zip_norm_by, zip_sum_by,
};

#[global_allocator]
static ALLOCATOR: alloc::CountingAllocator<TlsStats> = alloc::CountingAllocator(PhantomData);

fn agree_failures(communicator: &CartesianCommunicator, failures: &[String]) {
    let local_failed = i32::from(!failures.is_empty());
    let mut any_failed = 0i32;
    communicator.all_reduce_into(&local_failed, &mut any_failed, SystemOperation::max());
    assert_eq!(
        any_failed,
        0,
        "rank {} failures:\n{}",
        communicator.rank(),
        failures.join("\n")
    );
}

// Each call reserves partials with exactly P * size_of::<i32>() bytes and i32
// alignment; Observe verifies that this request matches only the partials
// reservation.
fn exercise_integer_partial_failure(
    communicator: &CartesianCommunicator,
    rank: usize,
    size: usize,
    failing_rank: usize,
    local_output: usize,
    mut run: impl FnMut(&Cell<usize>) -> Result<i32, CollectiveError>,
) {
    let bytes = size * size_of::<i32>();
    let align = align_of::<i32>();

    // Observe: exactly one allocation request matches the partials vector.
    let calls = Cell::new(0usize);
    let (result, matched, _failed) =
        with_injection(InjectionMode::Observe, bytes, align, || run(&calls));
    check_all(
        communicator,
        result == Ok(3) && calls.get() == local_output && matched == 1,
    );

    // Fail: only the designated rank fails its local partials reservation.
    let calls = Cell::new(0usize);
    let mode = if rank == failing_rank {
        InjectionMode::Fail
    } else {
        InjectionMode::Observe
    };
    let (result, _matched, failed) = with_injection(mode, bytes, align, || run(&calls));
    let local_ok = calls.get() == 0
        && if rank == failing_rank {
            result == Err(CollectiveError::AllocationFailed { elements: size }) && failed == 1
        } else {
            result == Err(CollectiveError::CollectivePreconditionFailed) && failed == 0
        };
    check_all(communicator, local_ok);

    // Retry without injection recovers the collective sequence.
    let calls = Cell::new(0usize);
    let result = run(&calls);
    check_all(communicator, result == Ok(3) && calls.get() == local_output);
}

// A `global_sum` descriptor holds two `u32` halves for each of its 14 + 2N + 2M + extra-rank words
// plus the bytes of two `i64` names and the callback name `()`.
fn descriptor_bytes(n: usize, extra_rank: usize) -> usize {
    let words = 14
        + 2 * n
        + 2
        + extra_rank
        + 2 * std::any::type_name::<i64>().len()
        + std::any::type_name::<()>().len();
    2 * words * size_of::<u32>()
}

// Rank 0 differs in one header word only: `N`, with the extra rank keeping the descriptor length,
// or the descriptor length. The header mismatch returns before any rank reserves its descriptor,
// which would fail here. An agreed control fails exactly that reservation, so a drift of
// `descriptor_bytes` from the wire format cannot make the mismatch cases pass vacuously.
fn header_mismatch_precedes_descriptor(
    topology: &Arc<MpiTopology<1>>,
    rank: usize,
    size: usize,
) -> Vec<String> {
    let line = Pencil::<1, 1>::new(Arc::clone(topology), [3], [0]).unwrap();
    let plane = Pencil::<2, 1>::new(Arc::clone(topology), [3, 2], [0]).unwrap();
    let array = |p: &Arc<Pencil<1, 1>>, dims: &[usize]| {
        PencilArray::from_elem(Arc::clone(p), ExtraShape::new(dims).unwrap(), 1_i64).unwrap()
    };
    let (scalar, square, row) = (array(&line, &[]), array(&line, &[1, 1]), array(&line, &[1]));
    let plane_scalar =
        PencilArray::from_elem(Arc::clone(&plane), ExtraShape::scalar(), 1_i64).unwrap();
    let mut failures = Vec::new();
    let (result, matched, failed) = with_injection(
        InjectionMode::Fail,
        descriptor_bytes(1, 0),
        align_of::<u32>(),
        || global_sum(&scalar.view()),
    );
    if result != Err(CollectiveError::PreparationFailed) || (matched, failed) != (1, 1) {
        failures.push(format!(
            "agreed control: {result:?}, {matched} matched, {failed} failed reservations"
        ));
    }
    if size == 1 {
        return failures;
    }
    let mut check = |case: &str, bytes: usize, run: &dyn Fn() -> Result<i64, CollectiveError>| {
        let (result, _, failed) =
            with_injection(InjectionMode::Fail, bytes, align_of::<u32>(), run);
        if result != Err(CollectiveError::CollectiveDescriptorMismatch) || failed != 0 {
            failures.push(format!("{case}: {result:?}, {failed} failed reservations"));
        }
    };
    if rank == 0 {
        check("N word", descriptor_bytes(2, 0), &|| {
            global_sum(&plane_scalar.view())
        });
        check("length word", descriptor_bytes(1, 1), &|| {
            global_sum(&row.view())
        });
    } else {
        check("N word", descriptor_bytes(1, 2), &|| {
            global_sum(&square.view())
        });
        check("length word", descriptor_bytes(1, 0), &|| {
            global_sum(&scalar.view())
        });
    }
    failures
}

fn grows_with_input(small: Stats, large: Stats) -> bool {
    large.total_bytes > small.total_bytes || large.max_request_bytes > small.max_request_bytes
}

fn staging_stats(n: usize) -> (bool, Stats) {
    let ((reserved, len), stats) = measure(|| {
        let mut values = Vec::<f64>::new();
        let reserved = values.try_reserve_exact(n).is_ok();
        if reserved {
            for index in 0..n {
                values.push(index as f64);
            }
        }
        black_box(&values);
        (reserved, values.len())
    });
    (reserved && len == n, stats)
}

fn positive_control_and_view_lookup_failures(
    topology: &Arc<MpiTopology<1>>,
    size: usize,
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut check_control = |label: &str, min_bytes: usize, hit: fn(Stats) -> usize, op: fn()| {
        let ((), stats) = measure(op);
        if hit(stats) == 0 || stats.total_bytes < min_bytes || stats.max_request_bytes < min_bytes {
            failures.push(format!("{label} positive control: {stats:?}"));
        }
    };
    check_control(
        "alloc",
        64,
        |s| s.alloc,
        || {
            black_box(&Vec::<u8>::with_capacity(64));
        },
    );
    check_control(
        "alloc_zeroed",
        4096,
        |s| s.alloc_zeroed,
        || {
            black_box(&vec![0u8; 4096]);
        },
    );
    check_control(
        "realloc",
        4096,
        |s| s.realloc,
        || {
            let mut buffer = Vec::<u8>::with_capacity(1);
            buffer.reserve(4096);
            black_box(&buffer);
        },
    );

    let (small_ok, small) = staging_stats(4096);
    let (large_ok, large) = staging_stats(65536);
    if !small_ok || !large_ok {
        failures.push(format!(
            "staging positive control reservation failed: small={small_ok} large={large_ok}"
        ));
    } else if !grows_with_input(small, large) {
        failures.push(format!(
            "staging positive control was not detected: small={small:?} large={large:?}"
        ));
    }

    let pencil = Pencil::<2, 1>::new_permuted(
        Arc::clone(topology),
        [2 * size, 3],
        [0],
        AxisPermutation::new([1, 0]).unwrap(),
    )
    .unwrap();
    let extra = ExtraShape::new([2]).unwrap();
    let x0 = pencil.local_ranges()[0].start;
    let mut storage = [0i64; 12];
    for e in 0..2usize {
        for x in 0..2usize {
            for y in 0..3usize {
                storage[e * 6 + y + 3 * x] = (100 * e + 10 * (x0 + x) + y) as i64;
            }
        }
    }
    let view = PencilArrayView::from_slice(&pencil, &extra, &storage).unwrap();
    let mut lookups_ok = view.get_local(&[], [0, 0]).is_none()
        && view.get_local(&[0, 0], [0, 0]).is_none()
        && view.get_local(&[2], [0, 0]).is_none()
        && view.get_local(&[0], [2, 0]).is_none()
        && view.get_local(&[0], [0, 3]).is_none()
        && view.get_global(&[0], [2 * size, 0]).is_none()
        && (x0 == 0 || view.get_global(&[0], [x0 - 1, 0]).is_none());
    for e in 0..2usize {
        for x in 0..2usize {
            for y in 0..3usize {
                let expected = (100 * e + 10 * (x0 + x) + y) as i64;
                lookups_ok &= view.get_local(&[e], [x, y]) == Some(&expected)
                    && view.get_global(&[e], [x0 + x, y]) == Some(&expected);
            }
        }
    }
    let ((), access_stats) = measure(|| {
        for e in 0..2usize {
            for x in 0..2usize {
                for y in 0..3usize {
                    black_box(view.get_local(&[e], [x, y]));
                    black_box(view.get_global(&[e], [x0 + x, y]));
                }
            }
        }
    });
    if (
        access_stats.alloc,
        access_stats.alloc_zeroed,
        access_stats.realloc,
    ) != (0, 0, 0)
    {
        failures.push(format!("#118: view lookups allocated: {access_stats:?}"));
    }
    if !lookups_ok {
        failures.push("#118: local/global bounds and value lookups changed".to_string());
    }

    failures
}

struct Inputs {
    x: PencilArray<f64, 1, 1>,
    y: PencilArray<f64, 1, 1>,
    xi: PencilArray<i64, 1, 1>,
    yi: PencilArray<i64, 1, 1>,
}

fn build_inputs(
    topology: &Arc<MpiTopology<1>>,
    size: usize,
    n: usize,
) -> (Arc<Pencil<1, 1>>, Inputs) {
    let pencil = Pencil::<1, 1>::new(Arc::clone(topology), [size * n], [0]).unwrap();
    let inputs = Inputs {
        x: PencilArray::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 1.0_f64).unwrap(),
        y: PencilArray::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 1.0_f64).unwrap(),
        xi: PencilArray::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 1_i64).unwrap(),
        yi: PencilArray::from_elem(Arc::clone(&pencil), ExtraShape::scalar(), 1_i64).unwrap(),
    };
    (pencil, inputs)
}

struct CallResult {
    name: &'static str,
    values_ok: bool,
    stats: [Stats; 2],
}

fn run_twice<R>(
    mut operation: impl FnMut(&Cell<usize>) -> R,
    mut check: impl FnMut(&R, usize) -> bool,
) -> (bool, [Stats; 2]) {
    let mut values_ok = true;
    let mut stats = [Stats::ZERO; 2];
    for entry in &mut stats {
        let calls = Cell::new(0usize);
        let (result, measured) = measure(|| operation(&calls));
        values_ok &= check(&result, calls.get());
        *entry = measured;
    }
    (values_ok, stats)
}

fn bump(calls: &Cell<usize>) {
    calls.set(calls.get() + 1);
}

fn push_call<R>(
    results: &mut Vec<CallResult>,
    name: &'static str,
    operation: impl FnMut(&Cell<usize>) -> R,
    check: impl FnMut(&R, usize) -> bool,
) {
    let (values_ok, stats) = run_twice(operation, check);
    results.push(CallResult {
        name,
        values_ok,
        stats,
    });
}

fn run_calls(
    communicator: &CartesianCommunicator,
    size: usize,
    inputs: &Inputs,
) -> Vec<CallResult> {
    let (x, y, xi, yi) = (&inputs.x, &inputs.y, &inputs.xi, &inputs.yi);
    let n = x.len();
    let expected_sum = (size * n) as f64;
    let expected_norm = expected_sum.sqrt();
    let expected_integer_sum = (size * n) as i64;
    let norm_ok = |result: &Result<f64, CollectiveError>, calls: usize| {
        matches!(result, Ok(value) if (*value / expected_norm - 1.0).abs() < 1.0e-12) && calls == n
    };
    let eq_sum = |r: &Result<f64, CollectiveError>, c: usize| *r == Ok(expected_sum) && c == n;
    let eq_ext = |r: &Result<Option<f64>, CollectiveError>, c: usize| *r == Ok(Some(1.0)) && c == n;
    let eq_int =
        |r: &Result<i64, CollectiveError>, c: usize| *r == Ok(expected_integer_sum) && c == n;
    let mut results = Vec::with_capacity(13);

    macro_rules! add_single {
        ($name:literal, $func:ident, $arr:expr, $check:expr) => {
            push_call(
                &mut results,
                $name,
                |calls| {
                    $func(&$arr.view(), |v| {
                        bump(calls);
                        *v
                    })
                },
                $check,
            );
        };
    }
    macro_rules! add_zip {
        ($name:literal, $func:ident, $a:expr, $b:expr, $check:expr) => {
            push_call(
                &mut results,
                $name,
                |calls| {
                    $func(&$a.view(), &$b.view(), |l, r| {
                        bump(calls);
                        l * r
                    })
                },
                $check,
            );
        };
    }
    macro_rules! add_many {
        ($name:literal, $func:ident, $a:expr, $b:expr, $check:expr) => {
            push_call(
                &mut results,
                $name,
                |calls| {
                    $func(communicator, &[$a.view(), $b.view()], |vs| {
                        bump(calls);
                        vs[0] * vs[1]
                    })
                },
                $check,
            );
        };
    }

    add_single!("sum_by f64", sum_by, x, eq_sum);
    add_single!("norm_by f64", norm_by, x, norm_ok);
    add_single!("min_by f64", min_by, x, eq_ext);
    add_single!("max_by f64", max_by, x, eq_ext);
    add_zip!("zip_sum_by f64", zip_sum_by, x, y, eq_sum);
    add_zip!("zip_norm_by f64", zip_norm_by, x, y, norm_ok);
    add_many!("sum_many_by f64", sum_many_by, x, y, eq_sum);
    add_many!("norm_many_by f64", norm_many_by, x, y, norm_ok);
    add_many!("min_many_by f64", min_many_by, x, y, eq_ext);
    add_many!("max_many_by f64", max_many_by, x, y, eq_ext);
    add_single!("sum_by i64", sum_by, xi, eq_int);
    add_zip!("zip_sum_by i64", zip_sum_by, xi, yi, eq_int);
    add_many!("sum_many_by i64", sum_many_by, xi, yi, eq_int);

    results
}

fn allocation_failures(small: &[CallResult], large: &[CallResult]) -> Vec<String> {
    let mut failures = Vec::new();
    if small.len() != large.len() {
        failures.push(format!(
            "call count mismatch: n1={} n2={}",
            small.len(),
            large.len()
        ));
    }
    for (small_call, large_call) in small.iter().zip(large) {
        if small_call.name != large_call.name {
            failures.push(format!(
                "call name mismatch: {} vs {}",
                small_call.name, large_call.name
            ));
            continue;
        }
        if !small_call.values_ok || !large_call.values_ok {
            failures.push(format!(
                "{}: value or callback count check failed (n1 ok={}, n2 ok={})",
                small_call.name, small_call.values_ok, large_call.values_ok
            ));
        }
        for (run, label) in ["first", "second"].iter().enumerate() {
            let small_stats = small_call.stats[run];
            let large_stats = large_call.stats[run];
            if grows_with_input(small_stats, large_stats) {
                failures.push(format!(
                    "{} {}: n1 total={} max={}, n2 total={} max={}",
                    small_call.name,
                    label,
                    small_stats.total_bytes,
                    small_stats.max_request_bytes,
                    large_stats.total_bytes,
                    large_stats.max_request_bytes
                ));
            }
        }
    }
    failures
}

#[test]
fn mapped_reduction_alloc() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let world = universe.world();
    let size = usize::try_from(world.size()).unwrap();
    assert!(matches!(size, 1 | 4 | 6), "run with -n 1, -n 4, or -n 6");
    let rank = usize::try_from(world.rank()).unwrap();
    let topology = MpiTopology::<1>::new(&world, [size]).unwrap();
    let communicator = topology.communicator();

    // Three global points leave communicator rank zero empty for P = 4 and 6
    // under the floor partition, while P = 1 gives its only rank three points.
    let partial_pencil = Pencil::<1, 1>::new(Arc::clone(&topology), [3], [0]).unwrap();
    check_all(
        communicator,
        if size == 1 {
            partial_pencil.local_len() == 3
        } else {
            rank != 0 || partial_pencil.local_len() == 0
        },
    );

    let x =
        PencilArray::from_elem(Arc::clone(&partial_pencil), ExtraShape::scalar(), 1_i64).unwrap();
    let y =
        PencilArray::from_elem(Arc::clone(&partial_pencil), ExtraShape::scalar(), 1_i64).unwrap();
    let run_partial = |run: &mut dyn FnMut(&Cell<usize>) -> Result<i32, CollectiveError>| {
        exercise_integer_partial_failure(communicator, rank, size, 0, x.len(), run);
    };
    run_partial(&mut |calls| {
        sum_by(&x.view(), |v| {
            bump(calls);
            *v as i32
        })
    });
    run_partial(&mut |calls| {
        zip_sum_by(&x.view(), &y.view(), |l, _| {
            bump(calls);
            *l as i32
        })
    });
    run_partial(&mut |calls| {
        sum_many_by(communicator, &[x.view(), y.view()], |vs| {
            bump(calls);
            *vs[0] as i32
        })
    });
    eprintln!("STAGE ok: integer partial allocation injection rank={rank}");

    let headers = header_mismatch_precedes_descriptor(&topology, rank, size);
    agree_failures(communicator, &headers);
    eprintln!("STAGE ok: header mismatch precedes descriptor reservation rank={rank}");

    let controls = positive_control_and_view_lookup_failures(&topology, size);
    agree_failures(communicator, &controls);
    eprintln!("STAGE ok: positive controls rank={rank}");

    let (pencil_small, inputs_small) = build_inputs(&topology, size, 4096);
    let (pencil_large, inputs_large) = build_inputs(&topology, size, 65536);
    check_all(communicator, pencil_small.local_len() == 4096);
    check_all(communicator, pencil_large.local_len() == 65536);
    let small = run_calls(communicator, size, &inputs_small);
    let large = run_calls(communicator, size, &inputs_large);
    let failures = allocation_failures(&small, &large);
    agree_failures(communicator, &failures);
    eprintln!("STAGE ok: mapped reduction allocation growth rank={rank}");

    eprintln!("EXECUTED mapped reduction alloc rank={rank} size={size}");
}
