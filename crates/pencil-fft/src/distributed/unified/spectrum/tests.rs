use std::sync::Arc;

use mpi::topology::Communicator;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};

use super::*;
use crate::{DistributedLayout, FftnOptions, MpiFftError, MpiFftPlan, MpiFftRunOptions};

fn endpoint_plane_for_test(real_len: usize, k: usize) -> Option<usize> {
    let complex_len = real_len / 2 + 1;
    if k == 0 {
        Some(0)
    } else if real_len.is_multiple_of(2) && k == complex_len - 1 {
        Some(1)
    } else {
        None
    }
}

#[test]
fn endpoint_visit_matches_full_scan_for_owners_and_edge_shapes() {
    for (real_len, global_start, local_axis_len, stride, local_len, value_count) in [
        (5, 0, 3, 1, 3, 6), // odd: DC only, across two batches
        (6, 0, 2, 2, 4, 8), // even: DC owner, strided across two batches
        (6, 2, 2, 2, 4, 8), // even: Nyquist owner, strided across two batches
        (1, 0, 1, 1, 1, 2), // length one: DC only
        (6, 4, 0, 0, 0, 0), // rank with no reduced-axis elements
        (6, 0, 4, 1, 4, 0), // zero extra batches
    ] {
        let original: Vec<_> = (0..value_count)
            .map(|index| Complex::new(index as f64, index as f64 + 10.0))
            .collect();
        let mut actual = original.clone();
        let mut actual_visits = Vec::new();
        let layout = parse_boundary_endpoint_layout(
            original.len(),
            local_len,
            local_axis_len,
            global_start,
            stride,
            real_len,
        )
        .unwrap();
        for_each_boundary_endpoint_ref(
            &original,
            layout,
            local_len,
            global_start,
            stride,
            |offset, global_k, plane, value| {
                actual_visits.push((offset, global_k, plane));
                assert_eq!(value, &original[offset]);
                actual[offset].im = 0.0;
            },
        )
        .unwrap();

        let mut expected = original;
        let mut expected_visits = Vec::new();
        if local_len > 0 {
            for (offset, value) in expected.iter_mut().enumerate() {
                let local_offset = offset % local_len;
                let global_k = global_start + (local_offset / stride) % local_axis_len;
                if let Some(plane) = endpoint_plane_for_test(real_len, global_k) {
                    expected_visits.push((offset, global_k, plane));
                    value.im = 0.0;
                }
            }
        }
        assert_eq!(actual_visits, expected_visits, "real_len={real_len}");
        assert_eq!(actual, expected, "real_len={real_len}");
    }
}

#[test]
fn endpoint_chunks_bound_batch_statistics() {
    let chunk = ENDPOINT_BATCH_CHUNK;
    assert_eq!(chunk, 1024);
    for (batch_count, chunks, last) in [
        (0, 0, 0),
        (1, 1, 1),
        (chunk - 1, 1, chunk - 1),
        (chunk, 1, chunk),
        (chunk + 1, 2, 1),
        (2 * chunk + 1, 3, 1),
    ] {
        assert_eq!(endpoint_chunk_count(batch_count), chunks);
        if chunks > 0 {
            assert_eq!(endpoint_chunk_len(batch_count, 0), chunk.min(batch_count));
            assert_eq!(endpoint_chunk_len(batch_count, (chunks - 1) * chunk), last);
        }
    }
}

#[test]
#[ignore = "MPI must be initialized in a separate test process"]
fn endpoint_reductions_are_chunked() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let topology = MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    let chunk = ENDPOINT_BATCH_CHUNK;
    let run = MpiFftRunOptions::default();
    for n in [1, 6, 7] {
        for batches in [0, 1, chunk - 1, chunk, chunk + 1, 2 * chunk + 1] {
            let extra = ExtraShape::new([batches]).unwrap();
            let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
                Pencil::new_default(Arc::clone(&topology), [n, 4]).unwrap(),
                extra.clone(),
                &FftnOptions::default().axes(vec![0]),
                DistributedLayout::default(),
            )
            .unwrap();
            let clean = Complex::new(1.0e20, 0.0);
            let mut input =
                PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra.clone(), clean)
                    .unwrap();
            let mut output =
                PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra, -7.0).unwrap();
            let length = batches.min(chunk);
            for bad_slot in 0..3 {
                reset_endpoint_reduction_log();
                force_endpoint_allocation_failure(bad_slot);
                assert!(
                    matches!(plan.allocate_workspace(), Err(MpiFftError::Fft(FftError::AllocationFailed { required })) if required == length)
                );
                assert_eq!(endpoint_reduction_log().len(), bad_slot + 1);
            }
            reset_endpoint_reduction_log();
            let mut workspace = plan.allocate_workspace().unwrap();
            assert_eq!(
                endpoint_reduction_log(),
                [0, 1, 2].map(|slot| EndpointReductionEvent::Allocation { slot, length })
            );
            let mut expected = Vec::new();
            for start in (0..batches).step_by(chunk) {
                let elements = (batches - start).min(chunk) * 4;
                expected.push(EndpointReductionEvent::MaxReduction { elements });
                expected.push(EndpointReductionEvent::SumReduction { elements });
            }
            expected.push(EndpointReductionEvent::FinalAgreement);
            // A bad first chunk cannot let one rank exit early. Other planes and
            // batches have huge real parts that must not dilute the bad plane.
            for batch in (0..batches).step_by(chunk) {
                for (k, value) in [
                    (0, Complex::new(0.0, 1.0)),
                    (0, Complex::new(f64::NAN, 0.0)),
                    (0, Complex::new(0.0, f64::INFINITY)),
                    (n / 2, Complex::new(0.0, 1.0)),
                ] {
                    if k != 0 && n % 2 != 0 {
                        continue;
                    }
                    for row in 0..4 {
                        if let Some(bin) = input.get_global_mut(&[batch], [k, row]) {
                            *bin = value;
                        }
                    }
                    reset_endpoint_reduction_log();
                    assert!(matches!(
                        plan.inverse_into(&input, &mut output, &mut workspace, &run),
                        Err(MpiFftError::InvalidSpectrum)
                    ));
                    assert_eq!(endpoint_reduction_log(), expected);
                    assert!(output.as_slice().iter().all(|v| *v == -7.0));
                    input.as_mut_slice().fill(clean);
                }
            }
            if n > 1 && batches > 0 {
                let k = if n % 2 == 0 { 1 } else { n / 2 };
                if let Some(bin) = input.get_global_mut(&[batches - 1], [k, 0]) {
                    bin.im = 1.0e20;
                }
            }
            reset_endpoint_reduction_log();
            plan.inverse_into(&input, &mut output, &mut workspace, &run)
                .unwrap();
            assert_eq!(endpoint_reduction_log(), expected);
        }
    }
    // The L2 norm of four unit real contributions is exactly two. MAX alone
    // would reject the middle probe. Test both sides of the absolute bound too.
    let plan = MpiFftPlan::<f64, Complex<f64>, 2, 1>::rfftn(
        Pencil::new_default(topology, [2, 4]).unwrap(),
        ExtraShape::scalar(),
        &FftnOptions::default().axes(vec![0]),
        DistributedLayout::default(),
    )
    .unwrap();
    let mut workspace = plan.allocate_workspace().unwrap();
    let mut input = PencilArray::from_elem(
        Arc::clone(plan.output_pencil()),
        ExtraShape::scalar(),
        Complex::default(),
    )
    .unwrap();
    let mut output =
        PencilArray::from_elem(Arc::clone(plan.input_pencil()), ExtraShape::scalar(), 0.0).unwrap();
    for k in [0, 1] {
        for (re, bound) in [
            (1.0, 256.0 * f64::EPSILON),
            (0.0, 128.0 * f64::from_bits(1)),
        ] {
            input.as_mut_slice().fill(Complex::new(re, -0.0));
            for im in [bound.next_down(), bound, bound.next_up()] {
                if let Some(bin) = input.get_global_mut(&[], [k, 0]) {
                    bin.im = im;
                }
                let result = plan.inverse_into(&input, &mut output, &mut workspace, &run);
                if im <= bound {
                    result.unwrap();
                } else {
                    assert!(matches!(result, Err(MpiFftError::InvalidSpectrum)));
                }
            }
        }
    }
}
