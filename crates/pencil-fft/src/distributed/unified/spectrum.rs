//! Finite DC and even-length Nyquist planes, checked per extra-shape batch.

use crate::distributed::{FftError, collective_valid, initialized_vec};
use crate::route_kernel::{
    self, BoundaryEndpointLayoutKernel, ENDPOINT_BATCH_CHUNK, endpoint_chunk_count,
};
use crate::{Complex, FftReal};
use mpi::collective::{CommunicatorCollectives, SystemOperation};

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndpointReductionEvent {
    Allocation { slot: usize, length: usize },
    MaxReduction { elements: usize },
    SumReduction { elements: usize },
    FinalAgreement,
}

#[cfg(test)]
thread_local! {
    static ENDPOINT_REDUCTION_LOG: std::cell::RefCell<Vec<EndpointReductionEvent>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static ENDPOINT_ALLOCATION_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn record_endpoint_reduction(event: EndpointReductionEvent) {
    ENDPOINT_REDUCTION_LOG.with(|log| log.borrow_mut().push(event));
}

#[cfg(test)]
fn endpoint_reduction_log() -> Vec<EndpointReductionEvent> {
    ENDPOINT_REDUCTION_LOG.with(|log| log.borrow().clone())
}

#[cfg(test)]
fn reset_endpoint_reduction_log() {
    ENDPOINT_REDUCTION_LOG.with(|log| log.borrow_mut().clear());
    ENDPOINT_ALLOCATION_FAILURE.with(|failure| failure.set(None));
}

#[cfg(test)]
fn force_endpoint_allocation_failure(slot: usize) {
    ENDPOINT_ALLOCATION_FAILURE.with(|failure| failure.set(Some(slot)));
}

fn endpoint_chunk_len(batch_count: usize, chunk_start: usize) -> usize {
    let Ok(len) = route_kernel::endpoint_chunk_len(batch_count, chunk_start) else {
        unreachable!("validated chunk_start <= batch_count")
    };
    len
}

/// Allocate local statistics, global maxima, and global sums before execution.
fn endpoint_chunk_buffers(length: usize) -> Result<[Vec<[f64; 4]>; 3], FftError> {
    let mut buffers: [Vec<[f64; 4]>; 3] = std::array::from_fn(|_| Vec::new());
    for (slot, buffer) in buffers.iter_mut().enumerate() {
        #[cfg(test)]
        {
            record_endpoint_reduction(EndpointReductionEvent::Allocation { slot, length });
            let failure = ENDPOINT_ALLOCATION_FAILURE.with(std::cell::Cell::get);
            if failure == Some(slot) {
                return Err(FftError::AllocationFailed { required: length });
            }
        }
        #[cfg(not(test))]
        let _ = slot;
        *buffer = initialized_vec(length, [0.0_f64; 4])?;
    }
    Ok(buffers)
}

fn fill_chunk_stats<R: FftReal, W: FnMut(&[Complex<R>], &mut dyn FnMut(usize, Complex<R>))>(
    data: &[Complex<R>],
    local_len: usize,
    chunk_start: usize,
    local: &mut [[f64; 4]],
    walk: &mut W,
    bad: &mut bool,
    mut on_point: impl FnMut(usize, &mut [f64; 4], usize, f64, f64),
) {
    local.fill([0.0_f64; 4]);
    for (offset, dst) in local.iter_mut().enumerate() {
        let start = (chunk_start + offset)
            .checked_mul(local_len)
            .expect("validated boundary batch offset");
        walk(&data[start..start + local_len], &mut |slot, value| {
            let (re, im): (f64, f64) = (value.re.into(), value.im.into());
            if re.is_finite() && im.is_finite() {
                on_point(offset, dst, slot, re, im);
            } else {
                *bad = true;
            }
        });
    }
}
pub(super) struct EndpointStatistics {
    plane_count: usize,
    relative: f64,
    absolute: f64,
    invalid: bool,
    local: Vec<[f64; 4]>,
    maxima: Vec<[f64; 4]>,
    sums: Vec<[f64; 4]>,
}

impl EndpointStatistics {
    /// Allocates every chunk buffer before the first collective call.
    pub(super) fn new(
        batch_count: usize,
        plane_count: usize,
        relative: f64,
        absolute: f64,
    ) -> Result<Self, FftError> {
        let [local, maxima, sums] = endpoint_chunk_buffers(batch_count.min(ENDPOINT_BATCH_CHUNK))?;
        Ok(Self {
            plane_count,
            relative,
            absolute,
            invalid: false,
            local,
            maxima,
            sums,
        })
    }

    /// Reduces and checks every statistics chunk of one boundary.
    ///
    /// `walk` visits one batch and reports each constrained endpoint as
    /// `(2 * plane, value)` through its visitor. Every chunk runs the MAX reduction, the
    /// scaled-square SUM reduction, and the acceptance check on every rank, and
    /// a local numeric failure only marks the result invalid.
    pub(super) fn reduce_chunks<C, R, W>(
        &mut self,
        communicator: &C,
        batch_count: usize,
        data: &[Complex<R>],
        local_len: usize,
        mut walk: W,
    ) where
        C: CommunicatorCollectives,
        R: FftReal,
        W: FnMut(&[Complex<R>], &mut dyn FnMut(usize, Complex<R>)),
    {
        self.invalid = false;
        let plane_count = self.plane_count;
        let relative = self.relative;
        let absolute = self.absolute;
        let mut bad = false;
        let Self {
            local: local_stats,
            maxima: global_maxima,
            sums: global_sums,
            ..
        } = self;
        for chunk_index in 0..endpoint_chunk_count(batch_count) {
            let chunk_start = chunk_index * ENDPOINT_BATCH_CHUNK;
            let chunk = endpoint_chunk_len(batch_count, chunk_start);
            let local = &mut local_stats[..chunk];
            let maxima = &mut global_maxima[..chunk];
            let sums = &mut global_sums[..chunk];

            fill_chunk_stats(
                data,
                local_len,
                chunk_start,
                local,
                &mut walk,
                &mut bad,
                |_, batch_max, slot, re, im| {
                    batch_max[slot] = batch_max[slot].max(re.abs().max(im.abs()));
                    batch_max[slot + 1] = batch_max[slot + 1].max(im.abs());
                },
            );
            #[cfg(test)]
            record_endpoint_reduction(EndpointReductionEvent::MaxReduction {
                elements: 4 * chunk,
            });
            communicator.all_reduce_into(
                local.as_flattened(),
                maxima.as_flattened_mut(),
                SystemOperation::max(),
            );

            fill_chunk_stats(
                data,
                local_len,
                chunk_start,
                local,
                &mut walk,
                &mut bad,
                |batch, local_sum, slot, re, im| {
                    let scale = maxima[batch][slot];
                    if scale != 0.0 && scale.is_finite() {
                        let (nr, ni) = (re / scale, im / scale);
                        local_sum[slot] += nr * nr;
                        local_sum[slot + 1] += ni * ni;
                    }
                },
            );
            #[cfg(test)]
            record_endpoint_reduction(EndpointReductionEvent::SumReduction {
                elements: 4 * chunk,
            });
            communicator.all_reduce_into(
                local.as_flattened(),
                sums.as_flattened_mut(),
                SystemOperation::sum(),
            );

            for (gmax, gsum) in maxima.iter().zip(sums.iter()) {
                let finite = gmax[..plane_count * 2]
                    .iter()
                    .chain(&gsum[..plane_count * 2])
                    .all(|v| v.is_finite())
                    && relative.is_finite()
                    && absolute.is_finite();
                let ok = (0..plane_count).all(|plane| {
                    let slot = plane * 2;
                    gmax[slot + 1] <= absolute
                        || gsum[slot + 1].sqrt() <= relative * gsum[slot].sqrt()
                });
                if !(finite && ok) {
                    bad = true;
                }
            }
        }
        self.invalid |= bad;
    }

    /// Returns whether every rank accepted the spectrum.
    pub(super) fn accepted<C: CommunicatorCollectives>(&self, communicator: &C) -> bool {
        #[cfg(test)]
        record_endpoint_reduction(EndpointReductionEvent::FinalAgreement);
        collective_valid(communicator, !self.invalid)
    }
}

pub(super) fn parse_boundary_endpoint_layout(
    values_len: usize,
    local_len: usize,
    local_axis_len: usize,
    global_axis_start: usize,
    stride: usize,
    real_len: usize,
) -> Result<Option<BoundaryEndpointLayoutKernel>, FftError> {
    route_kernel::parse_boundary_endpoint_layout(
        values_len,
        local_len,
        local_axis_len,
        global_axis_start,
        stride,
        real_len,
    )
    .map_err(|_| FftError::PreparationFailed)
}

pub(super) fn for_each_boundary_endpoint_ref<R: FftReal>(
    values: &[Complex<R>],
    layout: Option<&BoundaryEndpointLayoutKernel>,
    local_len: usize,
    global_axis_start: usize,
    stride: usize,
    mut visit: impl FnMut(usize, usize, usize, &Complex<R>),
) -> Result<(), FftError> {
    let Some(layout) = layout else {
        return Ok(());
    };
    for batch in 0..layout.batch_count {
        let batch_base = batch
            .checked_mul(local_len)
            .ok_or(FftError::PreparationFailed)?;
        for outer in 0..layout.outer_count {
            let outer_base = outer
                .checked_mul(layout.line_block)
                .and_then(|offset| batch_base.checked_add(offset))
                .ok_or(FftError::PreparationFailed)?;
            for plane in 0..layout.plane_count {
                let k = if plane == 0 {
                    0
                } else {
                    layout.complex_len - 1
                };
                if k < global_axis_start || k >= layout.axis_end {
                    continue;
                }
                let plane_base = (k - global_axis_start)
                    .checked_mul(stride)
                    .and_then(|offset| outer_base.checked_add(offset))
                    .ok_or(FftError::PreparationFailed)?;
                for inner in 0..stride {
                    let offset = plane_base
                        .checked_add(inner)
                        .filter(|&offset| offset < values.len())
                        .ok_or(FftError::PreparationFailed)?;
                    visit(offset, k, plane, &values[offset]);
                }
            }
        }
    }
    Ok(())
}

/// The relative and the normalized absolute endpoint tolerances of a C2R
/// boundary whose transverse inverse stages have `depth`.
///
/// The absolute tolerance holds for a normalized transverse inverse; an
/// unnormalized one scales it by the transverse length product.
pub(super) fn endpoint_tolerances<R: FftReal>(depth: f64) -> (f64, f64) {
    let (epsilon, smallest) = if size_of::<R>() == size_of::<f32>() {
        (f64::from(f32::EPSILON), f64::from(f32::from_bits(1)))
    } else {
        (f64::EPSILON, f64::from_bits(1))
    };
    (128.0 * epsilon * depth, 128.0 * smallest * depth)
}

pub(super) fn normalization_depth<const N: usize>(
    shape: [usize; N],
    selection: [bool; N],
    reduction_axis: usize,
) -> f64 {
    let mut depth = 1.0_f64;
    for (axis, length) in shape.into_iter().enumerate() {
        if axis != reduction_axis && selection[axis] && length > 1 {
            depth += (usize::BITS - (length - 1).leading_zeros()) as f64;
        }
    }
    depth
}

#[cfg(test)]
mod tests;
