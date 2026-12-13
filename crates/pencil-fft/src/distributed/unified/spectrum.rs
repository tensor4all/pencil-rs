//! Finite DC and even-length Nyquist planes, checked per extra-shape batch.

use crate::distributed::{FftError, collective_valid, initialized_vec};
use crate::{Complex, FftReal};
use mpi::collective::{CommunicatorCollectives, SystemOperation};

/// Extra-shape batches fused into one endpoint statistics reduction.
///
/// Each statistics buffer holds at most this many batches per rank, and
/// endpoint validation runs one MAX and one SUM reduction per chunk. For `B`
/// batches that is `2 * B.div_ceil(ENDPOINT_BATCH_CHUNK)` all-reduces instead
/// of two per batch.
const ENDPOINT_BATCH_CHUNK: usize = 1024;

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

fn endpoint_chunk_count(batch_count: usize) -> usize {
    batch_count.div_ceil(ENDPOINT_BATCH_CHUNK)
}

fn endpoint_chunk_len(batch_count: usize, chunk_start: usize) -> usize {
    (batch_count - chunk_start).min(ENDPOINT_BATCH_CHUNK)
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

/// Scratch for both reductions, allocated once with the real workspace.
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
        let Self {
            invalid,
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

            let visit_batch =
                |walk: &mut W, batch: usize, visit: &mut dyn FnMut(usize, Complex<R>)| {
                    let start = batch
                        .checked_mul(local_len)
                        .expect("validated boundary batch offset");
                    walk(&data[start..start + local_len], visit);
                };

            local.fill([0.0_f64; 4]);
            for (batch_max, batch) in local.iter_mut().zip(chunk_start..chunk_start + chunk) {
                visit_batch(&mut walk, batch, &mut |slot, value| {
                    let re = value.re.into();
                    let im = value.im.into();
                    if !re.is_finite() || !im.is_finite() {
                        *invalid = true;
                        return;
                    }
                    batch_max[slot] = batch_max[slot].max(re.abs().max(im.abs()));
                    batch_max[slot + 1] = batch_max[slot + 1].max(im.abs());
                });
            }
            #[cfg(test)]
            record_endpoint_reduction(EndpointReductionEvent::MaxReduction {
                elements: 4 * chunk,
            });
            communicator.all_reduce_into(
                local.as_flattened(),
                maxima.as_flattened_mut(),
                SystemOperation::max(),
            );

            local.fill([0.0_f64; 4]);
            for (batch, (local_sum, global_max)) in local.iter_mut().zip(maxima.iter()).enumerate()
            {
                visit_batch(&mut walk, chunk_start + batch, &mut |slot, value| {
                    let re = value.re.into();
                    let im = value.im.into();
                    if !re.is_finite() || !im.is_finite() {
                        return;
                    }
                    let scale = global_max[slot];
                    if scale != 0.0 && scale.is_finite() {
                        let normalized_re = re / scale;
                        let normalized_im = im / scale;
                        local_sum[slot] += normalized_re * normalized_re;
                        local_sum[slot + 1] += normalized_im * normalized_im;
                    }
                });
            }
            #[cfg(test)]
            record_endpoint_reduction(EndpointReductionEvent::SumReduction {
                elements: 4 * chunk,
            });
            communicator.all_reduce_into(
                local.as_flattened(),
                sums.as_flattened_mut(),
                SystemOperation::sum(),
            );

            for batch in 0..chunk {
                let global_max = maxima[batch];
                let global_sum = sums[batch];
                if global_max[..plane_count * 2]
                    .iter()
                    .any(|value| !value.is_finite())
                    || global_sum[..plane_count * 2]
                        .iter()
                        .any(|value| !value.is_finite())
                    || !relative.is_finite()
                    || !absolute.is_finite()
                {
                    *invalid = true;
                }
                for plane in 0..plane_count {
                    let slot = plane * 2;
                    let absolute_ok = global_max[slot + 1] <= absolute;
                    let relative_ok =
                        global_sum[slot + 1].sqrt() <= relative * global_sum[slot].sqrt();
                    if !(absolute_ok || relative_ok) {
                        *invalid = true;
                    }
                }
            }
        }
    }

    /// Returns whether every rank accepted the spectrum.
    pub(super) fn accepted<C: CommunicatorCollectives>(&self, communicator: &C) -> bool {
        #[cfg(test)]
        record_endpoint_reduction(EndpointReductionEvent::FinalAgreement);
        collective_valid(communicator, !self.invalid)
    }
}

struct BoundaryEndpointLayout {
    complex_len: usize,
    axis_end: usize,
    line_block: usize,
    outer_count: usize,
    batch_count: usize,
    plane_count: usize,
}

fn parse_boundary_endpoint_layout(
    values_len: usize,
    local_len: usize,
    local_axis_len: usize,
    global_axis_start: usize,
    stride: usize,
    real_len: usize,
) -> Result<Option<BoundaryEndpointLayout>, FftError> {
    if values_len == 0 {
        return Ok(None);
    }
    if local_len == 0
        || local_axis_len == 0
        || stride == 0
        || real_len == 0
        || !values_len.is_multiple_of(local_len)
    {
        return Err(FftError::PreparationFailed);
    }
    let complex_len = real_len / 2 + 1;
    let axis_end = global_axis_start
        .checked_add(local_axis_len)
        .ok_or(FftError::PreparationFailed)?;
    let line_block = local_axis_len
        .checked_mul(stride)
        .ok_or(FftError::PreparationFailed)?;
    if axis_end > complex_len || line_block == 0 || !local_len.is_multiple_of(line_block) {
        return Err(FftError::PreparationFailed);
    }
    Ok(Some(BoundaryEndpointLayout {
        complex_len,
        axis_end,
        line_block,
        outer_count: local_len / line_block,
        batch_count: values_len / local_len,
        plane_count: if real_len.is_multiple_of(2) { 2 } else { 1 },
    }))
}

pub(super) fn validate_boundary_endpoint_layout(
    values_len: usize,
    local_len: usize,
    local_axis_len: usize,
    global_axis_start: usize,
    stride: usize,
    real_len: usize,
) -> Result<(), FftError> {
    parse_boundary_endpoint_layout(
        values_len,
        local_len,
        local_axis_len,
        global_axis_start,
        stride,
        real_len,
    )
    .map(|_| ())
}

fn for_each_boundary_endpoint_offset(
    values_len: usize,
    local_len: usize,
    local_axis_len: usize,
    global_axis_start: usize,
    stride: usize,
    real_len: usize,
    mut visit: impl FnMut(usize, usize, usize),
) -> Result<(), FftError> {
    let Some(layout) = parse_boundary_endpoint_layout(
        values_len,
        local_len,
        local_axis_len,
        global_axis_start,
        stride,
        real_len,
    )?
    else {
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
                        .filter(|&offset| offset < values_len)
                        .ok_or(FftError::PreparationFailed)?;
                    visit(offset, k, plane);
                }
            }
        }
    }
    Ok(())
}

pub(super) fn for_each_boundary_endpoint_ref<R: FftReal>(
    values: &[Complex<R>],
    local_len: usize,
    local_axis_len: usize,
    global_axis_start: usize,
    stride: usize,
    real_len: usize,
    mut visit: impl FnMut(usize, usize, usize, &Complex<R>),
) -> Result<(), FftError> {
    for_each_boundary_endpoint_offset(
        values.len(),
        local_len,
        local_axis_len,
        global_axis_start,
        stride,
        real_len,
        |offset, k, plane| visit(offset, k, plane, &values[offset]),
    )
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
