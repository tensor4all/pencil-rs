//! Bounded, disjoint column-major inputs and outputs for tenferro's R2R and DHT calls.

use super::same_type::StageBuffers;
use super::{FftError, Fold, LocalExec, MpiFftError, RunDirection, initialized_vec, map_backend};
use crate::R2rScalar;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, FftExecutor, R2rKind, R2rNorm, R2rOptions};
use tenferro_tensor::{Dest, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite};

const LANES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum R2rOp {
    R2r(R2rKind),
    Dht,
}

impl R2rOp {
    fn execute<T: TensorScalar>(
        self,
        fft: &mut FftExecutor,
        engine: &mut CpuEngine,
        norm: R2rNorm,
        n: usize,
        input: &[T],
        output: &mut [T],
    ) -> Result<(), MpiFftError> {
        let shape = [n, input.len() / n];
        let strides = [
            1,
            isize::try_from(n).map_err(|_| FftError::PreparationFailed)?,
        ];
        let view = TypedTensorView::from_slice(shape, strides, 0, input).map_err(map_backend)?;
        let target =
            TypedTensorViewMut::from_slice(shape, strides, 0, output).map_err(map_backend)?;
        let dest = Dest::overwrite(TypedTensorWrite::from_view(target).into_tensor_write());
        match self {
            Self::R2r(kind) => fft.r2r_into(
                &view,
                &R2rOptions::default().axis(0).kind(kind).norm(norm),
                engine,
                dest,
            ),
            Self::Dht => fft.dht_into(
                &view,
                &DhtOptions::default().axis(0).norm(norm),
                engine,
                dest,
            ),
        }
        .map_err(map_backend)
    }

    fn for_direction(self, direction: RunDirection) -> Self {
        match (self, direction) {
            (Self::R2r(kind), RunDirection::Inverse) => Self::R2r(kind.inverse_kind()),
            _ => self,
        }
    }
}

pub(super) struct R2rStages<T> {
    operations: Box<[R2rOp]>,
    norm: R2rNorm,
    input: Vec<T>,
    output: Vec<T>,
}

impl<T: R2rScalar + TensorScalar> R2rStages<T> {
    pub(super) fn prepare(
        exec: &LocalExec,
        stages: impl Iterator<Item = (Fold, R2rOp)> + Clone,
        norm: R2rNorm,
    ) -> Result<Self, MpiFftError> {
        let mut capacity = 0;
        let mut seed = None;
        for (fold, op) in stages.clone() {
            let n = fold.dims[1];
            let len = fold.len()?;
            if let R2rOp::R2r(kind) = op {
                kind.checked_logical_dft_len(n)
                    .ok_or(MpiFftError::InvalidShape)?;
                if n == 1 && len > 0 && !T::IS_COMPLEX {
                    seed = Some(op);
                }
            }
            capacity = capacity.max(n * (len / n).min(LANES));
        }
        let input = initialized_vec(capacity, T::zero())?;
        let mut output = initialized_vec(capacity, T::zero())?;
        exec.with(|fft, engine| {
            // FFTW uses one real scratch element for a length-one real lane.
            // The pinned CPU pool drops capacity one but reuses larger buffers.
            if let Some(op) = seed.filter(|_| engine.fft_provider().is_some()) {
                op.execute(fft, engine, norm, 2, &[T::zero(); 2], &mut [T::zero(); 2])?;
            }
            for (fold, op) in stages.clone() {
                let n = fold.dims[1];
                let lines = fold.len()? / n;
                // The schedule cache keys on the exact shape. Warm the tail as well
                // so inverse-first execution never needs a new schedule.
                for width in [LANES, lines % LANES] {
                    if width == 0 || width > lines {
                        continue;
                    }
                    for direction in [RunDirection::Forward, RunDirection::Inverse] {
                        op.for_direction(direction).execute(
                            fft,
                            engine,
                            norm,
                            n,
                            &input[..n * width],
                            &mut output[..n * width],
                        )?;
                    }
                }
            }
            Ok::<_, MpiFftError>(())
        })?;
        Ok(Self {
            operations: stages.map(|(_, op)| op).collect(),
            norm,
            input,
            output,
        })
    }

    pub(super) fn run(
        &mut self,
        exec: &LocalExec,
        stage: usize,
        fold: Fold,
        direction: RunDirection,
        buffers: StageBuffers<'_, T>,
    ) -> Result<(), MpiFftError> {
        let len = fold.len()?;
        let (source, destination) = match buffers {
            StageBuffers::Split(src, dst) if src.len() == len => (Some(src), dst),
            StageBuffers::Split(..) => return Err(FftError::PreparationFailed.into()),
            StageBuffers::InPlace(dst) => (None, dst),
        };
        if destination.len() != len {
            return Err(FftError::PreparationFailed.into());
        }
        if len == 0 {
            return Ok(());
        }
        let [stride, n, _] = fold.dims;
        let op = self.operations[stage].for_direction(direction);
        exec.with(|fft, engine| {
            let lines = len / n;
            if let Some(src) = source.filter(|_| stride == 1) {
                let block = n * lines.min(LANES);
                for (input, output) in src.chunks(block).zip(destination.chunks_mut(block)) {
                    op.execute(fft, engine, self.norm, n, input, output)?;
                }
                return Ok(());
            }
            for first in (0..lines).step_by(LANES) {
                let width = (lines - first).min(LANES);
                let input = &mut self.input[..n * width];
                let output = &mut self.output[..n * width];
                let src = source.unwrap_or(destination);
                if stride == 1 {
                    input.copy_from_slice(&src[n * first..n * (first + width)]);
                } else {
                    for (i, column) in input.chunks_exact_mut(n).enumerate() {
                        let base = line_base(first + i, n, stride);
                        for (k, value) in column.iter_mut().enumerate() {
                            *value = src[base + k * stride];
                        }
                    }
                }
                op.execute(fft, engine, self.norm, n, input, output)?;
                if stride == 1 {
                    destination[n * first..n * (first + width)].copy_from_slice(output);
                } else {
                    for (i, column) in output.chunks_exact(n).enumerate() {
                        let base = line_base(first + i, n, stride);
                        for (k, value) in column.iter().enumerate() {
                            destination[base + k * stride] = *value;
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

#[inline]
fn line_base(lane: usize, n: usize, stride: usize) -> usize {
    (lane / stride) * n * stride + lane % stride
}

#[cfg(test)]
mod tests;
