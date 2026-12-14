use super::same_type::StageBuffers;
use super::{FftError, Fold, LocalExec, MpiFftError, RunDirection, initialized_vec, map_backend};
use crate::R2rScalar;
use tenferro_fft::{DhtOptions, R2rKind, R2rNorm, R2rOptions};
use tenferro_tensor::{Dest, TensorScalar, TypedTensorView, TypedTensorViewMut, TypedTensorWrite};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum R2rOp {
    R2r(R2rKind),
    Dht,
}

impl R2rOp {
    fn for_direction(self, direction: RunDirection) -> Self {
        match (self, direction) {
            (Self::R2r(kind), RunDirection::Inverse) => Self::R2r(kind.inverse_kind()),
            _ => self,
        }
    }

    fn run<T: TensorScalar>(
        self,
        exec: &LocalExec,
        fold: Fold,
        norm: R2rNorm,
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
        let strides = fold.strides()?;
        let source = source
            .map(|src| TypedTensorView::from_slice(fold.dims, strides, 0, src))
            .transpose()
            .map_err(map_backend)?;
        let destination = TypedTensorViewMut::from_slice(fold.dims, strides, 0, destination)
            .map_err(map_backend)?;
        let write = TypedTensorWrite::from_view(destination).into_tensor_write();
        exec.with(|fft, engine| match (self, source) {
            (Self::R2r(kind), Some(src)) => fft.r2r_into(
                &src,
                &R2rOptions::default().axis(1).kind(kind).norm(norm),
                engine,
                Dest::overwrite(write),
            ),
            (Self::R2r(kind), None) => fft.r2r_in_place(
                write,
                &R2rOptions::default().axis(1).kind(kind).norm(norm),
                engine,
            ),
            (Self::Dht, Some(src)) => fft.dht_into(
                &src,
                &DhtOptions::default().axis(1).norm(norm),
                engine,
                Dest::overwrite(write),
            ),
            (Self::Dht, None) => {
                fft.dht_in_place(write, &DhtOptions::default().axis(1).norm(norm), engine)
            }
        })
        .map_err(map_backend)
    }
}

pub(super) struct R2rStages {
    operations: Box<[R2rOp]>,
    norm: R2rNorm,
}

impl R2rStages {
    pub(super) fn prepare<T: R2rScalar + TensorScalar>(
        exec: &LocalExec,
        stages: impl Iterator<Item = (Fold, R2rOp)> + Clone,
        norm: R2rNorm,
    ) -> Result<Self, MpiFftError> {
        let mut required = 0;
        for (fold, op) in stages.clone() {
            if let R2rOp::R2r(kind) = op {
                kind.checked_logical_dft_len(fold.dims[1])
                    .ok_or(MpiFftError::InvalidShape)?;
            }
            required = required.max(fold.len()?);
        }
        let mut buffer = initialized_vec(required, T::zero())?;
        for (fold, op) in stages.clone() {
            let len = fold.len()?;
            for direction in [RunDirection::Forward, RunDirection::Inverse] {
                op.for_direction(direction).run(
                    exec,
                    fold,
                    norm,
                    StageBuffers::InPlace(&mut buffer[..len]),
                )?;
            }
        }
        if let Some((fold, op)) = stages.clone().last() {
            let len = fold.len()?;
            // FFTW's split real R2R path needs one scratch element at length one,
            // but the pool retains only buffers with capacity greater than one.
            if len != 0
                && fold.dims[1] == 1
                && !T::IS_COMPLEX
                && matches!(op, R2rOp::R2r(_))
                && exec.with(|_, engine| engine.fft_provider().is_some())
            {
                op.run(
                    exec,
                    Fold { dims: [1, 2, 1] },
                    norm,
                    StageBuffers::Split(&[T::zero(); 2], &mut [T::zero(); 2]),
                )?;
            }
            let mut destination = initialized_vec(len, T::zero())?;
            if stages.clone().nth(1).is_some() {
                op.run(
                    exec,
                    fold,
                    norm,
                    StageBuffers::Split(&buffer[..len], &mut destination),
                )?;
            }
            op.for_direction(RunDirection::Inverse).run(
                exec,
                fold,
                norm,
                StageBuffers::Split(&buffer[..len], &mut destination),
            )?;
        }
        Ok(Self {
            operations: stages.map(|(_, op)| op).collect(),
            norm,
        })
    }

    pub(super) fn run<T: TensorScalar>(
        &self,
        exec: &LocalExec,
        stage: usize,
        fold: Fold,
        direction: RunDirection,
        buffers: StageBuffers<'_, T>,
    ) -> Result<(), MpiFftError> {
        self.operations[stage]
            .for_direction(direction)
            .run(exec, fold, self.norm, buffers)
    }
}

#[cfg(test)]
mod tests;
