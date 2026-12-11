//! CPU real-to-real and Hartley stages using the local pencil-fft kernels.
//!
//! The leading extent of the rank-3 [`Fold`] is the line stride. A strided
//! stage gathers one line at a time, using scratch shared by all stages.
//! Scaling follows [`tenferro_fft::R2rNorm`] in both directions.

use tenferro_fft::{R2rKind as BackendR2rKind, R2rNorm};

use super::{Fold, MpiFftError, RunDirection};
use crate::Complex;
use crate::dht::LocalDhtPlan;
use crate::distributed::r2r::R2rLocal;
use crate::distributed::{
    for_each_strided_line, for_each_strided_line_in_place, strided_line_count, zero_complex,
};
use crate::r2r::{LocalR2rError as KernelR2rError, LocalR2rPlan, R2rKind, R2rScalar, r2r_zero};

/// The transform one stage applies along its axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum R2rOp {
    /// One legacy FFTW-compatible DCT/DST kind.
    R2r(BackendR2rKind),
    /// The self-paired discrete Hartley transform.
    Dht,
}

impl R2rOp {
    pub(super) fn descriptor_word(self) -> u64 {
        // 0 skips an axis and 1 selects a complex or boundary FFT.
        match self {
            Self::R2r(kind) => 2 + kind as u64,
            Self::Dht => 10,
        }
    }
}

/// One prepared local stage: its kernel and the layout of its lines.
struct Stage<T: R2rScalar> {
    local: R2rLocal<T>,
    line_len: usize,
    stride: usize,
}

/// The local real-to-real and Hartley stages of one plan and their buffers.
pub(super) struct R2rStages<T: R2rScalar> {
    stages: Box<[Stage<T>]>,
    norm: R2rNorm,
    embedding: Vec<Complex<T::Real>>,
    scratch: Vec<Complex<T::Real>>,
    lines: Vec<T>,
}

impl<T: R2rScalar> R2rStages<T> {
    /// Builds one local CPU kernel per `(fold, op)` and the shared work buffers.
    ///
    /// Check the transform length even on ranks without data.
    pub(super) fn prepare(
        stages: impl IntoIterator<Item = (Fold, R2rOp)>,
        norm: R2rNorm,
    ) -> Result<Self, KernelR2rError> {
        let mut prepared = Vec::new();
        let (mut embedding, mut scratch, mut lines) = (0usize, 0usize, 0usize);
        for (fold, op) in stages {
            let [leading, line_len, _] = fold.dims;
            let local = match op {
                R2rOp::R2r(kind) => {
                    R2rLocal::Transform(LocalR2rPlan::new(line_len, local_kind(kind))?)
                }
                R2rOp::Dht => R2rLocal::Hartley(LocalDhtPlan::new(line_len)?),
            };
            if !fold.is_empty() {
                embedding = embedding.max(local.embedding_len());
                scratch = scratch.max(local.scratch_len());
                if leading > 1 {
                    lines = lines.max(line_len);
                }
            }
            prepared.push(Stage {
                local,
                line_len,
                stride: leading,
            });
        }
        Ok(Self {
            stages: prepared.into_boxed_slice(),
            norm,
            embedding: vec![zero_complex(); embedding],
            scratch: vec![zero_complex(); scratch],
            lines: vec![r2r_zero::<T>(); lines],
        })
    }

    /// Runs stage `stage` from `src` into `dst` without changing `src`.
    pub(super) fn out_of_place(
        &mut self,
        stage: usize,
        direction: RunDirection,
        src: &[T],
        dst: &mut [T],
    ) -> Result<(), MpiFftError> {
        if src.len() != dst.len() {
            return Err(KernelR2rError::BufferLengthMismatch.into());
        }
        let Self {
            stages,
            norm,
            embedding,
            scratch,
            lines,
        } = self;
        let stage = &stages[stage];
        if src.is_empty() {
            return Ok(());
        }
        if stage.stride <= 1 {
            return transform_into(&stage.local, direction, *norm, src, dst, embedding, scratch)
                .map_err(Into::into);
        }
        let count = strided_line_count(src.len(), stage.line_len, stage.stride)?;
        for_each_strided_line(
            src,
            dst,
            &mut lines[..stage.line_len],
            count,
            stage.line_len,
            stage.stride,
            |line| {
                transform_in_place(&stage.local, direction, *norm, line, embedding, scratch)
                    .map_err(MpiFftError::from)
            },
        )
    }

    /// Runs stage `stage` on `data` in place.
    pub(super) fn in_place(
        &mut self,
        stage: usize,
        direction: RunDirection,
        data: &mut [T],
    ) -> Result<(), MpiFftError> {
        let Self {
            stages,
            norm,
            embedding,
            scratch,
            lines,
        } = self;
        let stage = &stages[stage];
        if data.is_empty() {
            return Ok(());
        }
        if stage.stride <= 1 {
            return transform_in_place(&stage.local, direction, *norm, data, embedding, scratch)
                .map_err(Into::into);
        }
        let count = strided_line_count(data.len(), stage.line_len, stage.stride)?;
        for_each_strided_line_in_place(
            data,
            &mut lines[..stage.line_len],
            count,
            stage.line_len,
            stage.stride,
            |line| {
                transform_in_place(&stage.local, direction, *norm, line, embedding, scratch)
                    .map_err(MpiFftError::from)
            },
        )
    }
}

// INVARIANT: the two initialized scratch slices are shared by all stages.
/// Runs one line batch from `src` into `dst`.
#[allow(clippy::too_many_arguments)]
fn transform_into<T: R2rScalar>(
    local: &R2rLocal<T>,
    direction: RunDirection,
    norm: R2rNorm,
    src: &[T],
    dst: &mut [T],
    embedding: &mut [Complex<T::Real>],
    scratch: &mut [Complex<T::Real>],
) -> Result<(), KernelR2rError> {
    match local {
        R2rLocal::Identity => unreachable!("only selected axes have a stage"),
        R2rLocal::Transform(plan) => plan.execute_out_of_place(
            direction_kind(plan.kind(), direction),
            direction_scale(plan, norm),
            src,
            dst,
            embedding,
            scratch,
        ),
        R2rLocal::Hartley(plan) => match norm {
            R2rNorm::None => plan.forward(src, dst, embedding, scratch),
            R2rNorm::Inverse => plan.inverse(src, dst, embedding, scratch),
        },
    }
}

/// Runs one line batch in place.
fn transform_in_place<T: R2rScalar>(
    local: &R2rLocal<T>,
    direction: RunDirection,
    norm: R2rNorm,
    data: &mut [T],
    embedding: &mut [Complex<T::Real>],
    scratch: &mut [Complex<T::Real>],
) -> Result<(), KernelR2rError> {
    match local {
        R2rLocal::Identity => unreachable!("only selected axes have a stage"),
        R2rLocal::Transform(plan) => plan.execute_in_place(
            direction_kind(plan.kind(), direction),
            direction_scale(plan, norm),
            data,
            embedding,
            scratch,
        ),
        R2rLocal::Hartley(plan) => match norm {
            R2rNorm::None => plan.forward_in_place(data, embedding, scratch),
            R2rNorm::Inverse => plan.inverse_in_place(data, embedding, scratch),
        },
    }
}

/// The kind one direction applies: the selected kind forward, its paired
/// inverse kind backward.
fn direction_kind(kind: R2rKind, direction: RunDirection) -> R2rKind {
    match direction {
        RunDirection::Forward => kind,
        RunDirection::Inverse => kind.backward_kind(),
    }
}

/// The scale one direction applies to the local kernel output.
fn direction_scale<T: R2rScalar>(plan: &LocalR2rPlan<T>, norm: R2rNorm) -> Option<T::Real> {
    match norm {
        R2rNorm::None => None,
        R2rNorm::Inverse => Some(plan.normalization_scale()),
    }
}

/// Maps one backend kind to the existing local kernel kind.
fn local_kind(kind: BackendR2rKind) -> R2rKind {
    match kind {
        BackendR2rKind::DctI => R2rKind::DctI,
        BackendR2rKind::DctII => R2rKind::DctII,
        BackendR2rKind::DctIII => R2rKind::DctIII,
        BackendR2rKind::DctIV => R2rKind::DctIV,
        BackendR2rKind::DstI => R2rKind::DstI,
        BackendR2rKind::DstII => R2rKind::DstII,
        BackendR2rKind::DstIII => R2rKind::DstIII,
        BackendR2rKind::DstIV => R2rKind::DstIV,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct_i_rejects_length_one_even_without_local_elements() {
        let fold = Fold { dims: [0, 1, 0] };
        assert!(matches!(
            R2rStages::<f64>::prepare([(fold, R2rOp::R2r(BackendR2rKind::DctI))], R2rNorm::None),
            Err(KernelR2rError::InvalidLength)
        ));
    }

    #[test]
    fn scaled_dct_ii_runs_two_strided_lines() {
        let fold = Fold { dims: [2, 3, 1] };
        let mut stages = R2rStages::<f64>::prepare(
            [(fold, R2rOp::R2r(BackendR2rKind::DctII))],
            R2rNorm::Inverse,
        )
        .unwrap();
        let input = [0.0, 0.0, 1.0, 2.0, 0.0, 0.0];
        let mut output = [0.0; 6];
        stages
            .out_of_place(0, RunDirection::Forward, &input, &mut output)
            .unwrap();
        for (actual, exact) in output.iter().zip([1.0, 2.0, 0.0, 0.0, -1.0, -2.0]) {
            assert!(
                (actual - exact / 3.0).abs() < 1e-12,
                "{actual} vs {exact}/3"
            );
        }
        stages
            .in_place(0, RunDirection::Inverse, &mut output)
            .unwrap();
        for (actual, exact) in output.iter().zip(input) {
            assert!(
                (actual - exact / 6.0).abs() < 1e-12,
                "{actual} vs {exact}/6"
            );
        }
    }
}
