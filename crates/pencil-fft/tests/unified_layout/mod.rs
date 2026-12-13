use std::{f64::consts::TAU, sync::Arc, time::Duration};

use pencil_array::{AxisPermutation, MpiTopology, Pencil};
use pencil_fft::{Complex, MpiFftRunReport};

/// Visits `(offset, batch, global_index)` for every local buffer element
/// without assuming the memory permutation.
pub(super) fn visit_indices<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    len: usize,
    mut f: impl FnMut(usize, usize, [usize; N]),
) {
    let local_len = pencil.local_len();
    let local_shape = pencil.local_shape_logical();
    for offset in 0..len {
        let mut linear = offset % local_len;
        let mut global = [0; N];
        for axis in pencil.permutation().axes() {
            let a = axis.index();
            global[a] = pencil.local_ranges()[a].start + linear % local_shape[a];
            linear /= local_shape[a];
        }
        f(offset, offset / local_len, global);
    }
}

/// Unnormalized negative-sign direct DFT over the selected axes.
pub(super) fn direct_dft<const N: usize>(
    batch: usize,
    k: [usize; N],
    shape: [usize; N],
    mask: [bool; N],
    sample: impl Fn(usize, [usize; N]) -> Complex<f64>,
) -> Complex<f64> {
    let mut sum = Complex::new(0.0, 0.0);
    for mut linear in 0..shape.iter().product() {
        let mut x = k;
        for axis in 0..N {
            x[axis] = linear % shape[axis];
            linear /= shape[axis];
        }
        if (0..N).any(|axis| !mask[axis] && x[axis] != k[axis]) {
            continue;
        }
        let phase = -TAU
            * (0..N)
                .filter(|&axis| mask[axis])
                .map(|axis| (k[axis] * x[axis]) as f64 / shape[axis] as f64)
                .sum::<f64>();
        sum += sample(batch, x) * Complex::new(phase.cos(), phase.sin());
    }
    sum
}

/// Asserts the timing structure of one timed distributed run.
///
/// When `allow_initial_transition` is true (complex routes), slot 0 may also
/// hold the initial transition; when false (real routes), every slot holds
/// only the transition between consecutive stages.
pub(super) fn assert_timing<const N: usize>(
    report: &MpiFftRunReport<N>,
    stages: usize,
    allow_initial_transition: bool,
    case: &str,
) {
    let timing = report
        .timing
        .as_ref()
        .unwrap_or_else(|| panic!("{case}: the run reported no timing"));
    assert_eq!(timing.stages.len(), stages, "{case}: active slot count");
    let mut slots = Duration::ZERO;
    for (index, slot) in timing.stages.iter().enumerate() {
        assert_eq!(
            slot.fft_calls, 1,
            "{case}: slot {index} holds one FFT phase"
        );
        let between = u64::from(index + 1 < stages);
        if allow_initial_transition {
            assert!(
                slot.transition_calls >= between
                    && slot.transition_calls <= between + u64::from(index == 0),
                "{case}: slot {index} holds {} transitions, expected {between} plus at most one initial",
                slot.transition_calls
            );
        } else {
            assert_eq!(
                slot.transition_calls, between,
                "{case}: slot {index} holds only the transition before its stage"
            );
        }
        slots += slot.total;
    }
    assert!(
        slots <= timing.total,
        "{case}: the slots exceed the run total"
    );
}

/// Derive the final distribution from the canonical pencil and the transform order.
/// A distributed axis exchanges places with the previous local axis. An initial
/// redistribution uses axis zero, the first local axis of a canonical pencil.
pub(super) fn assert_route<const N: usize, const M: usize>(
    actual: &Pencil<N, M>,
    topology: &Arc<MpiTopology<M>>,
    shape: [usize; N],
    order: impl IntoIterator<Item = usize>,
    permute_dims: bool,
) {
    let mut decomposition = std::array::from_fn(|i| N - M + i);
    let mut permutation = std::array::from_fn(|i| i);
    let mut previous = 0;
    for axis in order {
        if let Some(slot) = decomposition.iter_mut().find(|slot| **slot == axis) {
            *slot = previous;
        }
        previous = axis;
        if permute_dims {
            let position = permutation.iter().position(|&a| a == axis).unwrap();
            permutation[..=position].rotate_right(1);
        }
    }
    let expected = Pencil::new_permuted(
        Arc::clone(topology),
        shape,
        decomposition,
        AxisPermutation::new(permutation).unwrap(),
    )
    .unwrap();
    assert!(actual.same_layout(&expected), "{actual:?} != {expected:?}");
    assert_eq!(actual.local_ranges(), expected.local_ranges());
}
