use std::sync::Arc;

use pencil_array::{AxisPermutation, MpiTopology, Pencil};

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
