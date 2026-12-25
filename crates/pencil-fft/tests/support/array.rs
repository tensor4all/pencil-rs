use std::sync::Arc;

use pencil_array::{ExtraShape, Pencil, PencilArray};

pub(crate) fn elem_array<T: Clone, const N: usize, const M: usize>(
    pencil: &Arc<Pencil<N, M>>,
    extra: &ExtraShape,
    value: T,
    label: &str,
) -> PencilArray<T, N, M> {
    PencilArray::from_elem(Arc::clone(pencil), extra.clone(), value).expect(label)
}
