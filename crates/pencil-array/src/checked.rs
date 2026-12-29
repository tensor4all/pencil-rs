use crate::{
    ArrayError, ExtraShape, GeometryError, Pencil, array_control_kernel,
    layout_kernel::{self, LayoutKernelError},
    many::many_error,
};

pub(crate) fn checked_product(values: &[usize]) -> Result<usize, GeometryError> {
    match layout_kernel::checked_product(values) {
        Ok(product) => Ok(product),
        Err(LayoutKernelError::SizeOverflow) => Err(GeometryError::SizeOverflow),
        Err(_) => unreachable!("checked_product only reports SizeOverflow"),
    }
}

pub(crate) fn local_storage_len(
    local_len: usize,
    extra_count: usize,
) -> Result<usize, GeometryError> {
    checked_product(&[local_len, extra_count])
}

pub(crate) fn pencil_storage_len<const N: usize, const M: usize>(
    pencil: &Pencil<N, M>,
    extra_shape: &ExtraShape,
) -> Result<usize, ArrayError> {
    Ok(local_storage_len(
        pencil.local_len(),
        extra_shape.element_count(),
    )?)
}

#[inline]
pub(crate) fn check_storage_len(required: usize, actual: usize) -> Result<(), ArrayError> {
    array_control_kernel::check_storage_len(required, actual).map_err(many_error)
}

pub(crate) fn try_reserve_vec<T, E>(len: usize, err: impl FnOnce(usize) -> E) -> Result<Vec<T>, E> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| err(len))?;
    Ok(out)
}

pub(crate) fn try_array_vec<T>(required: usize) -> Result<Vec<T>, ArrayError> {
    try_reserve_vec(required, |required| ArrayError::AllocationFailed {
        required,
    })
}

pub(crate) fn allocate_array_with<T>(
    required: usize,
    f: impl FnMut() -> T,
) -> Result<Vec<T>, ArrayError> {
    let mut storage = try_array_vec(required)?;
    storage.resize_with(required, f);
    Ok(storage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_of_empty_shape_is_one() {
        assert_eq!(checked_product(&[]).unwrap(), 1);
    }

    #[test]
    fn product_detects_overflow() {
        assert_eq!(
            checked_product(&[usize::MAX, 2]),
            Err(GeometryError::SizeOverflow),
        );
    }

    #[test]
    fn zero_extent_makes_product_zero_regardless_of_axis_order() {
        assert_eq!(checked_product(&[usize::MAX, 2, 0]), Ok(0));
        assert_eq!(checked_product(&[0, usize::MAX, 2]), Ok(0));
    }
}
