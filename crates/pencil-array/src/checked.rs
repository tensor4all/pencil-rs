use crate::{
    ArrayError, GeometryError,
    layout_kernel::{self, LayoutKernelError},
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

pub(crate) fn check_storage_len(required: usize, actual: usize) -> Result<(), ArrayError> {
    if actual != required {
        return Err(ArrayError::StorageLengthMismatch { required, actual });
    }
    Ok(())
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
