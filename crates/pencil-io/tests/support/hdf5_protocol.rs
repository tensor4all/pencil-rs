pub(crate) const GROUP: &str = "/pencil_io_v4";
pub(crate) const LEGACY_GROUP: &str = "/pencil_io_v1";

/// Reverses every logical `[spatial..., extra...]` axis into HDF5 C order.
pub(crate) fn native_dims(global: &[usize], extra: &[usize]) -> Vec<usize> {
    global.iter().chain(extra).rev().copied().collect()
}
