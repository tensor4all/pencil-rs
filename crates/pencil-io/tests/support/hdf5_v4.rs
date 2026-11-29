//! Shared test-owned fixtures for the parallel HDF5 v4 geometry checks.
//!
//! The helpers deliberately derive native dimensions and linear indices from
//! literal logical axes instead of any production stride or `as_slice` order.

use hdf5_metno::{Dataset, Extents, File};
use std::path::Path;

pub(crate) const GROUP: &str = "/pencil_io_v4";
pub(crate) const LEGACY_GROUP: &str = "/pencil_io_v1";

fn joined(values: &[usize]) -> String {
    values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Reverses every logical `[spatial..., extra...]` axis into HDF5 C order.
pub(crate) fn native_dims(global: &[usize], extra: &[usize]) -> Vec<usize> {
    global.iter().chain(extra).rev().copied().collect()
}

/// Reverses a logical chunk vector into the same native C order.
pub(crate) fn native_chunks(chunks: &[usize]) -> Vec<usize> {
    chunks.iter().rev().copied().collect()
}

/// Mixed-radix tag for `global=[2,3,5]`, `extra=[4,7]`; every axis has its own
/// radix, so a wrong axis order cannot alias another coordinate.
pub(crate) fn tag_n3(e0: usize, e1: usize, x: usize, y: usize, z: usize) -> i32 {
    ((((e1 * 4 + e0) * 5 + z) * 3 + y) * 2 + x) as i32
}

/// Native C-order linear index for the literal `[7,4,5,3,2]` shape.
pub(crate) fn native_index_n3(e0: usize, e1: usize, x: usize, y: usize, z: usize) -> usize {
    (((e1 * 4 + e0) * 5 + z) * 3 + y) * 2 + x
}

pub(crate) fn expected_single(global: &[usize], extra: &[usize], chunks: &[usize]) -> String {
    format!(
        "group:{GROUP},version:4,native:{},chunks:{}",
        joined(&native_dims(global, extra)),
        joined(&native_chunks(chunks))
    )
}

/// Native dataspace extents and maxima from the real file, preserving getter errors.
pub(crate) fn native_shape(dataset: &Dataset) -> Result<(Vec<usize>, Vec<Option<usize>>), String> {
    let space = dataset.space().map_err(|error| error.to_string())?;
    let extents = space.extents().map_err(|error| error.to_string())?;
    match extents {
        Extents::Simple(extents) => Ok((extents.dims(), extents.maxdims())),
        _ => Err("dataset dataspace is not simple".to_owned()),
    }
}

/// Native DCPL chunk extents from the real file, preserving getter errors.
pub(crate) fn dataset_chunks(dataset: &Dataset) -> Result<Option<Vec<usize>>, String> {
    dataset
        .dcpl()
        .map_err(|error| error.to_string())?
        .get_chunk()
        .map_err(|error| error.to_string())
}

/// Root-only native observation. Requires exactly one recognized root and never
/// treats a mixed v4/legacy file as a v4 success.
pub(crate) fn observe_single(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    let names = file.member_names().map_err(|error| error.to_string())?;
    let roots: Vec<&str> = names
        .iter()
        .filter_map(|name| match name.trim_start_matches('/') {
            "pencil_io_v4" => Some(GROUP),
            "pencil_io_v1" => Some(LEGACY_GROUP),
            _ => None,
        })
        .collect();
    if roots.len() != 1 {
        return Err(format!(
            "expected exactly one recognized HDF5 root, found {}",
            roots.len()
        ));
    }
    let group = roots[0];
    let dataset = file
        .dataset(&format!("{group}/data"))
        .map_err(|error| error.to_string())?;
    let version = dataset
        .attr("pencil_io_version")
        .map_err(|error| error.to_string())?
        .read_scalar::<u64>()
        .map_err(|error| error.to_string())?;
    let (dims, _) = native_shape(&dataset)?;
    let chunks = dataset_chunks(&dataset)?
        .map(|values| joined(&values))
        .unwrap_or_else(|| "none".to_owned());
    drop(dataset);
    file.close().map_err(|error| error.to_string())?;
    Ok(format!(
        "group:{group},version:{version},native:{},chunks:{chunks}",
        joined(&dims)
    ))
}
