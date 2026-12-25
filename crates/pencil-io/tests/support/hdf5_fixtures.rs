use std::path::Path;

use hdf5_metno::{Dataset, File};
use mpi::collective::CommunicatorCollectives;

pub(crate) fn h5<T>(result: hdf5_metno::Result<T>) -> Result<T, String> {
    result.map_err(|error| error.to_string())
}

#[allow(dead_code)]
pub(crate) fn replace_u64_attr(
    dataset: &Dataset,
    name: &str,
    values: &[u64],
) -> Result<(), String> {
    let _ = dataset.delete_attr(name);
    if values.len() == 1 {
        let attr = h5(dataset.new_attr::<u64>().create(name))?;
        h5(attr.as_writer().write_scalar(&values[0]))
    } else {
        let attr = h5(dataset.new_attr::<u64>().shape(values.len()).create(name))?;
        h5(attr.as_writer().write_raw(values))
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn write_v4_attrs(
    dataset: &Dataset,
    commit: u64,
    rank: u64,
    type_code: u64,
    width: u64,
    extra: &[u64],
    global: &[u64],
    grid: &[u64],
    perm: &[u64],
) -> Result<(), String> {
    replace_u64_attr(dataset, "pencil_io_version", &[4])?;
    replace_u64_attr(dataset, "pencil_io_commit", &[commit])?;
    replace_u64_attr(dataset, "pencil_io_n", &[rank])?;
    replace_u64_attr(dataset, "pencil_io_type", &[type_code])?;
    replace_u64_attr(dataset, "pencil_io_width", &[width])?;
    replace_u64_attr(dataset, "pencil_io_extra_rank", &[extra.len() as u64])?;
    if !extra.is_empty() {
        replace_u64_attr(dataset, "pencil_io_extra_shape", extra)?;
    }
    replace_u64_attr(dataset, "pencil_io_global_shape", global)?;
    replace_u64_attr(dataset, "pencil_io_writer_grid", grid)?;
    replace_u64_attr(dataset, "pencil_io_writer_permutation", perm)
}

pub(crate) fn edit_h5_file(
    path: &Path,
    flush: bool,
    mutate: impl FnOnce(&File) -> Result<(), String>,
) -> Result<(), String> {
    let file = h5(File::open_rw(path))?;
    mutate(&file)?;
    if flush {
        h5(file.flush())?;
    }
    h5(file.close())
}

#[allow(dead_code)]
pub(crate) fn with_h5_rw<C: CommunicatorCollectives>(
    world: &C,
    path: &Path,
    mutate: impl FnOnce(&File) -> Result<(), String>,
) {
    super::support::root_status(world, || edit_h5_file(path, false, mutate));
    world.barrier();
}

#[allow(dead_code)]
pub(crate) fn mutate_h5_copy<C: CommunicatorCollectives>(
    world: &C,
    baseline: &Path,
    case: &Path,
    flush: bool,
    mutate: impl FnOnce(&File) -> Result<(), String>,
) {
    super::support::root_status(world, || {
        std::fs::copy(baseline, case).map_err(|error| error.to_string())?;
        edit_h5_file(case, flush, mutate)
    });
    world.barrier();
}

#[allow(dead_code)]
pub(crate) fn hostile_link_target<'a>(
    named_ns: bool,
    legacy_target: &'a Path,
    named_target: &'a Path,
) -> (&'static str, &'static str, &'static str, &'a Path) {
    if named_ns {
        (
            "pencil_io_named_v4",
            "/pencil_io_v4",
            "/pencil_io_v4/data",
            legacy_target,
        )
    } else {
        (
            "pencil_io_v4",
            "/pencil_io_named_v4",
            "/pencil_io_named_v4/64617461",
            named_target,
        )
    }
}

#[allow(dead_code)]
pub(crate) fn install_hostile_link(
    file: &File,
    ns: &str,
    leaf: &str,
    target_file: &Path,
    target_group: &str,
    target_dataset: &str,
    kind: &str,
) -> Result<(), String> {
    let target_path = target_file
        .to_str()
        .ok_or_else(|| "target path".to_owned())?;
    let leaf_path = format!("{ns}/{leaf}");
    let res = match kind {
        "soft-root" => file.link_soft(target_group, ns),
        "external-root" => file.link_external(target_path, target_group, ns),
        "hard-dataset-root" => file.link_hard(target_dataset, ns),
        "soft-leaf" => {
            h5(file.create_group(ns))?;
            file.link_soft(target_dataset, &leaf_path)
        }
        "external-leaf" => {
            h5(file.create_group(ns))?;
            file.link_external(target_path, target_dataset, &leaf_path)
        }
        "wrong-object-group" | "hard-group-leaf" => {
            h5(file.create_group(ns))?;
            file.link_hard(target_group, &leaf_path)
        }
        _ => unreachable!("unexpected hostile link kind: {kind}"),
    };
    h5(res)
}
