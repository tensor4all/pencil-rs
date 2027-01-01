use super::*;
use crate::catalog::DatasetInfo;
use crate::hdf5_control_kernel;
use std::collections::BTreeSet;

const _: () = assert!(MAX_OBJECTS == hdf5_control_kernel::MAX_TREE_OBJECTS);
const _: () = assert!(MAX_TREE_BYTES == hdf5_control_kernel::MAX_TREE_BYTES);

impl Hdf5FileSession<'_> {
    /// Inspect all dataset metadata on the retained file, without payload reads.
    /// Unknown objects, incomplete leaves, aliases and cycles reject the snapshot.
    pub fn catalog(&mut self) -> Result<Vec<DatasetInfo>, Hdf5SessionError> {
        self.entry(0x707, "")?;
        self.inspect_tree()
    }
    pub(super) fn inspect_tree(&self) -> Result<Vec<DatasetInfo>, Hdf5SessionError> {
        let root = self.root()?;
        let result = (|| {
            let mut identities = BTreeSet::new();
            let identity = identity(self.comm, self.file.expect("open"), TREE)?;
            identities.insert(identity);
            let mut out = Vec::new();
            let mut bytes = 0;
            self.walk(root, "", &mut identities, &mut bytes, &mut out)?;
            Ok(out)
        })();
        close_group(self.comm, root);
        result
    }
    fn walk(
        &self,
        group: native::Hid,
        prefix: &str,
        seen: &mut BTreeSet<(u64, u64)>,
        bytes: &mut usize,
        out: &mut Vec<DatasetInfo>,
    ) -> Result<(), Hdf5SessionError> {
        let count = read_group_link_count(
            self.comm,
            group,
            "session catalog link count",
            agree_session_descriptor,
            |count| {
                hdf5_control_kernel::tree_child_count_within_bound(count, seen.len(), MAX_OBJECTS)
            },
            "session catalog object bound",
        )?;
        for index in 0..count {
            let mut buf = [0u8; MAX_COMPONENT + 1];
            let len = native::link_name_by_idx(group, index, &mut buf);
            agree_phase(
                self.comm,
                matches!(len, Ok(n) if n > 0 && n <= MAX_COMPONENT),
                "session catalog component bound",
            )?;
            let len = len.map_err(|c| hdf5_error("H5Lget_name_by_idx", c))?;
            agree_session_descriptor(self.comm, &buf[..len])?;
            let component = std::str::from_utf8(&buf[..len]);
            agree_phase(self.comm, component.is_ok(), "session catalog UTF-8")?;
            let component = component.expect("agreed UTF-8");
            let path = if prefix.is_empty() {
                component.to_owned()
            } else {
                format!("{prefix}/{component}")
            };
            agree_phase(self.comm, valid_path(&path), "session catalog path bound")?;
            let next_bytes =
                hdf5_control_kernel::tree_add_bytes(*bytes, path.len(), MAX_TREE_BYTES);
            agree_phase(
                self.comm,
                next_bytes.is_some(),
                "session catalog aggregate bound",
            )?;
            *bytes = next_bytes.expect("agreed aggregate bound");
            let name = CString::new(component).expect("validated component");
            let is_group = agreed_link_kind(
                self.comm,
                group,
                &name,
                native::LinkObjectType::Group,
                "session catalog group kind",
                "session object kind",
                agree_session_descriptor,
            )?;
            if !is_group {
                check_kind(self.comm, group, &name, native::LinkObjectType::Dataset)?;
            }
            let object_id = identity(self.comm, group, &name)?;
            let prior_len = seen.len();
            let fresh = seen.insert(object_id);
            agree_phase(
                self.comm,
                hdf5_control_kernel::tree_admit_object(prior_len, fresh, MAX_OBJECTS),
                "session catalog alias or cycle",
            )?;
            if is_group {
                let child = collective_handle_phase(
                    self.comm,
                    native::group_open(group, &name),
                    "session catalog group open",
                )?;
                let result = self.walk(child, &path, seen, bytes, out);
                close_group(self.comm, child);
                result?;
            } else {
                let dataset = collective_handle_phase(
                    self.comm,
                    native::dataset_open(group, &name),
                    "session catalog dataset open",
                )?;
                let mut resources = Hdf5Resources {
                    dataset: Some(dataset),
                    ..Hdf5Resources::default()
                };
                let result = read_leaf_metadata(
                    self.comm,
                    self.duplicate.expect("open"),
                    dataset,
                    &mut resources,
                    LeafName::Path(path),
                    LeafCatalogKind::Session,
                );
                crate::hdf5_io::close_hdf5_resources(self.comm, &mut resources);
                let info = result?;
                let leaf_bytes =
                    (info.global_shape.len() + info.extra_shape.len()) * 8 + info.provenance.len();
                let next_bytes =
                    hdf5_control_kernel::tree_add_bytes(*bytes, leaf_bytes, MAX_TREE_BYTES);
                agree_phase(
                    self.comm,
                    next_bytes.is_some(),
                    "session catalog metadata bound",
                )?;
                *bytes = next_bytes.expect("agreed metadata bound");
                let allocation = out.try_reserve(1);
                agree_phase(self.comm, allocation.is_ok(), "session catalog allocation")?;
                out.push(info);
            }
        }
        Ok(())
    }
}
fn identity(
    comm: &CartesianCommunicator,
    group: native::Hid,
    name: &CStr,
) -> Result<(u64, u64), Hdf5SessionError> {
    // Native file numbers are process-local; only use them in the local visited
    // set. Rank agreement on alias detection is performed by the caller.
    Ok(agreed_query(
        comm,
        native::hard_object_identity(group, name),
        "session object identity",
        "session hard object identity",
    )?)
}
