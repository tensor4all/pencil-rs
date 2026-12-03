use super::*;
use crate::catalog::DatasetInfo;
use std::collections::BTreeSet;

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
            let identity = identity(self.comm, self.file.expect("open"), cstr(TREE))?;
            identities.insert(identity);
            let mut out = Vec::new();
            let mut bytes = 0;
            self.walk(root, "", &mut identities, &mut bytes, &mut out)?;
            Ok(out)
        })();
        let cleanup = close_group(self.comm, root);
        match (result, cleanup) {
            (Err(e), _) => Err(e),
            (_, Err(e)) => Err(e.into()),
            (Ok(out), Ok(())) => Ok(out),
        }
    }
    fn walk(
        &self,
        group: native::Hid,
        prefix: &str,
        seen: &mut BTreeSet<(u64, u64)>,
        bytes: &mut usize,
        out: &mut Vec<DatasetInfo>,
    ) -> Result<(), Hdf5SessionError> {
        let count = native::group_link_count(group);
        agree_phase(self.comm, count.is_ok(), "session catalog link count")?;
        let count = count.map_err(|c| hdf5_error("H5Gget_info", c))?;
        agree_session_descriptor(self.comm, &count.to_le_bytes())?;
        agree_phase(
            self.comm,
            count <= (MAX_OBJECTS - seen.len()) as u64,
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
            *bytes += path.len();
            agree_phase(
                self.comm,
                *bytes <= MAX_TREE_BYTES,
                "session catalog aggregate bound",
            )?;
            let name = CString::new(component).expect("validated component");
            let is_group =
                native::link_is_hard_and_type(group, &name, native::LinkObjectType::Group);
            agree_phase(self.comm, is_group.is_ok(), "session catalog group kind")?;
            let is_group = is_group.map_err(|c| hdf5_error("session object kind", c))?;
            agree_session_descriptor(self.comm, &[u8::from(is_group)])?;
            if !is_group {
                check_kind(self.comm, group, &name, native::LinkObjectType::Dataset)?;
            }
            let object_id = identity(self.comm, group, &name)?;
            agree_phase(
                self.comm,
                seen.len() < MAX_OBJECTS && seen.insert(object_id),
                "session catalog alias or cycle",
            )?;
            if is_group {
                let child = collective_handle_phase(
                    self.comm,
                    native::group_open(group, &name),
                    "session catalog group open",
                )?;
                let result = self.walk(child, &path, seen, bytes, out);
                let cleanup = close_group(self.comm, child);
                result?;
                cleanup?;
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
                let result = leaf(
                    self.comm,
                    self.duplicate.expect("open"),
                    dataset,
                    path,
                    &mut resources,
                );
                data::finish_session(self.comm, resources);
                let info = result?;
                *bytes +=
                    (info.global_shape.len() + info.extra_shape.len()) * 8 + info.provenance.len();
                agree_phase(
                    self.comm,
                    *bytes <= MAX_TREE_BYTES,
                    "session catalog metadata bound",
                )?;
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
    let result = native::hard_object_identity(group, name);
    if let Err(agreement) = agree_phase(comm, result.is_ok(), "session hard object identity") {
        return Err(result
            .err()
            .map(|c| hdf5_error("session object identity", c))
            .unwrap_or(agreement)
            .into());
    }
    let identity = result.map_err(|c| hdf5_error("session object identity", c))?;
    // Native file numbers are process-local; only use them in the local visited
    // set. Rank agreement on alias detection is performed by the caller.
    Ok(identity)
}
fn leaf(
    comm: &CartesianCommunicator,
    duplicate: ffi::MPI_Comm,
    dataset: native::Hid,
    path: String,
    resources: &mut Hdf5Resources,
) -> Result<DatasetInfo, Hdf5SessionError> {
    read_leaf_metadata(
        comm,
        duplicate,
        dataset,
        resources,
        LeafName::Path(path),
        LeafCatalogKind::Session,
    )
    .map_err(|error| match error {
        crate::catalog::CatalogError::Io(error) => Hdf5SessionError::Io(error),
        crate::catalog::CatalogError::Malformed(reason) => {
            Hdf5SessionError::Io(IoError::InvalidFile { reason })
        }
        crate::catalog::CatalogError::InvalidTail => Hdf5SessionError::Io(IoError::InvalidFile {
            reason: "invalid catalog tail",
        }),
    })
}
