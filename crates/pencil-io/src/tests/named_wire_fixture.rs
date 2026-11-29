//! Shared named v4 wire fixtures for the MPI preflight tests.
//!
//! The container and record layouts are unchanged from the earlier fixtures;
//! only the magic and version are the v4 literals. The caller supplies the
//! record commit word so each case can use its own marker.

pub(super) fn raw_container_header() -> [u8; 32] {
    let mut header = [0u8; 32];
    header[..8].copy_from_slice(b"PIONAM04");
    header[8..16].copy_from_slice(&4u64.to_le_bytes());
    header[16..24].copy_from_slice(&32u64.to_le_bytes());
    header
}

pub(super) fn raw_single_dim_record(name: &[u8], dimension: u64, marker: u64) -> Vec<u8> {
    let metadata_len = 24usize;
    let payload = dimension as usize * std::mem::size_of::<f64>();
    let total = 72 + name.len() + metadata_len + payload + 8;
    let mut out = Vec::new();
    out.extend_from_slice(b"PIOREC04");
    for value in [
        4u64,
        name.len() as u64,
        metadata_len as u64,
        payload as u64,
        total as u64,
        crate::ScalarType::F64.code(),
        std::mem::size_of::<f64>() as u64,
        0,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(name);
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&dimension.to_le_bytes());
    out.resize(out.len() + payload, 0);
    out.extend_from_slice(&marker.to_le_bytes());
    out
}
