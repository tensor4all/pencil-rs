fn raw_container_header() -> [u8; 32] {
    let mut header = [0u8; 32];
    header[..8].copy_from_slice(b"PIONAM04");
    header[8..16].copy_from_slice(&4u64.to_le_bytes());
    header[16..24].copy_from_slice(&32u64.to_le_bytes());
    header
}

fn named_container(records: &[Vec<u8>]) -> Vec<u8> {
    let mut out = raw_container_header().to_vec();
    for record in records {
        out.extend_from_slice(record);
    }
    out
}

fn build_named_record(
    name: &[u8],
    global: &[u64],
    extra: &[u64],
    code: u64,
    width: usize,
    marker: u64,
) -> Vec<u8> {
    let metadata_len = (2 + global.len() + extra.len()) * 8;
    let payload = global.iter().chain(extra).product::<u64>() as usize * width;
    let total = 72 + name.len() + metadata_len + payload + 8;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"PIOREC04");
    for value in [
        4u64,
        name.len() as u64,
        metadata_len as u64,
        payload as u64,
        total as u64,
        code,
        width as u64,
        0,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(name);
    for &value in [global.len() as u64, extra.len() as u64]
        .iter()
        .chain(global)
        .chain(extra)
    {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.resize(out.len() + payload, 0);
    out.extend_from_slice(&marker.to_le_bytes());
    out
}
