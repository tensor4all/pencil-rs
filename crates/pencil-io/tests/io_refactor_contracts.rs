//! Small source-level contracts and behavioral regressions for the I/O
//! refactors (#109-#112).
//!
//! The source contracts compile without MPI or HDF5. They only pin duplication
//! that a featureless integration test cannot observe (extra collective
//! agreement, copies of the record-commit ordering, per-backend metadata
//! rules). Mismatch rejection and destination preservation stay covered by the
//! existing MPI/HDF5 suites.
//!
//! The #110 MPI-session read regression is portable: MPI may ignore its large
//! buffer hint, so success must publish correct values; if a real `Io` error
//! occurs, it must remain `MpiSessionError::Io(..)` and leave the destination
//! unchanged rather than being wrapped as `MpiSessionError::Named(..)`.
//!
//! The HDF5 regression below runs under `parallel-hdf5` and reproduces the two
//! #111 metadata defects with real files: (1) a shape whose final product is
//! zero must be accepted even when an earlier partial product would overflow,
//! identically in the serial, parallel, catalog and session readers, while a
//! nonzero overflow stays rejected; (2) a `H5S_NULL` u64 attribute must be
//! rejected as malformed instead of being mistaken for a scalar.

use std::path::Path;

#[cfg(feature = "parallel-hdf5")]
mod support {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/support/mod.rs"));
}

/// Collective hand-off primitives a caller has already executed.
/// `agree_named_options` is excluded (it decides internally).
const AGREEMENT_TOKENS: [&str; 6] = [
    "descriptor_agreement(",
    "agree_decomposition(",
    "agree_options(",
    "agree_name(",
    "name_bytes(",
    "named_link(",
];

/// Words that an existing hand-off parameter uses to say "already agreed".
const AGREED_WORDS: [&str; 4] = ["agreed", "already", "skip", "fresh"];

/// Top-level `fn` items as `(name, source)`, sliced to the next column-zero `}`.
fn top_level_fns(src: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(at) = line.find("fn ") else { continue };
        if !matches!(&line[..at], "" | "pub " | "pub(crate) " | "pub(super) ") {
            continue;
        }
        let name: String = line[at + 3..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        let close = (i..lines.len())
            .find(|&j| lines[j] == "}")
            .unwrap_or(lines.len() - 1);
        out.push((name, lines[i..=close].join("\n")));
    }
    out
}

fn item<'a>(fns: &'a [(String, String)], name: &str) -> &'a str {
    let found = fns
        .iter()
        .find(|(candidate, _)| candidate == name)
        .unwrap_or_else(|| panic!("missing top-level fn `{name}`"));
    &found.1
}

/// Removes whole-line comments so a token in an explanatory comment cannot
/// satisfy a source contract.
fn without_line_comments(source: &str) -> String {
    source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn fn_brace_slice<'a>(source: &'a str, name: &str) -> &'a str {
    let plain = format!("fn {name}(");
    let generic = format!("fn {name}<");
    let start = [plain.as_str(), generic.as_str()]
        .into_iter()
        .filter_map(|marker| source.find(marker))
        .min()
        .unwrap_or_else(|| panic!("missing fn `{name}`"));
    let open = source[start..]
        .find('{')
        .map(|offset| start + offset)
        .unwrap_or_else(|| panic!("missing body for `{name}`"));
    let mut depth = 0usize;
    for (offset, byte) in source.as_bytes()[open..].iter().enumerate() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return &source[start..open + offset + 1];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated body for `{name}`");
}

/// Returns one call expression, including its parentheses, so a source contract
/// can inspect the arguments the production path actually passes.
fn call_body<'a>(source: &'a str, name: &str) -> &'a str {
    let marker = format!("{name}(");
    let start = source
        .find(&marker)
        .unwrap_or_else(|| panic!("missing call `{name}`"));
    let open = start + marker.len() - 1;
    let mut depth = 0usize;
    for (offset, byte) in source.as_bytes()[open..].iter().enumerate() {
        match byte {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return &source[start..open + offset + 1];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated call `{name}`");
}

#[test]
fn session_agrees_fixed_options_once_and_keeps_state_checks() {
    const SESSION: &str = include_str!("../src/named_mpi/session.rs");

    // #112: creation agrees the fixed options/hints; operations reuse them.
    assert_eq!(
        SESSION.matches("agree_options(").count(),
        1,
        "session operations must not re-agree the fixed options/hints"
    );
    let agreement = SESSION.find("agree_options(").expect("one agreement");
    assert!(
        SESSION.find("fn open_session").unwrap() < agreement
            && agreement < SESSION.find("Ok(Self {").unwrap(),
        "the single options agreement must be the session constructor"
    );
    assert!(
        !SESSION.contains("&self.options"),
        "session operations must not pass the retained options into an agreement call"
    );

    // The per-operation session state and decomposition-axis checks stay.
    assert!(
        [
            "self.id",
            "self.poisoned",
            "self.readonly",
            "decomposition()"
        ]
        .iter()
        .all(|retained| SESSION.contains(retained)),
        "per-operation session state/axis checks must be retained"
    );
}

#[test]
fn collection_and_named_layers_do_not_reagree_pre_agreed_inputs() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    // Inner layers reached through the collection/named hand-off. The caller
    // already agreed descriptor, decomposition, options and name, so an
    // execution here must be conditional on that hand-off state.
    let targets = [
        ("mpi_io.rs", "write_mpi_inner"),
        ("mpi_io.rs", "read_mpi_inner"),
        ("named_mpi.rs", "write_named"),
        ("named_mpi.rs", "read_named_inner"),
        ("hdf5_io.rs", "write_hdf5_inner"),
        ("hdf5_io.rs", "read_hdf5_inner"),
        ("hdf5_io.rs", "write_hdf5_named_with_options_inner"),
        ("hdf5_io.rs", "append_hdf5_named_with_options_inner"),
        ("hdf5_io.rs", "read_named_with_options"),
        // #162 added the shared named write/read implementations; they are
        // also reached from the collection/named hand-off and must not
        // repeat the caller's descriptor, decomposition and name agreements.
        ("hdf5_io.rs", "write_named_impl"),
        ("hdf5_io.rs", "read_named_impl"),
    ];

    let mut diagnostics = Vec::new();
    for (file, name) in targets {
        let src = match file {
            "mpi_io.rs" => MPI,
            "named_mpi.rs" => NAMED,
            _ => HDF5,
        };
        let fns = top_level_fns(src);
        let lines: Vec<&str> = item(&fns, name).lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if !AGREEMENT_TOKENS.iter().any(|token| line.contains(token)) {
                continue;
            }
            let guard = lines[i.saturating_sub(3)..=i].join(" ");
            let agreed = guard.contains("if ") && AGREED_WORDS.iter().any(|w| guard.contains(w));
            if !agreed {
                diagnostics.push(format!("{file}:{name}: {}", line.trim()));
            }
        }
    }
    assert!(
        diagnostics.is_empty(),
        "collection/named hand-off re-executes agreements the caller already made (#109):\n{}",
        diagnostics.join("\n")
    );
}

#[test]
fn single_named_and_session_share_payload_and_commit_procedure() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const SESSION: &str = include_str!("../src/named_mpi/session.rs");
    let all = format!("{MPI}\n{NAMED}\n{SESSION}");

    // #110: one payload transfer and one commit marker serve the single,
    // named and session records.
    for token in [
        "COMMIT_MARKER.to_le_bytes()",
        "ffi::file_write_independent(",
        "ffi::file_write_all(",
        "ffi::file_read_independent(",
        "ffi::file_read_all(",
    ] {
        let count = all.matches(token).count();
        assert_eq!(
            count, 1,
            "`{token}` must live in one shared payload/record helper, found {count}"
        );
    }

    // The shared record writer keeps the publish order: payload, payload flush,
    // commit marker, marker flush.
    let record = [MPI, NAMED, SESSION]
        .into_iter()
        .flat_map(top_level_fns)
        .find(|(_, body)| {
            body.contains("COMMIT_MARKER.to_le_bytes()") && body.contains("ffi::file_write_all(")
        })
        .map(|(_, body)| body)
        .expect("one shared record writer ordering payload and commit marker");
    let at = |token: &str| {
        record
            .find(token)
            .unwrap_or_else(|| panic!("missing {token}"))
    };
    let payload = at("ffi::file_write_all(");
    let marker = at("COMMIT_MARKER.to_le_bytes()");
    let payload_flush = payload + record[payload..].find("file_sync(").expect("payload flush");
    let marker_flush = record[marker..].find("file_sync(").expect("marker flush");
    assert!(
        payload_flush < marker && marker_flush > 0,
        "record publish order must stay payload -> flush -> commit marker -> flush"
    );
}

#[test]
fn hdf5_catalog_and_session_share_one_leaf_metadata_reader() {
    const PARALLEL: &str = include_str!("../src/hdf5_io.rs");
    const SESSION: &str = include_str!("../src/hdf5_io/session/tree.rs");

    // #161: the leaf attribute order and rank/commit/shape checks live in one
    // reader shared by inspect_catalog and the session leaf wrapper. Check the
    // actual call chain, not a comment or a coincidental token count.
    let parallel_fns = top_level_fns(PARALLEL);
    let session_fns = top_level_fns(SESSION);
    let shared = item(&parallel_fns, "read_leaf_metadata");
    assert_eq!(
        shared.matches("metadata_acceptance(").count(),
        2,
        "read_leaf_metadata must apply the shared acceptance predicate to both \
         the commit/rank metadata and the shape metadata"
    );
    assert!(
        item(&parallel_fns, "inspect_catalog").contains("read_leaf_metadata("),
        "inspect_catalog (the HDF5 catalog path) must call read_leaf_metadata"
    );
    assert!(
        item(&session_fns, "leaf").contains("read_leaf_metadata("),
        "the session catalog leaf wrapper must call read_leaf_metadata"
    );
    let version_reads = [PARALLEL, SESSION]
        .iter()
        .map(|src| src.matches("attr!(Attribute::Version)").count())
        .sum::<usize>();
    assert_eq!(
        version_reads, 1,
        "HDF5 leaf metadata reads must live in one shared reader, found {version_reads}"
    );
}

#[test]
fn catalog_leaf_provenance_allocation_keeps_catalog_phases() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    const MPI: &str = include_str!("../src/mpi_io.rs");

    // #161: the shared leaf reader owns one provenance allocation through the
    // existing shared reserve helper, and the catalog and the session keep
    // their existing phase names through the kind argument instead of
    // collapsing to a single new message. Inspect the actual call, not a
    // stale `provenance.try_reserve_exact` comment.
    let catalog_fns = top_level_fns(HDF5);
    let shared = item(&catalog_fns, "read_leaf_metadata");
    let reserve = call_body(shared, "reserve_agreed_with");
    let closure = reserve
        .find("|requested|")
        .expect("the shared reserve helper call must map its local failure");
    assert!(
        reserve[..closure].contains("&mut provenance"),
        "the shared reader must reserve its provenance vector: {reserve}"
    );
    assert!(
        shared.contains("let phases = kind.phases();"),
        "the shared reader must select its phase table from LeafCatalogKind"
    );
    assert!(
        reserve[..closure].contains("phases.provenance"),
        "the provenance allocation agreement must use the catalog kind phase: {reserve}"
    );
    let reserve_at = shared
        .find("reserve_agreed_with(")
        .expect("the shared reader must call the shared reserve helper");
    let filled_at = shared
        .find("provenance.extend_from_slice")
        .expect("the shared reader must fill provenance");
    assert!(
        reserve_at < filled_at,
        "the provenance allocation must be agreed before it is filled"
    );

    // The shared helper owns the reserve-and-agree procedure: one reservation,
    // one agreement using the caller's phase, then the resize that fills it.
    let mpi_fns = top_level_fns(MPI);
    let helper = item(&mpi_fns, "reserve_agreed_with");
    let reserved_at = helper
        .find("try_reserve_exact")
        .expect("the shared reserve helper must reserve the vector");
    let agreed_at = helper
        .find("agree_phase(comm, reserved.is_ok(), phase)")
        .expect("the shared reserve helper must agree the requested phase");
    let resized_at = helper
        .find("resize(")
        .expect("the shared reserve helper must resize after the agreement");
    assert!(
        reserved_at < agreed_at && agreed_at < resized_at,
        "the shared reserve helper must reserve, agree and then fill"
    );
    assert_eq!(
        helper.matches("try_reserve_exact").count(),
        1,
        "the shared reserve helper must own exactly one reservation"
    );
    assert_eq!(
        helper.matches("agree_phase(").count(),
        1,
        "the shared reserve helper must own exactly one agreement"
    );

    let phases_fn = fn_brace_slice(HDF5, "phases");
    for (variant, table, phase) in [
        (
            "Self::Parallel",
            "PARALLEL_LEAF_PHASES",
            "HDF5 catalog provenance allocation",
        ),
        (
            "Self::Session",
            "SESSION_LEAF_PHASES",
            "session provenance allocation",
        ),
    ] {
        let mapping = format!("{variant} => &{table}");
        assert_eq!(
            phases_fn.matches(&mapping).count(),
            1,
            "LeafCatalogKind::{variant} must map to `{table}`: {phases_fn}"
        );
        let const_marker = format!("const {table}: LeafPhases = LeafPhases {{");
        let start = HDF5
            .find(&const_marker)
            .unwrap_or_else(|| panic!("missing `{const_marker}`"));
        let end = HDF5[start..]
            .find("};")
            .map(|offset| start + offset + 2)
            .expect("unterminated LeafPhases const");
        let table_body = &HDF5[start..end];
        let expected_field = format!("provenance: \"{phase}\"");
        assert!(
            table_body.contains(&expected_field),
            "`{table}` must bind `{expected_field}`: {table_body}"
        );
    }
    assert_eq!(
        phases_fn.matches("=>").count(),
        2,
        "LeafCatalogKind::phases must map exactly the two catalog variants: {phases_fn}"
    );
    assert!(
        !shared.contains("\"HDF5 catalog provenance allocation\"")
            && !shared.contains("\"session provenance allocation\""),
        "read_leaf_metadata must select the phase through LeafCatalogKind, not hard-code one"
    );
}

fn has_nearby_parallel_marker(lines: &[&str], index: usize) -> bool {
    let start = index.saturating_sub(6);
    lines[start..=index].iter().any(|line| {
        line.contains("LeafCatalogKind::Parallel")
            || line.contains("Self::Parallel")
            || line.contains("is_parallel()")
    })
}

#[test]
fn session_catalog_leaf_reader_keeps_the_session_collective_sequence() {
    const PARALLEL: &str = include_str!("../src/hdf5_io.rs");
    let fns = top_level_fns(PARALLEL);
    let shared = item(&fns, "read_leaf_metadata");
    let prepare_native = fn_brace_slice(PARALLEL, "prepare_native_shape");
    let datatype_query = fn_brace_slice(PARALLEL, "agree_datatype_query");
    let combined = format!("{shared}\n{prepare_native}\n{datatype_query}");
    let lines: Vec<&str> = combined.lines().collect();

    // #161: sharing the reader must not add collectives that the session
    // catalog did not execute before the refactor. The native-shape-bounds
    // agreement and the datatype-query agreement were single-catalog-only;
    // the session previously agreed the final shape comparison and datatype
    // match directly. The temporary hsize_t shape vector was also parallel
    // only, so the session must not allocate it.
    for marker in [
        "phases.native_shape",
        "phases.datatype_query",
        "hsize_t::try_from",
    ] {
        let mut seen = 0usize;
        for (index, line) in lines.iter().enumerate() {
            if !line.contains(marker) {
                continue;
            }
            seen += 1;
            assert!(
                has_nearby_parallel_marker(&lines, index),
                "session catalog must not gain the parallel-only `{marker}` work; \
                 guard it with a Parallel branch: {line}"
            );
        }
        assert!(
            seen > 0,
            "expected `{marker}` to appear on the parallel leaf catalog path"
        );
    }
}

#[test]
fn mpi_v1_header_validation_has_one_structural_path() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const CATALOG: &str = include_str!("../src/catalog.rs");

    // #163: the reader owns the v1 header checks; the catalog only maps the
    // shared result to CatalogError and must not repeat the field sequence.
    assert!(
        !CATALOG.contains("V1Fields::"),
        "catalog.rs must delegate v1 header validation instead of reading fields itself"
    );
    assert_eq!(
        MPI.matches("V1Fields::check_identity(").count(),
        1,
        "the v1 identity check must live on one reader path"
    );
}

#[test]
fn read_payload_errors_use_one_mapper_in_every_read_layer() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const RAW: &str = include_str!("../src/raw.rs");
    const SESSION: &str = include_str!("../src/named_mpi/session.rs");

    // #164/#214: single, raw and shared named/session reads all preserve the
    // native view error by mapping the shared payload error in one place.
    for (file, src) in [("mpi_io.rs", MPI), ("named_mpi.rs", NAMED), ("raw.rs", RAW)] {
        assert!(
            src.contains("read_payload_error("),
            "{file} must map payload read errors through the shared read_payload_error"
        );
    }
    let named_fns = top_level_fns(NAMED);
    let shared_read = item(&named_fns, "read_record_payload");
    assert!(
        shared_read.contains("read_payload_error(") && SESSION.contains("read_record_payload("),
        "named_mpi/session.rs must delegate payload reads to read_record_payload, which maps read_payload_error"
    );
}

#[test]
fn subarray_datatypes_are_created_in_one_helper() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const RAW: &str = include_str!("../src/raw.rs");
    const SESSION: &str = include_str!("../src/named_mpi/session.rs");

    // #166: one helper owns subarray datatype creation, agreement and filetype
    // selection; the single, named, raw and session paths only call it.
    let creations = [MPI, NAMED, RAW, SESSION]
        .iter()
        .map(|src| src.matches("type_create_subarray(").count())
        .sum::<usize>();
    assert_eq!(
        creations, 1,
        "subarray datatype creation must live in one shared helper, found {creations} call sites"
    );
    assert!(
        MPI.contains("type_create_subarray("),
        "the shared subarray helper must live in mpi_io.rs"
    );

    // A rank set that only partly creates its datatype cannot be recovered by
    // freeing handles on a subset, so every path must fail stop on that same
    // mixed result. The helper, not each caller, owns that policy.
    let helper = top_level_fns(MPI)
        .into_iter()
        .find(|(_, body)| body.contains("type_create_subarray("))
        .map(|(_, body)| body)
        .expect("one shared subarray helper");
    for token in ["collective_state(", "abort_unrecoverable(", "byte_datatype"] {
        assert!(
            helper.contains(token),
            "the shared subarray helper must own `{token}` so mixed failures are uniform"
        );
    }
    assert!(
        !NAMED.contains("type_create_subarray(") && !RAW.contains("type_create_subarray("),
        "named/raw paths must only call the shared subarray helper"
    );
}

/// Reads every Rust source in this crate so a shared helper can be found
/// independently of which module the implementation puts it in.
fn crate_sources() -> Vec<(String, String)> {
    fn visit(root: &Path, directory: &Path, out: &mut Vec<(String, String)>) {
        let entries = std::fs::read_dir(directory).expect("read crate source directory");
        for entry in entries {
            let path = entry.expect("read crate source entry").path();
            if path.is_dir() {
                visit(root, &path, out);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                let relative = path
                    .strip_prefix(root)
                    .expect("source under crate root")
                    .to_string_lossy()
                    .into_owned();
                let source = std::fs::read_to_string(&path).expect("read crate source file");
                out.push((relative, source));
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    visit(&root, &root, &mut out);
    out
}

#[test]
fn mpi_file_open_and_error_handler_are_owned_by_one_helper() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const RAW: &str = include_str!("../src/raw.rs");
    const CHUNKED: &str = include_str!("../src/chunked.rs");
    const CATALOG: &str = include_str!("../src/catalog.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const SESSION: &str = include_str!("../src/named_mpi/session.rs");

    // #167: every MPI backend opens the native file through one helper, and
    // that helper owns the partial-open fail-stop decision.
    for (file, src) in [
        ("raw.rs", RAW),
        ("chunked.rs", CHUNKED),
        ("catalog.rs", CATALOG),
        ("named_mpi.rs", NAMED),
        ("named_mpi/session.rs", SESSION),
    ] {
        assert!(
            !src.contains("ffi::file_open"),
            "{file} must not call MPI_File_open directly; it must use the shared checker (#167)"
        );
    }
    let open_helper = top_level_fns(MPI)
        .into_iter()
        .find(|(_, body)| body.contains("ffi::file_open"))
        .map(|(_, body)| body)
        .expect("one shared MPI_File_open helper in mpi_io.rs");
    for token in ["collective_state(", "abort_unrecoverable("] {
        assert!(
            open_helper.contains(token),
            "the shared MPI_File_open helper must own `{token}`"
        );
    }

    // #167: setting MPI_ERRORS_RETURN and agreeing its result is one helper.
    for (file, src) in [
        ("raw.rs", RAW),
        ("chunked.rs", CHUNKED),
        ("catalog.rs", CATALOG),
        ("named_mpi.rs", NAMED),
        ("named_mpi/session.rs", SESSION),
    ] {
        assert!(
            !src.contains("ffi::file_set_errors_return("),
            "{file} must not agree the MPI file error handler itself; use one helper (#167)"
        );
    }
    let handler_helper = top_level_fns(MPI)
        .into_iter()
        .find(|(_, body)| body.contains("_errors_return(") && body.contains("agree_phase("))
        .map(|(_, body)| body)
        .expect(
            "one shared file error-handler helper in mpi_io.rs that both sets \
             MPI_ERRORS_RETURN and agrees the result",
        );
    assert!(
        handler_helper.contains("agree_phase("),
        "the shared file error-handler helper must agree the native result"
    );
}

#[test]
fn root_read_and_broadcast_live_in_one_helper() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const CATALOG: &str = include_str!("../src/catalog.rs");
    const CHUNKED: &str = include_str!("../src/chunked.rs");

    // #168: catalog and chunked only map errors; the root read, its success
    // agreement and the broadcast are one MPI helper.
    for (file, src) in [("catalog.rs", CATALOG), ("chunked.rs", CHUNKED)] {
        assert!(
            !src.contains("ffi::file_read_at_all(") && !src.contains("ffi::bcast_bytes("),
            "{file} must delegate root read/broadcast to the shared helper (#168)"
        );
    }
    assert_eq!(
        MPI.matches("ffi::bcast_bytes(").count(),
        1,
        "the prefix and full-header paths must share one broadcast helper (#168)"
    );
    let helper = top_level_fns(MPI)
        .into_iter()
        .find(|(_, body)| body.contains("ffi::bcast_bytes("))
        .map(|(_, body)| body)
        .expect("one root read/broadcast helper");
    for token in ["ffi::file_read_at_all(", "agree_phase("] {
        assert!(
            helper.contains(token),
            "the shared root read/broadcast helper must contain `{token}`"
        );
    }
}

#[test]
fn hdf5_collection_entries_share_one_preparation_path() {
    const COLLECTIONS: &str = include_str!("../src/collections.rs");
    let fns = top_level_fns(COLLECTIONS);
    let entries = [
        "write_hdf5_collection",
        "write_hdf5_collection_with_options",
        "read_hdf5_collection",
        "read_hdf5_collection_with_options",
        "write_hdf5_named_collection",
        "append_hdf5_named_collection",
        "read_hdf5_named_collection",
    ];

    // #169: the seven public HDF5 collection entries delegate header,
    // preparation, control validation and the target call to private helpers.
    for name in entries {
        let body = item(&fns, name);
        for token in [
            "header(",
            "prepare(",
            "prepare_read(",
            "named_prepare(",
            "validate_controls(",
        ] {
            assert!(
                !body.contains(token),
                "{name} must delegate `{token}` to the shared HDF5 collection helper (#169)"
            );
        }
    }
    let shared = fns
        .iter()
        .filter(|(name, body)| {
            !entries.contains(&name.as_str())
                && body.contains("header(")
                && (body.contains("prepare(")
                    || body.contains("prepare_read(")
                    || body.contains("named_prepare("))
        })
        .count();
    assert!(
        shared >= 1,
        "the HDF5 collection preparation must live in a private helper (#169)"
    );
}

#[test]
fn hdf5_single_and_session_share_one_resource_close_sequence() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    const SESSION_DATA: &str = include_str!("../src/hdf5_io/session/data.rs");
    let hdf5_fns = top_level_fns(HDF5);
    let session_fns = top_level_fns(SESSION_DATA);

    // #170: the eight native handles close in one order, defined once.
    let (close_name, close_body) = hdf5_fns
        .iter()
        .find(|(name, body)| name != "finish_hdf5" && body.matches("close_optional(").count() == 8)
        .map(|(name, body)| (name.clone(), body.clone()))
        .expect(
            "one helper closing the eight HDF5 native handles, separate from finish_hdf5 (#170)",
        );
    assert!(
        !item(&hdf5_fns, "finish_hdf5").contains("close_optional("),
        "finish_hdf5 must call `{close_name}` instead of closing handles itself"
    );
    assert!(
        !item(&session_fns, "finish_session").contains("close_optional("),
        "finish_session must call `{close_name}` instead of closing handles itself"
    );
    assert!(
        item(&hdf5_fns, "finish_hdf5").contains(&format!("{close_name}(")),
        "finish_hdf5 must call the shared close helper `{close_name}`"
    );
    assert!(
        item(&session_fns, "finish_session").contains(&format!("{close_name}(")),
        "finish_session must call the shared close helper `{close_name}`"
    );
    assert_eq!(
        close_body.matches("close_optional(").count(),
        8,
        "the shared close helper must cover all eight handles"
    );
}

#[test]
fn mpi_and_hdf5_sessions_share_one_id_allocator() {
    const NAMED_SESSION: &str = include_str!("../src/named_mpi/session.rs");
    const HDF5_SESSION: &str = include_str!("../src/hdf5_io/session.rs");

    // #171: root allocation, broadcast and the zero-exhaustion check are one
    // helper; each session keeps only its own public error conversion.
    for (file, src) in [
        ("named_mpi/session.rs", NAMED_SESSION),
        ("hdf5_io/session.rs", HDF5_SESSION),
    ] {
        assert!(
            !src.contains("NEXT_ID") && !src.contains("try_update("),
            "{file} must use the shared session-id allocator (#171)"
        );
    }
    let sources = crate_sources();
    let allocators: Vec<_> = sources
        .iter()
        .filter(|(_, src)| src.contains("try_update("))
        .collect();
    assert_eq!(
        allocators.len(),
        1,
        "the session-id counter must live in one shared module, found {} files",
        allocators.len()
    );
    let (file, src) = allocators[0];
    let helper = top_level_fns(src)
        .into_iter()
        .find(|(_, body)| body.contains("try_update("))
        .map(|(_, body)| body)
        .unwrap_or_else(|| panic!("{file}: try_update must be inside a named helper"));
    for token in ["broadcast_into(", "checked_add(1)"] {
        assert!(
            helper.contains(token),
            "the shared session-id helper must contain `{token}`"
        );
    }
}

#[test]
fn hdf5_write_and_read_preparation_live_in_one_helper_each() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    const SESSION_DATA: &str = include_str!("../src/hdf5_io/session/data.rs");

    // #172: pack/layout/agreement/resize preparation for the single API and the
    // session is one definition each, with the same phase names and order.
    for phase in ["HDF5 write preparation", "HDF5 read preparation"] {
        let quoted = format!("\"{phase}\"");
        assert_eq!(
            HDF5.matches(&quoted).count(),
            1,
            "`{phase}` must appear once in hdf5_io.rs, in the shared preparation helper"
        );
        assert_eq!(
            SESSION_DATA.matches(&quoted).count(),
            0,
            "the session must call the shared preparation helper instead of repeating `{phase}`"
        );
    }
    assert_eq!(
        HDF5.matches("pack_view(").count(),
        1,
        "write preparation must pack the view in one helper (#172)"
    );
    assert_eq!(
        SESSION_DATA.matches("pack_view(").count(),
        0,
        "the session write path must delegate packing to the shared helper (#172)"
    );
}

#[test]
fn hdf5_named_reads_map_missing_datasets_once() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");

    // #162: create, append and read wrappers share one implementation, so the
    // "named dataset missing" to NotFound conversion is written once.
    let mappings = HDF5.matches("NamedIoError::NotFound").count();
    assert_eq!(
        mappings, 1,
        "named read wrappers must share one missing-dataset mapping, found {mappings}"
    );
}

#[test]
fn hdf5_readers_use_one_metadata_acceptance_predicate() {
    const SCHEMA: &str = include_str!("../src/hdf5_schema.rs");
    const SERIAL: &str = include_str!("../src/serial_hdf5.rs");
    const PARALLEL: &str = include_str!("../src/hdf5_io.rs");
    const SESSION: &str = include_str!("../src/hdf5_io/session/tree.rs");

    // #111: one schema predicate carries the commit, shape and provenance
    // acceptance rules instead of per-reader copies.
    let predicate = top_level_fns(SCHEMA)
        .into_iter()
        .find(|(_, body)| {
            body.contains("commit_state(")
                && body.contains("checked_mul")
                && [
                    "valid_writer_grid(",
                    "valid_permutation(",
                    "valid_writer_provenance(",
                ]
                .iter()
                .any(|token| body.contains(token))
        })
        .map(|(name, _)| name)
        .expect(
            "hdf5_schema must expose one metadata acceptance predicate (commit + shape + provenance)",
        );
    let predicate_call = format!("{predicate}(");

    // #161: the session path reaches the predicate through the shared leaf
    // reader, not through a comment in tree.rs. Check the call chain
    // leaf -> read_leaf_metadata -> metadata_acceptance.
    let parallel_fns = top_level_fns(PARALLEL);
    let session_fns = top_level_fns(SESSION);
    let leaf = without_line_comments(item(&session_fns, "leaf"));
    assert!(
        leaf.contains("read_leaf_metadata("),
        "the session catalog leaf must call the shared leaf reader"
    );
    let shared = without_line_comments(item(&parallel_fns, "read_leaf_metadata"));
    assert!(
        shared.contains(&predicate_call),
        "read_leaf_metadata must apply the shared `{predicate}` metadata predicate"
    );
    assert!(
        without_line_comments(item(&parallel_fns, "inspect_catalog"))
            .contains("read_leaf_metadata("),
        "the HDF5 catalog must reach the predicate through read_leaf_metadata"
    );

    // The serial reader and the parallel single/named reader call the same
    // predicate directly; no path defines its own provenance acceptance.
    for (file, src) in [("serial_hdf5.rs", SERIAL), ("hdf5_io.rs", PARALLEL)] {
        assert!(
            without_line_comments(src).contains(&predicate_call),
            "{file} must use the shared `{predicate}` metadata predicate"
        );
        assert!(
            !src.contains("fn valid_writer_provenance("),
            "{file}: writer-provenance acceptance must be defined once, in hdf5_schema"
        );
    }
}

#[test]
fn native_close_fail_stop_policy_lives_in_one_helper() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    const HDF5_SESSION: &str = include_str!("../src/hdf5_io/session.rs");
    const MPI_SESSION: &str = include_str!("../src/named_mpi/session.rs");

    // #174: closing one native handle and aborting on a mixed close result is
    // one policy. The per-handle copies of the agreement exist because each
    // site names its own ignored mixed flag; one helper needs none.
    let copies: usize = [MPI, HDF5, HDF5_SESSION, MPI_SESSION]
        .iter()
        .map(|src| {
            src.matches("_mixed_close").count()
                + src.matches("_mixed_file_close").count()
                + src.matches("_mixed_fapl_close").count()
        })
        .sum();
    assert_eq!(
        copies, 0,
        "the close agreement and fail-stop check must live in one helper, found {copies} per-handle copies"
    );
}

#[test]
fn attribute_handles_are_acquired_in_one_helper() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");

    // #178: storing a `local_handle_phase` slot and converting the error with
    // `attr_error` is one step, so the 13 hand-written copies are gone. The
    // helper owns the only remaining store-and-fail sequence.
    let stores = HDF5.matches("attr_error(comm, handles, error)").count();
    assert!(
        stores <= 1,
        "attribute handle acquisition must funnel through one helper, found {stores} copies"
    );
}

#[test]
fn extra_axis_reversal_is_shared() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    const SERIAL: &str = include_str!("../src/serial_hdf5.rs");
    const TREE: &str = include_str!("../src/hdf5_io/session/tree.rs");
    const CATALOG: &str = include_str!("../src/catalog.rs");
    const FORMAT: &str = include_str!("../src/format.rs");
    const KERNEL: &str = include_str!("../src/schema_kernel.rs");

    // #175: the MPI subarray, parallel HDF5 dataspace, serial HDF5 dataspace,
    // catalog and session catalog order the logical axes through the same
    // helper instead of each reversing the extra axes themselves. The helper
    // delegates the reversal to the extracted schema kernel (#354).
    for (file, src) in [
        ("mpi_io.rs", MPI),
        ("hdf5_io.rs", HDF5),
        ("serial_hdf5.rs", SERIAL),
        ("hdf5_io/session/tree.rs", TREE),
        ("catalog.rs", CATALOG),
    ] {
        for (index, line) in src.lines().enumerate() {
            assert!(
                !(line.contains("rev()") && line.contains("extra")),
                "{file}:{}: reverse the shared logical-axis helper instead: {line}",
                index + 1
            );
        }
    }
    assert!(
        KERNEL.contains("pub fn native_axis_slot("),
        "schema_kernel.rs must own the reversed logical-axis mapping"
    );
    let native_axes = without_line_comments(item(&top_level_fns(FORMAT), "native_axes"));
    assert!(
        native_axes.contains("native_axis_slot(") && !native_axes.contains("rev()"),
        "format.rs::native_axes must delegate the reversal to native_axis_slot"
    );
}

#[test]
fn collection_payload_checks_take_an_explicit_kind() {
    const COLLECTIONS: &str = include_str!("../src/collections.rs");

    // #177: the payload limit check must not classify its caller by the
    // operation id, so adding a named or read operation cannot miss a limit.
    let fns = top_level_fns(COLLECTIONS);
    let check = item(&fns, "check_mpi_global_payload");
    assert!(
        !check.contains("matches!(operation"),
        "check_mpi_global_payload must take an explicit kind instead of matching operation ids"
    );
}

#[test]
fn hdf5_metadata_mismatch_uses_one_gated_agreement() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");

    // #180: a metadata check that agrees its local boolean and then decides
    // `MetadataMismatch` in place makes the false rank and the true rank return
    // different public variants. Every such decision must go through one gate
    // that agrees both directions (mixed included) before the mismatch.
    let divergent: Vec<String> = top_level_fns(HDF5)
        .into_iter()
        .filter(|(_, body)| {
            body.contains("agree_phase(") && body.contains("IoError::MetadataMismatch")
        })
        .map(|(name, _)| name)
        .collect();
    assert!(
        divergent.is_empty(),
        "metadata mismatch decisions must not be decided beside a bare agree_phase; still local in {divergent:?}"
    );

    // The gate itself must see both min and max, so a mixed result is a
    // `MetadataMismatch` on every rank instead of `CollectivePrecondition` on
    // the ranks whose local check passed. A rank carrying its own local error
    // (for example `IncompleteFile`) must not split the mixed result either.
    let gates: Vec<(String, String)> = top_level_fns(HDF5)
        .into_iter()
        .filter(|(_, body)| {
            body.contains("collective_state(") && body.contains("IoError::MetadataMismatch")
        })
        .collect();
    assert!(
        !gates.is_empty(),
        "one metadata gate must turn a mixed agreement into MetadataMismatch on every rank"
    );
    for (name, body) in &gates {
        let body = without_line_comments(body);
        assert!(
            body.contains(", mixed)")
                || body.contains(", mixed ")
                || body.contains("mixed)")
                || body.contains("mixed {"),
            "{name} must retain the mixed flag from collective_state"
        );
        assert!(
            !body.contains("_mixed"),
            "{name} must decide from the mixed flag, not discard it"
        );
        assert!(
            body.contains("if mixed") || body.contains("mixed =>") || body.contains("mixed {"),
            "{name} must branch on the mixed result before falling back to a local error"
        );
        let mixed_branch = body
            .find("if mixed")
            .or_else(|| body.find("mixed =>"))
            .unwrap_or(0);
        let local_error = body.find("error.unwrap_or").unwrap_or(body.len());
        let mismatch = body.find("MetadataMismatch").unwrap_or(body.len());
        assert!(
            mixed_branch < mismatch && mismatch < local_error,
            "{name} must return MetadataMismatch for a mixed result before using a local error"
        );
    }
}

#[test]
fn payload_byte_transfers_share_one_native_helper() {
    const FFI: &str = include_str!("../src/ffi.rs");

    // #186: count conversion, status initialization and byte_transfer_result
    // belong to one helper; the four payload calls only pick the MPI entry
    // point. The empty-slice pointer rule then cannot differ between them.
    let fns = top_level_fns(FFI);
    let payload = [
        "file_write_all",
        "file_write_independent",
        "file_read_independent",
        "file_read_all",
    ];
    for name in payload {
        let body = item(&fns, name);
        for token in [
            "MaybeUninit",
            "byte_transfer_result(",
            "ffi::MPI_File_write",
            "ffi::MPI_File_read",
        ] {
            assert!(
                !body.contains(token),
                "`{name}` must delegate its native byte transfer instead of owning `{token}`"
            );
        }
    }
    let bodies: Vec<&str> = payload.iter().map(|name| item(&fns, name)).collect();
    let shared: Vec<String> = fns
        .iter()
        .map(|(name, _)| name.clone())
        .filter(|candidate| {
            !payload.contains(&candidate.as_str())
                && bodies
                    .iter()
                    .all(|body| body.contains(&format!("{candidate}(")))
        })
        .collect();
    assert_eq!(
        shared.len(),
        1,
        "the four payload transfers must share exactly one native helper, found {shared:?}"
    );
}

#[test]
fn single_value_agreements_and_file_size_mismatch_are_shared() {
    const OPTIONS: &str = include_str!("../src/options.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const MPI: &str = include_str!("../src/mpi_io.rs");

    // #187: the hand-written min/max pairs for a single value are replaced by
    // the existing `agree_values`, whose two all-reduces and comparison rule
    // stay unchanged.
    for (file, src, marker) in [
        (
            "options.rs",
            OPTIONS,
            "comm.all_reduce_into(&length, &mut max",
        ),
        (
            "named_mpi.rs",
            NAMED,
            "comm.all_reduce_into(&local_size, &mut max_size",
        ),
        (
            "mpi_io.rs",
            MPI,
            "comm.all_reduce_into(&file_size, &mut maximum_size",
        ),
    ] {
        assert!(
            !src.contains(marker),
            "{file} must agree a single value through the shared helper instead of `{marker}`"
        );
        assert!(
            src.contains("agree_values("),
            "{file} must use the shared single-value agreement"
        );
    }

    // The triage decision: the v1 reason is the public contract, so a named
    // file whose size differs between ranks reports the same variant instead
    // of `CollectiveDescriptorMismatch`.
    assert!(
        MPI.contains("reason: \"file size differs between ranks\""),
        "the v1 reader keeps the file-size mismatch reason"
    );
    assert!(
        NAMED.contains("reason: \"file size differs between ranks\""),
        "the named scanner must report a file-size mismatch with the v1 reason"
    );
}

#[test]
fn shape_and_permutation_predicates_are_shared() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const SCHEMA: &str = include_str!("../src/hdf5_schema.rs");
    const FORMAT: &str = include_str!("../src/format.rs");
    const KERNEL: &str = include_str!("../src/format_kernel.rs");

    // #188: one zero-first, product-fits-u64 shape predicate and one
    // axis-permutation predicate, both in the extracted `format_kernel.rs`;
    // the MPI v1 reader and the HDF5 metadata readers must not each carry
    // their own copy.
    for (body, what) in [
        ("product.checked_mul(values[axis])", "shape product"),
        (
            ".try_fold(1u64, |product, value| product.checked_mul(value))",
            "shape product",
        ),
        ("seen[index] = true", "axis permutation"),
    ] {
        let copies: usize = [MPI, SCHEMA, FORMAT]
            .iter()
            .map(|src| src.matches(body).count())
            .sum();
        assert_eq!(
            copies, 0,
            "the {what} predicate belongs in format_kernel.rs, found {copies} copies elsewhere"
        );
    }
    for body in ["product.checked_mul(values[axis])", "seen[index] = true"] {
        assert_eq!(
            KERNEL.matches(body).count(),
            1,
            "format_kernel.rs must define `{body}` exactly once"
        );
    }
    for (file, src) in [("mpi_io.rs", MPI), ("hdf5_schema.rs", SCHEMA)] {
        for call in [
            "format_kernel::valid_shape(",
            "format_kernel::is_permutation(",
            "format_kernel::element_count_u64_two(",
        ] {
            assert!(src.contains(call), "{file} must delegate to `{call}`");
        }
    }
}

#[test]
fn hdf5_agreement_state_is_one_enum_not_settings_flags() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");

    // #191: the three reachable descriptor/options states live in one enum.
    // Restoring either bool as a second source would let a new entry point
    // skip a collective by choosing the wrong flag combination.
    for field in ["descriptor_agreed: bool", "options_agreed: bool"] {
        assert!(
            !HDF5.contains(field),
            "Hdf5Settings must not keep a second `{field}` agreement source"
        );
    }
    assert_eq!(
        HDF5.matches("pub(crate) enum Agreement").count(),
        1,
        "the agreement state must have one enum definition"
    );
    for variant in ["Fresh,", "Descriptor,", "DescriptorAndOptions,"] {
        assert!(
            HDF5.contains(variant),
            "the agreement enum must keep its `{}` state",
            variant.trim_end_matches(',')
        );
    }
    assert!(
        HDF5.contains("pub agreement: Agreement"),
        "Hdf5Settings must carry the agreement enum, not loose booleans"
    );
    for stale in ["settings.descriptor_agreed", "settings.options_agreed"] {
        assert!(
            !HDF5.contains(stale),
            "call sites must read the agreement enum instead of `{stale}`"
        );
    }
}

#[test]
fn session_open_agrees_the_path_once() {
    const SESSION: &str = include_str!("../src/hdf5_io/session.rs");
    const HDF5: &str = include_str!("../src/hdf5_io.rs");
    const CATALOG: &str = include_str!("../src/catalog.rs");
    const MPI: &str = include_str!("../src/mpi_io.rs");

    // #189: the session open converted and agreed the path itself and then
    // called `path_cstring`, which repeated the conversion and the content
    // agreement. One open must agree the path content once, and the external
    // file name keeps the descriptor bound (64 KiB), not the tree MAX_PATH.
    let open = fn_brace_slice(SESSION, "open");
    assert!(
        !open.contains("agree_bytes(") && !open.contains("agree_path_content("),
        "session open must not agree the path content a second time"
    );
    assert_eq!(
        open.matches("path_cstring(").count(),
        1,
        "session open must use the shared path conversion exactly once"
    );
    assert!(
        !open.contains("cfg(unix)") && !open.contains("path.as_os_str"),
        "session open must not own its own path byte conversion"
    );
    assert!(
        open.contains("\"session file path\""),
        "the non-empty/NUL path agreement and its phase name stay in the session open"
    );
    assert!(
        open.contains("MAX_DESCRIPTOR_BYTES")
            && !open.contains("MAX_PATH")
            && !SESSION.contains("fn agree_path_content"),
        "the external session path must use the 64 KiB descriptor bound, not the tree MAX_PATH"
    );

    // `path_bytes` is the only byte conversion, and it is not duplicated in
    // the HDF5 path helper.
    assert_eq!(
        MPI.matches("pub(crate) fn path_bytes").count(),
        1,
        "path_bytes must remain the one byte conversion"
    );
    assert!(
        !HDF5.contains("path.as_os_str") && !HDF5.contains("cfg(unix)"),
        "the HDF5 path helper must delegate its byte conversion to path_bytes"
    );
    assert!(
        HDF5.contains("path_bytes("),
        "the HDF5 path helper must call path_bytes"
    );

    // #189: the catalog path is agreed once end to end. `read_hdf5_catalog`
    // already agrees the path before opening, so `inspect_catalog` must not
    // repeat the content agreement; alternatively the catalog entry point may
    // leave the path agreement to `inspect_catalog`. Either way, one content
    // agreement remains.
    let hdf5_fns = top_level_fns(HDF5);
    let inspect = item(&hdf5_fns, "inspect_catalog");
    let path_call = call_body(inspect, "path_cstring");
    let arguments = path_call
        .trim_end_matches(')')
        .trim()
        .trim_end_matches(',')
        .trim();
    let last_argument = arguments
        .rsplit(',')
        .next()
        .expect("path_cstring arguments")
        .trim();
    let inspect_skips_content = last_argument == "true";
    assert!(
        last_argument == "true" || last_argument == "false",
        "inspect_catalog must pass path_cstring its content_agreed argument: {path_call}"
    );
    let catalog_fns = top_level_fns(CATALOG);
    let catalog_entry = item(&catalog_fns, "read_hdf5_catalog");
    let content_agreements =
        usize::from(catalog_entry.contains("agree_path(")) + usize::from(!inspect_skips_content);
    assert_eq!(
        content_agreements,
        1,
        "read_hdf5_catalog must agree the path content exactly once, found \
         {content_agreements} (read_hdf5_catalog agree_path={}, inspect_catalog \
         skips content={inspect_skips_content})",
        catalog_entry.contains("agree_path(")
    );
}

#[test]
fn scalar_code_width_table_lives_in_format() {
    const FORMAT: &str = include_str!("../src/format.rs");
    const CATALOG: &str = include_str!("../src/catalog.rs");
    const SCHEMA: &str = include_str!("../src/hdf5_schema.rs");

    // #190: one code/width table. `ScalarType` and the HDF5 scalar selection
    // must derive their values from it instead of carrying their own arms.
    for arm in [
        "Self::I8 => 1,",
        "Self::ComplexF32 => 11,",
        "Self::ComplexF32 => 8,",
        "Self::ComplexF64 => 16,",
    ] {
        assert!(
            !CATALOG.contains(arm),
            "catalog.rs must derive `{arm}` from the shared table"
        );
    }
    for arm in [
        "11 => (*H5T_IEEE_F32LE, true, 8)",
        "12 => (*H5T_IEEE_F64LE, true, 16)",
    ] {
        assert!(
            !SCHEMA.contains(arm),
            "hdf5_schema.rs must derive `{arm}` from the shared table"
        );
    }
    assert!(
        FORMAT.contains("Complex<f32>") && FORMAT.contains("Complex<f64>"),
        "format.rs must own the scalar code/width table"
    );
}

/// Leading crate-doc prose as paragraphs: leading blank lines and crate
/// attributes are skipped, later `//!` lines are not collected, and doc
/// examples are skipped so their hidden `#` lines cannot become prose.
fn crate_doc_paragraphs(src: &str) -> Vec<String> {
    let mut prose = String::new();
    let mut fence: Option<(char, usize)> = None;
    for line in src
        .lines()
        .skip_while(|line| line.trim().is_empty() || line.starts_with("#!"))
        .take_while(|line| line.starts_with("//!"))
    {
        let line = line.trim_start_matches("//!").trim_start();
        let marker = line.chars().next().filter(|c| matches!(*c, '`' | '~'));
        let run = marker.map_or(0, |marker| {
            line.chars().take_while(|c| *c == marker).count()
        });
        if let Some((open_marker, open_len)) = fence {
            if marker == Some(open_marker) && run >= open_len && line[run..].trim().is_empty() {
                fence = None;
                prose.push_str("\n\n");
            }
            continue;
        }
        if let Some(marker) = marker.filter(|_| run >= 3) {
            fence = Some((marker, run));
            prose.push_str("\n\n");
            continue;
        }
        prose.push_str(line);
        prose.push('\n');
    }
    prose
        .split("\n\n")
        .map(|paragraph| paragraph.trim().lines().collect::<Vec<_>>().join(" "))
        .filter(|paragraph| !paragraph.is_empty())
        .collect()
}

fn unique_paragraph<'a>(paragraphs: &'a [String], anchors: &[&str]) -> Option<&'a str> {
    let mut matching = paragraphs
        .iter()
        .filter(|paragraph| anchors.iter().all(|anchor| paragraph.contains(*anchor)));
    let first = matching.next()?;
    matching.next().is_none().then_some(first.as_str())
}

/// The one dataset path code span in a current dataset-description paragraph.
fn dataset_path(paragraph: &str) -> Option<&str> {
    let mut paths = paragraph
        .split_inclusive('`')
        .skip(1)
        .step_by(2)
        .filter_map(|span| span.strip_suffix('`'))
        .filter(|span| span.starts_with('/'));
    let path = paths.next()?;
    paths.next().is_none().then_some(path)
}

/// The single version token between the MPI intro's `APIs store one` and
/// `little-endian`; an absent or differently versioned payload is `None`.
fn payload_version(paragraph: &str) -> Option<&str> {
    let mut words = paragraph
        .split_once("APIs store one ")?
        .1
        .split_whitespace();
    let version = words.next()?;
    (words.next() == Some("little-endian")).then_some(version)
}

#[test]
fn public_io_rustdoc_tracks_v4_column_major_contract() {
    const LIB: &str = include_str!("../src/lib.rs");
    const MPI_INTRO: &str = "The original `write_mpi` / `read_mpi` APIs store one ";

    let paragraphs = crate_doc_paragraphs(LIB);
    let current_mpi = paragraphs
        .iter()
        .filter(|paragraph| paragraph.starts_with(MPI_INTRO))
        .cloned()
        .collect::<Vec<_>>();
    let mpi = unique_paragraph(&current_mpi, &[]).unwrap_or("");
    let serial = unique_paragraph(
        &paragraphs,
        &[
            "`write_hdf5_serial(",
            "`read_hdf5_serial(",
            "accept shape slices",
        ],
    )
    .unwrap_or("");
    let parallel = unique_paragraph(
        &paragraphs,
        &[
            "`parallel-hdf5`",
            "provides the same two operations",
            "dataset",
        ],
    )
    .unwrap_or("");
    let serial_path = dataset_path(serial);
    let parallel_path = dataset_path(parallel);

    let mpi_v4 = payload_version(mpi) == Some("v4");
    let column_major = mpi.contains("column-major")
        && mpi.contains("[spatial..., extra...]")
        && mpi.contains("first axis fastest");
    let hdf5_v4 =
        serial_path == Some("/pencil_io_v4/data") && parallel_path == Some("/pencil_io_v4/data");
    let obsolete_order =
        mpi.contains("row-major payload") || mpi.contains("[extra..., spatial...]");
    let obsolete_hdf5 =
        serial_path == Some("/pencil_io_v1/data") || parallel_path == Some("/pencil_io_v1/data");

    assert!(
        mpi_v4 && column_major && hdf5_v4 && !obsolete_order && !obsolete_hdf5,
        "DOC_IO_V4_LAYOUT_CONTRACT mpi_v4={mpi_v4} column_major={column_major} \
         hdf5_v4={hdf5_v4} obsolete_order={obsolete_order} \
         obsolete_hdf5={obsolete_hdf5}"
    );
}

#[cfg(feature = "parallel-hdf5")]
mod hdf5_metadata_regressions {
    use std::path::Path;

    use super::support::{cleanup_owned_temp_dir, owned_temp_dir, root_status};
    use hdf5_metno::{Dataset, Extents, File};
    use mpi::collective::{CommunicatorCollectives, Root};
    use mpi::traits::*;
    use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
    use pencil_io::{
        Hdf5FileSession, MpiFileSession, MpiIoOptions, MpiSessionError, ScalarType, read_hdf5,
        read_hdf5_catalog, read_hdf5_serial,
    };

    const COMMIT_MARKER: u64 = 0x434f_4d4d_4954_5445;

    fn h5<T>(result: hdf5_metno::Result<T>) -> Result<T, String> {
        result.map_err(|error| error.to_string())
    }

    fn write_u64_attr(dataset: &Dataset, name: &str, values: &[u64]) -> Result<(), String> {
        let _ = dataset.delete_attr(name);
        if values.len() == 1 {
            let attribute = h5(dataset.new_attr::<u64>().create(name))?;
            h5(attribute.as_writer().write_scalar(&values[0]))
        } else {
            let attribute = h5(dataset.new_attr::<u64>().shape(values.len()).create(name))?;
            h5(attribute.as_writer().write_raw(values))
        }
    }

    /// Creates a chunked f64 dataset through the native HDF5 API. Chunked
    /// storage is metadata-only until a chunk is written, and avoiding the
    /// high-level builder keeps `Extents::size` from multiplying a deliberately
    /// overflowing metadata shape.
    fn create_chunked_f64_dataset(
        group: &hdf5_metno::Group,
        name: &str,
        shape: &[usize],
    ) -> Result<Dataset, String> {
        use hdf5_metno_sys::{h5d, h5p, h5s};

        let dims: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let chunks: Vec<u64> = vec![1; dims.len()];
        hdf5_metno::sync::sync(|| {
            let name = std::ffi::CString::new(name).map_err(|error| error.to_string())?;
            // SAFETY: dims/chunks are rank-sized arrays; every handle returned
            // by HDF5 is closed below, and the dataset is RAII-owned after
            // from_id.
            unsafe {
                let space =
                    h5s::H5Screate_simple(dims.len() as i32, dims.as_ptr(), std::ptr::null());
                if space < 0 {
                    return Err("H5Screate_simple".to_owned());
                }
                let dcpl = h5p::H5Pcreate(*hdf5_metno::globals::H5P_DATASET_CREATE);
                if dcpl < 0 {
                    let _ = h5s::H5Sclose(space);
                    return Err("H5Pcreate".to_owned());
                }
                let chunk_code = h5p::H5Pset_chunk(dcpl, dims.len() as i32, chunks.as_ptr());
                let did = h5d::H5Dcreate2(
                    group.id(),
                    name.as_ptr(),
                    *hdf5_metno::globals::H5T_IEEE_F64LE,
                    space,
                    h5p::H5P_DEFAULT,
                    dcpl,
                    h5p::H5P_DEFAULT,
                );
                let _ = h5p::H5Pclose(dcpl);
                let _ = h5s::H5Sclose(space);
                if chunk_code < 0 || did < 0 {
                    return Err(format!("H5Dcreate2 chunk={chunk_code} id={did}"));
                }
                hdf5_metno::from_id(did).map_err(|error| error.to_string())
            }
        })
    }

    /// Writes one v4 HDF5 dataset with explicit metadata. Shapes are metadata
    /// only: the dataset uses chunked storage and is never written.
    fn write_fixture(
        path: &Path,
        group_name: &str,
        dataset_name: &str,
        extra: &[u64],
        global: &[u64],
        grid: &[u64],
    ) -> Result<(), String> {
        let file = h5(File::create(path))?;
        let group = h5(file.create_group(group_name))?;
        let shape: Vec<usize> = global
            .iter()
            .chain(extra)
            .rev()
            .map(|&extent| usize::try_from(extent).map_err(|error| error.to_string()))
            .collect::<Result<_, _>>()?;
        let dataset = create_chunked_f64_dataset(&group, dataset_name, &shape)?;
        let rank = global.len() as u64;
        let permutation: Vec<u64> = (0..rank).collect();
        write_u64_attr(&dataset, "pencil_io_version", &[4])?;
        write_u64_attr(&dataset, "pencil_io_commit", &[COMMIT_MARKER])?;
        write_u64_attr(&dataset, "pencil_io_n", &[rank])?;
        write_u64_attr(&dataset, "pencil_io_type", &[ScalarType::F64.code()])?;
        write_u64_attr(
            &dataset,
            "pencil_io_width",
            &[ScalarType::F64.width() as u64],
        )?;
        write_u64_attr(&dataset, "pencil_io_extra_rank", &[extra.len() as u64])?;
        if !extra.is_empty() {
            write_u64_attr(&dataset, "pencil_io_extra_shape", extra)?;
        }
        write_u64_attr(&dataset, "pencil_io_global_shape", global)?;
        write_u64_attr(&dataset, "pencil_io_writer_grid", grid)?;
        write_u64_attr(&dataset, "pencil_io_writer_permutation", &permutation)?;
        h5(file.flush())?;
        h5(file.close())
    }

    /// Replaces one u64 attribute with an `H5S_NULL` dataspace of the same
    /// type. Reading it must be rejected as malformed, not treated as a scalar
    /// zero.
    fn replace_with_null_dataspace(
        path: &Path,
        group_name: &str,
        dataset_name: &str,
        attribute: &str,
    ) -> Result<(), String> {
        let file = h5(File::open_rw(path))?;
        let group = h5(file.group(group_name))?;
        let dataset = h5(group.dataset(dataset_name))?;
        let _ = dataset.delete_attr(attribute);
        let null = h5(dataset
            .new_attr::<u64>()
            .shape(Extents::null())
            .create(attribute))?;
        drop(null);
        h5(file.flush())?;
        h5(file.close())
    }

    /// Opens a session tree, catalogs it, and always closes it collectively
    /// before returning. Dropping an open session aborts by design.
    fn session_catalog(
        path: &Path,
        comm: &mpi::topology::CartesianCommunicator,
    ) -> Result<Vec<pencil_io::DatasetInfo>, String> {
        let mut session = Hdf5FileSession::open_read(path, comm, &MpiIoOptions::default())
            .map_err(|error| error.to_string())?;
        let catalog = session.catalog().map_err(|error| error.to_string());
        let closed = session.close().map_err(|error| error.to_string());
        let catalog = catalog?;
        closed?;
        Ok(catalog)
    }

    /// Runs a rank-zero operation and broadcasts its success flag so every
    /// rank reaches the same assertion and the same cleanup barrier.
    fn root_ok<C, F>(world: &C, operation: F) -> bool
    where
        C: Communicator + CommunicatorCollectives,
        F: FnOnce() -> Result<(), String>,
    {
        let mut ok = i32::from(if world.rank() == 0 {
            operation().is_ok()
        } else {
            true
        });
        world.process_at_rank(0).broadcast_into(&mut ok);
        ok == 1
    }

    fn expect_accept<T, E: std::fmt::Debug>(
        failures: &mut Vec<String>,
        label: &str,
        result: Result<T, E>,
    ) {
        if let Err(error) = result {
            failures.push(format!("{label}: expected acceptance, got {error:?}"));
        }
    }

    fn expect_reject<T: std::fmt::Debug, E>(
        failures: &mut Vec<String>,
        label: &str,
        result: Result<T, E>,
    ) {
        if let Ok(value) = result {
            failures.push(format!("{label}: expected rejection, got {value:?}"));
        }
    }

    /// #110: an MPI hint is advisory and may be ignored. A successful read
    /// must publish the file values; an actual `MpiSessionError::Io` must keep
    /// the destination unchanged and must not be wrapped as `Named(..)`.
    fn session_read_keeps_the_io_variant_or_publishes_values<C>(
        world: &C,
        directory: &Path,
        failures: &mut Vec<String>,
    ) where
        C: Communicator + CommunicatorCollectives,
    {
        let size = usize::try_from(world.size()).expect("world size fits usize");
        let topology = MpiTopology::<1>::new(world, [size]).expect("1-D process grid");
        let comm = topology.communicator();
        let pencil = || Pencil::<1, 1>::new(topology.clone(), [4], [0]).expect("1-D pencil");
        let path = directory.join("session-payload-variant.pio");

        let source =
            PencilArray::from_elem(pencil(), ExtraShape::scalar(), 11i32).expect("source array");
        let mut session = match MpiFileSession::create(comm, &path, &MpiIoOptions::default()) {
            Ok(session) => session,
            Err(error) => {
                failures.push(format!("session create: {error:?}"));
                return;
            }
        };
        let written = session.write_named("data", source.view());
        let closed = session.close();
        if let Err(error) = written {
            failures.push(format!("session write: {error:?}"));
        }
        if let Err(error) = closed {
            failures.push(format!("session close after write: {error:?}"));
            return;
        }

        let large_buffer_hint =
            MpiIoOptions::default().hint("cb_buffer_size", "1000000000000000000");
        let mut reader = match MpiFileSession::open_read(comm, &path, &large_buffer_hint) {
            Ok(session) => session,
            Err(error) => {
                failures.push(format!("session open for read: {error:?}"));
                return;
            }
        };
        let mut target = PencilArray::from_elem(pencil(), ExtraShape::scalar(), -1i32)
            .expect("destination array");
        let before = target.as_slice().to_vec();
        let read = reader.read_named("data", target.view_mut());
        let closed = reader.close();
        match read {
            Ok(()) => {
                if target.as_slice().iter().any(|&value| value != 11) {
                    failures.push("successful session read published incorrect values".to_owned());
                }
            }
            Err(MpiSessionError::Io(error)) => {
                if target.as_slice() != before.as_slice() {
                    failures.push(format!(
                        "failed session read ({error:?}) modified its destination"
                    ));
                }
            }
            Err(error) => failures.push(format!(
                "session read error must retain the MpiSessionError::Io variant: {error:?}"
            )),
        }
        if let Err(error) = closed {
            failures.push(format!("session close after read: {error:?}"));
        }
    }

    #[test]
    fn hdf5_empty_shape_and_null_dataspace_acceptance_is_shared() {
        let universe = mpi::initialize().expect("one MPI initialization per process");
        let world = universe.world();
        let size = usize::try_from(world.size()).expect("world size fits usize");
        let grid = [size as u64];
        let directory = owned_temp_dir(&world, "pencil-io-metadata-regressions");
        let mut failures = Vec::new();

        // Runs first: the #110 portable result contract shares this process's
        // single MPI initialization, and collecting failures keeps the HDF5
        // metadata regressions below executing.
        session_read_keeps_the_io_variant_or_publishes_values(&world, &directory, &mut failures);

        let topology = MpiTopology::<1>::new(&world, [size]).expect("1-D process grid");
        let comm = topology.communicator();

        // #111 defect 1: global [2^32] and extra [2^32, 0]. The final element
        // count is zero, but the combined global/extra product overflows u64
        // before the trailing zero is reached. The dataset itself has zero
        // elements, so only metadata is exercised.
        let empty_path = directory.join("empty-after-overflow.h5");
        let empty_tree = directory.join("empty-after-overflow-tree.h5");
        root_status(&world, || {
            write_fixture(
                &empty_path,
                "pencil_io_v4",
                "data",
                &[1u64 << 32, 0],
                &[1u64 << 32],
                &grid,
            )?;
            write_fixture(
                &empty_tree,
                "pencil_io_tree_v4",
                "x",
                &[1u64 << 32, 0],
                &[1u64 << 32],
                &grid,
            )
        });
        world.barrier();
        let mut serial_destination: [f64; 0] = [];
        let serial_ok = root_ok(&world, || {
            read_hdf5_serial(
                &empty_path,
                &[1usize << 32],
                &[1usize << 32, 0],
                &mut serial_destination,
            )
            .map_err(|error| {
                eprintln!("serial empty-shape read error: {error:?}");
                error.to_string()
            })
        });
        if !serial_ok {
            failures.push(
                "serial read: trailing zero after overflowing extents was rejected".to_owned(),
            );
        }
        let pencil =
            Pencil::<1, 1>::new(topology.clone(), [1usize << 32], [0]).expect("1-D pencil");
        let mut parallel_destination = PencilArray::from_elem(
            pencil.clone(),
            ExtraShape::new([1usize << 32, 0]).unwrap(),
            0.0f64,
        )
        .expect("zero-element destination");
        expect_accept(
            &mut failures,
            "parallel read: trailing zero after overflowing extents",
            read_hdf5(&empty_path, parallel_destination.view_mut()),
        );
        expect_accept(
            &mut failures,
            "catalog: trailing zero after overflowing extents",
            read_hdf5_catalog(&empty_path, comm),
        );
        expect_accept(
            &mut failures,
            "session catalog: trailing zero after overflowing extents",
            session_catalog(&empty_tree, comm),
        );

        // The session catalog historically started the byte product from the
        // scalar width instead of one. With extra shape [2^30, 0] and global
        // [2^32] the catalog accepts (the zero is reached before the width)
        // but the session rejects (8 * 2^32 * 2^30 overflows before the zero).
        // All four readers must accept the same empty data.
        let width_path = directory.join("empty-width-first.h5");
        let width_tree = directory.join("empty-width-first-tree.h5");
        root_status(&world, || {
            write_fixture(
                &width_path,
                "pencil_io_v4",
                "data",
                &[1u64 << 30, 0],
                &[1u64 << 32],
                &grid,
            )?;
            write_fixture(
                &width_tree,
                "pencil_io_tree_v4",
                "x",
                &[1u64 << 30, 0],
                &[1u64 << 32],
                &grid,
            )
        });
        world.barrier();
        let mut serial_destination: [f64; 0] = [];
        let serial_ok = root_ok(&world, || {
            read_hdf5_serial(
                &width_path,
                &[1usize << 32],
                &[1usize << 30, 0],
                &mut serial_destination,
            )
            .map_err(|error| {
                eprintln!("serial width-first read error: {error:?}");
                error.to_string()
            })
        });
        if !serial_ok {
            failures.push("serial read: width-first empty shape was rejected".to_owned());
        }
        let mut parallel_destination =
            PencilArray::from_elem(pencil, ExtraShape::new([1usize << 30, 0]).unwrap(), 0.0f64)
                .expect("zero-element destination");
        expect_accept(
            &mut failures,
            "parallel read: width-first empty shape",
            read_hdf5(&width_path, parallel_destination.view_mut()),
        );
        expect_accept(
            &mut failures,
            "catalog: width-first empty shape",
            read_hdf5_catalog(&width_path, comm),
        );
        expect_accept(
            &mut failures,
            "session catalog: width-first empty shape",
            session_catalog(&width_tree, comm),
        );

        // The same acceptance rule must still reject a nonzero product that
        // overflows u64. Catalog and session read metadata only; their stored
        // dataset shape matches the overflowing metadata exactly.
        let overflow_path = directory.join("nonzero-overflow.h5");
        let overflow_tree = directory.join("nonzero-overflow-tree.h5");
        root_status(&world, || {
            write_fixture(
                &overflow_path,
                "pencil_io_v4",
                "data",
                &[],
                &[1u64 << 32, 1u64 << 32],
                &[1, 1],
            )?;
            write_fixture(
                &overflow_tree,
                "pencil_io_tree_v4",
                "x",
                &[],
                &[1u64 << 32, 1u64 << 32],
                &[1, 1],
            )
        });
        world.barrier();
        expect_reject(
            &mut failures,
            "catalog: nonzero product overflow",
            read_hdf5_catalog(&overflow_path, comm),
        );
        expect_reject(
            &mut failures,
            "session catalog: nonzero product overflow",
            session_catalog(&overflow_tree, comm),
        );

        // #111 defect 2: the extra-rank attribute is a scalar zero on disk.
        // Replacing it with an H5S_NULL dataspace of the same u64 type must be
        // rejected by all four readers; only a scalar dataspace carries the
        // one-element value.
        let null_path = directory.join("null-extra-rank.h5");
        let null_tree = directory.join("null-extra-rank-tree.h5");
        root_status(&world, || {
            write_fixture(&null_path, "pencil_io_v4", "data", &[], &[4], &grid)?;
            replace_with_null_dataspace(
                &null_path,
                "pencil_io_v4",
                "data",
                "pencil_io_extra_rank",
            )?;
            write_fixture(&null_tree, "pencil_io_tree_v4", "x", &[], &[4], &grid)?;
            replace_with_null_dataspace(
                &null_tree,
                "pencil_io_tree_v4",
                "x",
                "pencil_io_extra_rank",
            )
        });
        world.barrier();
        let mut serial_destination = [-1.0f64; 4];
        let serial_rejected = root_ok(&world, || {
            match read_hdf5_serial(&null_path, &[4], &[], &mut serial_destination) {
                Ok(()) => Err("H5S_NULL scalar attribute was accepted".to_owned()),
                Err(error) => {
                    eprintln!("serial null-dataspace read rejected: {error:?}");
                    Ok(())
                }
            }
        });
        if !serial_rejected {
            failures.push("serial read: H5S_NULL scalar attribute was accepted".to_owned());
        }
        let pencil = Pencil::<1, 1>::new(topology.clone(), [4], [0]).expect("1-D pencil");
        let mut parallel_destination =
            PencilArray::from_elem(pencil, ExtraShape::scalar(), -1.0f64)
                .expect("four-element destination");
        expect_reject(
            &mut failures,
            "parallel read: H5S_NULL scalar attribute",
            read_hdf5(&null_path, parallel_destination.view_mut()),
        );
        expect_reject(
            &mut failures,
            "catalog: H5S_NULL scalar attribute",
            read_hdf5_catalog(&null_path, comm),
        );
        expect_reject(
            &mut failures,
            "session catalog: H5S_NULL scalar attribute",
            session_catalog(&null_tree, comm),
        );

        cleanup_owned_temp_dir(&world, &directory);
        assert!(
            failures.is_empty(),
            "#111 HDF5 metadata acceptance regressions:\n{}",
            failures.join("\n")
        );
    }
}

#[test]
fn serial_hdf5_and_chunked_use_zero_first_element_counts() {
    const SERIAL: &str = include_str!("../src/serial_hdf5.rs");
    const CHUNKED: &str = include_str!("../src/chunked.rs");

    let serial_fns = top_level_fns(SERIAL);
    let layout = without_line_comments(item(&serial_fns, "layout"));
    let global_at = layout
        .find("let global_elements = element_count(global)?;")
        .expect("serial layout must validate global_shape before combining extra_shape");
    let zero_at = layout
        .find("global_elements == 0 || extra.contains(&0)")
        .expect("serial layout must short-circuit zero combined counts before extra_shape product");
    let extra_at = layout
        .find("element_count(extra)?")
        .expect("serial layout must compute extra_shape product for nonzero shapes");
    assert!(
        global_at < zero_at && zero_at < extra_at,
        "serial layout must validate global, short-circuit zero, then multiply extra: {layout}"
    );

    let chunked_fns = top_level_fns(CHUNKED);
    let product = without_line_comments(item(&chunked_fns, "product"));
    let contains_zero = product
        .find("contains(&0)")
        .expect("chunked product must short-circuit zero extents");
    let fold = product
        .find("checked_mul")
        .expect("chunked product must keep checked multiplication");
    assert!(
        contains_zero < fold,
        "chunked product must check for zero before multiplying: {product}"
    );
}

#[test]
fn hdf5_session_fail_stop_closes_do_not_return_results() {
    const SESSION: &str = include_str!("../src/hdf5_io/session.rs");
    const TREE: &str = include_str!("../src/hdf5_io/session/tree.rs");
    const DATA: &str = include_str!("../src/hdf5_io/session/data.rs");

    let close_native = fn_brace_slice(SESSION, "close_native");
    let close_native_sig = close_native
        .split('{')
        .next()
        .expect("close_native signature");
    assert!(
        !close_native_sig.contains("->"),
        "Hdf5FileSession::close_native fail-stops on failure and must return (): {close_native_sig}"
    );

    let session_fns = top_level_fns(SESSION);
    let close_group = item(&session_fns, "close_group");
    let close_group_sig = close_group
        .split('{')
        .next()
        .expect("close_group signature");
    assert!(
        !close_group_sig.contains("->"),
        "close_group fail-stops on failure and must return (): {close_group_sig}"
    );

    for (file, src) in [
        ("hdf5_io/session.rs", SESSION),
        ("hdf5_io/session/tree.rs", TREE),
        ("hdf5_io/session/data.rs", DATA),
    ] {
        assert!(
            !src.contains("let cleanup = close_group(")
                && !src.contains("close_group(comm, parent)?")
                && !src.contains("close_group(self.comm, group)?"),
            "{file} must not bind or propagate a unit close_group cleanup"
        );
        assert!(
            !src.contains("close_native()?"),
            "{file} must not propagate an infallible close_native"
        );
    }
}

#[test]
fn offset_byte_transfers_share_the_payload_helper() {
    const FFI: &str = include_str!("../src/ffi.rs");

    assert!(
        !FFI.contains("trait PayloadBuffer"),
        "PayloadOp must carry typed slice references directly without a PayloadBuffer cast_mut trait"
    );
    let fns = top_level_fns(FFI);
    let helper = without_line_comments(item(&fns, "byte_transfer"));
    let null_checks = helper.matches("is_empty()").count() + helper.matches("len == 0").count();
    assert!(
        (1..=2).contains(&null_checks),
        "byte_transfer must centralize empty-slice null pointer selection (at most once per const/mut direction, found {null_checks}): {helper}"
    );
    for name in ["file_write_at", "file_read_at"] {
        let body = item(&fns, name);
        for token in [
            "MaybeUninit",
            "byte_transfer_result(",
            "ffi::MPI_File_write",
            "ffi::MPI_File_read",
        ] {
            assert!(
                !body.contains(token),
                "`{name}` must delegate its native byte transfer instead of owning `{token}`"
            );
        }
        assert!(
            body.contains("byte_transfer("),
            "`{name}` must delegate to `byte_transfer`: {body}"
        );
    }
}

#[test]
fn mpi_preparation_agreement_lives_in_one_helper() {
    const MPI: &str = include_str!("../src/mpi_io.rs");
    const NAMED: &str = include_str!("../src/named_mpi.rs");

    let named_fns = top_level_fns(NAMED);
    let record = without_line_comments(item(&named_fns, "record"));
    assert!(
        !record.contains("all_reduce_into("),
        "named_mpi::record must use the shared preparation agreement instead of its own all_reduce_into: {record}"
    );
    assert!(
        record.contains("agree_mpi_preparation_with(")
            && record.contains("mpi_preparation_error_with("),
        "named_mpi::record must delegate to agree_mpi_preparation_with and mpi_preparation_error_with: {record}"
    );
    let agree_at = record
        .find("agree_mpi_preparation_with(")
        .expect("named_mpi::record must call agree_mpi_preparation_with");
    let after_agree = &record[agree_at..];
    let priority_guard = after_agree
        .find("IoError::SizeLimit")
        .expect("named_mpi::record must prioritize global element count over non-Io errors");
    let non_io_arm = after_agree.find("Err(other) =>").expect(
        "named_mpi::record must preserve non-Io local errors when no priority error occurred",
    );
    assert!(
        priority_guard < non_io_arm,
        "global element count SizeLimit must take precedence before returning Err(other): {after_agree}"
    );

    let mpi_fns = top_level_fns(MPI);
    let shared = without_line_comments(item(&mpi_fns, "agree_mpi_preparation_with"));
    assert_eq!(
        shared.matches("all_reduce_into(").count(),
        1,
        "agree_mpi_preparation_with must keep a single max all_reduce_into: {shared}"
    );
}

#[test]
fn leaf_catalog_phases_use_two_const_tables_and_exhaustive_matches() {
    const HDF5: &str = include_str!("../src/hdf5_io.rs");

    assert!(
        HDF5.contains("struct LeafPhases {")
            && HDF5.contains("const PARALLEL_LEAF_PHASES: LeafPhases")
            && HDF5.contains("const SESSION_LEAF_PHASES: LeafPhases"),
        "leaf catalog phases must be defined in LeafPhases and two const tables"
    );

    let impl_start = HDF5
        .find("impl LeafCatalogKind {")
        .expect("impl LeafCatalogKind");
    let impl_end = HDF5[impl_start..]
        .find("\n}\n")
        .map(|offset| impl_start + offset + 3)
        .expect("end of impl LeafCatalogKind");
    let impl_body = without_line_comments(&HDF5[impl_start..impl_end]);
    assert!(
        !impl_body.contains("-> &'static str"),
        "LeafCatalogKind must not carry per-field &'static str match methods: {impl_body}"
    );
    assert!(
        !impl_body.contains("matches!("),
        "LeafCatalogKind methods must use exhaustive match instead of matches!: {impl_body}"
    );

    let fns = top_level_fns(HDF5);
    let shared = without_line_comments(item(&fns, "read_leaf_metadata"));
    let kind_branches = shared.matches("LeafCatalogKind::").count()
        + shared.matches("match kind").count()
        + shared.matches("matches!(kind").count();
    assert!(
        kind_branches <= 1,
        "read_leaf_metadata must have at most 1 kind branch, found {kind_branches}: {shared}"
    );
}

#[test]
fn named_single_and_session_share_record_append_commit_and_read_helpers() {
    const NAMED: &str = include_str!("../src/named_mpi.rs");
    const SESSION: &str = include_str!("../src/named_mpi/session.rs");

    for token in [
        "write_payload_and_commit(",
        "write_payload_error(",
        "read_payload(",
    ] {
        assert!(
            !SESSION.contains(token),
            "named_mpi/session.rs must delegate `{token}` to the shared named_mpi helper"
        );
        assert_eq!(
            NAMED.matches(token).count(),
            1,
            "named_mpi.rs must call `{token}` in one shared helper"
        );
    }

    let named_fns = top_level_fns(NAMED);
    assert!(
        item(&named_fns, "write_named").contains("append_record(")
            && item(&named_fns, "write_named").contains("finish_record_commit("),
        "named_mpi::write_named must use append_record and finish_record_commit"
    );
    assert!(
        item(&named_fns, "read_named_inner").contains("read_record_payload("),
        "named_mpi::read_named_inner must use read_record_payload"
    );

    let session_write = fn_brace_slice(SESSION, "write_named");
    assert!(
        session_write.contains("append_record(")
            && session_write.contains("finish_record_commit(")
            && !session_write.contains("CommitUncertain"),
        "MpiFileSession::write_named must use append_record and finish_record_commit: {session_write}"
    );

    let session_read = fn_brace_slice(SESSION, "read_named");
    assert!(
        session_read.contains("read_record_payload("),
        "MpiFileSession::read_named must use read_record_payload: {session_read}"
    );
}
