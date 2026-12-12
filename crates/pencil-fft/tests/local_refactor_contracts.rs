//! Structural contracts for the local R2R and DHT plans.
//!
//! These requirements only remove duplication from the implementation, so
//! there is no public behavior that can observe them. The checks therefore
//! inspect the crate sources the same way the existing `include_str`
//! contracts in `src/distributed/fftw_tests.rs` do, and each test names the
//! requirement it enforces.

const BACKEND: &str = include_str!("../src/backend.rs");
const R2R: &str = include_str!("../src/r2r.rs");
const DHT: &str = include_str!("../src/dht.rs");

/// Unit tests live in a `#[cfg(test)] mod tests` block at the end of a file.
/// Production code must not accidentally satisfy (or break) these contracts
/// through test-only mocks.
fn production(source: &str) -> &str {
    source
        .split("#[cfg(test)]\nmod tests {")
        .next()
        .unwrap_or(source)
}

fn normalized(source: &str) -> String {
    source.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns the brace-delimited block that starts at `open`.
fn brace_block(source: &str, open: usize) -> &str {
    let mut depth = 0usize;
    for (offset, character) in source[open..].char_indices() {
        match character {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &source[open..=open + offset];
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced braces at byte {open}");
}

/// Returns the body of the first function starting with `signature`.
fn body_of<'a>(source: &'a str, signature: &str) -> &'a str {
    let start = source
        .find(signature)
        .unwrap_or_else(|| panic!("missing function signature: {signature}"));
    let open = start + source[start..].find('{').expect("missing function body");
    brace_block(source, open)
}

/// Returns the bodies of all freely defined functions, nested ones included.
fn function_bodies(source: &str) -> Vec<&str> {
    let mut bodies = Vec::new();
    let mut offset = 0;
    while let Some(found) = source[offset..].find("fn ") {
        let start = offset + found;
        let Some(relative_open) = source[start..].find('{') else {
            break;
        };
        let open = start + relative_open;
        if source[start..open].contains(';') {
            offset = open;
            continue;
        }
        let body = brace_block(source, open);
        bodies.push(body);
        offset = open + body.len();
    }
    bodies
}

/// Returns the bodies of all `struct`/`enum` declarations in `source`.
fn type_bodies(source: &str) -> Vec<&str> {
    let mut bodies = Vec::new();
    let mut offset = 0;
    while offset < source.len() {
        let next = ["struct ", "enum "]
            .iter()
            .filter_map(|keyword| {
                source[offset..]
                    .find(keyword)
                    .map(|at| (offset + at, *keyword))
            })
            .min_by_key(|(at, _)| *at);
        let Some((start, _)) = next else {
            break;
        };
        let Some(relative_open) = source[start..].find('{') else {
            break;
        };
        let open = start + relative_open;
        let body = brace_block(source, open);
        bodies.push(body);
        offset = open + body.len();
    }
    bodies
}

/// #99: the backend kind and the FFTW options are held in one common type in
/// `backend.rs`; the plans delegate to it instead of storing both fields.
#[test]
fn local_plans_share_backend_kind_and_options() {
    for (name, source) in [("r2r.rs", R2R), ("dht.rs", DHT)] {
        let flat = normalized(production(source));
        assert!(
            !flat.contains("backend_options:"),
            "{name} still stores the FFTW options instead of the shared backend type"
        );
        assert!(
            !flat.contains("backend: BackendKind") && !flat.contains("backend: super::BackendKind"),
            "{name} still stores the backend kind directly instead of the shared backend type"
        );
    }
    let shared = type_bodies(production(BACKEND)).into_iter().any(|body| {
        let flat = normalized(body);
        flat.contains("BackendKind") && flat.contains("PlanOptions")
    });
    assert!(
        shared,
        "backend.rs must define the shared backend kind + options type"
    );
}

/// #101: the Hartley transform is self-paired, so backward delegates to the
/// forward implementation (and likewise in place) instead of repeating the
/// same unnormalized call.
#[test]
fn dht_backward_delegates_to_forward() {
    let source = production(DHT);
    let backward = body_of(source, "pub fn backward(");
    assert!(
        backward.contains("self.forward("),
        "DHT backward must delegate to forward"
    );
    let backward_in_place = body_of(source, "pub fn backward_in_place(");
    assert!(
        backward_in_place.contains("self.forward_in_place("),
        "DHT backward_in_place must delegate to forward_in_place"
    );
}

/// #102: identical embedding match arms are merged: DCT-II with DCT-IV and
/// DST-II with DST-IV.
#[test]
fn r2r_embedding_merges_equivalent_kind_arms() {
    let source = production(R2R);
    let block = source
        .match_indices("match kind {")
        .map(|(start, matched)| brace_block(source, start + matched.len() - 1))
        .find(|block| block.contains("put_pair"))
        .expect("R2R embedding match over R2rKind");
    let arms: Vec<String> = block
        .lines()
        .filter_map(|line| {
            line.split_once("=>")
                .map(|(pattern, _)| normalized(pattern))
        })
        .filter(|pattern| pattern.contains("R2rKind::"))
        .collect();
    let dct = arms
        .iter()
        .find(|arm| arm.contains("R2rKind::DctII"))
        .expect("DCT-II embedding arm");
    assert!(
        dct.contains("R2rKind::DctIV"),
        "DCT-II and DCT-IV embedding arms are not merged: {dct}"
    );
    let dst = arms
        .iter()
        .find(|arm| arm.contains("R2rKind::DstII"))
        .expect("DST-II embedding arm");
    assert!(
        dst.contains("R2rKind::DstIV"),
        "DST-II and DST-IV embedding arms are not merged: {dst}"
    );
}

/// #119: R2rKernel dispatch and native output shaping are shared in `r2r.rs`,
/// so adding a backend variant does not require editing `dht.rs`.
#[test]
fn dht_does_not_branch_on_r2r_backend_variants() {
    let source = production(DHT);
    assert!(
        !source.contains("native_r2r_output"),
        "dht.rs still formats native output itself"
    );
    assert!(
        !source.contains("R2rKernel::Native(_)"),
        "dht.rs still tests the native kernel variant"
    );
    for body in function_bodies(source) {
        assert!(
            !(body.contains("R2rKernel::Rust") && body.contains("R2rKernel::Native")),
            "dht.rs still branches on R2rKernel variants: {body}"
        );
    }
    assert!(
        production(R2R).contains("R2rKernel::Native"),
        "r2r.rs must own the shared variant dispatch"
    );
}

/// #239: `LocalR2rPlan` and `LocalDhtPlan` hold one shared `R2rPlanCore` for
/// construction, accessors, and batched execution instead of duplicating the
/// six core fields in both plan structs.
#[test]
fn r2r_and_dht_share_plan_core() {
    let r2r = production(R2R);
    let dht = production(DHT);
    assert!(
        r2r.contains("struct R2rPlanCore<"),
        "r2r.rs must define the shared R2rPlanCore"
    );
    for (name, source, struct_head) in [
        ("r2r.rs", r2r, "pub struct LocalR2rPlan<"),
        ("dht.rs", dht, "pub struct LocalDhtPlan<"),
    ] {
        let start = source.find(struct_head).expect(struct_head);
        let open = start + source[start..].find('{').expect("plan struct body");
        let body = normalized(brace_block(source, open));
        assert!(
            body.contains("core: R2rPlanCore<T>"),
            "{name} plan struct must embed R2rPlanCore: {body}"
        );
        for duplicated in ["line_len:", "embedding_len:", "scratch_len:", "fft:"] {
            assert!(
                !body.contains(duplicated),
                "{name} plan struct still duplicates `{duplicated}` outside R2rPlanCore: {body}"
            );
        }
    }
    assert!(
        !dht.contains("FftPlanner"),
        "dht.rs still constructs FftPlanner directly instead of R2rPlanCore"
    );
}
