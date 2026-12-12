const DISTRIBUTED_RS: &str = include_str!("../src/distributed.rs");
const R2R_RS: &str = include_str!("../src/distributed/r2r.rs");

fn before_test_module(source: &str) -> &str {
    match source.find("\n#[cfg(test)]\nmod ") {
        Some(index) => &source[..index],
        None => source,
    }
}

fn line_count(source: &str, needle: &str) -> usize {
    source.lines().filter(|line| line.contains(needle)).count()
}

#[derive(Clone, Copy)]
struct Function<'a> {
    name: &'a str,
    body: &'a str,
}

/// Minimal top-level function scanner: a function starts on a line whose
/// trimmed text is `[pub...] fn name`, and its body ends at the matching brace.
fn functions(source: &str) -> Vec<Function<'_>> {
    let mut result = Vec::new();
    let mut offset = 0;
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let is_function = trimmed.starts_with("fn ")
            || trimmed.starts_with("pub fn ")
            || trimmed.starts_with("pub(super) fn ")
            || trimmed.starts_with("pub(crate) fn ")
            || trimmed.starts_with("const fn ");
        if is_function {
            let start = offset + (line.len() - trimmed.len());
            let rest = &source[start..];
            let Some(keyword) = rest.find("fn ") else {
                offset += line.len();
                continue;
            };
            let after = &rest[keyword + 3..];
            let name_end = after
                .find(|character: char| !(character.is_alphanumeric() || character == '_'))
                .unwrap_or(after.len());
            let name = &after[..name_end];
            if let Some(body) = function_body(rest) {
                result.push(Function { name, body });
            }
        }
        offset += line.len();
    }
    result
}

fn function_body(rest: &str) -> Option<&str> {
    let open = rest.find('{')?;
    let mut depth = 0usize;
    for (index, character) in rest[open..].char_indices() {
        match character {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[..open + index + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

fn signature<'a>(source: &'a str, needle: &str) -> &'a str {
    let start = source
        .find(needle)
        .unwrap_or_else(|| panic!("missing `{needle}`"));
    let rest = &source[start..];
    let open = rest
        .find('{')
        .unwrap_or_else(|| panic!("missing body after `{needle}`"));
    &rest[..open]
}

fn function_containing<'a>(sources: &[&'a str], needle: &str) -> Vec<Function<'a>> {
    sources
        .iter()
        .flat_map(|source| functions(source))
        .filter(|function| function.body.contains(needle))
        .collect()
}

/// #108: one generic mapper each for `OverlapError` and `OverwriteError`.
#[test]
fn overlap_and_overwrite_mappings_are_single_generic_helpers() {
    let sources = [
        before_test_module(DISTRIBUTED_RS),
        before_test_module(R2R_RS),
    ];
    let total = |needle: &str| -> usize {
        sources
            .iter()
            .map(|source| line_count(source, needle))
            .sum()
    };

    assert_eq!(
        total("OverwriteError::Array"),
        1,
        "#108: OverwriteError::Array must be mapped in one generic helper, not per call site"
    );
    assert_eq!(
        total("OverwriteError::Writer"),
        1,
        "#108: OverwriteError::Writer mapping must live in the same helper"
    );
    for variant in [
        "OverlapError::Transpose",
        "OverlapError::Callback",
        "OverlapError::PeerPanicked",
        "OverlapError::PeerCallbackFailed",
        "OverlapError::CollectivePreconditionFailed",
    ] {
        assert_eq!(
            total(variant),
            1,
            "#108: every `{variant}` mapping must be preserved exactly once"
        );
    }

    let overlap = function_containing(&sources, "OverlapError::Transpose");
    assert_eq!(
        overlap.len(),
        1,
        "#108: the OverlapError mapping must be a single function, found {}",
        overlap.len()
    );
    let overlap_signature = overlap[0].body.split('{').next().unwrap();
    assert!(
        overlap_signature.contains('<'),
        "#108: the single OverlapError mapper must be generic: {overlap_signature}"
    );

    let overwrite = function_containing(&sources, "OverwriteError::Array");
    assert_eq!(
        overwrite.len(),
        1,
        "#108: the OverwriteError mapping must be a single function, found {}",
        overwrite.len()
    );
    let overwrite_signature = overwrite[0].body.split('{').next().unwrap();
    assert!(
        overwrite_signature.contains('<'),
        "#108: the single OverwriteError mapper must be generic: {overwrite_signature}"
    );
}

#[test]
fn repeated_c2c_transitions_accumulate_every_timing_field() {
    let source = before_test_module(DISTRIBUTED_RS);
    let transition = functions(source)
        .into_iter()
        .find(|function| function.name == "execute_transition_timed")
        .expect("the C2C transition timing recorder exists");

    assert!(
        transition
            .body
            .contains("timing.stages[stage_index].transpose += started.elapsed()"),
        "C2C transitions sharing a timing slot must add elapsed time instead of replacing it"
    );
    assert!(
        transition
            .body
            .contains("timing.stages[stage_index].transition_calls += 1"),
        "every actual C2C route transition is counted in its assigned slot"
    );
    for phase in [
        "pack",
        "post_receive",
        "receive_wait",
        "collective_wait",
        "unpack",
        "send_wait",
        "total",
    ] {
        let accumulation =
            format!("timing.stages[stage_index].communication.{phase} += phases.{phase}");
        assert!(
            transition.body.contains(&accumulation),
            "repeated C2C transitions must accumulate the {phase} timing field"
        );
    }
}

#[test]
fn transitions_take_pencil_columns_without_dummy_stages() {
    let distributed = before_test_module(DISTRIBUTED_RS);
    let r2r = before_test_module(R2R_RS);

    assert_eq!(
        line_count(r2r, "StagePreparation"),
        0,
        "#105: r2r must pass its route pencils to build_transitions, not a dummy StagePreparation"
    );
    assert_eq!(
        line_count(r2r, "local: super::LocalTransform::Identity"),
        0,
        "#105: r2r's dummy TransformStage/Identity construction must be removed"
    );

    let build_transitions = signature(distributed, "fn build_transitions");
    assert!(
        !build_transitions.contains("StagePreparation"),
        "#105: build_transitions must not consume StagePreparation: {build_transitions}"
    );
    assert!(
        build_transitions.contains("Pencil"),
        "#105: build_transitions must take pencil columns directly: {build_transitions}"
    );
}

#[test]
fn r2r_local_transforms_call_strided_helpers_without_passthrough_wrappers() {
    let r2r = before_test_module(R2R_RS);

    for wrapper in [
        "execute_local_forward",
        "execute_local_forward_in_place",
        "execute_local_reverse",
        "execute_local_reverse_in_place",
    ] {
        assert!(
            functions(r2r).into_iter().all(|f| f.name != wrapper),
            "#210: pass-through `{wrapper}` in r2r.rs must be removed"
        );
    }

    for (source, caller, strided) in [
        (
            r2r,
            "execute_local_forward_timed",
            "execute_strided_local_forward",
        ),
        (
            r2r,
            "execute_local_forward_in_place_timed",
            "execute_strided_local_forward_in_place",
        ),
        (
            r2r,
            "execute_local_reverse_timed",
            "execute_strided_local_reverse",
        ),
        (
            r2r,
            "execute_local_reverse_in_place_timed",
            "execute_strided_local_reverse_in_place",
        ),
        (
            r2r,
            "execute_r2r_forward_overlap",
            "execute_strided_local_forward_in_place",
        ),
        (
            r2r,
            "execute_r2r_reverse_overlap",
            "execute_strided_local_reverse",
        ),
    ] {
        let function = functions(source)
            .into_iter()
            .find(|f| f.name == caller)
            .unwrap_or_else(|| panic!("#210: missing `{caller}`"));
        assert!(
            function.body.contains(strided),
            "#210: `{caller}` must call `{strided}` directly"
        );
    }
}
