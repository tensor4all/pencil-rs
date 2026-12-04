const DISTRIBUTED_RS: &str = include_str!("../src/distributed.rs");
const R2C_RS: &str = include_str!("../src/distributed/r2c.rs");
const R2R_RS: &str = include_str!("../src/distributed/r2r.rs");
const MIXED_RS: &str = include_str!("../src/distributed/mixed.rs");
const C2R_RS: &str = include_str!("../src/distributed/c2r.rs");
const COLLECTIONS_RS: &str = include_str!("../src/distributed/collections.rs");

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
        before_test_module(R2C_RS),
        before_test_module(MIXED_RS),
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

/// #103: mixed R2R/DHT stages reuse the single strided wrapper in `r2r.rs`
/// instead of re-implementing `MixedR2rLocal` and the line loops.
#[test]
fn mixed_reuses_the_r2r_strided_wrapper() {
    let all_sources = [
        before_test_module(DISTRIBUTED_RS),
        before_test_module(R2C_RS),
        before_test_module(R2R_RS),
        before_test_module(MIXED_RS),
        before_test_module(C2R_RS),
        before_test_module(COLLECTIONS_RS),
    ];
    let mixed = before_test_module(MIXED_RS);

    let local_plans: usize = all_sources
        .iter()
        .map(|source| line_count(source, "MixedR2rLocal"))
        .sum();
    assert_eq!(
        local_plans, 0,
        "#103: MixedR2rLocal duplicates R2rLocal and must be removed"
    );

    assert_eq!(
        line_count(mixed, "for_each_strided_line"),
        0,
        "#103: mixed must call the shared R2R/DHT strided wrapper, not drive strided lines itself"
    );
    assert!(
        mixed
            .lines()
            .any(|line| line.contains("R2rLocal") && !line.contains("MixedR2rLocal")),
        "#103: mixed must reuse r2r::R2rLocal"
    );
    assert!(
        line_count(before_test_module(R2R_RS), "for_each_strided_line") >= 1,
        "#103: the strided R2R/DHT wrapper must live in r2r.rs"
    );
}

/// #104: mixed's R2C boundary reuses the generic strided real/complex wrapper
/// in `r2c.rs` instead of keeping a second copy.
#[test]
fn mixed_reuses_the_r2c_boundary_strided_wrapper() {
    let r2c = before_test_module(R2C_RS);
    let mixed = before_test_module(MIXED_RS);

    assert_eq!(
        line_count(mixed, "for_each_strided_line_differing"),
        0,
        "#104: mixed must reuse r2c's boundary strided wrapper instead of iterating differing lines itself"
    );
    assert!(
        line_count(r2c, "for_each_strided_line_differing") >= 1,
        "#104: the generic R2C boundary strided wrapper must live in r2c.rs"
    );
}

/// #105: `build_transitions` takes the pencil columns directly, so r2r and
/// mixed no longer fabricate `TransformStage`/`StagePreparation` values with
/// `LocalTransform::Identity` only to recover `input`/`output` pencils.
#[test]
fn transitions_take_pencil_columns_without_dummy_stages() {
    let distributed = before_test_module(DISTRIBUTED_RS);
    let r2r = before_test_module(R2R_RS);
    let mixed = before_test_module(MIXED_RS);

    assert_eq!(
        line_count(r2r, "StagePreparation"),
        0,
        "#105: r2r must pass its route pencils to build_transitions, not a dummy StagePreparation"
    );
    assert_eq!(
        line_count(mixed, "StagePreparation"),
        0,
        "#105: mixed must pass its stage pencils to build_transitions, not a dummy StagePreparation"
    );
    assert_eq!(
        line_count(r2r, "local: super::LocalTransform::Identity"),
        0,
        "#105: r2r's dummy TransformStage/Identity construction must be removed"
    );
    assert_eq!(
        line_count(mixed, "local: LocalTransform::Identity"),
        0,
        "#105: mixed's dummy TransformStage/Identity constructions must be removed"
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

/// #106: the in-place real/complex repack (strided slot promotion, packed row
/// FFTs, and reverse slot demotion) has one kernel shared by r2c and mixed.
#[test]
fn in_place_repack_has_one_shared_kernel() {
    let r2c = before_test_module(R2C_RS);
    let mixed = before_test_module(MIXED_RS);
    let all_sources = [
        before_test_module(DISTRIBUTED_RS),
        r2c,
        mixed,
        before_test_module(R2R_RS),
        before_test_module(C2R_RS),
        before_test_module(COLLECTIONS_RS),
    ];

    // Distinctive statements of the duplicated repack bodies.  They may be
    // renamed when moved into the shared kernel, so only the duplicate in
    // mixed is required to disappear and at most one copy may remain.
    for marker in [
        "real_storage_len).rev()",
        "Complex::new(value, R::zero())",
        "real_storage[i] = value;",
        "for row in 0..rows",
        "for row in (0..rows).rev()",
    ] {
        assert_eq!(
            line_count(mixed, marker),
            0,
            "#106: mixed must call the shared in-place repack kernel instead of duplicating `{marker}`"
        );
        let total: usize = all_sources
            .iter()
            .map(|source| line_count(source, marker))
            .sum();
        assert!(
            total <= 1,
            "#106: the in-place repack `{marker}` must have one shared implementation, found {total}"
        );
    }
}

/// #107: the DC/Nyquist endpoint rule (DC always, Nyquist only for an even
/// real length) is one predicate shared by the read and write visitor paths.
#[test]
fn dc_nyquist_rule_is_one_predicate_shared_by_check_and_zeroing() {
    let r2c = before_test_module(R2C_RS);
    let mixed = before_test_module(MIXED_RS);
    let sources = [r2c, mixed];

    let predicates: Vec<Function<'_>> = sources
        .iter()
        .flat_map(|source| functions(source))
        .filter(|function| {
            function.body.lines().count() <= 100
                && function.body.contains("k == 0")
                && function.body.contains("plane_count")
        })
        .collect();
    assert_eq!(
        predicates.len(),
        1,
        "#107: the DC/Nyquist endpoint rule must be one predicate shared by r2c and mixed, found {}",
        predicates.len()
    );
    let predicate = predicates[0];
    assert_eq!(
        predicate.name, "endpoint_plane",
        "#107: unexpected shared predicate"
    );
    assert!(
        predicate
            .body
            .contains("plane_count == 2 && k == complex_len - 1")
    );

    let offsets = sources
        .iter()
        .flat_map(|source| functions(source))
        .find(|function| function.name == "for_each_boundary_endpoint_offset")
        .unwrap_or_else(|| panic!("#107: missing shared endpoint offset visitor"));
    assert!(
        offsets
            .body
            .contains("if real_len.is_multiple_of(2) { 2 } else { 1 }")
    );
    assert!(
        offsets
            .body
            .contains("endpoint_plane(k, complex_len, plane_count) != Some(plane)")
    );
    assert!(offsets.body.contains("visit(offset, k, plane);"));

    for visitor in [
        "for_each_boundary_endpoint",
        "for_each_boundary_endpoint_ref",
    ] {
        let matches: Vec<Function<'_>> = sources
            .iter()
            .flat_map(|source| functions(source))
            .filter(|function| function.name == visitor)
            .collect();
        assert_eq!(matches.len(), 1, "#107: expected one `{visitor}`");
        assert!(
            matches[0]
                .body
                .contains("for_each_boundary_endpoint_offset("),
            "#107: `{visitor}` must delegate to the shared offset visitor"
        );
    }

    for (source, target, visitor) in [
        (r2c, "validate_boundary", "for_each_boundary_endpoint_ref"),
        (r2c, "zero_accepted_boundary", "for_each_boundary_endpoint"),
        (
            mixed,
            "validate_mixed_boundary_data",
            "for_each_boundary_endpoint_ref",
        ),
        (
            mixed,
            "zero_mixed_boundary_data",
            "for_each_boundary_endpoint",
        ),
    ] {
        let function = functions(source)
            .into_iter()
            .find(|function| function.name == target)
            .unwrap_or_else(|| panic!("#107: missing `{target}`"));
        assert!(
            function.body.contains(&format!("{visitor}(")),
            "#107: `{target}` must use `{visitor}`"
        );
    }
}

#[test]
fn r2r_local_transforms_call_strided_helpers_without_passthrough_wrappers() {
    let r2r = before_test_module(R2R_RS);
    let mixed = before_test_module(MIXED_RS);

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
    for wrapper in [
        "mixed_r2r_forward",
        "mixed_r2r_forward_in_place",
        "mixed_r2r_reverse",
        "mixed_r2r_reverse_in_place",
    ] {
        assert!(
            functions(mixed).into_iter().all(|f| f.name != wrapper),
            "#210: pass-through `{wrapper}` in mixed.rs must be removed"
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
        (
            mixed,
            "mixed_complex_forward",
            "execute_strided_local_forward",
        ),
        (
            mixed,
            "mixed_complex_forward_in_place",
            "execute_strided_local_forward_in_place",
        ),
        (
            mixed,
            "mixed_complex_reverse",
            "execute_strided_local_reverse",
        ),
        (
            mixed,
            "mixed_complex_reverse_in_place",
            "execute_strided_local_reverse_in_place",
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

#[test]
fn r2c_boundary_forward_selects_strided_line_in_one_helper() {
    let r2c = before_test_module(R2C_RS);

    assert_eq!(
        line_count(r2c, "strided R2C source line was preflighted"),
        1,
        "#211: strided R2C source-line selection must live in one helper"
    );
    let boundary_callers: Vec<Function<'_>> =
        function_containing(&[r2c], "execute_strided_real_forward")
            .into_iter()
            .filter(|f| f.name != "execute_strided_real_forward")
            .collect();
    assert_eq!(
        boundary_callers.len(),
        1,
        "#211: execute_strided_real_forward must be called from one boundary helper in r2c.rs"
    );
    assert!(
        functions(r2c)
            .into_iter()
            .all(|f| f.name != "execute_boundary_real_forward"),
        "#211: BoundaryForwardLines::execute must call execute_strided_real_forward directly without a pass-through method"
    );
    let callers: Vec<Function<'_>> = functions(r2c)
        .into_iter()
        .filter(|f| f.name == "execute_forward" || f.name == "execute_forward_overlap")
        .collect();
    assert_eq!(callers.len(), 3);
    for function in callers {
        assert_eq!(
            line_count(function.body, "real_source_line"),
            0,
            "#211: `{}` must not select `real_source_line` inline",
            function.name
        );
    }
}

#[test]
fn overlap_support_agreement_has_one_shared_helper() {
    let distributed = before_test_module(DISTRIBUTED_RS);
    let r2c = before_test_module(R2C_RS);
    let r2r = before_test_module(R2R_RS);
    let mixed = before_test_module(MIXED_RS);
    let c2r = before_test_module(C2R_RS);
    let collections = before_test_module(COLLECTIONS_RS);

    for (name, source) in [
        ("r2c.rs", r2c),
        ("r2r.rs", r2r),
        ("mixed.rs", mixed),
        ("c2r.rs", c2r),
        ("collections.rs", collections),
    ] {
        assert_eq!(
            line_count(source, "supports_overlap("),
            0,
            "#209: `{name}` must delegate overlap transport agreement instead of calling `supports_overlap` directly"
        );
    }
    assert!(
        functions(r2c)
            .into_iter()
            .all(|f| f.name != "overlap_supported"),
        "#209: r2c.rs `overlap_supported` must be removed"
    );

    let helpers: Vec<Function<'_>> = functions(distributed)
        .into_iter()
        .filter(|f| {
            f.body.contains("supports_overlap(")
                && f.body.contains("collective_valid(")
                && f.body.contains("FftOverlapError::UnsupportedTransport")
        })
        .collect();
    assert_eq!(
        helpers.len(),
        1,
        "#209: expected one shared overlap-agreement helper in distributed.rs, found {}",
        helpers.len()
    );
}

#[test]
fn mixed_c2c_stage_execution_and_agreement_have_single_helpers() {
    let mixed = before_test_module(MIXED_RS);
    let c2c_functions: Vec<Function<'_>> = functions(mixed)
        .into_iter()
        .filter(|f| f.name.contains("mixed_c2c"))
        .collect();

    for removed in ["mixed_c2c_forward_tail", "mixed_c2c_reverse_tail"] {
        assert!(
            c2c_functions.iter().all(|f| f.name != removed),
            "#212: `{removed}` must be unified with the shared mixed C2C stage runner"
        );
    }

    let timed_stage_helpers: Vec<&Function<'_>> = c2c_functions
        .iter()
        .filter(|f| f.body.contains("record_fft_timing"))
        .collect();
    assert_eq!(
        timed_stage_helpers.len(),
        1,
        "#212: mixed C2C per-stage timing + agree_result must live in one helper, found {}",
        timed_stage_helpers.len()
    );
    assert_eq!(
        line_count(timed_stage_helpers[0].body, "record_fft_timing"),
        1
    );
    assert_eq!(line_count(timed_stage_helpers[0].body, "agree_result"), 1);

    let overlap_step_helpers: Vec<&Function<'_>> = c2c_functions
        .iter()
        .filter(|f| f.body.contains("execute_in_place_with_callback"))
        .collect();
    assert_eq!(
        overlap_step_helpers.len(),
        1,
        "#212: mixed C2C overlap transition-stage dispatch must live in one helper, found {}",
        overlap_step_helpers.len()
    );
    assert_eq!(
        line_count(
            overlap_step_helpers[0].body,
            "execute_in_place_with_callback"
        ),
        1
    );
}

#[test]
fn r2c_and_mixed_share_one_in_place_repack_driver_and_storage_representation() {
    let r2c = before_test_module(R2C_RS);
    let mixed = before_test_module(MIXED_RS);

    assert_eq!(
        line_count(r2c, "#[allow(dead_code)]"),
        0,
        "#208: R2cInPlaceStorage variants are all used and must not suppress dead_code"
    );
    assert_eq!(
        line_count(r2c, "#[allow(clippy::too_many_arguments)]"),
        4,
        "#208: newly added repack helpers must not add per-function clippy::too_many_arguments suppressions"
    );

    assert_eq!(
        line_count(mixed, "MixedR2cStorage"),
        0,
        "#208: MixedR2cInPlaceArray must share R2cInPlaceStorage instead of keeping MixedR2cStorage"
    );
    for marker in [
        "into_parts_preserving",
        "from_vec_preserving",
        "try_cast_vec",
        "promote_packed_real_prefix",
        "demote_complex_prefix_to_real",
        "repack_rows_real_to_complex",
        "repack_rows_complex_to_real",
        "convert_strided_real_forward",
        "convert_strided_complex_reverse",
        "PoisonedReal(",
        "PoisonedComplex(",
    ] {
        assert_eq!(
            line_count(mixed, marker),
            0,
            "#208: mixed.rs must delegate `{marker}` to the shared in-place driver in r2c.rs"
        );
    }

    for removed in [
        "retain_real_error",
        "retain_complex_error",
        "fail_real_to_complex",
        "fail_complex_to_real",
        "fail_forward_complex",
        "fail_reverse_real",
        "mixed_fail_real_forward",
        "mixed_fail_complex_forward",
        "mixed_fail_complex_reverse",
        "mixed_fail_real_reverse",
    ] {
        assert!(
            functions(r2c).into_iter().all(|f| f.name != removed)
                && functions(mixed).into_iter().all(|f| f.name != removed),
            "#208: duplicated failure helper `{removed}` must be removed"
        );
    }

    assert_eq!(
        function_containing(&[r2c, mixed], "in_place_complex_capacity(").len(),
        2,
        "#208: `in_place_complex_capacity` must only be called from `in_place_storage_requirements` and `promoted_complex_len`"
    );

    let poison_callers: Vec<Function<'_>> = functions(r2c)
        .into_iter()
        .filter(|f| f.body.contains("poison_complex(") && f.body.contains("into_parts_preserving("))
        .collect();
    assert_eq!(poison_callers.len(), 2);
    for caller in poison_callers {
        assert_eq!(
            line_count(caller.body, "source_pencils"),
            0,
            "#208: `{}` must name `real_pencils` and `complex_pencils` directly so poison slots cannot be transposed",
            caller.name
        );
        assert_eq!(
            line_count(caller.body, "destination_pencils"),
            0,
            "#208: `{}` must name `real_pencils` and `complex_pencils` directly so poison slots cannot be transposed",
            caller.name
        );
    }
}
