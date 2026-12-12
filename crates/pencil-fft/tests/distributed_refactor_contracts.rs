const DISTRIBUTED_RS: &str = include_str!("../src/distributed.rs");

fn before_test_module(source: &str) -> &str {
    match source.find("\n#[cfg(test)]\nmod ") {
        Some(index) => &source[..index],
        None => source,
    }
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

// The MPI-free lane checks the wire format even when `distributed` is not compiled.
#[test]
fn distributed_header_uses_schema_five_and_one_ten_word_max() {
    let source = before_test_module(DISTRIBUTED_RS);
    for constant in [
        "const DESCRIPTOR_SCHEMA: u64 = 5;",
        "const HEADER_WORDS: usize = 5;",
    ] {
        assert!(
            source.lines().any(|line| line == constant),
            "missing {constant}"
        );
    }
    let header = functions(source)
        .into_iter()
        .find(|function| function.name == "agree_header")
        .expect("fixed header agreement");
    let code = header
        .body
        .lines()
        .map(|line| line.split("//").next().unwrap())
        .flat_map(str::split_whitespace)
        .collect::<String>();
    assert_eq!(code.matches(".all_reduce_into(").count(), 1);
    let mut rest = code.as_str();
    for required in [
        "header:[u64;HEADER_WORDS]",
        "letmutpaired=[0u64;2*HEADER_WORDS];",
        "letmutreduced=[0u64;2*HEADER_WORDS];",
        "let(top,bottom)=paired.split_at_mut(HEADER_WORDS);",
        "top.copy_from_slice(&header);",
        "for(destination,&value)inbottom.iter_mut().zip(header.iter()){*destination=!value;}",
        "comm.all_reduce_into(&paired[..],&mutreduced[..],SystemOperation::max());",
        "let(maximum,complemented_minimum)=reduced.split_at(HEADER_WORDS);",
        "maximum.iter().zip(complemented_minimum).all(|(&maximum,&complemented_minimum)|maximum==!complemented_minimum)}",
    ] {
        rest = rest
            .split_once(required)
            .unwrap_or_else(|| panic!("agree_header: missing or out-of-order {required}"))
            .1;
    }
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
