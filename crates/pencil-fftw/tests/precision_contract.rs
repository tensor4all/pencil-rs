//! #203: the per-precision FFTW library, symbol prefix, planner lock, plan
//! cache and thread slot must be selected from one table.
//!
//! The runtime behaviour of both precisions is covered by the `pencil-fft`
//! native tests; this binary only pins the duplication that those tests cannot
//! observe, because a wrong shared-state lookup fails only when both precisions
//! are exercised in one process.

const FFI: &str = include_str!("../src/ffi.rs");
const LIB: &str = include_str!("../src/lib.rs");

fn production_source(source: &str) -> &str {
    match source.find("\n#[cfg(test)]\nmod tests") {
        Some(index) => &source[..index],
        None => source,
    }
}

#[test]
fn precision_selection_is_single_sourced() {
    let production = production_source(FFI);

    // #203: seven separate `R::SINGLE` branches become one precision lookup.
    let branches = production.matches("R::SINGLE").count();
    assert_eq!(
        branches, 1,
        "expected one per-precision selection point, found {branches} `R::SINGLE` branches"
    );

    // Both real precisions keep their own library and symbol prefix.
    for token in ["libfftw3f", "libfftw3", "fftwf_", "fftw_"] {
        assert!(
            production.contains(token),
            "the precision table must still select `{token}`"
        );
    }
}

#[test]
fn planning_buffers_and_planner_dispatch_share_one_kind_match() {
    let production = production_source(FFI);
    let kind_matches = production.matches("match kind").count();
    assert_eq!(
        kind_matches, 1,
        "expected one `match kind` pairing planning buffer lengths with planner arguments, found {kind_matches}"
    );
}

#[test]
fn real_plans_implement_one_direction_trait_each() {
    let production = production_source(LIB);
    assert!(
        !production.contains("struct RealPlan<"),
        "a single RealPlan type must not implement both opposing realfft traits"
    );
    assert!(
        production.contains("impl<R: Real> RealToComplex<R> for ForwardRealPlan<R>")
            && !production.contains("ComplexToReal<R> for ForwardRealPlan<R>"),
        "ForwardRealPlan must implement RealToComplex only"
    );
    assert!(
        production.contains("impl<R: Real> ComplexToReal<R> for InverseRealPlan<R>")
            && !production.contains("RealToComplex<R> for InverseRealPlan<R>"),
        "InverseRealPlan must implement ComplexToReal only"
    );
}
