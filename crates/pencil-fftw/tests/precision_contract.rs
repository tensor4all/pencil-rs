//! #203: the per-precision FFTW library, symbol prefix, planner lock, plan
//! cache and thread slot must be selected from one table.
//!
//! The runtime behaviour of both precisions is covered by the `pencil-fft`
//! native tests; this binary only pins the duplication that those tests cannot
//! observe, because a wrong shared-state lookup fails only when both precisions
//! are exercised in one process.

const FFI: &str = include_str!("../src/ffi.rs");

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
