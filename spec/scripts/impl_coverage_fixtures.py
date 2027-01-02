#!/usr/bin/env python3
"""Write negative (and three positive) fixture ledgers for impl_coverage_audit.sh.

Usage: impl_coverage_fixtures.py <out-dir>; prints the fixture directories, one per line.
Each fixture is the real ledger with one targeted edit and an `expect` file holding the
substring of the audit error it must produce (`accept` for the positive cases).
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
COLS = ("decl class status entry observation domain kernels chain features final support "
        "hypotheses premises test glue_item target note").split()
A = "PencilSpec.Algorithm."
PART_START = A + "Array.ArrayLayout.partStart"
SERIAL = A + "Io.IoControls.serialHdf5Layout"
KERNEL = ("PencilSpec.Impl.ScalarKernel.partition_range_bounds="
          "crates/pencil-array/src/scalar_kernel.rs::partition_range_bounds")
FINAL = "PencilSpec.Impl.Array.ScalarKernelRefinement.partition_range_bounds_spec"
TEST = "crates/pencil-array/tests/array_access.rs::global_access_and_local_grid_are_local_and_follow_memory_order"


def load(name: str) -> tuple[str, list[dict[str, str]]]:
    lines = (HERE / name).read_text(encoding="utf-8").splitlines()
    header, rows = lines[0], []
    for line in lines[1:]:
        if line and not line.startswith("#"):
            cells = line.split("\t")
            rows.append(dict(zip(header.split("\t"), cells + [""] * (len(header.split("\t")) - len(cells)))))
    return header, rows


def dump(header: str, rows: list[dict[str, str]]) -> str:
    cols = header.split("\t")
    return "\n".join([header] + ["\t".join(r.get(c, "") for c in cols) for r in rows]) + "\n"


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    lh, ledger = load("impl_coverage.tsv")
    ph, pairs = load("impl_coverage_pairs.tsv")
    finals = (HERE / "impl_coverage_finals.tsv").read_text(encoding="utf-8")

    def row(decl: str) -> dict[str, str]:
        return next(r for r in ledger if r["decl"] == decl)

    refined = dict(row(PART_START), status="refined", entry="pencil_array::partition_range",
                   observation="result", domain="all", kernels=KERNEL, final=FINAL, test=TEST)
    refined["class"] = "rust"
    glue = dict(row(SERIAL), status="glue:error-mapping", entry="pencil_io::write_hdf5_serial",
                observation="result", domain="all", final=(
                    "PencilSpec.Impl.Io.Hdf5ControlsRefinement.serial_layout_mirror_matches"),
                hypotheses="error-mapping", test=TEST, note="fixture",
                glue_item=("crates/pencil-io/src/serial_hdf5.rs::layout="
                           "PencilSpec.Impl.Io.Hdf5ControlsRefinement.serialLayout"))
    glue["class"] = "rust"
    vocab_data = next(r for r in ledger if r["class"] == "vocab" and r["note"])
    pending = next(r for r in ledger if r["status"] == "pending")
    typed = next(r for r in ledger if r["class"] == "vocab" and r["note"] == "")

    def swap(target: str | dict[str, str], new: dict[str, str]) -> list[dict[str, str]]:
        if isinstance(target, dict):
            return [new if r is target else r for r in ledger]
        return [new if r["decl"] == target else r for r in ledger]

    def pair_rows(cls: str, composed_refined: bool) -> list[dict[str, str]]:
        """partStart as a designated pair: a refined local row and a composed row."""
        base = [r for r in ledger if r["decl"] != PART_START]
        local = dict(refined, observation="local")
        composed = dict(refined, observation="composed")
        if not composed_refined:
            composed.update(status="pending", target="10a", kernels="", final="", test="")
        local["class"] = composed["class"] = cls
        return base + [local, composed]

    designation = pairs + [{"decl": PART_START, "entry": "pencil_array::partition_range", "domain": "all"}]
    second_kernel = KERNEL + (" PencilSpec.Impl.PreflightKernel.split_min_max="
                              "crates/pencil-array/src/preflight_kernel.rs::split_min_max")
    real_helper = A + "Io.IoControls.SerialLayoutError.ctorElim"
    real_deriving = A + "Array.P2pOverlap.Model.instDecidableEqAction.decEq"
    out_of_impl = A + "Array.ArrayLayout.partStart_le_partEnd"
    cases: dict[str, tuple[list[dict[str, str]], list[dict[str, str]], str, str]] = {
        "refined_ok": (swap(PART_START, refined), pairs, finals, "accept-roundtrip"),
        "glue_ok": (swap(SERIAL, glue), pairs, finals, "accept-roundtrip"),
        "pair_ok": (pair_rows("proto", False), designation, finals, "accept"),
        "missing_row": (ledger[1:], pairs, finals, "missing from the ledger"),
        "extra_row": (ledger + [dict(ledger[0], decl=A + "NoSuch.decl")], pairs, finals,
                      "non-qualifying declaration (unknown constant)"),
        "extra_ctor_elim": (ledger + [dict(ledger[0], decl=real_helper)], pairs, finals,
                            "non-qualifying declaration (exists in the environment)"),
        "extra_deriving": (ledger + [dict(ledger[0], decl=real_deriving)], pairs, finals,
                           "non-qualifying declaration (exists in the environment)"),
        "duplicate_key": (ledger + [ledger[0]], pairs, finals, "duplicate key"),
        "whitespace_cell": (swap(PART_START, dict(refined, status=" refined")), pairs, finals,
                            "surrounding whitespace"),
        "bad_class": (swap(pending, dict(pending, **{"class": "kernel"})), pairs, finals, "bad class"),
        "bad_status": (swap(pending, dict(pending, status="done")), pairs, finals, "bad status"),
        "bad_reason": (swap(pending, dict(pending, status="trusted:review", note="x")), pairs, finals,
                       "unknown trusted reason"),
        "bad_glue_kind": (swap(SERIAL, dict(glue, status="glue:element-copy")), pairs,
                          finals, "unknown glue kind"),
        "pending_no_target": (swap(pending, dict(pending, target="")), pairs, finals,
                              "without a valid target"),
        "no_observation": (swap(pending, dict(pending, observation="")), pairs, finals,
                           "without an observation or domain"),
        "vocab_no_note": (swap(vocab_data["decl"], dict(vocab_data, note="")), pairs, finals,
                          "without a note"),
        "type_not_vocab": (swap(typed["decl"], dict(typed, **{"class": "rust", "status": "pending",
                                                               "target": "1"})), pairs, finals,
                           "must be vocab"),
        "closed_no_entry": (swap(PART_START, dict(refined, entry="-")), pairs, finals,
                            "closed row without an entry"),
        "bad_hypothesis": (swap(SERIAL, dict(glue, hypotheses="element-copy")), pairs, finals,
                           "unknown hypothesis kind"),
        "final_not_theorem": (swap(PART_START, dict(refined, final=PART_START)), pairs, finals,
                              "not a theorem"),
        "final_outside_impl": (swap(PART_START, dict(refined, final=out_of_impl)), pairs, finals,
                               "refined final outside Impl"),
        "final_missing_decl": (swap(SERIAL, dict(glue, status="refined", kernels=KERNEL, final=FINAL,
                                                 glue_item="", hypotheses="")), pairs, finals,
                               "does not mention the declaration"),
        "final_missing_kernel": (swap(PART_START, dict(refined, kernels=second_kernel)), pairs, finals,
                                 "does not mention kernel PencilSpec.Impl.PreflightKernel.split_min_max"),
        "error_enum_kernel": (swap(PART_START, dict(refined, kernels=(
            "PencilSpec.Impl.PreflightKernel.PreflightKernelError="
            "crates/pencil-array/src/preflight_kernel.rs::PreflightKernelError"))), pairs, finals,
                              "not an extracted definition"),
        "squatter_kernel": (swap(PART_START, dict(refined, kernels=(
            "PencilSpec.Impl.ScalarKernel.squatter=crates/pencil-array/src/scalar_kernel.rs::squatter"))),
                            pairs, finals, "kernel is not owned by its registered module"),
        "swapped_symbol": (swap(PART_START, dict(refined, kernels=(
            "PencilSpec.Impl.PreflightKernel.split_min_max="
            "crates/pencil-array/src/preflight_kernel.rs::expand_for_max"))), pairs, finals,
                           "does not match its Rust function"),
        "refined_no_kernels": (swap(PART_START, dict(refined, kernels="")), pairs, finals,
                               "without kernels"),
        "refined_no_test": (swap(PART_START, dict(refined, test="")), pairs, finals, "without a test"),
        "proto_result_no_mpi": (swap(PART_START, dict(refined, **{"class": "proto"})), pairs, finals,
                                "does not mention MpiSemantics"),
        "pair_composed_no_mpi": (pair_rows("proto", True), designation, finals,
                                 "does not mention MpiSemantics"),
        "composed_rust_no_mpi": (pair_rows("rust", True), designation, finals,
                                 "does not mention MpiSemantics"),
        "pair_only_result": (ledger, designation, finals, "lacks a local row: " + PART_START),
        "pair_only_local": ([r for r in pair_rows("proto", False)
                             if not (r["decl"] == PART_START and r["observation"] == "composed")],
                            designation, finals, "lacks a composed row: " + PART_START),
        "local_not_designated": (pair_rows("proto", False), pairs, finals, "non-designated key"),
        "glue_no_item": (swap(SERIAL, dict(glue, glue_item="")), pairs, finals, "without glue_item"),
        "glue_item_no_eq": (swap(SERIAL, dict(glue, glue_item="x.rs::f")), pairs, finals, "bad glue_item"),
        "glue_item_is_decl": (swap(SERIAL, dict(glue, glue_item="x.rs::f=" + SERIAL)), pairs, finals,
                              "is the declaration itself"),
        "glue_item_outside_impl": (swap(SERIAL, dict(glue, glue_item="x.rs::f=" + PART_START)), pairs,
                                   finals, "transcription outside Impl"),
        "glue_final_outside_impl": (swap(SERIAL, dict(glue, final=out_of_impl)), pairs, finals,
                                    "glue final outside Impl"),
        "glue_final_omits_item": (swap(SERIAL, dict(glue, glue_item=(
            "x.rs::f=PencilSpec.Impl.ScalarKernel.partition_range_bounds"))), pairs, finals,
                                  "does not mention the declaration and its transcription"),
        "stale_finals": (swap(PART_START, refined), pairs, finals, "impl_coverage_finals.tsv does not match"),
    }
    dirs = []
    for name, (rows, prs, fin, expect) in cases.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "impl_coverage.tsv").write_text(dump(lh, rows), encoding="utf-8")
        (d / "impl_coverage_pairs.tsv").write_text(dump(ph, prs), encoding="utf-8")
        (d / "impl_coverage_finals.tsv").write_text(fin, encoding="utf-8")
        (d / "expect").write_text(expect, encoding="utf-8")
        dirs.append(str(d))
    print("\n".join(dirs))


if __name__ == "__main__":
    main()
