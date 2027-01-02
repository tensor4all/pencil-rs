#!/usr/bin/env python3
"""Lean-free fixture tests for the scripts in spec/scripts.

Run: python3 -B spec/scripts/test_scripts.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from impl_coverage_count import count, privates  # noqa: E402
SCRIPTS = ["ledger_ratchet.py", "impl_coverage_rust.py", "aeneas_kernels.py"]
LEDGER_HEADER = ("decl\tclass\tstatus\tentry\tobservation\tdomain\tkernels\tchain\tfeatures\tfinal\t"
                 "support\thypotheses\tpremises\ttest\tglue_item\ttarget\tnote")
COLS = LEDGER_HEADER.split("\t")
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")} | {
    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}
ZERO = "0" * 40


def row(decl: str, **fields: str) -> str:
    values = {"class": "rust", "status": "pending", "entry": "pencil_array::f",
              "observation": "result", "domain": "all", "target": "1"} | fields
    values["decl"] = decl
    return "\t".join(values.get(c, "") for c in COLS)


def ledger(*rows: str) -> str:
    return "\n".join([LEDGER_HEADER, *rows]) + "\n"


def changes(*lines: str) -> str:
    return "\n".join(["decl\tentry\tobservation\tdomain\tchange\treason\tpr", *lines]) + "\n"


class Repo:
    def __init__(self, root: Path):
        self.root = root
        self.git("init", "-q", "-b", "work")
        self.write("README.md", "fixture\n")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.root, env=ENV, check=True,
                              capture_output=True, text=True).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def install_scripts(self) -> None:
        for name in SCRIPTS:
            self.write(f"spec/scripts/{name}", (HERE / name).read_text())

    def ledger_files(self, rows=(), pairs=(), finals=(), change_lines=()) -> None:
        self.install_scripts()
        self.write("spec/impl_coverage.tsv", ledger(*rows))
        self.write("spec/impl_coverage_pairs.tsv", "\n".join(["decl\tentry\tdomain", *pairs]) + "\n")
        self.write("spec/impl_coverage_finals.tsv", "\n".join(["final\ttype", *finals]) + "\n")
        self.write("spec/impl_coverage_changes.tsv", changes(*change_lines))

    def commit(self, msg: str = "c") -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def run(self, script: str, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["python3", "-B", f"spec/scripts/{script}", *args], cwd=self.root,
                              env=ENV | env, capture_output=True, text=True)


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Repo(Path(tmp.name))

    def ratchet(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return self.repo.run("ledger_ratchet.py", *args, **env)

    def assert_fails(self, proc: subprocess.CompletedProcess, *needles: str) -> None:
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        for needle in needles:
            self.assertIn(needle, proc.stderr)

    def assert_passes(self, proc: subprocess.CompletedProcess) -> None:
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class RatchetTest(Fixture):
    def based(self, **files) -> str:
        """Commit a base ledger, point origin/dev at it, return its SHA."""
        self.repo.ledger_files(**files)
        base = self.repo.commit("base")
        self.repo.git("update-ref", "refs/remotes/origin/dev", base)
        return base

    def test_removed_row_needs_added_entry(self):
        self.based(rows=[row("A.a"), row("A.b")])
        self.repo.ledger_files(rows=[row("A.a")])
        self.assert_fails(self.ratchet(), "removed: A.b")
        self.repo.ledger_files(rows=[row("A.a")], change_lines=["A.b\tpencil_array::f\tresult\tall\tremoved\tgone\t0"])
        self.assert_passes(self.ratchet())

    def test_f7_one_of_four_entries_dropped(self):
        entries = [f"pencil_array::e{i}" for i in range(4)]
        self.based(rows=[row("F7", entry=e) for e in entries])
        self.repo.ledger_files(rows=[row("F7", entry=e) for e in entries[:3]])
        self.assert_fails(self.ratchet(), "removed: F7\tpencil_array::e3")

    def test_narrowed_domain(self):
        self.based(rows=[row("D", domain="all"), row("D", domain="shape=none")])
        self.repo.ledger_files(rows=[row("D", domain="shape=none")])
        self.assert_fails(self.ratchet(), "narrowed: D")

    def test_same_key_downgrades(self):
        refined = row("R", status="refined", final="T.r", test="crates/x/tests/t.rs::t")
        self.based(rows=[refined, row("P", **{"class": "proto"})])
        self.repo.ledger_files(rows=[row("R", test="crates/x/tests/t.rs::t", final="T.r"),
                                     row("P", **{"class": "vocab", "status": "-"})])
        self.assert_fails(self.ratchet(), "downgraded: R", "downgraded: P")

    def test_pending_to_trusted_is_downgrade(self):
        self.based(rows=[row("P")])
        self.repo.ledger_files(rows=[row("P", status="trusted:ieee754")])
        self.assert_fails(self.ratchet(), "downgraded: P")

    def test_entry_present_at_base_does_not_authorize(self):
        entry = "A.b\tpencil_array::f\tresult\tall\tremoved\told\t0"
        self.based(rows=[row("A.a"), row("A.b")], change_lines=[entry])
        self.repo.ledger_files(rows=[row("A.a")], change_lines=[entry])
        self.assert_fails(self.ratchet(), "removed: A.b")

    def test_changed_test(self):
        self.based(rows=[row("T", test="crates/x/tests/t.rs::a")])
        self.repo.ledger_files(rows=[row("T", test="crates/x/tests/t.rs::b")])
        self.assert_fails(self.ratchet(), "test-changed: T")
        self.repo.ledger_files(rows=[row("T")])
        self.assert_fails(self.ratchet(), "test-changed: T")

    def test_changed_final_type(self):
        r = row("S", status="refined", final="Thm.s")
        self.based(rows=[r], finals=["Thm.s\tP -> Q"])
        self.repo.ledger_files(rows=[r], finals=["Thm.s\tH -> P -> Q"])
        self.assert_fails(self.ratchet(), "statement-changed: S")
        self.repo.ledger_files(rows=[r], finals=["Thm.s\tH -> P -> Q"],
                               change_lines=["S\tpencil_array::f\tresult\tall\tstatement-changed\tadd H\t1"])
        self.assert_passes(self.ratchet())

    def test_changed_premises(self):
        self.based(rows=[row("S", final="Thm.s")], finals=["Thm.s\tQ"])
        self.repo.ledger_files(rows=[row("S", final="Thm.s", premises="extents positive")], finals=["Thm.s\tQ"])
        self.assert_fails(self.ratchet(), "statement-changed: S")

    def test_pair_removed(self):
        self.based(rows=[row("H", observation="local"), row("H", observation="composed")],
                   pairs=["H\tpencil_array::f\tall"])
        self.repo.ledger_files(rows=[row("H", observation="local"), row("H", observation="composed")])
        self.assert_fails(self.ratchet(), "pair-removed: H")

    def test_bootstrap_and_missing_history(self):
        base = self.repo.commit("empty base")
        self.repo.git("update-ref", "refs/remotes/origin/dev", base)
        self.repo.ledger_files(rows=[row("A")])
        self.assert_passes(self.ratchet())
        self.assert_fails(self.ratchet("--base", "1" * 40), "missing from history")
        self.repo.write("spec/impl_coverage.tsv", "")
        for name in ("pairs", "finals", "changes"):
            (self.repo.root / f"spec/impl_coverage_{name}.tsv").unlink()
        empty = self.repo.commit("empty ledger file")
        self.repo.ledger_files(rows=[row("A")])
        self.assert_fails(self.ratchet("--base", empty), "has a ledger but no")
        for name in ("spec/impl_coverage.tsv", "spec/impl_coverage_finals.tsv"):
            (self.repo.root / name).unlink()
            incomplete = self.repo.commit(f"without {name}")
            self.repo.ledger_files(rows=[row("A")])
            self.assert_fails(self.ratchet("--base", incomplete), f"has a ledger but no {name}")

    def test_push_all_zero_before_uses_merge_base_with_dev(self):
        self.based(rows=[row("A"), row("B")])
        self.repo.ledger_files(rows=[row("A")])
        self.repo.commit("drop B")
        self.assert_fails(self.ratchet(GITHUB_EVENT_BEFORE=ZERO), "removed: B")
        self.assert_fails(self.ratchet(GITHUB_EVENT_BEFORE="2" * 40), "missing from history")

    def test_two_commit_push_first_drops_row(self):
        before = self.based(rows=[row("A"), row("B")])
        self.repo.ledger_files(rows=[row("A")])
        self.repo.commit("drop B")
        self.repo.write("README.md", "edited\n")
        self.repo.commit("readme")
        self.repo.git("update-ref", "refs/remotes/origin/dev", self.repo.git("rev-parse", "HEAD"))
        self.assert_fails(self.ratchet(GITHUB_EVENT_BEFORE=before), "removed: B")

    def test_pull_request_uses_base_ref(self):
        self.repo.git("update-ref", "refs/remotes/origin/release", self.based(rows=[row("A"), row("B")]))
        self.repo.ledger_files(rows=[row("A")])
        self.repo.git("update-ref", "refs/remotes/origin/dev", self.repo.commit("drop B"))
        self.assert_passes(self.ratchet())
        self.assert_fails(self.ratchet(GITHUB_BASE_REF="release", GITHUB_EVENT_BEFORE=ZERO), "removed: B")

    def test_force_pushed_feature_branch_uses_merge_base_with_dev(self):
        self.based(rows=[row("A"), row("B")])
        self.repo.write("README.md", "rebased\n")
        self.repo.commit("rebased")
        self.assert_passes(self.ratchet(GITHUB_REF="refs/heads/topic", GITHUB_EVENT_BEFORE="2" * 40))
        self.repo.ledger_files(rows=[row("A")])
        self.assert_fails(self.ratchet(GITHUB_REF="refs/heads/topic", GITHUB_EVENT_BEFORE="2" * 40), "removed: B")

    def test_force_pushed_dev_fails_on_missing_before(self):
        self.based(rows=[row("A")])
        for ref in ("refs/heads/dev", "refs/heads/main"):
            self.assert_fails(self.ratchet(GITHUB_REF=ref, GITHUB_EVENT_BEFORE="2" * 40), "missing from history")

    def test_whitespace_cell_rejected(self):
        self.based(rows=[row("A")])
        for bad in (row("A", status=" refined"), row("A", note="trailing ")):
            self.repo.ledger_files(rows=[bad])
            self.assert_fails(self.ratchet(), "surrounding whitespace")
        self.repo.ledger_files(rows=[row("A")], pairs=["A \tpencil_array::f\tall"])
        self.assert_fails(self.ratchet(), "surrounding whitespace")

    def test_entry_resolution_cannot_launder(self):
        self.based(rows=[row("L", entry="-"), row("M", entry="-", **{"class": "proto"})])
        self.repo.ledger_files(rows=[row("L", entry="pencil_array::g", **{"class": "vocab", "status": "-"}),
                                     row("M", entry="pencil_array::h", **{"class": "proto"}, status="trusted:mpi-native")])
        self.assert_fails(self.ratchet(), "downgraded: L\tpencil_array::g", "reclassified: L\tpencil_array::g",
                          "downgraded: M\tpencil_array::h")
        self.repo.ledger_files(rows=[row("L", entry="pencil_array::g"), row("M", entry="pencil_array::h", **{"class": "proto"})])
        self.assert_passes(self.ratchet())

    def test_entry_change_authorizes_only_the_move(self):
        moved = "E\tpencil_array::a\tresult\tall\tentry-changed\tpublic facade\t4"
        self.based(rows=[row("E", entry="pencil_array::a", test="crates/x/tests/t.rs::t")])
        self.repo.ledger_files(rows=[row("E", entry="pencil_array::b", test="crates/x/tests/t.rs::t")],
                               change_lines=[moved])
        self.assert_passes(self.ratchet())
        self.repo.ledger_files(rows=[row("E", entry="pencil_array::b", **{"class": "vocab", "status": "-"})],
                               change_lines=[moved])
        self.assert_fails(self.ratchet(), "downgraded: E\tpencil_array::b", "reclassified: E\tpencil_array::b",
                          "test-changed: E\tpencil_array::b")
        self.assertNotIn("entry-changed", self.ratchet().stderr)

    def test_entry_resolution_needs_a_new_row(self):
        self.based(rows=[row("L", entry="-"), row("L", entry="pencil_array::g")])
        self.repo.ledger_files(rows=[row("L", entry="pencil_array::g")])
        self.assert_fails(self.ratchet(), "removed: L\t-")

    def test_reclassifications(self):
        self.based(rows=[row("P", **{"class": "proto"}), row("T", **{"class": "native"}, status="trusted:mpi-native"),
                         row("N", **{"class": "native"})])
        self.repo.ledger_files(rows=[row("P"), row("T", **{"class": "vocab", "status": "-"}),
                                     row("N", **{"class": "native"}, status="trusted:mpi-native")])
        proc = self.ratchet()
        self.assert_fails(proc, "reclassified: P", "downgraded: T", "reclassified: T")
        self.assertNotIn(": N\t", proc.stderr)
        self.repo.ledger_files(rows=[row("P"), row("T", **{"class": "native"}, status="pending"),
                                     row("N", **{"class": "native"}, status="trusted:mpi-native")],
                               change_lines=["P\tpencil_array::f\tresult\tall\treclassified\tno MPI inputs\t3"])
        proc = self.ratchet()
        self.assert_fails(proc, "downgraded: T")
        self.assertNotIn("reclassified: P", proc.stderr)

    def test_rust_to_trusted_after_refined_and_trusted_to_pending(self):
        self.based(rows=[row("R", status="refined", final="T.r", test="crates/x/tests/t.rs::t")])
        self.repo.ledger_files(rows=[row("R", status="trusted:ieee754", final="T.r", test="crates/x/tests/t.rs::t")])
        self.assert_fails(self.ratchet(), "downgraded: R")

    def test_cleared_final(self):
        self.based(rows=[row("S", final="Thm.s")], finals=["Thm.s\tQ"])
        self.repo.ledger_files(rows=[row("S")], finals=["Thm.s\tQ"])
        self.assert_fails(self.ratchet(), "statement-changed: S")

    def test_changed_kernels_and_glue_item(self):
        r = dict(status="refined", final="Thm.s", kernels="K.a=crates/x/src/k.rs::a K.b=crates/x/src/k.rs::b")
        self.based(rows=[row("S", **r), row("G", status="glue:codec", final="Thm.g", glue_item="crates/x/src/g.rs::g=I.g")],
                   finals=["Thm.g\tQ", "Thm.s\tQ"])
        self.repo.ledger_files(rows=[row("S", **r | {"kernels": "K.a=crates/x/src/k.rs::a"}),
                                     row("G", status="glue:codec", final="Thm.g", glue_item="crates/x/src/g.rs::h=I.h")],
                               finals=["Thm.g\tQ", "Thm.s\tQ"])
        self.assert_fails(self.ratchet(), "statement-changed: S", "statement-changed: G")

    def test_duplicated_old_approval_does_not_authorize(self):
        old = "A.b\tpencil_array::f\tresult\tall\tremoved\tgone once\t3"
        self.based(rows=[row("A.a"), row("A.b")], change_lines=[old])
        self.repo.ledger_files(rows=[row("A.a")], change_lines=[old, old])
        self.assert_fails(self.ratchet(), "duplicate change line")
        self.repo.ledger_files(rows=[row("A.a")], change_lines=[old, old.replace("gone once\t3", "gone again\t7")])
        self.assert_passes(self.ratchet())

    def test_second_change_entry_for_same_key(self):
        first = "S\tpencil_array::f\tresult\tall\tstatement-changed\tadd H\t5"
        self.based(rows=[row("S", final="Thm.s")], finals=["Thm.s\tH -> Q"], change_lines=[first])
        self.repo.ledger_files(rows=[row("S", final="Thm.s")], finals=["Thm.s\tH -> K -> Q"], change_lines=[first])
        self.assert_fails(self.ratchet(), "statement-changed: S")
        second = "S\tpencil_array::f\tresult\tall\tstatement-changed\tadd K\t9"
        self.repo.ledger_files(rows=[row("S", final="Thm.s")], finals=["Thm.s\tH -> K -> Q"],
                               change_lines=[first, second])
        self.assert_passes(self.ratchet())
        self.repo.ledger_files(rows=[row("S", final="Thm.s")], finals=["Thm.s\tH -> K -> Q"],
                               change_lines=[first, second[:-2]])
        self.assert_fails(self.ratchet(), "reason and pr non-empty")


class TouchedTest(Fixture):
    ROWS = [
        # kernel-less glue row whose chain crosses an intermediate wrapper
        row("G", status="glue:flag-selection", entry="pencil_io::create", features="pencil-io:hdf5",
            chain="crates/pencil-io/src/hdf5_io.rs::create -> crates/pencil-io/src/wrapper.rs::open_flags"
                  " -> crates/pencil-io/src/ffi.rs::flags",
            test="crates/pencil-io/tests/h.rs::create_flags", glue_item="crates/pencil-io/src/ffi.rs::flags=I.f"),
        # kernel-less trusted row without a chain
        row("T", status="trusted:program-order", entry="pencil_array::run_order",
            test="crates/pencil-array/tests/o.rs::order"),
        row("P", entry="pencil_fft::pending_thing"),
    ]

    def setUp(self):
        super().setUp()
        r = self.repo
        for rel in ["Cargo.toml", "Cargo.lock", "crates/pencil-io/Cargo.toml", "crates/pencil-io/src/lib.rs",
                    "crates/pencil-array/Cargo.toml", "crates/pencil-array/src/lib.rs",
                    "crates/pencil-fft/Cargo.toml", "crates/pencil-fft/src/lib.rs", "crates/pencil-io/tests/h.rs",
                    "crates/pencil-array/tests/o.rs"]:
            r.write(rel, "// v1\n")
        r.write("crates/pencil-io/src/hdf5_io.rs", "pub fn create() { crate::wrapper::open_flags(); }\n")
        r.write("crates/pencil-io/src/wrapper.rs", "pub fn open_flags() { crate::ffi::flags(); }\n")
        r.write("crates/pencil-io/src/ffi.rs", "pub fn flags() {}\n")
        r.write("crates/pencil-array/src/order.rs", "pub fn run_order() {}\n")
        r.ledger_files(rows=self.ROWS)
        r.git("update-ref", "refs/remotes/origin/dev", r.commit("base"))

    def listed(self, rel: str) -> set[str]:
        self.repo.write(rel, (self.repo.root / rel).read_text() + "// v2\n")
        proc = self.ratchet("--touched")
        self.assert_passes(proc)
        return {line.split("\t")[0] for line in proc.stdout.splitlines()[1:]}

    def test_intermediate_wrapper(self):
        self.assertEqual(self.listed("crates/pencil-io/src/wrapper.rs"), {"G"})

    def test_module_gate(self):
        self.assertEqual(self.listed("crates/pencil-io/src/lib.rs"), {"G"})

    def test_root_manifest(self):
        self.assertEqual(self.listed("Cargo.toml"), {"G", "T"})

    def test_member_manifest(self):
        self.assertEqual(self.listed("crates/pencil-array/Cargo.toml"), {"T"})

    def test_entry_file_of_trusted_row(self):
        self.assertEqual(self.listed("crates/pencil-array/src/order.rs"), {"T"})

    def test_lockfile(self):
        self.assertEqual(self.listed("Cargo.lock"), {"G", "T"})

    def test_unrelated_file(self):
        self.assertEqual(self.listed("README.md"), set())

    def test_macro_invocation_only_change(self):
        # sol-4 finding 2: the method comes from a macro in macro.rs, instantiated in inst.rs
        r = self.repo
        r.write("crates/pencil-io/src/macro.rs", "macro_rules! api {\n    ($plan:ident, $n:expr) => {\n"
                                                 "        impl $plan {\n            pub fn entry(&self) -> u32 "
                                                 "{ crate::k::kfn($n) }\n        }\n    };\n}\npub(crate) use api;\n")
        r.write("crates/pencil-io/src/inst.rs", "pub struct Plan;\ncrate::macro::api!(Plan, 1);\n")
        r.write("crates/pencil-io/src/k.rs", "pub fn kfn(x: u32) -> u32 { x }\n")
        macro_row = row("M", status="refined", entry="pencil_io::Plan::entry", test="crates/pencil-io/tests/h.rs::m",
                        chain="crates/pencil-io/src/macro.rs::Plan::entry -> crates/pencil-io/src/k.rs::kfn",
                        kernels="K.kfn=crates/pencil-io/src/k.rs::kfn")
        r.ledger_files(rows=[*self.ROWS, macro_row])
        r.git("update-ref", "refs/remotes/origin/dev", r.commit("macro base"))
        r.write("crates/pencil-io/src/inst.rs", "pub struct Plan;\ncrate::macro::api!(Plan, 2);\n")
        proc = self.ratchet("--touched")
        self.assert_passes(proc)
        self.assertEqual({line.split("\t")[0] for line in proc.stdout.splitlines()[1:]}, {"M"})

    def rows_listed(self, rows: list[str]) -> set[str]:
        self.repo.write("spec/impl_coverage.tsv", ledger(*rows))
        proc = self.ratchet("--touched")
        self.assert_passes(proc)
        return {line.split("\t")[0] for line in proc.stdout.splitlines()[1:]}

    def test_changed_evidence_fields(self):
        g, t, p = self.ROWS
        self.assertEqual(self.rows_listed([g.replace("pencil-io:hdf5", "pencil-io:mpi,hdf5"), t, p]), {"G"})
        self.assertEqual(self.rows_listed([g, t.replace("o.rs::order", "o.rs::order2"), p]), {"T"})
        self.assertEqual(self.rows_listed([g, t, p, row("N", status="trusted:program-order", test="x")]), {"N"})


KERNEL = "crates/demo/src/demo_kernel.rs"
KERNEL_SRC = "pub fn kfn(x: u32) -> u32 { x }\npub fn other(x: u32) -> u32 { x }\npub const LIMIT: u32 = 3;\n"
CALLER = "crates/demo/src/caller.rs"
GLUE = "crates/demo/src/glue.rs"
TEST = "crates/demo/tests/t.rs"


class RustAuditTest(Fixture):
    def setUp(self):
        super().setUp()
        r = self.repo
        r.install_scripts()
        r.write("spec/aeneas_kernels.tsv", f"demo_kernel\t{KERNEL}\n")
        r.write("crates/demo/src/lib.rs", "mod caller;\nmod demo_kernel;\nmod glue;\n")
        r.write(KERNEL, KERNEL_SRC)
        r.write(TEST, "#[test]\nfn calls_entry() { demo::entry(1); }\n#[test]\nfn unrelated() {}\n")
        r.write(CALLER, "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n"
                        "pub fn sibling(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        r.write(GLUE, "pub fn flags() -> u32 { 1 }\n")

    def run_rows(self, *rows: str) -> subprocess.CompletedProcess:
        self.repo.write("spec/impl_coverage.tsv", ledger(*rows))
        return self.repo.run("impl_coverage_rust.py")

    def audit(self, lean: str = "kfn", rust: str = "kfn", **fields: str) -> subprocess.CompletedProcess:
        return self.run_rows(row("Demo", **{
            "status": "refined", "entry": "demo::entry", "final": "PencilSpec.Impl.Thm",
            "kernels": f"PencilSpec.Impl.DemoKernel.{lean}={KERNEL}::{rust}",
            "chain": f"{CALLER}::entry -> {KERNEL}::{rust}", "test": f"{TEST}::calls_entry"} | fields))

    def glue(self, **fields: str) -> subprocess.CompletedProcess:
        self.repo.write(CALLER, "pub fn entry() -> u32 { crate::glue::flags() }\n")
        return self.run_rows(row("Glue", **{
            "status": "glue:flag-selection", "entry": "demo::entry", "final": "PencilSpec.Impl.G",
            "glue_item": f"{GLUE}::flags=PencilSpec.Impl.Glue.flags", "hypotheses": "flag-selection",
            "test": f"{TEST}::calls_entry"} | fields))

    def test_valid_row_passes(self):
        self.assert_passes(self.audit())

    def test_entry_must_exist(self):
        self.assert_fails(self.audit(entry="demo::no_such_entry"),
                          "entry demo::no_such_entry is not defined", "does not start at the entry")

    def test_chain_must_start_at_entry(self):
        self.assert_fails(self.audit(chain=f"{CALLER}::sibling -> {KERNEL}::kfn"), "does not start at the entry")
        self.repo.write("crates/other/src/lib.rs", "pub fn entry(x: u32) -> u32 { demo::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(chain=f"crates/other/src/lib.rs::entry -> {KERNEL}::kfn"),
                          "does not start at the entry")

    def test_one_hop_chain_fails(self):
        self.assert_fails(self.audit(chain=f"{KERNEL}::kfn"), "at least two hops", "does not start at the entry")
        self.assert_fails(self.audit(chain=""), "at least two hops")

    def test_kernel_file_as_entry_fails(self):
        self.assert_fails(self.audit(entry="demo::kfn", chain=f"{KERNEL}::kfn -> {KERNEL}::kfn"),
                          "entry demo::kfn is not defined in a production non-kernel file")

    def test_chain_must_end_at_listed_kernel(self):
        self.assert_fails(self.audit(chain=f"{CALLER}::entry -> {KERNEL}::kfn ; {CALLER}::entry -> {KERNEL}::other"),
                          "not a listed kernel")

    def test_caller_only_in_cfg_test_fails(self):
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x }\n#[cfg(test)]\nmod tests {\n"
                                "    fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.assert_fails(self.audit(), "does not reference")

    def test_caller_only_under_cfg_all_test_fails(self):
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x }\n#[cfg(all(test, feature = \"mpi\"))]\n"
                                "mod tests {\n    fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.assert_fails(self.audit(), "does not reference")
        self.repo.write(CALLER, "#[cfg(any(test, feature = \"mpi\"))]\n"
                                "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_passes(self.audit())
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x }\n#[cfg(feature = \"mpi\")]\n"
                                "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(), "is ambiguous among candidate item(s) in crates/demo/src/caller.rs")

    def test_test_gated_module_file_is_test_code(self):
        self.repo.write("crates/demo/src/lib.rs", "mod demo_kernel;\nmod glue;\n"
                                                  "#[cfg(all(test, feature = \"mpi\"))]\nmod caller;\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined", "is not a production module")

    def test_caller_in_macro_rules_passes(self):
        self.repo.write(CALLER, "macro_rules! make {\n    () => {\n        pub fn entry(x: u32) -> u32 "
                                "{ crate::demo_kernel::kfn(x) }\n    };\n}\nmake!();\n")
        self.assert_passes(self.audit())

    def test_production_fn_as_test_fails(self):
        self.assert_fails(self.audit(test=f"{CALLER}::sibling"), "is not a registered test")

    def test_test_must_mention_entry(self):
        self.assert_fails(self.audit(test=f"{TEST}::unrelated"), "does not call the entry demo::entry")
        self.assert_fails(self.audit(test=f"{TEST}::missing"), "does not exist")

    def test_test_in_cfg_test_module_passes(self):
        self.repo.write(CALLER, self.repo.root.joinpath(CALLER).read_text()
                        + "#[cfg(test)]\nmod tests {\n    #[tokio::test]\n    async fn t() { super::entry(1); }\n}\n")
        self.assert_passes(self.audit(test=f"{CALLER}::t"))

    def test_dead_code_allow_on_kernel_module_fails(self):
        self.repo.write("crates/demo/src/lib.rs", "mod caller;\n#[cfg_attr(not(test), allow(dead_code))]\nmod demo_kernel;\n")
        self.assert_fails(self.audit(), "dead_code/unused allowed on mod demo_kernel")

    def test_cargo_toml_lints_fail(self):
        self.repo.write("Cargo.toml", "[workspace]\nmembers = [\"crates/demo\"]\n\n[workspace.lints.rust]\n"
                                      "dead_code = \"allow\"  # temporary\n")
        self.assert_fails(self.audit(), "Cargo.toml: [workspace.lints.rust] dead_code")
        self.repo.write("Cargo.toml", "[workspace]\n")
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[lints.rust]\n"
                                                  "unused_imports = { level = \"allow\", priority = -1 }\n")
        self.assert_fails(self.audit(), "crates/demo/Cargo.toml: [lints.rust] unused_imports")
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[lints.rust]\nunsafe_code = \"forbid\"\n")
        self.assert_passes(self.audit())

    def test_swapped_kernel_pair_fails(self):
        self.assert_fails(self.audit(lean="other"), "is not the Aeneas name PencilSpec.Impl.DemoKernel.kfn")

    def test_pub_const_reference_passes(self):
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x.min(crate::demo_kernel::LIMIT) }\n")
        self.assert_passes(self.audit(lean="LIMIT", rust="LIMIT"))

    def test_whitespace_cell_rejected(self):
        self.assert_fails(self.audit(status=" refined", test=f"{TEST}::missing"), "surrounding whitespace")

    def test_glue_cross_file_needs_chain(self):
        self.assert_fails(self.glue(), "is not the entry item; record the chain")
        self.assert_passes(self.glue(chain=f"{CALLER}::entry -> {GLUE}::flags"))
        self.assert_fails(self.glue(chain=f"{CALLER}::entry -> {KERNEL}::kfn"), "not the glue item")

    def trusted(self, chain: str) -> subprocess.CompletedProcess:
        return self.run_rows(row("T", status="trusted:program-order", entry="demo::entry",
                                 test=f"{TEST}::calls_entry", chain=chain))

    def test_same_file_glue_needs_chain_and_owner(self):
        # carbon-3 finding 2.1: an uncalled same-file glue item under a bogus owner
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x + 1 }\npub fn uncalled_glue(x: u32) -> u32 { x + 2 }\n")
        glue = dict(glue_item=f"{CALLER}::Nonexistent::uncalled_glue=PencilSpec.Impl.X")
        proc = self.run_rows(row("Glue", status="glue:flag-selection", entry="demo::entry", final="PencilSpec.Impl.G",
                                 hypotheses="flag-selection", test=f"{TEST}::calls_entry", **glue))
        self.assert_fails(proc, "is not exactly one item", "is not the entry item; record the chain")
        same = dict(status="glue:flag-selection", entry="demo::entry", final="PencilSpec.Impl.G",
                    hypotheses="flag-selection", test=f"{TEST}::calls_entry")
        self.assert_fails(self.run_rows(row("Glue", **same, glue_item=f"{CALLER}::uncalled_glue=I.g")),
                          "is not the entry item; record the chain")
        self.assert_fails(self.run_rows(row("Glue", **same, glue_item=f"{CALLER}::uncalled_glue=I.g",
                                            chain=f"{CALLER}::entry -> {CALLER}::uncalled_glue")), "does not reference")
        self.assert_passes(self.run_rows(row("Glue", **same, glue_item=f"{CALLER}::entry=I.g")))

    def test_bogus_owner_on_final_hop(self):
        # carbon-3 finding 2.2: `BogusType::flags` must not fall back to `Real::flags`, nor degrade to a bare name
        self.repo.write(GLUE, "pub struct Real;\nimpl Real {\n    pub fn flags() -> u32 { 1 }\n}\n")
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { let flags = x; flags }\n")
        proc = self.run_rows(row("Glue", status="glue:flag-selection", entry="demo::entry", final="PencilSpec.Impl.G",
                                 hypotheses="flag-selection", test=f"{TEST}::calls_entry",
                                 glue_item=f"{GLUE}::BogusType::flags=I.f", chain=f"{CALLER}::entry -> {GLUE}::BogusType::flags"))
        self.assert_fails(proc, "chain hop crates/demo/src/glue.rs::BogusType::flags is not defined",
                          "does not reference crates/demo/src/glue.rs::BogusType::flags", "is not exactly one item")
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { let flags = x; flags }\n")
        self.assertIn("does not reference", self.trusted(f"{CALLER}::entry -> {GLUE}::Real::flags").stderr)
        self.repo.write(CALLER, "pub fn entry() -> u32 { crate::glue::Real::flags() }\n")
        self.assert_passes(self.trusted(f"{CALLER}::entry -> {GLUE}::Real::flags"))
        self.repo.write(CALLER, "pub fn entry() -> usize { std::mem::size_of::<crate::glue::Real>() }\n")
        self.assert_passes(self.trusted(f"{CALLER}::entry -> {GLUE}::Real"))
        self.assertIn("is not defined", self.trusted(f"{CALLER}::entry -> {GLUE}::Bogus::Real").stderr)

    def test_macro_trait_impl_methods_are_not_free(self):
        self.repo.write(CALLER, "pub trait Scalar { fn sum(self) -> u32; }\n"
                                "macro_rules! scalar {\n    ($ty:ty) => {\n        impl Scalar for $ty {\n"
                                "            fn sum(self) -> u32 { crate::demo_kernel::kfn(self as u32) }\n        }\n    };\n}\n"
                                "scalar!(u8);\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { 1u8.sum(); }\n")
        self.assert_fails(self.audit(entry="demo::sum", chain=f"{CALLER}::sum -> {KERNEL}::kfn"), "entry demo::sum is not defined")
        q = "<u8 as Scalar>::sum"
        self.assert_passes(self.audit(entry=f"demo::{q}", chain=f"{CALLER}::{q} -> {KERNEL}::kfn"))
        self.assert_fails(self.audit(entry="demo::<u16 as Scalar>::sum", chain=f"{CALLER}::<u16 as Scalar>::sum -> {KERNEL}::kfn"),
                          "is not defined")

    def test_trusted_chain_to_external_constant(self):
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[features]\nnonexistent = []\n\n"
                                                  "[dependencies]\nmpi = { workspace = true, optional = true }\n")
        self.repo.write(CALLER, "pub fn entry() -> i32 { mpi::ffi::MPI_MODE_EXCL }\n")
        self.assert_passes(self.trusted(f"{CALLER}::entry -> mpi::ffi::MPI_MODE_EXCL"))
        self.assert_fails(self.trusted(f"{CALLER}::entry -> {GLUE}::no_such"), "is not defined outside test code")
        self.assert_fails(self.trusted(""), "needs chains entry -> ... -> native endpoint")
        self.assert_fails(self.trusted(f"{CALLER}::entry"), "needs chains entry -> ... -> native endpoint")
        self.repo.write(CALLER, "use mpi::ffi::{self, MPI_MODE_EXCL};\npub fn entry() -> i32 { MPI_MODE_EXCL }\n")
        self.assert_passes(self.trusted(f"{CALLER}::entry -> mpi::ffi::MPI_MODE_EXCL"))

    def test_nonexistent_native_endpoint(self):
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[features]\nnonexistent = []\n\n"
                                                  "[dependencies]\nmpi = \"0.8\"\n")
        self.repo.write(CALLER, "const MPI_MODE_EXCL: i32 = 1;\npub fn entry() -> i32 { MPI_MODE_EXCL }\n")
        for endpoint in ("nonexistent::lib::MPI_MODE_EXCL", "mpi::ffi::MPI_MODE_EXCL"):
            self.assert_fails(self.trusted(f"{CALLER}::entry -> {endpoint}"), "does not reference " + endpoint)
        self.repo.write(CALLER, "use mpi::ffi::*;\nconst MPI_MODE_EXCL: i32 = 1;\npub fn entry() -> i32 { MPI_MODE_EXCL }\n")
        self.assert_fails(self.trusted(f"{CALLER}::entry -> mpi::ffi::MPI_MODE_EXCL"), "does not reference")
        self.repo.write(CALLER, "pub fn entry() -> i32 { nonexistent::lib::MPI_MODE_EXCL }\n")
        self.assert_fails(self.trusted(f"{CALLER}::entry -> nonexistent::lib::MPI_MODE_EXCL"), "does not reference")

    def test_decoy_method_does_not_stand_in_for_wanted(self):
        self.repo.write(CALLER, "pub struct Wanted;\npub struct Decoy;\nimpl Wanted {\n    pub fn entry(&self, x: u32) -> u32 { x }\n}\n"
                                "impl Decoy {\n    pub fn entry(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.assert_fails(self.audit(entry="demo::Wanted::entry", chain=f"{CALLER}::Wanted::entry -> {KERNEL}::kfn"),
                          "chain hop crates/demo/src/caller.rs::Wanted::entry does not reference")
        self.assert_fails(self.audit(entry="demo::Wanted::entry", chain=f"{CALLER}::Decoy::entry -> {KERNEL}::kfn"),
                          "does not start at the entry item crates/demo/src/caller.rs::Wanted::entry")
        self.assert_fails(self.audit(entry="demo::entry", chain=f"{CALLER}::entry -> {KERNEL}::kfn"),
                          "entry demo::entry is not defined")
        self.assert_passes(self.audit(entry="demo::Decoy::entry", chain=f"{CALLER}::Decoy::entry -> {KERNEL}::kfn"))

    def test_trait_impl_method_resolves(self):
        self.repo.write(CALLER, "pub struct Guard<'a, T>(&'a T);\nimpl<'a, T: Copy> Drop for Guard<'a, T>\nwhere\n"
                                "    T: Clone,\n{\n    fn drop(&mut self) { crate::demo_kernel::kfn(1); }\n}\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { drop(demo::Guard(&1)); }\n")
        self.assert_passes(self.audit(entry="demo::Guard::drop", chain=f"{CALLER}::Guard::drop -> {KERNEL}::kfn"))

    def test_ambiguous_entry(self):
        self.repo.write(GLUE, "pub fn flags() -> u32 { 1 }\npub fn entry(x: u32) -> u32 { x }\n")
        self.assert_fails(self.audit(), "entry demo::entry is ambiguous among candidate item(s) in "
                                        "crates/demo/src/caller.rs, crates/demo/src/glue.rs")
        self.assert_passes(self.audit(entry="demo::caller::entry"))

    def test_nonexistent_qualified_entry(self):
        self.assert_fails(self.audit(entry="demo::missing_type::entry"), "matches no candidate item(s) in crates/demo/src/caller.rs")
        self.assert_fails(self.audit(entry="demo::MissingType::entry"), "entry demo::MissingType::entry is not defined")

    def test_orphan_caller_file(self):
        self.repo.write("crates/demo/src/lib.rs", "mod demo_kernel;\nmod glue;\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined", "is not a production module")

    def test_unregistered_test_helper(self):
        self.repo.write(TEST, "fn calls_entry() { demo::entry(1); }\n")
        self.assert_fails(self.audit(), "is not a registered test")
        self.repo.write(CALLER, self.repo.root.joinpath(CALLER).read_text()
                        + "#[cfg(test)]\nmod tests {\n    fn helper() { super::entry(1); }\n}\n")
        self.assert_fails(self.audit(test=f"{CALLER}::helper"), "is not a registered test")

    def test_function_reference_is_not_a_call(self):
        self.repo.write(TEST, "#[test]\nfn calls_entry() { let _ = demo::entry; }\n")
        self.assert_fails(self.audit(), "does not call the entry demo::entry")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { let p = demo::Plan; p.entry(1); }\n")
        self.assert_passes(self.audit())

    def test_private_entry_through_public_facade(self):
        self.repo.write(CALLER, "fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n"
                                "fn middle(x: u32) -> u32 { entry(x) }\n"
                                "macro_rules! go { ($x:expr) => { middle($x) }; }\n"
                                "macro_rules! api { () => { pub fn facade(x: u32) -> u32 { go!(x) } }; }\napi!();\n"
                                "pub fn sibling(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::facade(1); }\n#[test]\nfn unrelated() { demo::sibling(1); }\n"
                              "#[test]\nfn generated() { demo::gen_facade(1); }\n")
        self.assert_passes(self.audit())
        self.repo.write(CALLER, self.repo.root.joinpath(CALLER).read_text()
                        + "macro_rules! gen { ($name:ident => $call:expr) => { pub fn $name(x: u32) -> u32 { $call } }; }\n"
                          "gen! { gen_facade => middle(x) }\n"
                          "macro_rules! pass { ($name:ident => $f:ident) => { pub fn $name(x: u32) -> u32 { $f(x) } }; }\n"
                          "pass! { pass_facade => middle }\n"
                          "macro_rules! wrap { ($name:ident) => { pub fn $name(x: u32) -> u32 { middle(x) } }; }\n"
                          "wrap! { wrap_facade }\n"
                          "fn other(x: u32) -> u32 { x }\n"
                          "macro_rules! rw {\n"
                          "    ($(#[$m:meta])* write $name:ident => $e:expr) => { pub fn $name(x: u32) -> Option<u32> { middle(x); $e } };\n"
                          "    ($(#[$m:meta])* read $name:ident => $e:expr) => { pub fn $name(x: u32) -> Option<u32> { other(x); $e } };\n"
                          "}\n"
                          "rw! {\n    /// Writes.\n    write rw_facade => Some(1)\n}\n"
                          "rw! { read read_facade => Some(2) }\n")
        self.assert_passes(self.audit(test=f"{TEST}::generated"))
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::wrap_facade(1); }\n")
        self.assert_passes(self.audit())
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::rw_facade(1); }\n#[test]\nfn read_only() { demo::read_facade(1); }\n"
                              "#[test]\nfn expression() { let _ = Some(1); }\n")
        self.assert_passes(self.audit())
        self.assert_fails(self.audit(test=f"{TEST}::read_only"), "does not call the entry")
        self.assert_fails(self.audit(test=f"{TEST}::expression"), "does not call the entry")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::pass_facade(1); }\n#[test]\nfn unrelated() { demo::sibling(1); }\n")
        self.assert_passes(self.audit())
        self.assert_fails(self.audit(test=f"{TEST}::unrelated"), "does not call the entry")
        self.assert_fails(self.audit(test=f"{TEST}::unrelated"), "does not call the entry demo::entry or a production caller")

    def test_helper_delegating_test(self):
        self.repo.write(TEST, "#[test]\nfn calls_entry() { outer(); }\nfn outer() { inner(2) }\n"
                              "fn inner(x: u32) { demo::entry(x); }\nfn uncalled() { demo::entry(3); }\n"
                              "#[test]\nfn unrelated() { uncalled_not(); }\nfn uncalled_not() { demo::sibling(1); }\n")
        self.assert_passes(self.audit())
        self.assert_fails(self.audit(test=f"{TEST}::unrelated"), "does not call the entry")
        self.assert_fails(self.audit(test=f"{TEST}::inner"), "is not a registered test")

    def test_new_entry_needs_its_type(self):
        self.repo.write(CALLER, "pub struct Plan;\npub struct Other;\nimpl Plan {\n"
                                "    pub fn new() -> u32 { crate::demo_kernel::kfn(1) }\n}\n"
                                "impl Other {\n    pub fn new() -> u32 { 1 }\n}\n")
        chain = f"{CALLER}::Plan::new -> {KERNEL}::kfn"
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::Plan::<1>::new(); }\n#[test]\nfn other() { demo::Other::new(); }\n")
        self.assert_passes(self.audit(entry="demo::Plan::new", chain=chain))
        self.assert_fails(self.audit(entry="demo::Plan::new", chain=chain, test=f"{TEST}::other"), "does not call the entry")

    def test_statically_disabled_test(self):
        for gate in ("#[cfg(any())]\n", "#[cfg(not(all()))]\n", "#[cfg(all(feature = \"x\", not(test)))]\n",
                     "#[cfg_attr(feature = \"x\", cfg(feature = \"y\"))]\n"):
            self.repo.write(TEST, f"{gate}#[test]\nfn calls_entry() {{ demo::entry(1); }}\n")
            self.assert_fails(self.audit(), "is removed from test builds")
        self.repo.write(TEST, "#[cfg(any())]\nmod inner {\n    #[test]\n    fn calls_entry() { demo::entry(1); }\n}\n")
        self.assert_fails(self.audit(), "is removed from test builds")
        self.repo.write(TEST, "#![cfg(not(any(test, all())))]\n#[test]\nfn calls_entry() { demo::entry(1); }\n")
        self.assert_fails(self.audit(), "is removed from test builds")
        self.repo.write(TEST, "#[cfg(all(feature = \"mpi\", not(any())))]\n#[cfg_attr(test, cfg(all()))]\n#[test]\n"
                              "fn calls_entry() { demo::entry(1); }\n")
        self.assert_passes(self.audit())

    def test_statically_disabled_production_items(self):
        for gate in ("#[cfg(any())]", "#[cfg(not(all()))]", "#[cfg(all(feature = \"x\", any()))]",
                     "#[cfg_attr(not(test), cfg_attr(all(), cfg(any())))]",
                     "#[cfg_attr(unix, cfg_attr(windows, cfg(any())))]"):
            self.repo.write(CALLER, f"{gate}\npub fn entry(x: u32) -> u32 {{ crate::demo_kernel::kfn(x) }}\n")
            self.assert_fails(self.audit(), "entry demo::entry is not defined")
        self.repo.write("crates/demo/src/lib.rs", "#[cfg_attr(test, cfg(any()))]\nmod caller;\nmod demo_kernel;\n")
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_passes(self.audit())
        self.repo.write("crates/demo/src/lib.rs", "#[cfg(not(any(all())))]\nmod caller;\nmod demo_kernel;\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined", "is not a production module")
        self.repo.write("crates/demo/src/lib.rs", "mod caller;\nmod demo_kernel;\n")
        self.repo.write(CALLER, "#![cfg_attr(feature = \"x\", cfg(feature = \"y\"))]\n"
                                "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(), "is not a production module")

    def test_inherent_and_trait_method_in_one_file(self):
        self.repo.write(CALLER, "pub struct Wanted;\npub trait Other { fn entry(&self, x: u32) -> u32; }\n"
                                "impl Wanted {\n    pub fn entry(&self, x: u32) -> u32 { x }\n}\n"
                                "impl Other for Wanted {\n    fn entry(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::Wanted.entry(1); }\n")
        self.assert_fails(self.audit(entry="demo::Wanted::entry", chain=f"{CALLER}::Wanted::entry -> {KERNEL}::kfn"),
                          "chain hop crates/demo/src/caller.rs::Wanted::entry does not reference")
        qualified = "<Wanted as Other>::entry"
        self.assert_passes(self.audit(entry=f"demo::{qualified}", chain=f"{CALLER}::{qualified} -> {KERNEL}::kfn"))
        self.repo.write(CALLER, self.repo.root.joinpath(CALLER).read_text()
                        + "pub trait Third { fn entry(&self, x: u32) -> u32; }\n"
                          "impl Third for Wanted {\n    fn entry(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.repo.write(CALLER, self.repo.root.joinpath(CALLER).read_text().replace(
            "impl Wanted {\n    pub fn entry(&self, x: u32) -> u32 { x }\n}\n", ""))
        self.assert_fails(self.audit(entry="demo::Wanted::entry", chain=f"{CALLER}::Wanted::entry -> {KERNEL}::kfn"),
                          "is ambiguous among candidate item(s)", "matches 2 items; qualify it")
        self.assert_passes(self.audit(entry=f"demo::{qualified}", chain=f"{CALLER}::{qualified} -> {KERNEL}::kfn"))

    def test_two_inherent_impls_in_one_file(self):
        self.repo.write(CALLER, "pub struct W<T>(T);\nimpl W<u8> {\n    pub fn entry(&self) -> u32 { crate::demo_kernel::kfn(1) }\n}\n"
                                "impl W<u16> {\n    pub fn entry(&self) -> u32 { 2 }\n}\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::W(1u8).entry(); }\n")
        self.assert_fails(self.audit(entry="demo::W::entry", chain=f"{CALLER}::W::entry -> {KERNEL}::kfn"),
                          "is ambiguous among candidate item(s)")

    def test_macro_invocation_must_be_live_and_select_the_arm(self):
        # sol-4 finding 1
        api = ("pub struct Plan;\nmacro_rules! api {\n    (no, $plan:ident) => {\n        impl $plan {\n"
               "            pub fn entry(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n        }\n    };\n"
               "    (yes, $plan:ident) => {\n        impl $plan {}\n    };\n    ($plan:ident) => { api!(no, $plan); };\n}\n")
        chain = dict(entry="demo::Plan::entry", chain=f"{CALLER}::Plan::entry -> {KERNEL}::kfn")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::Plan.entry(1); }\n")
        self.repo.write(CALLER, api + "api!(no, Plan);\n")
        self.assert_passes(self.audit(**chain))
        self.repo.write(CALLER, api + "api!(yes, Plan);\n")
        self.assert_fails(self.audit(**chain), "entry demo::Plan::entry is not defined")
        self.repo.write(CALLER, api + "macro_rules! unused {\n    () => { api!(no, Plan); };\n}\n")
        self.assert_fails(self.audit(**chain), "entry demo::Plan::entry is not defined")
        self.repo.write(CALLER, api + "macro_rules! used {\n    () => { api!(no, Plan); };\n}\nused!();\n")
        self.assert_passes(self.audit(**chain))
        # an invocation passing a metavariable on is not followed (fails closed)
        self.repo.write(CALLER, api + "api!(Plan);\n")
        self.assert_fails(self.audit(**chain), "entry demo::Plan::entry is not defined")
        # a string literal in the arguments cannot be matched after masking (fails closed)
        self.repo.write(CALLER, api.replace("(no, $plan:ident)", "(no, $plan:ident, $s:literal)") + 'api!(no, Plan, "s");\n')
        self.assert_fails(self.audit(**chain), "entry demo::Plan::entry is not defined")

    def test_macro_arm_selection_details(self):
        chain = dict(entry="demo::Plan::entry", chain=f"{CALLER}::Plan::entry -> {KERNEL}::kfn")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::Plan.entry(1); }\n")
        # shortcut in the audit: `impl` blocks start a line (rustfmt layout)
        entry_fn = "pub fn entry(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }"
        cases = [  # (macro arms, invocation, entry generated?)
            # top-level code of an arm counts only where that arm is selected
            (f"(a) => {{ {entry_fn} }}; (b) => {{ pub fn other(&self) {{}} }};", "impl Plan {\n    m!(b);\n}", False),
            (f"(a) => {{ {entry_fn} }}; (b) => {{ pub fn other(&self) {{}} }};", "impl Plan {\n    m!(a);\n}", True),
            # trailing tokens leave the arm unmatched
            (f"($p:ident) => {{\n        impl $p {{ {entry_fn} }}\n    }};", "m!(Plan, extra);", False),
            # a group is not an ident: the expr arm is selected
            (f"($p:ident) => {{}}; ($e:expr) => {{\n        impl Plan {{ {entry_fn} }}\n    }};", "m!((Plan));", True),
            (f"($p:ident) => {{\n        impl Plan {{ {entry_fn} }}\n    }}; ($e:expr) => {{}};", "m!((Plan));", False),
            # a string literal decides the arm in rustc; after masking it must fail closed
            (f"($p:ident, $s:literal) => {{}}; ($p:ident, $($rest:tt)*) => {{\n        impl $p {{ {entry_fn} }}\n    }};",
             'm!(Plan, "s");', False),
        ]
        for arms, call, generated in cases:
            self.repo.write(CALLER, f"pub struct Plan;\nmacro_rules! m {{\n    {arms}\n}}\n{call}\n")
            if generated:
                self.assert_passes(self.audit(**chain))
            else:
                self.assert_fails(self.audit(**chain), "entry demo::Plan::entry is not defined")

    def test_repeated_macro_parameter_binds_each_argument(self):
        self.repo.write(CALLER, "pub trait Scalar { fn sum(self) -> u32; }\n"
                                "macro_rules! scalars {\n    ($($ty:ty),+ $(,)?) => {$(\n        impl Scalar for $ty {\n"
                                "            fn sum(self) -> u32 { crate::demo_kernel::kfn(self as u32) }\n        }\n    )+};\n}\n"
                                "scalars!(i32, i64,);\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { 1i32.sum(); }\n")
        for ty in ("i32", "i64"):
            q = f"<{ty} as Scalar>::sum"
            self.assert_passes(self.audit(entry=f"demo::{q}", chain=f"{CALLER}::{q} -> {KERNEL}::kfn"))
        self.assert_fails(self.audit(entry="demo::<u8 as Scalar>::sum", chain=f"{CALLER}::<u8 as Scalar>::sum -> {KERNEL}::kfn"),
                          "is not defined")

    def test_inline_module_scopes(self):
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[dependencies]\nmpi = \"0.8\"\n")
        self.repo.write(GLUE, "pub fn open() -> i32 { 1 }\npub mod native {\n    use mpi::ffi;\n\n"
                              "    pub fn open() -> i32 {\n        ffi::MPI_MODE_EXCL\n    }\n}\n"
                              "pub mod other {\n    use mpi::ffi;\n}\npub fn open2() -> i32 { ffi::MPI_MODE_EXCL }\n")
        self.repo.write(CALLER, "pub fn entry() -> i32 { crate::glue::native::open() + crate::glue::open2() }\n")
        endpoint = "mpi::ffi::MPI_MODE_EXCL"
        self.assert_passes(self.trusted(f"{CALLER}::entry -> {GLUE}::native::open -> {endpoint}"))
        self.assert_fails(self.trusted(f"{CALLER}::entry -> {GLUE}::open -> {endpoint}"), f"{GLUE}::open does not reference")
        self.assert_fails(self.trusted(f"{CALLER}::entry -> {GLUE}::open2 -> {endpoint}"), f"{GLUE}::open2 does not reference")
        self.assert_fails(self.trusted(f"{CALLER}::entry -> {GLUE}::missing::open -> {endpoint}"), "is not defined")

    def test_import_alone_is_not_a_reference(self):
        # sol-4 finding 4
        for body in ("use std::mem::size_of; 0", "let f = std::mem::size_of; 0"):
            self.repo.write(CALLER, f"pub fn entry() -> usize {{ {body} }}\n")
            self.assert_fails(self.trusted(f"{CALLER}::entry -> std::mem::size_of"), "does not reference std::mem::size_of")
        for body in ("std::mem::size_of::<u8>()", "use std::mem::size_of; size_of::<u8>()", "use std::mem; mem::size_of::<u8>()"):
            self.repo.write(CALLER, f"pub fn entry() -> usize {{ {body} }}\n")
            self.assert_passes(self.trusted(f"{CALLER}::entry -> std::mem::size_of"))
        self.repo.write(CALLER, "pub fn entry() -> u32 { use crate::demo_kernel::LIMIT; 0 }\n")
        self.assert_fails(self.audit(lean="LIMIT", rust="LIMIT"), "does not reference")
        self.repo.write(CALLER, "pub fn entry() -> u32 { use crate::demo_kernel::kfn; 0 }\n")
        self.assert_fails(self.audit(), "does not reference")

    def test_bare_test_attribute_is_not_production(self):
        # sol-4 finding 3
        self.repo.write(CALLER, "#[test]\npub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined")

    def test_contradictory_feature_gate(self):
        self.repo.write(CALLER, "#[cfg(all(feature = \"x\", not(feature = \"x\")))]\n"
                                "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined")
        self.repo.write(CALLER, "#[cfg(all(feature = \"x\", not(feature = \"y\")))]\n"
                                "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_passes(self.audit())

    def test_row_features(self):
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[features]\n"
                                                  "default = [\"x\"]\nx = [\"dep:mpi\", \"z\"]\nz = []\ny = []\n")
        gated = lambda f: f"#[cfg(feature = \"{f}\")]\npub fn entry(x: u32) -> u32 {{ crate::demo_kernel::kfn(x) }}\n"  # noqa: E731
        self.repo.write(CALLER, gated("x"))
        for features in ("demo:x", "demo:default", "-", "other:y"):
            self.assert_passes(self.audit(features=features))
        self.assert_fails(self.audit(features="demo:y"), "entry demo::entry is not compiled with features demo:y")
        self.assert_fails(self.audit(features="demo:x demo:y"), "not compiled with features demo:y")
        self.repo.write(CALLER, gated("z"))
        self.assert_passes(self.audit(features="demo:default"))
        self.repo.write(CALLER, gated("x"))
        self.repo.write(TEST, "#[cfg(not(feature = \"x\"))]\n#[test]\nfn calls_entry() { demo::entry(1); }\n")
        self.assert_fails(self.audit(features="demo:x"), "test 'crates/demo/tests/t.rs::calls_entry' is not compiled in test builds")
        self.repo.write("crates/demo/src/lib.rs", "#[cfg(feature = \"y\")]\nmod caller;\nmod demo_kernel;\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::entry(1); }\n")
        self.assert_fails(self.audit(features="demo:x"), "entry demo::entry is not compiled with features demo:x")

    FEATURES = "[package]\nname = \"demo\"\n\n[features]\nx = []\ny = []\n"

    def test_route_disabled_under_recorded_features(self):
        # sol-5 finding 1: the call and the definition of the middle hop are gated on `y`
        self.repo.write("crates/demo/Cargo.toml", self.FEATURES)
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 {\n    #[cfg(feature = \"y\")]\n    return via_kernel(x);\n"
                                "    #[cfg(not(feature = \"y\"))]\n    x\n}\n"
                                "#[cfg(feature = \"y\")]\nfn via_kernel(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        chain = f"{CALLER}::entry -> {CALLER}::via_kernel -> {KERNEL}::kfn"
        self.assert_passes(self.audit(chain=chain, features="demo:y"))
        self.assert_fails(self.audit(chain=chain, features="demo:x"),
                          "chain hop crates/demo/src/caller.rs::entry does not reference crates/demo/src/caller.rs::via_kernel "
                          "(features demo:x)", "via_kernel is not defined outside test code (features demo:x)")
        self.assert_fails(self.audit(chain=chain, features="demo:y demo:x"), "(features demo:x)")

    def test_mutually_exclusive_definitions_resolve_under_features(self):
        self.repo.write("crates/demo/Cargo.toml", self.FEATURES)
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { via(x) }\n"
                                "#[cfg(feature = \"x\")]\nfn via(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n"
                                "#[cfg(not(feature = \"x\"))]\nfn via(x: u32) -> u32 { x }\n")
        chain = f"{CALLER}::entry -> {CALLER}::via -> {KERNEL}::kfn"
        self.assert_passes(self.audit(chain=chain, features="demo:x"))
        self.assert_fails(self.audit(chain=chain, features="demo:y"), "via does not reference crates/demo/src/demo_kernel.rs::kfn")
        self.assert_fails(self.audit(chain=chain), "chain hop crates/demo/src/caller.rs::via matches 2 items")

    def test_integration_target_required_features(self):
        # sol-5 finding 2: no Rust cfg on the test; only the Cargo target is gated
        self.repo.write("crates/demo/Cargo.toml", self.FEATURES + "\n[[test]]\nname = \"t\"\npath = \"tests/t.rs\"\n"
                                                                  "required-features = [\"y\"]\n")
        self.assert_fails(self.audit(features="demo:x"), "no test target including it is built with these features (t requires y)")
        self.assert_passes(self.audit(features="demo:x,y"))
        self.assert_passes(self.audit())  # features unknown: not checked
        self.repo.write("crates/demo/Cargo.toml", self.FEATURES + "\n[[test]]\nname = \"t\"\nrequired-features = [\"y\"]\n")
        self.assert_fails(self.audit(features="demo:x"), "t requires y")
        # a module file of the target is covered too
        self.repo.write(TEST, "mod helper;\n")
        self.repo.write("crates/demo/tests/t/helper.rs", "#[test]\nfn calls_entry() { demo::entry(1); }\n")
        self.assert_fails(self.audit(features="demo:x", test="crates/demo/tests/t/helper.rs::calls_entry"), "t requires y")

    def test_macro_entry_with_disabled_sibling_module(self):
        # sol-6 finding 1: a module gated off under the recorded features must not break macro lookup
        self.repo.write("crates/demo/Cargo.toml", self.FEATURES)
        self.repo.write("crates/demo/src/lib.rs", "mod caller;\nmod demo_kernel;\n#[cfg(feature = \"y\")]\nmod glue;\n")
        self.repo.write(CALLER, "pub struct Plan;\nmacro_rules! api {\n    ($p:ident) => {\n        impl $p {\n"
                                "            pub fn entry(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n        }\n"
                                "    };\n}\napi!(Plan);\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::Plan.entry(1); }\n")
        self.assert_passes(self.audit(entry="demo::Plan::entry", chain=f"{CALLER}::Plan::entry -> {KERNEL}::kfn",
                                      features="demo:x"))

    def test_test_call_gated_under_recorded_features(self):
        # sol-6 finding 2: the test is ungated, its only call to the entry is gated on `y`
        self.repo.write("crates/demo/Cargo.toml", self.FEATURES)
        self.repo.write(TEST, "#[test]\nfn calls_entry() {\n    #[cfg(feature = \"y\")]\n"
                              "    assert_eq!(demo::entry(1), 1);\n}\n")
        self.assert_fails(self.audit(features="demo:x"), "does not call the entry demo::entry", "(features demo:x)")
        self.assert_passes(self.audit(features="demo:y"))
        # the same through a helper of the test file
        self.repo.write(TEST, "#[test]\nfn calls_entry() { helper(); }\n"
                              "fn helper() {\n    #[cfg(feature = \"y\")]\n    demo::entry(1);\n}\n")
        self.assert_fails(self.audit(features="demo:x"), "does not call the entry demo::entry")
        self.assert_passes(self.audit(features="demo:y"))

    def test_inline_module_entry(self):
        self.repo.write(CALLER, "pub mod public {\n    pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::caller::public::entry(1); }\n")
        entry = dict(entry="demo::caller::public::entry")
        self.assert_passes(self.audit(**entry, chain=f"{CALLER}::public::entry -> {KERNEL}::kfn"))
        self.assert_fails(self.audit(**entry, chain=f"{CALLER}::entry -> {KERNEL}::kfn"),
                          "does not start at the entry item crates/demo/src/caller.rs::public::entry")

    def test_macro_generated_methods(self):
        self.repo.write(CALLER, "pub struct Plan;\npub struct Other;\npub enum Mode { A }\n"
                                "macro_rules! shared {\n    () => {\n        pub fn entry(&self, x: u32) -> u32 "
                                "{ crate::demo_kernel::kfn(x) }\n    };\n}\n"
                                "macro_rules! plan_api {\n    ($plan:ident, $mode:expr) => {\n"
                                "        impl $plan {\n            pub fn run(&self, x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n"
                                "            shared!();\n        }\n    };\n}\n"
                                "plan_api!(Plan, Mode::A);\n")
        self.repo.write(TEST, "#[test]\nfn calls_entry() { demo::Plan.entry(1); demo::Plan.run(1); }\n")
        for method in ("run", "entry"):
            self.assert_passes(self.audit(entry=f"demo::Plan::{method}", chain=f"{CALLER}::Plan::{method} -> {KERNEL}::kfn"))
        self.assert_fails(self.audit(entry="demo::Other::run", chain=f"{CALLER}::Other::run -> {KERNEL}::kfn"),
                          "entry demo::Other::run is not defined")
        self.assert_fails(self.audit(entry="demo::Mode::run", chain=f"{CALLER}::Mode::run -> {KERNEL}::kfn"),
                          "entry demo::Mode::run is not defined")
        self.assert_fails(self.audit(entry="demo::entry", chain=f"{CALLER}::entry -> {KERNEL}::kfn"),
                          "entry demo::entry is not defined")
        self.repo.write(GLUE, "pub fn flags() -> u32 { 1 }\ncrate::caller::plan_api!(Plan, Mode::A);\n")
        self.repo.write(CALLER, self.repo.root.joinpath(CALLER).read_text().replace("plan_api!(Plan, Mode::A);\n",
                                                                                    "pub(crate) use plan_api;\n"))
        self.assert_passes(self.audit(entry="demo::Plan::run", chain=f"{CALLER}::Plan::run -> {KERNEL}::kfn"))
        self.repo.write(GLUE, "pub fn flags() -> u32 { 1 }\n")
        self.assert_fails(self.audit(entry="demo::Plan::run", chain=f"{CALLER}::Plan::run -> {KERNEL}::kfn"),
                          "entry demo::Plan::run is not defined")

    def test_local_module_named_like_dependency(self):
        self.repo.write("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n\n[dependencies]\nmpi = \"0.8\"\n")
        endpoint = "mpi::ffi::MPI_MODE_EXCL"
        for src in ("mod ffi { pub const MPI_MODE_EXCL: i32 = 1; }\npub fn entry() -> i32 { ffi::MPI_MODE_EXCL }\n",
                    "mod mpi { pub mod ffi { pub const MPI_MODE_EXCL: i32 = 1; } }\n"
                    "pub fn entry() -> i32 { crate::mpi::ffi::MPI_MODE_EXCL }\n",
                    "use crate::ffi;\npub fn entry() -> i32 { ffi::MPI_MODE_EXCL }\n",
                    "use mpi::ffi;\npub fn entry() -> i32 { other::ffi::MPI_MODE_EXCL }\n"):
            self.repo.write(CALLER, src)
            self.assert_fails(self.trusted(f"{CALLER}::entry -> {endpoint}"), "does not reference " + endpoint)
        for src in ("use mpi::ffi;\npub fn entry() -> i32 { ffi::MPI_MODE_EXCL }\n",
                    "use mpi::{ffi::{self as raw}, Threading};\npub fn entry() -> i32 { raw::MPI_MODE_EXCL }\n",
                    "pub fn entry() -> i32 { ::mpi::ffi::MPI_MODE_EXCL }\n",
                    "pub fn entry() -> i32 {\n    use mpi::ffi::*;\n    MPI_MODE_EXCL\n}\n"):
            self.repo.write(CALLER, src)
            self.assert_passes(self.trusted(f"{CALLER}::entry -> {endpoint}"))

    def test_cfg_attr_caller_is_not_production(self):
        self.repo.write(CALLER, "#[cfg_attr(not(test), cfg(any()))]\n"
                                "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined")
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { mid(x) }\n#[cfg_attr(feature = \"x\", cfg(any()))]\n"
                                "fn mid(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_fails(self.audit(chain=f"{CALLER}::entry -> {CALLER}::mid -> {KERNEL}::kfn"),
                          "chain hop crates/demo/src/caller.rs::mid is not defined outside test code")
        self.repo.write(CALLER, "#[cfg_attr(test, derive(Debug))]\npub struct S;\n"
                                "#[cfg_attr(not(test), inline)]\npub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")
        self.assert_passes(self.audit())

    def test_missing_ledger(self):
        self.assert_fails(self.repo.run("impl_coverage_rust.py"), "missing spec/impl_coverage.tsv")
        self.assert_passes(self.repo.run("impl_coverage_rust.py", IMPL_COVERAGE_ALLOW_MISSING="1"))


class RealTreeTest(unittest.TestCase):
    """The seeded entries generated by `impl_transpose_plan_api!` and `impl_view_shared!`."""

    def test_macro_generated_seeded_entries_resolve(self):
        import aeneas_kernels
        import impl_coverage_rust as audit
        kernels = {rel: name for name, rel, *_ in aeneas_kernels.load()}
        cases = {f"{plan}::{m}{t}": "crates/pencil-array/src/transpose.rs"
                 for plan in ("AllToAllvTransposePlan", "PointToPointTransposePlan")
                 for m in ("execute_views", "execute_in_place") for t in ("", "_with_timing")}
        cases |= {f"PencilArrayView::{m}": "crates/pencil-array/src/view.rs" for m in ("get_global", "get_local", "local_grid")}
        cases["PencilArrayViewMut::get_global_mut"] = "crates/pencil-array/src/view.rs"
        for item, path in cases.items():
            self.assertEqual(audit.resolve_entry(f"pencil_array::{item}", kernels), (path, item))
        self.assertIsInstance(audit.resolve_entry("pencil_array::CommunicationMode::execute_views", kernels), str)

    def test_seeded_native_and_scalar_chains(self):
        # #445 section 4.3 examples (carbon-4 findings 1 and 2)
        import impl_coverage_rust as audit
        for chain, kernel_less in [
                (["crates/pencil-io/src/mpi_io.rs::open_file_collective", "crates/pencil-io/src/ffi.rs::file_open",
                  "mpi::ffi::MPI_MODE_EXCL"], True),
                (["crates/pencil-io/src/hdf5_io.rs::open_hdf5_mode", "crates/pencil-io/src/ffi.rs::hdf5::file_open",
                  "hdf5_metno_sys::h5f::H5F_ACC_EXCL"], True),
                (["crates/pencil-array/src/collectives.rs::<i32 as SupportedScalar>::collective_sum",
                  "crates/pencil-array/src/collectives.rs::integer_collective_sum"], False)]:
            errors: list[str] = []
            audit.check_chain(chain, kernel_less, errors, "real")
            self.assertEqual(errors, [])
        self.assertEqual(len(audit.items("crates/pencil-io/src/ffi.rs", "file_open")), 1)

    def test_classify_engine_route_under_recorded_features(self):
        # sol-5: installed_backend has one definition per value of `fftw`
        import impl_coverage_rust as audit
        unified = "crates/pencil-fft/src/distributed/unified.rs"
        chain = [f"{unified}::classify_engine", f"{unified}::installed_backend", "tenferro_fft::Fftw::installed"]
        try:
            for features, expect in [(["system", "fftw"], []), (None, ["matches 2 items"]), (["system"], ["does not reference"])]:
                audit.activate(("pencil-fft", audit.crate_features("pencil-fft", features)) if features else None)
                errors: list[str] = []
                audit.check_chain(chain, True, errors, "real")
                self.assertEqual(len(errors), len(expect), errors)
                for needle, error in zip(expect, errors):
                    self.assertIn(needle, error)
        finally:
            audit.activate(None)

    def test_fftw_integration_target_requires_system(self):
        import impl_coverage_rust as audit
        rel = "crates/pencil-fft/tests/distributed_unified_fftw.rs"
        self.assertIn("distributed_unified_fftw_one_mpi_binary", (audit.ROOT / rel).read_text())
        feats = lambda *names: audit.crate_features("pencil-fft", list(names))  # noqa: E731
        self.assertIn("distributed_unified_fftw requires system", audit.target_error(rel, "pencil-fft", feats("distributed", "fftw")))
        self.assertIsNone(audit.target_error(rel, "pencil-fft", feats("system", "fftw")))
        self.assertEqual(audit.items("crates/pencil-array/src/collectives.rs", "collective_sum"), [])


class CountTest(unittest.TestCase):
    def test_block_comments_and_docstrings(self):
        self.assertEqual(count("/- outer /- def nested := 1 -/ def hidden := 2 -/\n"
                               "/-- doc\ndef inDoc := 3\n-/\ndef real := 4\n-- def lineComment := 5\n"), 1)

    def test_string_with_comment_opener(self):
        self.assertEqual(count('def s : String := "/-"\ndef t := 1\n'), 2)

    def test_name_on_next_line(self):
        self.assertEqual(count("def\n  splitHeader := 2\n"), 1)

    def test_where_on_own_line(self):
        self.assertEqual(count("def f : Nat := g + h\nwhere\n  g : Nat := 3\n  h : Nat :=\n    4\n"), 3)

    def test_where_ending_header_and_body_line(self):
        self.assertEqual(count("def withHelper := helper where\n  helper : Nat := 3\n"), 2)
        self.assertEqual(count("def f : Nat :=\n  g + 1 where\n  g : Nat := 3\n"), 2)

    def test_where_local_on_same_line(self):
        self.assertEqual(count("def outer : Nat := helper where helper := 7\n"), 2)
        self.assertEqual(count("abbrev a := b where b := 1\n"), 2)
        self.assertEqual(count("def f :=\n  g + h where g := 1\n" + " " * 14 + "h := 2\ndef z := 1\n"), 4)
        self.assertEqual(count("def p : P where x := 1\n"), 1)

    def test_where_locals_with_alternatives(self):
        self.assertEqual(count("def f (n : Nat) : Nat := go n\nwhere\n  go : Nat → Nat\n  | 0 => 1\n"
                               "  | n + 1 => go n\n  termination_by n => n\n"), 2)

    def test_structure_instance_where_is_not_local(self):
        self.assertEqual(count("def p : P where\n  x := 1\n  y := 2\nstructure P where\n  x : Nat\n"), 2)

    def test_indented_mutual_headers(self):
        self.assertEqual(count("mutual\n  def a : Nat → Nat\n    | 0 => 0\n    | n + 1 => b n\n"
                               "  def b : Nat → Nat\n    | _ => 0\nend\n"), 2)

    def test_not_counted(self):
        self.assertEqual(count("theorem t : True := x where\n  x : True := trivial\nlemma l : True := trivial\n"
                               "instance : Inhabited Nat where\n  default := 0\nexample : 1 = 1 := rfl\n"
                               "private def hidden := 1\n"), 0)

    def test_private_headers(self):
        src = ("private def match_123 : Nat := 7\n@[simp] private abbrev a := 1\nprivate theorem t : True := trivial\n"
               "/- private def hidden := 1 -/\n-- private def comment := 1\ndef s := \"private def str := 1\"\n"
               "  private structure S where\n    x : Nat\nprivate instance : Inhabited Nat := ⟨0⟩\n")
        self.assertEqual([i for i, _ in privates(src)], [1, 2, 7])
        self.assertEqual(count(src), 1)

    def test_private_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Algorithm"
            root.mkdir()
            (root / "A.lean").write_text("def ok := 1\n")
            run = lambda: subprocess.run(["python3", "-B", str(HERE / "impl_coverage_count.py"), "--private", str(root)],
                                         capture_output=True, text=True)  # noqa: E731
            self.assertEqual(run().returncode, 0)
            (root / "B.lean").write_text("namespace X\nprivate def match_123 : Nat := 7\nend X\n")
            proc = run()
            self.assertEqual(proc.returncode, 1)
            self.assertIn("private definitions in Algorithm", proc.stderr)
            self.assertIn("B.lean:2: private def match_123", proc.stderr)

    def test_counted_kinds(self):
        self.assertEqual(count("@[simp] noncomputable def a := 1\nprotected abbrev b := 2\nstructure S where\n"
                               "  x : Nat\ninductive I where\n  | c\nclass C (α : Type) where\n  op : α\n"
                               "opaque o : Nat\n"), 6)


class KernelsTest(Fixture):
    LEAN = "spec/PencilSpec/Impl/DemoKernel.lean"
    HASH = "spec/PencilSpec/Impl/DemoKernel.sha256"

    def setUp(self):
        super().setUp()
        self.repo.install_scripts()
        self.repo.write("spec/aeneas_kernels.tsv", f"demo_kernel\t{KERNEL}\n")
        self.repo.write(KERNEL, "pub fn kfn() {}\n")
        self.repo.write(self.LEAN, "-- THIS FILE WAS AUTOMATICALLY GENERATED BY AENEAS\n")
        self.pin()

    def pin(self) -> None:
        self.repo.write(self.HASH, "".join(
            f"{hashlib.sha256((self.repo.root / rel).read_bytes()).hexdigest()}  {rel}\n" for rel in (KERNEL, self.LEAN)))

    def check(self) -> subprocess.CompletedProcess:
        return self.repo.run("aeneas_kernels.py", "check")

    def test_consistent(self):
        self.assert_passes(self.check())

    def test_drift(self):
        for rel in (KERNEL, self.LEAN, self.HASH):
            with self.subTest(rel):
                before = (self.repo.root / rel).read_text()
                self.repo.write(rel, before + "-- drift\n")
                self.assert_fails(self.check(), "does not match its Rust and Lean files")
                (self.repo.root / rel).unlink()
                self.assert_fails(self.check(), f"missing {rel}")
                self.repo.write(rel, before)

    def test_extract(self):
        """Stub tools stand in for the pinned Charon and Aeneas."""
        tools = self.repo.root / "tools"
        self.repo.write("tools/charon", '#!/bin/sh\n[ -z "$EDIT" ] || echo "// edit" >> "$EDIT"\n')
        self.repo.write("tools/aeneas", '#!/bin/sh\nfor llbc; do :; done\n{ echo "-- THIS FILE WAS AUTOMATICALLY '
                                        'GENERATED BY AENEAS"; echo "-- ${llbc%.llbc}.rs"; } > "${llbc%/*}/DemoKernel.lean"\n')
        for name in ("charon", "aeneas"):
            (tools / name).chmod(0o755)
        by_dir = {"AENEAS_DIR": str(tools)}

        def extract(*args: str, **env: str) -> subprocess.CompletedProcess:
            return self.repo.run("aeneas_kernels.py", "extract", *args, **env)

        self.assert_fails(extract("--check", **by_dir), "differs from a fresh extraction")
        self.assert_passes(extract("--aeneas-dir", str(tools)))
        self.assertIn(f"-- {KERNEL}\n", (self.repo.root / self.LEAN).read_text())
        self.assert_passes(self.check())
        self.assert_passes(extract("--check", CHARON_BIN=str(tools / "charon"), AENEAS_BIN=str(tools / "aeneas")))
        self.assert_fails(extract("--check", "--aeneas-dir", "missing", PATH=f"{tools}:{os.environ['PATH']}"), "missing/charon")
        self.assert_fails(extract("--target", "other", **by_dir), "other is not registered")
        before = (self.repo.root / self.LEAN).read_text() + "-- newer\n"
        self.repo.write(self.LEAN, before)
        self.assert_fails(extract(EDIT=str(self.repo.root / KERNEL), **by_dir), "changed during extraction")
        self.assertEqual((self.repo.root / self.LEAN).read_text(), before)

    def test_missing_banner(self):
        self.repo.write(self.LEAN, "def x := 0\n")
        self.pin()
        self.assert_fails(self.check(), "lacks the Aeneas banner")

    def test_unregistered_files(self):
        for source in (self.LEAN, self.HASH):
            orphan = source.replace("DemoKernel", "sub/Orphan")
            self.repo.write(orphan, (self.repo.root / source).read_text())
            self.assert_fails(self.check(), f"unregistered Aeneas file {orphan}")
            (self.repo.root / orphan).unlink()

    def test_bad_registry(self):
        good = f"demo_kernel\t{KERNEL}\n"
        for text, message in {
            "": "line 1 is not",
            good.replace("\n", "\r\n"): "line 1 is not",
            good + "\n": "line 2 is not",
            good.replace("demo_", "Demo_", 1): "line 1 is not",
            "demo_kernel\tcrates/demo/src/demo.rs\n": "line 1 is not",
            "demo_kernel\tcrates/../src/demo_kernel.rs\n": "line 1 is not",
            good + f"other_kernel\t{KERNEL}\n": "line 2 repeats",
            good + "demo__kernel\tcrates/demo/src/other_kernel.rs\n": "line 2 repeats",
        }.items():
            with self.subTest(text):
                (self.repo.root / "spec/aeneas_kernels.tsv").write_bytes(text.encode())
                self.assert_fails(self.check(), message)


if __name__ == "__main__":
    unittest.main()
