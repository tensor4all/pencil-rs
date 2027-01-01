#!/usr/bin/env python3
"""Lean-free fixture tests for impl_coverage.py and aeneas_kernels.py.

Run: python3 -B spec/scripts/test_scripts.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["impl_coverage.py", "aeneas_kernels.py"]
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
        return self.repo.run("impl_coverage.py", "ratchet", *args, **env)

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
        r.write("crates/pencil-io/src/macro.rs",
                "#[rustfmt::skip]\nmacro_rules! api { ($p:ident, $n:expr) => { impl $p { pub fn entry(&self) {} } } }\n")
        r.git("update-ref", "refs/remotes/origin/dev", r.commit("one-line macro"))
        r.write("crates/pencil-io/src/inst.rs", "pub struct Plan;\ncrate::macro::api!(Plan, 3);\n")
        self.assertIn("\nM\t", self.ratchet("--touched").stdout)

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
CALLER = "crates/demo/src/caller.rs"
TEST = "crates/demo/tests/t.rs"


class CitationsTest(Fixture):
    """Each mutation of one consistent refined row or of the sources it cites must be reported."""

    def setUp(self):
        super().setUp()
        self.repo.install_scripts()
        self.repo.write("Cargo.toml", "[workspace]\n")
        self.repo.write("crates/demo/src/lib.rs", "mod caller;\nmod demo_kernel;\n")
        self.repo.write(KERNEL, "pub fn kfn(x: u32) -> u32 { x }\n")
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\npub fn other() {}\n")
        self.repo.write(TEST, "#[test]\npub(crate) fn calls_entry() { demo::entry(1); }\nfn helper() {}\n")
        self.repo.write("notes.txt", "#[test]\nfn calls_entry() {}\nkfn\n")
        self.repo.write("elsewhere.rs", "#[test]\nfn calls_entry() {}\n")

    def audit(self, **fields: str) -> subprocess.CompletedProcess:
        self.repo.write("spec/impl_coverage.tsv", ledger(row("Demo", **{
            "status": "refined", "entry": "demo::entry", "kernels": f"PencilSpec.Impl.DemoKernel.kfn={KERNEL}::kfn",
            "chain": f"{CALLER}::entry -> {KERNEL}::kfn", "test": f"{TEST}::calls_entry"} | fields)))
        return self.repo.run("impl_coverage.py", "citations")

    def test_consistent_rows_pass(self):
        self.assert_passes(self.audit())
        self.assert_passes(self.audit(status="glue:flag-selection", kernels="", glue_item=f"{KERNEL}::kfn=Lean.kfn"))
        self.assert_passes(self.audit(status="pending", entry="demo::gone"))

    def test_stale_citations(self):
        for message, fields in {
            "entry demo::gone is not defined": {"entry": "demo::gone"},
            f"chain hop {CALLER}::gone is not defined": {"chain": f"{CALLER}::gone -> {KERNEL}::kfn"},
            f"does not use {CALLER}::other": {"chain": f"{KERNEL}::kfn -> {CALLER}::other"},
            f"chain hop {TEST}::helper is not defined in a production file": {"chain": f"{TEST}::helper"},
            "do not end at exactly the listed kernels": {"chain": f"{KERNEL}::kfn -> {CALLER}::entry"},
            "needs chains": {"chain": f"{KERNEL}::kfn"},
            "needs chains entry": {"status": "trusted:program-order", "chain": ""},
            "chain hop notes.txt::calls_entry is not defined": {"chain": f"notes.txt::calls_entry -> {KERNEL}::kfn"},
            "chain hop mpi::send is not defined": {"chain": f"{CALLER}::entry -> mpi::send"},
            "'crates/../elsewhere.rs::calls_entry' is not": {"test": "crates/../elsewhere.rs::calls_entry"},
            "'notes.txt::calls_entry' is not a #[test] function": {"test": "notes.txt::calls_entry"},
            "glue_item x.rs::f=L is not defined": {"status": "glue:codec", "glue_item": "x.rs::f=L"},
            "::helper' is not a #[test] function": {"test": f"{TEST}::helper"},
            "::gone' is not a #[test] function": {"test": f"{TEST}::gone"},
        }.items():
            with self.subTest(message):
                self.assert_fails(self.audit(**fields), message)

    def test_commented_out_definition(self):
        self.repo.write(CALLER, "// pub fn entry() { kfn() }\n/* fn entry() {} */\n")
        self.assert_fails(self.audit(), "entry demo::entry is not defined")

    def test_comments_and_strings(self):
        test = '#[test]\n#[should_panic(expected = "https://example.org")]\nfn calls_entry() { entry(1); }\n'
        self.repo.write(TEST, test)
        self.assert_passes(self.audit())
        self.repo.write(TEST, f"/* off /* inner */\n{test}*/\n")
        self.assert_fails(self.audit(), "is not a #[test] function")

    def test_silenced_dead_code(self):
        for rel, text in {
            KERNEL: "#[cfg_attr(unix, allow(dead_code))]\npub fn kfn(x: u32) -> u32 { x }\n",
            CALLER: "#[allow(\n    unused\n)]\npub fn entry() { kfn() }\n",
            "crates/demo/src/glue.rs": "#[cfg_attr(unix, allow(warnings))]\nfn f() {}\n",
            "crates/demo/src/extra.rs": '#[cfg_attr(not(feature = "parallel-hdf5"), allow(dead_code))]\nfn f() {}\n',
            "crates/demo/src/lib.rs": "#![allow(unused_imports)]\n",
            "crates/demo/Cargo.toml": "[lints.rust]\ndead_code = \"allow\"\n",
        }.items():
            with self.subTest(rel):
                path = self.repo.root / rel
                before = path.read_text() if path.exists() else ""
                self.repo.write(rel, text)
                self.assert_fails(self.audit(), rel)
                self.repo.write(rel, before)

    def test_lint_settings_that_still_report(self):
        self.repo.write(CALLER, "pub fn entry() { kfn() }\n#[allow(clippy::unused_async)]\nfn f() {}\n")
        self.repo.write("crates/demo/Cargo.toml", '[lints.rust]\ndead_code = "deny"\n')
        self.assert_passes(self.audit())

    def test_public_kernel(self):
        for text in ("pub mod demo_kernel;", "pub use demo_kernel::kfn;", "pub use crate::{demo_kernel as k};"):
            with self.subTest(text):
                self.repo.write("crates/demo/src/lib.rs", text + "\n")
                self.assert_fails(self.audit(), "lib.rs: pub")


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
