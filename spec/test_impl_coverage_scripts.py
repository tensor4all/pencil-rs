#!/usr/bin/env python3
"""Fixture tests for spec/ledger_ratchet.py and spec/impl_coverage_rust.py (#445 section 4).

Run: python3 -B spec/test_impl_coverage_scripts.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = Path(__file__).resolve().parent
SCRIPTS = ["ledger_ratchet.py", "impl_coverage_rust.py", "aeneas_registry.py"]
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
            self.write(f"spec/{name}", (SPEC / name).read_text())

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
        return subprocess.run(["python3", "-B", f"spec/{script}", *args], cwd=self.root,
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
        for path in (self.repo.root / "spec").glob("impl_coverage*.tsv"):
            path.unlink()
        with_script = self.repo.commit("script only")
        self.repo.ledger_files(rows=[row("A")])
        self.assert_fails(self.ratchet("--base", with_script), "has spec/ledger_ratchet.py but no")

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
        self.based(rows=[row("A"), row("B")])
        self.repo.ledger_files(rows=[row("A")])
        self.assert_fails(self.ratchet(GITHUB_BASE_REF="dev", GITHUB_EVENT_BEFORE=ZERO), "removed: B")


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


KERNEL = "crates/demo/src/demo_kernel.rs"
KERNEL_SRC = "pub fn kfn(x: u32) -> u32 { x }\npub fn other(x: u32) -> u32 { x }\npub const LIMIT: u32 = 3;\n"
CALLER = "crates/demo/src/caller.rs"


class RustAuditTest(Fixture):
    def setUp(self):
        super().setUp()
        r = self.repo
        r.install_scripts()
        r.write("spec/aeneas_kernels.tsv", f"demo_kernel\t{KERNEL}\n")
        r.write("crates/demo/src/lib.rs", "mod caller;\nmod demo_kernel;\n")
        r.write(KERNEL, KERNEL_SRC)
        r.write("crates/demo/tests/t.rs", "#[test]\nfn calls_entry() {}\n")
        r.write(CALLER, "pub fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n")

    def audit(self, lean: str = "kfn", rust: str = "kfn") -> subprocess.CompletedProcess:
        self.repo.write("spec/impl_coverage.tsv", ledger(row(
            "Demo", status="refined", entry="demo::entry", final="PencilSpec.Impl.Thm",
            kernels=f"PencilSpec.Impl.DemoKernel.{lean}={KERNEL}::{rust}",
            chain=f"{CALLER}::entry -> {KERNEL}::{rust}", test="crates/demo/tests/t.rs::calls_entry")))
        return self.repo.run("impl_coverage_rust.py")

    def test_valid_row_passes(self):
        self.assert_passes(self.audit())

    def test_caller_only_in_cfg_test_fails(self):
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x }\n#[cfg(test)]\nmod tests {\n"
                                "    fn entry(x: u32) -> u32 { crate::demo_kernel::kfn(x) }\n}\n")
        self.assert_fails(self.audit(), "does not reference")

    def test_caller_in_macro_rules_passes(self):
        self.repo.write(CALLER, "macro_rules! make {\n    () => {\n        pub fn entry(x: u32) -> u32 "
                                "{ crate::demo_kernel::kfn(x) }\n    };\n}\nmake!();\n")
        self.assert_passes(self.audit())

    def test_dead_code_allow_on_kernel_module_fails(self):
        self.repo.write("crates/demo/src/lib.rs", "mod caller;\n#[cfg_attr(not(test), allow(dead_code))]\nmod demo_kernel;\n")
        self.assert_fails(self.audit(), "dead_code/unused allowed on mod demo_kernel")

    def test_swapped_kernel_pair_fails(self):
        self.assert_fails(self.audit(lean="other"), "is not the Aeneas name PencilSpec.Impl.DemoKernel.kfn")

    def test_pub_const_reference_passes(self):
        self.repo.write(CALLER, "pub fn entry(x: u32) -> u32 { x.min(crate::demo_kernel::LIMIT) }\n")
        self.assert_passes(self.audit(lean="LIMIT", rust="LIMIT"))

    def test_missing_ledger(self):
        self.assert_fails(self.repo.run("impl_coverage_rust.py"), "missing spec/impl_coverage.tsv")
        self.assert_passes(self.repo.run("impl_coverage_rust.py", IMPL_COVERAGE_ALLOW_MISSING="1"))


if __name__ == "__main__":
    unittest.main()
