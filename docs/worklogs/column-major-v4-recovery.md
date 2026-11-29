# Column-major v4 recovery: supported contract, persisted formats, and verification status

## Scope and status

Epoch note: The `Verification status` and `Not verified or incomplete` sections
below preserve their contemporaneous status, including failures, `NOT CLEAN`,
`UNKNOWN`, zero-match, and stopped-MPI records. They are not erased or
retroactively converted to success. Later bounded acceptances and current scope
are recorded in [Later independently accepted verification](#later-independently-accepted-verification);
no acceptance extends beyond its stated scope.

This record covers a Markdown-only synchronization of the recovery branch. It
does not change Rust source, tests, CI, tooling, manifests, locks, or runtime
configuration, and it is **not a completion record**. This later edit is prose
only and reruns no check; no active executors remain, so it does not race a
source-before comparison. The implementation is present in the working tree but
remains uncommitted; no Git staging, commit, push, or release was performed.

## Supported storage order

The array contract is logical `[spatial..., extra...]` with a compact physical
buffer in `[permuted spatial..., extra...]` column-major order. The first
physical axis varies fastest, extra axes stay outside spatial permutation and
MPI partitioning, and the default decomposition remains the trailing `M`
spatial axes. `LocalC2cNdPlan` has used column-major axis 0 fastest from the
start. No payload shim, row-major mode, or persisted-data backward-compatibility
promise is added. `pencil-array`, the distributed C2C route, the four
distributed real families, and the mixed-axis plans use this contract; the
format-8 Julia fixtures and `pencil-io`'s single MPI, named MPI, raw, and
single/named HDF5 payloads use this logical order (raw has separate
native/little/big byte-order options). `PNCHUNK4` instead concatenates
rank-ordered physical-order blocks; native HDF5 reverses every logical axis
once in its C-order dataspace representation.

## Persisted formats and wire facts

- The single HDF5 dataset is `/pencil_io_v4/data` and supports all 12 scalar
  representations. Its native C-order dataspace reverses every logical axis
  once, so the payload remains logical column-major while shape attributes stay
  logical. Public chunk extents are logical and reversed once at that boundary.
- The canonical MPI payload is little-endian logical column-major
  `[spatial..., extra...]`. MPI byte-subarray views list the reversed logical
  axes with the element width last. Reads stage and validate the complete
  payload before mutating the destination. The header is variable-length and
  depends on the protocol rank, extra shape, and process grid; the 96-byte
  value is a fixed prefix, not a fixed header.
- Named MPI uses `PIONAM04`/`PIOREC04`, and named HDF5 uses
  `/pencil_io_named_v4`. Rank-contiguous files use `PNCHUNK4`: blocks are
  concatenated in rank order, each in the writer's physical order, unlike the
  canonical logical payloads of the single-dataset and named formats.
- A collection's member count is its final logical extra axis, giving the
  logical `[spatial..., extra..., member]` shape; after the HDF5 dataspace
  reverses the axes, the member axis is first. Catalog `DatasetInfo` returns the
  logical global/extra shapes, name, scalar type, and writer provenance
  (process grid plus permutation); this is not a general transform applied to
  arbitrary attributes.
- The session tree is `/pencil_io_tree_v4`; names are encoded flat links, while
  tree paths are real HDF5 groups and datasets.
- Raw input is explicitly requested and headerless. Its file elements follow
  canonical logical `[spatial..., extra...]` column-major order with the first
  axis fastest, and each complex component is decoded separately. Native,
  little-endian, and big-endian byte orders are options; raw input is not
  generally little-endian.
- Strict v4 MPI readers reject v1-v3 top-level file and container formats. A named
  v4 read can recover earlier committed records from a damaged record tail, but
  append, a strict catalog, and session `open_append` reject that tail with
  `InvalidTail`. There is no on-disk backward-compatibility promise and no
  Julia PencilIO wire compatibility. Legacy Rust API aliases are not removed by
  this migration.

## Implemented source and source-documentation status

The implementation is in the current sources. The stale current-MPI/parallel
path wording in the `pencil-io` module documentation (`src/lib.rs`) was later
corrected from its old `3f…` prefix to SHA-256
`e0cdb31757eff3bf7fd64e4f2a0be1ef8fda8a5705a84e9e32f109a716b22661`. Only the
two `//!` hunks changed; no actual code, ABI, API, `unsafe`, feature-version-4,
or `no_run` example changed. The new contract test in the existing
`io_refactor` family is
`bd41778d6803ebd6488e19ab5d3b718d83ba17d909b2764171639f67f9877083`; a legitimate
writer RED, a fresh implementation's own RED, then the Doc edit GREEN (1 pass,
0 fail, 4 filtered) were independently confirmed against the data. Use of
`b1` browsing/grep remains a method caveat and is not a certification that every
method is intact. This closes those two stale hunks; it does not establish that
all public documentation is synchronized. The `AGENTS.md` API-guide and
worklog wording was synchronized in an earlier pass.

## Verification status

The historical local E040418 record
(`.pi/evidence/io-hdf5-v4/20261126T040418Z-cm-io-hdf5-5nd9Vi/`, an inline
reference only; no new public link) contains the exact DocG4 4-rank acceptance
route and records class `GREEN` with child exit 0. Its raw 19-argv record is
held in that local historical evidence; the route summary here is not a full
raw CLI: `env -u TMPDIR timeout --kill-after=5s 120s mpiexec --oversubscribe
-n 4 /bin/sh -c <recorded-observer> ... --exact
parallel_hdf5_preserves_logical_order_and_rejects_bad_files --nocapture
--test-threads=1`. The run unset `TMPDIR`, used the 120-second timeout with a
5-second kill grace, and invoked the exact test through a 4-rank wrapper. The
recorded environment inherited
`LD_LIBRARY_PATH=/home/nogaki/local/lib64:/home/nogaki/local/lib`; this is an
assumption of that historical run, not a current-runtime promise. HDF5 1.14.6
is build metadata / header version, not the actual loaded library version or a
`getversion` API measurement. No current command, native-header API probe, or
native runtime load was performed for this note; no claim is made that all
snapshot cases or thread behavior were remeasured, and no timing guarantee is
added.

The then-recorded 80-file source snapshot differs from the current tree in more
than the root `README.md` and the `tests/hdf5_session.rs` diagnostic. The later
Doc source, lib, test, format, and comment differences are separate epochs; this
note does not reduce the gap to a two-file difference and does not backfill the
original before snapshot. The old root-README owner inverse does not establish
that all 80 files match now.

Later documentation-only epochs were not rerun for this prose edit. The
contract run ID `io-rustdoc-contract-20261127T052654Z-GikEJY` recorded Cargo
RC0: 1 passed, 0 failed, 4 filtered, canonical 0, and a Source 34-map `8db636…`
whose actual 31-argument-element before/after values agreed; it was
independently CLEAN. This is a pure static Doc contract, not a numerical MPI
runtime measurement. The producer-parent digest was not fully recomputed, and
that scope is retained.
Earlier source hashes such as the 052… record are kept per epoch and are not
replaced with newer values.

The first quality fmt gate RC1 was caused only by a one-line `for` header in
`crates/pencil-io/src/hdf5_io.rs`; the normal-whitespace fix is SHA-256
`7634992c2d14fd27ba34fe60eb3859cc0e8ab32c3bdf50dd48e87b29e1171e50`. Its before
SHA-256 `24cfab26a6f8dcfa43f4fcfcedba152c6539a0ed7f8732195b668afedd57ceb8` is
of the same source file, not a `tests/hdf5_io.rs` hash; the current test hash
`a0aeff…` is distinct and is not expanded here. The old `24cf…` value is a
memory-inverse reproduction of that source, with no Rust token change. This is
the current formatter epoch, not a backfill of the original DocG4 before-source
record. The
`staging_memory.rs` reader comment `physical[y, x, extra]` correction touched
only three test-owner doc lines at SHA-256
`f4897c81909fa8fb348576b01994abaf2e19da6d85970b3c5232f08b06d189db`; the formula
`y + SPATIAL1 * (x + SPATIAL0 * e)`, its values, IEEE behavior, and the
≤9437184 B limit are unchanged and independently CLEAN.

The accepted static 8-gate run ID is `final-static-20261127T054918Z-5`: each
check returned RC0, all Rust Clippy/rustdoc diagnostics were 0, and there were
3 separate Cargo future-compat notices. The 191 inputs (before SHA `e969575…`,
8 after, 4 current pins unchanged) are the code snapshot from before this
worklog update; the present prose-only edit is later and did not recapture
them. The argument comparison was per gate and used actual argument-element
counts, not one shared count across all gates; a NUL→JSON→NUL on-disk
round-trip and the before/after actual arguments were confirmed. Source CMD
function local-ar and an independent 8-case all-prefix literal were also
checked; the original one-array exec was independently CLEAN. The
earlier 052710 same-8-data PASS has a method-2 difference, and the earlier
050456 fmt RC1 remains as recorded rather than being retroactively green.

Command core flags follow as logical Cargo invocations, not a verbatim copy of
the raw environment/argv:

- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`
- `cargo clippy -p pencil-fft --features distributed --all-targets --locked --offline -- -D warnings`
- `cargo clippy -p pencil-fft --all-features --all-targets --locked --offline -- -D warnings`
- `cargo clippy -p pencil-io --all-features --all-targets --locked --offline -- -D warnings`
- `cargo doc --workspace --no-deps --locked --offline`
- `cargo clippy -p pencil-io --no-default-features --features hdf5 --all-targets --locked --offline -- -D warnings`
- `RUSTDOCFLAGS="-D warnings" cargo doc -p pencil-io --no-default-features --features hdf5 --no-deps --locked --offline`

The full argv remains in the local historic run and is not linked from this
public worklog; only the plain run ID is reproduced. The run environment used
installed stable binaries and an existing Cargo home cache,
`--offline`/`--locked`, a dedicated target directory, a worktree-local Cargo
TMP, `MPICC=mpicc`, LLVM 21 clang with the gcc 15 system include, and the usual
HDF5/OpenMPI installation; the serial jobs used the serial-only DIR/LD
inheritance. The recorded measurement conditions were a 3600 tool timeout, an
inner timeout of 420 seconds with a 5-second kill-after grace, and skill 5;
these are a transcription of that run, not a fresh measurement.

The serial latest data PASS has not accepted its method (run ID
`final-serial-20261127T053312Z-5`): no-default-features plus `hdf5` only, with
the tree resolving no `mpi`, `mpi-sys`, `pencil-array`, or build probe. It ran
2 library, 5 static-contract, and 7 serial tests, 14 actual tests in total,
plus 1 existing `no_run` compile-only example; 0 failed (the Cargo total of 15
is not 15 runtime tests). The observed scope covers 12 scalar types, signed
zero, subnormal, infinity, sNaN/qNaN bits, native dimensions `[4, 2, 5, 3, 2]`,
logical flat 173 versus the rejected old row 208. In the read-error cases
actually executed, the destination buffer remained unchanged. Whether
conditional lock/FD and other
early-return branches were actually traversed was not measured; this is not a
guarantee for all error paths. The 45
source/test hashes agree before and after; README is metadata, neither hashed
nor a compile input. No actual argv NUL JSON, local ar, independent `if`, or
after-argument evidence exists. The tool timeout was 3500 against the specified
3600, TMP was inside the target rather than plan E, and the LD outer TMP was
unrecorded: these are method caveats. Cargo points to Rust 1.98.1, and HDF5
1.14.6 is pkg-config/header metadata, not a loaded-API measurement. Not rerun.

The MSRV latest data has 4 compile PASSes and an unaccepted method (run ID
`final-msrv196-20261127T053715412206554Z-5`): installed rustc 1.96.0
`ac68faa20`, full `ac68faa20c58cbccd01ee7208bf3b6e93a7d7f96`, LLVM 22.1.2, and
cargo 1.96.0 `30a34c682`. Workspace all-targets check, FFT all-features check,
IO all-features check, and serial-only IO check each returned RC0 with 0
diagnostics, 0 future notices, and a source 191 before/after `bf5bbeb…`. Only
the before NUL expected text exists; the JSON round-trip after NUL/JSON SHA is
missing. `MPICC=/usr/bin/mpicc` versus the requested literal `mpicc` wrapper is
unconfirmed as the same wrapper, and the full re-check of current toolchain
hash inputs is incomplete. A reviewer mis-read a manifest path and stopped at
ENOENT; that is noted separately. This is compile-only data with no runtime MPI
or native 32-bit guarantee. Not recompiled.

The host FFTW 3.3.10 and Julia oracle native FFTW 3.3.11 are independent
historical observations, not a shared runtime guarantee. The seven
oracle-conforming citations are historical and scoped to the old record.
Relative to that record, only a one-line `cfg` difference exists in a test
outside the real consumer's compile dependency, and the old 116-file broad
source scope has a one-file difference; the real consumer itself is unchanged.
No claim is made that all 116 current hashes match.

This status is evidence for the recorded local target only. It is not a claim
that all MPI, FFTW, reference, formatting, Clippy, documentation, all-feature,
or MSRV gates are green on the current source.

## Not verified or incomplete

- Additional HDF5 matching evidence at that time was 0/45 formal matches. The
  earlier small three-data, nine-pass method is not suitable evidence. This is
  a historical matching status; planned information is not treated as an
  observed result.
- The session N1 nested finalized launcher stopped at 213/PMIx listener startup
  before the expected child marker. The nested launcher failed before the
  child's Drop-probe marker; this result neither verifies nor refutes the
  library Drop contract. The cause is unresolved and MPI execution remains
  paused.
- `4b35546c…` identifies the diagnostic version of
  `crates/pencil-io/tests/hdf5_session.rs`; it is a source SHA-256 prefix, not a
  byte count or observed stdout. That source formats captured child stdout
  bytes as an escaped single-line message on the parent's stderr. The diagnostic
  ELF recorded as `2f179…` was built with `--no-run` only and has not been
  executed under MPI. Line-number drift does not change that source-file
  identity.
- Native cleanup's host PGID source guarantee and the namespace-initialization
  synchronization wait remain unproven. The bubblewrap binary was present at
  investigation time (`0.11.1-1ubuntu0.3`), but its corresponding C source was
  not available locally, so the monitor/init synchronization exit order cannot
  be established. No new probe or current runtime version measurement is
  claimed, and network retrieval was prohibited. All MPI execution is stopped
  and remains stopped.
- No runtime upgrade, sandbox disablement, environment MCA timeout-path
  shortening, or expected-status change was used to make a test pass.
- The runtime's actual bubblewrap 0.11.1 C component and the JS
  sandbox-runtime actual 0.0.79 / declared 0.0.81 are different components;
  only that difference is recorded, with no fix.
- The distributed FFT runtime matrix and the standalone FFT actual matrix were
  not run. Array 43 numerical-data method caveats leave a conforming re-gate
  incomplete. The original DocG4 4-rank parallel HDF5 result remains a
  historical local acceptance; no additional parallel matching acceptance or
  current conforming matrix is claimed beyond the 0/45 formal status recorded
  at that time.
- The eight static gates above have data PASS with their method caveats; that is
  not a whole-repository green claim. Runtime matrices containing `MPI_Init`
  remain incomplete: workspace `--lib` and `--doc`, distributed FFT, Array 43
  standalone, native 32-bit/RSS, depot-wide communication, and real-thread
  measurements. Earlier code-check results are not presented as green on the
  latest source.
- The root README participates in the 80-file diagnostic snapshot metadata. A
  future diagnostic MPI baseline must recapture the new hash. The earlier
  DocG-before hash and the diagnostic Build 80 were not updated or backfilled
  with these documentation changes.

## Method note

The recorded evidence separates technical data from procedure: data produced by
a nonconforming procedure is retained as data, not accepted as proof of the
intended contract. Earlier tool events included `head`/`sed` in addition to the
author-declared `grep`/`wc`; this correction pass used only read-only file
inspection and edit tools, without `cat`/`sed`/`head`/`grep` Bash browsing.
This note deliberately omits the full incident logs from the public Markdown and
records only the status and the source-level limitations. A subagent collector
retained six-line content and message content for source/test/docs, with focused
material at 59G. An active deployment `8e` initially ignored `Unknown` and
reran, so that method is **NOT CLEAN**. The Node full run was 418/423, with 5
failures covering a model fixture, dependency, and timeout; these remain
caveats. After the user reload, the new status matched the original
`content`/`messageContent` of 18269 B saved to the parent; this confirms only
that the observation's role and command/status body were retained within that
scope. It does not guarantee all tools, all sessions, raw FD data, the Julia
flag, or restoration of the original `bcd` text. The new field-capture
observation is independently established from existing data, and the `8e`
method remains historically NOT CLEAN. The original `bcd` status UNKNOWN is not
restored, and a method violation is not waived by a later pass. No new Node
controller, Git commit/push, or release was made; the main work logger repair
bias is recorded only as a verification caveat. The 700-line incident log is
not transcribed here.

## Later independently accepted verification

This section records later, bounded acceptances; it supplements rather than
rewrites the historical statuses above. Evidence is identified by its plain run
ID, not by reproducing external logs or claiming a whole-repository green state.

### Array, HDF5, serial, MSRV, and static checks

- Array: `43/43` integration configurations and `77/77` unit-test names were
  accepted. These are not the Cartesian product of every test and every rank.
- HDF5 matching: `45/45` matching configurations and `4/4` static checks were
  accepted. This later receipt does not erase the earlier epoch's `0/45` status
  or its method caveats.
- Serial canonical: `final-serial-canonical-20261127T075833Z-5` accepted 14
  runtime tests plus one existing `no_run` compile-only example, with no MPI
  dependency. This is a different receipt from the earlier serial method that
  was not accepted.
- MSRV: `final-msrv196-exclusive-20261127T082210Z-5` accepted four checks on
  installed Rust 1.96.0; these are compile-only checks. This is separate from
  the earlier MSRV method that was not accepted.
- Eight static gates were independently CLEAN as
  `final-static-20261127T054918Z-5`. This does not imply runtime matrix
  acceptance.

### Oracle and FFT artifacts

- Oracle7 formal acceptance remains in force: FFTW t1/t2 with both orderings,
  plus MSRV 1.96 FFTW t2 native-first; RustFFT t1 with both orderings; N=1/4/6,
  101 fixtures, 696 configurations, and 30 corruption checks. The format-8
  producer and full corpus, previously incomplete, were later formally
  accepted. RustFFT2 receipts cover `default` and `distributed`, one thread, and
  each ordering, with the stated consumer/checker/generator hash links only;
  they do not prove all current source is identical or a new ART44 PASS. No
  rerun was performed. Host FFTW 3.3.10 and Julia native FFTW 3.3.11 are distinct
  observations. Earlier default-local/backend acceptance remains limited to its
  original feature scope.
- The distributed-only artifact uses exactly `features=["distributed"]` (not a
  `default` label). Its 75/75 unit-test names were CLEAN: 65 ordinary plus 10
  ignored tests at specified ranks (22 launches, 78 rank cases). The ordinary MPI integration
  set had 16 tests, 47 launches and 175 rank cases; 25 MPI-free tests and 3
  ignored synthetic launches (11 rank cases) were also independently CLEAN.
  This is 42 names actually exercised for that configuration (41 ordinary plus
  one synthetic); direction/matrix2 retain Oracle7's older scope and are not a
  claim that a new BIN44 ran everything.
- The all-features artifact uses `default,distributed,fftw`. It accepted 85/85
  unit-test names (68 ordinary plus 17 ignored at supported ranks, not every
  test/rank combination). Native distributed matrix/wisdom/real-standalone
  3QName cases at N=1/4/6, five native-local cases, and core/collections-full/
  timing/CM4/pure25/synthetic checks were independently CLEAN. Registration
  metadata for 21 targets is not runtime execution; the earlier aggregate
  registration gate remains unaccepted and is not a numeric prerequisite.
- FFT collections fail-stop used the unchanged script with the all-features
  unit binary. At each N=1/4/6, the MPI job's exit status was 86 and the
  prescribed three markers were present; the script driver returned RC0 and
  was CLEAN. The script's timeout was 60s with a 5s kill-after. This is a
  separate accepted scope; normal B1 is the target, not a different ignored
  C2C test.

### Test-only correction and documentation

- Issue #107 changed only
  `crates/pencil-fft/tests/distributed_refactor_contracts.rs`: an excessive
  direct-endpoint-call requirement was replaced by a linked inspection of the
  four wrappers through read/write visitor, shared offset visitor, predicate,
  and callback, retaining the single definition and even-length Nyquist
  condition. RED exit 101 then GREEN, all seven tests, fmt, target all-features
  Clippy with `-D warnings`, and Sol CLEAN were recorded. Production
  `r2c.rs`/`mixed.rs`, numeric expectations, and tolerances were unchanged. New
  test SHA-256 is
  `332874bdad781c0bece74eb386aa7596953594894d1a7a27d9643aa4beb762f1`.
  Older Source191/de9 and ART structure ELFa096/ccbc pins remain pre-fix epoch
  pins and were not backfilled; the old pin was not reused. Record 9316
  separately recompiled ccbc with `--no-default-features --features
  distributed` and all seven tests passed.
- `cargo test --workspace --doc --locked --offline -- --show-output --test-threads=1`
  (`9182`, RC0) accepted 25 examples: 7 normal-run, 17 `compile_fail`, and one
  I/O `no_run` compile-only example. The all-features FFT rustdoc command
  `cargo test -p pencil-fft --all-features --doc --locked --offline -- --show-output --test-threads=1`
  (`9198`, RC0) accepted 14: 9 run slots and 5 `compile_fail`. Some run slots
  contain examples that do not call the API (`array` lib 196, FFTW README 17/91,
  distributed R2C 253), so they are not API-execution evidence. The I/O
  `no_run` example is outside the default HDF5 cfg and proves no actual write.
  Both runs were independently CLEAN.

### Default MPI-IO and I/O unit scope

- Default MPI-IO build `cargo test -p pencil-io --lib --test mpi_io --no-run --locked --offline`
  (`9361`) built unit binary `44d5f34c684e6c9d` and `mpi_io` binary
  `f35fce17e93c98c4`. Exact test
  `mpi_io_preserves_logical_order_and_rejects_bad_files` at fresh MPI N=1/2/4/6
  (`9371`) was CLEAN: 4 launches, 13 rank cases. It covered i32 independent
  little-endian/canonical column-major payload and v4 header, scalar
  coordinates, grid/decomposition/permutation/empty cases, and bad-file errors
  preserving destination and existing-file non-overwrite. N=1 also ran the MPI-IO test; only the Issue38 multiple-rank negative case
  was excluded. N=2/4/6 each had six PASS markers. Read recovery checked values;
  write coverage checked successful normal writes.
- Default I/O unit acceptance at the initial per-crate follow-up stage:
  `9431` ran 13 ordinary tests without a launcher and skipped B1 once. B1 was
  run separately in a fresh MPI N=1 process (`9397`); together these were
  ordinary 14. Ignored payload-limit and session/named error cases at N=1/4/6
  also passed in `9397`; all were independently CLEAN. At that stage the
  separate `named_mpi::session::tests::native_cleanup_failstop_children` test
  had not run, so that stage was not 17/17. The 32-bit word-boundary case was
  simulated, not run on a 32-bit target. The monolithic
  `cargo test --workspace --lib` had not yet been rerun; the later combined
  workspace-lib and cleanup-parent receipts are recorded in
  [Subsequent combined-candidate gates](#subsequent-combined-candidate-gates).

Standard MPI matrices used existing binaries directly with `env -u TMPDIR`,
`/usr/bin/timeout --kill-after=5s 120s`, and
`/usr/bin/mpiexec --oversubscribe -n N`, one exact test, `--nocapture`, and
`--test-threads=1`; the first nonzero result stops the actor. This description
applies to those standard matrices only: FFT partial coverage used N=4/6,
other specified matrices N=1/4/6, and MPI-IO N=1/2/4/6. The unchanged
fail-stop script instead used a 60s timeout with 5s kill-after. Pure/local
ordinary unit groups ran without a launcher and were not exact-filtered, except
for the noted B1 skip. Record 9316's structural rebuild and test execution, and
the documentation tests, ran through Cargo. An unset environment in a normal
child does not establish whether an internal child ran. Unit display truncation
at 50 KB (`9225`) was resolved by independently confirming the complete saved
log through EOF; no rerun was made.

### Remaining scope limits

CM mixed was construction-only; real-default independent C2R was placement-only;
geometry and partial-route timing count stage transitions. None is a numerical
oracle or a speedup claim. Synthetic FFT evidence is an actual f64 consumer on
all-zero `[4,12]` input, not a new independent nonzero oracle. Native distributed
matrix f32 numerical evidence is C2C forward only; other matrix numerics are
f64. Actual thread use, native allocation/RSS, native 32-bit execution,
FD/fsync/NFS/ABI behavior, and global recovery from all errors remain
unverified. Rust global-allocator counts and requested-live-bytes are not native
allocation or RSS measurements. The HDF5 staging limit remains 9437184 bytes.

## Subsequent combined-candidate gates

These later independent CLEAN receipts cover only their stated scopes; they do
not declare all CI green. The final local integration review and its limits are
recorded at the end of this section.

- **Workspace default library (`9511`)**: `cargo test --workspace --lib --locked --offline -- --test-threads=1`
  returned RC0: array 76 passed/1 ignored, FFT 53/0, FFTW 6/12, I/O 14/3;
  total 149 passed, 0 failed, 16 ignored, 0 filtered. This is one completed
  combined workspace run; ignored tests are not counted as executed. Its Cargo
  binaries (`44b03`/`f817`/`3321`/`76d4`) are distinct from the earlier
  per-crate ART binaries and are not mixed with those receipts. CLEAN for
  `workspace-lib/default149`.
- **Combined all-features build and strict docs (`9576`)**:
  `cargo test --workspace --all-features --all-targets --no-run --locked --offline`
  succeeded and produced 59 executables in 10m02; this is compile-only, with
  zero runtime tests. Then
  `RUSTDOCFLAGS='-D warnings' cargo doc -p pencil-fft --all-features --no-deps --locked --offline`
  succeeded in 36.14s with zero strict-doc warnings. The one
  `proc-macro-error2 v2.0.1` Cargo future-incompat notice remains distinct from
  rustdoc warnings. Earlier `9538` stopped during compilation at 120s with
  exit 124 before strict docs; it remains an incomplete attempt, not erased by
  `9576`. The later build used the 900s/5s-kill build timeout and 1800s tool
  timeout; the 120s runtime timeout was unchanged. CLEAN for
  `combined-build+fft-strict-doc`.
- **MSRV workspace all-features (`9624`)**: using installed absolute Cargo,
  rustc and rustdoc 1.96.0 (`30a34c682`, `ac68faa20` rustc commit prefix,
  LLVM 22.1.2) with explicit 1.96 `RUSTC`, `RUSTDOC` and `PATH`,
  `cargo check --workspace --all-features --all-targets --locked --offline`
  returned RC0. This is compile-only. It adds one workspace-all-features check
  to the four accepted checks in `final-msrv196-exclusive-20261127T082210Z-5`;
  it does not replace or rewrite that receipt. No rustup download, network
  access or environment repair was used. CLEAN for `msrv196/workspace-allfeatures`.
- **Remaining default-MPI I/O suites (`9596`/`9612`)**: with default `mpi`
  features, the existing binaries for `named_mpi`, `new_options`,
  `collections`, `named_collections`, `catalog`, `chunked`,
  `external_views_io`, and `mpi_session` were built once and their ordinary
  exact tests run at N=1/2/4/6: 32 launches, 104 rank cases, RC0. Combined
  with the previously accepted `mpi_io` 4 launches/13 rank cases (`9371`), the
  default-MPI evidence covers nine suites, 36 launches and 117 rank cases.
  `PENCIL_MPI_ACTIVE_DROP_CHILD` and `PENCIL_MPI_SESSION_CLEANUP_CHILD` were
  unset for these ordinary matrices; that alone does not establish whether a
  helper launched an internal child. The 45 matching HDF5 cases remain a separate
  `[hdf5,mpi,parallel-hdf5]` feature receipt, neither withdrawn nor transferred
  to default MPI. The `PNCHUNK4` physical-block exception remains unchanged.
  CLEAN for `io-default/8suite-N1-2-4-6`.
- **Previously ignored cleanup parents (`9642`)**: from the default-MPI
  binaries, the integration test `mpi_file_session_active_drop_is_failstop`
  and unit test
  `named_mpi::session::tests::native_cleanup_failstop_children` each ran once
  outside MPI with `--exact --ignored`, passed, and returned outer RC0. Their
  unchanged 30s drivers check active/finalized children at N=1 and cleanup
  faults 1/2/3 at N=2 for child nonzero/not-124 results and required
  markers/diagnostics; finalized mode must not show `MPI_ABORT`. This records
  successful parent assertions only: the individual child statuses and
  diagnostics were not displayed in the parent output, so no specific child
  exit code or normal child success is claimed. Together with the previously
  accepted I/O unit cases, the default library has 14 ordinary plus 3 ignored
  names exercised, not every name at every rank. This is distinct from the
  `9511` report's 16 ignored names, which remain ignored in that workspace run.
  CLEAN for `io-default/ignored-parents2`.

Previously recorded limits remain: native 32-bit/RSS, FD/fsync/NFS/ABI,
actual thread use, and global recovery from all errors are unmeasured. Earlier
method violations, failed or incomplete runs, old pins, and source epochs remain
historical records; none is retroactively waived by these later acceptances.

Final local acceptance: independent Sol review `5b40` covered all 80 paths and
both approved diffs, was `CLEAN(integrated-candidate/CM-v4)`, and found no
blocking findings. The only new case accepted by the `hdf5_io` test-only guard is when both
OMPI rank/size variables are `NotPresent`; the pre-existing case where both
are valid and match remains accepted. All other checks, collectives, expected
values, and tolerances remain unchanged. Pure regression `9720` RED
(101) → `9771` GREEN; fmt, target Clippy, and Open MPI N=1/2/4/6 (13 rank-cases)
returned RC0. MPICH-native execution and a real MPI run with both variables
absent remain unverified. For the Oracle, only its README was corrected for the
current consumer; the Oracle was not rerun. This remains uncommitted local work,
not host-CI, merge, or release approval. The earlier fmt RC1,
future-incompatibility warning, and all historical caveats remain recorded.
