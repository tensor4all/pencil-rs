# AGENTS.md

Before acting, read the shared tensor4all rules at
`https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/index.md`
(offline fallback: `../tensor4all-agent-rules/rules/index.md`), loading only the
files the task needs (common, Rust, provenance). If unreachable, continue from
this file and note it in the PR.

Single source of truth for API, features, prerequisites, verification commands,
and CI jobs: [README.md](README.md), each crate's `README.md`, [RELEASING.md](RELEASING.md),
and [.github/workflows/ci.yml](.github/workflows/ci.yml).

## Branches and worktrees

- Implement in a dedicated worktree branched from `origin/dev`; do not develop
  features directly in the shared checkout:
  `git worktree add ../pencil-rs-<topic> -b <topic> origin/dev`.
- Feature/fix PRs target `dev`; `dev` reaches `main` via its own PR. Never push
  to a branch whose PR is already merged.
- `main`'s ruleset requires six checks (`local-fft`, `rust`, `msrv`,
  `serial-hdf5`, `downstream-communicator`, `mpi-io-openmpi4`). `ci.yml` defines
  `reference-source-integrity` as the seventh job; it is not a required ruleset
  check. Do not rename or remove CI jobs or alter audit scripts as a side effect
  of an unrelated change.

## Verification

Scale checks to the change; `.github/workflows/ci.yml` and
`README.md` §Verification remain authoritative.

- Prose/link-only changes: no build; verify quoted paths and commands exist and
  match code.
- Rust/dependency changes: run `fmt`, `clippy -D warnings`, lib/doc tests, doc
  build, touched feature matrices, and MSRV (`1.96.0`) when MSRV- or
  dependency-sensitive. Update `Cargo.lock` in the same change.
- MPI/distributed changes: run matching suites under
  `mpiexec --oversubscribe -n <ranks>` with `--test-threads=1`, one integration
  test binary per `mpiexec` invocation, wrapped in `timeout`. Drop every
  topology and array before MPI finalizes.
- Native FFTW checks need `--features system,fftw` (`fftw` alone is weak) plus
  separately installed `f32` and `f64` runtimes: `fftw_local`,
  `distributed_unified_fftw`, and `tools/fftw-reference/check.sh`.
- Missing native prerequisites (MPI, HDF5, `f32`+`f64` FFTW) mean a run was not
  performed, never that it passed.
- Report exact commands and results, plus what was not run and why. Never weaken
  a numerical tolerance or contract test to make a red test green; escalate to
  the user.

## Contracts not enforced by the compiler

- Every transform kernel comes from `tenferro-fft`. Do not add a local FFT
  kernel, a second native FFTW binding, or a parallel planning path to this
  workspace; local transforms are `tenferro-fft` APIs used directly.
- Convert storage order at the boundary that already owns it; do not add
  conversion shims.
- Ordinary validation errors return `Err` before payload communication while
  preserving caller data, workspace, and plan state; do not convert backend or
  resource panics into errors.
- New rustdoc examples must run and assert (`crates/pencil-io/src/lib.rs`'s
  serial-HDF5 `no_run` is the sole exception).
- Keep steady-state local FFT, view, and reduction paths allocation-free (or
  document and test any exception).
- Prefer extending existing test suite families (`*_refactor_contracts.rs`,
  `*_timing_overlap*.rs`, `*_no_alloc.rs`, `legacy_*_compat.rs`) over adding
  parallel ones.

## Release, PRs, and worklogs

- Follow [RELEASING.md](RELEASING.md) for packaging/publication. An actual
  `cargo publish` requires explicit user confirmation (dry-runs do not).
- Write issues, PRs, review comments, and commit messages in English.
- One PR per agreed deliverable, stating the change, issue, and exact local
  commands/results. Merging requires an independent review and all six required
  checks green on the current PR head.
- Keep `README.md` and affected crate READMEs in sync with public API/feature
  changes in the same branch. Record nontrivial multi-phase changes, design
  choices, or measurements (with command, environment, and versions) in
  `docs/worklogs/<theme>.md`; small fixes need none.
