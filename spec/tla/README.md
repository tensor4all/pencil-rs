# TLA+ Protocol Models (`spec/tla/`)

The TLC models are independent of the Cargo workspace and follow the three-layer
structure `Spec < Algorithm < Impl`:

- `Spec/`: Safety-only abstract contracts (`Init /\ [][Next]_vars`) independent
  of MPI wire shapes, request posting order, and integer status encodings:
  - [`Spec/CollectiveOperationContract.tla`](Spec/CollectiveOperationContract.tla)
  - [`Spec/P2pTransposeContract.tla`](Spec/P2pTransposeContract.tla)
- `Algorithm/`: Reserved for genuinely shared protocol-level abstractions; kept
  empty until shared rules emerge across concrete protocols.
- `Impl/`: Concrete protocol state machines with liveness (`EventuallyAllDone`
  under `WF_vars(Next)`), refinement mappings (`AbstractSpec == Contract!Spec`),
  and TLC `.cfg` files:
  - [`Impl/CollectiveProtocol.tla`](Impl/CollectiveProtocol.tla)
  - [`Impl/P2pOverlapProtocol.tla`](Impl/P2pOverlapProtocol.tla)

The P2P model covers `agree_preflight_and_reservation`,
`execute_point_to_point_exchange_core`, and
`execute_point_to_point_exchange_callback` in
`crates/pencil-array/src/point_to_point_transpose.rs`.

## Collective preflight and gather

[`Impl/CollectiveProtocol.tla`](Impl/CollectiveProtocol.tla) models blocking
collectives as joint steps, checks deadlock freedom, `EventuallyAllDone` under
weak fairness, and safety refinement (`AbstractSpec`) against
[`Spec/CollectiveOperationContract.tla`](Spec/CollectiveOperationContract.tla).

- `Impl/CollectiveGather1Rank.cfg` checks local copies without P2P traffic.
- `Impl/CollectiveGather3Ranks.cfg` varies the root and every subset of nonempty
  ranks. It checks seed delivery and one payload rendezvous per non-root,
  even for zero elements. The final gate combines metadata and allocation
  failures and preserves the root's local allocation error.
- `Impl/CollectiveRemap3Ranks.cfg` checks remap preparation and application with
  zero or two extra batches. Preparation can fail after exchanging requests.
  A failed application must not pack, exchange values, or write output.
- `Impl/CollectiveCrossApi3Ranks.cfg` exercises all mixed assignments of gather,
  remap preparation, remap application, and integer sum. After rejecting the
  header mismatch, all ranks retry the same integer sum on the same context.

The inputs model a representative descriptor length, two remap chunks, and an
asymmetric request matrix. Failures represent the first failing stage. The model
assumes exact reductions and successful transport. The gather sender and
receiver use the same `Count(r)`. The model checks the order and presence of
rendezvous, not independent block-length agreement or asynchronous MPI progress.
The [Lean modules](../README.md) cover array values and layout counts.

## P2P transpose

[`Impl/P2pOverlapProtocol.tla`](Impl/P2pOverlapProtocol.tla) checks four
three-rank configurations with synchronous send completion, deadlock checking,
`EventuallyAllDone`, and safety refinement (`AbstractSpec`) against
[`Spec/P2pTransposeContract.tla`](Spec/P2pTransposeContract.tla):

- `Impl/P2pOverlap3Ranks.cfg`: full all-to-all including self-messages (`SkipSelf = FALSE`).
- `Impl/P2pOverlap3RanksSkipSelf.cfg`: self-skipped exchange (`SkipSelf = TRUE`, `execute_views_with_callback`).
- `Impl/P2pOverlap3RanksSparse.cfg`: asymmetric sparse communication graph.
- `Impl/P2pOverlap3RanksIdleRank.cfg`: rank 2 has zero sends/receives (`length < parts`).

## Running TLC and Auditing Layers

Requires Java, Python 3, and the pinned
[TLA+ Tools v1.7.4](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4)
`tla2tools.jar` (SHA-256 verified by `verify_tla.sh`):

```sh
./verify_tla.sh /path/to/tla2tools.jar
```

`verify_tla.sh` performs four checks:

1. **Static layer, SANY AST, and config audit (`audit_tla_layers.py`)**: runs
   its 20 negative/edge self-tests (plus SANY AST check and
   LET/nested-comment/higher-order constant valid case) and verifies unique basenames, no
   standard-library shadowing (checked against the bundled `tla2tools.jar`
   modules), no nested modules or extra `====` footers, comment-aware
   `EXTENDS`/`INSTANCE` DAG ordering (`Spec < Algorithm < Impl`), and strict
   positive `.cfg` rules backed by SANY's own AST (`tla2sany.xml.XMLExporter`):
   `SPECIFICATION Spec`, both `AbstractSpec` and `EventuallyAllDone` under
   `PROPERTIES`, every `CONSTANT` LHS declared as a real module-level `CONSTANT`
   (never a defined operator or theorem-local `NEW CONSTANT`) in its bound
   `Impl/*.tla`, only whitelisted `EmptyPairs <-` presets, and no
   deadlock-disabling or exploration-restricting directives.
2. **Positive model checks (8 `Impl/*.cfg` files)**: runs TLC from `Impl/` by
   basename with absolute `-DTLA-Library` paths (required by TLC v1.7.4 so
   `SimpleFilenameToStream` does not ignore `TLA-Library`), verifies exit code
   `0`, nonzero initial states, zero deadlocks/unspecified transitions, and
   confirms the expected `Spec/*.tla` contract file was parsed.
3. **Reachability witnesses (4 negated invariants)**: confirms key execution
   states (successful gather commit, mixed-API retry commit, P2P `Ok`, and
   cross-rank `Panic`/`PeerPanicked` precedence) are reachable by asserting TLC
   exit code `12` and the exact violated invariant name.
4. **Refinement-breaking mutations (11 isolated `Impl` defects)**: checks
   `PROPERTIES AbstractSpec` alone (without local `Impl` invariants) and asserts
   TLC exit code `13` with an `Action property ... of module <Contract> is
   violated.` diagnostic, covering write-on-reject, pack-on-reject, split
   outcome, gather root early return, post-return repeat write, P2P comm on
   preflight failure, callback before recv, send-wait before callback, entering
   `WaitSends` before callback without completing a send, recv completion on
   preflight failure, and `Done` with `Pending` outcome.

Register each passing positive configuration in `verify_tla.sh` as
`config.cfg:ImplModel.tla:SpecContract.tla`.
