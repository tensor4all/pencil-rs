# From TLC checks to Lean protocol proofs

## Retirement decision (#306)

[PR #314](https://github.com/tensor4all/pencil-rs/pull/314) verified
[`9a36310`](https://github.com/tensor4all/pencil-rs/tree/9a363107ec586358e10495ffcc93349e60b857a1)
against the pinned reference. Both suites passed. All eight concrete graphs
matched in both directions and both negative controls detected the intended
differences. `git diff --exit-code 9a36310 2fa1ec6` confirmed that the removal
base on `dev` had the same tree. The cleanup preserves `spec/lean/` unchanged.

Lean retains the general proofs and known counterexamples, but it does not
automatically discover new counterexample traces as TLC did. The comparison
scripts were migration tools, not permanent Lean dependencies. To reproduce
the following historical checks, use the recorded revisions and a full Git
history. For current checks, see [Verification](../../spec/README.md#verification).

## Reference and build isolation (#298)

We used the [TLA+ models, configurations and runner at 1e8f11b](https://github.com/tensor4all/pencil-rs/tree/1e8f11ba2713026b74e611e5c9432bfe8653507c/spec/tla) as the migration reference. `git diff --exit-code 1e8f11b 5464849 -- spec/tla` confirmed that the Aeneas integration did not change this input. A passing refinement proof does not establish that the port models the same protocol. For example, the P2P contract observes the start of communication but not which peer receives the first post.

At `54648491e15cf9f1d2c9bf8d79c46d4a482201ee`, `bash spec/lean/verify_lean.sh` verified 1,939 declarations in 21 modules and 13 two-sided examples. The Rust extraction hash and layer checks passed. The Linux x86-64 build used Lean and Mathlib 4.36.0, the checked-in Lake manifest and a fresh worktree-local build directory. Only external packages at the manifest revisions were cached. Never share the project's `.lake/build` with another worktree. For a clean reproduction from the repository root:

```sh
git worktree add --detach ../protocol-baseline 54648491e15cf9f1d2c9bf8d79c46d4a482201ee
cd ../protocol-baseline
(cd spec/lean && lake exe cache get)
bash spec/lean/verify_lean.sh
bash spec/tla/verify_tla.sh "$JAR"
```

Set `JAR` to the v1.7.4 `tla2tools.jar` checked by the runner. The local TLC run used OpenJDK 25.0.5.1, `-XX:ActiveProcessorCount=4 -Xmx2g`, and Python 3.12.13. The eight positive checks passed. All four negated reachability checks failed on the intended invariant (exit 12). The eleven mutations violated the intended abstract action property (exit 13) without relying on local invariants.

| Configuration | Distinct initial states | Reachable states |
| --- | ---: | ---: |
| P2P full | 27 | 7,946 |
| P2P idle rank | 27 | 3,160 |
| P2P skip self | 27 | 3,995 |
| P2P sparse | 27 | 4,464 |
| Collective cross API | 60 | 660 |
| Gather, one rank | 18 | 158 |
| Gather, three ranks | 1,296 | 10,022 |
| Remap | 352 | 6,304 |

The cross-API configuration generates 96 initial candidates but only 60 distinct states. Compare sets rather than the number of candidates or the search order.

## Comparison boundary

Compare the concrete initial states, reachable states, labeled edges and terminal outcomes in both directions. Keep state-preserving edges distinct from progress. A comparison by count or by abstract contract state can miss differences in posting order. For collectives, the state variables alone do not capture the actual call. Include the phase and wire tuple at each waiting rank, the per-peer transfer counts and the gather rendezvous.

The [migration tool](https://github.com/tensor4all/pencil-rs/blob/9a363107ec586358e10495ffcc93349e60b857a1/spec/tla/export_reference_graph.py) reads the pinned tree with `git archive`. The following commands require Python 3.12 and a checkout of `9a36310`:

```sh
python3 -B spec/tla/export_reference_graph.py export "$JAR" "$REF"
python3 -B spec/tla/export_reference_graph.py negative-controls "$JAR"
python3 -B spec/tla/export_reference_graph.py compare "$REF/P2pOverlap3Ranks.jsonl" "$CANDIDATE/P2pOverlap3Ranks.jsonl"
```

`REF` and `CANDIDATE` are separate output directories. The exporter adds a temporary TLC `VIEW` over the original `Init` and `Next`. A JSONL row is either `[id, snapshot]` or `[sourceId, actionName, destinationId]`. IDs are local to each file. Snapshots start with `Init` and `AllDone` or `Finished`, then every variable in `vars` order. Rank functions use rank-ordered arrays. Rank sets use membership bits. A fault is `[at, bad]`. Collective snapshots append per-rank phase and wire, the send/expected matrix at the indices and values exchanges, and the current send/receive pair for a remote gather transfer. Empty arrays denote inapplicable observations. P2P peer identity follows from the changed rank and request bit on each edge. The comparator ignores the universal stuttering closure and retains explicit `Terminated` and `Next` self-loops.

Both controls passed. Swapping the first two rank-0 receive posts changed the full P2P graph without changing its 7,946 states in number or the edges between projected contract states. Changing the common header from ten words to five changed the wire observations without changing the cross-API graph over the original variables. Neither check requires a second implementation of the protocols.

The Lean export must use the same initial states, steps, observations and completion predicate as the proofs, or prove equality with them. A second implementation of the algorithms in a comparison script would test the script instead. The eight finite comparisons check translation fidelity, not behavior for every rank count. The general proofs carry that obligation. Retain both suites until the integrated revision passes the comparison again.

## Integrated check (#305)

At `9a36310`, we ran `bash spec/lean/verify_lean.sh`, `bash spec/tla/verify_tla.sh "$JAR"` and `bash spec/tla/compare_lean.sh "$JAR"`. The [comparison driver](https://github.com/tensor4all/pencil-rs/blob/9a363107ec586358e10495ffcc93349e60b857a1/spec/tla/compare_lean.sh) exported both families from the proof definitions, reran the two controls, and compared all eight graphs against the pinned archive. The [two CI jobs](https://github.com/tensor4all/pencil-rs/actions/runs/49337281755) checked each suite separately.

`PencilSpec.Algorithm.ProtocolClaims` checks the following statements independently of their proof declarations. The layer tests remove a witness, add a `False` premise to liveness and replace weak fairness with immediate progress. Each edit must fail for the expected reason. `fair_semantics` unfolds the requirement on every suffix without using the model's enabledness helper. `finite_stuttering` permits any finite delay.

| Original obligation | Lean check in `ProtocolClaims` |
| --- | --- |
| P2P `TypeOK` | `Fin n`, typed phases, `Callback`, `Outcome`, `Observation.code` and `P2P.projection` |
| `NoCommOnPreflightFailure` | `P2P.admission` (only enter or rejected, both with empty requests) |
| `RecvPostedBeforeSend`, `ReceiveBufferReadyBeforeCallback`, `SendsDrainedBeforeFinalBarrier` | `P2P.requests_in_order` |
| `CallbackRanBeforeSendWait` | `P2P.before_wait` and the callback-derived code |
| `CollectiveOutcomeAgreement` | `P2P.outcomes_agree` |
| `PreflightAndReservationPrecedence`, `CallbackStatusPrecedence` | `P2P.failure_order`, `P2P.status_order` |
| `CollectiveShapeAndPhaseAgreement` | `Collective.shape`, `Collective.all_waiting` |
| `AlltoallvCountAgreement` | `Collective.counts` |
| `OutcomeAgreement` | `Collective.agreement`, `Collective.rejection` |
| `NoPayloadAfterFailure` | `Collective.no_payload` |
| `SuccessfulExchange` | `Collective.exchange` |
| `GatherP2pSafety` | `Collective.gather` |
| Both families | `initial`, `projection`, `simulation` (initial and reachable steps), trace refinement, `progress`, `liveness`, `bad_traces` |

### Witness and mutation correspondence

The reference is [the original runner](https://github.com/tensor4all/pencil-rs/blob/1e8f11ba2713026b74e611e5c9432bfe8653507c/spec/tla/verify_tla.sh). All cases below use three ranks. Full means self messages enabled and no empty pairs. Cross uses mixed APIs and retries sum on the same context. Gather includes a non-root seed. Each mutation keeps the scenario, original initial state, unchanged prefix and every guard and field not listed below. The target is rejection by the abstract step or stutter contract alone, not a local invariant failure.

| Case | Config | Evidence or edit |
| --- | --- | --- |
| `P2pOk` | Full | All outcomes `Ok` after the final barrier |
| `P2pPanicPrecedence` | Full | A local panic and a peer panic outcome despite the peer's callback error |
| `CollectiveOkCommit` | Gather | All ranks return success after the last block |
| `CollectiveRetrySuccess` | Cross | Initial rejection, then a successful second epoch |
| M1 | Cross | On failed `Join`, set `wrote`, keep `writes = 0` |
| M1b | Cross | Set only `packed = {0}` on rejection |
| M2 | Cross | Return `Ok` on rank 0 and error elsewhere on rejection |
| M3 | Gather | `Block` returns the root early, without moving the cursor further |
| M4 | Gather | Repeat a write after completion, increment only `writes` while `wrote` remains true |
| M5 | Full | Failed preflight enters `PostRecvs` instead of `Done`, keeping error outcomes |
| M6 | Full | Skip outstanding receives, then run the callback. The first step projects to stutter |
| M7 | Full | Enter `WaitSends` before callback, drain sends, then callback and status barrier |
| M7b | Full | Enter `WaitSends` before callback, bypass all completions and route directly to callback |
| M8 | Full | Set `completedRecv` to all receive peers at failed preflight, without posting |
| M9 | Full | Enter `Done` after preflight failure without setting any outcome |

The P2P counterexamples stop at the first violating edge. M7 and M7b have different drain rules even though wait entry already violates both. The collective counterexamples apply the edit to the real successor and verify that earlier transitions are unchanged. The comparison covers representative message sizes, successful transport and the modeled failure choices. It does not prove actual MPI scheduling, unmodeled Rust failures or the equivalence of extracted Rust communication code.
