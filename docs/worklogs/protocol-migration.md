# From TLC checks to Lean protocol proofs

## Reference and build isolation (#298)

Use the [TLA+ models, configurations and runner at 1e8f11b](https://github.com/tensor4all/pencil-rs/tree/1e8f11ba2713026b74e611e5c9432bfe8653507c/spec/tla) as the migration reference. `git diff --exit-code 1e8f11b 5464849 -- spec/tla` confirmed that the Aeneas integration did not change this input. A passing refinement proof does not establish that the port models the same protocol. For example, the P2P contract observes the start of communication but not which peer receives the first post.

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

The migration tool reads the pinned tree with `git archive`, so the reference commit must be available locally. With Python 3.12, run these commands from the worktree containing the tool:

```sh
python3 -B spec/tla/export_reference_graph.py export "$JAR" "$REF"
python3 -B spec/tla/export_reference_graph.py negative-controls "$JAR"
python3 -B spec/tla/export_reference_graph.py compare "$REF/P2pOverlap3Ranks.jsonl" "$CANDIDATE/P2pOverlap3Ranks.jsonl"
```

`REF` and `CANDIDATE` are separate output directories. The exporter adds a temporary TLC `VIEW` over the original `Init` and `Next`. A JSONL row is either `[id, snapshot]` or `[sourceId, actionName, destinationId]`. IDs are local to each file. Snapshots start with `Init` and `AllDone` or `Finished`, then every variable in `vars` order. Rank functions use rank-ordered arrays. Rank sets use membership bits. A fault is `[at, bad]`. Collective snapshots append per-rank phase and wire, the send/expected matrix at the indices and values exchanges, and the current send/receive pair for a remote gather transfer. Empty arrays denote inapplicable observations. P2P peer identity follows from the changed rank and request bit on each edge. The comparator ignores the universal stuttering closure and retains explicit `Terminated` and `Next` self-loops.

Both controls passed. Swapping the first two rank-0 receive posts changed the full P2P graph without changing its 7,946 states in number or the edges between projected contract states. Changing the common header from ten words to five changed the wire observations without changing the cross-API graph over the original variables. Neither check requires a second implementation of the protocols.

The Lean export must use the same initial states, steps, observations and completion predicate as the proofs, or prove equality with them. A second implementation of the algorithms in a comparison script would test the script instead. The eight finite comparisons check translation fidelity, not behavior for every rank count. The general proofs carry that obligation. Retain both suites until the integrated revision passes the comparison again.
