# TLA+ Protocol Models (`spec/tla/`)

The TLC models are independent of the Cargo workspace. The P2P model covers
`agree_preflight_and_reservation`, `execute_point_to_point_exchange_core`, and
`execute_point_to_point_exchange_callback` in
`crates/pencil-array/src/point_to_point_transpose.rs`.

## Collective preflight and gather

[CollectiveProtocol.tla](CollectiveProtocol.tla) models blocking collectives as
joint steps. It compares the MPI signature independently of the phase label.
For `Alltoallv`, it compares each send count with the matching receive count.
The model checks deadlock freedom and `EventuallyAllDone` under weak fairness.

- `CollectiveGather1Rank.cfg` checks local copies without P2P traffic.
- `CollectiveGather3Ranks.cfg` varies the root and every subset of nonempty
  ranks. It checks seed delivery and one payload rendezvous per non-root,
  even for zero elements. The final gate combines metadata and allocation
  failures and preserves the root's local allocation error.
- `CollectiveRemap3Ranks.cfg` checks remap preparation and application with
  zero or two extra batches. Preparation can fail after exchanging requests.
  A failed application must not pack, exchange values, or write output.
- `CollectiveCrossApi3Ranks.cfg` exercises all mixed assignments of gather,
  remap preparation, remap application, and integer sum. After rejecting the
  header mismatch, all ranks retry the same integer sum on the same context.

The inputs model a representative descriptor length, two remap chunks and
an asymmetric request matrix. Failures represent the first failing stage.
The model assumes exact reductions and successful transport. The gather
sender and receiver use the same block count. The model checks the order
and presence of rendezvous, not agreement on block lengths or asynchronous
MPI progress. The [Lean modules](../README.md) cover array values.

## P2P transpose

The four transpose configurations use three ranks, synchronous send completion,
deadlock checking, and `EventuallyAllDone`:

- `P2pOverlap3Ranks.cfg`: full all-to-all including self-messages (`SkipSelf = FALSE`).
- `P2pOverlap3RanksSkipSelf.cfg`: self-skipped exchange (`SkipSelf = TRUE`, `execute_views_with_callback`).
- `P2pOverlap3RanksSparse.cfg`: asymmetric sparse communication graph.
- `P2pOverlap3RanksIdleRank.cfg`: rank 2 has zero sends/receives (`length < parts`).

Invariants and state machine transitions are defined directly in
[P2pOverlapProtocol.tla](P2pOverlapProtocol.tla).

## Running TLC

Requires Java and `tla2tools.jar`. CI pins the
[stable v1.7.4 release](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4).

```sh
./verify_tla.sh /path/to/tla2tools.jar
```

Register each passing configuration in `verify_tla.sh` as `config.cfg:Model.tla`.
A model can have several configurations. Each configuration runs in a separate
TLC metadata directory. The runner rejects duplicate mappings, unregistered
configurations, and models without a configuration before it starts TLC.
