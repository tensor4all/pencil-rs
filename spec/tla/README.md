# TLA+ Protocol Models (`spec/tla/`)

Finite-state TLC models of `crates/pencil-array/src/point_to_point_transpose.rs`
(`agree_preflight_and_reservation`, `execute_point_to_point_exchange_core`,
`execute_point_to_point_exchange_callback`), decoupled from the Cargo workspace.

## Configurations

All configs model 3 ranks under synchronous/rendezvous send completion with
deadlock checking and `EventuallyAllDone`:

- `P2pOverlap3Ranks.cfg`: full all-to-all including self-messages (`SkipSelf = FALSE`).
- `P2pOverlap3RanksSkipSelf.cfg`: self-skipped exchange (`SkipSelf = TRUE`, `execute_views_with_callback`).
- `P2pOverlap3RanksSparse.cfg`: asymmetric sparse communication graph.
- `P2pOverlap3RanksIdleRank.cfg`: rank 2 has zero sends/receives (`length < parts`).

Invariants and state machine transitions are defined directly in
[P2pOverlapProtocol.tla](P2pOverlapProtocol.tla).

## Running TLC

Requires Java and `tla2tools.jar` (CI pins `v1.8.0`):

```sh
./verify_tla.sh /path/to/tla2tools.jar
```
