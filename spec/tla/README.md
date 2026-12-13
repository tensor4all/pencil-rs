# TLA+ Protocol Models (`spec/tla/`)

The TLC models are independent of the Cargo workspace. The P2P model covers
`agree_preflight_and_reservation`, `execute_point_to_point_exchange_core`, and
`execute_point_to_point_exchange_callback` in
`crates/pencil-array/src/point_to_point_transpose.rs`.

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

Requires Java and `tla2tools.jar`. CI pins the
[stable v1.7.4 release](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4).

```sh
./verify_tla.sh /path/to/tla2tools.jar
```

Register each passing configuration in `verify_tla.sh` as `config.cfg:Model.tla`.
A model can have several configurations. Each configuration runs in a separate
TLC metadata directory. The runner rejects duplicate mappings, unregistered
configurations, and models without a configuration before it starts TLC.
