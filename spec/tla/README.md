# TLA+ Protocol Models (`spec/tla/`)

This directory holds finite-state TLA+ models for `pencil-array`'s MPI
collective and point-to-point protocols. Like the Lean 4 package in `spec/`,
these models are standalone specifications and do not add dependencies or build
steps to the Cargo workspace.

## Models

- [`P2pOverlapProtocol.tla`](P2pOverlapProtocol.tla) models
  `agree_preflight_and_reservation`, `execute_point_to_point_exchange_core`, and
  `execute_point_to_point_exchange_callback` in
  `crates/pencil-array/src/point_to_point_transpose.rs`.
  - **Collective preflight agreement**: models the `min` all-reduce over
    `[preflight_ok, preflight_ok && reserved]` across every combination of
    local preflight and reservation failures.
  - **Nonblocking P2P exchange with callback overlap**: every rank posts all
    `Irecv` before any `Isend`, waits on `receive_requests` in posted order,
    runs `catch_unwind(|| callback(receive_buffer))` while sends may still be in
    flight, drains `send_requests` in posted order, and joins the final `max`
    all-reduce over `local_status` (`0 = Ok`, `1 = Err`, `2 = Panic`) before
    returning or resuming unwind.
  - **Synchronous MPI progress assumption**: `WaitNextSend` requires the peer
    receiver to have completed its matching receive (`r \in completedRecv[d]`),
    so deadlock freedom in the model holds even under synchronous/rendezvous
    MPI transports.

## Checked properties

Invariants:
- `TypeOK`
- `NoCommOnPreflightFailure` (no `Irecv` or `Isend` is posted if any rank fails preflight or reservation)
- `RecvPostedBeforeSend` (all `Irecv` requests are posted before any `Isend`)
- `ReceiveBufferReadyBeforeCallback` (all receives complete before `RunCallback`)
- `SendsDrainedBeforeFinalBarrier` (all sends complete before the final status all-reduce and before `Done` / unwind)
- `CollectiveOutcomeAgreement` (no split-brain where one rank returns `Ok` and another fails or panics)
- `PreflightAndReservationPrecedence` (`preflight` failure takes precedence over `reserve` failure; local errors take precedence over peer errors)
- `CallbackStatusPrecedence` (`Panic` > `PeerPanicked` > `CallbackErr` > `PeerCallbackFailed` > `Ok`, matching the `match` arm order in `execute_point_to_point_exchange_callback`)

Deadlock & liveness:
- TLC deadlock checking is enabled (`Terminated` stutters only when every rank is `Done`).
- `EventuallyAllDone` (`<>AllDone`) under `WF_vars(Next)`.

## Configurations

- `P2pOverlap3Ranks.cfg`: 3 ranks, full all-to-all including self-messages (`SkipSelf = FALSE`, `EmptyPairs = {}`).
- `P2pOverlap3RanksSkipSelf.cfg`: 3 ranks, `SkipSelf = TRUE` (in-place / self-skipped exchange).
- `P2pOverlap3RanksSparse.cfg`: 3 ranks, asymmetric sparse communication graph (`AsymmetricSparseEmptyPairs`).
- `P2pOverlap3RanksIdleRank.cfg`: 3 ranks where rank 2 has zero sends and zero receives (`IdleRankEmptyPairs`, modeling `length < parts`).

## Running TLC

Requires Java and `tla2tools.jar`:

```sh
cd spec/tla
for cfg in \
  P2pOverlap3Ranks.cfg \
  P2pOverlap3RanksSkipSelf.cfg \
  P2pOverlap3RanksSparse.cfg \
  P2pOverlap3RanksIdleRank.cfg; do
  java -XX:+UseParallelGC -cp /path/to/tla2tools.jar tlc2.TLC \
    -cleanup -metadir /tmp/tlc-meta -workers auto \
    -config "$cfg" P2pOverlapProtocol.tla
done
```
