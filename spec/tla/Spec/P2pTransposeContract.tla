----------------------- MODULE P2pTransposeContract -----------------------
(*
 * First-principles safety contract for a collective-guarded point-to-point
 * transpose with user callback execution and send-drain overlap.
 *
 * Independent of MPI request posting order, head-of-line wait order, and
 * integer status encoding. Safety only (`Init /\ [][Next]_vars`); liveness
 * under fairness is checked on concrete Impl models.
 *
 * Enforced contract properties:
 *   - No P2P activity (posted or completed recv/send) occurs if any rank
 *     fails preflight or reservation.
 *   - A rank executes its callback only after its incoming receive data is
 *     complete (`recvDone[r]`).
 *   - For any rank with outgoing sends (`r \in SendRanks`), outgoing send
 *     waits (`sendWaitStarted[r]`, `sendDone[r]`) occur strictly AFTER its
 *     callback has completed (`cbDone[r]`), even on callback Err or Panic.
 *   - Every rank returns (`returned[r]`) only together with a non-Pending
 *     final outcome obeying exact collective precedence:
 *       Preflight > Reserve > Panic > CallbackErr > Ok.
 *)

EXTENDS FiniteSets

CONSTANTS
    Ranks,
    RecvRanks,    \* Subset of Ranks with at least one incoming peer
    SendRanks     \* Subset of Ranks with at least one outgoing peer

VARIABLES
    preflightOk,     \* [Ranks -> BOOLEAN]
    reserveOk,       \* [Ranks -> BOOLEAN] (~preflightOk[r] => ~reserveOk[r])
    commStarted,     \* BOOLEAN: any P2P post or completion occurred
    recvDone,        \* [Ranks -> BOOLEAN]: rank's incoming payload is complete
    cbDone,          \* [Ranks -> BOOLEAN]: rank's callback has completed
    cbResult,        \* [Ranks -> {"None", "Ok", "Err", "Panic"}]
    sendWaitStarted, \* [Ranks -> BOOLEAN]: rank entered send-wait or completed a send
    sendDone,        \* [Ranks -> BOOLEAN]: all outgoing sends for rank completed
    returned,        \* [Ranks -> BOOLEAN]: rank reached terminal return state
    finalOutcome     \* [Ranks -> Outcomes]

vars == <<
    preflightOk, reserveOk, commStarted, recvDone, cbDone, cbResult,
    sendWaitStarted, sendDone, returned, finalOutcome
>>

AllPreflightOk == \A r \in Ranks : preflightOk[r]
AllReserveOk   == \A r \in Ranks : preflightOk[r] /\ reserveOk[r]

Init ==
    /\ preflightOk \in [Ranks -> BOOLEAN]
    /\ reserveOk \in [Ranks -> BOOLEAN]
    /\ \A r \in Ranks : ~preflightOk[r] => ~reserveOk[r]
    /\ commStarted = FALSE
    /\ recvDone = [r \in Ranks |-> FALSE]
    /\ cbDone = [r \in Ranks |-> FALSE]
    /\ cbResult = [r \in Ranks |-> "None"]
    /\ sendWaitStarted = [r \in Ranks |-> FALSE]
    /\ sendDone = [r \in Ranks |-> FALSE]
    /\ returned = [r \in Ranks |-> FALSE]
    /\ finalOutcome = [r \in Ranks |-> "Pending"]

\* Collective abort on preflight or reservation failure before any P2P activity.
AbortOnPreflightOrReserve ==
    /\ (~AllPreflightOk \/ ~AllReserveOk)
    /\ ~commStarted
    /\ \A r \in Ranks : ~recvDone[r] /\ ~cbDone[r] /\ ~sendWaitStarted[r] /\ ~sendDone[r]
    /\ \A r \in Ranks : ~returned[r] /\ finalOutcome[r] = "Pending"
    /\ returned' = [r \in Ranks |-> TRUE]
    /\ finalOutcome' = [r \in Ranks |->
           IF ~AllPreflightOk THEN
               IF ~preflightOk[r] THEN "LocalPreflightErr" ELSE "PeerPreflightErr"
           ELSE
               IF ~reserveOk[r] THEN "LocalReserveErr" ELSE "PeerReserveErr"]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvDone,
           cbDone, cbResult, sendWaitStarted, sendDone
       >>

\* Start point-to-point communication only after collective preflight & reserve.
StartComm ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ ~commStarted
    /\ \A r \in Ranks : ~returned[r] /\ finalOutcome[r] = "Pending"
    /\ commStarted' = TRUE
    /\ UNCHANGED <<
           preflightOk, reserveOk, recvDone, cbDone, cbResult,
           sendWaitStarted, sendDone, returned, finalOutcome
       >>

\* Rank r's incoming receive buffer becomes ready (requires admission; ranks in
\* RecvRanks require commStarted).
MarkRecvDone(r) ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ (r \in RecvRanks => commStarted)
    /\ ~recvDone[r]
    /\ ~returned[r]
    /\ recvDone' = [recvDone EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, cbDone, cbResult,
           sendWaitStarted, sendDone, returned, finalOutcome
       >>

\* Rank r runs its callback only after recvDone[r] and strictly before
\* entering send-wait (`~sendWaitStarted[r]`).
\* Ranks in SendRanks enter send-wait (`sendWaitStarted'[r] = TRUE`) upon
\* callback completion; ranks without outgoing sends complete `sendDone'[r]`
\* immediately without waiting.
FinishCallback(r) ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ recvDone[r]
    /\ ~cbDone[r]
    /\ ~sendWaitStarted[r]
    /\ ~sendDone[r]
    /\ ~returned[r]
    /\ \E o \in {"Ok", "Err", "Panic"} :
           cbResult' = [cbResult EXCEPT ![r] = o]
    /\ cbDone' = [cbDone EXCEPT ![r] = TRUE]
    /\ sendWaitStarted' =
           IF r \in SendRanks THEN [sendWaitStarted EXCEPT ![r] = TRUE] ELSE sendWaitStarted
    /\ sendDone' =
           IF r \notin SendRanks THEN [sendDone EXCEPT ![r] = TRUE] ELSE sendDone
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvDone,
           returned, finalOutcome
       >>

\* Rank r with outgoing sends finishes draining sends strictly AFTER its
\* callback completed and send-wait started.
StepSendDrain(r) ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ r \in SendRanks
    /\ commStarted
    /\ cbDone[r]
    /\ sendWaitStarted[r]
    /\ ~sendDone[r]
    /\ ~returned[r]
    /\ sendDone' = [sendDone EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvDone,
           cbDone, cbResult, sendWaitStarted, returned, finalOutcome
       >>

\* Collective completion once every rank has finished its callback and drained
\* its outgoing sends, setting returned and finalOutcome together with exact
\* Panic > CallbackErr > Ok precedence.
CompleteExchange ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ \A r \in Ranks :
           recvDone[r] /\ cbDone[r] /\ sendDone[r] /\ ~returned[r] /\ finalOutcome[r] = "Pending"
    /\ returned' = [r \in Ranks |-> TRUE]
    /\ LET anyPanic == \E r \in Ranks : cbResult[r] = "Panic"
           anyErr   == \E r \in Ranks : cbResult[r] = "Err"
       IN finalOutcome' = [r \in Ranks |->
              IF cbResult[r] = "Panic" THEN "Panic"
              ELSE IF anyPanic         THEN "PeerPanicked"
              ELSE IF cbResult[r] = "Err" THEN "CallbackErr"
              ELSE IF anyErr           THEN "PeerCallbackFailed"
              ELSE "Ok"]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvDone,
           cbDone, cbResult, sendWaitStarted, sendDone
       >>

Next ==
    \/ AbortOnPreflightOrReserve
    \/ StartComm
    \/ \E r \in Ranks :
           \/ MarkRecvDone(r)
           \/ FinishCallback(r)
           \/ StepSendDrain(r)
    \/ CompleteExchange

Spec == Init /\ [][Next]_vars

=============================================================================
