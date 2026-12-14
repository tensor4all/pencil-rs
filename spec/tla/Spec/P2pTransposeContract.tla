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
 *   - No P2P communication starts if any rank fails preflight or reservation.
 *   - A rank executes its callback only after its incoming receive data is ready.
 *   - Outgoing sends drain after callback completion (even on Err or Panic)
 *     before the collective returns final outcomes.
 *   - Collective outcome agreement and exact precedence:
 *       Preflight > Reserve > Panic > CallbackErr > Ok.
 *)

EXTENDS FiniteSets

CONSTANTS
    Ranks

VARIABLES
    preflightOk,   \* [Ranks -> BOOLEAN]
    reserveOk,     \* [Ranks -> BOOLEAN] (~preflightOk[r] => ~reserveOk[r])
    commStarted,   \* BOOLEAN: any P2P transfer started
    recvReady,     \* [Ranks -> BOOLEAN]: rank's receive data is ready
    cbDone,        \* [Ranks -> BOOLEAN]: rank's callback has completed
    cbResult,      \* [Ranks -> {"None", "Ok", "Err", "Panic"}]
    sendsDrained,  \* [Ranks -> BOOLEAN]: rank's outgoing sends have completed
    finalOutcome   \* [Ranks -> Outcomes]

vars == <<
    preflightOk, reserveOk, commStarted, recvReady,
    cbDone, cbResult, sendsDrained, finalOutcome
>>

AllPreflightOk == \A r \in Ranks : preflightOk[r]
AllReserveOk   == \A r \in Ranks : preflightOk[r] /\ reserveOk[r]

Init ==
    /\ preflightOk \in [Ranks -> BOOLEAN]
    /\ reserveOk \in [Ranks -> BOOLEAN]
    /\ \A r \in Ranks : ~preflightOk[r] => ~reserveOk[r]
    /\ commStarted = FALSE
    /\ recvReady = [r \in Ranks |-> FALSE]
    /\ cbDone = [r \in Ranks |-> FALSE]
    /\ cbResult = [r \in Ranks |-> "None"]
    /\ sendsDrained = [r \in Ranks |-> FALSE]
    /\ finalOutcome = [r \in Ranks |-> "Pending"]

\* Collective abort on preflight or reservation failure before any P2P comm.
AbortOnPreflightOrReserve ==
    /\ (~AllPreflightOk \/ ~AllReserveOk)
    /\ ~commStarted
    /\ \A r \in Ranks : finalOutcome[r] = "Pending"
    /\ finalOutcome' = [r \in Ranks |->
           IF ~AllPreflightOk THEN
               IF ~preflightOk[r] THEN "LocalPreflightErr" ELSE "PeerPreflightErr"
           ELSE
               IF ~reserveOk[r] THEN "LocalReserveErr" ELSE "PeerReserveErr"]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvReady,
           cbDone, cbResult, sendsDrained
       >>

\* Start point-to-point communication only after collective preflight & reserve.
StartComm ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ ~commStarted
    /\ \A r \in Ranks : finalOutcome[r] = "Pending"
    /\ commStarted' = TRUE
    /\ UNCHANGED <<
           preflightOk, reserveOk, recvReady, cbDone,
           cbResult, sendsDrained, finalOutcome
       >>

\* Rank r's incoming receive buffer becomes ready (requires admission).
MarkRecvReady(r) ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ ~recvReady[r]
    /\ finalOutcome[r] = "Pending"
    /\ recvReady' = [recvReady EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, cbDone,
           cbResult, sendsDrained, finalOutcome
       >>

\* Rank r runs its callback only after recvReady[r]. If rank r has zero outgoing
\* sends, sendsDrained[r] may become TRUE in the same step.
FinishCallback(r) ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ recvReady[r]
    /\ ~cbDone[r]
    /\ finalOutcome[r] = "Pending"
    /\ \E o \in {"Ok", "Err", "Panic"} :
           cbResult' = [cbResult EXCEPT ![r] = o]
    /\ cbDone' = [cbDone EXCEPT ![r] = TRUE]
    /\ sendsDrained' \in {sendsDrained, [sendsDrained EXCEPT ![r] = TRUE]}
    /\ UNCHANGED <<preflightOk, reserveOk, commStarted, recvReady, finalOutcome>>

\* Rank r finishes draining its outgoing sends after callback execution.
DrainSends(r) ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ cbDone[r]
    /\ ~sendsDrained[r]
    /\ finalOutcome[r] = "Pending"
    /\ sendsDrained' = [sendsDrained EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvReady,
           cbDone, cbResult, finalOutcome
       >>

\* Collective completion once every rank has finished its callback and drained
\* its outgoing sends, resolving outcomes with exact Panic > CallbackErr > Ok
\* precedence.
CompleteExchange ==
    /\ AllPreflightOk /\ AllReserveOk
    /\ \A r \in Ranks :
           recvReady[r] /\ cbDone[r] /\ sendsDrained[r] /\ finalOutcome[r] = "Pending"
    /\ LET anyPanic == \E r \in Ranks : cbResult[r] = "Panic"
           anyErr   == \E r \in Ranks : cbResult[r] = "Err"
       IN finalOutcome' = [r \in Ranks |->
              IF cbResult[r] = "Panic" THEN "Panic"
              ELSE IF anyPanic         THEN "PeerPanicked"
              ELSE IF cbResult[r] = "Err" THEN "CallbackErr"
              ELSE IF anyErr           THEN "PeerCallbackFailed"
              ELSE "Ok"]
    /\ UNCHANGED <<
           preflightOk, reserveOk, commStarted, recvReady,
           cbDone, cbResult, sendsDrained
       >>

Next ==
    \/ AbortOnPreflightOrReserve
    \/ StartComm
    \/ \E r \in Ranks :
           \/ MarkRecvReady(r)
           \/ FinishCallback(r)
           \/ DrainSends(r)
    \/ CompleteExchange

Spec == Init /\ [][Next]_vars

=============================================================================
