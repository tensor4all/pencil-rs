------------------------- MODULE P2pOverlapProtocol -------------------------
(*
 * Formal TLA+ model of pencil-array's collective preflight agreement and
 * nonblocking point-to-point transpose with callback / send-wait overlap.
 *
 * Source reference:
 *   crates/pencil-array/src/point_to_point_transpose.rs
 *     - agree_preflight_and_reservation
 *     - execute_point_to_point_exchange_core
 *     - execute_point_to_point_exchange_callback
 *
 * Modeling choices:
 *   - Ranks are integers (e.g. 0..N-1) so peer iteration order matches
 *     plan.peers() and head-of-line Wait order in receive_requests / send_requests.
 *   - MPI send completion uses strict synchronous/rendezvous readiness:
 *     WaitSend(r -> d) requires receiver d to have completed its matching recv
 *     (r \in completedRecv[d]). Proving deadlock freedom here implies deadlock
 *     freedom under eager and buffered MPI implementations as well.
 *   - Callback outcomes ("Ok", "Err", "Panic") are chosen nondeterministically
 *     when each rank executes RunCallback, exercising every cross-rank combination.
 *)

EXTENDS Integers, FiniteSets

CONSTANTS
    Ranks,       \* Finite set of integer rank IDs, e.g. {0, 1, 2}
    SkipSelf,    \* BOOLEAN: whether self-messages are skipped (skip_self)
    EmptyPairs   \* SUBSET (Ranks \X Ranks): (src, dst) pairs with count == 0

VARIABLES
    preflightOk,   \* [Ranks -> BOOLEAN]: local preflight.is_ok()
    reserveOk,     \* [Ranks -> BOOLEAN]: try_reserve succeeded (FALSE when ~preflightOk[r])
    pc,            \* [Ranks -> PCs]: control state of each rank
    postedRecv,    \* [Ranks -> SUBSET Ranks]: source ranks with posted Irecv
    postedSend,    \* [Ranks -> SUBSET Ranks]: dest ranks with posted Isend
    completedRecv, \* [Ranks -> SUBSET Ranks]: source ranks whose Irecv completed
    completedSend, \* [Ranks -> SUBSET Ranks]: dest ranks whose Isend completed
    cbOutcome,     \* [Ranks -> {"None", "Ok", "Err", "Panic"}]: callback outcome
    localStatus,   \* [Ranks -> {-1, 0, 1, 2}]: -1 unset, 0=Ok, 1=Err, 2=Panic
    outcome        \* [Ranks -> Outcomes]: final rank return / unwind state

vars == <<
    preflightOk, reserveOk, pc, postedRecv, postedSend,
    completedRecv, completedSend, cbOutcome, localStatus, outcome
>>

PCs == {
    "EnterPreflightBarrier",
    "PostRecvs",
    "PostSends",
    "WaitRecvs",
    "RunCallback",
    "WaitSends",
    "EnterStatusBarrier",
    "Done"
}

CbOutcomes == {"None", "Ok", "Err", "Panic"}

Outcomes == {
    "Pending",
    "Ok",
    "LocalPreflightErr",
    "PeerPreflightErr",
    "LocalReserveErr",
    "PeerReserveErr",
    "CallbackErr",
    "PeerCallbackFailed",
    "Panic",
    "PeerPanicked"
}

MinSet(S) == CHOOSE x \in S : \A y \in S : x <= y
MaxSet(S) == CHOOSE x \in S : \A y \in S : x >= y

ActivePairs ==
    { p \in Ranks \X Ranks :
        p \notin EmptyPairs /\ (~SkipSelf \/ p[1] # p[2]) }

\* Preset empty-pair patterns for TLC .cfg bindings (TLC .cfg syntax does not
\* accept tuple literals directly in CONSTANT assignments).
NoEmptyPairs == {}
AsymmetricSparseEmptyPairs == {<<0, 2>>, <<1, 0>>, <<2, 2>>}
IdleRankEmptyPairs == {<<0, 2>>, <<1, 2>>, <<2, 0>>, <<2, 1>>, <<2, 2>>}

RecvPeers(r) == { s \in Ranks : <<s, r>> \in ActivePairs }
SendPeers(r) == { d \in Ranks : <<r, d>> \in ActivePairs }

AllPreflightOk == \A r \in Ranks : preflightOk[r]
AllReserveOk   == \A r \in Ranks : preflightOk[r] /\ reserveOk[r]
AllDone        == \A r \in Ranks : pc[r] = "Done"

StatusCode(o) ==
    CASE o = "Ok"    -> 0
      [] o = "Err"   -> 1
      [] o = "Panic" -> 2
      [] OTHER       -> -1

-----------------------------------------------------------------------------
(* Initial state: explore all (preflightOk, reserveOk) combinations across Ranks. *)

Init ==
    /\ preflightOk \in [Ranks -> BOOLEAN]
    /\ reserveOk \in [Ranks -> BOOLEAN]
    /\ \A r \in Ranks : ~preflightOk[r] => ~reserveOk[r]
    /\ pc            = [r \in Ranks |-> "EnterPreflightBarrier"]
    /\ postedRecv    = [r \in Ranks |-> {}]
    /\ postedSend    = [r \in Ranks |-> {}]
    /\ completedRecv = [r \in Ranks |-> {}]
    /\ completedSend = [r \in Ranks |-> {}]
    /\ cbOutcome     = [r \in Ranks |-> "None"]
    /\ localStatus   = [r \in Ranks |-> -1]
    /\ outcome       = [r \in Ranks |-> "Pending"]

-----------------------------------------------------------------------------
(* Collective step 1: agree_preflight_and_reservation (min all-reduce). *)

CompletePreflightAllReduce ==
    /\ \A r \in Ranks : pc[r] = "EnterPreflightBarrier"
    /\ IF ~AllPreflightOk THEN
           /\ pc' = [r \in Ranks |-> "Done"]
           /\ outcome' = [r \in Ranks |->
                  IF ~preflightOk[r] THEN "LocalPreflightErr"
                                     ELSE "PeerPreflightErr"]
       ELSE IF ~AllReserveOk THEN
           /\ pc' = [r \in Ranks |-> "Done"]
           /\ outcome' = [r \in Ranks |->
                  IF ~reserveOk[r] THEN "LocalReserveErr"
                                   ELSE "PeerReserveErr"]
       ELSE
           /\ pc' = [r \in Ranks |-> "PostRecvs"]
           /\ outcome' = outcome
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedRecv, completedSend, cbOutcome, localStatus
       >>

-----------------------------------------------------------------------------
(* Per-rank P2P exchange and callback overlap steps. *)

PostNextRecv(r) ==
    /\ pc[r] = "PostRecvs"
    /\ LET rem == RecvPeers(r) \ postedRecv[r] IN
       IF rem # {} THEN
           /\ postedRecv' = [postedRecv EXCEPT ![r] = @ \cup {MinSet(rem)}]
           /\ UNCHANGED pc
       ELSE
           /\ pc' = [pc EXCEPT ![r] = "PostSends"]
           /\ UNCHANGED postedRecv
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedSend, completedRecv,
           completedSend, cbOutcome, localStatus, outcome
       >>

PostNextSend(r) ==
    /\ pc[r] = "PostSends"
    /\ LET rem == SendPeers(r) \ postedSend[r] IN
       IF rem # {} THEN
           /\ postedSend' = [postedSend EXCEPT ![r] = @ \cup {MinSet(rem)}]
           /\ UNCHANGED pc
       ELSE
           /\ pc' = [pc EXCEPT ![r] = "WaitRecvs"]
           /\ UNCHANGED postedSend
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, completedRecv,
           completedSend, cbOutcome, localStatus, outcome
       >>

WaitNextRecv(r) ==
    /\ pc[r] = "WaitRecvs"
    /\ LET rem == RecvPeers(r) \ completedRecv[r] IN
       IF rem # {} THEN
           LET s == MinSet(rem) IN
           /\ r \in postedSend[s]
           /\ completedRecv' = [completedRecv EXCEPT ![r] = @ \cup {s}]
           /\ UNCHANGED pc
       ELSE
           /\ pc' = [pc EXCEPT ![r] = "RunCallback"]
           /\ UNCHANGED completedRecv
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedSend, cbOutcome, localStatus, outcome
       >>

(*
 * Runs catch_unwind(|| callback(receive_buffer)) while sends may still be
 * in flight. Even on Panic, control proceeds to WaitSends to drain sends
 * and join the final status all-reduce before resume_unwind.
 *)
RunCallback(r) ==
    /\ pc[r] = "RunCallback"
    /\ \E o \in {"Ok", "Err", "Panic"} :
           /\ cbOutcome' = [cbOutcome EXCEPT ![r] = o]
           /\ localStatus' = [localStatus EXCEPT ![r] = StatusCode(o)]
    /\ pc' = [pc EXCEPT ![r] = "WaitSends"]
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedRecv, completedSend, outcome
       >>

WaitNextSend(r) ==
    /\ pc[r] = "WaitSends"
    /\ LET rem == SendPeers(r) \ completedSend[r] IN
       IF rem # {} THEN
           LET d == MinSet(rem) IN
           /\ r \in completedRecv[d]
           /\ completedSend' = [completedSend EXCEPT ![r] = @ \cup {d}]
           /\ UNCHANGED pc
       ELSE
           /\ pc' = [pc EXCEPT ![r] = "EnterStatusBarrier"]
           /\ UNCHANGED completedSend
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedRecv, cbOutcome, localStatus, outcome
       >>

-----------------------------------------------------------------------------
(* Collective step 2: final max all-reduce over local_status (0=Ok, 1=Err, 2=Panic). *)

CompleteStatusAllReduce ==
    /\ \A r \in Ranks : pc[r] = "EnterStatusBarrier"
    /\ LET maxStatus == MaxSet({ localStatus[r] : r \in Ranks }) IN
       outcome' = [r \in Ranks |->
           IF cbOutcome[r] = "Panic" THEN "Panic"
           ELSE IF maxStatus = 2     THEN "PeerPanicked"
           ELSE IF cbOutcome[r] = "Err" THEN "CallbackErr"
           ELSE IF maxStatus = 1     THEN "PeerCallbackFailed"
           ELSE "Ok"]
    /\ pc' = [r \in Ranks |-> "Done"]
    /\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedRecv, completedSend, cbOutcome, localStatus
       >>

(* Explicit termination stutter only when every rank reached Done.
   Any earlier state with no enabled action triggers TLC deadlock detection. *)
Terminated ==
    /\ AllDone
    /\ UNCHANGED vars

Next ==
    \/ CompletePreflightAllReduce
    \/ \E r \in Ranks :
           \/ PostNextRecv(r)
           \/ PostNextSend(r)
           \/ WaitNextRecv(r)
           \/ RunCallback(r)
           \/ WaitNextSend(r)
    \/ CompleteStatusAllReduce
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

-----------------------------------------------------------------------------
(* Safety invariants *)

TypeOK ==
    /\ preflightOk \in [Ranks -> BOOLEAN]
    /\ reserveOk \in [Ranks -> BOOLEAN]
    /\ pc \in [Ranks -> PCs]
    /\ postedRecv \in [Ranks -> SUBSET Ranks]
    /\ postedSend \in [Ranks -> SUBSET Ranks]
    /\ completedRecv \in [Ranks -> SUBSET Ranks]
    /\ completedSend \in [Ranks -> SUBSET Ranks]
    /\ cbOutcome \in [Ranks -> CbOutcomes]
    /\ localStatus \in [Ranks -> {-1, 0, 1, 2}]
    /\ outcome \in [Ranks -> Outcomes]

NoCommOnPreflightFailure ==
    (~AllPreflightOk \/ ~AllReserveOk) =>
        \A r \in Ranks : postedRecv[r] = {} /\ postedSend[r] = {}

RecvPostedBeforeSend ==
    \A r \in Ranks :
        postedSend[r] # {} => postedRecv[r] = RecvPeers(r)

ReceiveBufferReadyBeforeCallback ==
    (AllPreflightOk /\ AllReserveOk) =>
        \A r \in Ranks :
            pc[r] \in {"RunCallback", "WaitSends", "EnterStatusBarrier", "Done"} =>
                completedRecv[r] = RecvPeers(r)

CallbackRanBeforeSendWait ==
    (AllPreflightOk /\ AllReserveOk) =>
        \A r \in Ranks :
            pc[r] \in {"WaitSends", "EnterStatusBarrier", "Done"} =>
                /\ cbOutcome[r] \in {"Ok", "Err", "Panic"}
                /\ localStatus[r] = StatusCode(cbOutcome[r])

SendsDrainedBeforeFinalBarrier ==
    (AllPreflightOk /\ AllReserveOk) =>
        \A r \in Ranks :
            pc[r] \in {"EnterStatusBarrier", "Done"} =>
                completedSend[r] = SendPeers(r)

CollectiveOutcomeAgreement ==
    AllDone =>
        \/ \A r \in Ranks : outcome[r] = "Ok"
        \/ \A r \in Ranks : outcome[r] # "Ok"

PreflightAndReservationPrecedence ==
    AllDone =>
        /\ (~AllPreflightOk =>
                \A r \in Ranks :
                    outcome[r] = IF ~preflightOk[r] THEN "LocalPreflightErr"
                                                    ELSE "PeerPreflightErr")
        /\ ((AllPreflightOk /\ ~AllReserveOk) =>
                \A r \in Ranks :
                    outcome[r] = IF ~reserveOk[r] THEN "LocalReserveErr"
                                                  ELSE "PeerReserveErr")

CallbackStatusPrecedence ==
    (AllDone /\ AllPreflightOk /\ AllReserveOk) =>
        LET anyPanic == \E r \in Ranks : cbOutcome[r] = "Panic"
            anyErr   == \E r \in Ranks : cbOutcome[r] = "Err"
        IN \A r \in Ranks :
            /\ (cbOutcome[r] = "Panic" => outcome[r] = "Panic")
            /\ ((cbOutcome[r] # "Panic" /\ anyPanic) => outcome[r] = "PeerPanicked")
            /\ ((~anyPanic /\ cbOutcome[r] = "Err") => outcome[r] = "CallbackErr")
            /\ ((~anyPanic /\ anyErr /\ cbOutcome[r] = "Ok") => outcome[r] = "PeerCallbackFailed")
            /\ ((~anyPanic /\ ~anyErr) => outcome[r] = "Ok")

-----------------------------------------------------------------------------
(* Liveness property: every execution reaches AllDone on all ranks. *)

EventuallyAllDone == <>AllDone

-----------------------------------------------------------------------------
(* Refinement mapping to Spec/P2pTransposeContract.tla *)
(* Every milestone is projected independently without masking by preflight,
   callback, or outcome state so ordering and failure-path violations surface
   directly in AbstractSpec. *)

RecvRanks == { r \in Ranks : RecvPeers(r) # {} }
SendRanks == { r \in Ranks : SendPeers(r) # {} }

AbsCommStarted ==
    \E r \in Ranks :
        \/ postedRecv[r] # {}
        \/ postedSend[r] # {}
        \/ completedRecv[r] # {}
        \/ completedSend[r] # {}

AbsRecvDone ==
    [r \in Ranks |->
        IF r \in RecvRanks THEN
            completedRecv[r] = RecvPeers(r)
        ELSE
            pc[r] \in {"WaitRecvs", "RunCallback", "WaitSends", "EnterStatusBarrier"} \/
            (pc[r] = "Done" /\ cbOutcome[r] # "None")]

AbsCbDone ==
    [r \in Ranks |-> cbOutcome[r] # "None"]

AbsSendWaitStarted ==
    [r \in Ranks |-> (r \in SendRanks /\ pc[r] = "WaitSends") \/ completedSend[r] # {}]

AbsSendDone ==
    [r \in Ranks |->
        IF r \in SendRanks THEN
            completedSend[r] = SendPeers(r)
        ELSE
            pc[r] \in {"WaitSends", "EnterStatusBarrier"} \/
            (pc[r] = "Done" /\ cbOutcome[r] # "None")]

AbsReturned ==
    [r \in Ranks |-> pc[r] = "Done"]

Contract ==
    INSTANCE P2pTransposeContract WITH
        Ranks           <- Ranks,
        RecvRanks       <- RecvRanks,
        SendRanks       <- SendRanks,
        preflightOk     <- preflightOk,
        reserveOk       <- reserveOk,
        commStarted     <- AbsCommStarted,
        recvDone        <- AbsRecvDone,
        cbDone          <- AbsCbDone,
        cbResult        <- cbOutcome,
        sendWaitStarted <- AbsSendWaitStarted,
        sendDone        <- AbsSendDone,
        returned        <- AbsReturned,
        finalOutcome    <- outcome

AbstractSpec == Contract!Spec

(* Reachability witnesses (used as negated invariants in witness configs) *)
NotReachedOk == ~(AllDone /\ (\A r \in Ranks : outcome[r] = "Ok"))
NotReachedPanicPrecedence ==
    ~(AllDone /\ (\E r \in Ranks : outcome[r] = "Panic") /\
      (\E r \in Ranks : outcome[r] = "PeerPanicked"))

=============================================================================
