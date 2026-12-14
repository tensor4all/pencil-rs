-------------------- MODULE CollectiveOperationContract --------------------
(*
 * First-principles safety contract for collective operations with preflight
 * admission, payload activation, per-rank data-plane work completion,
 * caller-buffer write counting, per-rank return outcomes, and retry on the
 * same communicator after a rejected call.
 *
 * Independent of MPI wire signatures, chunked descriptor exchanges, seed
 * messages, and rank visitation order. Safety only (`Init /\ [][Next]_vars`);
 * liveness under fairness is checked on concrete Impl models.
 *
 * Enforced contract properties:
 *   - Rejected calls perform zero payload activity (packing/comm-dup/transfers),
 *     zero data-plane work, and zero caller-buffer writes, and every rank
 *     returns Err.
 *   - No rank may return Ok before its own data-plane work is complete.
 *   - No caller-buffer write (including a repeat write to an already-written
 *     buffer) may occur after all ranks have returned.
 *   - Retry on the same communicator is allowed only after a rejected call.
 *)

EXTENDS Naturals

CONSTANTS
    Ranks

VARIABLES
    callEpoch,      \* Current call counter (starts at 1; increments on retry)
    preflightDone,  \* BOOLEAN: collective admission / preflight finished
    rejected,       \* BOOLEAN: preflight rejected the call
    payloadActive,  \* BOOLEAN: any payload activity (pack/dup/transfer/write) occurred
    workDone,       \* [Ranks -> BOOLEAN]: rank's required data-plane work completed
    writeCount,     \* Nat: number of caller destination buffer write events
    rankOutcome     \* [Ranks -> {"Pending", "Ok", "Err"}]

vars == <<
    callEpoch, preflightDone, rejected, payloadActive,
    workDone, writeCount, rankOutcome
>>

Init ==
    /\ callEpoch = 1
    /\ preflightDone = FALSE
    /\ rejected = FALSE
    /\ payloadActive = FALSE
    /\ workDone = [r \in Ranks |-> FALSE]
    /\ writeCount = 0
    /\ rankOutcome = [r \in Ranks |-> "Pending"]

\* Collective admission fails before any payload activity, data-plane work,
\* or caller-buffer write; every rank returns Err.
RejectCall ==
    /\ ~preflightDone
    /\ ~rejected
    /\ ~payloadActive
    /\ writeCount = 0
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Pending"
    /\ preflightDone' = TRUE
    /\ rejected' = TRUE
    /\ rankOutcome' = [r \in Ranks |-> "Err"]
    /\ UNCHANGED <<callEpoch, payloadActive, workDone, writeCount>>

\* Collective admission succeeds and enters the data-plane phase before any
\* rank returns or writes caller storage.
AdmitCall ==
    /\ ~preflightDone
    /\ ~rejected
    /\ ~payloadActive
    /\ writeCount = 0
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Pending"
    /\ preflightDone' = TRUE
    /\ payloadActive' \in {FALSE, TRUE}
    /\ UNCHANGED <<callEpoch, rejected, workDone, writeCount, rankOutcome>>

\* Begin payload activity (e.g., packing) after admission and before all ranks return.
ActivatePayload ==
    /\ preflightDone
    /\ ~rejected
    /\ ~payloadActive
    /\ \E r \in Ranks : rankOutcome[r] = "Pending"
    /\ payloadActive' = TRUE
    /\ UNCHANGED <<callEpoch, preflightDone, rejected, workDone, writeCount, rankOutcome>>

\* Data-plane progress after admission:
\*   - Requires at least one rank still Pending (forbids ANY write event, even
\*     a repeat write when writeCount > 0, once every rank has returned).
\*   - workDone and rankOutcome advance monotonically.
\*   - A rank may transition to Ok ONLY once its own workDone'[r] is TRUE
\*     (forbids early return before a rank's payload work completes).
CompleteRankWork ==
    /\ preflightDone
    /\ ~rejected
    /\ \E r \in Ranks : rankOutcome[r] = "Pending"
    /\ payloadActive' \in {payloadActive, TRUE}
    /\ workDone' \in [Ranks -> BOOLEAN]
    /\ \A r \in Ranks : workDone[r] => workDone'[r]
    /\ rankOutcome' \in [Ranks -> {"Pending", "Ok"}]
    /\ \A r \in Ranks : rankOutcome[r] = "Ok" => rankOutcome'[r] = "Ok"
    /\ \A r \in Ranks : rankOutcome'[r] = "Ok" => workDone'[r]
    /\ writeCount' \in IF payloadActive' THEN {writeCount, writeCount + 1} ELSE {writeCount}
    /\ UNCHANGED <<callEpoch, preflightDone, rejected>>

\* Single-step admission and commit for metadata/reduction collectives that
\* never activate or write a caller payload buffer.
AdmitAndCommitAll ==
    /\ ~preflightDone
    /\ ~rejected
    /\ ~payloadActive
    /\ writeCount = 0
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Pending"
    /\ preflightDone' = TRUE
    /\ workDone' = [r \in Ranks |-> TRUE]
    /\ rankOutcome' = [r \in Ranks |-> "Ok"]
    /\ UNCHANGED <<callEpoch, rejected, payloadActive, writeCount>>

\* After a rejected call (with zero payload activity/work/writes and every rank
\* having returned Err), callers may begin a new collective call on the same
\* communicator.
RetryAfterRejection ==
    /\ preflightDone
    /\ rejected
    /\ ~payloadActive
    /\ writeCount = 0
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Err"
    /\ callEpoch' = callEpoch + 1
    /\ preflightDone' = FALSE
    /\ rejected' = FALSE
    /\ rankOutcome' = [r \in Ranks |-> "Pending"]
    /\ UNCHANGED <<payloadActive, workDone, writeCount>>

Next ==
    \/ RejectCall
    \/ AdmitCall
    \/ ActivatePayload
    \/ CompleteRankWork
    \/ AdmitAndCommitAll
    \/ RetryAfterRejection

Spec == Init /\ [][Next]_vars

=============================================================================
