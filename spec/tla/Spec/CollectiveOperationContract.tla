-------------------- MODULE CollectiveOperationContract --------------------
(*
 * First-principles safety contract for collective operations with preflight
 * admission, per-rank data-plane work completion, caller-buffer writes,
 * per-rank return outcomes, and retry on the same communicator after a
 * rejected call.
 *
 * Independent of MPI wire signatures, chunked descriptor exchanges, seed
 * messages, and rank visitation order. Safety only (`Init /\ [][Next]_vars`);
 * liveness under fairness is checked on concrete Impl models.
 *
 * Enforced contract properties:
 *   - Rejected calls perform zero data-plane work and zero caller-buffer writes,
 *     and every rank returns Err.
 *   - No rank may return Ok before its own data-plane work is complete.
 *   - No caller-buffer write may occur after all ranks have returned.
 *   - Retry on the same communicator is allowed only after a rejected call.
 *)

EXTENDS Naturals

CONSTANTS
    Ranks

VARIABLES
    callEpoch,       \* Current call counter (starts at 1; increments on retry)
    preflightDone,   \* BOOLEAN: collective admission / preflight finished
    rejected,        \* BOOLEAN: preflight rejected the call
    workDone,        \* [Ranks -> BOOLEAN]: rank's required data-plane work completed
    payloadWritten,  \* BOOLEAN: caller destination storage has been written
    rankOutcome      \* [Ranks -> {"Pending", "Ok", "Err"}]

vars == <<callEpoch, preflightDone, rejected, workDone, payloadWritten, rankOutcome>>

Init ==
    /\ callEpoch = 1
    /\ preflightDone = FALSE
    /\ rejected = FALSE
    /\ workDone = [r \in Ranks |-> FALSE]
    /\ payloadWritten = FALSE
    /\ rankOutcome = [r \in Ranks |-> "Pending"]

\* Collective admission fails before any data-plane work or caller-buffer write;
\* every rank returns Err.
RejectCall ==
    /\ ~preflightDone
    /\ ~rejected
    /\ ~payloadWritten
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Pending"
    /\ preflightDone' = TRUE
    /\ rejected' = TRUE
    /\ rankOutcome' = [r \in Ranks |-> "Err"]
    /\ UNCHANGED <<callEpoch, workDone, payloadWritten>>

\* Collective admission succeeds and enters the data-plane phase before any
\* rank returns or writes caller storage.
AdmitCall ==
    /\ ~preflightDone
    /\ ~rejected
    /\ ~payloadWritten
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Pending"
    /\ preflightDone' = TRUE
    /\ UNCHANGED <<callEpoch, rejected, workDone, payloadWritten, rankOutcome>>

\* Data-plane progress after admission:
\*   - Requires at least one rank still Pending (forbids post-return writes or
\*     post-return mutations once every rank has returned).
\*   - workDone and rankOutcome advance monotonically.
\*   - A rank may transition to Ok ONLY once its own workDone'[r] is TRUE
\*     (forbids early return before a rank's payload work completes).
CompleteRankWork ==
    /\ preflightDone
    /\ ~rejected
    /\ \E r \in Ranks : rankOutcome[r] = "Pending"
    /\ workDone' \in [Ranks -> BOOLEAN]
    /\ \A r \in Ranks : workDone[r] => workDone'[r]
    /\ rankOutcome' \in [Ranks -> {"Pending", "Ok"}]
    /\ \A r \in Ranks : rankOutcome[r] = "Ok" => rankOutcome'[r] = "Ok"
    /\ \A r \in Ranks : rankOutcome'[r] = "Ok" => workDone'[r]
    /\ payloadWritten' \in {payloadWritten, TRUE}
    /\ UNCHANGED <<callEpoch, preflightDone, rejected>>

\* Single-step admission and commit for metadata/reduction collectives that
\* never write a caller payload buffer.
AdmitAndCommitAll ==
    /\ ~preflightDone
    /\ ~rejected
    /\ ~payloadWritten
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Pending"
    /\ preflightDone' = TRUE
    /\ workDone' = [r \in Ranks |-> TRUE]
    /\ rankOutcome' = [r \in Ranks |-> "Ok"]
    /\ UNCHANGED <<callEpoch, rejected, payloadWritten>>

\* After a rejected call (with zero work/writes and every rank having returned
\* Err), callers may begin a new collective call on the same communicator.
RetryAfterRejection ==
    /\ preflightDone
    /\ rejected
    /\ ~payloadWritten
    /\ \A r \in Ranks : ~workDone[r] /\ rankOutcome[r] = "Err"
    /\ callEpoch' = callEpoch + 1
    /\ preflightDone' = FALSE
    /\ rejected' = FALSE
    /\ rankOutcome' = [r \in Ranks |-> "Pending"]
    /\ UNCHANGED <<workDone, payloadWritten>>

Next ==
    \/ RejectCall
    \/ AdmitCall
    \/ CompleteRankWork
    \/ AdmitAndCommitAll
    \/ RetryAfterRejection

Spec == Init /\ [][Next]_vars

=============================================================================
