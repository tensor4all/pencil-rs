-------------------- MODULE CollectiveOperationContract --------------------
(*
 * First-principles safety contract for collective operations with preflight
 * admission, payload activation/writes, per-rank return outcomes, and retry
 * on the same communicator after a rejected call.
 *
 * Independent of MPI wire signatures, chunked descriptor exchanges, seed
 * messages, and rank visitation order. Safety only (`Init /\ [][Next]_vars`);
 * liveness under fairness is checked on concrete Impl models.
 *)

EXTENDS Naturals

CONSTANTS
    Ranks

VARIABLES
    callEpoch,       \* Current call counter (starts at 1; increments on retry)
    accepted,        \* "Pending" | "Ok" | "Rejected"
    payloadActive,   \* BOOLEAN: payload packing/transfer/comm-dup has begun
    payloadWritten,  \* BOOLEAN: caller destination storage has been written
    rankOutcome      \* [Ranks -> {"Pending", "Ok", "Err"}]

vars == <<callEpoch, accepted, payloadActive, payloadWritten, rankOutcome>>

Init ==
    /\ callEpoch = 1
    /\ accepted = "Pending"
    /\ payloadActive = FALSE
    /\ payloadWritten = FALSE
    /\ rankOutcome = [r \in Ranks |-> "Pending"]

\* Collective admission fails before any payload activity or write; every rank
\* returns an error outcome.
RejectCall ==
    /\ accepted = "Pending"
    /\ ~payloadActive
    /\ ~payloadWritten
    /\ \A r \in Ranks : rankOutcome[r] = "Pending"
    /\ accepted' = "Rejected"
    /\ rankOutcome' = [r \in Ranks |-> "Err"]
    /\ UNCHANGED <<callEpoch, payloadActive, payloadWritten>>

\* Collective admission succeeds and payload activity starts before any write.
BeginPayload ==
    /\ accepted \in {"Pending", "Ok"}
    /\ ~payloadWritten
    /\ \A r \in Ranks : rankOutcome[r] \in {"Pending", "Ok"}
    /\ accepted' = "Ok"
    /\ payloadActive' = TRUE
    /\ UNCHANGED <<callEpoch, payloadWritten, rankOutcome>>

\* Monotone payload commit: writes (if any) occur only while payload is active
\* on an accepted call, and rank outcomes advance monotonically from Pending to Ok.
StepPayloadCommit ==
    /\ accepted = "Ok"
    /\ payloadActive
    /\ \A r \in Ranks : rankOutcome[r] \in {"Pending", "Ok"}
    /\ payloadWritten' \in {payloadWritten, TRUE}
    /\ rankOutcome' \in [Ranks -> {"Pending", "Ok"}]
    /\ \A r \in Ranks : rankOutcome[r] = "Ok" => rankOutcome'[r] = "Ok"
    /\ UNCHANGED <<callEpoch, accepted, payloadActive>>

\* Collective commit where all ranks return Ok together (either after active
\* payload work, which may write caller storage, or for metadata/reduction calls
\* that never activate or write a payload buffer).
CommitAll ==
    /\ accepted \in {"Pending", "Ok"}
    /\ \A r \in Ranks : rankOutcome[r] \in {"Pending", "Ok"}
    /\ accepted' = "Ok"
    /\ payloadWritten' \in IF payloadActive THEN {payloadWritten, TRUE} ELSE {payloadWritten}
    /\ rankOutcome' = [r \in Ranks |-> "Ok"]
    /\ UNCHANGED <<callEpoch, payloadActive>>

\* After a rejected call (with zero payload activity/writes and every rank
\* having observed Err), callers may begin a new collective call on the same
\* communicator.
RetryAfterRejection ==
    /\ accepted = "Rejected"
    /\ ~payloadActive
    /\ ~payloadWritten
    /\ \A r \in Ranks : rankOutcome[r] = "Err"
    /\ callEpoch' = callEpoch + 1
    /\ accepted' = "Pending"
    /\ rankOutcome' = [r \in Ranks |-> "Pending"]
    /\ UNCHANGED <<payloadActive, payloadWritten>>

Next ==
    \/ RejectCall
    \/ BeginPayload
    \/ StepPayloadCommit
    \/ CommitAll
    \/ RetryAfterRejection

Spec == Init /\ [][Next]_vars

=============================================================================
