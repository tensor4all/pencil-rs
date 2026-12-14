------------------------ MODULE CollectiveProtocol ------------------------
EXTENDS Naturals, Sequences

CONSTANTS P, Suite
Ranks == 0..(P - 1)
Apis == {"prepare", "apply", "gather", "sum"}
Uniform(x) == [r \in Ranks |-> x]

\* A phase is an observation, NOT part of the MPI matching key. Header
\* operation words are data: even different callers must join the same MAX.
Call(phase, kind, op, dtype, count) ==
    [phase |-> phase, wire |-> <<kind, op, dtype, count, "cart">>]
Reduce(phase, op, dtype, count) == Call(phase, "Allreduce", op, dtype, count)
Gate(phase) == Reduce(phase, "MIN", "i32", 1)
Compare(phase, dtype, count) ==
    <<Reduce(phase, "MIN", dtype, count), Reduce(phase, "MAX", dtype, count)>>
Header == <<Reduce("header", "MAX", "u64", 10)>>
\* Two descriptor chunks exercise both a full and a short final exchange.
\* A mismatch in the first chunk is reported only after the second MAX.
Descriptor == Compare("chunk", "u64", 64) \o Compare("tail", "u64", 1)
ArrayLayout == Header \o <<Gate("descriptorReady")>> \o
    Compare("layout", "u32", 96) \o <<Gate("globalCount")>>
Gather == ArrayLayout \o <<Gate("root"), Gate("metadata"), Gate("count"),
    Reduce("maximum", "MAX", "u64", 1), Reduce("first", "MIN", "u64", 1),
    Gate("allocation"), Call("duplicate", "Comm_dup", "-", "-", 0)>>
Sum == ArrayLayout \o <<Gate("localSum"), Gate("partials"),
    Call("partialsExchange", "Allgather", "-", "i32", 1)>>
Prepare == Header \o Compare("signWords", "u64", 3) \o
    <<Gate("signs"), Gate("topology"), Gate("shape"), Gate("gridWidth")>> \o
    Compare("grid", "u64", 2) \o Compare("size", "u64", 1) \o
    <<Gate("shapeWidth")>> \o Compare("extents", "u64", 3) \o
    <<Gate("descriptorLength"), Gate("lengthWord")>> \o Compare("length", "u64", 1) \o
    <<Gate("buildDescriptor")>> \o Descriptor \o <<Gate("routes"), Gate("peerCounts"),
    Call("counts", "Alltoall", "-", "Count", 1), Gate("receiveLayout"), Gate("requests"),
    Call("indices", "Alltoallv", "-", "u64", "per-peer"), Gate("offsets"),
    Gate("payloadLayout"), Gate("buffers"), Gate("datatype")>>
Apply == Header \o Descriptor \o <<Gate("views"),
    Call("values", "Alltoallv", "-", "T", "per-peer")>>
Plan(a) == CASE a = "prepare" -> Prepare [] a = "apply" -> Apply
            [] a = "gather" -> Gather [] a = "sum" -> Sum

\* A run injects the earliest failed stage at a nonempty subset of ranks.
\* For a descriptor mismatch the subset must be proper. A zero-sized type
\* is uniform after descriptor agreement, not a rank-local failure.
Checks(a) == {Plan(a)[i].phase : i \in 1..Len(Plan(a))} \
             {"counts", "indices", "values", "maximum", "first", "duplicate",
              "partialsExchange", "header"}
Faults(a) == Checks(a) \cup (IF a = "gather" THEN {"divergence", "mixedFailure", "zst"}
                             ELSE IF a = "prepare" THEN {"zst"} ELSE {})
Cases(a) == {[at |-> "none", bad |-> {}]} \cup
    {f \in [at : Faults(a), bad : SUBSET Ranks] :
        /\ f.bad # {}
        /\ (f.at = "zst" => f.bad = Ranks)
        /\ (f.at \in {"signWords", "grid", "size", "extents", "length", "chunk", "tail", "layout"}
            => f.bad # Ranks)}

VARIABLES api, fault, root, nonempty, batches, pc, outcome, round, rejected,
          packed, wrote, writes, duplicated, seedSent, payloads, cursor, incoming
vars == <<api, fault, root, nonempty, batches, pc, outcome, round, rejected,
          packed, wrote, writes, duplicated, seedSent, payloads, cursor, incoming>>
Inputs == <<api, fault, root, nonempty, batches>>

\* The row index is the destination rank requesting data from a source.
Requests(d,s) == (d + 2 * s + 1) % 3
Transpose == [s \in Ranks |-> [d \in Ranks |-> Requests(d,s)]]
First == IF nonempty = {} THEN P ELSE CHOOSE r \in nonempty : \A t \in nonempty : r <= t
NeedSeed == nonempty # {} /\ root # First
Count(r) == IF r \in nonempty THEN r + 1 ELSE 0
Mixed == \E r \in Ranks : api[r] # api[0]
\* The operation and schema are compared in the payload of the fixed MAX.
\* The other three words are held constant for each API here.
HeaderKey(a) == CASE a = "gather" -> <<4, 1095893003>>
                  [] a = "sum" -> <<4, 1095892993>>
                  [] a = "prepare" -> <<2, 13825>>
                  [] a = "apply" -> <<2, 13826>>
Scenario == CASE Suite = "gather" ->
                   /\ api = Uniform("gather") /\ root \in Ranks
                   /\ nonempty \in SUBSET Ranks /\ batches = 1
                   /\ fault \in Cases("gather")
                   /\ (fault.at = "allocation" => fault.bad = {root})
                   /\ (fault.at = "mixedFailure" => root \notin fault.bad)
              [] Suite = "remap" ->
                   /\ api \in {Uniform("prepare"), Uniform("apply")}
                   /\ fault \in Cases(api[0]) /\ batches \in {0, 2}
                   /\ root = 0 /\ nonempty = {}
              [] Suite = "cross" ->
                   /\ api \in [Ranks -> Apis] /\ Mixed
                   /\ fault = [at |-> "none", bad |-> {}]
                   /\ root = 0 /\ nonempty = {} /\ batches = 1
Init == /\ Scenario
        /\ pc = Uniform(1) /\ outcome = Uniform("pending") /\ round = 1
        /\ rejected = FALSE /\ packed = {} /\ wrote = FALSE /\ writes = 0 /\ duplicated = FALSE
        /\ seedSent = FALSE /\ payloads = {} /\ cursor = 0
        /\ incoming = IF api[0] = "apply" THEN Transpose ELSE Uniform(Uniform(0))

Current(r) == IF round = 1 THEN api[r] ELSE "sum"
\* The zero-sized gather exits via a flag reduction instead of building
\* metadata. Remap checks size locally after the shared descriptor.
Trace(r) == IF Current(r) = "gather" /\ fault.at = "zst"
            THEN ArrayLayout \o <<Gate("root"), Gate("zst")>> ELSE Plan(Current(r))
AtCollective(r) == pc[r] \in 1..Len(Trace(r))
AllWaiting == \A r \in Ranks : AtCollective(r)
Done == \A r \in Ranks : outcome[r] # "pending"
Observe(r) == Trace(r)[pc[r]]
Phase == Observe(0).phase
SameWire == \A r \in Ranks : Observe(r).wire = Observe(0).wire
Diverges(r) == fault.at \in {"divergence", "mixedFailure"} /\ r \in fault.bad
AllocationFailed(r) == r = root /\ ~Diverges(r) /\ fault.at \in {"allocation", "mixedFailure"}
Failed(r) ==
    /\ round = 1
    /\ \/ Phase = "header" /\ HeaderKey(api[r]) # HeaderKey(api[0])
       \/ Phase = "allocation" /\ (Diverges(r) \/ AllocationFailed(r))
       \/ r \in fault.bad /\
           CASE fault.at = "chunk" -> Phase = "tail" /\ Observe(r).wire[2] = "MAX"
             [] fault.at = "zst" -> IF Current(r) = "gather" THEN Phase = "zst"
                                   ELSE Phase = "tail" /\ Observe(r).wire[2] = "MAX"
             [] OTHER -> Phase = fault.at /\
                    (Observe(r).wire[2] = "MAX" \/ Observe(r).wire[3] = "i32")

\* Alltoallv does not require equal counts across ranks. A receiving peer
\* expects precisely its own segment, in the opposite direction for replies.
Sent(s,d) == IF Phase = "indices" THEN Requests(s,d) ELSE incoming[s][d] * batches
Expected(d,s) == IF Phase = "indices" THEN incoming[d][s] ELSE Requests(d,s) * batches

Pack(r) == /\ AtCollective(r) /\ Observe(r).phase = "values" /\ r \notin packed
           /\ packed' = packed \cup {r}
           /\ UNCHANGED <<Inputs, pc, outcome, round, rejected, wrote, writes, duplicated,
                          seedSent, payloads, cursor, incoming>>

Join == /\ AllWaiting /\ SameWire
        /\ (Phase = "values" => packed = Ranks)
        /\ LET fail == \E r \in Ranks : Failed(r) IN
           /\ rejected' = fail
           /\ pc' = [r \in Ranks |-> IF fail THEN 0 ELSE pc[r] + 1]
           /\ outcome' = [r \in Ranks |-> IF fail THEN
                     (IF Phase = "allocation" /\ AllocationFailed(r) THEN "allocErr" ELSE "err")
                 ELSE IF pc[r] = Len(Trace(r)) /\ Current(r) # "gather" THEN "ok"
                 ELSE "pending"]
        /\ incoming' = IF Phase = "counts" THEN Transpose ELSE incoming
        /\ duplicated' = (duplicated \/ Phase = "duplicate")
        /\ wrote' = (wrote \/ (Phase = "values" /\ batches > 0))
        /\ writes' = IF Phase = "values" /\ batches > 0 THEN writes + 1 ELSE writes
        /\ UNCHANGED <<Inputs, round, packed, seedSent, payloads, cursor>>

\* Synchronous sends finish only with the matching receive. The root receives
\* the seed before walking blocks in rank order. Empty blocks still rendezvous.
Send(r) == IF r = First /\ NeedSeed /\ ~seedSent THEN <<"dup",r,root,"seed",1>>
           ELSE <<"dup",r,root,"payload",Count(r)>>
Receive(r) == IF NeedSeed /\ ~seedSent THEN <<"dup",First,root,"seed",1>>
              ELSE <<"dup",r,root,"payload",Count(r)>>
Seed == /\ duplicated /\ NeedSeed /\ ~seedSent /\ Send(First) = Receive(First)
        /\ seedSent' = TRUE
        /\ UNCHANGED <<Inputs, pc, outcome, round, rejected, packed, wrote, writes,
                       duplicated, payloads, cursor, incoming>>
Block == /\ duplicated /\ (NeedSeed => seedSent) /\ cursor < P
         /\ cursor = root \/ (cursor # root /\ Send(cursor) = Receive(cursor))
         /\ payloads' = IF cursor = root THEN payloads ELSE payloads \cup {cursor}
         /\ outcome' = [outcome EXCEPT ![cursor] = IF cursor = root THEN @ ELSE "ok",
                                       ![root] = IF cursor + 1 = P THEN "ok" ELSE @]
         /\ cursor' = cursor + 1
         /\ wrote' = (wrote \/ Count(cursor) > 0)
         /\ writes' = IF Count(cursor) > 0 THEN writes + 1 ELSE writes
         /\ UNCHANGED <<Inputs, pc, round, rejected, packed, duplicated, seedSent, incoming>>

\* The next call on the same communicator after a rejected mixed header uses
\* a checked integer sum so that its last exchange is an Allgather.
Retry == /\ Done /\ Mixed /\ round = 1
         /\ round' = 2 /\ pc' = Uniform(1) /\ outcome' = Uniform("pending") /\ rejected' = FALSE
         /\ UNCHANGED <<Inputs, packed, wrote, writes, duplicated, seedSent, payloads, cursor, incoming>>
Finished == Done /\ (~Mixed \/ round = 2)
Next == Join \/ (\E r \in Ranks : Pack(r)) \/ Seed \/ Block \/ Retry \/ (Finished /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

CollectiveShapeAndPhaseAgreement ==
    /\ (AllWaiting => SameWire /\ \A r \in Ranks : Observe(r).phase = Phase)
    /\ ((\E r \in Ranks : AtCollective(r)) => AllWaiting)
    /\ (round = 1 /\ Mixed => \A r \in Ranks : pc[r] \in {0,1})
AlltoallvCountAgreement == AllWaiting => (Phase \in {"indices", "values"} =>
    \A s,d \in Ranks : Sent(s,d) = Expected(d,s))
OutcomeAgreement ==
    /\ (Done => \A r \in Ranks :
            outcome[r] = IF ~rejected THEN "ok" ELSE
                IF r = root /\ fault.at \in {"allocation", "mixedFailure"} THEN "allocErr" ELSE "err")
    /\ (Finished => (rejected <=> fault.at # "none"))
    /\ (Done /\ Mixed /\ round = 1 => rejected)
NoPayloadAfterFailure ==
    (rejected \/ fault.at # "none" \/ (round = 1 /\ Mixed)) =>
        ~duplicated /\ packed = {} /\ ~wrote /\ payloads = {} /\ ~seedSent
SuccessfulExchange == (Finished /\ ~rejected) =>
    /\ (Current(0) = "apply" => packed = Ranks /\ (wrote <=> batches > 0))
    /\ (Current(0) = "prepare" => incoming = Transpose)
GatherP2pSafety ==
    /\ (seedSent => NeedSeed /\ duplicated)
    /\ (payloads \subseteq Ranks \ {root})
    /\ (duplicated /\ Done => payloads = Ranks \ {root} /\ seedSent = NeedSeed /\ cursor = P)
    /\ (Done /\ ~rejected /\ Current(0) = "gather" => duplicated /\ (wrote <=> nonempty # {}))
EventuallyAllDone == <>Finished

-----------------------------------------------------------------------------
(* Refinement mapping to Spec/CollectiveOperationContract.tla *)
(* Preflight completion and per-rank data-plane work are projected directly
   from protocol control/data state, never reverse-inferred from `outcome`. *)

AbsPreflightDone ==
    \/ rejected
    \/ duplicated
    \/ (Current(0) = "apply" /\ \A r \in Ranks : pc[r] >= Len(Trace(r)))
    \/ (Current(0) \in {"prepare", "sum"} /\ \A r \in Ranks : pc[r] > Len(Trace(r)))

AbsPayloadActive ==
    duplicated \/ packed # {} \/ wrote \/ writes > 0 \/ payloads # {} \/ seedSent

AbsWorkDone ==
    [r \in Ranks |->
        IF rejected THEN FALSE
        ELSE IF Current(r) = "gather" THEN
            IF r = root THEN
                duplicated /\ cursor = P /\ payloads = Ranks \ {root} /\ (NeedSeed => seedSent)
            ELSE
                duplicated /\ r \in payloads
        ELSE IF Current(r) = "apply" THEN
            packed = Ranks /\ pc[r] > Len(Trace(r))
        ELSE
            pc[r] > Len(Trace(r))]

AbsRankOutcome ==
    [r \in Ranks |->
        IF outcome[r] = "pending" THEN "Pending"
        ELSE IF outcome[r] = "ok" THEN "Ok"
        ELSE "Err"]

Contract ==
    INSTANCE CollectiveOperationContract WITH
        Ranks         <- Ranks,
        callEpoch     <- round,
        preflightDone <- AbsPreflightDone,
        rejected      <- rejected,
        payloadActive <- AbsPayloadActive,
        workDone      <- AbsWorkDone,
        writeCount    <- writes,
        rankOutcome   <- AbsRankOutcome

AbstractSpec == Contract!Spec

(* Reachability witnesses (used as negated invariants in witness configs) *)
NotReachedOkCommit == ~(Finished /\ ~rejected)
NotReachedRetrySuccess == ~(round = 2 /\ Done /\ ~rejected)
=============================================================================
