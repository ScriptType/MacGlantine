\* SPDX-License-Identifier: GPL-3.0-or-later
\* Reinstall lost protections and acknowledge them on the cores before relying on a direct-memory lease.
---- MODULE RestoreProtection ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxRep, MaxAck, Ackers, Bad
VARIABLES rep, revd, taken, inst, heard, flag, owned, rv, ack, a, n, err
vars == <<rep, revd, taken, inst, heard, flag, owned, rv, ack, a, n, err>>
Runs(k) == {<<k, 1>>, <<k, 2>>}
None == "none"
Init == rep = 0 /\ revd = 0 /\ taken = 0 /\ inst = {} /\ heard = {} /\ flag = FALSE /\ owned = None /\ rv = "idle" /\ ack = {} /\ a = [t \in Ackers |-> [pc |-> "idle", from |-> 0]] /\ n = 0 /\ err = ""
Report == rep < MaxRep /\ rep' = rep + 1 /\ UNCHANGED <<revd, taken, inst, heard, flag, owned, rv, ack, a, n, err>>
Pending == UNION {Runs(k) : k \in 1..taken}

Begin(w) == owned = None /\ rv = "idle" /\ owned' = w /\ taken' = rep /\ rv' = (IF rep = revd THEN "end" ELSE "pre") /\ revd' = (IF "revised-first" \in Bad THEN rep ELSE revd)
RecBegin == rep # revd /\ Begin("rec") /\ UNCHANGED <<rep, inst, heard, flag, ack, a, n, err>>
Step == /\ rv \in {"pre", "one", "two", "flag", "end"}
        /\ rv' = (CASE rv = "pre" -> "one" [] rv = "one" -> "two" [] rv = "two" -> "flag" [] rv = "flag" -> "end" [] OTHER -> "idle")
        /\ inst' = (CASE rv = "one" -> inst \cup {r \in Pending : r[2] = 1} [] rv = "two" -> inst \cup Pending [] OTHER -> inst)
        /\ flag' = (flag \/ (CASE "early-only" \in Bad -> rv = "pre" [] "between" \in Bad -> rv = "one" [] OTHER -> rv = "flag"))
        /\ revd' = (IF rv = "end" THEN taken ELSE revd) /\ owned' = (IF rv = "end" THEN None ELSE owned)
        /\ UNCHANGED <<rep, taken, heard, ack, a, n, err>>
Go(t, pc) == a' = [a EXCEPT ![t].pc = pc]
Enter(t) == a[t].pc = "idle" /\ n < MaxAck /\ (ack = {} \/ "no-turn" \in Bad) /\ ack' = ack \cup {t} /\ n' = n + 1 /\ a' = [a EXCEPT ![t] = [pc |-> "ask", from |-> rep]] /\ UNCHANGED <<rep, revd, taken, inst, heard, flag, owned, rv, err>>
Ask(t) == a[t].pc = "ask" /\ Go(t, IF revd = rep \/ "no-wait" \in Bad THEN "take" ELSE "wait") /\ UNCHANGED <<rep, revd, taken, inst, heard, flag, owned, rv, ack, n, err>>
Wait(t) == a[t].pc = "wait" /\ Begin(t) /\ Go(t, "revise") /\ UNCHANGED <<rep, inst, heard, flag, ack, n, err>>
Revised(t) == a[t].pc = "revise" /\ owned # t /\ Go(t, "take") /\ UNCHANGED <<rep, revd, taken, inst, heard, flag, owned, rv, ack, n, err>>
Take(t) == a[t].pc = "take" /\ flag' = FALSE /\ Go(t, IF flag THEN "tell" ELSE "submit") /\ UNCHANGED <<rep, revd, taken, inst, heard, owned, rv, ack, n, err>>
Tell(t) == a[t].pc = "tell" /\ heard' = heard \cup inst /\ Go(t, "submit") /\ UNCHANGED <<rep, revd, taken, inst, flag, owned, rv, ack, n, err>>
Submit(t) == a[t].pc = "submit" /\ err' = (IF UNION {Runs(k) : k \in 1..a[t].from} \subseteq heard THEN err ELSE "unheard") /\ Go(t, "idle") /\ ack' = ack \ {t} /\ UNCHANGED <<rep, revd, taken, inst, heard, flag, owned, rv, n>>
Next == Report \/ RecBegin \/ Step \/ \E t \in Ackers : Enter(t) \/ Ask(t) \/ Wait(t) \/ Revised(t) \/ Take(t) \/ Tell(t) \/ Submit(t)
Spec == Init /\ [][Next]_vars
Right == err = ""
End == (rv = "idle" /\ ack = {} /\ ~flag) => inst \subseteq heard
SeenTwo == ~(\E t \in Ackers : a[t].pc = "wait" /\ owned = "rec")
=============================================================================
