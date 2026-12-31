\* SPDX-License-Identifier: GPL-3.0-or-later
\* A held release or reduction must not overwrite a new owner of the page.
---- MODULE DelayedWord ----

EXTENDS Integers, TLC
CONSTANTS Kind, MaxStore, Bad
VARIABLES mem, own, packet, entry, due, ticket, count, st, seen, stores, struck, parked, foreign, lost
vars == <<mem, own, packet, entry, due, ticket, count, st, seen, stores, struck, parked, foreign, lost>>
Bd(b) == b \in Bad
Init == mem = 0 /\ own = 0 /\ packet = FALSE /\ entry = FALSE /\ due = FALSE /\ ticket = FALSE /\ count = 0 /\ st = "none" /\ seen = [ticket |-> FALSE, due |-> FALSE] /\ stores = 0 /\ struck = FALSE /\ parked = FALSE /\ foreign = FALSE /\ lost = FALSE
Packet == ~packet /\ own = 0 /\ packet' = TRUE /\ entry' = TRUE /\ due' = TRUE /\ ticket' = TRUE /\ count' = 1 /\ st' = "held" /\ UNCHANGED <<mem, own, seen, stores, struck, parked, foreign, lost>>
Free == st \notin {"look", "write"} \/ (Bd("no-stripe") /\ st = "write")
Store(v) == own = 0 /\ stores < MaxStore /\ Free /\ mem' = v /\ stores' = stores + 1 /\ due' = FALSE /\ struck' = (struck \/ due) /\ UNCHANGED <<own, packet, entry, ticket, count, st, seen, parked, foreign, lost>>
Given == own = 0 /\ Free /\ own' = 1 /\ due' = FALSE /\ ticket' = FALSE /\ count' = (IF ticket /\ ~Bd("count-left") THEN 0 ELSE count) /\ UNCHANGED <<mem, packet, entry, st, seen, stores, struck, parked, foreign, lost>>
Other == own = 1 /\ Free /\ own' = 2 /\ mem' = 5 /\ UNCHANGED <<packet, entry, due, ticket, count, st, seen, stores, struck, parked, foreign, lost>>
Park == entry /\ ~parked /\ parked' = TRUE /\ UNCHANGED <<mem, own, packet, entry, due, ticket, count, st, seen, stores, struck, foreign, lost>>
Begin == st = "held" /\ st' = "look" /\ UNCHANGED <<mem, own, packet, entry, due, ticket, count, seen, stores, struck, parked, foreign, lost>>
Look == st = "look" /\ st' = "write" /\ seen' = [ticket |-> ticket, due |-> due] /\ UNCHANGED <<mem, own, packet, entry, due, ticket, count, stores, struck, parked, foreign, lost>>
Writes == IF Kind = "release" THEN seen.due ELSE Bd("write-any") \/ (IF Bd("due-only") THEN seen.due ELSE seen.ticket)
Write == /\ st = "write" /\ st' = "end" /\ mem' = (IF ~Writes THEN mem ELSE IF Kind = "release" THEN 20 ELSE mem + 10) /\ foreign' = (Writes /\ own # 0) /\ lost' = (Kind = "reduce" /\ own = 0 /\ ~Writes)
         /\ due' = FALSE /\ UNCHANGED <<own, packet, entry, ticket, count, seen, stores, struck, parked>>
End == /\ st = "end" /\ st' = "over" /\ ticket' = FALSE /\ count' = (IF ticket THEN 0 ELSE count)
       /\ (IF Bd("no-wake") /\ ~Writes THEN UNCHANGED <<entry, parked>> ELSE entry' = FALSE /\ parked' = FALSE) /\ UNCHANGED <<mem, own, packet, due, seen, stores, struck, foreign, lost>>
Next == Packet \/ Given \/ Other \/ Park \/ Begin \/ Look \/ Write \/ End \/ (\E v \in {1, 2} : Store(v))
Spec == Init /\ [][Next]_vars
Foreign == ~foreign
Kept == ~lost
Waits == st = "over" => ~parked /\ ~entry /\ count = 0
SeenGiven == ~(st = "over" /\ own = 2 /\ mem = 5)
SeenOver == ~(st = "over" /\ own = 0 /\ struck /\ mem = 11)
===============================================================================
