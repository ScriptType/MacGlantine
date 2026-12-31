\* SPDX-License-Identifier: GPL-3.0-or-later
\* A partial draw may skip the ownership update only while its range is proved exclusive.
---- MODULE ExclusiveRange ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxOp, MaxSt, Bad
VARIABLES hold, due, mem, truth, px, sv, sav, num, st, rec, kept, nop, nst, err
vars == <<hold, due, mem, truth, px, sv, sav, num, st, rec, kept, nop, nst, err>>
V == 1
W == 2
SV == 3
Bd(x) == x \in Bad
Init == hold = {0} /\ due = FALSE /\ mem = 1 /\ truth = 1 /\ px = [v \in {V, W} |-> 0] /\ sv = 0 /\ sav = FALSE /\ num = 0 /\ st = "idle" /\ rec = [pc |-> "idle", n |-> 0] /\ kept = -1 /\ nop = 0 /\ nst = 0 /\ err = ""
Sole(h) == h = {V}

Rises(h2) == IF (Sole(hold) \/ (~Bd("from-sole-only") /\ h2 # hold)) /\ ~Sole(h2) /\ (V \notin h2 \/ ("losses-only" \notin Bad)) THEN num + 1 ELSE num
Op == rec.pc = "idle" /\ nop < MaxOp /\ nop' = nop + 1
From(h) == IF 0 \in h THEN 0 ELSE IF V \in h THEN V ELSE IF W \in h THEN W ELSE SV
Val(x) == IF x = 0 THEN mem ELSE IF x = SV THEN sv ELSE px[x]
Take == Op /\ \E v \in {V, W} : v \notin hold /\ hold' = hold \cup {v} /\ px' = [px EXCEPT ![v] = Val(From(hold))] /\ num' = Rises(hold') /\ UNCHANGED <<due, mem, truth, sv, sav, st, rec, kept, nst, err>>
Draw == Op /\ \E v \in {V, W} : v \in hold /\ hold' = {v} /\ truth' = truth + 1 /\ px' = [px EXCEPT ![v] = truth + 1] /\ num' = Rises(hold') /\ UNCHANGED <<due, mem, sv, sav, st, rec, kept, nst, err>>
Save == Op /\ ~sav /\ 0 \notin hold /\ \E v \in {V, W} : v \in hold /\ hold' = hold \cup {SV} /\ due' = TRUE /\ sav' = TRUE /\ sv' = px[v] /\ num' = Rises(hold') /\ UNCHANGED <<mem, truth, px, st, rec, kept, nst, err>>

Forget == rec.pc = "idle" /\ \E x \in {W, SV} : x \in hold /\ hold \ {x} # {} /\ hold' = hold \ {x} /\ UNCHANGED <<due, mem, truth, px, sv, sav, num, st, rec, kept, nop, nst, err>>
Land == sav /\ sav' = FALSE /\ due' = FALSE /\ mem' = (IF due THEN sv ELSE mem) /\ hold' = (hold \ {SV}) \cup (IF due /\ SV \in hold THEN {0} ELSE {}) /\ num' = Rises(hold') /\ err' = (IF err = "" /\ due /\ sv < mem THEN "back" ELSE err) /\ UNCHANGED <<truth, px, sv, st, rec, kept, nop, nst>>

Bits == st = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ truth' = truth + 1 /\ mem' = truth + 1 /\ hold' = {0} /\ due' = FALSE /\ st' = "number" /\ UNCHANGED <<px, sv, sav, num, rec, kept, nop, err>>
Number == st = "number" /\ st' = "over" /\ num' = (IF Bd("store-silent") THEN num ELSE num + 1) /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, rec, kept, nop, nst, err>>
Over == st = "over" /\ st' = "idle" /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, num, rec, kept, nop, nst, err>>

Ask == Op /\ rec' = [pc |-> "look", n |-> num] /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, num, st, kept, nst, err>>
Look == rec.pc = "look" /\ rec' = [rec EXCEPT !.pc = IF Bd("n-late") THEN "late" ELSE "idle"] /\ kept' = (IF (Sole(hold) \/ (Bd("held-only") /\ V \in hold)) /\ (~due \/ ~Bd("asks-due")) THEN (IF Bd("n-late") THEN -2 ELSE rec.n) ELSE -1) /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, num, st, nop, nst, err>>
Late == rec.pc = "late" /\ rec' = [rec EXCEPT !.pc = "idle"] /\ kept' = (IF kept = -2 THEN num ELSE kept) /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, num, st, nop, nst, err>>

Quiet == Op /\ kept = num /\ rec' = [pc |-> "quiet", n |-> truth] /\ err' = (IF err = "" /\ st = "idle" /\ V \notin hold THEN "old" ELSE err) /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, num, st, kept, nst>>
Accept == rec.pc = "quiet" /\ rec' = [pc |-> "idle", n |-> 0] /\ (IF V \in hold THEN truth' = truth + 1 /\ px' = [px EXCEPT ![V] = truth + 1] ELSE truth' = truth /\ px' = [px EXCEPT ![V] = 0]) /\ UNCHANGED <<hold, due, mem, sv, sav, num, st, kept, nop, nst, err>>
Next == Take \/ Draw \/ Save \/ Forget \/ Land \/ Bits \/ Number \/ Over \/ Ask \/ Look \/ Late \/ Quiet \/ Accept
Spec == Init /\ [][Next]_vars
Right == err = ""
Holders == \A h \in hold : Val(h) = truth
SeenQuiet == ~(rec.pc = "quiet" /\ nst > 0)
SeenRace == ~(rec.pc = "quiet" /\ V \notin hold)
SeenDue == ~(hold = {V} /\ due)
=============================================================================
