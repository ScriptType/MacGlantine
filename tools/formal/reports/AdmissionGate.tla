\* SPDX-License-Identifier: GPL-3.0-or-later
\* Once admission collides with a report, new reservations must not postpone it indefinitely.
---- MODULE AdmissionGate ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS H, MaxA, MaxH, MaxL, Bad
VARIABLES word, tick, acc, memo, bump, old, lk, hp, hs, was, ap, at, mine, na, nh, nl, lp, l, saw, slp, gate, col
vars == <<word, tick, acc, memo, bump, old, lk, hp, hs, was, ap, at, mine, na, nh, nl, lp, l, saw, slp, gate, col>>
Bd(x) == x \in Bad
P == {1, 2}
Init == word = [p \in P |-> "free"] /\ tick = FALSE /\ acc = FALSE /\ memo = 0 - 1 /\ bump = 0 /\ old = [h \in H |-> 0] /\ lk = "" /\ hp = [h \in H |-> 0] /\ hs = [h \in H |-> "idle"] /\ was = [h \in H |-> ""] /\ ap = "idle" /\ at = 1 /\ mine = {} /\ na = 0 /\ nh = 0 /\ nl = 0 /\ lp = "idle" /\ l = 0 /\ saw = FALSE /\ slp = 0 /\ gate = FALSE /\ col = 0
G == UNCHANGED <<gate, col>>
UA == UNCHANGED <<tick, acc, memo, ap, at, mine, na>> /\ G
UH == UNCHANGED <<old, hp, hs, was, nh>>
UL == UNCHANGED <<bump, nl, lp, l, saw>>
On(p) == word[p] = "arm"
Begin(h, p) == hs[h] = "idle" /\ nh < MaxH /\ nh' = nh + 1 /\ hp' = [hp EXCEPT ![h] = p] /\ hs' = [hs EXCEPT ![h] = IF gate /\ ~Bd("no-gate") THEN "slow" ELSE "try"] /\ UNCHANGED <<word, old, was, lk, slp>> /\ UA /\ UL
Try(h) == hs[h] = "try" /\ (IF word[hp[h]] = "free" THEN word' = [word EXCEPT ![hp[h]] = "rep"] /\ hs' = [hs EXCEPT ![h] = "in"] ELSE word' = word /\ hs' = [hs EXCEPT ![h] = "slow"]) /\ UNCHANGED <<old, hp, was, nh, lk, slp>> /\ UA /\ UL
Out(h) == hs[h] = "in" /\ hs' = [hs EXCEPT ![h] = "free"] /\ was' = [was EXCEPT ![h] = IF Bd("wake-guess") THEN word[hp[h]] ELSE ""] /\ word' = (IF Bd("free-early") THEN word ELSE word) /\ UNCHANGED <<old, hp, nh, lk, slp>> /\ UA /\ UL
Early(h) == Bd("free-early") /\ hs[h] = "in" /\ word[hp[h]] \in {"rep", "repw"} /\ word' = [word EXCEPT ![hp[h]] = "free"] /\ slp' = 0 /\ UNCHANGED <<old, hp, hs, was, nh, lk>> /\ UA /\ UL
Free(h) == hs[h] = "free" /\ was' = [was EXCEPT ![h] = IF Bd("wake-guess") THEN was[h] ELSE word[hp[h]]] /\ word' = (IF word[hp[h]] \in {"rep", "repw"} THEN [word EXCEPT ![hp[h]] = "free"] ELSE word) /\ hs' = [hs EXCEPT ![h] = "wake"] /\ UNCHANGED <<old, hp, nh, lk, slp>> /\ UA /\ UL
Wake(h) == hs[h] = "wake" /\ hs' = [hs EXCEPT ![h] = "idle"] /\ slp' = (IF was[h] = "repw" /\ ~Bd("no-wake") /\ slp = hp[h] THEN 0 ELSE slp) /\ UNCHANGED <<word, old, hp, was, nh, lk>> /\ UA /\ UL
Slow(h) == hs[h] = "slow" /\ lk = "" /\ ~On(hp[h]) /\ old' = [old EXCEPT ![h] = hp[h]] /\ hs' = [hs EXCEPT ![h] = "in-old"] /\ UNCHANGED <<word, hp, was, nh, lk, slp>> /\ UA /\ UL
SlowOut(h) == hs[h] = "in-old" /\ lk = "" /\ old' = [old EXCEPT ![h] = 0] /\ hs' = [hs EXCEPT ![h] = "idle"] /\ UNCHANGED <<word, hp, was, nh, lk, slp>> /\ UA /\ UL

Ask == ap = "idle" /\ na < MaxA /\ ~tick /\ na' = na + 1 /\ tick' = ~Bd("stamp-late") /\ ap' = "known" /\ UNCHANGED <<word, acc, memo, at, mine, lk, slp>> /\ UH /\ UL /\ G
OldAny == \E h \in H : old[h] # 0
Known == ap = "known" /\ (IF (\A p \in P : On(p)) /\ memo = bump /\ ~OldAny THEN ap' = (IF Bd("stamp-late") THEN "stamp" ELSE "idle") /\ acc' = ~Bd("stamp-late") ELSE ap' = "lock" /\ acc' = acc) /\ UNCHANGED <<word, tick, memo, at, mine, na, lk, slp>> /\ UH /\ UL /\ G
StampLate == ap = "stamp" /\ tick' = TRUE /\ acc' = TRUE /\ ap' = "idle" /\ UNCHANGED <<word, memo, at, mine, na, lk, slp>> /\ UH /\ UL /\ G
Lock == ap = "lock" /\ lk = "" /\ ~OldAny /\ lk' = "a" /\ at' = 1 /\ mine' = {} /\ tick' = TRUE /\ ap' = "page" /\ UNCHANGED <<word, acc, memo, na, slp>> /\ UH /\ UL /\ G
Page == /\ ap = "page" /\ at \in P
        /\ IF On(at) THEN at' = at + 1 /\ UNCHANGED <<word, mine, ap, lk>>
           ELSE IF word[at] = "free" \/ Bd("blind") THEN word' = [word EXCEPT ![at] = "arm"] /\ mine' = mine \cup {at} /\ at' = at + 1 /\ UNCHANGED <<ap, lk>>
           ELSE IF Bd("no-undo-go") THEN at' = at + 1 /\ UNCHANGED <<word, mine, ap, lk>>
           ELSE word' = [p \in P |-> IF p \in mine THEN "free" ELSE word[p]] /\ mine' = {} /\ at' = at /\ ap' = "mark" /\ lk' = ""
        /\ (IF lk' = "" THEN gate' = TRUE /\ col' = col + 1 ELSE G)
        /\ UNCHANGED <<tick, acc, memo, na, slp>> /\ UH /\ UL
Pass == ap = "page" /\ at = 3 /\ acc' = TRUE /\ memo' = bump /\ ap' = "idle" /\ lk' = "" /\ mine' = {} /\ UNCHANGED <<word, tick, at, na, slp>> /\ UH /\ UL /\ gate' = (gate /\ Bd("gate-stays")) /\ col' = 0
Mark == ap = "mark" /\ (IF word[at] \in {"rep", "repw"} THEN word' = (IF Bd("no-mark") THEN word ELSE [word EXCEPT ![at] = "repw"]) /\ ap' = "sleep" ELSE word' = word /\ ap' = "lock") /\ UNCHANGED <<tick, acc, memo, at, mine, na, lk, slp>> /\ UH /\ UL /\ G
Sleep == ap = "sleep" /\ (IF word[at] = (IF Bd("no-mark") THEN "rep" ELSE "repw") THEN slp' = at /\ ap' = "asleep" ELSE slp' = slp /\ ap' = "lock") /\ UNCHANGED <<word, tick, acc, memo, at, mine, na, lk>> /\ UH /\ UL /\ G
Up == ap = "asleep" /\ slp = 0 /\ ap' = "sleep" /\ UNCHANGED <<word, tick, acc, memo, at, mine, na, lk, slp>> /\ UH /\ UL /\ G
Done == acc /\ acc' = FALSE /\ tick' = FALSE /\ UNCHANGED <<word, memo, ap, at, mine, na, lk, slp>> /\ UH /\ UL /\ G

LBegin(p) == lp = "idle" /\ nl < MaxL /\ lk = "" /\ On(p) /\ lk' = "l" /\ nl' = nl + 1 /\ l' = p /\ lp' = "bump" /\ UNCHANGED <<word, bump, saw, slp>> /\ UH /\ UA
Bump == lp = "bump" /\ bump' = bump + 1 /\ lp' = "ticks" /\ word' = (IF Bd("zero-early") THEN [word EXCEPT ![l] = "free"] ELSE word) /\ UNCHANGED <<nl, l, saw, lk, slp>> /\ UH /\ UA
Ticks == lp = "ticks" /\ saw' = tick /\ lp' = "down" /\ UNCHANGED <<word, bump, nl, l, lk, slp>> /\ UH /\ UA
Down == lp = "down" /\ word' = (IF saw \/ Bd("zero-early") THEN word ELSE [word EXCEPT ![l] = "free"]) /\ lk' = "" /\ lp' = "idle" /\ UNCHANGED <<bump, nl, l, saw, slp>> /\ UH /\ UA
Next == Ask \/ Known \/ StampLate \/ Lock \/ Page \/ Pass \/ Mark \/ Sleep \/ Up \/ Done \/ Bump \/ Ticks \/ Down \/ (\E p \in P : LBegin(p)) \/ (\E h \in H : Out(h) \/ Early(h) \/ Try(h) \/ Free(h) \/ Wake(h) \/ Slow(h) \/ SlowOut(h) \/ (\E p \in P : Begin(h, p)))
Spec == Init /\ [][Next]_vars
Good == ~(acc /\ \E h \in H : hs[h] \in {"in", "in-old"})
NotStuck == (ap = "asleep" /\ slp # 0) => \E h \in H : hs[h] # "idle"
Whole == (ap = "idle" /\ acc) => \A p \in P : On(p)
Few == col <= Cardinality(H) + 1
GateDown == ap = "idle" => ~gate
SeenMany == col < 2
SeenBack == ~(ap = "mark" /\ at = 2)
SeenSleep == ap # "asleep"
SeenTwo == ~(\E h, g \in H : h # g /\ hs[h] = "in" /\ hs[g] = "in-old" /\ hp[h] = hp[g])
===============================================================================
