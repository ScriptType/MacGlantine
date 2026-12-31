\* SPDX-License-Identifier: GPL-3.0-or-later
\* When several outputs alias one place, merge only the outputs still entitled to write at acceptance.
---- MODULE AliasedOutputs ----

EXTENDS Integers, FiniteSets
CONSTANTS N, MaxSt, Form
VARIABLES hold, mem, truth, px, snap, hit, ph, i, nst, start, bad
vars == <<hold, mem, truth, px, snap, hit, ph, i, nst, start, bad>>
O == 1..N
MaxOf(S) == CHOOSE x \in S : \A y \in S : y <= x
Init == hold = {0} /\ mem = 1 /\ truth = 1 /\ px = [o \in O |-> 0] /\ snap = [o \in O |-> 0] /\ hit = {} /\ ph = "take" /\ i = 1 /\ nst = 0 /\ start = 1 /\ bad = FALSE
Store == nst < MaxSt /\ ph # "done" /\ nst' = nst + 1 /\ truth' = truth + 10 /\ mem' = truth + 10 /\ hold' = {0} /\ UNCHANGED <<px, snap, hit, ph, i, start, bad>>
Take == ph = "take" /\ px' = [px EXCEPT ![i] = IF i \in hold THEN @ ELSE IF 0 \in hold THEN mem ELSE px[CHOOSE h \in hold : TRUE]] /\ hold' = hold \cup {i} /\ (IF i = N THEN ph' = "snap" /\ i' = 1 ELSE i' = i + 1 /\ ph' = ph) /\ UNCHANGED <<mem, truth, snap, hit, nst, start, bad>>
Snap == ph = "snap" /\ snap' = px /\ ph' = "write" /\ UNCHANGED <<hold, mem, truth, px, hit, i, nst, start, bad>>

Write == ph = "write" /\ \E H \in SUBSET O : hit' = H /\ (\E E \in (IF Form = "same" THEN SUBSET H ELSE {{}}) : px' = [o \in O |-> IF o \in H \ E THEN 500 + o ELSE px[o]]) /\ ph' = "accept" /\ UNCHANGED <<hold, mem, truth, snap, i, nst, start, bad>>

Accept == /\ ph = "accept" /\ ph' = "done"
          /\ LET M == hold \cap O
                 seen(o) == px[o] # (IF Form = "one-shot" THEN snap[1] ELSE snap[o])
                 C == {o \in (IF Form = "skip" THEN O ELSE M) : seen(o)}
                 last == IF Form = "all" THEN N ELSE MaxOf(M)
                 to == IF Form \in {"last", "all"} \/ C = {} THEN px[last] ELSE px[MaxOf(C)]
                 want == IF M \cap hit # {} THEN px[MaxOf(M \cap hit)] ELSE truth IN
             IF M = {} /\ Form # "all" THEN bad' = (mem # truth) /\ UNCHANGED <<hold, px>>
             ELSE /\ hold' = {last} /\ px' = [px EXCEPT ![last] = to] /\ bad' = (to # want)
          /\ UNCHANGED <<mem, truth, snap, hit, i, nst, start>>
Next == Store \/ Take \/ Snap \/ Write \/ Accept
Spec == Init /\ [][Next]_vars
Right == ~bad
=============================================================================
