\* SPDX-License-Identifier: GPL-3.0-or-later
\* Each live view and pending save must keep its page closed until its obligation is released exactly once.
---- MODULE PageObligations ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxOp, MaxSt, Saves, Bad
VARIABLES n, mem, px, truth, view, cr, st, val, due, has, cnt, gen, sg, mid, nop, nst, err
vars == <<n, mem, px, truth, view, cr, st, val, due, has, cnt, gen, sg, mid, nop, nst, err>>
Bd(x) == x \in Bad
Init == n = 1 /\ mem = 1 /\ px = 0 /\ truth = 1 /\ view = "out" /\ cr = FALSE /\ st = [s \in Saves |-> "none"] /\ val = [s \in Saves |-> 0] /\ due = {} /\ has = {} /\ cnt = 0 /\ gen = 0 /\ sg = [s \in Saves |-> 0] /\ mid = FALSE /\ nop = 0 /\ nst = 0 /\ err = ""
Open == cnt = 0
Rec == ~mid /\ nop < MaxOp /\ nop' = nop + 1

Close == cr' = TRUE /\ cnt' = (IF cr THEN cnt ELSE cnt + 1)
Use == Rec /\ view = "out" /\ view' = "both" /\ px' = mem /\ Close /\ due = {} /\ UNCHANGED <<n, mem, truth, st, val, due, has, gen, sg, mid, nst, err>>
Draw == Rec /\ n' = n + 1 /\ truth' = n + 1 /\ px' = n + 1 /\ view' = "sole" /\ Close /\ UNCHANGED <<mem, st, val, due, has, gen, sg, mid, nst, err>>
Free(s) == st[s] = "none"
Record(s) == st' = [st EXCEPT ![s] = "rec"] /\ val' = [val EXCEPT ![s] = px] /\ due' = due \cup {s} /\ has' = has \cup {s} /\ sg' = [sg EXCEPT ![s] = gen]
Save == Rec /\ view = "sole" /\ (\A s \in due : val[s] < px) /\ \E s \in Saves : Free(s) /\ Record(s) /\ cnt' = cnt + 1 /\ UNCHANGED <<n, mem, px, truth, view, cr, gen, mid, nst, err>>

Leave == Rec /\ view # "out" /\ (IF view = "both" \/ \E s \in due : val[s] = px THEN view' = "out" /\ cr' = FALSE /\ cnt' = cnt - 1 /\ UNCHANGED <<st, val, due, has, sg, mid>>
            ELSE \E s \in Saves : Free(s) /\ IF Bd("leave-first") THEN mid' = TRUE /\ cr' = FALSE /\ cnt' = cnt - 1 /\ UNCHANGED <<view, st, val, due, has, sg>> ELSE Record(s) /\ view' = "out" /\ cr' = FALSE /\ cnt' = cnt /\ mid' = mid)
  /\ UNCHANGED <<n, mem, px, truth, gen, nst, err>>
Leave2 == mid /\ mid' = FALSE /\ (IF view = "sole" THEN \E s \in Saves : Free(s) /\ Record(s) /\ cnt' = cnt + 1 /\ view' = "out" ELSE view' = "out" /\ UNCHANGED <<st, val, due, has, sg, cnt>>) /\ UNCHANGED <<n, mem, px, truth, cr, gen, nop, nst, err>>
Chip == \E s \in Saves : st[s] = "rec" /\ st' = [st EXCEPT ![s] = "taken"] /\ (IF Bd("end-early") /\ s \in has THEN has' = has \ {s} /\ cnt' = cnt - 1 ELSE UNCHANGED <<has, cnt>>) /\ UNCHANGED <<n, mem, px, truth, view, cr, val, due, gen, sg, mid, nop, nst, err>>
Land == \E s \in Saves : st[s] = "taken" /\ st' = [st EXCEPT ![s] = "landed"] /\ (IF s \in due THEN mem' = val[s] /\ due' = {x \in due : val[x] > val[s]} /\ view' = (IF view = "sole" /\ val[s] = px THEN "both" ELSE view) /\ err' = (IF err # "" THEN err ELSE IF sg[s] # gen THEN "foreign" ELSE IF val[s] < mem THEN "back" ELSE "") ELSE UNCHANGED <<mem, due, view, err>>) /\ UNCHANGED <<n, px, truth, cr, val, has, cnt, gen, sg, mid, nop, nst>>
End == \E s \in Saves : st[s] = "landed" /\ st' = [st EXCEPT ![s] = "none"] /\ (IF s \in has \/ Bd("back-twice") THEN has' = has \ {s} /\ cnt' = cnt - 1 ELSE UNCHANGED <<has, cnt>>) /\ UNCHANGED <<n, mem, px, truth, view, cr, val, due, gen, sg, mid, nop, nst, err>>
Store == nst < MaxSt /\ nst' = nst + 1 /\ n' = n + 1 /\ mem' = n + 1 /\ truth' = n + 1 /\ (IF Open THEN UNCHANGED <<view, due, cr, cnt>> ELSE view' = "out" /\ due' = {} /\ cr' = FALSE /\ cnt' = (IF cr THEN cnt - 1 ELSE cnt)) /\ UNCHANGED <<px, st, val, has, gen, sg, mid, nop, err>>

Struck == IF Bd("taken-only") THEN {s \in Saves : st[s] = "taken"} ELSE Saves
Strike(all) == LET X == IF all THEN Struck ELSE {} IN due' = due \ X /\ has' = has \ X /\ view' = "out" /\ cr' = FALSE /\ cnt' = cnt - (IF cr THEN 1 ELSE 0) - (IF Bd("forced-keeps") THEN 0 ELSE Cardinality(has \cap X))
Forced == nst < MaxSt /\ ~Open /\ nst' = nst + 1 /\ Strike(TRUE) /\ n' = n + 1 /\ mem' = n + 1 /\ truth' = n + 1 /\ UNCHANGED <<px, st, val, gen, sg, mid, nop, err>>
Given == gen = 0 /\ gen' = 1 /\ Strike(~Bd("given-late")) /\ n' = n + 1 /\ mem' = n + 1 /\ truth' = n + 1 /\ UNCHANGED <<px, st, val, sg, mid, nop, nst, err>>
Next == Use \/ Draw \/ Save \/ Leave \/ Leave2 \/ Chip \/ Land \/ End \/ Store \/ Forced \/ Given
Spec == Init /\ [][Next]_vars
Right == err = ""
OpenPlain == Open => view = "out" /\ due = {}
Exact == cnt = Cardinality(has) + (IF cr THEN 1 ELSE 0)
NoLeak == ((\A s \in Saves : st[s] = "none") /\ view = "out" /\ ~mid) => cnt = 0
SeenRest == ~(gen = 1 /\ nst > 0 /\ \E s \in Saves : st[s] = "taken" /\ s \notin has)
SeenTwo == ~(view = "out" /\ Cardinality(has) = 2 /\ due # {})
===============================================================================
