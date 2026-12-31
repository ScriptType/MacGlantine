\* SPDX-License-Identifier: GPL-3.0-or-later
\* A save ticket must identify the original backing and copy only bytes still owed there.
---- MODULE WriteBackTicket ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxOp, MaxSt, MaxMap, MaxRef, MaxGive, NSave, Bad
VARIABLES n, map, vp, mem, truth, px, hold, due, bit, sv, l, fen, mid, nop, nst, nmap, nref, ngive, err
vars == <<n, map, vp, mem, truth, px, hold, due, bit, sv, l, fen, mid, nop, nst, nmap, nref, ngive, err>>
Bd(x) == x \in Bad
P == {1, 2}
M == 100
V == 200
Names == 1..NSave
Slots == {1, 2}
No == [on |-> FALSE, slot |-> 0, p |-> 1, val |-> 0, new |-> TRUE]
Idle == [pc |-> "idle", s |-> 0, p |-> 1, go |-> 0]
Init == n = 1 /\ map = 1 /\ vp = 1 /\ mem = [p \in P |-> 1] /\ truth = [p \in P |-> 1] /\ px = 0 /\ hold = [p \in P |-> {M}] /\ due = [p \in P |-> {}] /\ bit = [p \in P |-> TRUE] /\ sv = [s \in Names |-> No] /\ l = Idle
  /\ fen = [on |-> FALSE, s |-> {}, n |-> [p \in P |-> 0]] /\ mid = "" /\ nop = 0 /\ nst = 0 /\ nmap = 0 /\ nref = 0 /\ ngive = 0 /\ err = ""
Flag(e) == err' = IF err = "" THEN e ELSE err
Rec == mid = "" /\ nop < MaxOp /\ nop' = nop + 1
Striped(p) == l.pc # "idle" /\ l.p = p /\ ~Bd("no-stripe")
Val(p, h) == IF h = M THEN mem[p] ELSE IF h = V THEN px ELSE sv[h].val
FreeSlot(k) == \A s \in Names : ~(sv[s].on /\ sv[s].slot = k)
Fresh == {s \in Names : sv[s].new}
Next1 == CHOOSE s \in Fresh : \A x \in Fresh : s <= x

Room == Fresh # {} /\ \E k \in Slots : FreeSlot(k)
Take(p, f) == LET s == Next1  k == CHOOSE z \in Slots : FreeSlot(z) /\ \A y \in Slots : FreeSlot(y) => z <= y IN f = [sv EXCEPT ![s] = [on |-> TRUE, slot |-> k, p |-> p, val |-> px, new |-> FALSE]]
Use == Rec /\ V \notin hold[vp] /\ \E h \in hold[vp] : px' = Val(vp, h) /\ hold' = [hold EXCEPT ![vp] = @ \cup {V}] /\ UNCHANGED <<n, map, vp, mem, truth, due, bit, sv, l, fen, mid, nst, nmap, nref, ngive, err>>
DrawIt == n' = n + 1 /\ truth' = [truth EXCEPT ![vp] = n + 1] /\ px' = n + 1 /\ hold' = [hold EXCEPT ![vp] = {V}] /\ bit' = [bit EXCEPT ![vp] = FALSE]
Draw == (Rec \/ (Bd("between") /\ mid = "saved" /\ nop < MaxOp /\ nop' = nop + 1)) /\ DrawIt /\ UNCHANGED <<map, vp, mem, due, sv, l, fen, mid, nst, nmap, nref, ngive, err>>
Alone == hold[vp] = {V}
Fence == Rec /\ ~fen.on /\ (Alone => Room) /\ (IF Alone THEN Take(vp, sv') /\ hold' = [hold EXCEPT ![vp] = @ \cup {Next1}] /\ due' = [due EXCEPT ![vp] = @ \cup {Next1}] ELSE UNCHANGED <<sv, hold, due>>)
  /\ fen' = [on |-> TRUE, s |-> {s \in Names : sv'[s].on}, n |-> truth] /\ UNCHANGED <<n, map, vp, mem, truth, px, bit, l, mid, nst, nmap, nref, ngive, err>>

Remap1 == Rec /\ nmap < MaxMap /\ nmap' = nmap + 1 /\ (Alone => Room) /\ mid' = "saved"
  /\ (IF Bd("map-first") THEN map' = 3 - map ELSE map' = map)
  /\ LET at == IF Bd("map-first") THEN map' ELSE vp IN
     (IF Alone THEN Take(at, sv') /\ hold' = [hold EXCEPT ![vp] = IF at = vp THEN {Next1} ELSE {}] /\ due' = [due EXCEPT ![at] = @ \cup {Next1}] ELSE sv' = sv /\ due' = due /\ hold' = [hold EXCEPT ![vp] = @ \ {V}])
  /\ UNCHANGED <<n, vp, mem, truth, px, bit, l, fen, nst, nref, ngive, err>>
Remap2 == mid = "saved" /\ mid' = "" /\ map' = 3 - vp /\ vp' = 3 - vp /\ hold' = [hold EXCEPT ![vp] = @ \ {V}] /\ UNCHANGED <<n, mem, truth, px, due, bit, sv, l, fen, nop, nst, nmap, nref, ngive, err>>

Pick == l.pc = "idle" /\ \E s \in Names : sv[s].on /\ LET q == IF Bd("by-mapping") THEN map ELSE sv[s].p IN l' = [pc |-> "ask", s |-> s, p |-> q, go |-> 0] /\ UNCHANGED <<n, map, vp, mem, truth, px, hold, due, bit, sv, fen, mid, nop, nst, nmap, nref, ngive, err>>
Who == IF Bd("by-slot") THEN LET X == {s \in Names : sv[s].on /\ sv[s].slot = sv[l.s].slot} IN (IF X = {} THEN 0 ELSE CHOOSE s \in X : TRUE) ELSE l.s
Ask == l.pc = "ask" /\ l' = (IF Who # 0 /\ Who \in due[l.p] THEN [l EXCEPT !.pc = IF Bd("told-first") THEN "tell" ELSE "copy", !.go = Who] ELSE [l EXCEPT !.pc = "end"]) /\ UNCHANGED <<n, map, vp, mem, truth, px, hold, due, bit, sv, fen, mid, nop, nst, nmap, nref, ngive, err>>
Copy == l.pc = "copy" /\ mem' = [mem EXCEPT ![l.p] = sv[l.s].val] /\ Flag(IF sv[l.s].val < mem[l.p] THEN "back" ELSE "") /\ l' = [l EXCEPT !.pc = IF Bd("told-first") THEN "end" ELSE "tell"] /\ UNCHANGED <<n, map, vp, truth, px, hold, due, bit, sv, fen, mid, nop, nst, nmap, nref, ngive>>
Tell == l.pc = "tell" /\ due' = [due EXCEPT ![l.p] = {x \in @ : x > l.go}] /\ hold' = [hold EXCEPT ![l.p] = IF l.go \in @ THEN (@ \ {l.go}) \cup {M} ELSE @] /\ bit' = [bit EXCEPT ![l.p] = @ \/ l.go \in hold[l.p]] /\ l' = [l EXCEPT !.pc = IF Bd("told-first") THEN "copy" ELSE "end"] /\ UNCHANGED <<n, map, vp, mem, truth, px, sv, fen, mid, nop, nst, nmap, nref, ngive, err>>
Gone(s) == sv' = [sv EXCEPT ![s].on = FALSE] /\ hold' = [p \in P |-> hold[p] \ {s}] /\ due' = [p \in P |-> due[p] \ {s}] /\ fen' = [fen EXCEPT !.s = @ \ {s}]
End == l.pc = "end" /\ l' = Idle /\ Gone(l.s) /\ UNCHANGED <<n, map, vp, mem, truth, px, bit, mid, nop, nst, nmap, nref, ngive, err>>
Refuse == l.pc = "ask" /\ nref < MaxRef /\ nref' = nref + 1 /\ l' = Idle /\ (IF Bd("refused-ends") THEN Gone(l.s) ELSE UNCHANGED <<sv, hold, due, fen>>) /\ bit' = (IF Bd("refused-bit") THEN [bit EXCEPT ![l.p] = TRUE] ELSE bit) /\ UNCHANGED <<n, map, vp, mem, truth, px, mid, nop, nst, nmap, ngive, err>>

Drop == \E s \in Names : sv[s].on /\ (\A p \in P : s \notin due[p] /\ s \notin hold[p]) /\ (l.s = s => l.pc = "ask") /\ Gone(s) /\ UNCHANGED <<n, map, vp, mem, truth, px, bit, l, mid, nop, nst, nmap, nref, ngive, err>>
Plain(p) == n' = n + 1 /\ mem' = [mem EXCEPT ![p] = n + 1] /\ truth' = [truth EXCEPT ![p] = n + 1] /\ hold' = [hold EXCEPT ![p] = {M}] /\ due' = [due EXCEPT ![p] = {}] /\ bit' = [bit EXCEPT ![p] = TRUE]
Store == nst < MaxSt /\ nst' = nst + 1 /\ \E p \in P : ~Striped(p) /\ Plain(p) /\ UNCHANGED <<map, vp, px, sv, l, fen, mid, nop, nmap, nref, ngive, err>>
Give == ngive < MaxGive /\ ngive' = ngive + 1 /\ \E p \in P : p # map /\ p # vp /\ ~Striped(p) /\ Plain(p) /\ UNCHANGED <<map, vp, px, sv, l, fen, mid, nop, nst, nmap, nref, err>>
Signal == fen.on /\ fen.s = {} /\ fen' = [fen EXCEPT !.on = FALSE] /\ Flag(IF \E p \in P : mem[p] < fen.n[p] THEN "done" ELSE "") /\ UNCHANGED <<n, map, vp, mem, truth, px, hold, due, bit, sv, l, mid, nop, nst, nmap, nref, ngive>>
Next == Use \/ Draw \/ Fence \/ Remap1 \/ Remap2 \/ Pick \/ Ask \/ Copy \/ Tell \/ End \/ Refuse \/ Drop \/ Store \/ Give \/ Signal
Spec == Init /\ [][Next]_vars
Right == err = ""
Held == \A p \in P : hold[p] # {} /\ \A h \in hold[p] : (h = M /\ l.pc \in {"copy", "tell"} /\ l.p = p) \/ Val(p, h) = truth[p]
Bits == \A p \in P : bit[p] => M \in hold[p]
SeenOther == ~(l.pc = "tell" /\ l.p # map /\ fen.on /\ l.s \in fen.s)
SeenRetry == ~(nref > 0 /\ l.pc = "tell" /\ nst > 0)
SeenReuse == ~(l.pc = "ask" /\ ~sv[l.s].on /\ \E s \in Names : sv[s].on /\ sv[s].slot = sv[l.s].slot)
SeenDrawn == ~(l.pc = "tell" /\ hold[l.p] = {V})
===============================================================================
