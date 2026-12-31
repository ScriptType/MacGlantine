\* SPDX-License-Identifier: GPL-3.0-or-later
\* A device copy, its CPU mirror and its completion signal must agree about the bytes copied.
---- MODULE CopyMirror ----

EXTENDS Integers, FiniteSets, Sequences, TLC
CONSTANTS MaxOp, MaxSt, NSave, Opt, Bad
VARIABLES n, mem, px, truth, hold, due, sv, fen, m, nop, nst, err
N(w, v) == [w |-> w, v |-> v]
vars == <<n, mem, px, truth, hold, due, sv, fen, m, nop, nst, err>>
B == {"a", "b"}
V == 1
Sv == 11..(10 + NSave)
Bd(x) == x \in Bad
None == [on |-> FALSE, v |-> [x \in B |-> N(-1, -1)]]
Init == n = 1 /\ mem = [x \in B |-> N(1, 1)] /\ px = [x \in B |-> N(0, 0)] /\ truth = [x \in B |-> N(1, 1)] /\ hold = [x \in B |-> {0}] /\ due = [x \in B |-> <<>>] /\ sv = [s \in Sv |-> None]
  /\ fen = [on |-> FALSE, s |-> {}, n |-> [x \in B |-> N(0, 0)]] /\ m = [on |-> FALSE, c |-> N(0, 0), ok |-> FALSE] /\ nop = 0 /\ nst = 0 /\ err = ""
Flag(e) == err' = IF err = "" THEN e ELSE err
Rec == ~m.on /\ nop < MaxOp /\ nop' = nop + 1
Val(x, h) == IF h = 0 THEN mem[x] ELSE IF h = V THEN px[x] ELSE sv[h].v[x]

Got(x) == IF V \in hold[x] THEN px[x] ELSE LET h == CHOOSE y \in hold[x] : \A z \in hold[x] : y <= z IN Val(x, h)
Draw == Rec /\ \E x \in B : n' = n + 1 /\ truth' = [truth EXCEPT ![x] = N(n + 1, n + 1)] /\ px' = [px EXCEPT ![x] = N(n + 1, n + 1)] /\ hold' = [hold EXCEPT ![x] = {V}] /\ UNCHANGED <<mem, due, sv, fen, m, nst, err>>
Copy == Rec /\ n' = n + 1 /\ truth' = [truth EXCEPT !["b"] = N(n + 1, truth["a"].v)] /\ px' = [px EXCEPT !["a"] = Got("a"), !["b"] = N(n + 1, Got("a").v)] /\ hold' = [hold EXCEPT !["a"] = @ \cup {V}, !["b"] = {V}]
  /\ (IF "mirror" \in Opt THEN \E skip \in (IF "choose" \in Opt THEN BOOLEAN ELSE {FALSE}) : m' = [on |-> TRUE, c |-> N(n + 1, mem["a"].v), ok |-> (0 \in hold["a"] \/ Bd("foreign")) /\ ~skip] ELSE m' = m) /\ UNCHANGED <<mem, due, sv, fen, nst, err>>
Mirror == m.on /\ m' = [m EXCEPT !.on = FALSE] /\ LET go == m.ok /\ (Bd("blind") \/ (V \in hold["b"] /\ 0 \notin hold["b"]))  w == IF Bd("late") THEN N(m.c.w, mem["a"].v) ELSE m.c IN
  /\ (IF go THEN mem' = [mem EXCEPT !["b"] = w] /\ hold' = [hold EXCEPT !["b"] = @ \cup {0}] /\ due' = (IF Bd("keeps-due") THEN due ELSE [due EXCEPT !["b"] = <<>>]) ELSE UNCHANGED <<mem, hold, due>>)
  /\ UNCHANGED <<n, px, truth, sv, fen, nop, nst, err>>
Store == nst < MaxSt /\ nst' = nst + 1 /\ \E x \in B : n' = n + 1 /\ truth' = [truth EXCEPT ![x] = N(n + 1, n + 1)] /\ mem' = [mem EXCEPT ![x] = N(n + 1, n + 1)] /\ hold' = [hold EXCEPT ![x] = {0}] /\ due' = [due EXCEPT ![x] = <<>>] /\ UNCHANGED <<px, sv, fen, m, nop, err>>
Owed == {x \in B : hold[x] = {V}}
Fence == Rec /\ ~fen.on /\ (Owed = {} \/ Bd("no-save") \/ \E s \in Sv : ~sv[s].on) /\ LET s == CHOOSE z \in Sv : Owed = {} \/ Bd("no-save") \/ ~sv[z].on  take == Owed # {} /\ ~Bd("no-save") IN
  /\ sv' = (IF take THEN [sv EXCEPT ![s] = [on |-> TRUE, v |-> [x \in B |-> IF x \in Owed THEN px[x] ELSE N(-1, -1)]]] ELSE sv)
  /\ hold' = (IF take THEN [x \in B |-> IF x \in Owed THEN hold[x] \cup {s} ELSE hold[x]] ELSE hold) /\ due' = (IF take THEN [x \in B |-> IF x \in Owed THEN Append(due[x], s) ELSE due[x]] ELSE due)
  /\ fen' = [on |-> TRUE, s |-> {z \in Sv : sv'[z].on}, n |-> truth] /\ UNCHANGED <<n, mem, px, truth, m, nst, err>>

Save == Rec /\ \E s \in Sv, x \in B : ~sv[s].on /\ hold[x] = {V} /\ sv' = [sv EXCEPT ![s] = [on |-> TRUE, v |-> [y \in B |-> IF y = x THEN px[y] ELSE N(-1, -1)]]] /\ hold' = [hold EXCEPT ![x] = @ \cup {s}] /\ due' = [due EXCEPT ![x] = Append(@, s)] /\ UNCHANGED <<n, mem, px, truth, fen, m, nst, err>>
At(q, s) == CHOOSE i \in 1..Len(q) : q[i] = s
In(q, s) == \E i \in 1..Len(q) : q[i] = s
Land == \E s \in Sv : sv[s].on /\ LET L == {x \in B : In(due[x], s)} IN
  /\ mem' = [x \in B |-> IF x \in L THEN sv[s].v[x] ELSE mem[x]] /\ due' = [x \in B |-> IF x \in L THEN SubSeq(due[x], At(due[x], s) + 1, Len(due[x])) ELSE due[x]]
  /\ hold' = [x \in B |-> (hold[x] \ {s}) \cup (IF x \in L /\ s \in hold[x] THEN {0} ELSE {})] /\ sv' = [sv EXCEPT ![s] = None]
  /\ fen' = [fen EXCEPT !.s = @ \ {s}] /\ Flag(IF \E x \in L : sv[s].v[x].w < mem[x].w THEN "back" ELSE "") /\ UNCHANGED <<n, px, truth, m, nop, nst>>
Signal == fen.on /\ (fen.s = {} \/ Bd("not-held")) /\ fen' = [fen EXCEPT !.on = FALSE, !.s = {}] /\ Flag(IF \E x \in B : mem[x].w < fen.n[x].w THEN "done" ELSE "") /\ UNCHANGED <<n, mem, px, truth, hold, due, sv, m, nop, nst>>
Next == Draw \/ Copy \/ Mirror \/ Store \/ Fence \/ Save \/ Land \/ Signal
Spec == Init /\ [][Next]_vars
Right == err = ""
Holders == \A x \in B, h \in {0, V} \cup Sv : h \in hold[x] => Val(x, h) = truth[x]
SeenMirror == ~(~m.on /\ hold["b"] = {0, V} /\ mem["b"].w > 1 /\ nst > 0 /\ sv = [s \in Sv |-> None])
SeenRefused == ~(m.on /\ ~m.ok /\ due["b"] # <<>>)
SeenOver == ~(m.on /\ m.ok /\ due["b"] # <<>>)
===============================================================================
