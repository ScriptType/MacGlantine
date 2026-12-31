\* SPDX-License-Identifier: GPL-3.0-or-later
\* Early completion must leave the page protected until outstanding report obligations are met.
---- MODULE ReportObligations ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS X, MaxN, MaxR, MaxD, Bad
VARIABLES n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err
vars == <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>>
Bd(b) == b \in Bad
Reps == 1..Len(rep)
Top(S) == IF S = {} THEN 0 ELSE CHOOSE x \in S : \A y \in S : y <= x
Init == n = 0 /\ rep = <<>> /\ fen = <<>> /\ mem = [x \in X |-> 0] /\ told = 0 /\ stT = [x \in X |-> 0] /\ permR = TRUE /\ permW = TRUE /\ tlbR = FALSE /\ tlbW = FALSE /\ debt = 0 /\ listed = FALSE /\ pc = "idle" /\ cov = 0 /\ nd = 0 /\ err = ""
Loose == {i \in Reps : rep[i].f = 0}
Rec(b) == pc = "idle" /\ Len(rep) < MaxR /\ n < MaxN /\ b # {} /\ n' = n + 1 /\ rep' = Append(rep, [v |-> n + 1, b |-> b, owes |-> b, f |-> 0, w |-> FALSE]) /\ UNCHANGED <<fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>>
Fence == /\ (pc = "idle" \/ (pc = "fence")) /\ Loose # {} /\ fen' = Append(fen, "open") /\ rep' = [i \in Reps |-> IF i \in Loose THEN [rep[i] EXCEPT !.f = Len(fen) + 1] ELSE rep[i]]
         /\ permW' = (Bd("stores-open") /\ permW) /\ debt' = debt + 1 /\ listed' = TRUE /\ pc' = (IF pc = "fence" THEN "shut" ELSE pc) /\ UNCHANGED <<n, mem, told, stT, permR, tlbR, tlbW, cov, nd, err>>
Done == pc = "idle" /\ nd < MaxD /\ Len(rep) > 0 /\ nd' = nd + 1 /\ cov' = Len(rep) /\ pc' = (IF Loose # {} /\ ~Bd("unfenced") THEN "fence" ELSE "shut") /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, err>>
Asked == listed /\ debt > 0 /\ ~Bd("no-list")
Shut == pc = "shut" /\ pc' = "ack" /\ permR' = (permR /\ ~Asked) /\ UNCHANGED <<n, rep, fen, mem, told, stT, permW, tlbR, tlbW, debt, listed, cov, nd, err>>
Ack == pc = "ack" /\ pc' = "look" /\ (IF Bd("no-ack") THEN UNCHANGED <<tlbR, tlbW>> ELSE tlbR' = (tlbR /\ permR) /\ tlbW' = (tlbW /\ permW)) /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, debt, listed, cov, nd, err>>
Look == pc = "look" /\ (debt = 0 \/ ~permR \/ Bd("no-list")) /\ pc' = "idle" /\ told' = cov /\ listed' = FALSE /\ UNCHANGED <<n, rep, fen, mem, stT, permR, permW, tlbR, tlbW, debt, cov, nd, err>>
Refuse == pc = "look" /\ debt > 0 /\ permR /\ ~Bd("no-list") /\ pc' = "shut" /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, cov, nd, err>>

Turn(i) == rep[i].f # 0 /\ ~rep[i].w /\ (\A k \in Reps : (k < i /\ ~Bd("any-order")) => rep[k].w)
Last(i) == \A k \in Reps : (rep[k].f = rep[i].f /\ k # i) => rep[k].w
First(i) == \A k \in Reps : (rep[k].f = rep[i].f /\ k # i) => ~rep[k].w
Older(i, x) == \E k \in Reps : k > i /\ rep[k].w /\ x \in rep[k].b
Write(i) == /\ Turn(i) /\ mem' = [x \in X |-> IF x \in rep[i].owes THEN rep[i].v ELSE mem[x]]
            /\ err' = (IF err = "" /\ \E x \in rep[i].owes : stT[x] >= i THEN "over" ELSE err)
            /\ rep' = [rep EXCEPT ![i].w = TRUE, ![i].owes = {}]
            /\ debt' = (IF (IF Bd("debt-first") THEN First(i) ELSE Last(i)) /\ ~(Bd("none-keeps") /\ rep[i].owes = {}) THEN debt - 1 ELSE debt)
            /\ UNCHANGED <<n, fen, told, stT, permR, permW, tlbR, tlbW, listed, pc, cov, nd>>

FillR == permR /\ ~tlbR /\ tlbR' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbW, debt, listed, pc, cov, nd, err>>
FillW == permW /\ ~tlbW /\ tlbW' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, debt, listed, pc, cov, nd, err>>
Promised(x) == Top({rep[i].v : i \in {k \in Reps : k <= told /\ x \in rep[k].b}})
Load(x) == tlbR /\ mem[x] < Promised(x) /\ err = "" /\ err' = "old" /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd>>
Quiet(x) == tlbW /\ n < MaxN /\ n' = n + 1 /\ mem' = [mem EXCEPT ![x] = n + 1] /\ stT' = [stT EXCEPT ![x] = told] /\ UNCHANGED <<rep, fen, told, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>>
Heard(x) == ~tlbW /\ ~permW /\ n < MaxN /\ n' = n + 1 /\ mem' = [mem EXCEPT ![x] = n + 1] /\ stT' = [stT EXCEPT ![x] = told] /\ rep' = (IF Bd("deaf") THEN rep ELSE [i \in Reps |-> [rep[i] EXCEPT !.owes = @ \ {x}]]) /\ UNCHANGED <<fen, told, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>>
Open == (~permR \/ ~permW) /\ (debt = 0 \/ Bd("open-blind")) /\ permR' = TRUE /\ permW' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, tlbR, tlbW, debt, listed, pc, cov, nd, err>>
Map == Bd("new-open") /\ ~(tlbR /\ tlbW) /\ tlbR' = TRUE /\ tlbW' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, debt, listed, pc, cov, nd, err>>
Next == Fence \/ Done \/ Shut \/ Ack \/ Look \/ Refuse \/ FillR \/ FillW \/ Open \/ Map \/ (\E b \in SUBSET X : Rec(b)) \/ (\E i \in Reps : Write(i)) \/ (\E x \in X : Load(x) \/ Quiet(x) \/ Heard(x))
Spec == Init /\ [][Next]_vars
Old == err # "old"
Over == err # "over"
Opens == (\A i \in Reps : rep[i].w) => debt = 0
SeenTold == ~(told > 0 /\ debt > 0)
SeenStruck == ~(told > 0 /\ debt > 0 /\ \E i \in Reps : i <= told /\ ~rep[i].w /\ rep[i].owes # rep[i].b /\ rep[i].owes # {})
SeenPart == ~(\E i, k \in Reps : i # k /\ rep[i].f = rep[k].f /\ rep[i].f # 0 /\ rep[i].w /\ ~rep[k].w /\ told >= k)
===============================================================================
