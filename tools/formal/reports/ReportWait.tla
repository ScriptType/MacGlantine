\* SPDX-License-Identifier: GPL-3.0-or-later
\* A reader must wait for the reports covered by the announced completion before using their bytes.
---- MODULE ReportWait ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS X, MaxN, MaxR, MaxD, Bad
VARIABLES n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err, ann, sv
vars == <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err, ann, sv>>
Bd(b) == b \in Bad
Reps == 1..Len(rep)
Top(S) == IF S = {} THEN 0 ELSE CHOOSE x \in S : \A y \in S : y <= x
NoS == [r |-> {}, a |-> 0, g |-> [x \in X |-> 0]]
K == UNCHANGED <<ann, sv>>
Init == n = 0 /\ rep = <<>> /\ fen = <<>> /\ mem = [x \in X |-> 0] /\ told = 0 /\ stT = [x \in X |-> 0] /\ permR = TRUE /\ permW = TRUE /\ tlbR = FALSE /\ tlbW = FALSE /\ debt = 0 /\ listed = FALSE /\ pc = "idle" /\ cov = 0 /\ nd = 0 /\ err = "" /\ ann = 0 /\ sv = NoS
Loose == {i \in Reps : rep[i].f = 0}
Rec(b) == pc = "idle" /\ Len(rep) < MaxR /\ n < MaxN /\ b # {} /\ n' = n + 1 /\ rep' = Append(rep, [v |-> n + 1, b |-> b, owes |-> b, f |-> 0, w |-> FALSE]) /\ UNCHANGED <<fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>> /\ K
Fence == /\ (pc = "idle" \/ (pc = "fence")) /\ Loose # {} /\ fen' = Append(fen, "open") /\ rep' = [i \in Reps |-> IF i \in Loose THEN [rep[i] EXCEPT !.f = Len(fen) + 1] ELSE rep[i]]
         /\ permW' = (Bd("stores-open") /\ permW) /\ debt' = debt + 1 /\ listed' = TRUE /\ pc' = (IF pc = "fence" THEN "shut" ELSE pc) /\ UNCHANGED <<n, mem, told, stT, permR, tlbR, tlbW, cov, nd, err>> /\ K
Done == pc = "idle" /\ nd < MaxD /\ Len(rep) > 0 /\ nd' = nd + 1 /\ cov' = Len(rep) /\ pc' = (IF Loose # {} /\ ~Bd("unfenced") THEN "fence" ELSE "shut") /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, err>> /\ sv' = sv /\ ann' = (IF Bd("announce-late") THEN ann ELSE Len(rep))
Asked == listed /\ debt > 0 /\ ~Bd("no-list")
Shut == pc = "shut" /\ pc' = "ack" /\ permR' = (permR /\ ~Asked) /\ UNCHANGED <<n, rep, fen, mem, told, stT, permW, tlbR, tlbW, debt, listed, cov, nd, err>> /\ K
Ack == pc = "ack" /\ pc' = "look" /\ (IF Bd("no-ack") THEN UNCHANGED <<tlbR, tlbW>> ELSE tlbR' = (tlbR /\ permR) /\ tlbW' = (tlbW /\ permW)) /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, debt, listed, cov, nd, err>> /\ K
Look == pc = "look" /\ (debt = 0 \/ ~permR \/ Bd("no-list")) /\ pc' = "tell" /\ listed' = FALSE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, cov, nd, err>> /\ K
Tell == pc = "tell" /\ pc' = "idle" /\ told' = cov /\ ann' = cov /\ sv' = sv /\ UNCHANGED <<n, rep, fen, mem, stT, permR, permW, tlbR, tlbW, debt, listed, cov, nd, err>>
Upto(a, r) == \A i \in Reps : (i <= a /\ rep[i].b \cap r # {}) => rep[i].w
OpenR == ~permR /\ debt > 0 /\ (Bd("open-any") \/ Upto(IF Bd("open-told") THEN told ELSE ann, X)) /\ permR' = TRUE /\ permW' = (permW \/ Bd("openr-w")) /\ UNCHANGED <<n, rep, fen, mem, told, stT, tlbR, tlbW, debt, listed, pc, cov, nd, err>> /\ K
Refuse == pc = "look" /\ debt > 0 /\ permR /\ ~Bd("no-list") /\ pc' = "shut" /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, cov, nd, err>> /\ K

Turn(i) == rep[i].f # 0 /\ ~rep[i].w /\ (\A k \in Reps : (k < i /\ ~Bd("any-order")) => rep[k].w)
Last(i) == \A k \in Reps : (rep[k].f = rep[i].f /\ k # i) => rep[k].w
First(i) == \A k \in Reps : (rep[k].f = rep[i].f /\ k # i) => ~rep[k].w
Older(i, x) == \E k \in Reps : k > i /\ rep[k].w /\ x \in rep[k].b
Write(i) == /\ Turn(i) /\ mem' = [x \in X |-> IF x \in rep[i].owes THEN rep[i].v ELSE mem[x]]
            /\ err' = (IF err = "" /\ \E x \in rep[i].owes : stT[x] >= i THEN "over" ELSE err)
            /\ rep' = [rep EXCEPT ![i].w = TRUE, ![i].owes = {}]
            /\ debt' = (IF (IF Bd("debt-first") THEN First(i) ELSE Last(i)) /\ ~(Bd("none-keeps") /\ rep[i].owes = {}) THEN debt - 1 ELSE debt)
            /\ UNCHANGED <<n, fen, told, stT, permR, permW, tlbR, tlbW, listed, pc, cov, nd>> /\ K

FillR == permR /\ ~tlbR /\ tlbR' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbW, debt, listed, pc, cov, nd, err>> /\ K
FillW == permW /\ ~tlbW /\ tlbW' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, debt, listed, pc, cov, nd, err>> /\ K
Promised(x) == Top({rep[i].v : i \in {k \in Reps : k <= told /\ x \in rep[k].b}})
Load(x) == tlbR /\ mem[x] < Promised(x) /\ err = "" /\ err' = "old" /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd>> /\ K
Rights == [x \in X |-> Promised(x)]
SBegin(r) == sv.r = {} /\ r # {} /\ ~tlbR /\ ~permR /\ sv' = [r |-> r, a |-> IF Bd("serve-told") THEN (IF pc = "idle" /\ told = Len(rep) THEN 0 ELSE told) ELSE ann, g |-> Rights] /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err, ann>>
SLoad == sv.r # {} /\ (Bd("serve-blind") \/ Upto(sv.a, IF Bd("serve-byte") THEN {CHOOSE x \in sv.r : \A y \in sv.r : x <= y} ELSE sv.r)) /\ err' = (IF err = "" /\ \E x \in sv.r : mem[x] < sv.g[x] THEN "old" ELSE err) /\ sv' = NoS /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, ann>>
Quiet(x) == tlbW /\ n < MaxN /\ n' = n + 1 /\ mem' = [mem EXCEPT ![x] = n + 1] /\ stT' = [stT EXCEPT ![x] = told] /\ UNCHANGED <<rep, fen, told, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>> /\ K
Heard(x) == ~tlbW /\ ~permW /\ n < MaxN /\ n' = n + 1 /\ mem' = [mem EXCEPT ![x] = n + 1] /\ stT' = [stT EXCEPT ![x] = told] /\ rep' = (IF Bd("deaf") THEN rep ELSE [i \in Reps |-> [rep[i] EXCEPT !.owes = @ \ {x}]]) /\ UNCHANGED <<fen, told, permR, permW, tlbR, tlbW, debt, listed, pc, cov, nd, err>> /\ K
Open == (~permR \/ ~permW) /\ (debt = 0 \/ Bd("open-blind")) /\ permR' = TRUE /\ permW' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, tlbR, tlbW, debt, listed, pc, cov, nd, err>> /\ K
Map == Bd("new-open") /\ ~(tlbR /\ tlbW) /\ tlbR' = TRUE /\ tlbW' = TRUE /\ UNCHANGED <<n, rep, fen, mem, told, stT, permR, permW, debt, listed, pc, cov, nd, err>> /\ K
Next == Tell \/ OpenR \/ SLoad \/ (\E r \in SUBSET X : SBegin(r)) \/ Fence \/ Done \/ Shut \/ Ack \/ Look \/ Refuse \/ FillR \/ FillW \/ Open \/ Map \/ (\E b \in SUBSET X : Rec(b)) \/ (\E i \in Reps : Write(i)) \/ (\E x \in X : Load(x) \/ Quiet(x) \/ Heard(x))
Spec == Init /\ [][Next]_vars
Old == err # "old"
Over == err # "over"
Opens == (\A i \in Reps : rep[i].w) => debt = 0
SeenOpenR == ~(told > 0 /\ permR /\ ~permW /\ debt > 0)
SeenPast == ~(sv.r # {} /\ Upto(sv.a, sv.r) /\ ~permR /\ ~Upto(ann, sv.r) /\ sv.a > 0)
SeenTold == ~(told > 0 /\ debt > 0)
SeenStruck == ~(told > 0 /\ debt > 0 /\ \E i \in Reps : i <= told /\ ~rep[i].w /\ rep[i].owes # rep[i].b /\ rep[i].owes # {})
SeenPart == ~(\E i, k \in Reps : i # k /\ rep[i].f = rep[k].f /\ rep[i].f # 0 /\ rep[i].w /\ ~rep[k].w /\ told >= k)
===============================================================================
