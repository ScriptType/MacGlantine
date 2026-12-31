\* SPDX-License-Identifier: GPL-3.0-or-later
\* A release must protect the writes it promises even outside the first page of a semaphore region.
---- MODULE ReleaseCoverage ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS C, MaxN, MaxRel, All, Late, Bad
VARIABLES n, gpu, told, perm, tlb, mem, held, cnt, knows, rec, loose, seen, err, back
vars == <<n, gpu, told, perm, tlb, mem, held, cnt, knows, rec, loose, seen, err, back>>
Words == {"first", "other"}
Bd(b) == b \in Bad
Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b
Idle == [pc |-> "idle", w |-> "first", t |-> 0, k |-> 0, asked |-> FALSE]
Init == n = 0 /\ gpu = 0 /\ told = 0 /\ perm = TRUE /\ tlb = {} /\ mem = [w \in Words |-> [t |-> 0, k |-> 0]] /\ held = <<>> /\ cnt = [w \in Words |-> 0] /\ knows = [c \in C |-> 0] /\ rec = Idle /\ loose = {} /\ seen = FALSE /\ err = FALSE /\ back = FALSE
Write == /\ rec.pc = "idle" /\ n < MaxN /\ n' = n + 1 /\ (IF Late THEN UNCHANGED <<perm, tlb>> ELSE perm' = FALSE /\ tlb' = {})
         /\ UNCHANGED <<gpu, told, mem, held, cnt, knows, rec, loose, seen, err, back>>
Chip == gpu < n /\ gpu' = gpu + 1 /\ UNCHANGED <<n, told, perm, tlb, mem, held, cnt, knows, rec, loose, seen, err, back>>

Of(w) == {i \in 1..Len(held) : held[i].w = w}
Base(w) == IF Of(w) # {} /\ (w = "first" \/ ~Bd("old-base")) THEN held[CHOOSE i \in Of(w) : \A j \in Of(w) : j <= i].k ELSE mem[w].k
Asks(w) == w = "first" \/ All
New(w, pc, a) == [pc |-> pc, w |-> w, t |-> n, k |-> Base(w) + 1, asked |-> a]
Start(w) == rec.pc = "idle" /\ n > 0 /\ cnt["first"] + cnt["other"] < MaxRel /\ cnt' = [cnt EXCEPT ![w] = @ + 1]
Loose(w) == ~Asks(w) /\ Start(w) /\ rec' = New(w, "put", FALSE) /\ UNCHANGED <<n, gpu, told, perm, tlb, mem, held, knows, loose, seen, err, back>>
Tell(w) == Asks(w) /\ Start(w) /\ (held = <<>> \/ Bd("overtake")) /\ rec' = New(w, IF Bd("put-first") THEN "early" ELSE "raise", TRUE) /\ UNCHANGED <<n, gpu, told, perm, tlb, mem, held, knows, loose, seen, err, back>>
Hold(w) == Asks(w) /\ Start(w) /\ held' = Append(held, New(w, "held", TRUE)) /\ UNCHANGED <<n, gpu, told, perm, tlb, mem, knows, rec, loose, seen, err, back>>
Store(e) == mem' = [mem EXCEPT ![e.w] = [t |-> e.t, k |-> e.k]] /\ back' = (back \/ e.t < mem[e.w].t)
Early == rec.pc = "early" /\ Store(rec) /\ rec' = [rec EXCEPT !.pc = "raise"] /\ UNCHANGED <<n, gpu, told, perm, tlb, held, cnt, knows, loose, seen, err>>
Raise == rec.pc = "raise" /\ told' = rec.t /\ rec' = [rec EXCEPT !.pc = "close"] /\ loose' = (IF Bd("drop-early") THEN {} ELSE loose) /\ UNCHANGED <<n, gpu, perm, tlb, mem, held, cnt, knows, seen, err, back>>
Close == rec.pc = "close" /\ perm' = (perm /\ (gpu >= rec.t \/ Bd("no-close"))) /\ rec' = [rec EXCEPT !.pc = "ack"] /\ UNCHANGED <<n, gpu, told, tlb, mem, held, cnt, knows, loose, seen, err, back>>
Ack == rec.pc = "ack" /\ tlb' = (IF perm \/ Bd("no-ack") THEN tlb ELSE {}) /\ rec' = [rec EXCEPT !.pc = "put"] /\ loose' = {} /\ UNCHANGED <<n, gpu, told, perm, mem, held, cnt, knows, seen, err, back>>
Put == rec.pc = "put" /\ rec' = Idle /\ (IF Bd("put-first") /\ rec.asked THEN UNCHANGED <<mem, back>> ELSE Store(rec))
       /\ loose' = (IF rec.asked \/ Bd("left-out") THEN loose ELSE loose \cup {<<rec.w, rec.t>>}) /\ UNCHANGED <<n, gpu, told, perm, tlb, held, cnt, knows, seen, err>>
Land == held # <<>> /\ (gpu >= Head(held).t \/ Bd("land-early")) /\ Store(Head(held)) /\ held' = Tail(held) /\ UNCHANGED <<n, gpu, told, perm, tlb, cnt, knows, rec, loose, seen, err>>

ReadW(c, w) == /\ knows[c] < mem[w].t /\ knows' = [knows EXCEPT ![c] = mem[w].t] /\ seen' = (seen \/ \E t \in 1..MaxN : <<w, t>> \in loose /\ t > gpu)
               /\ UNCHANGED <<n, gpu, told, perm, tlb, mem, held, cnt, rec, loose, err, back>>
Pass(c, d) == knows[d] < knows[c] /\ knows' = [knows EXCEPT ![d] = knows[c]] /\ UNCHANGED <<n, gpu, told, perm, tlb, mem, held, cnt, rec, loose, seen, err, back>>
Fill(c) == perm /\ c \notin tlb /\ tlb' = tlb \cup {c} /\ UNCHANGED <<n, gpu, told, perm, mem, held, cnt, knows, rec, loose, seen, err, back>>
Load(c) == c \in tlb /\ gpu < knows[c] /\ ~err /\ err' = TRUE /\ UNCHANGED <<n, gpu, told, perm, tlb, mem, held, cnt, knows, rec, loose, seen, back>>
Open == ~perm /\ gpu >= (IF Late THEN Min(n, told) ELSE n) /\ perm' = TRUE /\ UNCHANGED <<n, gpu, told, tlb, mem, held, cnt, knows, rec, loose, seen, err, back>>
Next == Write \/ Chip \/ Early \/ Raise \/ Close \/ Ack \/ Put \/ Land \/ Open \/ (\E w \in Words : Loose(w) \/ Tell(w) \/ Hold(w))
        \/ (\E c \in C : Fill(c) \/ Load(c) \/ (\E w \in Words : ReadW(c, w)) \/ (\E d \in C : Pass(c, d)))
Spec == Init /\ [][Next]_vars
Good == ~err
NoLost == held = <<>> /\ rec.pc = "idle" => \A w \in Words : mem[w].k = cnt[w]
NoBack == ~back
CountSees == err => seen

SeenTrust == ~(\E c \in C : knows[c] > gpu /\ mem["other"].t = knows[c] /\ told >= knows[c])
SeenHeld == ~(Of("other") # {} /\ cnt["other"] > 1)
===============================================================================
