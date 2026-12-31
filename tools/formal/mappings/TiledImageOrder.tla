\* SPDX-License-Identifier: GPL-3.0-or-later
\* A tiled image keeps the declared byte order from creation through subsequent copies and reads.
---- MODULE TiledImageOrder ----

EXTENDS Naturals, Sequences, FiniteSets
CONSTANTS Truth, Early, Bad, Draws
VARIABLES pc, own, zero, rng, q, pic, mem, fence, didreset, made, wrong, lost, tail
vars == <<pc, own, zero, rng, q, pic, mem, fence, didreset, made, wrong, lost, tail>>
T == {1, 2}
Init == /\ pc = [t \in T |-> "ask0"] /\ own = (IF "no-reset" \in Bad \/ "late-reset" \in Bad THEN 1 ELSE 0) /\ zero = FALSE
        /\ rng = [t \in T |-> 0] /\ q = <<>> /\ pic = [t \in T |-> [ord |-> 0, host |-> "none"]] /\ mem = [t \in T |-> "file"]
        /\ fence = {} /\ didreset = FALSE /\ made = {} /\ wrong = {} /\ lost = {} /\ tail = {}
Order(t) == IF "range" \in Bad THEN (IF rng[t] = 1 THEN 1 ELSE 2) ELSE IF own = 1 THEN 1 ELSE 2
Go(t, a, b) == pc[t] = a /\ pc' = [pc EXCEPT ![t] = b]
LateReset == /\ "late-reset" \in Bad /\ ~didreset /\ didreset' = TRUE /\ own' = 0
             /\ UNCHANGED <<pc, zero, rng, q, pic, mem, fence, made, wrong, lost, tail>>

Plain(t) == /\ Go(t, "ask0", IF t \in Early THEN "work" ELSE IF Truth[t] = 1 THEN "ask1" ELSE "work") /\ zero' = TRUE
            /\ UNCHANGED <<own, rng, q, pic, mem, fence, didreset, made, wrong, lost, tail>>

Says(t) == /\ own' = (IF ("zero" \in Bad /\ zero) \/ ("keep" \in Bad /\ made # {}) THEN own ELSE 1) /\ rng' = [rng EXCEPT ![t] = 1]
Rest == UNCHANGED <<zero, q, pic, mem, fence, didreset, made, wrong, lost>>
First == IF Bad \cap {"after-map", "after-answer"} = {} THEN "say" ELSE "map"
Ask(t) == /\ Go(t, "ask1", First) /\ UNCHANGED <<own, rng, tail>> /\ Rest
Say(t) == /\ Go(t, "say", IF "after-map" \in Bad THEN "answer" ELSE "map") /\ Says(t) /\ UNCHANGED tail /\ Rest
Map(t) == /\ Go(t, "map", IF "after-map" \in Bad THEN "say" ELSE "answer") /\ UNCHANGED <<own, rng, tail>> /\ Rest
Answer(t) == /\ Go(t, "answer", IF t \in Early THEN "done" ELSE "work") /\ UNCHANGED <<own, rng>> /\ Rest
             /\ tail' = (IF "after-answer" \in Bad THEN tail \cup {t} ELSE tail)
Behind(t) == /\ t \in tail /\ tail' = tail \ {t} /\ Says(t) /\ UNCHANGED pc /\ Rest

Work(t) == /\ Go(t, "work", IF t \in Early /\ Truth[t] = 1 THEN "ask1" ELSE "done")
           /\ q' = q \o (<<[t |-> t, c |-> "load"]>> \o (IF Draws THEN <<[t |-> t, c |-> "draw"]>> ELSE <<>>) \o <<[t |-> t, c |-> "land"], [t |-> t, c |-> "read"]>>)
           /\ UNCHANGED <<own, zero, rng, pic, mem, fence, didreset, made, wrong, lost, tail>>

Load(t) == /\ pic' = [pic EXCEPT ![t] = [ord |-> Order(t), host |-> IF Order(t) = Truth[t] THEN "right" ELSE "mixed"]] /\ made' = made \cup {t}
           /\ wrong' = (IF Order(t) # Truth[t] THEN wrong \cup {t} ELSE wrong) /\ UNCHANGED fence
Draw(t) == pic' = [pic EXCEPT ![t].host = "right"] /\ UNCHANGED <<made, wrong, fence>>
Owe(t) == fence' = fence \cup {t} /\ UNCHANGED <<pic, made, wrong>>
Read(t) == /\ t \notin fence
           /\ wrong' = (IF mem[t] = "bad" \/ Order(t) # Truth[t] THEN wrong \cup {t} ELSE wrong) /\ UNCHANGED <<pic, made, fence>>
Recorder == /\ q # <<>> /\ q' = Tail(q)
            /\ \/ (Head(q).c = "load" /\ Load(Head(q).t))
               \/ (Head(q).c = "draw" /\ Draw(Head(q).t))
               \/ (Head(q).c = "land" /\ Owe(Head(q).t))
               \/ (Head(q).c = "read" /\ Read(Head(q).t))
            /\ UNCHANGED <<pc, own, zero, rng, mem, didreset, lost, tail>>
Land(t) == /\ t \in fence /\ fence' = fence \ {t}
  /\ LET o == IF "land-owner" \in Bad THEN Order(t) ELSE pic[t].ord
         good == IF pic[t].host = "right" THEN o = Truth[t] ELSE o = pic[t].ord
     IN mem' = [mem EXCEPT ![t] = IF good THEN "ours" ELSE "bad"] /\ lost' = (IF good THEN lost ELSE lost \cup {t})
  /\ UNCHANGED <<pc, own, zero, rng, q, pic, didreset, made, wrong, tail>>
Next == LateReset \/ Recorder \/ \E t \in T: Plain(t) \/ Ask(t) \/ Say(t) \/ Map(t) \/ Answer(t) \/ Behind(t) \/ Work(t) \/ Land(t)
Spec == Init /\ [][Next]_vars
Right == wrong = {}
Kept == lost = {}
After == \A t \in wrong: t \in Early
Once == [][own = 1 => own' = 1]_own
SeenBoth == ~(\A t \in T: pc[t] = "done" /\ mem[t] = "ours" /\ q = <<>>)
SeenBetween == ~(own = 1 /\ made = {} /\ \E t \in T: pc[t] = "ask0")
=============================================================================
