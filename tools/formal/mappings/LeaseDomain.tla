\* SPDX-License-Identifier: GPL-3.0-or-later
\* Changing the lease domain must not introduce a lock cycle with a mapping change.
---- MODULE LeaseDomain ----

EXTENDS Naturals, Sequences
CONSTANTS Form, CloseInsideMap, Life, Look, Max
VARIABLE t
Th == {"A","B","M","E","R"}
L == {"am","vm","ld","mg","ag"}
Me(h) == IF h = "A" THEN 1 ELSE 2
Loop(h) == CASE h = "A" -> (IF Life = "Late" THEN <<"detach">> ELSE <<"attach","detach">>) [] h = "B" -> (IF Life = "Late" THEN <<"attach">> ELSE <<"attach","detach">>) [] OTHER -> <<"go">>
At0 == Life = "Late"
Init == \E p \in {1,2} : t = [lk |-> [l \in L |-> "-"], tab |-> IF At0 THEN 1 ELSE 0, rdy |-> At0, inc |-> IF At0 THEN 1 ELSE 0, own |-> [i \in 1..3 |-> IF i = 1 /\ At0 THEN 1 ELSE 0], dom |-> IF At0 THEN 1 ELSE 0, gen |-> 0,
             pc |-> [h \in Th |-> "idle"], job |-> [h \in Th |-> Loop(h)], ret |-> [h \in Th |-> "-"], d |-> [h \in Th |-> 0], new |-> [h \in Th |-> 0],
             rp |-> p, ri |-> 0, rg |-> 0, rt |-> 0, wrong |-> FALSE, going |-> FALSE, seen |-> {}]
Free(l) == t.lk[l] = "-"
At(h, x) == t.pc[h] = x
Go(s, h, x) == [s EXCEPT !.pc[h] = x]
Take(s, l, h) == [s EXCEPT !.lk[l] = h]
Drop(s, l) == [s EXCEPT !.lk[l] = "-"]
End(s, h) == [s EXCEPT !.pc[h] = "idle", !.job[h] = Tail(@)]
See(s, w) == [s EXCEPT !.seen = @ \cup {w}]
Small == Form = "New"
Old == Form = "Old"

Call(s, h, d, r) == [s EXCEPT !.pc[h] = "first-order", !.d[h] = d, !.ret[h] = r]
Set(h) == \/ At(h, "first-order") /\ Free("ld") /\ t' = IF t.dom = t.d[h] THEN Go(t, h, t.ret[h]) ELSE Go(Take(t, "ld", h), h, "second-order")
          \/ At(h, "second-order") /\ Free("mg") /\ t' = Go(Take(t, "mg", h), h, "s3")
          \/ At(h, "s3") /\ t' = Go([t EXCEPT !.gen = @ + 1], h, "s4")
          \/ At(h, "s4") /\ t' = Go([t EXCEPT !.dom = t.d[h]], h, "s5")
          \/ At(h, "s5") /\ t' = Go(Drop(Drop([t EXCEPT !.gen = @ + 1], "mg"), "ld"), h, t.ret[h])

Begin(h) == At(h, "idle") /\ t.job[h] # <<>> /\ LET x == Head(t.job[h]) IN
            IF Old THEN Free("vm") /\ t' = Go(Take(t, "vm", h), h, IF x = "attach" THEN "oa1" ELSE "od1")
            ELSE (Small => Free("am")) /\ t' = Go(IF Small THEN Take(t, "am", h) ELSE t, h, IF x = "attach" THEN "na1" ELSE "nd1")
Out(s, h) == End(IF Small THEN Drop(s, "am") ELSE s, h)
Plug(s, h) == [s EXCEPT !.inc = @ + 1, !.own[s.inc + 1] = Me(h), !.new[h] = s.inc + 1]
AttachOld(h) == \/ At(h, "oa1") /\ t' = Call([t EXCEPT !.rdy = FALSE], h, 0, "oa2")
                \/ At(h, "oa2") /\ LET s == Plug([t EXCEPT !.tab = 0], h) IN t' = Call(s, h, s.inc, "oa3")
                \/ At(h, "oa3") /\ t' = See(End(Drop([t EXCEPT !.tab = Me(h), !.rdy = TRUE], "vm"), h), "attached")
DetachOld(h) == \/ At(h, "od1") /\ t' = IF t.tab # Me(h) THEN End(Drop(t, "vm"), h) ELSE Call([t EXCEPT !.rdy = FALSE], h, 0, "od2")
                \/ At(h, "od2") /\ t' = See(End(Drop([t EXCEPT !.tab = 0], "vm"), h), "detached")
AttachNew(h) == \/ At(h, "na1") /\ t' = Call(t, h, 0, "na2")
                \/ At(h, "na2") /\ Free("vm") /\ t' = Go(Take([t EXCEPT !.rdy = FALSE, !.tab = 0], "vm", h), h, "na3")
                \/ At(h, "na3") /\ (\/ LET s == Plug(t, h) IN t' = Call(Drop([s EXCEPT !.tab = Me(h), !.rdy = TRUE], "vm"), h, s.inc, "na4")
                                    \/ Life = "Refused" /\ t' = See(Out(Drop(t, "vm"), h), "refused"))
                \/ At(h, "na4") /\ t' = See(Out(t, h), "attached")
DetachNew(h) == \/ At(h, "nd1") /\ t' = IF t.tab # Me(h) THEN Out(t, h) ELSE Call(t, h, 0, "nd2")
                \/ At(h, "nd2") /\ Free("vm") /\ t' = Go(Take([t EXCEPT !.rdy = FALSE], "vm", h), h, "nd3")
                \/ At(h, "nd3") /\ t' = See(Out(Drop([t EXCEPT !.tab = 0], "vm"), h), "detached")

Map == \/ At("M", "idle") /\ t.job["M"] # <<>> /\ Free("mg") /\ t' = Go(Take([t EXCEPT !.gen = @ + 1], "mg", "M"), "M", IF CloseInsideMap THEN "m2" ELSE "m1")
       \/ At("M", "m1") /\ t' = Go(Drop([t EXCEPT !.gen = @ + 1], "mg"), "M", "m2")
       \/ At("M", "m2") /\ Free("ag") /\ t' = Go(Take(t, "ag", "M"), "M", "m3")
       \/ At("M", "m3") /\ Free("vm") /\ t' = Go(Take(t, "vm", "M"), "M", "m4")
       \/ At("M", "m4") /\ t' = Go(Drop(Drop(t, "vm"), "ag"), "M", "m5")
       \/ At("M", "m5") /\ t' = End(IF CloseInsideMap THEN Drop([t EXCEPT !.gen = @ + 1], "mg") ELSE t, "M")
Edge == \/ At("E", "idle") /\ t.job["E"] # <<>> /\ Free("ag") /\ t' = Go(Take(t, "ag", "E"), "E", "e1")
        \/ At("E", "e1") /\ Free("vm") /\ t' = Go(Take(t, "vm", "E"), "E", "e2")
        \/ At("E", "e2") /\ t' = End(Drop(Drop(t, "vm"), "ag"), "E")

Lease == \/ At("R", "idle") /\ t.job["R"] # <<>> /\ Free("vm") /\ t' = IF t.tab = t.rp /\ t.rdy THEN Go([t EXCEPT !.ri = t.inc], "R", "r1") ELSE See(End(t, "R"), "not attached")
         \/ At("R", "r1") /\ t' = IF t.gen % 2 = 0 THEN Go([t EXCEPT !.rg = t.gen], "R", "r2") ELSE End(t, "R")
         \/ At("R", "r2") /\ t' = IF t.dom = t.ri THEN Go(t, "R", "r3") ELSE See(End(t, "R"), IF t.dom = 0 /\ t.tab = t.rp /\ t.rdy THEN "attached, domain 0" ELSE "no owner")
         \/ At("R", "r3") /\ Free("vm") /\ t' = IF t.rdy THEN Go([t EXCEPT !.rt = t.tab], "R", "r4") ELSE End(t, "R")
         \/ At("R", "r4") /\ t' = IF Look = "Once" \/ t.gen = t.rg THEN See(End([t EXCEPT !.wrong = t.rt # t.rp, !.going = ~(t.rdy /\ t.tab = t.rp)], "R"), "leased") ELSE See(End(t, "R"), "dropped")
Over == \A h \in Th : t.job[h] = <<>>
Next == (\E h \in {"A","B"} : Begin(h) \/ Set(h) \/ AttachOld(h) \/ DetachOld(h) \/ AttachNew(h) \/ DetachNew(h)) \/ Map \/ Edge \/ Lease \/ (Over /\ UNCHANGED t)
Spec == Init /\ [][Next]_t

Right == ~t.wrong

Alive == ~t.going

Pair == t.dom # 0 => t.rdy /\ t.tab = t.own[t.dom]

Calm == (t.job["A"] = <<>> /\ t.job["B"] = <<>>) => (IF t.tab = 0 THEN t.dom = 0 /\ ~t.rdy ELSE t.rdy /\ t.dom # 0 /\ t.own[t.dom] = t.tab)

Stays == (Life = "Late" /\ t.job["A"] = <<>> /\ t.job["B"] = <<>>) => t.tab = 2 /\ t.rdy /\ t.dom = t.new["B"]
ReachLease == ~(Over /\ {"leased","attached"} \subseteq t.seen)
ReachDrop == ~(Over /\ {"dropped"} \subseteq t.seen)
ReachWindow == ~(Over /\ {"attached, domain 0"} \subseteq t.seen)
===============================================================================
