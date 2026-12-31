\* SPDX-License-Identifier: GPL-3.0-or-later
\* Clean and exclusive flags must track ownership across full writes, copies, remaps and holder eviction.
---- MODULE ViewFlags ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS X, Threads, Kinds, Ops, MaxOp, MaxSt, Bad, Opt
VARIABLES hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, th, stripe, ask, nop, nst, err, mark, tomark
vars == <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, th, stripe, ask, nop, nst, err, mark, tomark>>
Views == {1, 2}
STORED == 99
SaveOf(v) == v + 10
QN == 13
Names == {11, 12, QN}
None == [k |-> "idle", v |-> 0, R |-> {}, ph |-> "", rd |-> {}, u |-> 0, N |-> {}, base |-> [x \in X |-> 0], race |-> {}]
NoSave == [on |-> FALSE, known |-> FALSE, sent |-> FALSE, b |-> [x \in X |-> -1]]
Idle == [st |-> "idle", x |-> 0, kind |-> "", tried |-> FALSE]
Without(q, s) == SelectSeq(q, LAMBDA y : y # s)
In(s, q) == \E i \in 1..Len(q) : q[i] = s
Pos(s, q) == CHOOSE i \in 1..Len(q) : q[i] = s
Init == /\ hold = [x \in X |-> {0}] /\ due = [x \in X |-> <<>>] /\ note = [x \in X |-> 0] /\ stale = [v \in Views |-> TRUE] /\ alone = [v \in Views |-> FALSE]
        /\ px = [v \in Views |-> [x \in X |-> 0]] /\ cv = [v \in Views |-> [x \in X |-> 0]] /\ mem = [x \in X |-> 1] /\ truth = [x \in X |-> 1]
        /\ sv = [s \in Names |-> NoSave] /\ page = "closed" /\ lease = FALSE /\ rec = None /\ th = [t \in Threads |-> Idle] /\ stripe = 0 /\ ask = FALSE /\ nop = 0 /\ nst = 0 /\ err = "" /\ mark = FALSE /\ tomark = FALSE
Flag(e) == err' = IF err = "" THEN e ELSE err

Flags(h) == /\ stale' = [v \in Views |-> stale[v] \/ \E x \in X : v \in hold[x] /\ v \notin h[x]]
            /\ alone' = [v \in Views |-> alone[v] /\ \A x \in X : h[x] = {v}]
Ready == \A x \in X : 0 \in hold[x] /\ due[x] = <<>> /\ note[x] = 0
Unknown(x) == hold[x] = {QN} /\ ~sv[QN].known

----------------------------------------------------------------------------

Begin == /\ rec.k = "idle" /\ ~ask /\ nop < MaxOp /\ nop' = nop + 1
         /\ \E k \in Ops, v \in Views, R \in (SUBSET X) \ {{}} :
              /\ (k \in {"save", "query"} => v = 1 \/ k = "save") /\ (k = "save" => R = X /\ ~sv[SaveOf(v)].on) /\ (k = "query" => ~sv[QN].on /\ Cardinality(R) = 1)
              /\ rec' = [None EXCEPT !.k = k, !.v = v, !.R = R, !.base = truth, !.ph = IF k = "save" THEN "acc" ELSE "start"]
         /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, th, stripe, ask, nst, err>>
Asked == /\ rec.k = "idle" /\ ask /\ ask' = FALSE /\ rec' = [None EXCEPT !.k = "ask", !.v = 1, !.R = X, !.base = truth, !.ph = "start"]
         /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, th, stripe, nop, nst, err>>
Rest == UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, page, th, stripe, ask, nop, nst, err>>
Src == IF rec.k = "dma" THEN 3 - rec.v ELSE rec.v
Quick == rec.k \in {"use", "draw"} /\ ~stale[rec.v] /\ ("note-marks" \in Opt \/ "no-note" \in Bad \/ \A x \in rec.R : note[x] = 0)
Lone == rec.k = "draw" /\ alone[rec.v] /\ ("note-marks" \in Opt \/ "no-note" \in Bad \/ \A x \in X : note[x] = 0)

Start == /\ rec.ph = "start"
         /\ IF "alone-free" \in Opt /\ Lone THEN rec' = [rec EXCEPT !.ph = "lone"] /\ UNCHANGED lease
            ELSE IF "look-first" \in Bad THEN rec' = [rec EXCEPT !.ph = IF Quick THEN "late" ELSE "held"] /\ lease' = ~Quick
            ELSE rec' = [rec EXCEPT !.ph = "held"] /\ lease' = TRUE
         /\ UNCHANGED sv /\ Rest
Late == rec.ph = "late" /\ page # "opening" /\ lease' = TRUE /\ rec' = [rec EXCEPT !.ph = "acc"] /\ UNCHANGED sv /\ Rest
Held == /\ rec.ph = "held"
        /\ IF page = "opening" /\ "not-held-off" \notin Bad THEN lease' = FALSE /\ rec' = [rec EXCEPT !.ph = "back"]
           ELSE UNCHANGED lease /\ rec' = [rec EXCEPT !.ph = IF Lone THEN "lone" ELSE IF Quick THEN "acc" ELSE "slow"]
        /\ UNCHANGED sv /\ Rest
Back == rec.ph = "back" /\ page # "opening" /\ rec' = [rec EXCEPT !.ph = "start"] /\ UNCHANGED <<lease, sv>> /\ Rest
Whole == (\A x \in X : note[x] # rec.v) \/ {x \in X : note[x] = rec.v \/ cv[rec.v][x] # 0} \subseteq rec.R
Settles == IF rec.k = "sure" THEN IF Whole THEN {} ELSE {rec.v} ELSE IF rec.k = "move" THEN IF \E x \in X : note[x] = rec.v THEN {rec.v} ELSE {} ELSE ({note[x] : x \in IF rec.k = "ask" THEN X ELSE rec.R} \cup (IF \E x \in X : note[x] = rec.v THEN {rec.v} ELSE {})) \ {0}
Needs == (IF rec.k \in {"use", "draw", "dma"} THEN rec.R ELSE {}) \cup {x \in X : note[x] \in Settles /\ note[x] # 0}

Wait == /\ rec.ph = "slow" /\ \E x \in Needs : Unknown(x)
        /\ rec' = [rec EXCEPT !.ph = "qwait"] /\ lease' = ("wait-leased" \in Bad)
        /\ sv' = IF "no-submit" \in Bad THEN sv ELSE [s \in Names |-> [sv[s] EXCEPT !.sent = sv[s].on]]
        /\ Rest
Waited == rec.ph = "qwait" /\ (\A x \in Needs : ~Unknown(x)) /\ (IF "landed" \in Opt THEN ~sv[QN].on ELSE TRUE) /\ rec' = [rec EXCEPT !.ph = IF lease THEN "slow" ELSE "start"] /\ UNCHANGED <<lease, sv>> /\ Rest
Clear2 == \A x \in Needs : ~Unknown(x)
Closed == page = "closed" \/ (page = "opening" /\ "opening-counts" \notin Bad)
Close == /\ rec.ph = "slow" /\ Clear2 /\ ~Closed /\ page' = (IF page = "open" THEN "closing" ELSE "closed") /\ page \in {"open", "closing"}
         /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, lease, rec, th, stripe, ask, nop, nst, err>>
Val(h, x) == IF h \in Views THEN px[h][x] ELSE sv[h].b[x]
Pick(x) == IF 0 \in hold[x] THEN 0 ELSE CHOOSE h \in hold[x] : TRUE
Settle1 == /\ rec.ph = "slow" /\ Clear2 /\ Closed /\ Settles # {}
           /\ LET u == CHOOSE w \in Settles : TRUE  N == {x \in X : note[x] = u} IN
              /\ px' = [px EXCEPT ![u] = [x \in X |-> IF x \in N /\ Pick(x) # 0 THEN Val(Pick(x), x) ELSE px[u][x]]]
              /\ rec' = [rec EXCEPT !.ph = "second-order", !.u = u, !.N = N, !.rd = {x \in N : Pick(x) = 0}]
           /\ UNCHANGED <<hold, due, note, stale, alone, cv, mem, truth, sv, page, lease, th, stripe, ask, nop, nst, err>>
Settle2 == /\ rec.ph = "second-order"
           /\ px' = [px EXCEPT ![rec.u] = [x \in X |-> IF cv[rec.u][x] # 0 THEN cv[rec.u][x] ELSE IF x \in rec.rd THEN mem[x] ELSE px[rec.u][x]]]
           /\ cv' = [cv EXCEPT ![rec.u] = [x \in X |-> 0]] /\ rec' = [rec EXCEPT !.ph = "s3", !.rd = {}]
           /\ UNCHANGED <<hold, due, note, stale, alone, mem, truth, sv, page, lease, th, stripe, ask, nop, nst, err>>
Settle3 == /\ rec.ph = "s3"
           /\ LET h == [x \in X |-> IF x \in rec.N /\ note[x] = rec.u THEN {rec.u} ELSE hold[x]] IN hold' = h /\ Flags(h)
           /\ note' = [x \in X |-> IF note[x] = rec.u THEN 0 ELSE note[x]] /\ rec' = [rec EXCEPT !.ph = "slow", !.u = 0, !.N = {}]
           /\ UNCHANGED <<due, px, cv, mem, truth, sv, page, lease, th, stripe, ask, nop, nst, err>>
Take == /\ rec.ph = "slow" /\ Clear2 /\ Closed /\ Settles = {}
        /\ IF rec.k \notin {"use", "draw", "dma"} THEN rec' = [rec EXCEPT !.ph = "acc"] /\ UNCHANGED <<hold, px, stale, alone>>
           ELSE LET v == Src  L0 == {x \in rec.R : v \notin hold[x] /\ x \notin rec.N}  more == "breath" \in Opt /\ Cardinality(L0) > 1  L == IF more THEN {CHOOSE x \in L0 : \A y \in L0 : x <= y} ELSE L0  h == [x \in X |-> IF x \in L THEN hold[x] \cup {v} ELSE hold[x]] IN
             /\ hold' = h /\ alone' = [w \in Views |-> alone[w] /\ \A x \in X : h[x] = {w}]
             /\ stale' = [stale EXCEPT ![v] = IF (\A x \in X : v \in h[x] /\ (note[x] = 0 \/ "clear-noted" \in Bad)) /\ "clear-late" \notin Bad THEN FALSE ELSE @]
             /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in L /\ Pick(x) # 0 THEN Val(Pick(x), x) ELSE px[v][x]]]
             /\ rec' = [rec EXCEPT !.ph = IF more THEN "slow" ELSE "read", !.N = IF more THEN @ \cup L ELSE {}, !.rd = @ \cup {x \in L : Pick(x) = 0}]
        /\ UNCHANGED <<due, note, cv, mem, truth, sv, page, lease, th, stripe, ask, nop, nst, err>>
Read == /\ rec.ph = "read" /\ px' = [px EXCEPT ![Src] = [x \in X |-> IF x \in rec.rd THEN mem[x] ELSE px[Src][x]]] /\ rec' = [rec EXCEPT !.ph = "acc", !.rd = {}]
        /\ stale' = IF "clear-late" \in Bad /\ rec.R = X THEN [stale EXCEPT ![rec.v] = FALSE] ELSE stale
        /\ UNCHANGED <<hold, due, note, alone, cv, mem, truth, sv, page, lease, th, stripe, ask, nop, nst, err>>
Old == \E x \in rec.R : px[Src][x] < rec.base[x]
End == rec' = None /\ lease' = FALSE
Use == /\ rec.ph = "acc" /\ rec.k = "use" /\ End /\ Flag(IF Old THEN "use" ELSE "") /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, th, stripe, ask, nop, nst>>

DrawOne == /\ "breath" \in Opt /\ rec.ph = "acc" /\ rec.k = "draw" /\ Flag(IF rec.N = {} /\ Old THEN "use" ELSE "")
           /\ LET x == CHOOSE y \in rec.R \ rec.N : \A z \in rec.R \ rec.N : y <= z  v == rec.v  last == rec.R \ rec.N = {x}
                  h == [hold EXCEPT ![x] = IF v \in hold[x] THEN {v} ELSE @] IN
              \E hit \in BOOLEAN : LET real == hit /\ (v \in hold[x] \/ x \notin rec.race) IN
              /\ truth' = [truth EXCEPT ![x] = IF real THEN @ + 1 ELSE @] /\ px' = [px EXCEPT ![v][x] = IF hit THEN IF real THEN truth[x] + 1 ELSE 0 ELSE @]
              /\ hold' = h /\ stale' = [w \in Views |-> stale[w] \/ (w \in hold[x] /\ w \notin h[x])]
              /\ alone' = [w \in Views |-> \A y \in X : h[y] = {w} /\ note[y] = 0]
              /\ IF last THEN End ELSE rec' = [rec EXCEPT !.N = @ \cup {x}] /\ UNCHANGED lease
           /\ UNCHANGED <<due, note, cv, mem, sv, page, th, stripe, ask, nop, nst>>
Draw == /\ ("breath" \in Opt => rec.ph = "lone") /\ rec.ph \in {"acc", "lone"} /\ rec.k = "draw" /\ End /\ Flag(IF Old THEN "use" ELSE "")
        /\ \E H \in SUBSET rec.R :
           LET v == rec.v  real(x) == x \in H /\ (v \in hold[x] \/ x \notin rec.race)  h == [x \in X |-> IF x \in rec.R /\ v \in hold[x] THEN {v} ELSE hold[x]] IN
           /\ truth' = [x \in X |-> IF real(x) THEN truth[x] + 1 ELSE truth[x]]
           /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN IF real(x) THEN truth[x] + 1 ELSE 0 ELSE px[v][x]]]
           /\ IF rec.ph = "lone" THEN UNCHANGED <<hold, stale, alone>>
              ELSE /\ hold' = h /\ stale' = [w \in Views |-> stale[w] \/ \E x \in X : w \in hold[x] /\ w \notin h[x]]
                   /\ alone' = [w \in Views |-> IF w = v THEN \A x \in X : h[x] = {v} /\ note[x] = 0 ELSE alone[w] /\ \A x \in X : h[x] = {w}]
        /\ UNCHANGED <<due, note, cv, mem, sv, page, th, stripe, ask, nop, nst>>
Cap(v) == {x \in X : v \in hold[x] /\ 0 \notin hold[x] /\ hold[x] \cap Names = {}}

Sure == /\ rec.ph = "acc" /\ rec.k \in {"sure", "dma"} /\ End /\ Flag(IF rec.k = "dma" /\ Old THEN "use" ELSE "")
        /\ LET v == rec.v  h == [x \in X |-> IF x \in rec.R THEN {v} ELSE hold[x]]  nn == [x \in X |-> IF x \in rec.R THEN 0 ELSE note[x]]  all == \A x \in X : v \in h[x] /\ nn[x] = 0 IN
           /\ truth' = [x \in X |-> IF x \in rec.R THEN truth[x] + 1 ELSE truth[x]] /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in rec.R THEN truth[x] + 1 ELSE px[v][x]]]
           /\ hold' = h /\ note' = nn /\ cv' = [w \in Views |-> [x \in X |-> IF w = v /\ Whole THEN 0 ELSE cv[w][x]]]
           /\ stale' = [w \in Views |-> IF w = v THEN (IF "sure-clears" \in Opt /\ (all \/ "sure-blind" \in Bad) THEN FALSE ELSE stale[w]) ELSE stale[w] \/ \E x \in X : w \in hold[x] /\ w \notin h[x]]
           /\ alone' = [w \in Views |-> IF w = v THEN \A x \in X : h[x] = {v} /\ nn[x] = 0 ELSE alone[w] /\ \A x \in X : h[x] = {w}]
        /\ UNCHANGED <<due, mem, sv, page, th, stripe, ask, nop, nst>>

Move == /\ rec.ph = "acc" /\ rec.k = "move" /\ (\E x \in X : hold[x] = {rec.v} => TRUE) /\ End
        /\ LET v == rec.v  s0 == SaveOf(v)  C == Cap(v)  h1 == [x \in X |-> IF x \in C THEN hold[x] \cup {s0} ELSE hold[x]]  h == [x \in X |-> h1[x] \ {v}] IN
           /\ (C # {} => ~sv[s0].on) /\ hold' = h /\ due' = [x \in X |-> IF x \in C THEN Append(due[x], s0) ELSE due[x]]
           /\ sv' = IF C = {} THEN sv ELSE [sv EXCEPT ![s0] = [on |-> TRUE, known |-> TRUE, sent |-> FALSE, b |-> [x \in X |-> IF x \in C THEN px[v][x] ELSE -1]]]
           /\ stale' = [stale EXCEPT ![v] = "move-clean" \notin Bad] /\ alone' = [w \in Views |-> alone[w] /\ w # v] /\ px' = [px EXCEPT ![v] = [x \in X |-> 0]] /\ cv' = [cv EXCEPT ![v] = [x \in X |-> 0]]
        /\ UNCHANGED <<note, mem, truth, page, th, stripe, ask, nop, nst, err>>

MoveRoom == /\ rec.ph = "acc" /\ rec.k = "move" /\ "move-unsent" \notin Bad /\ Cap(rec.v) # {} /\ sv[SaveOf(rec.v)].on /\ ~sv[SaveOf(rec.v)].sent
            /\ sv' = [s \in Names |-> [sv[s] EXCEPT !.sent = sv[s].on]] /\ UNCHANGED <<rec, lease>> /\ Rest
Spared(v) == rec.k # "idle" /\ v \in {rec.v, Src, rec.u} /\ ("busy" \in Opt \/ rec.ph \in {"read", "second-order", "s3"})
ForgetOne == /\ "forget" \in Opt /\ \E x \in X, v \in Views : v \in hold[x] /\ hold[x] # {v} /\ ~Spared(v)
                /\ LET h == [hold EXCEPT ![x] = @ \ {v}] IN hold' = h /\ Flags(h)
             /\ UNCHANGED <<due, note, px, cv, mem, truth, sv, page, lease, rec, th, stripe, ask, nop, nst, err>>
Clear == /\ rec.ph = "acc" /\ rec.k = "clear" /\ End
         /\ \E H \in SUBSET rec.R :
            LET v == rec.v  h == [x \in X |-> IF x \in rec.R /\ v \in hold[x] THEN {v} ELSE hold[x]]  M == {x \in rec.R : v \notin hold[x]} IN
            /\ truth' = [x \in X |-> IF x \in H THEN truth[x] + 1 ELSE truth[x]] /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN truth[x] + 1 ELSE px[v][x]]]
            /\ cv' = [cv EXCEPT ![v] = [x \in X |-> IF x \in H /\ M # {} THEN truth[x] + 1 ELSE 0]] /\ note' = [x \in X |-> IF x \in M THEN v ELSE note[x]] /\ hold' = h
            /\ stale' = [w \in Views |-> stale[w] \/ (\E x \in X : w \in hold[x] /\ w \notin h[x]) \/ ("note-marks" \in Opt /\ \E x \in M : w \in hold[x])]
            /\ alone' = [w \in Views |-> alone[w] /\ (\A x \in X : h[x] = {w}) /\ ("note-marks" \in Opt => \A x \in M : w \notin hold[x])]
         /\ UNCHANGED <<due, mem, sv, page, th, stripe, ask, nop, nst, err>>
Query == /\ rec.ph = "acc" /\ rec.k = "query" /\ End
         /\ LET h == [x \in X |-> IF x \in rec.R THEN {QN} ELSE hold[x]] IN hold' = h /\ Flags(h)
         /\ truth' = [x \in X |-> IF x \in rec.R THEN truth[x] + 1 ELSE truth[x]] /\ note' = [x \in X |-> IF x \in rec.R THEN 0 ELSE note[x]] /\ due' = [x \in X |-> IF x \in rec.R THEN Append(due[x], QN) ELSE due[x]]
         /\ sv' = [sv EXCEPT ![QN] = [NoSave EXCEPT !.on = TRUE, !.b = [x \in X |-> IF x \in rec.R THEN truth[x] + 1 ELSE -1]]]
         /\ UNCHANGED <<px, cv, mem, page, th, stripe, ask, nop, nst, err>>
Record(v) == LET s == SaveOf(v)  C == Cap(v)  h == [x \in X |-> IF x \in C THEN hold[x] \cup {s} ELSE hold[x]] IN
  /\ ~sv[s].on /\ hold' = h /\ Flags(h) /\ due' = [x \in X |-> IF x \in C THEN Append(due[x], s) ELSE due[x]]
  /\ sv' = IF C = {} THEN sv ELSE [sv EXCEPT ![s] = [on |-> TRUE, known |-> TRUE, sent |-> FALSE, b |-> [x \in X |-> IF x \in C THEN px[v][x] ELSE -1]]]
Save == rec.ph = "acc" /\ rec.k = "save" /\ Record(rec.v) /\ End /\ UNCHANGED <<note, px, cv, mem, truth, page, th, stripe, ask, nop, nst, err>>
AskSave == /\ rec.ph = "acc" /\ rec.k = "ask" /\ \E v \in Views : Cap(v) # {} /\ Record(v) /\ rec' = [rec EXCEPT !.ph = "acc"] /\ UNCHANGED <<note, px, cv, mem, truth, page, lease, th, stripe, ask, nop, nst, err>>

AskRoom == /\ rec.ph = "acc" /\ rec.k = "ask" /\ "room-unsent" \notin Bad /\ (\E v \in Views : Cap(v) # {} /\ sv[SaveOf(v)].on /\ ~sv[SaveOf(v)].sent)
           /\ sv' = [s \in Names |-> [sv[s] EXCEPT !.sent = sv[s].on]] /\ UNCHANGED <<rec, lease>> /\ Rest

AskEnd == /\ rec.ph = "acc" /\ rec.k = "ask" /\ (\A v \in Views : Cap(v) = {}) /\ End /\ sv' = (IF "ask-unsent" \in Bad THEN sv ELSE [s \in Names |-> [sv[s] EXCEPT !.sent = sv[s].on]])
          /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, page, th, stripe, ask, nop, nst, err>>

SaveBeside == /\ "save-beside" \in Bad /\ rec.ph = "lone" /\ \E v \in Views : Cap(v) # {} /\ Record(v)
              /\ UNCHANGED <<note, px, cv, mem, truth, page, lease, rec, th, stripe, ask, nop, nst, err>>
Submit == rec.k = "idle" /\ (\E s \in Names : sv[s].on /\ ~sv[s].sent) /\ sv' = [s \in Names |-> [sv[s] EXCEPT !.sent = sv[s].on]] /\ UNCHANGED <<rec, lease>> /\ Rest

----------------------------------------------------------------------------

Known == sv[QN].on /\ sv[QN].sent /\ ~sv[QN].known /\ sv' = [sv EXCEPT ![QN].known = TRUE] /\ UNCHANGED <<rec, lease>> /\ Rest
Land == \E s \in Names : /\ stripe = 0 /\ sv[s].on /\ sv[s].sent /\ sv[s].known
  /\ LET D == {x \in X : In(s, due[x])}  h == [x \in X |-> IF s \in hold[x] THEN (hold[x] \ {s}) \cup (IF x \in D THEN {0} ELSE {}) ELSE hold[x]] IN
     /\ mem' = [x \in X |-> IF x \in D THEN sv[s].b[x] ELSE mem[x]] /\ Flag(IF \E x \in D : sv[s].b[x] < mem[x] THEN "back" ELSE "")
     /\ due' = [x \in X |-> IF x \in D THEN SubSeq(due[x], Pos(s, due[x]) + 1, Len(due[x])) ELSE due[x]] /\ hold' = h /\ Flags(h) /\ sv' = [sv EXCEPT ![s] = NoSave]
  /\ UNCHANGED <<note, px, cv, truth, page, lease, rec, th, stripe, ask, nop, nst>>

----------------------------------------------------------------------------

Race(A) == rec' = IF rec.k = "idle" THEN rec ELSE [rec EXCEPT !.race = @ \cup A]

GEarly(t) == /\ "look-before-write" \in Bad /\ th[t].st = "want" /\ th[t].kind = "exact" /\ th' = [th EXCEPT ![t].tried = mark] /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, stripe, ask, nop, nst, err>>
GStart(t) == /\ th[t].st = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ \E x \in X, k \in Kinds : th' = [th EXCEPT ![t] = [st |-> "want", x |-> x, kind |-> k, tried |-> FALSE]]
             /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, stripe, ask, nop, err>>
GNative(t) == /\ th[t].st = "want" /\ page \in {"open", "closing"}
              /\ LET x == th[t].x IN mem' = [mem EXCEPT ![x] = truth[x] + 1] /\ truth' = [truth EXCEPT ![x] = @ + 1] /\ Race({x})
              /\ th' = [th EXCEPT ![t] = Idle] /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, sv, page, lease, stripe, ask, nop, nst, err>>
GWrite(t) == /\ th[t].st = "want" /\ th[t].kind = "exact" /\ page \in {"closed", "opening"} /\ stripe = 0
             /\ mem' = [mem EXCEPT ![th[t].x] = STORED] /\ stripe' = t /\ th' = [th EXCEPT ![t].st = "wrote", ![t].tried = IF "look-before-write" \in Bad THEN @ ELSE FALSE]
             /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, truth, sv, page, lease, rec, ask, nop, nst, err>>

GLook(t) == /\ "mark" \in Opt /\ th[t].st = "wrote"
            /\ IF (IF "look-before-write" \in Bad THEN th[t].tried ELSE mark) THEN th' = [th EXCEPT ![t].st = "heard"] /\ UNCHANGED <<truth, mem, px, rec, stripe>>
               ELSE LET x == th[t].x  over == 0 \notin hold[x] \/ (note[x] # 0 /\ cv[note[x]][x] # 0)  mine == mem[x] = STORED /\ ~over  n == IF mine THEN truth[x] + 1 ELSE truth[x] - 1 IN
                    /\ truth' = [truth EXCEPT ![x] = IF mine THEN n ELSE @] /\ mem' = [mem EXCEPT ![x] = IF @ = STORED THEN n ELSE @]
                    /\ px' = [v \in Views |-> [px[v] EXCEPT ![x] = IF @ = STORED THEN n ELSE @]] /\ Race({x}) /\ stripe' = 0 /\ th' = [th EXCEPT ![t] = Idle]
            /\ UNCHANGED <<hold, due, note, stale, alone, cv, sv, page, lease, ask, nop, nst, err>>
GTell(t) == /\ th[t].st = (IF "mark" \in Opt THEN "heard" ELSE "wrote")
            /\ LET x == th[t].x  mine == mem[x] = STORED  n == IF mine THEN truth[x] + 1 ELSE truth[x] - 1  h == [hold EXCEPT ![x] = {0}] IN
               /\ truth' = [truth EXCEPT ![x] = IF mine THEN n ELSE @] /\ mem' = [mem EXCEPT ![x] = IF mine THEN n ELSE @]
               /\ px' = [v \in Views |-> [px[v] EXCEPT ![x] = IF @ = STORED THEN n ELSE @]]
               /\ hold' = h /\ Flags(h) /\ due' = [due EXCEPT ![x] = <<>>] /\ note' = [note EXCEPT ![x] = 0] /\ Race({x})
            /\ stripe' = 0 /\ th' = [th EXCEPT ![t] = Idle] /\ UNCHANGED <<cv, sv, page, lease, ask, nop, nst, err>>

GOpen1(t) == /\ th[t].st = "want" /\ ~th[t].tried /\ page = "closed" /\ page' = "opening" /\ th' = [th EXCEPT ![t].st = "p1"]
             /\ IF "p-stripe" \in Bad THEN stripe = 0 /\ stripe' = t ELSE UNCHANGED stripe
             /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, lease, rec, ask, nop, nst, err>>
GOpen2(t) == /\ th[t].st = "p1" /\ (lease => "no-lease" \in Bad) /\ th' = [th EXCEPT ![t].st = "p2"] /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, stripe, ask, nop, nst, err>>
GOpen3(t) == /\ th[t].st = "p2" /\ (stripe \in {0, t} \/ "opening-no-stripe" \in Bad)
             /\ stripe' = (IF stripe = t THEN 0 ELSE stripe)
             /\ IF Ready THEN LET h == [x \in X |-> {0}] IN page' = "open" /\ hold' = h /\ Flags(h) /\ th' = [th EXCEPT ![t].st = "want"] /\ UNCHANGED ask
                ELSE /\ page' = "closed" /\ UNCHANGED <<hold, stale, alone>>
                     /\ IF th[t].kind = "exact" THEN th' = [th EXCEPT ![t].st = "want", ![t].tried = TRUE] /\ UNCHANGED ask
                        ELSE th' = [th EXCEPT ![t].st = "waits"] /\ ask' = ("unasked" \notin Bad)
             /\ UNCHANGED <<due, note, px, cv, mem, truth, sv, lease, rec, nop, nst, err>>

GWoken(t) == /\ th[t].st = "waits" /\ (Ready \/ page \in {"open", "closing"}) /\ th' = [th EXCEPT ![t].st = "want"] /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, stripe, ask, nop, nst, err>>
GAgain(t) == /\ th[t].st = "waits" /\ "ask-once" \notin Bad /\ ~Ready /\ ~ask /\ rec.k = "idle" /\ (\A s \in Names : ~sv[s].on \/ ~sv[s].sent) /\ ask' = TRUE
             /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, th, stripe, nop, nst, err>>

GameGo == \E t \in Threads : GNative(t) \/ GWrite(t) \/ GLook(t) \/ GTell(t) \/ GOpen1(t) \/ GOpen2(t) \/ GOpen3(t) \/ GWoken(t) \/ GAgain(t)
Go == Asked \/ Start \/ Late \/ Held \/ Back \/ Wait \/ Waited \/ Close \/ Settle1 \/ Settle2 \/ Settle3 \/ Take \/ Read \/ Use \/ Draw \/ DrawOne \/ Sure \/ Move \/ MoveRoom \/ Clear \/ Query \/ Save \/ AskSave \/ AskRoom \/ AskEnd \/ Known \/ Land \/ GameGo
Plain == \A x \in X : hold[x] = {0} /\ due[x] = <<>> /\ note[x] = 0

Marks == LET empty == IF "unmark-early" \in Bad THEN \E x \in X : hold'[x] = {0} /\ due'[x] = <<>> /\ note'[x] = 0 /\ hold[x] # {0} ELSE Plain' IN
         IF "mark" \notin Opt THEN UNCHANGED <<mark, tomark>> ELSE mark' = (mark /\ ~empty) /\ tomark' = (~mark /\ ~Plain')
DoMark == tomark /\ ("mark-late" \in Bad => rec.ph # "read") /\ mark' = TRUE /\ tomark' = FALSE /\ UNCHANGED <<hold, due, note, stale, alone, px, cv, mem, truth, sv, page, lease, rec, th, stripe, ask, nop, nst, err>>

Beside == Known \/ (("mark-late" \in Bad) /\ Read) \/ \E t \in Threads : GStart(t) \/ GNative(t) \/ GEarly(t) \/ GWrite(t) \/ GLook(t) \/ GOpen1(t) \/ GOpen2(t)
Next == DoMark \/ (tomark /\ Beside /\ Marks) \/ (~tomark /\ (Go \/ ForgetOne \/ Begin \/ SaveBeside \/ Submit \/ \E t \in Threads : GStart(t) \/ GEarly(t)) /\ Marks)
Spec == Init /\ [][Next]_vars

----------------------------------------------------------------------------
NoOldUse == err # "use"
NeverBack == err # "back"
Content(n, x) == IF n = 0 THEN mem[x] ELSE Val(n, x)
I1 == \A x \in X : note[x] = 0 => \A n \in hold[x] : (rec.ph \in {"read", "slow"} /\ n = Src /\ x \in rec.rd) \/ Content(n, x) \in {truth[x], STORED}
I2 == \A x \in X : hold[x] # {}
I4 == \A x \in X : 0 \notin hold[x] \/ due[x] # <<>> \/ note[x] # 0 => page \notin {"open", "closing"}

FlagsTrue == \A v \in Views : (~stale[v] => \A x \in X : v \in hold[x]) /\ (alone[v] => \A x \in X : hold[x] = {v})

Marked == "mark" \in Opt /\ ~Plain => mark \/ tomark
I5 == (~ENABLED Go) /\ ~tomark => rec.k = "idle" /\ \A t \in Threads : th[t].st = "idle"

RecGo == Asked \/ Start \/ Late \/ Held \/ Back \/ Wait \/ Waited \/ Close \/ Settle1 \/ Settle2 \/ Settle3 \/ Take \/ Read \/ Use \/ Draw \/ DrawOne \/ Clear \/ Query \/ Save \/ AskSave \/ AskRoom \/ AskEnd
OneGo(t) == GNative(t) \/ GWrite(t) \/ GLook(t) \/ GTell(t) \/ GOpen1(t) \/ GOpen2(t) \/ GOpen3(t) \/ GWoken(t) \/ GAgain(t)
FairSpec == Spec /\ WF_vars(DoMark) /\ WF_vars(~tomark /\ RecGo /\ Marks) /\ WF_vars(~tomark /\ Known /\ Marks) /\ WF_vars(~tomark /\ Land /\ Marks) /\ \A t \in Threads : WF_vars(~tomark /\ OneGo(t) /\ Marks)
Ends == <>[](rec.k = "idle" /\ \A t \in Threads : th[t].st = "idle")
=============================================================================
