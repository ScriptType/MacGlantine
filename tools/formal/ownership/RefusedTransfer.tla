\* SPDX-License-Identifier: GPL-3.0-or-later
\* Determine which read guarantees remain when the only current holder cannot transfer or save its bytes.
---- MODULE RefusedTransfer ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS X, Views, Place, Ops, MaxOp, MaxSt, MaxIn, Open1, Forget, Refuse, Two, Blind, Mute, How, Fix, Bad
VARIABLES hold, due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, rec, fen, life, nop, nst, err, was, low
vars == <<hold, due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, rec, fen, life, nop, nst, err, was, low>>
STORED == 99
SaveOf(v) == v + 10
Saves == {SaveOf(v) : v \in Views}

None == [k |-> "idle", v |-> 0, R |-> {}, I |-> {}, T |-> {}, rd |-> {}, ph |-> "", u |-> 0, N |-> {}, base |-> [x \in X |-> 0], race |-> {}]
NoSave == [on |-> FALSE, b |-> [x \in X |-> -1], w |-> 0]
NoFen == [on |-> FALSE, s |-> {}, w |-> 0, n |-> [x \in X |-> 0]]
Max(a, b) == IF a > b THEN a ELSE b
In(s, q) == \E i \in 1..Len(q) : q[i] = s
Pos(s, q) == CHOOSE i \in 1..Len(q) : q[i] = s
Without(q, s) == SelectSeq(q, LAMBDA y : y # s)
Pending(x) == {i \in 1..Len(pend) : pend[i][x] # 0}
Last(x) == pend[CHOOSE i \in Pending(x) : \A j \in Pending(x) : j <= i][x]
Bytes(v, x) == IF <<v, x>> \in Blind THEN 0 ELSE px[v][x]
OnlyMute(x) == hold[x] # {} /\ hold[x] \subseteq Mute
IsOpen(u) == \E x \in X : note[x] = u
Busy == rec.ph \in {"second-order", "s3", "take", "read", "acc"}

Init == /\ hold = [x \in X |-> {0}] /\ due = [x \in X |-> <<>>] /\ note = [x \in X |-> 0]
        /\ px = [v \in Views |-> [x \in X |-> 0]] /\ mem = [x \in X |-> 1] /\ truth = [x \in X |-> 1] /\ floor = [x \in X |-> 1]
        /\ cv = [v \in Views |-> [x \in X |-> 0]] /\ sv = [s \in Saves |-> NoSave] /\ pend = <<>> /\ page = "closed"
        /\ cpu = {} /\ rec = None /\ fen = NoFen /\ life = [v \in Views |-> "live"] /\ nop = 0 /\ nst = 0 /\ err = "" /\ was = [x \in X |-> {}] /\ low = FALSE
Flag(e) == err' = IF err = "" \/ e = "back" THEN e ELSE err

----------------------------------------------------------------------------

Clean(v) == \A x \in Place[v] : v \in hold[x] /\ ("clean-note" \in Fix => note[x] = 0)
Begin ==
  /\ rec.k = "idle" /\ nop < MaxOp
  /\ \E k \in Ops, v \in Views, R \in SUBSET X, I \in SUBSET Views :
       /\ life[v] = "live" /\ R # {} /\ R \subseteq Place[v] /\ Cardinality(I) <= MaxIn /\ v \notin I /\ \A i \in I : life[i] = "live"
       /\ (k \notin {"draw", "two", "bound"} => I = {}) /\ (k = "two" => Cardinality(I) = 1 /\ \A i \in I : R \subseteq Place[i]) /\ (k \in {"leave", "save"} => R = Place[v]) /\ (k = "fence" => v = (CHOOSE w \in Views : life[w] = "live") /\ R = Place[v] /\ ~fen.on)
       /\ (k = "save" => ~sv[SaveOf(v)].on)
       /\ (k = "win" => \A x \in R : 0 \in hold[x] /\ due[x] = <<>> /\ note[x] = 0)
       /\ LET fast == "clean" \in Fix /\ k \in {"use", "draw"} /\ \A u \in {v} \cup I : Clean(u) IN
          rec' = [None EXCEPT !.k = k, !.v = v, !.R = R, !.I = I, !.T = IF fast THEN {} ELSE IF k \in {"use", "draw", "two"} THEN {v} \cup I ELSE IF k = "bound" THEN {v} ELSE {}, !.ph = IF fast THEN IF "clean-lease" \in Fix THEN "acc" ELSE "fast" ELSE "go", !.base = truth]
  /\ nop' = nop + 1
  /\ UNCHANGED <<hold, due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, fen, life, nst, err>>

Own(v) == IF IsOpen(v) THEN {v} ELSE {}
Noted(R) == {u \in Views : \E x \in R : note[x] = u}
NeedSettle == LET v == rec.v R == rec.R IN
  CASE rec.k \in {"use", "draw", "two", "bound", "boundout"} -> (UNION {Own(u) : u \in ({v} \cup rec.I)}) \cup (IF "note" \in Bad THEN {} ELSE Noted(R))
    [] rec.k = "sure" -> IF "overwrite-own" \in Fix /\ ~({x \in X : cv[v][x] # 0 \/ note[x] = v} \subseteq R) THEN Own(v) ELSE {}
    [] rec.k = "clear" -> Own(v) \cup (IF "defer-clear-other" \in Fix THEN Noted(R) ELSE {})
    [] rec.k = "leave" -> Own(v)
    [] rec.k = "fence" -> IF "x-note" \in Bad THEN {} ELSE Noted(X)
    [] OTHER -> {}
Closes == rec.k \in {"use", "draw", "two", "bound"} \/ (rec.k \in {"sure", "clear"} /\ "overwrite-close" \in Fix)

Settle1 ==
  /\ rec.ph = "go" /\ NeedSettle # {}
  /\ LET u == IF rec.v \in NeedSettle THEN rec.v ELSE CHOOSE w \in NeedSettle : TRUE
         N == {x \in X : note[x] = u} IN
     \E src \in [N -> Views \cup Saves \cup {0}] :
       /\ \A x \in N : src[x] \in hold[x]
       /\ px' = [px EXCEPT ![u] = [x \in X |-> IF x \in N /\ src[x] # 0 THEN IF src[x] \in Views THEN Bytes(src[x], x) ELSE sv[src[x]].b[x] ELSE px[u][x]]]
       /\ rec' = [rec EXCEPT !.ph = "second-order", !.u = u, !.N = N, !.rd = {<<u, x>> : x \in {y \in N : src[y] = 0}}]
  /\ UNCHANGED <<hold, due, note, mem, truth, floor, cv, sv, pend, page, cpu, fen, life, nop, nst, err>>
Read(to) == /\ px' = [v \in Views |-> [x \in X |-> IF <<v, x>> \in rec.rd THEN IF Pending(x) # {} THEN Last(x) ELSE mem[x] ELSE px[v][x]]]
            /\ rec' = [rec EXCEPT !.rd = {}, !.ph = to]
            /\ UNCHANGED <<hold, due, note, mem, truth, floor, cv, sv, pend, page, cpu, fen, life, nop, nst, err>>
Settle2 == rec.ph = "second-order" /\ Read("s3")

Settle3 ==
  /\ rec.ph = "s3"
  /\ LET u == rec.u  D == {x \in rec.N : "settle-clear-still" \in Fix => note[x] = u} IN
     /\ px' = [px EXCEPT ![u] = [x \in X |-> IF cv[u][x] # 0 THEN cv[u][x] ELSE px[u][x]]]
     /\ hold' = [x \in X |-> IF x \in D THEN {u} ELSE hold[x]]
     /\ note' = [x \in X |-> IF x \in D THEN 0 ELSE note[x]]
     /\ cv' = [cv EXCEPT ![u] = [x \in X |-> 0]]
  /\ rec' = [rec EXCEPT !.ph = "go", !.u = 0, !.N = {}]
  /\ UNCHANGED <<due, mem, truth, floor, sv, pend, page, cpu, fen, life, nop, nst, err>>

Close ==
  /\ rec.ph = "go" /\ NeedSettle = {}
  /\ IF ~Closes \/ page = "closed" THEN /\ rec' = [rec EXCEPT !.ph = IF rec.T # {} THEN "take" ELSE "acc"] /\ UNCHANGED <<page, hold, due, note>>
     ELSE IF page = "open" THEN page' = "closing" /\ UNCHANGED <<rec, hold, due, note>>
     ELSE /\ page = "closing" /\ page' = "closed" /\ UNCHANGED rec
          /\ IF "close-silent" \in Bad THEN UNCHANGED <<hold, due, note>> ELSE hold' = [x \in X |-> {0}] /\ due' = [x \in X |-> <<>>] /\ note' = [x \in X |-> 0]
  /\ UNCHANGED <<px, mem, truth, floor, cv, sv, pend, cpu, fen, life, nop, nst, err>>

Take ==
  /\ rec.ph = "take" /\ rec.T # {}
  /\ \E u \in rec.T, no \in (IF Refuse THEN BOOLEAN ELSE {FALSE}) :
     LET all == {x \in rec.R \cap Place[u] : u \notin hold[x]}  L == {x \in all : ~OnlyMute(x)}  F == all \ L  u_out(y) == u \notin was[y] IN
     /\ (no => L # {})
     /\ \E src \in [L -> Views \cup Saves \cup {0}] :
        /\ \A x \in L : src[x] \in hold[x] \ Mute
        /\ IF no THEN /\ src = [x \in L |-> CHOOSE h \in hold[x] : TRUE] /\ UNCHANGED <<px, hold>> /\ rec' = [rec EXCEPT !.T = @ \ {u}, !.ph = "read"]
           ELSE /\ px' = [px EXCEPT ![u] = [x \in X |-> IF x \in F /\ How = "best" /\ due[x] # <<>> THEN sv[due[x][Len(due[x])]].b[x] ELSE IF x \in F /\ How = "was" /\ u \notin was[x] /\ (was[x] \cap Views # {} \/ was[x] \cap Saves # {} \/ (was[x] = {} /\ due[x] # <<>>)) THEN (IF was[x] \cap Views # {} THEN px[CHOOSE w \in was[x] \cap Views : TRUE][x] ELSE IF was[x] \cap Saves # {} THEN sv[CHOOSE q \in was[x] \cap Saves : TRUE].b[x] ELSE sv[due[x][Len(due[x])]].b[x]) ELSE IF x \in L /\ src[x] # 0 THEN IF src[x] \in Views THEN Bytes(src[x], x) ELSE sv[src[x]].b[x] ELSE px[u][x]]]
                /\ hold' = [x \in X |-> IF x \in L THEN hold[x] \cup {u} ELSE hold[x]]
                /\ rec' = [rec EXCEPT !.T = @ \ {u}, !.ph = "read", !.rd = {<<u, x>> : x \in {y \in L : src[y] = 0} \cup (IF How = "memory" THEN F ELSE IF How = "best" THEN {y \in F : due[y] = <<>>} ELSE IF How = "was" THEN {y \in F : u_out(y) /\ (was[y] = {0} \/ (was[y] = {} /\ due[y] = <<>>))} ELSE {})}]
  /\ UNCHANGED <<due, note, mem, truth, floor, cv, sv, pend, page, cpu, fen, life, nop, nst, err>>
TakeRead == rec.ph = "read" /\ Read(IF rec.T # {} THEN "take" ELSE "acc")

Old == \E u \in ({rec.v} \cup rec.I) : \E x \in rec.R \cap Place[u] : <<u, x>> \notin Blind /\ px[u][x] < rec.base[x]
Can == {x \in rec.R : <<rec.v, x>> \notin Blind}
Done == rec' = None

Drop == /\ rec.ph \in {"acc", "fast"} /\ rec.k \in {"draw", "two", "bound", "boundout", "sure", "clear", "win"} /\ Done
        /\ UNCHANGED <<hold, due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, fen, life, nop, nst, err>>
Use == /\ rec.ph \in {"acc", "fast"} /\ rec.k = "use" /\ Done /\ Flag(IF Old THEN "use" ELSE "")
       /\ UNCHANGED <<hold, due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, fen, life, nop, nst>>
Draw ==
  /\ rec.ph \in {"acc", "fast"} /\ rec.k = "draw" /\ Done /\ Flag(IF Old THEN "use" ELSE "")
  /\ \E H \in SUBSET Can :
     LET v == rec.v  has(x) == v \in hold[x] \/ (How # "nothing" /\ OnlyMute(x))  real(x) == x \in H /\ (has(x) \/ x \notin rec.race) IN
     /\ truth' = [x \in X |-> IF real(x) THEN truth[x] + 1 ELSE truth[x]]
     /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN IF real(x) THEN truth[x] + 1 ELSE 0 ELSE px[v][x]]]
     /\ hold' = [x \in X |-> IF x \in rec.R /\ has(x) THEN {v} ELSE hold[x]]
  /\ UNCHANGED <<due, note, mem, floor, cv, sv, pend, page, cpu, fen, life, nop, nst>>

Bound ==
  /\ rec.ph = "acc" /\ rec.k \in {"bound", "boundout"} /\ Done
  /\ LET v == rec.v  seen == IF rec.k = "boundout" THEN {} ELSE {v} \cup (IF "bound-read" \in Bad THEN rec.I ELSE {}) IN
     /\ Flag(IF \E u \in seen : \E x \in rec.R \cap Place[u] : px[u][x] < rec.base[x] THEN "use" ELSE "")
     /\ \E H \in SUBSET rec.R :
        LET real(x) == x \in H /\ (v \in hold[x] \/ x \notin rec.race) IN
        /\ truth' = [x \in X |-> IF real(x) THEN truth[x] + 1 ELSE truth[x]]
        /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN IF real(x) THEN truth[x] + 1 ELSE 0 ELSE px[v][x]]]
        /\ hold' = [x \in X |-> IF x \in rec.R /\ v \in hold[x] THEN {v} ELSE hold[x] \cup (IF "bound-holds" \in Bad THEN {i \in rec.I : x \in Place[i]} ELSE {})]
  /\ UNCHANGED <<due, note, mem, floor, cv, sv, pend, page, cpu, fen, life, nop, nst>>

Twice ==
  /\ rec.ph = "acc" /\ rec.k = "two" /\ Done /\ Flag(IF Old THEN "use" ELSE "")
  /\ \E H \in SUBSET rec.R, K \in SUBSET rec.R :
     LET v == rec.v  w == CHOOSE i \in rec.I : TRUE
         rv(x) == x \in H /\ (Two \in {"cover-overwrite", "merge-text"} \/ v \in hold[x] \/ x \notin rec.race)  rw(x) == x \in K /\ (Two \in {"cover-overwrite", "merge-text"} \/ w \in hold[x] \/ x \notin rec.race)
         one(x) == truth[x] + 1  last(x) == truth[x] + (IF rv(x) THEN 2 ELSE 1) IN
     /\ (Two \in {"cover", "cover-overwrite"} => K = rec.R)
     /\ truth' = [x \in X |-> IF rw(x) THEN last(x) ELSE IF rv(x) THEN one(x) ELSE truth[x]]
     /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN IF rv(x) THEN one(x) ELSE 0 ELSE px[v][x]],
                         ![w] = [x \in X |-> IF x \in K THEN IF rw(x) THEN last(x) ELSE 0 ELSE IF rv(x) /\ (Two = "merge-text" \/ (Two = "merge" /\ w \in hold[x])) THEN one(x) ELSE px[w][x]]]
     /\ hold' = [x \in X |-> IF x \in rec.R /\ Two \in {"cover-overwrite", "merge-text"} THEN {w} ELSE IF x \notin rec.R \/ {v, w} \cap hold[x] = {} THEN hold[x] ELSE IF {v, w} \subseteq hold[x] /\ Two = "strike" THEN {0} ELSE IF w \in hold[x] THEN {w} ELSE {v}]
  /\ UNCHANGED <<due, note, mem, floor, cv, sv, pend, page, cpu, fen, life, nop, nst>>
Sure ==
  /\ rec.ph = "acc" /\ rec.k = "sure" /\ Done
  /\ truth' = [x \in X |-> IF x \in Can THEN truth[x] + 1 ELSE truth[x]]
  /\ px' = [px EXCEPT ![rec.v] = [x \in X |-> IF x \in Can THEN truth[x] + 1 ELSE px[rec.v][x]]]
  /\ hold' = [x \in X |-> IF x \in rec.R THEN {rec.v} ELSE hold[x]]
  /\ note' = [x \in X |-> IF x \in rec.R THEN 0 ELSE note[x]]
  /\ UNCHANGED <<due, mem, floor, cv, sv, pend, page, cpu, fen, life, nop, nst, err>>
Clear ==
  /\ rec.ph = "acc" /\ rec.k = "clear" /\ Done
  /\ \E H \in SUBSET rec.R :
     LET v == rec.v IN
     /\ truth' = [x \in X |-> IF x \in H THEN truth[x] + 1 ELSE truth[x]]
     /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN truth[x] + 1 ELSE px[v][x]]]
     /\ hold' = [x \in X |-> IF x \in rec.R /\ v \in hold[x] THEN {v} ELSE hold[x]]
     /\ note' = [x \in X |-> IF x \in rec.R /\ v \notin hold[x] THEN v ELSE note[x]]
     /\ cv' = [cv EXCEPT ![v] = [x \in X |-> IF x \in H /\ \E y \in rec.R : v \notin hold[y] THEN truth[x] + 1 ELSE 0]]
  /\ UNCHANGED <<due, mem, floor, sv, pend, page, cpu, fen, life, nop, nst, err>>

Window ==
  /\ rec.ph = "acc" /\ rec.k = "win" /\ Done
  /\ \A x \in rec.R : 0 \in hold[x] /\ due[x] = <<>> /\ note[x] = 0
  /\ \E H \in SUBSET rec.R :
     /\ truth' = [x \in X |-> IF x \in H THEN truth[x] + 1 ELSE truth[x]]
     /\ pend' = Append(pend, [x \in X |-> IF x \in H THEN truth[x] + 1 ELSE 0])
     /\ hold' = [x \in X |-> IF x \in rec.R THEN {0} ELSE hold[x]]
  /\ UNCHANGED <<due, note, px, mem, floor, cv, sv, page, cpu, fen, life, nop, nst, err>>
WindowDone ==
  /\ pend # <<>>
  /\ mem' = [x \in X |-> IF pend[1][x] # 0 THEN pend[1][x] ELSE mem[x]]
  /\ Flag(IF \E x \in X : pend[1][x] # 0 /\ (pend[1][x] < floor[x]) THEN "back" ELSE "")
  /\ pend' = Tail(pend) /\ sv' = [s \in Saves |-> [sv[s] EXCEPT !.w = IF @ > 0 THEN @ - 1 ELSE 0]] /\ fen' = [fen EXCEPT !.w = IF @ > 0 THEN @ - 1 ELSE 0]
  /\ UNCHANGED <<hold, due, note, px, truth, floor, cv, page, cpu, rec, life, nop, nst>>

CapSet(v) == {x \in (IF v \in Mute THEN {} ELSE Place[v]) : v \in hold[x] /\ 0 \notin hold[x] /\ hold[x] \cap Saves = {}}
Record(v) == LET s == SaveOf(v)  C == CapSet(v) IN
  /\ ~sv[s].on
  /\ sv' = IF C = {} THEN sv ELSE [sv EXCEPT ![s] = [on |-> TRUE, b |-> [x \in X |-> IF x \in C THEN Bytes(v, x) ELSE -1], w |-> Len(pend)]]
  /\ hold' = [x \in X |-> IF x \in C THEN hold[x] \cup {s} ELSE hold[x]]
  /\ due' = [x \in X |-> IF x \in C THEN Append(due[x], s) ELSE due[x]]
Save == /\ rec.ph = "acc" /\ rec.k = "save" /\ Record(rec.v) /\ Done
        /\ UNCHANGED <<note, px, mem, truth, floor, cv, pend, page, cpu, fen, life, nop, nst, err>>

Lack == {x \in X : ~OnlyMute(x) /\ 0 \notin hold[x] /\ (IF "x-text" \in Bad THEN due[x] = <<>> ELSE hold[x] \cap Saves = {})}
FenceSave == /\ rec.ph = "acc" /\ rec.k = "fence" /\ Lack # {} /\ \E v \in Views : (\E x \in Lack : v \in hold[x]) /\ Record(v)
             /\ UNCHANGED <<note, px, mem, truth, floor, cv, pend, page, cpu, rec, fen, life, nop, nst, err>>
Fence == /\ rec.ph = "acc" /\ rec.k = "fence" /\ Lack = {} /\ ~fen.on /\ Done
         /\ fen' = [on |-> TRUE, s |-> {s \in Saves : sv[s].on}, w |-> Len(pend), n |-> truth]
         /\ UNCHANGED <<hold, due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, life, nop, nst, err>>

Leave ==
  /\ rec.ph = "acc" /\ rec.k = "leave" /\ Done
  /\ LET v == rec.v  sole == {x \in X : hold[x] = {v}} IN
     IF "leave" \in Bad THEN hold' = [x \in X |-> IF hold[x] = {v} THEN {0} ELSE hold[x] \ {v}] /\ life' = [life EXCEPT ![v] = "gone"]
     ELSE hold' = [x \in X |-> IF x \in sole THEN IF v \in Mute /\ "mute-ghost" \notin Bad THEN {0} ELSE hold[x] ELSE hold[x] \ {v}] /\ life' = [life EXCEPT ![v] = IF sole = {} \/ (v \in Mute /\ "mute-ghost" \notin Bad) THEN "gone" ELSE "ghost"]
  /\ UNCHANGED <<due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, fen, nop, nst, err>>
GhostSave == /\ rec.k = "idle" /\ \E v \in Views : life[v] = "ghost" /\ CapSet(v) # {} /\ Record(v)
             /\ UNCHANGED <<note, px, mem, truth, floor, cv, pend, page, cpu, rec, fen, life, nop, nst, err>>
GhostEnd == \E v \in Views :
             /\ life[v] = "ghost" /\ \A x \in X : hold[x] # {v}
             /\ hold' = [x \in X |-> hold[x] \ {v}] /\ life' = [life EXCEPT ![v] = "gone"]
             /\ UNCHANGED <<due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, rec, fen, nop, nst, err>>

ForgetOne == \E x \in X, v \in Views \cup (IF "o-saves" \in Fix THEN Saves ELSE {}) :
             /\ Forget /\ v \in hold[x] /\ hold[x] # {v} /\ ("o-lease" \in Fix => ~(Busy /\ v \in ({rec.v, rec.u} \cup rec.I)))
             /\ hold' = [hold EXCEPT ![x] = @ \ {v}]
             /\ UNCHANGED <<due, note, px, mem, truth, floor, cv, sv, pend, page, cpu, rec, fen, life, nop, nst, err>>

----------------------------------------------------------------------------

Land == \E s \in Saves :
  /\ cpu = {} /\ sv[s].on /\ sv[s].w = 0 /\ ("land-needs-caches" \in Bad => rec.k = "idle")
  /\ LET newest(x) == s \in hold[x]
         D == {x \in X : In(s, due[x]) /\ ("land-newest" \in Bad => newest(x))} IN
     /\ mem' = [x \in X |-> IF x \in D THEN sv[s].b[x] ELSE mem[x]]
     /\ Flag(IF \E x \in D : sv[s].b[x] < mem[x] THEN "back" ELSE "")
     /\ due' = [x \in X |-> IF x \in D /\ "older-stays" \notin Bad THEN SubSeq(due[x], Pos(s, due[x]) + 1, Len(due[x])) ELSE Without(due[x], s)]
     /\ hold' = [x \in X |-> IF newest(x) THEN (hold[x] \ {s}) \cup (IF x \in D THEN {0} ELSE {}) ELSE hold[x]]
     /\ sv' = [sv EXCEPT ![s] = NoSave] /\ fen' = [fen EXCEPT !.s = @ \ {s}]
  /\ UNCHANGED <<note, px, truth, floor, cv, pend, page, cpu, rec, life, nop, nst>>
Release ==
  /\ fen.on /\ fen.s = {} /\ fen.w = 0
  /\ Flag(IF \E x \in X : mem[x] < fen.n[x] THEN "fence" ELSE "")
  /\ floor' = [x \in X |-> Max(floor[x], fen.n[x])] /\ fen' = NoFen
  /\ UNCHANGED <<hold, due, note, px, mem, truth, cv, sv, pend, page, cpu, rec, life, nop, nst>>

----------------------------------------------------------------------------

Over(x) == 0 \notin hold[x] \/ note[x] # 0
Before(x) == Pending(x) # {} /\ Last(x) = truth[x]
StoreWrite ==
  /\ cpu = {} /\ nst < MaxSt /\ page = "closed"
  /\ \E A \in (SUBSET X) \ {{}} : cpu' = A /\ mem' = [x \in X |-> IF x \in A THEN STORED ELSE mem[x]]
  /\ nst' = nst + 1 /\ UNCHANGED <<hold, due, note, px, truth, floor, cv, sv, pend, page, rec, fen, life, nop, err>>
StoreTell ==
  /\ cpu # {} /\ cpu' = {} /\ ("win-store" \in Fix => \A x \in cpu : ~Over(x) \/ Pending(x) = {})
  /\ LET M == {x \in cpu : (mem[x] = STORED \/ ("win-store" \in Fix /\ Over(x))) /\ ~Before(x)}
         val(x, c) == IF c # STORED THEN c ELSE IF x \in M THEN truth[x] + 1 ELSE truth[x] - 1
         deaf == "deaf" \in Bad IN
     /\ truth' = [x \in X |-> IF x \in M THEN truth[x] + 1 ELSE truth[x]] /\ floor' = [x \in X |-> IF x \in M THEN truth[x] + 1 ELSE floor[x]]
     /\ mem' = [x \in X |-> IF x \in M THEN truth[x] + 1 ELSE val(x, mem[x])] /\ px' = [v \in Views |-> [x \in X |-> val(x, px[v][x])]]
     /\ hold' = [x \in X |-> IF x \in cpu /\ ~deaf THEN {0} ELSE hold[x]]
     /\ due' = [x \in X |-> IF x \in cpu /\ ~deaf /\ "store-due" \notin Bad THEN <<>> ELSE due[x]]
     /\ note' = [x \in X |-> IF x \in cpu /\ ~deaf THEN 0 ELSE note[x]]
     /\ rec' = IF rec.k = "idle" THEN rec ELSE [rec EXCEPT !.race = @ \cup cpu]
  /\ UNCHANGED <<cv, sv, pend, page, fen, life, nop, nst, err>>
Native ==
  /\ page \in {"open", "closing"} /\ nst < MaxSt /\ nst' = nst + 1
  /\ \E x \in X : /\ mem' = [mem EXCEPT ![x] = IF Before(x) THEN truth[x] - 1 ELSE truth[x] + 1]
                  /\ truth' = [truth EXCEPT ![x] = IF Before(x) THEN @ ELSE @ + 1] /\ floor' = [floor EXCEPT ![x] = IF Before(x) THEN @ ELSE truth[x] + 1]
                  /\ rec' = IF rec.k = "idle" THEN rec ELSE [rec EXCEPT !.race = @ \cup {x}]
  /\ UNCHANGED <<hold, due, note, px, cv, sv, pend, page, cpu, fen, life, nop, err>>

Opening == /\ Open1 /\ cpu = {} /\ page = "closed" /\ nst < MaxSt /\ page' = "opening"
           /\ UNCHANGED <<hold, due, note, px, mem, truth, floor, cv, sv, pend, cpu, rec, fen, life, nop, nst, err>>
Opened ==
  /\ page = "opening" /\ (Busy => "lease" \in Bad)
  /\ IF \A x \in X : 0 \in hold[x] /\ due[x] = <<>> /\ note[x] = 0 THEN page' = "open" /\ hold' = (IF "open-silent" \in Bad THEN hold ELSE [x \in X |-> {0}]) ELSE page' = "closed" /\ UNCHANGED hold
  /\ UNCHANGED <<due, note, px, mem, truth, floor, cv, sv, pend, cpu, rec, fen, life, nop, nst, err>>

Go == Settle1 \/ Settle2 \/ Settle3 \/ Close \/ Take \/ TakeRead \/ Use \/ Draw \/ Bound \/ Twice \/ Sure \/ Clear \/ Window \/ WindowDone \/ Save \/ FenceSave \/ Fence \/ Leave \/ GhostSave \/ GhostEnd \/ Land \/ Release \/ StoreTell \/ Opened
Steps == Go \/ Begin \/ Drop \/ ForgetOne \/ StoreWrite \/ Native \/ Opening

Was == was' = [x \in X |-> IF hold'[x] = {} \/ ~(hold'[x] \subseteq Mute) THEN {}
                        ELSE LET w == IF OnlyMute(x) THEN was[x] ELSE hold[x] \ Mute IN {IF n \in Saves /\ ~sv'[n].on THEN 0 ELSE n : n \in {m \in w : m \notin Views \/ life'[m] = "live"}}]
Low == low' = (low \/ (rec.ph = "take" /\ rec'.ph = "read" /\ \E u \in rec.T \ rec'.T : \E x \in rec.R \cap Place[u] : OnlyMute(x) /\ u \notin hold[x] /\
                 LET got == IF <<u, x>> \in rec'.rd THEN mem[x] ELSE px'[u][x]  best == {mem[x]} \cup {px[w][x] : w \in {v \in Views \ Mute : life[v] = "live"}} \cup {px[u][x]} \cup {sv[due[x][k]].b[x] : k \in 1..Len(due[x])} IN
                 \E b \in best : b # STORED /\ got < b))
Next == Steps /\ Was /\ Low
NotLow == ~low
Spec == Init /\ [][Next]_vars

----------------------------------------------------------------------------
NoOldUse == err # "use"
NoOldFence == err # "fence"
NeverBack == err # "back"
Content(n, x) == IF n = 0 THEN IF Pending(x) # {} THEN Last(x) ELSE mem[x] ELSE IF n \in Views THEN px[n][x] ELSE sv[n].b[x]
I1 == \A x \in X : note[x] = 0 => \A n \in hold[x] : <<n, x>> \in rec.rd \/ Content(n, x) \in {truth[x], STORED}
I2 == \A x \in X : hold[x] # {}
DueClosed == \A x \in X : due[x] # <<>> => 0 \notin hold[x] /\ page \notin {"open", "closing"}
I4 == \A x \in X : 0 \notin hold[x] => page \notin {"open", "closing"}

I5 == (~ENABLED Go) => rec.k = "idle" /\ ~fen.on /\ \A s \in Saves : ~sv[s].on /\ \A v \in Views : life[v] # "ghost"
=============================================================================
