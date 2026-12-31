\* SPDX-License-Identifier: GPL-3.0-or-later
\* Remapping must preserve sole copies and reconcile masks, pending reports and page reopening.
---- MODULE Remap ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS X, Same, Threads, Ops, MaxOp, MaxSt, MaxF, MaxB, Opt, Bad
VARIABLES hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, rec, th, nop, nst, nf, err, sh, kn, mp, nb
vars == <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, rec, th, nop, nst, nf, err, sh, kn, mp, nb>>
Views == {1, 2}
STORED == 99
SV == 3
QN == 4
MS == 5
Saves == {SV, QN, MS}
GEN == 9
PG(x) == IF Same THEN 1 ELSE x
Pages == {PG(x) : x \in X}
B(p) == {x \in X : PG(x) = p}
PS(R) == {PG(x) : x \in R}
Place(v) == {x \in X : PG(x) \in mp[v]}
None == [k |-> "idle", v |-> 0, c |-> 0, u |-> 0, R |-> {}, ph |-> "", s |-> 0, N |-> {}, w |-> 0, e |-> FALSE, todo |-> {}, rd |-> {}, sk |-> {}, su |-> {}, base |-> [x \in X |-> 0], race |-> {}]
Idle == [st |-> "idle", x |-> 0, w |-> 0, snap |-> 0]
NoSave == [x \in X |-> -1]
Init == /\ hold = [x \in X |-> {0}] /\ due = [x \in X |-> <<>>] /\ word = [p \in Pages |-> 0] /\ bit = [x \in X |-> FALSE] /\ stale = [v \in Views |-> TRUE] /\ alone = [v \in Views |-> FALSE]
        /\ px = [v \in Views |-> [x \in X |-> 0]] /\ mem = [x \in X |-> 1] /\ truth = [x \in X |-> 1] /\ sv = [s \in Saves |-> NoSave] /\ page = [p \in Pages |-> "open"] /\ cnt = [v \in Views |-> [p \in Pages |-> FALSE]]
        /\ lk = 0 /\ fo = {} /\ rec = None /\ th = [t \in Threads |-> Idle] /\ nop = 0 /\ nst = 0 /\ nf = 0 /\ err = "" /\ sh = [x \in X |-> 0] /\ kn = FALSE /\ mp = [v \in Views |-> Pages] /\ nb = 0
Flag(e) == err' = IF err = "" THEN e ELSE err
Min(S) == CHOOSE x \in S : \A y \in S : x <= y
In(s, q) == \E i \in 1..Len(q) : q[i] = s
Pos(s, q) == CHOOSE i \in 1..Len(q) : q[i] = s
Stripe(p) == (\A t \in Threads : ~(th[t].st \notin {"idle", "want"} /\ PG(th[t].x) = p)) /\ ~(rec.k = "giveup" /\ rec.ph = "g2" /\ p \in rec.todo)
Eff(x) == IF word[PG(x)] \in Views \/ PG(x) \in fo THEN IF bit[x] THEN {0} ELSE IF sh[x] # 0 THEN {0, sh[x]} ELSE hold[x] ELSE hold[x]
Content(n, x) == IF n = 0 THEN mem[x] ELSE IF n \in Saves THEN sv[n][x] ELSE px[n][x]

Had(x) == IF PG(x) \in fo /\ sh[x] # 0 /\ "fold-quiet" \notin Bad THEN hold[x] \cup {sh[x]} ELSE hold[x]
Told(h) == /\ stale' = [v \in Views |-> stale[v] \/ \E x \in X : v \in Had(x) /\ v \notin h[x]] /\ alone' = [v \in Views |-> alone[v] /\ \A x \in Place(v) : h[x] = {v}]
Plain(h, d, p) == \A x \in B(p) : h[x] = {0} /\ d[x] = <<>>
Mask(ps) == {p \in ps : word[p] \in Views}

Unbit(h) == [x \in X |-> IF PG(x) \notin fo THEN h[x] ELSE IF bit[x] THEN {0} ELSE IF sh[x] # 0 THEN {0, sh[x]} ELSE h[x]]
MayName(h, d, v, p) == (\A x \in B(p) : h[x] \subseteq {0, v} /\ (d[x] = <<>> \/ "name-with-due" \in Bad)) /\ \E x \in B(p) : v \in h[x]
Unshare == sh' = [x \in X |-> IF PG(x) \in fo THEN 0 ELSE sh[x]] /\ UNCHANGED kn
Stay == UNCHANGED <<mp, nb>>
KeepSh == UNCHANGED <<sh, kn>>
NoBits == [x \in X |-> bit[x] /\ PG(x) \notin fo]
Debt(p) == \E x \in B(p) : sv[SV][x] # -1 \/ sv[MS][x] # -1

----------------------------------------------------------------------------

Begin == /\ rec.k = "idle" /\ nop < MaxOp /\ nop' = nop + 1
         /\ \E k \in Ops, v \in Views, R \in (SUBSET X) \ {{}} :
              /\ R \subseteq Place(v) /\ (k = "draw2" => R \subseteq Place(3 - v)) /\ (k = "leave" => R = Place(v)) /\ (k = "save" => R = Place(v)) /\ (k = "unmap" => sv[MS] = NoSave /\ \E p \in Pages : R = B(p)) /\ (k = "save" => sv[SV] = NoSave) /\ (k = "query" => v = 1 /\ Cardinality(PS(R)) = 1 /\ sv[QN] = NoSave) /\ (k = "giveup" => v = 1 /\ \E p \in Pages : R = B(p))
              /\ rec' = [None EXCEPT !.k = k, !.v = v, !.c = IF k = "draw2" THEN 3 - v ELSE v, !.u = IF k = "draw2" THEN 3 - v ELSE 0, !.R = R, !.base = truth, !.todo = PS(R),
                                     !.ph = IF k \in {"use", "draw", "draw2"} THEN "look" ELSE IF k \in {"sure", "save", "leave", "unmap"} THEN "set" ELSE IF k = "query" /\ "query-closes" \in Opt THEN "close" ELSE IF k = "giveup" THEN "g1" ELSE "acc"]
         /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, th, nst, nf, err>>

Next2(r) == IF r.k = "draw2" /\ r.c = r.u THEN [r EXCEPT !.c = r.v, !.ph = "look", !.su = r.sk, !.sk = {}, !.todo = PS(r.R)] ELSE [r EXCEPT !.ph = "acc"]
Look == /\ rec.ph = "look"
        /\ rec' = LET r == IF "exclusive-early" \in Bad /\ rec.c = rec.u THEN [rec EXCEPT !.e = alone[rec.v]] ELSE rec IN
                  IF r.c = r.v /\ r.k \in {"draw", "draw2"} /\ (alone[r.c] \/ r.e) THEN [r EXCEPT !.ph = "lone"] ELSE IF ~stale[r.c] THEN Next2(r) ELSE [r EXCEPT !.ph = "set"]
        /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>

SetDone == /\ rec.ph = "set" /\ rec' = [rec EXCEPT !.ph = IF rec.k \in {"save", "leave", "unmap"} THEN "acc" ELSE "close"]
           /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>

DoClose == /\ page' = [p \in Pages |-> IF p \in PS(rec.R) THEN "closed" ELSE page[p]] /\ cnt' = IF rec.k = "query" THEN cnt ELSE [cnt EXCEPT ![rec.c] = [p \in Pages |-> @[p] \/ p \in PS(rec.R)]]
Close == /\ rec.ph = "close" /\ DoClose /\ rec' = [rec EXCEPT !.ph = IF rec.k \in {"sure", "query"} THEN "acc" ELSE "take", !.todo = PS(rec.R)]
         /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, lk, fo, th, nop, nst, nf, err>>
LateCount == /\ rec.ph = "late" /\ DoClose /\ rec' = Next2(rec) /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, lk, fo, th, nop, nst, nf, err>>

Take0 == /\ rec.ph = "take" /\ lk = 0 /\ lk' = 9 /\ stale' = [stale EXCEPT ![rec.c] = IF rec.R = Place(rec.c) THEN FALSE ELSE @] /\ rec' = [rec EXCEPT !.ph = "page", !.todo = rec.R]
         /\ UNCHANGED <<hold, due, word, bit, alone, px, mem, truth, sv, page, cnt, fo, th, nop, nst, nf, err>>

At == Min(rec.todo)
Now == IF "breath" \in Opt THEN {At} ELSE B(PG(At)) \cap rec.todo
Word == IF rec.w # 0 THEN rec.w ELSE word[PG(At)]
Busy == rec.ph = "page" /\ fo = {} /\ rec.todo # {}
Pause == /\ "breath" \in Opt /\ Busy /\ lk' = 0 /\ rec' = [rec EXCEPT !.ph = "paused", !.w = IF "pause-no-look" \in Bad THEN word[PG(At)] ELSE 0] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, fo, th, nop, nst, nf, err>>
Resume == /\ rec.ph = "paused" /\ lk = 0 /\ lk' = 9 /\ rec' = [rec EXCEPT !.ph = "page"] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, fo, th, nop, nst, nf, err>>
TakeMask == /\ Busy /\ Word = rec.c
            /\ LET A == {x \in Now : bit[x] \/ (rec.c \notin Eff(x) /\ "bits-only" \notin Bad)} IN
               /\ bit' = [x \in X |-> bit[x] /\ x \notin A] /\ rec' = [rec EXCEPT !.todo = @ \ Now, !.rd = @ \cup A, !.w = 0] /\ sh' = [x \in X |-> IF x \in A THEN rec.c ELSE sh[x]] /\ UNCHANGED kn
               /\ alone' = [alone EXCEPT ![rec.c] = @ /\ ("shared-quiet" \in Bad \/ A = {})]
            /\ UNCHANGED <<hold, due, word, stale, px, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>
TakeFold1 == /\ Busy /\ Word \in Views /\ Word # rec.c /\ word' = [word EXCEPT ![PG(At)] = GEN] /\ fo' = {PG(At)}
             /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, rec, th, nop, nst, nf, err>>
TakeFold2 == /\ rec.ph = "page" /\ fo # {} /\ hold' = Unbit(hold) /\ Told(Unbit(hold)) /\ bit' = NoBits /\ fo' = {} /\ Unshare
             /\ UNCHANGED <<due, word, px, mem, truth, sv, page, cnt, lk, rec, th, nop, nst, nf, err>>
TakeGen == /\ Busy /\ Word \in {0, GEN}
           /\ LET v == rec.c  A == {x \in Now : v \notin hold[x]}  Q == {x \in A : hold[x] = {QN} /\ ~kn}  L == A \ Q  src(x) == IF 0 \in hold[x] THEN 0 ELSE CHOOSE n \in hold[x] : n # QN \/ hold[x] = {QN}  M == {x \in L : src(x) = 0} IN
              /\ hold' = [x \in X |-> IF x \in L THEN hold[x] \cup {v} ELSE hold[x]] /\ word' = [word EXCEPT ![PG(At)] = IF L = {} THEN @ ELSE GEN] /\ alone' = [w \in Views |-> alone[w] /\ \A x \in L : w \notin hold[x]]
              /\ stale' = [stale EXCEPT ![v] = @ \/ (Q # {} /\ "skip-clean" \notin Bad)]
              /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in L \ M THEN Content(src(x), x) ELSE @[x]]] /\ rec' = [rec EXCEPT !.todo = @ \ Now, !.rd = @ \cup M, !.sk = @ \cup Q, !.w = 0]
           /\ UNCHANGED <<due, bit, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>
TakeEnd == /\ rec.ph = "page" /\ fo = {} /\ rec.todo = {} /\ rec' = [rec EXCEPT !.ph = "read"] /\ lk' = 0 /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, fo, th, nop, nst, nf, err>>
Read == /\ rec.ph = "read" /\ px' = [px EXCEPT ![rec.c] = [x \in X |-> IF x \in rec.rd THEN mem[x] ELSE @[x]]] /\ rec' = IF "count-late" \in Bad THEN [rec EXCEPT !.ph = "late", !.rd = {}] ELSE Next2([rec EXCEPT !.rd = {}])
        /\ UNCHANGED <<hold, due, word, bit, stale, alone, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>
Old == (\E x \in rec.R \ rec.sk : px[rec.v][x] < rec.base[x]) \/ (rec.u # 0 /\ \E x \in rec.R \ rec.su : px[rec.u][x] < rec.base[x])
End == rec' = None
Use == /\ rec.ph = "acc" /\ rec.k = "use" /\ End /\ Flag(IF Old THEN "use" ELSE "") /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf>>

ToFold == IF rec.k = "sure" THEN {p \in Mask(PS(rec.R)) : word[p] # rec.v} ELSE IF rec.k \in {"query", "unmap"} THEN Mask(PS(rec.R)) ELSE Mask(Pages)
Fold1 == /\ rec.ph = "acc" /\ rec.k \in {"sure", "query", "save", "leave", "unmap"} /\ lk = 0 /\ lk' = 9 /\ word' = [p \in Pages |-> IF p \in ToFold THEN GEN ELSE word[p]] /\ fo' = ToFold /\ rec' = [rec EXCEPT !.ph = "fold"]
         /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, cnt, th, nop, nst, nf, err>>
Fold2 == /\ rec.ph = "fold" /\ Unshare /\ hold' = Unbit(hold) /\ Told(Unbit(hold)) /\ bit' = NoBits /\ fo' = {} /\ rec' = [rec EXCEPT !.ph = "rule"]
         /\ UNCHANGED <<due, word, px, mem, truth, sv, page, cnt, lk, th, nop, nst, nf, err>>

Accept == /\ ((rec.k \in {"draw", "draw2"} /\ (rec.ph = "lone" \/ (rec.ph = "acc" /\ lk = 0))) \/ (rec.k = "sure" /\ rec.ph = "rule")) /\ Flag(IF rec.k # "sure" /\ Old THEN "use" ELSE "")
          /\ LET v == rec.v  sure == rec.k = "sure" IN
             \E H \in (IF sure THEN {rec.R} ELSE SUBSET rec.R) :
             LET has(x) == sure \/ v \in Eff(x)  real(x) == x \in H /\ x \notin rec.sk /\ (has(x) \/ x \notin rec.race \/ mem[x] = STORED)
                 h == [x \in X |-> IF x \in rec.R /\ (sure \/ v \in Eff(x)) THEN {v} ELSE hold[x]]
                 enter == {p \in PS(rec.R) : word[p] # v /\ MayName(h, due, v, p)} IN
             /\ truth' = [x \in X |-> IF real(x) THEN truth[x] + 1 ELSE truth[x]] /\ px' = [px EXCEPT ![v] = [x \in X |-> IF x \in H THEN IF real(x) THEN truth[x] + 1 ELSE 0 ELSE @[x]]]
             /\ IF rec.ph = "lone" THEN End /\ UNCHANGED <<hold, bit, stale, alone, lk, sh>>
                ELSE /\ hold' = h /\ bit' = [x \in X |-> bit[x] /\ ~((sure \/ "partial-write-clears-bit" \in Bad) /\ x \in rec.R /\ word[PG(x)] = v)] /\ Told(h) /\ lk' = 9 /\ rec' = [rec EXCEPT !.ph = "enter", !.todo = enter] /\ sh' = [x \in X |-> IF (x \in rec.R \/ "clear-all-shared" \in Bad) /\ word[PG(x)] = v /\ "keep-shared" \notin Bad THEN 0 ELSE sh[x]]
          /\ UNCHANGED <<due, word, mem, sv, page, cnt, fo, th, nop, nst, nf, kn>>
Enter == /\ rec.ph = "enter" /\ word' = [p \in Pages |-> IF p \in rec.todo /\ "arm" \notin Opt THEN rec.v ELSE IF p \in PS(rec.R) /\ word[p] = 0 /\ ~Plain(hold, due, p) THEN GEN ELSE word[p]] /\ rec' = [rec EXCEPT !.ph = "alone", !.todo = {}]
         /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>

Holds == \A x \in Place(rec.v) : rec.v \in hold[x] \/ (sh[x] = rec.v /\ word[PG(x)] = rec.v)
Alone1 == /\ rec.ph = "alone" /\ alone' = [alone EXCEPT ![rec.v] = \A x \in Place(rec.v) : hold[x] = {rec.v} /\ due[x] = <<>>] /\ stale' = [stale EXCEPT ![rec.v] = @ /\ ~(rec.k = "sure" /\ Holds)] /\ rec' = [rec EXCEPT !.ph = "alone2"]
          /\ UNCHANGED <<hold, due, word, bit, px, mem, truth, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>
Alone2 == /\ rec.ph = "alone2" /\ LET none == \A x \in X : ~bit[x] IN alone' = [alone EXCEPT ![rec.v] = @ /\ none /\ (\A x \in X : sh[x] = 0)] /\ stale' = [stale EXCEPT ![rec.v] = @ \/ (~none /\ "overwrite-no-look" \notin Bad)]
          /\ End /\ lk' = 0 /\ UNCHANGED <<hold, due, word, bit, px, mem, truth, sv, page, cnt, fo, th, nop, nst, nf, err>>
Save == /\ rec.ph = "rule" /\ rec.k = "save" /\ End /\ lk' = 0
        /\ LET C == {x \in X : rec.v \in hold[x] /\ hold[x] \cap ({0} \cup Saves) = {}}  h == [x \in X |-> IF x \in C THEN hold[x] \cup {SV} ELSE hold[x]] IN
           hold' = h /\ Told(h) /\ due' = [x \in X |-> IF x \in C THEN Append(due[x], SV) ELSE due[x]] /\ sv' = [sv EXCEPT ![SV] = [x \in X |-> IF x \in C THEN px[rec.v][x] ELSE -1]]
        /\ UNCHANGED <<word, bit, px, mem, truth, page, cnt, fo, th, nop, nst, nf, err>>

Leave == /\ rec.ph = "rule" /\ rec.k = "leave" /\ lk' = 0
         /\ LET sole == \E x \in X : hold[x] = {rec.v}  h == IF sole THEN hold ELSE [x \in X |-> hold[x] \ {rec.v}] IN
            /\ hold' = h /\ Told(h) /\ word' = [p \in Pages |-> IF Plain(h, due, p) THEN 0 ELSE word[p]] /\ rec' = (IF sole THEN None ELSE [rec EXCEPT !.ph = "gone"]) /\ px' = (IF sole THEN px ELSE [px EXCEPT ![rec.v] = [x \in X |-> 0]])
         /\ UNCHANGED <<due, bit, mem, truth, sv, page, cnt, fo, th, nop, nst, nf, err>>

Unmap == /\ rec.ph = "rule" /\ rec.k = "unmap" /\ lk' = 0
         /\ LET v == rec.v  C == {x \in rec.R : hold[x] = {v}}  h == [x \in X |-> IF x \in C THEN IF "m-lost" \in Bad THEN {0} ELSE {MS} ELSE IF x \in rec.R THEN hold[x] \ {v} ELSE hold[x]]  d == [x \in X |-> IF x \in C /\ "m-lost" \notin Bad THEN Append(due[x], MS) ELSE due[x]] IN
            /\ hold' = h /\ due' = d /\ stale' = [w \in Views |-> stale[w] \/ w = v] /\ alone' = [w \in Views |-> alone[w] /\ w # v] /\ sv' = [sv EXCEPT ![MS] = [x \in X |-> IF x \in C /\ "m-lost" \notin Bad THEN px[v][x] ELSE -1]]
            /\ word' = [p \in Pages |-> IF p \in PS(rec.R) THEN IF Plain(h, d, p) THEN 0 ELSE GEN ELSE word[p]]
         /\ rec' = [rec EXCEPT !.ph = "ungone"] /\ UNCHANGED <<bit, px, mem, truth, page, cnt, fo, th, nop, nst, nf, err>>
UnCount == /\ rec.ph = "ungone" /\ rec' = [rec EXCEPT !.ph = "edge"] /\ cnt' = [cnt EXCEPT ![rec.v] = [p \in Pages |-> @[p] /\ p \notin PS(rec.R)]] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lk, fo, th, nop, nst, nf, err>>

UnEdge == /\ rec.ph = "edge" /\ End /\ mp' = [mp EXCEPT ![rec.v] = @ \ PS(rec.R)] /\ UNCHANGED nb /\ KeepSh
          /\ LET K == ("cut-own" \in Bad) IN
             IF ~K THEN UNCHANGED <<hold, due, sv, word, stale, alone>>
             ELSE LET h == [x \in X |-> IF x \in rec.R /\ MS \in hold[x] THEN IF hold[x] = {MS} THEN {0} ELSE hold[x] \ {MS} ELSE hold[x]]  d == [x \in X |-> IF x \in rec.R THEN SelectSeq(due[x], LAMBDA y : y # MS) ELSE due[x]] IN
                  hold' = h /\ due' = d /\ sv' = [sv EXCEPT ![MS] = [x \in X |-> IF x \in rec.R THEN -1 ELSE @[x]]] /\ word' = [p \in Pages |-> IF Plain(h, d, p) THEN 0 ELSE word[p]] /\ UNCHANGED <<stale, alone>>
          /\ UNCHANGED <<bit, px, mem, truth, page, cnt, lk, fo, th, nop, nst, nf, err>>

Map == /\ "unmap" \in Ops /\ rec.k = "idle" /\ lk = 0 /\ \E v \in Views, p \in Pages : p \notin mp[v] /\ mp' = [mp EXCEPT ![v] = @ \cup {p}] /\ stale' = [stale EXCEPT ![v] = @ \/ "map-clean" \notin Bad] /\ alone' = [alone EXCEPT ![v] = FALSE]
       /\ UNCHANGED nb /\ KeepSh /\ UNCHANGED <<hold, due, word, bit, px, mem, truth, sv, page, cnt, lk, fo, rec, th, nop, nst, nf, err>>

GiveBack == /\ nb < MaxB /\ nb' = nb + 1 /\ lk = 0 /\ \E p \in Pages : (\A v \in Views : p \notin mp[v]) /\ Stripe(p) /\ rec.ph \notin {"ungone", "edge"}
               /\ LET told == "b-untold" \notin Bad  h == [x \in X |-> IF PG(x) = p /\ told THEN {0} ELSE hold[x]]  d == [x \in X |-> IF PG(x) = p /\ told THEN <<>> ELSE due[x]] IN
                  hold' = h /\ due' = d /\ word' = [word EXCEPT ![p] = IF told THEN 0 ELSE @] /\ truth' = [x \in X |-> IF PG(x) = p THEN truth[x] + 1 ELSE truth[x]] /\ mem' = [x \in X |-> IF PG(x) = p THEN truth[x] + 1 ELSE mem[x]]
            /\ rec' = (IF rec.k = "idle" THEN rec ELSE [rec EXCEPT !.race = X]) /\ UNCHANGED <<sh, kn, mp>> /\ UNCHANGED <<bit, stale, alone, px, sv, page, cnt, lk, fo, th, nop, nst, nf, err>>
Gone == /\ rec.ph = "gone" /\ End /\ cnt' = [cnt EXCEPT ![rec.v] = [p \in Pages |-> FALSE]] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lk, fo, th, nop, nst, nf, err>>
Query == /\ rec.ph = "rule" /\ rec.k = "query" /\ End /\ lk' = 0
         /\ LET h == [x \in X |-> IF x \in rec.R THEN {QN} ELSE hold[x]]  t == [x \in X |-> IF x \in rec.R THEN truth[x] + 2 ELSE truth[x]] IN
            hold' = h /\ Told(h) /\ due' = [x \in X |-> IF x \in rec.R THEN Append(due[x], QN) ELSE due[x]] /\ truth' = t /\ sv' = [sv EXCEPT ![QN] = [x \in X |-> IF x \in rec.R THEN t[x] ELSE -1]] /\ word' = [word EXCEPT ![PG(Min(rec.R))] = GEN]
         /\ kn' \in (IF "known" \in Opt THEN BOOLEAN ELSE {FALSE}) /\ UNCHANGED sh
         /\ UNCHANGED <<bit, px, mem, page, cnt, fo, th, nop, nst, nf, err>>

Reports(x) == \A i \in 1..Len(due[x]) : due[x][i] = QN \/ "report-any" \in Bad
Ready(h, p) == \A x \in B(p) : (0 \in h[x] /\ due[x] = <<>>) \/ (h[x] \cap (IF "report-any" \in Bad THEN {SV, QN} ELSE {QN}) # {} /\ Reports(x))
Struck(h, p) == [x \in X |-> IF PG(x) # p THEN h[x] ELSE IF 0 \in h[x] \/ "report-struck" \in Bad THEN {0} ELSE h[x] \cap Saves]
Give1 == /\ rec.ph = "g1" /\ lk = 0 /\ Stripe(PG(Min(rec.R))) /\ lk' = 9 /\ word' = [p \in Pages |-> IF p \in Mask(PS(rec.R)) THEN GEN ELSE word[p]] /\ fo' = Mask(PS(rec.R)) /\ rec' = [rec EXCEPT !.ph = "g2"]
         /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, cnt, th, nop, nst, nf, err>>
Give2 == /\ rec.ph = "g2" /\ Unshare /\ lk' = 0 /\ fo' = {} /\ bit' = NoBits
         /\ LET p == PG(Min(rec.R))  h0 == Unbit(hold)  h == IF Ready(h0, p) /\ "count-only" \notin Bad THEN Struck(h0, p) ELSE h0 IN hold' = h /\ Told(h) /\ word' = [word EXCEPT ![p] = IF Plain(h, due, p) THEN 0 ELSE @] /\ rec' = IF Ready(h0, p) THEN [rec EXCEPT !.ph = "g3"] ELSE None
         /\ UNCHANGED <<due, px, mem, truth, sv, page, cnt, th, nop, nst, nf, err>>
Give3 == /\ rec.ph = "g3" /\ End /\ cnt' = [v \in Views |-> [p \in Pages |-> cnt[v][p] /\ p \notin PS(rec.R)]] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lk, fo, th, nop, nst, nf, err>>

GiveBeside == /\ "give-unlocked" \in Bad /\ rec.k \in {"use", "draw", "draw2", "sure"} /\ lk = 0 /\ \E p \in Pages : Stripe(p) /\ word[p] \notin Views /\ Ready(hold, p) /\ hold' = Struck(hold, p) /\ Told(Struck(hold, p)) /\ word' = [word EXCEPT ![p] = IF Plain(hold', due, p) THEN 0 ELSE @] /\ cnt' = [v \in Views |-> [cnt[v] EXCEPT ![p] = FALSE]]
              /\ UNCHANGED <<due, bit, px, mem, truth, sv, page, lk, fo, rec, th, nop, nst, nf, err>>

Forget == /\ nf < MaxF /\ rec.ph \in {"close", "take", "page", "paused", "read", "acc"} /\ rec.k # "giveup" /\ lk \in {0, 9} /\ fo = {} /\ \E w \in Views \ {rec.c} :
             /\ (w # rec.u \/ rec.c = rec.u \/ "busy-forgotten" \in Bad) /\ (\A p \in Pages : word[p] # w) /\ (\A x \in X : hold[x] # {w}) /\ (\E p \in Pages : cnt[w][p])
             /\ LET h == [x \in X |-> hold[x] \ {w}] IN hold' = h /\ Told(h) /\ word' = [p \in Pages |-> IF Plain(h, due, p) THEN 0 ELSE word[p]]
             /\ px' = [px EXCEPT ![w] = [x \in X |-> 0]] /\ cnt' = [cnt EXCEPT ![w] = [p \in Pages |-> FALSE]]
          /\ nf' = nf + 1 /\ UNCHANGED <<due, bit, mem, truth, sv, page, lk, fo, rec, th, nop, nst, err>>

----------------------------------------------------------------------------

Land == \E s \in Saves, p \in Pages : /\ lk = 0 /\ Stripe(p) /\ \E x \in B(p) : sv[s][x] # -1
        /\ LET D == {x \in B(p) : In(s, due[x])}  h == [x \in X |-> IF PG(x) = p /\ s \in hold[x] THEN (hold[x] \ {s}) \cup (IF x \in D THEN {0} ELSE {}) ELSE hold[x]] IN
           /\ mem' = [x \in X |-> IF x \in D THEN sv[s][x] ELSE mem[x]] /\ Flag(IF \E x \in D : sv[s][x] < mem[x] /\ mem[x] # STORED THEN "back" ELSE "") /\ hold' = h /\ Told(h)
           /\ due' = [x \in X |-> IF x \in D THEN SubSeq(due[x], Pos(s, due[x]) + 1, Len(due[x])) ELSE due[x]] /\ sv' = [sv EXCEPT ![s] = [x \in X |-> IF PG(x) = p THEN -1 ELSE @[x]]]
           /\ word' = [word EXCEPT ![p] = IF Plain(h, due', p) THEN 0 ELSE @]
        /\ UNCHANGED <<bit, px, truth, page, cnt, lk, fo, rec, th, nop, nst, nf>>

Early == /\ "early" \in Opt /\ lk = 0 /\ \E x \in X : sv[QN][x] # -1 /\ (\A y \in X : sv[QN][y] # -1 => x <= y) /\ Stripe(PG(x)) /\ (In(QN, due[x]) \/ "early-over-newer" \in Bad) /\ mem[x] # sv[QN][x] - 1
           /\ mem' = [mem EXCEPT ![x] = sv[QN][x] - 1] /\ Flag(IF sv[QN][x] - 1 < mem[x] /\ mem[x] # STORED THEN "back" ELSE "")
           /\ IF "early-final" \in Bad THEN LET h == [hold EXCEPT ![x] = IF QN \in @ THEN (@ \ {QN}) \cup {0} ELSE @] IN hold' = h /\ Told(h) /\ due' = [due EXCEPT ![x] = <<>>] /\ sv' = [sv EXCEPT ![QN][x] = -1]
              ELSE due' = [due EXCEPT ![x] = IF In(QN, @) THEN SubSeq(@, Pos(QN, @), Len(@)) ELSE @] /\ UNCHANGED <<hold, stale, alone, sv>>
         /\ UNCHANGED <<word, bit, px, truth, page, cnt, lk, fo, rec, th, nop, nst, nf>>

----------------------------------------------------------------------------

Race(x) == rec' = IF rec.k = "idle" THEN rec ELSE [rec EXCEPT !.race = @ \cup {x}]

Open == /\ (\E t \in Threads : th[t].st = "want") /\ \E p \in Pages : page[p] = "closed" /\ (\A v \in Views : ~cnt[v][p]) /\ (~Debt(p) \/ "no-debt" \in Bad) /\ ("open-stripe" \in Opt => Stripe(p)) /\ page' = [page EXCEPT ![p] = "open"]
        /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, cnt, lk, fo, rec, th, nop, nst, nf, err>>
GStart(t) == /\ th[t].st = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ \E x \in X : th' = [th EXCEPT ![t] = [Idle EXCEPT !.st = "want", !.x = x]]
             /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, rec, nop, nf, err>>

GNative(t) == /\ th[t].st = "want" /\ page[PG(th[t].x)] = "open"
              /\ LET x == th[t].x  owed == QN \in hold[x] /\ due[x] = <<QN>>  one == mem[x] = STORED /\ "race-apart" \notin Opt IN mem' = [mem EXCEPT ![x] = IF one THEN @ ELSE IF owed THEN truth[x] - 1 ELSE truth[x] + 1] /\ truth' = [truth EXCEPT ![x] = IF owed \/ one THEN @ ELSE @ + 1] /\ Race(x)
              /\ th' = [th EXCEPT ![t] = Idle] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, sv, page, cnt, lk, fo, nop, nst, nf, err>>
GWrite(t) == /\ th[t].st = "want" /\ page[PG(th[t].x)] = "closed" /\ Stripe(PG(th[t].x)) /\ mem' = [mem EXCEPT ![th[t].x] = STORED] /\ th' = [th EXCEPT ![t].st = "word", ![t].snap = truth[th[t].x]]
             /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, truth, sv, page, cnt, lk, fo, rec, nop, nst, nf, err>>
Over(t, newest) == LET x == th[t].x  C == {IF n = rec.c /\ x \in rec.rd THEN mem[x] ELSE Content(n, x) : n \in newest}  n == truth[x] + 1  mint == STORED \in C  val == IF mint THEN n ELSE IF th[t].snap = truth[x] THEN truth[x] - 1 ELSE th[t].snap IN
  /\ Flag(IF (mint /\ C # {STORED}) \/ (~mint /\ truth[x] = th[t].snap /\ ~(rec.ph = "enter" /\ x \in rec.R)) THEN "missed" ELSE "")
  /\ truth' = [truth EXCEPT ![x] = IF mint THEN n ELSE @] /\ mem' = [mem EXCEPT ![x] = IF @ = STORED THEN val ELSE @] /\ px' = [v \in Views |-> [px[v] EXCEPT ![x] = IF @ = STORED THEN val ELSE @]]
  /\ sv' = [s \in Saves |-> [sv[s] EXCEPT ![x] = IF @ = STORED THEN val ELSE @]] /\ Race(x) /\ th' = [th EXCEPT ![t] = Idle]
GWord(t) == /\ th[t].st = "word" /\ LET x == th[t].x  w == word[PG(x)] IN IF w = 0 THEN Over(t, Eff(x)) ELSE th' = [th EXCEPT ![t].st = IF w = GEN THEN "lock" ELSE "bit", ![t].w = w] /\ UNCHANGED <<truth, mem, px, rec, err, sv>>
            /\ UNCHANGED <<hold, due, word, bit, stale, alone, page, cnt, lk, fo, nop, nst, nf>>
GBit(t) == /\ th[t].st = "bit" /\ bit' = [bit EXCEPT ![th[t].x] = TRUE] /\ th' = [th EXCEPT ![t].st = IF "no-again" \in Bad THEN "f1" ELSE "again"] /\ UNCHANGED <<hold, due, word, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, rec, nop, nst, nf, err>>
GAgain(t) == /\ th[t].st = "again" /\ th' = [th EXCEPT ![t].st = IF word[PG(th[t].x)] = th[t].w THEN "f1" ELSE "lock"] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, rec, nop, nst, nf, err>>
GFlag1(t) == /\ th[t].st = "f1" /\ alone' = [alone EXCEPT ![th[t].w] = FALSE] /\ th' = [th EXCEPT ![t].st = "f2"] /\ UNCHANGED <<hold, due, word, bit, stale, px, mem, truth, sv, page, cnt, lk, fo, rec, nop, nst, nf, err>>
GFlag2(t) == /\ th[t].st = "f2" /\ stale' = [stale EXCEPT ![th[t].w] = TRUE] /\ Over(t, Eff(th[t].x)) /\ UNCHANGED <<hold, due, word, bit, alone, page, cnt, lk, fo, nop, nst, nf>>
GLock(t) == /\ th[t].st = "lock" /\ lk = 0 /\ lk' = t /\ LET p == PG(th[t].x) IN word' = [word EXCEPT ![p] = GEN] /\ fo' = Mask({p})
            /\ th' = [th EXCEPT ![t].st = "strike"] /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, cnt, rec, nop, nst, nf, err>>
NameIt == /\ "name-any" \in Opt /\ lk = 0 /\ fo = {} /\ \E p \in Pages, v \in Views : word[p] = GEN /\ MayName(hold, due, v, p) /\ word' = [word EXCEPT ![p] = v]
          /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, cnt, lk, fo, rec, th, nop, nst, nf, err>>
GStrike(t) == /\ th[t].st = "strike" /\ LET x == th[t].x  all == {y \in X : In(QN, due[y]) /\ "whole-cancel" \in Bad /\ In(QN, due[x])}  h0 == [Unbit(hold) EXCEPT ![x] = {0}]  h == [y \in X |-> IF y \in all THEN {0} ELSE h0[y]]  d == [y \in X |-> IF y = x \/ y \in all THEN <<>> ELSE due[y]] IN
                 hold' = h /\ Told(h) /\ due' = d /\ bit' = [NoBits EXCEPT ![x] = FALSE] /\ word' = [word EXCEPT ![PG(x)] = IF Plain(h, d, PG(x)) THEN 0 ELSE GEN] /\ Over(t, {0})
              /\ lk' = 0 /\ fo' = {} /\ Unshare /\ UNCHANGED <<page, cnt, nop, nst, nf>>

Next == \/ /\ KeepSh /\ Stay
           /\ \/ Begin \/ Look \/ SetDone \/ Close \/ LateCount \/ Take0 \/ Pause \/ Resume \/ TakeFold1 \/ TakeGen \/ TakeEnd \/ Read \/ Use \/ Fold1 \/ Enter \/ Alone1 \/ Alone2 \/ Save \/ Leave \/ Unmap \/ UnCount \/ Gone \/ Give1 \/ Give3 \/ GiveBeside \/ Forget \/ Land \/ Early \/ Open
              \/ \E t \in Threads : GStart(t) \/ GNative(t) \/ GWrite(t) \/ GWord(t) \/ GBit(t) \/ GAgain(t) \/ GFlag1(t) \/ GFlag2(t) \/ GLock(t)
              \/ NameIt
        \/ UnEdge \/ Map \/ GiveBack
        \/ Stay /\ (TakeMask \/ TakeFold2 \/ Fold2 \/ Accept \/ Query \/ Give2 \/ \E t \in Threads : GStrike(t))
Spec == Init /\ [][Next]_vars

----------------------------------------------------------------------------
NoOldUse == err # "use"
NeverBack == err # "back"
Heard == err # "missed"

Edged == \A v \in Views, x \in X : (v \in hold[x]) => PG(x) \in mp[v]
Calm == lk = 0 /\ rec.ph \notin {"page", "paused", "read", "late"}
I1 == \A x \in X : (Calm /\ Stripe(PG(x))) => \A n \in Eff(x) : Content(n, x) = truth[x]
I2 == \A x \in X : hold[x] # {}

I4 == \A p \in Pages : page[p] = "open" => \A x \in B(p) : (hold[x] = {0} /\ due[x] = <<>>) \/ (hold[x] = {QN} /\ due[x] = <<QN>>) \/ (rec.ph = "page" /\ "count-late" \in Bad)

Counted == \A v \in Views, x \in X : v \in hold[x] => cnt[v][PG(x)]
FlagsTrue == \A v \in Views : (Calm /\ \A p \in Pages : Stripe(p)) => (~stale[v] => \A x \in Place(v) : v \in Eff(x)) /\ (alone[v] => \A x \in Place(v) : Eff(x) = {v})
MaskTrue == \A p \in Pages : (word[p] \in Views /\ lk = 0) => \A x \in B(p) : hold[x] \subseteq {0, word[p]} /\ due[x] = <<>> /\ sh[x] \in {0, word[p]}
SharedTrue == \A x \in X : sh[x] # 0 => word[PG(x)] \in Views \/ PG(x) \in fo
MarkTrue == \A p \in Pages : (word[p] = 0 /\ lk = 0) => Plain(hold, due, p)

SeenBitTaken == ~(rec.ph = "read" /\ \E x \in rec.rd : word[PG(x)] = rec.c)
SeenOpenOwed == ~(\E p \in Pages : page[p] = "open" /\ \E x \in B(p) : due[x] = <<QN>>)
SeenReopened == ~(nf > 0 /\ nop > 1 /\ \E p \in Pages : page[p] = "open" /\ word[p] = 0)
SeenShared == ~(\E x \in X : sh[x] # 0 /\ hold[x] = {0} /\ word[PG(x)] \in Views /\ ~bit[x])
SeenMixed == ~(\E x, y \in X : PG(x) = PG(y) /\ word[PG(x)] \in Views /\ hold[x] = {0} /\ hold[y] = {word[PG(x)]} /\ bit[x] /\ \A t \in Threads : th[t].st = "idle")
SeenKept == ~(rec.ph = "enter" /\ rec.k = "draw" /\ \E x \in rec.R : word[PG(x)] = rec.v /\ hold[x] = {rec.v} /\ \E y \in X : PG(y) = PG(x) /\ hold[y] = {0} /\ bit[y])
SeenPauseStore == ~(rec.ph = "paused" /\ \E x \in rec.R \ rec.todo : bit[x] /\ word[PG(x)] = rec.c)
SeenHalf == ~(\E x, y \in X : sv[QN][x] # -1 /\ sv[QN][y] # -1 /\ due[x] = <<>> /\ due[y] = <<QN>>)
SeenLone2 == ~(rec.k = "draw2" /\ rec.ph = "lone")
SeenEarly == ~(\E x \in X : sv[QN][x] # -1 /\ In(QN, due[x]) /\ mem[x] = sv[QN][x] - 1)
SeenSpared == ~(\E x \in X : MS \in hold[x] /\ rec.k = "idle" /\ \E v \in Views : v \in hold[x])
SeenOverOld == ~(\E x \in X : due[x] = <<SV, MS>> /\ rec.k = "idle")
SeenLanded == ~(rec.k = "idle" /\ nst > 0 /\ \E x, y \in X : sv[MS][x] # -1 /\ due[x] = <<>> /\ sv[MS][y] # -1 /\ due[y] = <<MS>>)
SeenTwice == ~(\E v \in Views, x \in X : MS \in hold[x] /\ rec.k = "unmap" /\ rec.ph = "ungone" /\ stale[v] /\ PG(x) \notin mp[3 - rec.v])
SeenBack == ~(nb > 0 /\ \E x \in X : sv[MS][x] # -1 /\ due[x] = <<>> /\ \E v \in Views : v \in hold[x])
SeenSkip == ~(rec.ph = "acc" /\ rec.sk # {})
=============================================================================
