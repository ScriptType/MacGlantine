\* SPDX-License-Identifier: GPL-3.0-or-later
\* A store using a page bit must recheck the page state and survive conversion to explicit ranges.
---- MODULE StoreMask ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS X, Threads, Ops, MaxOp, MaxSt, Opens, Fix, Bad
VARIABLES hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, lk, rec, th, land, nop, nst, err
vars == <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, lk, rec, th, land, nop, nst, err>>
Views == {1, 2}
STORED == 99
SV == 3
GEN == 9
None == [k |-> "idle", v |-> 0, R |-> {}, ph |-> "", todo |-> {}, rd |-> {}, base |-> [p \in X |-> 0], race |-> {}]
Idle == [st |-> "idle", p |-> 0, w |-> 0, snap |-> 0]
Init == /\ hold = [p \in X |-> {0}] /\ due = [p \in X |-> FALSE] /\ word = [p \in X |-> 0] /\ bit = [p \in X |-> FALSE] /\ stale = [v \in Views |-> TRUE] /\ alone = [v \in Views |-> FALSE]
        /\ px = [v \in Views |-> [p \in X |-> 0]] /\ mem = [p \in X |-> 1] /\ truth = [p \in X |-> 1] /\ sv = [on |-> FALSE, b |-> [p \in X |-> -1]] /\ page = [p \in X |-> "closed"]
        /\ lease = FALSE /\ lk = 0 /\ rec = None /\ th = [t \in Threads |-> Idle] /\ land = 0 /\ nop = 0 /\ nst = 0 /\ err = ""
Flag(e) == err' = IF err = "" THEN e ELSE err
Min(S) == CHOOSE x \in S : \A y \in S : x <= y
Stripe(p) == \A t \in Threads : ~(th[t].p = p /\ th[t].st \notin {"idle", "open1", "open2", "want"})
Folding(p) == (rec.ph = "fold" /\ p = Min(rec.todo)) \/ (rec.ph = "f2" /\ word[p] # 0) \/ (rec.ph = "sfold" /\ p \in rec.todo) \/ \E t \in Threads : th[t].p = p /\ th[t].st \in {"strike", "open3"}
Eff(p) == IF bit[p] /\ (word[p] \in Views \/ Folding(p)) THEN {0} ELSE hold[p]
Content(n, p) == IF n = 0 THEN mem[p] ELSE IF n = SV THEN sv.b[p] ELSE px[n][p]
Lost(h, p) == {v \in Views : v \in hold[p] /\ v \notin h}

Told(h) == /\ stale' = [v \in Views |-> IF "only-take" \in Fix THEN stale[v] \/ \E p \in X : v \in hold[p] /\ v \notin h[p] ELSE \E p \in X : v \notin h[p]]
           /\ alone' = [v \in Views |-> IF "only-take" \in Fix THEN alone[v] /\ \A p \in X : h[p] = {v} ELSE \A p \in X : h[p] = {v}]
Same == UNCHANGED <<px, mem, truth, sv, page, land, nst>>

----------------------------------------------------------------------------

Begin == /\ rec.k = "idle" /\ nop < MaxOp /\ nop' = nop + 1
         /\ \E k \in Ops, v \in Views, R \in (SUBSET X) \ {{}} :
              /\ (k \in {"save", "leave"} => R = X) /\ (k = "save" => ~sv.on)
              /\ rec' = [None EXCEPT !.k = k, !.v = v, !.R = R, !.base = truth, !.ph = IF k \in {"use", "draw"} THEN "look" ELSE "lease"]
         /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, lk, th, land, nst, err>>

Look == /\ rec.ph = "look" /\ rec' = [rec EXCEPT !.ph = IF rec.k = "draw" /\ alone[rec.v] THEN "lone" ELSE "lease"]
        /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>
Opening(R) == \E p \in R : page[p] = "opening"
Lease == /\ rec.ph = "lease" /\ ~Opening(rec.R) /\ lease' = TRUE
         /\ rec' = [rec EXCEPT !.ph = IF rec.k \in {"use", "draw"} /\ ~stale[rec.v] THEN "acc" ELSE IF rec.k \in {"save", "leave"} THEN "acc" ELSE "close"]
         /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lk, th, land, nop, nst, err>>
Close == /\ rec.ph = "close" /\ page' = [p \in X |-> IF p \in rec.R /\ page[p] = "open" THEN "closed" ELSE page[p]] /\ rec' = [rec EXCEPT !.ph = IF rec.k = "sure" THEN "acc" ELSE "take", !.todo = rec.R]
         /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, lease, lk, th, land, nop, nst, err>>

Take0 == /\ rec.ph = "take" /\ ("take-lock" \in Fix => lk = 0) /\ lk' = (IF "take-lock" \in Fix THEN 9 ELSE lk)
         /\ stale' = [stale EXCEPT ![rec.v] = IF rec.R = X \/ "whole" \notin Fix THEN FALSE ELSE @] /\ rec' = [rec EXCEPT !.ph = "page"]
         /\ UNCHANGED <<hold, due, word, bit, alone, px, mem, truth, sv, page, lease, th, land, nop, nst, err>>

TakeMask == /\ rec.ph = "page" /\ rec.todo # {}
            /\ LET p == Min(rec.todo)  v == rec.v IN
               /\ word[p] = v /\ bit' = [bit EXCEPT ![p] = FALSE] /\ rec' = [rec EXCEPT !.todo = @ \ {p}, !.rd = IF bit[p] THEN @ \cup {p} ELSE @]
            /\ UNCHANGED <<hold, due, word, stale, alone, px, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>
Mine == IF "take-lock" \in Fix THEN lk = 9 ELSE lk = 0
TakeFold1 == /\ rec.ph = "page" /\ rec.todo # {} /\ Mine /\ word[Min(rec.todo)] \in Views \ {rec.v} /\ lk' = 9
             /\ LET p == Min(rec.todo) IN IF "fold-first" \in Fix THEN word' = [word EXCEPT ![p] = GEN] /\ rec' = [rec EXCEPT !.ph = "fold"] /\ UNCHANGED <<hold, bit, stale, alone>>
                ELSE LET h == [hold EXCEPT ![p] = IF bit[p] THEN {0} ELSE @] IN hold' = h /\ Told(h) /\ bit' = [bit EXCEPT ![p] = FALSE] /\ rec' = [rec EXCEPT !.ph = "fold"] /\ UNCHANGED word
             /\ UNCHANGED <<due, px, mem, truth, sv, page, lease, th, land, nop, nst, err>>
TakeFold2 == /\ rec.ph = "fold"
             /\ LET p == Min(rec.todo) IN IF "fold-first" \in Fix THEN LET h == [hold EXCEPT ![p] = IF bit[p] THEN {0} ELSE @] IN hold' = h /\ Told(h) /\ bit' = [bit EXCEPT ![p] = FALSE] /\ UNCHANGED word
                ELSE word' = [word EXCEPT ![p] = GEN] /\ UNCHANGED <<hold, bit, stale, alone>>
             /\ rec' = [rec EXCEPT !.ph = "page"] /\ lk' = (IF "take-lock" \in Fix THEN 9 ELSE 0)
             /\ UNCHANGED <<due, px, mem, truth, sv, page, lease, th, land, nop, nst, err>>
TakeGen == /\ rec.ph = "page" /\ rec.todo # {} /\ Mine /\ word[Min(rec.todo)] \in {0, GEN}
           /\ LET p == Min(rec.todo)  v == rec.v  src == IF 0 \in hold[p] THEN 0 ELSE CHOOSE h \in hold[p] : TRUE IN
              IF v \in hold[p] THEN rec' = [rec EXCEPT !.todo = @ \ {p}] /\ UNCHANGED <<hold, word, px, alone>>
              ELSE /\ hold' = [hold EXCEPT ![p] = @ \cup {v}] /\ word' = [word EXCEPT ![p] = GEN] /\ alone' = [w \in Views |-> alone[w] /\ w \notin hold[p]]
                   /\ px' = [px EXCEPT ![v][p] = IF src = 0 THEN @ ELSE Content(src, p)] /\ rec' = [rec EXCEPT !.todo = @ \ {p}, !.rd = IF src = 0 THEN @ \cup {p} ELSE @]
           /\ UNCHANGED <<due, bit, stale, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>
TakeEnd == /\ rec.ph = "page" /\ rec.todo = {} /\ rec' = [rec EXCEPT !.ph = "read"] /\ lk' = (IF "take-lock" \in Fix THEN 0 ELSE lk)
           /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, th, land, nop, nst, err>>
Read == /\ rec.ph = "read" /\ px' = [px EXCEPT ![rec.v] = [p \in X |-> IF p \in rec.rd THEN mem[p] ELSE @[p]]] /\ rec' = [rec EXCEPT !.ph = "acc", !.rd = {}]
        /\ UNCHANGED <<hold, due, word, bit, stale, alone, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>
Old == \E p \in rec.R : px[rec.v][p] < rec.base[p]
End == rec' = None /\ lease' = FALSE
Use == /\ rec.ph = "acc" /\ rec.k = "use" /\ End /\ Flag(IF Old THEN "use" ELSE "") /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lk, th, land, nop, nst>>

Others == {p \in rec.R : word[p] \in Views \ {rec.v}}
SureFold1 == /\ rec.ph = "acc" /\ rec.k = "sure" /\ "sure-unfolded" \notin Bad /\ lk = 0 /\ Others # {} /\ lk' = 9 /\ rec' = [rec EXCEPT !.ph = "sfold", !.todo = Others]
             /\ word' = [p \in X |-> IF p \in Others THEN GEN ELSE word[p]] /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, lease, th, land, nop, nst, err>>
SureFold2 == /\ rec.ph = "sfold" /\ LET h == [p \in X |-> IF p \in rec.todo /\ bit[p] THEN {0} ELSE hold[p]] IN hold' = h /\ Told(h)
             /\ bit' = [p \in X |-> bit[p] /\ p \notin rec.todo] /\ rec' = [rec EXCEPT !.ph = "sacc", !.todo = {}]
             /\ UNCHANGED <<due, word, px, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>

Accept == /\ rec.ph \in {"acc", "lone", "sacc"} /\ rec.k \in {"draw", "sure"} /\ (rec.ph = "acc" => lk = 0 /\ (rec.k = "sure" /\ "sure-unfolded" \notin Bad => Others = {})) /\ Flag(IF rec.k = "draw" /\ Old THEN "use" ELSE "")
          /\ LET v == rec.v  sure == rec.k = "sure" IN
             \E H \in (IF sure THEN {rec.R} ELSE SUBSET rec.R) :
             LET has(p) == v \in Eff(p) \/ sure  real(p) == p \in H /\ (has(p) \/ p \notin rec.race \/ mem[p] = STORED)

                 h == [p \in X |-> IF p \in rec.R /\ has(p) THEN {v} ELSE hold[p]]
                 enter == {p \in rec.R : has(p) /\ ~due[p] /\ word[p] # v} IN
             /\ truth' = [p \in X |-> IF real(p) THEN truth[p] + 1 ELSE truth[p]]
             /\ px' = [px EXCEPT ![v] = [p \in X |-> IF p \in H THEN IF real(p) THEN truth[p] + 1 ELSE 0 ELSE px[v][p]]]
             /\ IF rec.ph = "lone" THEN End /\ UNCHANGED <<hold, bit, stale, alone, lk>>
                ELSE /\ hold' = [p \in X |-> IF word[p] = v /\ ~sure THEN hold[p] ELSE h[p]]
                     /\ bit' = [p \in X |-> IF p \in rec.R /\ ((sure /\ word[p] = v) \/ (p \in enter /\ "enter" \in Fix)) THEN FALSE ELSE bit[p]]
                     /\ stale' = [w \in Views |-> stale[w] \/ \E p \in X : w \in hold[p] /\ w \notin h[p]]
                     /\ alone' = [w \in Views |-> alone[w] /\ \A p \in X : h[p] = {w}]
                     /\ lk' = 9 /\ lease' = lease /\ rec' = [rec EXCEPT !.ph = "enter", !.todo = enter]
          /\ UNCHANGED <<due, word, mem, sv, page, th, land, nop, nst>>

Enter == /\ rec.ph = "enter" /\ word' = [p \in X |-> IF p \in rec.todo THEN rec.v ELSE IF p \in rec.R /\ hold[p] # {0} /\ word[p] = 0 THEN GEN ELSE word[p]]
         /\ bit' = bit /\ rec' = [rec EXCEPT !.ph = "alone", !.todo = {}]
         /\ UNCHANGED <<hold, due, stale, alone, px, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>
Alone1 == /\ rec.ph = "alone"
          /\ LET all == \A p \in X : word[p] = rec.v IN
             IF "alone-look" \in Fix THEN alone' = [alone EXCEPT ![rec.v] = all] /\ rec' = [rec EXCEPT !.ph = "alone2"] /\ UNCHANGED <<lease, lk>>
             ELSE alone' = [alone EXCEPT ![rec.v] = all] /\ End /\ lk' = 0
          /\ UNCHANGED <<hold, due, word, bit, stale, px, mem, truth, sv, page, th, land, nop, nst, err>>
Alone2 == /\ rec.ph = "alone2" /\ alone' = [alone EXCEPT ![rec.v] = @ /\ \A p \in X : ~bit[p]] /\ End /\ lk' = 0
          /\ UNCHANGED <<hold, due, word, bit, stale, px, mem, truth, sv, page, th, land, nop, nst, err>>

FoldAll1 == /\ rec.ph = "acc" /\ rec.k \in {"save", "leave"} /\ lk = 0 /\ lk' = 9 /\ rec' = [rec EXCEPT !.ph = "f2"]
            /\ IF "fold-first" \in Fix THEN word' = [p \in X |-> IF word[p] \in Views THEN GEN ELSE word[p]] /\ UNCHANGED <<hold, bit, stale, alone>>
               ELSE LET h == [p \in X |-> Eff(p)] IN hold' = h /\ Told(h) /\ bit' = [p \in X |-> FALSE] /\ UNCHANGED word
            /\ UNCHANGED <<due, px, mem, truth, sv, page, lease, th, land, nop, nst, err>>
FoldAll2 == /\ rec.ph = "f2" /\ rec' = [rec EXCEPT !.ph = "rule"]
            /\ IF "fold-first" \in Fix THEN LET h == [p \in X |-> IF bit[p] /\ word[p] = GEN THEN {0} ELSE hold[p]] IN hold' = h /\ Told(h) /\ bit' = [p \in X |-> FALSE] /\ UNCHANGED word
               ELSE word' = [p \in X |-> IF word[p] \in Views THEN GEN ELSE word[p]] /\ UNCHANGED <<hold, bit, stale, alone>>
            /\ UNCHANGED <<due, px, mem, truth, sv, page, lease, lk, th, land, nop, nst, err>>
Rule == /\ rec.ph = "rule" /\ End /\ lk' = 0
        /\ LET v == rec.v  C == {p \in X : v \in hold[p] /\ 0 \notin hold[p] /\ SV \notin hold[p]}  sole == \E p \in X : hold[p] = {v}
               h == IF rec.k = "save" THEN [p \in X |-> IF p \in C THEN hold[p] \cup {SV} ELSE hold[p]] ELSE IF sole THEN hold ELSE [p \in X |-> hold[p] \ {v}] IN
           /\ hold' = h /\ (IF rec.k = "save" /\ C # {} THEN due' = [p \in X |-> due[p] \/ p \in C] /\ sv' = [on |-> TRUE, b |-> [p \in X |-> IF p \in C THEN px[v][p] ELSE -1]] ELSE UNCHANGED <<due, sv>>)
           /\ Told(h) /\ word' = [p \in X |-> IF h[p] = {0} /\ ~due[p] THEN 0 ELSE word[p]]
        /\ UNCHANGED <<bit, px, mem, truth, page, th, land, nop, nst, err>>

----------------------------------------------------------------------------

Land == /\ sv.on /\ lk = 0 /\ \E p \in X : sv.b[p] # -1 /\ Stripe(p)
           /\ LET h == [hold EXCEPT ![p] = IF SV \in @ THEN (@ \ {SV}) \cup {0} ELSE @] IN
              /\ IF due[p] THEN mem' = [mem EXCEPT ![p] = sv.b[p]] /\ hold' = h /\ Flag(IF sv.b[p] < mem[p] THEN "back" ELSE "") /\ Told(h) ELSE UNCHANGED <<mem, hold, err, stale, alone>>
              /\ due' = [due EXCEPT ![p] = FALSE] /\ sv' = [on |-> \E q \in X \ {p} : sv.b[q] # -1, b |-> [sv.b EXCEPT ![p] = -1]]
        /\ UNCHANGED <<word, bit, px, truth, page, lease, lk, rec, th, land, nop, nst>>

----------------------------------------------------------------------------

Race(p) == rec' = IF rec.k = "idle" THEN rec ELSE [rec EXCEPT !.race = @ \cup {p}]
GStart(t) == /\ th[t].st = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ \E p \in X : th' = [th EXCEPT ![t] = [Idle EXCEPT !.st = "want", !.p = p]]
             /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, lk, rec, land, nop, err>>
GNative(t) == /\ th[t].st = "want" /\ page[th[t].p] = "open"
              /\ LET p == th[t].p IN mem' = [mem EXCEPT ![p] = truth[p] + 1] /\ truth' = [truth EXCEPT ![p] = @ + 1] /\ Race(p)
              /\ th' = [th EXCEPT ![t] = Idle] /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, sv, page, lease, lk, land, nop, nst, err>>
GWrite(t) == /\ th[t].st = "want" /\ page[th[t].p] # "open" /\ Stripe(th[t].p)
             /\ mem' = [mem EXCEPT ![th[t].p] = STORED] /\ th' = [th EXCEPT ![t].st = "word", ![t].snap = truth[th[t].p]]
             /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, truth, sv, page, lease, lk, rec, land, nop, nst, err>>

Over(t, newest) == LET p == th[t].p  C == {IF n = rec.v /\ p \in rec.rd THEN mem[p] ELSE Content(n, p) : n \in newest}  n == truth[p] + 1  mint == STORED \in C  val == IF mint THEN n ELSE truth[p] - 1 IN
  /\ Flag(IF (mint /\ C # {STORED}) \/ (~mint /\ truth[p] = th[t].snap /\ ~(rec.ph = "enter" /\ p \in rec.R)) THEN "missed" ELSE "")
  /\ truth' = [truth EXCEPT ![p] = IF mint THEN n ELSE @] /\ mem' = [mem EXCEPT ![p] = IF @ = STORED THEN val ELSE @] /\ px' = [v \in Views |-> [px[v] EXCEPT ![p] = IF @ = STORED THEN val ELSE @]]
  /\ sv' = [sv EXCEPT !.b[p] = IF @ = STORED THEN val ELSE @] /\ Race(p) /\ th' = [th EXCEPT ![t] = Idle]
GWord(t) == /\ th[t].st = "word"
            /\ LET p == th[t].p IN IF word[p] = 0 THEN Over(t, Eff(p)) ELSE th' = [th EXCEPT ![t].st = IF word[p] = GEN THEN "lock" ELSE "bit", ![t].w = word[p]] /\ UNCHANGED <<truth, mem, px, rec, err, sv>>
            /\ UNCHANGED <<hold, due, word, bit, stale, alone, page, lease, lk, land, nop, nst>>
GBit(t) == /\ th[t].st = "bit" /\ bit' = [bit EXCEPT ![th[t].p] = TRUE] /\ th' = [th EXCEPT ![t].st = IF "again" \in Fix THEN "again" ELSE "f1"]
           /\ UNCHANGED <<hold, due, word, stale, alone, px, mem, truth, sv, page, lease, lk, rec, land, nop, nst, err>>
GAgain(t) == /\ th[t].st = "again" /\ th' = [th EXCEPT ![t].st = IF word[th[t].p] = th[t].w THEN "f1" ELSE "lock"]
             /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, page, lease, lk, rec, land, nop, nst, err>>
GFlag1(t) == /\ th[t].st = "f1" /\ alone' = [alone EXCEPT ![th[t].w] = FALSE] /\ th' = [th EXCEPT ![t].st = "f2"]
             /\ UNCHANGED <<hold, due, word, bit, stale, px, mem, truth, sv, page, lease, lk, rec, land, nop, nst, err>>
GFlag2(t) == /\ th[t].st = "f2" /\ stale' = [stale EXCEPT ![th[t].w] = TRUE] /\ Over(t, Eff(th[t].p))
             /\ UNCHANGED <<hold, due, word, bit, alone, page, lease, lk, land, nop, nst>>

GLock(t) == /\ th[t].st = "lock" /\ lk = 0 /\ lk' = t /\ word' = [word EXCEPT ![th[t].p] = GEN] /\ th' = [th EXCEPT ![t].st = "strike"]
            /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, lease, rec, land, nop, nst, err>>
GStrike(t) == /\ th[t].st = "strike" /\ LET p == th[t].p  h == [hold EXCEPT ![p] = {0}] IN
                 /\ hold' = h /\ Told(h) /\ due' = [due EXCEPT ![p] = FALSE] /\ bit' = [bit EXCEPT ![p] = FALSE] /\ word' = [word EXCEPT ![p] = 0] /\ Over(t, {0})
              /\ lk' = 0 /\ UNCHANGED <<page, lease, land, nop, nst>>

GOpen(t) == /\ Opens /\ th[t].st = "want" /\ page[th[t].p] = "closed" /\ page' = [page EXCEPT ![th[t].p] = "opening"] /\ th' = [th EXCEPT ![t].st = "open1"]
            /\ UNCHANGED <<hold, due, word, bit, stale, alone, px, mem, truth, sv, lease, lk, rec, land, nop, nst, err>>
GOpen1(t) == /\ th[t].st = "open1" /\ ~lease /\ lk = 0 /\ Stripe(th[t].p) /\ lk' = t /\ th' = [th EXCEPT ![t].st = "open3"]
             /\ LET p == th[t].p IN word' = [word EXCEPT ![p] = IF @ \in Views THEN GEN ELSE @]
             /\ UNCHANGED <<hold, due, bit, stale, alone, px, mem, truth, sv, page, lease, rec, land, nop, nst, err>>
GOpen3(t) == /\ th[t].st = "open3" /\ lk' = 0
             /\ LET p == th[t].p  h1 == IF bit[p] THEN {0} ELSE hold[p]  may == 0 \in h1 /\ ~due[p]  h == [hold EXCEPT ![p] = IF may THEN {0} ELSE h1] IN
                /\ hold' = h /\ Told(h) /\ bit' = [bit EXCEPT ![p] = FALSE] /\ page' = [page EXCEPT ![p] = IF may THEN "open" ELSE "closed"] /\ word' = [word EXCEPT ![p] = IF may THEN 0 ELSE @]
             /\ th' = [th EXCEPT ![t].st = "want"]
             /\ UNCHANGED <<due, px, mem, truth, sv, lease, rec, land, nop, nst, err>>

Next == Begin \/ Look \/ Lease \/ Close \/ Take0 \/ TakeMask \/ TakeFold1 \/ TakeFold2 \/ TakeGen \/ TakeEnd \/ Read \/ Use \/ SureFold1 \/ SureFold2 \/ Accept \/ Enter \/ Alone1 \/ Alone2 \/ FoldAll1 \/ FoldAll2 \/ Rule \/ Land
        \/ \E t \in Threads : GStart(t) \/ GNative(t) \/ GWrite(t) \/ GWord(t) \/ GBit(t) \/ GAgain(t) \/ GFlag1(t) \/ GFlag2(t) \/ GLock(t) \/ GStrike(t) \/ GOpen(t) \/ GOpen1(t) \/ GOpen3(t)
Spec == Init /\ [][Next]_vars

----------------------------------------------------------------------------
NoOldUse == err # "use"
NeverBack == err # "back"
Heard == err # "missed"
Quiet(p) == Stripe(p) /\ lk = 0 /\ ~(rec.ph \in {"page", "fold", "read"})
I1 == \A p \in X : Quiet(p) => Eff(p) # {} /\ \A n \in Eff(p) : Content(n, p) = truth[p]
FlagsTrue == \A v \in Views : (lk = 0 /\ rec.ph \notin {"page", "fold", "read"} /\ \A p \in X : Stripe(p)) => (~stale[v] => \A p \in X : v \in Eff(p)) /\ (alone[v] => \A p \in X : Eff(p) = {v})
MaskTrue == \A p \in X : (word[p] \in Views /\ lk = 0) => hold[p] = {word[p]} /\ ~due[p]
=============================================================================
