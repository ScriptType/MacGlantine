\* SPDX-License-Identifier: GPL-3.0-or-later
\* The last unmap and process exit must clear the old page's address and protection state.
---- MODULE LastUnmap ----

EXTENDS Naturals, FiniteSets
CONSTANTS Swap, Recheck, RefFirst, Null, Erase, Wait, Two, Rounds, Max
VARIABLE t
Ad == {1,2,3}
Pr(a) == IF a = 3 THEN 2 ELSE 1
K == {1,2}
Many == 9
Init == t = [n |-> 0, e |-> {}, w |-> {}, ref |-> 0, word |-> 0, ver |-> 0, lst |-> {}, reg |-> TRUE, freed |-> FALSE, end |-> FALSE, ag |-> 0, cnt |-> FALSE,
             pc |-> [k \in K |-> "idle"], a |-> [k \in K |-> 0], old |-> [k \in K |-> <<0,0>>], ret |-> [k \in K |-> "idle"], todo |-> {}, c |-> "start", r |-> Rounds, live |-> {}, bad |-> FALSE, seen |-> {}]
See(s, x) == [s EXCEPT !.seen = @ \cup {x}]
Word(s, v, l) == [s EXCEPT !.word = v, !.lst = l, !.ver = IF Swap = "Stamp" /\ v # s.word THEN @ + 1 ELSE @]

Known(s, x) == Pr(x) = 2 \/ s.reg
Lives(s, x) == Known(s, x) /\ x \in s.e
Looks(s, ps) == [s EXCEPT !.bad = @ \/ (s.freed /\ \E x \in ps : Pr(x) = 1 /\ s.reg)]
Put(s, v) == LET a == Word(s, v, {}) IN IF Swap = "Every" THEN [a EXCEPT !.ver = @ + 1] ELSE a
Fold(s, l) == IF l = {} THEN Put(s, 0) ELSE IF Cardinality(l) = 1 THEN Put(s, CHOOSE x \in l : TRUE) ELSE Word(s, Many, l)
Prune(s, l, keep) == Fold(Looks(s, l \ keep), {x \in l : x \in keep \/ Lives(s, x)})

Can(k) == t.pc[k] = "idle" /\ t.n < Max /\ (k = 1 => ~t.end)
To(s, k, x) == [s EXCEPT !.pc[k] = x]
Mark(s) == IF Swap \in {"Stamp","Every","Narrow"} THEN [s EXCEPT !.ver = @ + 1] ELSE s
Map(k) == Can(k) /\ \E x \in Ad \ t.e : Pr(x) = k /\ (x = 2 => Two) /\ t' = To([t EXCEPT !.n = @ + 1, !.a[k] = x, !.ref = IF RefFirst THEN @ + 1 ELSE @], k, "entry")
K1(k) == t.pc[k] = "entry" /\ t' = To([t EXCEPT !.e = @ \cup {t.a[k]}, !.w = @ \cup {t.a[k]}], k, "add")
K2(k) == t.pc[k] = "add" /\ LET x == t.a[k] IN t' = To(IF t.word = 0 THEN Put(t, x) ELSE IF t.word = x THEN Mark(t) ELSE t, k, IF t.word = 0 \/ (t.word = x /\ Swap # "Lock") THEN "ref" ELSE "list")
K3(k) == t.pc[k] = "list" /\ LET x == t.a[k] IN
         \E s \in (IF t.word = 0 \/ (t.word = x /\ Swap = "Lock") THEN {Put(t, x)} ELSE IF t.word = x THEN {Mark(t)} ELSE IF t.word = Many THEN {Word(t, Many, t.lst \cup {x}), Prune(t, t.lst \cup {x}, {x})} ELSE {Word(t, Many, {t.word, x})}) : t' = To(s, k, "ref")
K4(k) == t.pc[k] = "ref" /\ t' = To([t EXCEPT !.ref = IF RefFirst THEN @ ELSE @ + 1], k, "ag")
K5(k) == t.pc[k] = "ag" /\ t.ag = 0 /\ t' = To([t EXCEPT !.w = IF t.cnt THEN @ \ {t.a[k]} ELSE @], k, "idle")

Unmap(k) == Can(k) /\ \E x \in t.e : Pr(x) = k /\ t' = To([t EXCEPT !.n = @ + 1, !.a[k] = x, !.e = @ \ {x}, !.w = @ \ {x}, !.ret[k] = "idle"], k, "down")
R0(k) == t.pc[k] = "down" /\ t' = To([t EXCEPT !.ref = @ - 1], k, "rm")
R1(k) == t.pc[k] = "rm" /\ t' = IF Swap = "Lock" THEN To(t, k, IF t.ref = 0 THEN "rmlist" ELSE t.ret[k]) ELSE IF t.word # Many /\ t.ref = 0 THEN To([t EXCEPT !.old[k] = <<t.word, t.ver>>], k, "cas") ELSE To(t, k, IF t.word = Many /\ t.ref = 0 THEN "rmlist" ELSE t.ret[k])
R2(k) == t.pc[k] = "cas" /\ t' = IF <<t.word, t.ver>> = t.old[k] THEN See(To(Word(t, 0, {}), k, t.ret[k]), "cleared") ELSE To(t, k, "rm")
R3(k) == t.pc[k] = "rmlist" /\ t' = IF ((t.word = Many \/ Swap = "Lock") /\ t.ref = 0) \/ ~Recheck THEN See(To(Word(t, 0, {}), k, t.ret[k]), "list cleared") ELSE To(t, k, t.ret[k])

End == Can(1) /\ t' = To([t EXCEPT !.n = @ + 1, !.end = TRUE, !.todo = {x \in t.e : Pr(x) = 1}, !.ret[1] = "fin"], 1, "fin")
E1 == t.pc[1] = "fin" /\ t.todo # {} /\ \E x \in t.todo : t' = To([t EXCEPT !.todo = @ \ {x}], 1, "down")
E2 == t.pc[1] = "fin" /\ t.todo = {} /\ t' = To([t EXCEPT !.reg = ~Null], 1, "erase")
E3 == t.pc[1] = "erase" /\ t' = To(IF Erase /\ t.word = Many /\ (\E x \in t.lst : Pr(x) = 1) THEN Prune(t, {x \in t.lst : Pr(x) = 2}, {}) ELSE t, 1, "wait")
E4 == t.pc[1] = "wait" /\ (Wait => t.ag = 0) /\ t' = See(To([t EXCEPT !.freed = TRUE], 1, "gone"), IF t.c \in {"has","start"} THEN "gone" ELSE "gone during a count")

C0 == t.c = "start" /\ t.r > 0 /\ t.ag = 0 /\ t' = [t EXCEPT !.ag = 9, !.cnt = TRUE, !.r = @ - 1, !.c = "word", !.live = {}]
One(s) == IF s.word \in Ad /\ Known(s, s.word) THEN {s.word} ELSE {}
C1 == t.c = "word" /\ t' = IF t.word = Many THEN [t EXCEPT !.c = "look"] ELSE [t EXCEPT !.live = One(t), !.c = "close"]
C2 == t.c = "look" /\ t' = LET s == IF t.word = Many THEN Prune(t, t.lst, {}) ELSE t IN [s EXCEPT !.live = IF s.word = Many THEN s.lst ELSE One(s), !.c = "close"]
C3 == t.c = "close" /\ t.live # {} /\ \E x \in t.live : t' = See([t EXCEPT !.live = @ \ {x}, !.w = @ \ {x}, !.bad = @ \/ (t.freed /\ Pr(x) = 1)], IF Cardinality(t.live) > 1 THEN "two closed" ELSE "closed")
C4 == t.c = "close" /\ t.live = {} /\ t' = [t EXCEPT !.ag = 0, !.c = "has"]
C5 == t.c = "has" /\ t.ag = 0 /\ t' = [t EXCEPT !.cnt = FALSE, !.c = "start", !.w = t.e]
Quiet == \A k \in K : t.pc[k] \in {"idle","gone"}
Done == Quiet /\ t.c \in {"start","has"} /\ (t.n >= Max \/ t.end)
Next == (\E k \in K : Map(k) \/ K1(k) \/ K2(k) \/ K3(k) \/ K4(k) \/ K5(k) \/ Unmap(k) \/ R0(k) \/ R1(k) \/ R2(k) \/ R3(k)) \/ End \/ E1 \/ E2 \/ E3 \/ E4 \/ C0 \/ C1 \/ C2 \/ C3 \/ C4 \/ C5 \/ (Done /\ UNCHANGED t)
Spec == Init /\ [][Next]_t

Used(x) == x \in t.e /\ ~(t.a[Pr(x)] = x /\ t.pc[Pr(x)] \in {"entry","add","list","ref","ag"}) /\ (Pr(x) = 1 => ~t.end)

NoFreed == ~t.bad

Listed == \A x \in Ad : Used(x) => t.word = x \/ (t.word = Many /\ x \in t.lst)

Closed == t.ag = 0 /\ t.cnt => \A x \in Ad : Used(x) => x \notin t.w

Clean == Quiet /\ t.ref = 0 => t.word = 0 /\ t.lst = {}

CleanBut == Quiet /\ t.ref = 0 => t.lst = {} /\ (t.word = 0 \/ (t.word \in Ad /\ ~Known(t, t.word)))
Refs == Quiet => t.ref = Cardinality({x \in t.e : Pr(x) = 1 => ~t.end})
Reach == ~({"list cleared","cleared","two closed"} \subseteq t.seen)
ReachGone == ~("gone" \in t.seen /\ "two closed" \in t.seen /\ t.r = 0 /\ t.c = "has")
===============================================================================
