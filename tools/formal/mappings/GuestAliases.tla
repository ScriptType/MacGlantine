\* SPDX-License-Identifier: GPL-3.0-or-later
\* Closing a physical page to writes must cover every guest alias.
---- MODULE GuestAliases ----

EXTENDS Naturals, FiniteSets
CONSTANTS LookAt, MapOrder, Sees, All, Clean, Again, Rounds, Stores, Adds, Max
VARIABLE t
Ad == 1..Adds
Many == 9
L == {"KP","AG","GL"}
Init == t = [lk |-> [l \in L |-> ""], e |-> [a \in Ad |-> IF a = 1 THEN "m" ELSE "-"], w |-> [a \in Ad |-> a = 1], word |-> 1, lst |-> {}, cnt |-> FALSE, debt |-> FALSE, sto |-> FALSE, clob |-> FALSE,
             n |-> 0, m |-> "idle", ma |-> 1, r |-> Rounds, c |-> "start", todo |-> {}, dead |-> {}, live |-> {}, d |-> "no", v |-> "run", va |-> 1, left |-> Stores, deaf |-> FALSE, seen |-> {}]
Free(l) == t.lk[l] = ""
Get(s, x, l) == [s EXCEPT !.lk[l] = x]
Drop(s, ls) == [s EXCEPT !.lk = [l \in L |-> IF l \in ls THEN "" ELSE @[l]]]
See(s, x) == [s EXCEPT !.seen = @ \cup {x}]
Alive(s) == {a \in Ad : s.e[a] = "m"}

Entry(s, a) == [s EXCEPT !.e[a] = "m", !.w[a] = TRUE]
Add(s, a) == IF s.word = 0 THEN [s EXCEPT !.word = a] ELSE IF s.word = a THEN s
             ELSE LET l == (IF s.word = Many THEN s.lst ELSE {s.word}) \cup {a}
                      k == IF Clean THEN {x \in l : s.e[x] = "m" \/ x = a} ELSE l
                  IN IF Cardinality(k) = 1 THEN [s EXCEPT !.word = a, !.lst = {}] ELSE [s EXCEPT !.word = Many, !.lst = k]
Op == t.m = "idle" /\ t.n < Max /\ Free("KP") /\ \E a \in Ad :
      \/ t.e[a] # "m" /\ t' = [Get(t, "M", "KP") EXCEPT !.n = @ + 1, !.ma = a, !.m = IF MapOrder = "entry-first" THEN "entry" ELSE "gl"]
      \/ t.e[a] = "m" /\ \E x \in {"-","o"} : t' = [t EXCEPT !.n = @ + 1, !.e[a] = x, !.w[a] = FALSE]
M1 == t.m = "entry" /\ t' = [Entry(t, t.ma) EXCEPT !.m = IF MapOrder = "entry-first" THEN "gl" ELSE "ag"]
M2 == t.m = "gl" /\ Free("GL") /\ t' = [Add(t, t.ma) EXCEPT !.m = IF MapOrder = "entry-first" THEN "ag" ELSE "entry"]
M3 == t.m = "ag" /\ Free("AG") /\ t' = [Drop(IF t.cnt \/ (Sees = "both" /\ t.debt) THEN See([t EXCEPT !.w[t.ma] = FALSE], "map-closed") ELSE t, {"KP"}) EXCEPT !.m = "idle"]

C0 == t.c = "start" /\ t.r > 0 /\ Free("AG") /\ t' = [Get(t, "C", "AG") EXCEPT !.r = @ - 1, !.c = "word", !.cnt = TRUE, !.dead = {}, !.live = {}]
C1 == t.c = "word" /\ t' = IF t.word # Many THEN [t EXCEPT !.live = {t.word}, !.c = "close"]
                           ELSE IF ~All THEN [t EXCEPT !.live = {CHOOSE a \in t.lst : TRUE}, !.c = "close"]
                           ELSE [t EXCEPT !.c = IF LookAt = "out" THEN "peek" ELSE "gl", !.todo = t.lst]
Judge(s, a) == IF s.e[a] = "m" THEN [s EXCEPT !.live = @ \cup {a}, !.todo = @ \ {a}] ELSE See([s EXCEPT !.dead = @ \cup {a}, !.todo = @ \ {a}], "dropped")
C2 == t.c = "peek" /\ (IF t.todo = {} THEN t' = [t EXCEPT !.c = "gl"] ELSE \E a \in t.todo : t' = Judge(t, a))
C3 == t.c = "gl" /\ Free("GL") /\ t' = IF Again /\ t.word # Many THEN [t EXCEPT !.live = {t.word}, !.c = "close"] ELSE [Get(t, "C", "GL") EXCEPT !.c = "look", !.todo = IF LookAt = "out" THEN {} ELSE t.lst]
C4 == t.c = "look" /\ t.todo # {} /\ (LookAt = "kernel" => Free("KP")) /\ \E a \in t.todo : t' = Judge(t, a)
C5 == t.c = "look" /\ t.todo = {} /\ LET k == t.lst \ t.dead IN
      t' = [Drop(t, {"GL"}) EXCEPT !.c = "close", !.lst = IF Cardinality(k) < 2 THEN {} ELSE k, !.word = IF k = {} THEN 0 ELSE IF Cardinality(k) = 1 THEN CHOOSE a \in k : TRUE ELSE Many]
C6 == t.c = "close" /\ t.live \ {0} # {} /\ \E a \in t.live \ {0} : t' = [t EXCEPT !.w[a] = FALSE, !.live = @ \ {a}, !.seen = IF Cardinality(t.live) >= 2 THEN @ \cup {"both-closed"} ELSE @]
C7 == t.c = "close" /\ t.live \ {0} = {} /\ t' = [Drop(t, {"AG"}) EXCEPT !.c = "has"]
C8 == t.c = "has" /\ Free("AG") /\ t' = [t EXCEPT !.cnt = FALSE, !.c = "start"]

D0 == t.d = "no" /\ Free("AG") /\ t.cnt /\ t' = [t EXCEPT !.debt = TRUE, !.d = "owes", !.sto = FALSE]
D1 == t.d = "owes" /\ Free("AG") /\ t' = [t EXCEPT !.debt = FALSE, !.d = "end", !.clob = t.sto]

Mapped(a) == t.e[a] = "m" /\ ~(t.m # "idle" /\ t.ma = a)
Store == t.v = "run" /\ t.left > 0 /\ \E a \in Ad : Mapped(a) /\
         t' = IF t.w[a] THEN [t EXCEPT !.left = @ - 1, !.sto = @ \/ t.debt, !.deaf = @ \/ t.debt \/ (t.cnt /\ t.c = "has")] ELSE [t EXCEPT !.left = @ - 1, !.v = "ag", !.va = a]
V1 == t.v = "ag" /\ Free("AG") /\ t' = [t EXCEPT !.v = "run", !.w[t.va] = @ \/ (t.e[t.va] = "m" /\ ~t.cnt /\ ~t.debt)]
Main == Op \/ M1 \/ M2 \/ M3 \/ C0 \/ C1 \/ C2 \/ C3 \/ C4 \/ C5 \/ C6 \/ C7 \/ C8 \/ V1
Next == Main \/ D0 \/ D1 \/ Store
Spec == Init /\ [][Next]_t

NoFreeze == (t.m = "idle" /\ t.v = "run" /\ t.c \in {"start","has"}) \/ ENABLED Main

Closed == Free("AG") /\ (t.cnt \/ t.debt) => \A a \in Ad : Mapped(a) => ~t.w[a]

Listed == Free("GL") => \A a \in Ad : Mapped(a) => (t.word = a \/ (t.word = Many /\ a \in t.lst))
Heard == ~t.deaf
NoOlder == ~t.clob

Short == t.m = "ag" /\ Free("GL") /\ t.word = Many => Cardinality(t.lst) <= Cardinality(Alive(t))
Reach == ~({"both-closed","dropped","map-closed"} \subseteq t.seen)
===============================================================================
