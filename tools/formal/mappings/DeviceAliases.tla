\* SPDX-License-Identifier: GPL-3.0-or-later
\* Publishing a device alias must not leave a window in which a protected page is writable.
---- MODULE DeviceAliases ----

EXTENDS Naturals, FiniteSets
CONSTANTS Start, New, Cnt, Form, Look, Guard, Again, Back, Give, Stores
VARIABLE t
D3 == {1,2,3}
Many == 9
L == {"CG","MG","AG","DL"}
Init == t = [lk |-> [l \in L |-> ""], word |-> IF Cardinality(Start) = 1 THEN CHOOSE d \in Start : TRUE ELSE Many, lst |-> IF Cardinality(Start) = 1 THEN {} ELSE Start,
             map |-> Start, cnt |-> {}, w |-> FALSE, m |-> "start", c |-> "start", v |-> "run", d |-> "no", g |-> "word", ans |-> [x \in {"C","V","G"} |-> {}], left |-> Stores,
             debt |-> FALSE, sto |-> FALSE, clob |-> FALSE, bad |-> FALSE, seen |-> {}]
Free(l) == t.lk[l] = ""
Get(s, x, l) == [s EXCEPT !.lk[l] = x]
Drop(s, ls) == [s EXCEPT !.lk = [l \in L |-> IF l \in ls THEN "" ELSE @[l]]]
See(s, x) == [s EXCEPT !.seen = @ \cup {x}]
Reason(s) == (s.cnt \cap s.map) # {} \/ s.debt

LookWord(x, now, lock, done) == t' = IF t.word = Many THEN [t EXCEPT ![now] = lock] ELSE [t EXCEPT ![now] = done, !.ans[x] = {t.word} \ {0}]
LookLock(x, now, read) == Free(Look) /\ t' = [Get(t, x, Look) EXCEPT ![now] = read]
LookRead(x, now, done) == t' = [Drop(t, {Look}) EXCEPT ![now] = done, !.ans[x] = IF Again /\ t.word # Many THEN {t.word} \ {0} ELSE t.lst]

M0 == t.m = "start" /\ Free("MG") /\ t' = [Get(t, "M", "MG") EXCEPT !.m = IF Form = "step" THEN "ag" ELSE "dl"]
M1 == t.m = "ag" /\ Free("AG") /\ t' = [Get(t, "M", "AG") EXCEPT !.m = "dl"]
M2 == t.m = "dl" /\ IF Guard THEN Free("DL") /\ t' = [Get(t, "M", "DL") EXCEPT !.m = "tear"] ELSE t' = [t EXCEPT !.m = "tear"]
M3 == t.m = "tear" /\ t' = [t EXCEPT !.m = "put", !.lst = {}, !.map = @ \cup {New}]
Keep == IF t.word = Many THEN Start ELSE {t.word}
M4 == t.m = "put" /\ t' = [Drop(t, IF Guard THEN {"DL"} ELSE {}) EXCEPT !.lst = Keep \cup {New}, !.word = Many, !.m = IF Form = "step" THEN "look" ELSE "unlock"]
M5 == t.m = "unlock" /\ t' = [Drop(t, {"MG"}) EXCEPT !.m = "settle"]
M6 == t.m = "settle" /\ Free("AG") /\ t' = [Get(t, "M", "AG") EXCEPT !.m = "look"]
M7 == t.m = "look" /\ t' = [Drop(IF New \in t.cnt \/ t.debt THEN See([t EXCEPT !.w = FALSE], "closed") ELSE t, IF Form = "step" THEN {"AG","MG"} ELSE {"AG"}) EXCEPT !.m = IF Back THEN "u0" ELSE "end"]

U0 == t.m = "u0" /\ Free("MG") /\ New \notin t.cnt /\ t.c \in {"start","end"} /\ t' = [Get(t, "M", "MG") EXCEPT !.m = "u1"]
U1 == t.m = "u1" /\ IF Guard THEN Free("DL") /\ t' = [Get(t, "M", "DL") EXCEPT !.m = "u2"] ELSE t' = [t EXCEPT !.m = "u2"]
U2 == t.m = "u2" /\ t' = [t EXCEPT !.lst = {}, !.map = @ \ {New}, !.word = IF Cardinality(Start) = 1 THEN CHOOSE d \in Start : TRUE ELSE @, !.m = "u3"]
U3 == t.m = "u3" /\ t' = [Drop(t, {"MG"} \cup (IF Guard THEN {"DL"} ELSE {})) EXCEPT !.lst = IF Cardinality(Start) = 1 THEN {} ELSE Start, !.m = "end"]

C0 == t.c = "start" /\ t.m \notin {"u0","u1","u2","u3"} /\ Free("CG") /\ t' = [Get(t, "C", "CG") EXCEPT !.c = "ag"]
C1 == t.c = "ag" /\ Free("AG") /\ t' = [Get(t, "C", "AG") EXCEPT !.c = "word"]
C2 == (t.c = "word" /\ LookWord("C", "c", "lock", "add")) \/ (t.c = "lock" /\ LookLock("C", "c", "read")) \/ (t.c = "read" /\ LookRead("C", "c", "add"))
C3 == t.c = "add" /\ t' = [Drop(t, {"AG","CG"}) EXCEPT !.cnt = @ \cup {Cnt}, !.w = IF Cnt \in t.map THEN FALSE ELSE @, !.c = IF Give THEN "has" ELSE "end", !.seen = IF Cnt \in t.map THEN @ ELSE @ \cup {"hole"}]
C4 == t.c = "has" /\ Free("CG") /\ Free("AG") /\ t' = [t EXCEPT !.cnt = @ \ {Cnt}, !.c = "end"]

Store == t.v = "run" /\ t.left > 0 /\ t' = IF t.w THEN [t EXCEPT !.left = @ - 1, !.sto = @ \/ t.debt] ELSE [t EXCEPT !.left = @ - 1, !.v = "ag"]
V1 == t.v = "ag" /\ Free("AG") /\ t' = [Get(t, "V", "AG") EXCEPT !.v = "word"]
V2 == (t.v = "word" /\ LookWord("V", "v", "lock", "open")) \/ (t.v = "lock" /\ LookLock("V", "v", "read")) \/ (t.v = "read" /\ LookRead("V", "v", "open"))
V3 == t.v = "open" /\ t' = LET s == [Drop(t, {"AG"}) EXCEPT !.v = "run"] IN IF (t.ans["V"] \cap t.cnt) = {} /\ ~t.debt THEN See([s EXCEPT !.w = TRUE], "opened") ELSE s

D0 == t.d = "no" /\ Free("AG") /\ (t.cnt \cap t.map) # {} /\ t' = [t EXCEPT !.debt = TRUE, !.d = "owes", !.sto = FALSE]
D1 == t.d = "owes" /\ Free("AG") /\ t' = [t EXCEPT !.debt = FALSE, !.d = "end", !.clob = t.sto]

G1 == (t.g = "word" /\ LookWord("G", "g", "lock", "got")) \/ (t.g = "lock" /\ LookLock("G", "g", "read")) \/ (t.g = "read" /\ LookRead("G", "g", "got"))
G2 == t.g = "got" /\ t' = [t EXCEPT !.g = "word", !.bad = @ \/ 1 \notin t.ans["G"], !.ans["G"] = {}]
Work == M0 \/ M1 \/ M2 \/ M3 \/ M4 \/ M5 \/ M6 \/ M7 \/ U0 \/ U1 \/ U2 \/ U3 \/ C0 \/ C1 \/ C2 \/ C3 \/ C4 \/ Store \/ V1 \/ V2 \/ V3 \/ D0 \/ D1 \/ G1 \/ G2

Main == M0 \/ M1 \/ M2 \/ M3 \/ M4 \/ M5 \/ M6 \/ M7 \/ U0 \/ U1 \/ U2 \/ U3 \/ C0 \/ C1 \/ C2 \/ C3 \/ C4 \/ V1 \/ V2 \/ V3
Next == Work
Spec == Init /\ [][Next]_t

NoFreeze == (t.m = "end" /\ t.c = "end" /\ t.v = "run") \/ ENABLED Main \/ t.lk["DL"] = "G" \/ t.lk["MG"] = "G" \/ (t.m = "u0" /\ t.c = "has")

Closed == Free("AG") /\ Reason(t) => ~t.w
NoOlder == ~t.clob

Answer == ~t.bad
Reach == ~({"hole","closed","opened"} \subseteq t.seen)
===============================================================================
