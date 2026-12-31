\* SPDX-License-Identifier: GPL-3.0-or-later
\* A page must not be returned while any fragment of a GPU write to it can still run.
---- MODULE PendingWrites ----

EXTENDS Naturals, FiniteSets
CONSTANTS N, Subs, DrawHolds, WaitLift, Refuse, Lift, Order, Rest, Newest, Cover, CleanBy, NoteWhen, Window, Span, Few, Trace
VARIABLE t
C == 1..4
W == 1..N
Page(p) == IF p = 1 THEN {1,2} ELSE {3,4}
Ranges == IF Few THEN {{1}, {1,2}, {2,3}, {3,4}, 1..4} ELSE {a..b : a \in C, b \in C} \ {{}}
NoAsk == [k |-> "none", s |-> {}, pc |-> 0, now |-> 0, todo |-> {}, g |-> 0, v |-> 0]
Init == t = [cur |-> 1, gpu |-> 0, win |-> 0, sub |-> FALSE, late |-> {}, wk |-> [i \in W |-> [st |-> "no", r |-> {}, rec |-> 0, nt |-> FALSE]], mk |-> [c \in C |-> [t |-> 0, i |-> 0]],
             ask |-> NoAsk, bad |-> FALSE, badread |-> FALSE, needless |-> FALSE, seen |-> {}]
Mx(S) == CHOOSE x \in S : \A y \in S : y <= x
Live(s) == {c \in C : s.mk[c].t # 0}
Ended(s, i) == s.wk[i].st = "recorded" /\ s.wk[i].rec <= s.gpu
Under(s, i) == s.wk[i].st = "noted" \/ (s.wk[i].st = "recorded" /\ s.wk[i].rec > s.gpu)
Tidy(s) == IF s.ask.k # "none" THEN s ELSE [s EXCEPT !.wk = [i \in W |-> IF Ended(s, i) /\ @[i].nt THEN [st |-> "done", r |-> {}, rec |-> 0, nt |-> TRUE] ELSE @[i]]]
Say(s, x) == IF Trace THEN [s EXCEPT !.seen = @ \cup x] ELSE s
Free1 == t.ask.k = "none"

Open == Window /\ t.win = 0 /\ (DrawHolds => Free1) /\ (\E i \in W : t.wk[i].st = "no") /\ t' = [t EXCEPT !.win = t.cur, !.sub = FALSE]
Marked(s, i, r) ==
  LET x == IF Cover = "all" \/ r \cap Page(1) = {} THEN r ELSE r \cap Page(1)
      hit == {s.mk[c].i : c \in x} \ {0}
      a == [c \in C |-> IF c \in x THEN (IF Newest \/ s.mk[c].t = 0 THEN [t |-> s.cur, i |-> i] ELSE s.mk[c]) ELSE IF ~Rest /\ s.mk[c].i \in hit THEN [t |-> 0, i |-> 0] ELSE s.mk[c]]
      u == {c \in C : a[c].t # 0}
      lo == CHOOSE c \in u : \A d \in u : c <= d
      hi == Mx(u)
  IN [s EXCEPT !.mk = IF Span THEN [c \in C |-> IF c \in lo..hi THEN [t |-> s.cur, i |-> i] ELSE a[c]] ELSE a]
Note(i) == NoteWhen = "before" /\ Free1 /\ (Window => t.win # 0) /\ t.wk[i].st = "no" /\ (\A j \in W : j < i => t.wk[j].st # "no") /\
           \E r \in Ranges : t' = [Marked(t, i, r) EXCEPT !.wk[i] = [st |-> "noted", r |-> r, rec |-> 0, nt |-> TRUE]]
Record(i) == (Window => t.win # 0) /\ IF NoteWhen = "before" THEN t.wk[i].st = "noted" /\ t' = [t EXCEPT !.wk[i].st = "recorded", !.wk[i].rec = t.cur]
             ELSE t.wk[i].st = "no" /\ (\A j \in W : j < i => t.wk[j].nt) /\ \E r \in Ranges : t' = [t EXCEPT !.wk[i] = [st |-> "recorded", r |-> r, rec |-> t.cur, nt |-> FALSE]]
NoteLate(i) == NoteWhen = "after" /\ Free1 /\ t.wk[i].st = "recorded" /\ ~t.wk[i].nt /\ t' = Tidy([Marked(t, i, t.wk[i].r) EXCEPT !.wk[i].nt = TRUE])
Close == t.win # 0 /\ (\A i \in W : t.wk[i].st # "noted" /\ (t.wk[i].st = "recorded" => t.wk[i].nt)) /\
         t' = [t EXCEPT !.win = 0, !.sub = FALSE, !.late = IF t.sub THEN @ \cup {<<t.win, t.cur>>} ELSE @]
Submit == t.cur < Subs /\ t' = [t EXCEPT !.cur = @ + 1, !.sub = @ \/ t.win # 0]

Chip == t.gpu < t.cur - 1 /\ t' = Tidy([t EXCEPT !.gpu = @ + 1, !.late = {l \in @ : l[2] > t.gpu + 1}])

Up1(s, x) == IF Lift /\ s.win # 0 /\ x >= s.win THEN Mx({x, s.cur}) ELSE x
Up2(s, x, v) == IF Lift THEN Mx({v} \cup {l[2] : l \in {m \in s.late : m[1] <= x /\ x < m[2]}}) ELSE v
IsFree(s, x) == Up2(s, x, Up1(s, x)) <= s.gpu
Gone(x) == CASE CleanBy = "free" -> IsFree(t, x) [] CleanBy = "raw" -> x <= t.gpu [] CleanBy = "never" -> FALSE [] OTHER -> TRUE
Clean == Free1 /\ (\E c \in Live(t) : Gone(t.mk[c].t)) /\ t' = Say([t EXCEPT !.mk = [c \in C |-> IF @[c].t # 0 /\ Gone(@[c].t) THEN [t |-> 0, i |-> 0] ELSE @[c]]], {"clean"})

MayAsk == Free1 /\ (DrawHolds => t.win = 0) /\ \E i \in W : t.wk[i].st # "no"
Ticks(s, S) == {s.mk[c].t : c \in S} \ {0}
Hand(p) == MayAsk /\ t' = [t EXCEPT !.ask = [NoAsk EXCEPT !.k = "hand", !.s = Page(p), !.pc = 1, !.todo = Ticks(t, Page(p))]]
Read(r) == MayAsk /\ Ticks(t, r) # {} /\ t' = [t EXCEPT !.ask = [NoAsk EXCEPT !.k = "read", !.s = r, !.pc = 2, !.now = Mx(Ticks(t, r)), !.v = Mx(Ticks(t, r))]]
Touch(s, S) == {i \in W : s.wk[i].st # "no" /\ s.wk[i].r \cap S # {}}
Give(s) == Say(Tidy([s EXCEPT !.ask = NoAsk, !.bad = @ \/ \E i \in Touch(s, s.ask.s) : Under(s, i)]), {"given"} \cup (IF \E i \in W : Under(s, i) THEN {"beside"} ELSE {}))

No(s) == Say(Tidy([s EXCEPT !.ask = NoAsk, !.needless = @ \/ (s.ask.v = s.ask.now /\ \A i \in Touch(s, s.ask.s) : s.wk[i].st = "recorded" /\ s.wk[i].rec <= s.ask.g)]),
             {"refused"} \cup (IF s.ask.now <= s.ask.g THEN {"lifted"} ELSE {}))
A == t.ask
HNext == A.k = "hand" /\ A.pc = 1 /\ IF A.todo = {} \/ ~Refuse THEN t' = Give(t) ELSE \E x \in A.todo : t' = [t EXCEPT !.ask = [@ EXCEPT !.now = x, !.v = x, !.todo = @ \ {x}, !.g = t.gpu, !.pc = 2]]

Step2 == A.pc = 2 /\ t' = [t EXCEPT !.ask = [@ EXCEPT !.v = Up1(t, A.now), !.pc = 3]]
Step3 == A.pc = 3 /\ LET v == Up2(t, A.now, A.v)  g == IF Order = "current-first" THEN t.gpu ELSE A.g IN
         IF A.k = "read" THEN t' = [t EXCEPT !.ask = [@ EXCEPT !.v = v, !.pc = 4]]
         ELSE IF v <= g THEN t' = [t EXCEPT !.ask.pc = 1] ELSE t' = No([t EXCEPT !.ask.v = v])
Back(s) == Tidy([s EXCEPT !.ask = NoAsk, !.badread = @ \/ \E i \in Touch(s, s.ask.s) : Under(s, i)])
Waited == A.k = "read" /\ A.pc = 4 /\ (Refuse => A.v <= t.gpu) /\ t' = IF WaitLift = "again" /\ ~IsFree(t, A.now) THEN [t EXCEPT !.ask.pc = 2] ELSE Back(t)
Next == Open \/ Close \/ Submit \/ Chip \/ Clean \/ HNext \/ Step2 \/ Step3 \/ Waited \/ (\E i \in W : Note(i) \/ Record(i) \/ NoteLate(i)) \/ (\E p \in {1,2} : Hand(p)) \/ \E r \in Ranges : Read(r)
Spec == Init /\ [][Next]_t

NoHandOver == ~t.bad
NoShortRead == ~t.badread

Exact == ~t.needless

Listed == \A i \in W : Under(t, i) /\ t.wk[i].nt => \A c \in t.wk[i].r : t.mk[c].t # 0 /\ ~IsFree(t, t.mk[c].t)

ReachBeside == ~("beside" \in t.seen /\ "clean" \in t.seen)
ReachLifted == ~("lifted" \in t.seen)
ReachRest == ~(\E i, j \in W : i < j /\ Under(t, i) /\ Under(t, j) /\ (\E c \in t.wk[i].r \cap t.wk[j].r : t.mk[c].i = j) /\ (\E c \in t.wk[i].r \ t.wk[j].r : t.mk[c].i = i) /\ t.late # {})
===============================================================================
