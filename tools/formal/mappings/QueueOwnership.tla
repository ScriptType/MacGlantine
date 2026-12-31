\* SPDX-License-Identifier: GPL-3.0-or-later
\* Queued mapping work must keep the original address space and page tables alive.
---- MODULE QueueOwnership ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS MaxAsk, Room, Own, Lists, Bad
VARIABLES dev, lsn, call, q, hand, back, asked, done, img, um, n, err
vars == <<dev, lsn, call, q, hand, back, asked, done, img, um, n, err>>
Bd(x) == x \in Bad
S == {1, 2}
None == [s |-> 0, k |-> "", own |-> FALSE, i |-> 0]
Init == dev = [s \in S |-> "none"] /\ lsn = {} /\ call = 0 /\ q = <<>> /\ hand = [pc |-> "idle", it |-> None] /\ back = <<>> /\ asked = [s \in S |-> <<>>] /\ done = [s \in S |-> <<>>] /\ img = 0 /\ um = 0 /\ n = 0 /\ err = ""
Say(e) == IF err = "" THEN e ELSE err
Owns(k) == ~Bd("raw") /\ (IF k = "list" THEN "list" \in Own ELSE "map" \in Own)
Held(s) == dev[s] = "open" \/ (\E x \in 1..Len(q) : q[x].s = s /\ q[x].own) \/ (hand.it.s = s /\ hand.it.own) \/ (\E x \in 1..Len(back) : back[x].s = s /\ back[x].own) \/ (Bd("keeps") /\ done[s] # <<>>)
Item(s, k) == [s |-> s, k |-> k, own |-> Owns(k), i |-> n + 1]
Kinds == {"map", "unmap"} \cup (IF Lists THEN {"list"} ELSE {})
Put(s, k) == n < MaxAsk /\ Len(q) < Room /\ n' = n + 1 /\ q' = Append(q, Item(s, k)) /\ asked' = (IF k = "list" THEN asked ELSE [asked EXCEPT ![s] = Append(@, n + 1)])
Open(s) == dev[s] = "none" /\ (s = 2 => dev[1] = "gone") /\ dev' = [dev EXCEPT ![s] = "open"] /\ lsn' = lsn \cup {s} /\ UNCHANGED <<call, q, hand, back, asked, done, img, um, n, err>>
Ask(s) == dev[s] = "open" /\ s \in lsn /\ (\E k \in Kinds : Put(s, k)) /\ UNCHANGED <<dev, lsn, call, hand, back, done, img, um, err>>
Grab(s) == call = 0 /\ s \in lsn /\ call' = s /\ UNCHANGED <<dev, lsn, q, hand, back, asked, done, img, um, n, err>>
Call == call # 0 /\ (IF n < MaxAsk THEN Put(call, "map") ELSE UNCHANGED <<q, asked, n>>) /\ err' = (IF dev[call] # "open" THEN Say("queued for a closed space") ELSE err) /\ call' = 0 /\ UNCHANGED <<dev, lsn, hand, back, done, img, um>>
Leave(s) == dev[s] = "open" /\ s \in lsn /\ lsn' = lsn \ {s} /\ UNCHANGED <<dev, call, q, hand, back, asked, done, img, um, n, err>>
Close(s) == dev[s] = "open" /\ s \notin lsn /\ (call # s \/ Bd("no-wait")) /\ dev' = [dev EXCEPT ![s] = "gone"] /\ UNCHANGED <<lsn, call, q, hand, back, asked, done, img, um, n, err>>

Pop == hand.pc = "idle" /\ q # <<>> /\ q' = Tail(q) /\ LET x == Head(q) IN
       (IF x.k = "list" THEN back' = Append(back, x) /\ UNCHANGED hand ELSE hand' = [pc |-> "look", it |-> x] /\ UNCHANGED back) /\ UNCHANGED <<dev, lsn, call, asked, done, img, um, n, err>>
Now(s) == IF Bd("by-number") THEN (IF dev[2] = "open" THEN 2 ELSE s) ELSE s
Look == hand.pc = "look" /\ err' = (IF ~Held(Now(hand.it.s)) THEN Say("tables gone") ELSE err) /\ hand' = [hand EXCEPT !.pc = "apply", !.it.own = @ /\ ~Bd("drop-early")] /\ UNCHANGED <<dev, lsn, call, q, back, asked, done, img, um, n>>
Apply == /\ hand.pc = "apply" /\ LET x == hand.it IN LET t == Now(x.s) IN
            /\ done' = [done EXCEPT ![t] = Append(@, x.i)]
            /\ err' = (IF ~Held(t) THEN Say("tables gone") ELSE err)
            /\ um' = (IF x.k = "unmap" THEN x.i ELSE um)
            /\ (IF x.k = "unmap" THEN (IF Bd("notice-first") THEN img' = 0 /\ UNCHANGED back ELSE back' = Append(back, [x EXCEPT !.k = "notice", !.own = @ /\ ~Bd("notice-raw")]) /\ UNCHANGED img) ELSE UNCHANGED <<back, img>>)
         /\ hand' = [pc |-> "idle", it |-> None] /\ UNCHANGED <<dev, lsn, call, q, asked, n>>

Run == back # <<>> /\ back' = Tail(back) /\ LET x == Head(back) IN
       (IF x.k = "list" THEN err' = (IF ~Held(x.s) THEN Say("tables gone") ELSE err) /\ img' = x.i
        ELSE err' = (IF ~Held(x.s) THEN Say("tables gone") ELSE IF img > x.i THEN Say("a later image dropped") ELSE err) /\ img' = 0) /\ UNCHANGED <<dev, lsn, call, q, hand, asked, done, um, n>>
Next == Call \/ Pop \/ Look \/ Apply \/ Run \/ \E s \in S : Open(s) \/ Ask(s) \/ Grab(s) \/ Leave(s) \/ Close(s)
Spec == Init /\ [][Next]_vars
Prefix(a, c) == Len(a) <= Len(c) /\ \A x \in 1..Len(a) : a[x] = c[x]
Right == err = "" /\ \A s \in S : Prefix(done[s], asked[s])
Still == q = <<>> /\ hand.pc = "idle" /\ back = <<>> /\ call = 0
Images == Still => img = 0 \/ img > um
NoLeak == \A s \in S : Still /\ dev[s] = "gone" => ~Held(s) /\ done[s] = asked[s]

NoWait == \A s \in S : dev[s] = "open" /\ s \notin lsn /\ call # s => ENABLED Close(s)
SeenLate == ~(dev[1] = "gone" /\ dev[2] = "open" /\ hand.pc = "apply" /\ hand.it.s = 1 /\ q # <<>> /\ q[Len(q)].s = 2)
=============================================================================
