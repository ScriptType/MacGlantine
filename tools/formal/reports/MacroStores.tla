\* SPDX-License-Identifier: GPL-3.0-or-later
\* Macro writes and reductions must reach guest memory exactly once in command order.
---- MODULE MacroStores ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS N, Kinds, Bad
VARIABLES prog, f, q, wait, b, hold, due, mem, buf, heldv, ev, err
vars == <<prog, f, q, wait, b, hold, due, mem, buf, heldv, ev, err>>
Bd(x) == x \in Bad
RECURSIVE V(_)
V(i) == IF i = 0 THEN <<0>> ELSE CASE prog[i] \in {"g", "s", "w"} -> <<i>> [] prog[i] = "r" -> Append(V(i - 1), i) [] OTHER -> V(i - 1)
Init == prog \in [1..N -> Kinds] /\ f = 0 /\ q = <<>> /\ wait = 0 /\ b = 0 /\ hold = {"mem"} /\ due = FALSE /\ mem = <<0>> /\ buf = <<>> /\ heldv = <<>> /\ ev = [i \in 1..N |-> 0] /\ err = ""
Say(e) == IF err = "" THEN e ELSE err
Out(i) == IF Bd("skipped") /\ prog[i] \in {"w", "r"} /\ (\E j \in 1..(i - 1) : prog[j] = prog[i]) THEN (IF wait = 0 THEN <<>> ELSE <<wait>>) ELSE IF wait = 0 THEN <<i>> ELSE IF Bd("past-wait") /\ prog[i] \in {"w", "r"} THEN <<i, wait>> ELSE <<wait, i>>

Tells == IF Bd("untold") THEN 0 ELSE IF Bd("told-twice") THEN 2 ELSE 1
Store(i, v) == mem' = v /\ ev' = [ev EXCEPT ![i] = @ + Tells] /\ (IF Bd("untold") THEN UNCHANGED <<hold, due>> ELSE hold' = {"mem"} /\ due' = FALSE)
New(i) == IF prog[i] = "w" THEN <<i>> ELSE IF Bd("twice") THEN Append(Append(mem, i), i) ELSE Append(mem, i)

Pass == /\ f < N /\ prog[f + 1] # "m" /\ f' = f + 1 /\ UNCHANGED <<prog, b, buf, heldv, err>>
        /\ LET i == f + 1 IN
           IF Bd("front-store") /\ prog[i] \in {"w", "r"} THEN Store(i, New(i)) /\ q' = q \o (IF wait = 0 THEN <<i>> ELSE <<wait, i>>) /\ wait' = 0
           ELSE /\ UNCHANGED <<hold, due, mem, ev>>
                /\ \/ prog[i] = "d" /\ wait' = i /\ q' = q \o (IF wait = 0 THEN <<>> ELSE <<wait>>)
                   \/ wait' = 0 /\ q' = q \o Out(i)
Writer(i) == prog[i] \in {"g", "s", "w", "r"} /\ ~(Bd("unseen") /\ prog[i] = "r")
Queued == {k \in 1..Len(q) : Writer(q[k])}
Last == CHOOSE k \in Queued : \A j \in Queued : j <= k
Known(i) == prog[i] = "w" \/ (Bd("overlay") /\ prog[i] = "r")

MRead == /\ f < N /\ prog[f + 1] = "m" /\ (IF wait # 0 THEN q' = Append(q, wait) /\ wait' = 0 /\ UNCHANGED <<f, err>>
            ELSE /\ (IF Queued # {} THEN Known(q[Last]) ELSE "mem" \in hold \/ Bd("unseen"))
                 /\ LET got == IF Queued # {} THEN <<q[Last]>> ELSE mem IN err' = (IF got # V(f) THEN Say("macro read") ELSE err)
                 /\ f' = f + 1 /\ UNCHANGED <<q, wait>>)
         /\ UNCHANGED <<prog, b, hold, due, mem, buf, heldv, ev>>

Need(i) == prog[i] = "r" /\ ~Bd("front-store") /\ "mem" \notin hold /\ ~(Bd("no-land") /\ "held" \in hold) /\ ~(Bd("no-save") /\ "buf" \in hold)
Take == /\ q # <<>> /\ LET i == Head(q) IN
           /\ ~Need(i) /\ q' = Tail(q) /\ b' = i /\ UNCHANGED <<prog, f, wait>>
           /\ CASE prog[i] = "g" -> buf' = <<i>> /\ hold' = {"buf"} /\ due' = FALSE /\ UNCHANGED <<mem, heldv, ev, err>>
                [] prog[i] = "s" -> heldv' = <<i>> /\ hold' = {"held"} /\ due' = TRUE /\ UNCHANGED <<mem, buf, ev, err>>
                [] prog[i] \in {"w", "r"} -> (IF Bd("front-store") THEN UNCHANGED <<mem, hold, due, ev>> ELSE Store(i, New(i))) /\ UNCHANGED <<buf, heldv, err>>
                [] prog[i] = "d" -> /\ "buf" \in hold \/ "mem" \in hold
                                    /\ LET v == IF "buf" \in hold THEN buf ELSE mem IN buf' = v /\ err' = (IF v # V(i) THEN Say("draw") ELSE err)
                                    /\ hold' = hold \cup {"buf"} /\ UNCHANGED <<due, mem, heldv, ev>>
Save == "buf" \in hold /\ "mem" \notin hold /\ mem' = buf /\ hold' = hold \cup {"mem"} /\ UNCHANGED <<prog, f, q, wait, b, due, buf, heldv, ev, err>>
Land == heldv # <<>> /\ heldv' = <<>> /\ (IF due \/ Bd("late-land") THEN mem' = heldv /\ due' = FALSE /\ hold' = (IF "held" \in hold THEN {"mem"} ELSE hold) ELSE UNCHANGED <<mem, due, hold>>) /\ UNCHANGED <<prog, f, q, wait, b, buf, ev, err>>
Flush == f = N /\ wait # 0 /\ q' = Append(q, wait) /\ wait' = 0 /\ UNCHANGED <<prog, f, b, hold, due, mem, buf, heldv, ev, err>>
Work == Pass \/ MRead \/ Take \/ Save \/ Land \/ Flush
End == f = N /\ wait = 0 /\ q = <<>> /\ heldv = <<>>
Next == Work \/ (End /\ ~ENABLED Work /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Work)
In(h) == CASE h = "mem" -> mem [] h = "buf" -> buf [] h = "held" -> heldv
Good == err = "" /\ (b > 0 => \A h \in hold : In(h) = V(b))
Once == \A i \in 1..N : ev[i] = (IF prog[i] \in {"w", "r"} /\ (i <= b) THEN 1 ELSE 0)
Ends == <>(f = N /\ q = <<>> /\ wait = 0)
SeenBoth == ~(End /\ \E i \in 2..N : prog[i] = "r" /\ prog[i - 1] = "s" /\ mem = V(N) /\ err = "")
SeenOver == ~(f > b + 1 /\ \E i \in 2..f : prog[i] = "m" /\ prog[i - 1] = "w" /\ i - 1 > b)
=============================================================================
