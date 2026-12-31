\* SPDX-License-Identifier: GPL-3.0-or-later
\* Reuse a deferred layer-load decision only while the underlying mapping and ownership evidence remain valid.
---- MODULE DeferredLayer ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxStep, Bad
VARIABLES hold, gain, loss, place, bit, pc, num, own, lacks, kept, n
vars == <<hold, gain, loss, place, bit, pc, num, own, lacks, kept, n>>
Bd(b) == b \in Bad
I == {1, 2}
None == [on |-> FALSE, g |-> 0, l |-> 0, p |-> 0]
Init == hold \in [I -> {{"m"}, {"v"}, {"x"}, {"m", "v"}}] /\ gain = 0 /\ loss = 0 /\ place = 0 /\ bit = 0 /\ pc = "idle" /\ num = None /\ own = FALSE /\ lacks = FALSE /\ kept = None /\ n = 0
Gain(a, b) == "m" \in b /\ ("m" \notin a \/ a \ b # {})
Loss(a, b) == "v" \in a /\ ("v" \notin b \/ (a = {"v"} /\ b # {"v"}))
Set(i, h, silent) == /\ n < MaxStep /\ n' = n + 1 /\ h # hold[i] /\ hold' = [hold EXCEPT ![i] = h] /\ loss' = loss + (IF Loss(hold[i], h) THEN 1 ELSE 0)
                     /\ gain' = gain + (IF Gain(hold[i], h) /\ ~silent THEN 1 ELSE 0) /\ UNCHANGED <<place, pc, num, own, lacks, kept>>
Store(i) == bit = 0 /\ Set(i, {"m"}, TRUE) /\ bit' = i
Raise == bit # 0 /\ bit' = 0 /\ gain' = gain + 1 /\ UNCHANGED <<hold, loss, place, pc, num, own, lacks, kept, n>>
Calm(i, h) == Set(i, h, FALSE) /\ UNCHANGED bit
DrawX(i) == Calm(i, {"x"})
DrawV(i) == pc = "idle" /\ Calm(i, {"v"})
SaveV(i) == "v" \in hold[i] /\ Calm(i, hold[i] \cup {"m"})
LeaveX(i) == "x" \in hold[i] /\ Calm(i, IF hold[i] = {"x"} THEN {"m"} ELSE hold[i] \ {"x"})
PutOff(i) == pc = "idle" /\ {"v", "m"} \subseteq hold[i] /\ Calm(i, hold[i] \ {"v"})
FetchV(i) == pc = "idle" /\ Calm(i, hold[i] \cup {"v"})
Move == pc = "idle" /\ n < MaxStep /\ n' = n + 1 /\ place' = place + 1 /\ (\E h \in [I -> {{"m"}, {"x"}}] : hold' = h) /\ bit = 0 /\ UNCHANGED <<gain, loss, bit, pc, num, own, lacks, kept>>
Now == [on |-> TRUE, g |-> gain, l |-> loss, p |-> place]
Num == pc = "idle" /\ pc' = "one" /\ num' = Now /\ own' = FALSE /\ lacks' = FALSE /\ UNCHANGED <<hold, gain, loss, place, bit, kept, n>>
Look(i, a, b) == pc = a /\ pc' = b /\ own' = (own \/ (hold[i] \cap {"v", "m"} = {"v"})) /\ lacks' = (lacks \/ (hold[i] \cap {"v", "m"} = {"m"})) /\ UNCHANGED <<hold, gain, loss, place, bit, num, kept, n>>
Keep == pc = "keep" /\ pc' = "idle" /\ kept' = (IF lacks /\ (own \/ Bd("any")) THEN IF Bd("num-late") THEN Now ELSE num ELSE None) /\ UNCHANGED <<hold, gain, loss, place, bit, num, own, lacks, n>>
Next == Raise \/ Move \/ Num \/ Look(1, "one", "two") \/ Look(2, "two", "keep") \/ Keep \/ (\E i \in I : Store(i) \/ DrawX(i) \/ DrawV(i) \/ SaveV(i) \/ LeaveX(i) \/ PutOff(i) \/ FetchV(i))
Spec == Init /\ [][Next]_vars
Stands == kept.on /\ (kept.g = gain \/ Bd("no-gain")) /\ (kept.l = loss \/ Bd("no-loss")) /\ (kept.p = place \/ Bd("no-place"))
Due == (\E i \in I : hold[i] \cap {"v", "m"} = {"m"}) /\ ~(\E i \in I : hold[i] \cap {"v", "m"} = {"v"})
Good == bit = 0 /\ Stands => ~Due
SeenStands == ~(Stands /\ pc = "idle" /\ n = MaxStep)
===============================================================================
