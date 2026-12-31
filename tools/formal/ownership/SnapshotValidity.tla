\* SPDX-License-Identifier: GPL-3.0-or-later
\* Reuse captured bytes only when ownership, outstanding window writes and change evidence still permit it.
---- MODULE SnapshotValidity ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxOp, Bad
VARIABLES hold, sum, mem, v, own, pw, new, n, pc, ks, lack, snap, ok, used, land
vars == <<hold, sum, mem, v, own, pw, new, n, pc, ks, lack, snap, ok, used, land>>
Bd(x) == x \in Bad
Init == hold = {"0"} /\ sum = 0 /\ mem = 1 /\ v = 0 /\ own = "" /\ pw = 0 /\ new = 1 /\ n = 0 /\ pc = "idle" /\ ks = 0 /\ lack = FALSE /\ snap = 0 /\ ok = FALSE /\ used = FALSE /\ land = 0
Op == n < MaxOp /\ n' = n + 1
Rise(h2) == sum + (IF "0" \in h2 /\ (("0" \notin hold /\ ~Bd("no-anew")) \/ ((hold \ h2) # {} /\ "0" \in hold /\ ~Bd("no-leaver"))) THEN 1 ELSE 0)
To(h2) == hold' = h2 /\ sum' = Rise(h2)
Rec == <<pc, ks, lack, snap, ok, used>>

Store == Op /\ own = "" /\ pw = 0 /\ new' = new + 1 /\ mem' = new + 1 /\ own' = "bytes" /\ UNCHANGED <<hold, sum, v, pw, land, Rec>>
Told == own = "bytes" /\ own' = "" /\ land' = 0 /\ To({"0"}) /\ UNCHANGED <<mem, v, pw, new, n, Rec>>
TakeV == Op /\ own = "" /\ "V" \notin hold /\ hold # {"q"} /\ To(hold \cup {"V"}) /\ v' = (IF "0" \in hold THEN (IF pw # 0 THEN pw ELSE mem) ELSE new) /\ UNCHANGED <<mem, own, pw, new, land, Rec>>
Chip(x) == Op /\ own = "" /\ new' = new + 1 /\ To({x}) /\ v' = (IF x = "V" THEN new + 1 ELSE v) /\ land' = (IF x = "V" THEN 0 - 1 ELSE 0 - 2) /\ UNCHANGED <<mem, own, pw, Rec>>
Lands == land < 0 /\ own = "" /\ pw = 0 /\ "0" \notin hold /\ hold # {"q"} /\ To(hold \cup {"0"}) /\ mem' = new /\ land' = 0 /\ UNCHANGED <<v, own, pw, new, n, Rec>>
Window == Op /\ own = "" /\ pw = 0 /\ "0" \in hold /\ new' = new + 1 /\ pw' = new + 1 /\ To({"0"}) /\ UNCHANGED <<mem, v, own, land, Rec>>
Exec == pw # 0 /\ mem' = pw /\ pw' = 0 /\ UNCHANGED <<hold, sum, v, own, new, n, land, Rec>>
Report == Op /\ own = "" /\ pw = 0 /\ new' = new + 2 /\ To({"q"}) /\ land' = new + 2 /\ UNCHANGED <<mem, v, own, pw, Rec>>
Early == hold = {"q"} /\ land > 0 /\ mem # land - 1 /\ own = "" /\ mem' = land - 1 /\ UNCHANGED <<hold, sum, v, own, pw, new, n, land, Rec>>
Value == hold = {"q"} /\ land > 0 /\ own = "" /\ mem' = land /\ land' = 0 /\ To({"0"}) /\ UNCHANGED <<v, own, pw, new, n, Rec>>
Leave == "V" \in hold /\ "0" \in hold /\ Op /\ To(hold \ {"V"}) /\ UNCHANGED <<mem, v, own, pw, new, land, Rec>>
World == <<hold, sum, mem, v, own, pw, new, n, land>>

Sum == pc = "idle" /\ pc' = "walk" /\ ks' = sum /\ ok' = FALSE /\ UNCHANGED <<World, lack, snap, used>>
Walk == pc = "walk" /\ lack' = ("V" \notin hold) /\ ks' = (IF Bd("late-sum") THEN 0 - 1 ELSE ks) /\ pc' = "pend" /\ UNCHANGED <<World, snap, ok, used>>
Pend == pc = "pend" /\ ks' = (IF Bd("late-sum") THEN sum ELSE ks) /\ pc' = (IF pw = 0 \/ Bd("cap-pend") THEN "read" ELSE "idle") /\ UNCHANGED <<World, lack, snap, ok, used>>
Read == pc = "read" /\ (IF "0" \in hold THEN snap' = mem /\ ok' = TRUE ELSE snap' = snap /\ ok' = FALSE) /\ pc' = "idle" /\ UNCHANGED <<World, ks, lack, used>>
Use == /\ pc = "idle" /\ ok /\ (("0" \in hold) \/ Bd("no-mem")) /\ (pw = 0 \/ Bd("use-pend")) /\ sum = ks /\ ((lack /\ ~Bd("no-lacked")) => snap = mem) /\ pc' = "use" /\ UNCHANGED <<World, ks, lack, snap, ok, used>>
End == pc = "use" /\ pc' = "idle" /\ used' = TRUE /\ UNCHANGED <<World, ks, lack, snap, ok>>
Free == pc # "use"
Next == Sum \/ Walk \/ Pend \/ Read \/ Use \/ End \/ (Free /\ (Store \/ Told \/ TakeV \/ Chip("V") \/ Chip("U") \/ Lands \/ Window \/ Exec \/ Report \/ Early \/ Value \/ Leave))
Spec == Init /\ [][Next]_vars
Good == pc = "use" => (snap = mem \/ own = "bytes")
SeenKept == ~(pc = "use" /\ ~lack /\ n >= 2)
SeenLacked == ~(pc = "use" /\ lack)
SeenLater == ~(pc = "use" /\ ~lack /\ hold = {"0", "V"} /\ mem > 1 /\ used)
===============================================================================
