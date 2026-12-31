\* SPDX-License-Identifier: GPL-3.0-or-later
\* An exclusive-range shortcut must expire on relevant ownership changes, including changes represented by store bits.
---- MODULE ExclusiveVersion ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS Rise, MaxOp, MaxSt, Bad
VARIABLES raw, ink, shr, due, sav, mem, truth, px, sv, num, st, rec, kept, nop, nst, err
vars == <<raw, ink, shr, due, sav, mem, truth, px, sv, num, st, rec, kept, nop, nst, err>>
Bd(x) == x \in Bad
Only == {"V"}
E(r, i, s) == IF i THEN {"0"} ELSE IF s THEN {"0", "V"} ELSE r
Eff == E(raw, ink, shr)
Up(was, now) == IF Rise = "was" THEN was = Only /\ now # Only ELSE now # Only /\ ("V" \in now \/ "V" \in was)
Init == raw = {"0"} /\ ink = FALSE /\ shr = FALSE /\ due = FALSE /\ sav = FALSE /\ mem = 1 /\ truth = 1 /\ px = [v \in {"V", "W"} |-> 0] /\ sv = 0 /\ num = 0 /\ st = "idle" /\ rec = [pc |-> "idle", n |-> 0, s |-> 0] /\ kept = -1 /\ nop = 0 /\ nst = 0 /\ err = ""

To(now) == raw' = now /\ ink' = FALSE /\ shr' = FALSE /\ num' = num + (IF ((raw # Eff /\ ~Bd("fold-silent") /\ Up(raw, Eff)) \/ (Eff # now /\ Up(Eff, now))) THEN 1 ELSE 0)
Op == rec.pc = "idle" /\ nop < MaxOp /\ nop' = nop + 1
Val(h) == IF h = "0" THEN mem ELSE IF h = "s" THEN sv ELSE px[h]
Src(H) == IF "0" \in H THEN "0" ELSE CHOOSE h \in H : TRUE
Flag(e) == err' = IF err = "" THEN e ELSE err
Fold == (ink \/ shr) /\ To(Eff) /\ UNCHANGED <<due, sav, mem, truth, px, sv, st, rec, kept, nop, nst, err>>
Take == Op /\ \E v \in {"V", "W"} : v \notin Eff /\ px' = [px EXCEPT ![v] = Val(Src(Eff))] /\ To(Eff \cup {v}) /\ UNCHANGED <<due, sav, mem, truth, sv, st, rec, kept, nst, err>>
Share == Op /\ ink /\ raw = Only /\ px' = [px EXCEPT !["V"] = mem] /\ ink' = FALSE /\ shr' = TRUE /\ num' = num + (IF Bd("share-silent") THEN 0 ELSE 1) /\ UNCHANGED <<raw, due, sav, mem, truth, sv, st, rec, kept, nst, err>>
Draw == Op /\ \E v \in {"V", "W"} : v \in Eff /\ truth' = truth + 1 /\ px' = [px EXCEPT ![v] = truth + 1] /\ To({v}) /\ UNCHANGED <<due, sav, mem, sv, st, rec, kept, nst, err>>
Save == Op /\ ~sav /\ "0" \notin Eff /\ sav' = TRUE /\ due' = TRUE /\ sv' = Val(Src(Eff)) /\ To(Eff \cup {"s"}) /\ UNCHANGED <<mem, truth, px, st, rec, kept, nst, err>>
Land == sav /\ sav' = FALSE /\ due' = FALSE /\ mem' = (IF due THEN sv ELSE mem) /\ To((Eff \ {"s"}) \cup (IF due /\ "s" \in Eff THEN {"0"} ELSE {})) /\ Flag(IF due /\ sv < mem THEN "back" ELSE "") /\ UNCHANGED <<truth, px, sv, st, rec, kept, nop, nst>>
Store == st = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ truth' = truth + 1 /\ mem' = truth + 1 /\ due' = FALSE
  /\ (IF raw = Only THEN ink' = TRUE /\ st' = "number" /\ UNCHANGED <<raw, shr, num>> ELSE To({"0"}) /\ st' = "idle") /\ UNCHANGED <<sav, px, sv, rec, kept, nop, err>>
Number == st = "number" /\ st' = "idle" /\ num' = num + (IF Bd("store-silent") THEN 0 ELSE 1) /\ UNCHANGED <<raw, ink, shr, due, sav, mem, truth, px, sv, rec, kept, nop, nst, err>>
Ask == Op /\ rec' = [rec EXCEPT !.pc = "look", !.n = num] /\ UNCHANGED <<raw, ink, shr, due, sav, mem, truth, px, sv, num, st, kept, nst, err>>
Look == rec.pc = "look" /\ rec' = [rec EXCEPT !.pc = "idle"] /\ kept' = (IF Eff = Only THEN rec.n ELSE -1) /\ UNCHANGED <<raw, ink, shr, due, sav, mem, truth, px, sv, num, st, nop, nst, err>>
Quiet == Op /\ kept = num /\ rec' = [rec EXCEPT !.pc = "quiet"] /\ Flag(IF st = "idle" /\ "V" \notin Eff THEN "old" ELSE "") /\ UNCHANGED <<raw, ink, shr, due, sav, mem, truth, px, sv, num, st, kept, nst>>
QuietOver == rec.pc = "quiet" /\ rec' = [rec EXCEPT !.pc = "idle"] /\ (IF "V" \in Eff THEN truth' = truth + 1 /\ px' = [px EXCEPT !["V"] = truth + 1] ELSE UNCHANGED <<truth, px>>) /\ UNCHANGED <<raw, ink, shr, due, sav, mem, sv, num, st, kept, nop, nst, err>>
Short == Op /\ ("V" \in Eff \/ Bd("no-look")) /\ rec' = [rec EXCEPT !.pc = "short", !.s = nst] /\ UNCHANGED <<raw, ink, shr, due, sav, mem, truth, px, sv, num, st, kept, nst, err>>
Forget == Bd("forget") /\ rec.pc = "short" /\ "V" \in Eff /\ Eff # Only /\ To(Eff \ {"V"}) /\ UNCHANGED <<due, sav, mem, truth, px, sv, st, rec, kept, nop, nst, err>>
ShortOver == rec.pc = "short" /\ rec' = [rec EXCEPT !.pc = "idle"] /\ (IF "V" \in Eff \/ (Bd("no-look") /\ nst = rec.s)
     THEN truth' = truth + 1 /\ px' = [px EXCEPT !["V"] = IF "V" \in Eff THEN truth + 1 ELSE 0] /\ (IF Bd("short-quiet") THEN UNCHANGED <<raw, ink, shr, num>> ELSE To(Only)) /\ err' = err
     ELSE Flag(IF nst = rec.s THEN "lost" ELSE "") /\ UNCHANGED <<raw, ink, shr, num, truth, px>>) /\ UNCHANGED <<due, sav, mem, sv, st, kept, nop, nst>>
Next == Fold \/ Take \/ Share \/ Draw \/ Save \/ Land \/ Store \/ Number \/ Ask \/ Look \/ Quiet \/ QuietOver \/ Short \/ Forget \/ ShortOver
Spec == Init /\ [][Next]_vars
Right == err = ""
Good == \A h \in Eff : Val(h) = truth
SeenQuiet == ~(rec.pc = "quiet" /\ num > 0 /\ nst > 0)
SeenShort == ~(rec.pc = "short" /\ Eff = {"V", "0"} /\ due = FALSE /\ nst = 0 /\ mem > 1)
SeenStruck == ~(rec.pc = "short" /\ "V" \notin Eff)
SeenLess == ~(kept = num /\ kept > -1 /\ rec.pc = "idle" /\ nop > 4 /\ nst = 1 /\ mem = 2)
===============================================================================
