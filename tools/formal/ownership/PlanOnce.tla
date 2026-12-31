\* SPDX-License-Identifier: GPL-3.0-or-later
\* Multiple bindings of one view must not cause the same byte to be planned twice.
---- MODULE PlanOnce ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS Cut, Start, MaxT, MaxE
VARIABLES hold, due, mem, truth, val, plan, src, nt, ne, pc, ref, err
vars == <<hold, due, mem, truth, val, plan, src, nt, ne, pc, ref, err>>
Views == {"v", "u"}
Init == hold = Start /\ due = ("s" \in Start) /\ mem = 1 /\ truth = 2 /\ val = [h \in {"x", "s", "v", "u"} |-> IF h \in Start THEN 2 ELSE 0] /\ plan = {} /\ src = [t \in Views |-> ""] /\ nt = 0 /\ ne = 0 /\ pc = "take" /\ ref = {} /\ err = ""
Worth(h) == IF h = "0" THEN 0 ELSE IF h = "s" THEN 2 ELSE 1
Best(H) == CHOOSE h \in H : \A k \in H : Worth(h) <= Worth(k)
Take(t) == pc = "take" /\ nt < MaxT /\ nt' = nt + 1 /\ (IF t \in hold THEN UNCHANGED <<hold, plan, src, err>> ELSE
  LET H == {h \in hold : <<h, t>> \notin ref}  b == Best(H)  f == IF b \in Views /\ src[b] # "" THEN src[b] ELSE b
      mine == {m \in plan : m[2] = t} IN
  /\ H # {} /\ hold' = hold \cup {t}
  /\ plan' = (CASE Cut = "later" -> (plan \ mine) \cup {<<f, t>>} [] Cut = "first" /\ mine # {} -> plan [] OTHER -> plan \cup {<<f, t>>})
  /\ src' = [src EXCEPT ![t] = f] /\ err' = (IF mine # {} /\ f # "0" THEN "other" ELSE err))
  /\ UNCHANGED <<due, mem, truth, val, ne, pc, ref>>
Other == pc = "take" /\ ne < MaxE /\ ne' = ne + 1 /\ UNCHANGED <<nt, pc>>
Store == Other /\ mem' = truth + 1 /\ truth' = truth + 1 /\ hold' = {"0"} /\ due' = FALSE /\ UNCHANGED <<val, plan, src, ref, err>>
Land == Other /\ due /\ due' = FALSE /\ mem' = val["s"] /\ hold' = (IF "s" \in hold THEN (hold \ {"s"}) \cup {"0"} ELSE hold) /\ UNCHANGED <<truth, val, plan, src, ref, err>>
Refuse == Other /\ \E m \in plan : m[1] # "0" /\ plan' = plan \ {m} /\ ref' = ref \cup {m} /\ src' = [src EXCEPT ![m[2]] = ""] /\ hold' = (IF hold \ {m[2]} # {} THEN hold \ {m[2]} ELSE hold) /\ UNCHANGED <<due, mem, truth, val, err>>
Batch == pc = "take" /\ pc' = "done" /\ val' \in {w \in [{"x", "s", "v", "u"} -> 0..6] : \A h \in {"x", "s", "v", "u"} :
     LET M == {m \in plan : m[2] = h} IN IF M = {} THEN w[h] = val[h] ELSE \E m \in M : w[h] = (IF m[1] = "0" THEN mem ELSE val[m[1]])} /\ UNCHANGED <<hold, due, mem, truth, plan, src, nt, ne, ref, err>>
Next == (\E t \in Views : Take(t)) \/ Store \/ Land \/ Refuse \/ Batch
Spec == Init /\ [][Next]_vars
Right == pc = "done" => \A t \in Views : t \in hold => val[t] = truth
Memory == err = ""
SeenTwice == ~(pc = "done" /\ ne > 0 /\ nt > 1 /\ "v" \in hold /\ mem = 3 /\ <<"0", "v">> \in plan /\ ref = {})
SeenChain == ~(plan = {<<"x", "v">>, <<"x", "u">>} /\ ne > 0)
=============================================================================
