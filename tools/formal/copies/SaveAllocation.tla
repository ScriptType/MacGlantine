\* SPDX-License-Identifier: GPL-3.0-or-later
\* Failure to allocate space after naming a save must not discard the only copy or leak its page obligation.
---- MODULE SaveAllocation ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxDraw, MaxSt, MaxTry, Forced, Bad
VARIABLES n, mem, px, hold, due, sb, ob, truth, pc, cnt, debt, live, listed, nd, ns, nt, lost, op, err
vars == <<n, mem, px, hold, due, sb, ob, truth, pc, cnt, debt, live, listed, nd, ns, nt, lost, op, err>>
Bd(x) == x \in Bad
Init == n = 2 /\ mem = 1 /\ px = 2 /\ hold = {"V"} /\ due \in {{}, {"o"}} /\ ob = 1 /\ sb = 0 /\ truth = 2 /\ pc = "idle" /\ cnt = TRUE /\ debt = FALSE /\ live = TRUE /\ listed = FALSE /\ nd = 0 /\ ns = 0 /\ nt = 0 /\ lost = FALSE /\ op = (due # {}) /\ err = ""
Say(e) == IF err = "" THEN e ELSE err
Closed == cnt \/ debt \/ "o" \in due
Val(h) == CASE h = "0" -> mem [] h = "V" -> px [] h = "s" -> sb [] OTHER -> ob

Draw == pc = "idle" /\ live /\ nd < MaxDraw /\ "V" \in hold /\ nd' = nd + 1 /\ n' = n + 1 /\ px' = n + 1 /\ truth' = n + 1 /\ hold' = {"V"} /\ UNCHANGED <<mem, due, sb, ob, pc, cnt, debt, live, listed, ns, nt, lost, err>> /\ op' = op
Take == pc = "idle" /\ live /\ "V" \notin hold /\ (IF \E h \in hold : Val(h) # 0 THEN (\E h \in hold : Val(h) # 0 /\ px' = Val(h)) /\ hold' = hold \cup {"V"} /\ err' = err ELSE UNCHANGED <<px, hold>> /\ err' = Say("nobody")) /\ UNCHANGED <<n, mem, due, sb, ob, truth, pc, cnt, debt, live, listed, nd, ns, nt, lost>> /\ op' = op
Look == pc = "idle" /\ live /\ nt < MaxTry /\ hold = {"V"} /\ ~listed /\ nt' = nt + 1 /\ pc' = "owe" /\ UNCHANGED <<n, mem, px, hold, due, sb, ob, truth, cnt, debt, live, listed, nd, ns, lost, err>> /\ op' = op
Owe == pc = "owe" /\ debt' = TRUE /\ pc' = "name" /\ (IF Bd("debt-first") THEN cnt' = FALSE ELSE cnt' = cnt) /\ UNCHANGED <<n, mem, px, hold, due, sb, ob, truth, live, listed, nd, ns, nt, lost, err>> /\ op' = op
Name == pc = "name" /\ (IF hold = {"V"} THEN hold' = {"V", "s"} /\ due' = due \cup {"s"} /\ sb' = 0 /\ pc' = "ask" ELSE pc' = "debt" /\ UNCHANGED <<hold, due, sb>>) /\ UNCHANGED <<n, mem, px, ob, truth, cnt, debt, live, listed, nd, ns, nt, lost, err>> /\ op' = op
Room == pc = "ask" /\ sb' = px /\ listed' = TRUE /\ pc' = "ask-kept" /\ UNCHANGED <<n, mem, px, hold, due, ob, truth, cnt, debt, live, nd, ns, nt, lost, err>> /\ op' = op
NoRoom == pc = "ask" /\ pc' = (IF Bd("throw") \/ Bd("debt-first") THEN "debt" ELSE "end") /\ UNCHANGED <<n, mem, px, hold, due, sb, ob, truth, cnt, debt, live, listed, nd, ns, nt, lost, err>> /\ op' = op
Out(h) == IF h = {} THEN {"0"} ELSE h
End == pc \in {"end", "end-late"} /\ hold' = (IF Bd("ends-landed") /\ "s" \in hold THEN (hold \ {"s"}) \cup {"0"} ELSE Out(hold \ {"s"})) /\ due' = (IF Bd("drop-all") THEN {} ELSE due \ {"s"}) /\ pc' = (IF pc = "end" THEN "debt" ELSE "ask-kept") /\ UNCHANGED <<n, mem, px, sb, ob, truth, cnt, debt, live, listed, nd, ns, nt, lost, err>> /\ op' = op
DebtEnd == pc = "debt" /\ debt' = FALSE /\ pc' = (IF Bd("debt-first") THEN "end-late" ELSE "ask-kept") /\ UNCHANGED <<n, mem, px, hold, due, sb, ob, truth, cnt, live, listed, nd, ns, nt, lost, err>> /\ op' = op

Leave == Out(hold \ {"V"})
Kept == pc = "ask-kept" /\ pc' = "idle" /\ (IF hold = {"V"} /\ ~Forced /\ ~Bd("deleted") THEN cnt' = TRUE /\ UNCHANGED <<live, hold, lost, err>>
          ELSE live' = FALSE /\ cnt' = FALSE /\ hold' = Leave /\ lost' = (lost \/ hold = {"V"}) /\ err' = (IF hold = {"V"} /\ ~Forced THEN Say("lost") ELSE err)) /\ UNCHANGED <<n, mem, px, due, sb, ob, truth, debt, listed, nd, ns, nt>> /\ op' = op
Want == pc = "idle" /\ ~live /\ (\A h \in hold : Val(h) = 0) /\ err' = Say("nobody") /\ UNCHANGED <<n, mem, px, hold, due, sb, ob, truth, pc, cnt, debt, live, listed, nd, ns, nt, lost>> /\ op' = op

Store == ns < MaxSt /\ ns' = ns + 1 /\ n' = n + 1 /\ mem' = n + 1 /\ truth' = n + 1 /\ (IF Closed THEN hold' = {"0"} /\ due' = {} /\ err' = err ELSE UNCHANGED <<hold, due>> /\ err' = (IF hold # {"0"} THEN Say("unheard") ELSE err)) /\ UNCHANGED <<px, sb, ob, pc, cnt, debt, live, listed, nd, nt, lost>> /\ op' = (op /\ ~Closed)
LandO == "o" \in due /\ due' = due \ {"o"} /\ mem' = ob /\ err' = (IF ob < mem THEN Say("back") ELSE err) /\ UNCHANGED <<n, px, hold, sb, ob, truth, pc, cnt, debt, live, listed, nd, ns, nt, lost>> /\ op' = FALSE
LandS == listed /\ pc = "idle" /\ listed' = FALSE /\ debt' = FALSE /\ (IF "s" \in due THEN mem' = sb /\ due' = {} /\ hold' = (IF "s" \in hold THEN (hold \ {"s"}) \cup {"0"} ELSE hold) /\ err' = (IF sb < mem THEN Say("back") ELSE err) ELSE UNCHANGED <<mem, due, hold, err>>) /\ UNCHANGED <<n, px, sb, ob, truth, pc, cnt, live, nd, ns, nt, lost>> /\ op' = (op /\ "o" \in due')
Next == Draw \/ Take \/ Look \/ Owe \/ Name \/ Room \/ NoRoom \/ End \/ DebtEnd \/ Kept \/ Want \/ Store \/ LandO \/ LandS
Spec == Init /\ [][Next]_vars

Asking == pc \in {"ask", "end", "debt", "end-late"}
Right == err = "" /\ (op => "o" \in due) /\ hold # {} /\ \A h \in hold : (h = "s" /\ Asking /\ "V" \in hold) \/ (lost /\ h = "0") \/ Val(h) = truth
Ends == pc = "idle" /\ ~listed => "s" \notin (hold \cup due) /\ ~debt
SeenStore == ~(pc = "end" /\ hold = {"0"})
SeenOlder == ~(pc = "idle" /\ nt > 0 /\ ~listed /\ live /\ hold = {"V"} /\ mem = ob /\ due = {} /\ ns = 0 /\ nd > 0)
SeenAgain == ~(nt = 2 /\ listed)
=============================================================================
