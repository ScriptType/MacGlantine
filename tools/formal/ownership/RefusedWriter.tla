\* SPDX-License-Identifier: GPL-3.0-or-later
\* Recheck who still holds the bytes before settling a writer whose transfer was refused.
---- MODULE RefusedWriter ----

EXTENDS FiniteSets, Integers, TLC
CONSTANTS Ask, Start, MaxStep, Bad
VARIABLES hold, due, were, mem, pc, stored, n, back
vars == <<hold, due, were, mem, pc, stored, n, back>>
Bd(x) == x \in Bad
Init == hold = Start /\ due = ("s" \in Start) /\ were = Start /\ mem = 0 /\ pc = "work" /\ stored = FALSE /\ n = 0 /\ back = FALSE
Other == pc \in {"work", "accepted"} /\ n < MaxStep /\ n' = n + 1 /\ UNCHANGED <<were, pc>>
Land == Other /\ due /\ due' = FALSE /\ mem' = 1 /\ hold' = (IF "s" \in hold THEN (hold \ {"s"}) \cup {"0"} ELSE hold) /\ back' = (back \/ mem > 1) /\ UNCHANGED stored
Store == Other /\ hold' = {"0"} /\ due' = FALSE /\ mem' = 2 /\ stored' = TRUE /\ UNCHANGED back
Join == Other /\ \E x \in {"x", "y"} : x \notin hold /\ hold' = hold \cup {x} /\ UNCHANGED <<due, mem, stored, back>>
Forget == Bd("forget") /\ Other /\ \E x \in hold \ {"0", "s"} : hold # {x} /\ hold' = hold \ {x} /\ UNCHANGED <<due, mem, stored, back>>
Retake == Bd("retake") /\ Other /\ stored /\ \E x \in were \ {"s"} : hold' = hold \cup {x} /\ UNCHANGED <<due, mem, stored, back>>
Accept == pc = "work" /\ pc' = "accepted" /\ UNCHANGED <<hold, due, were, mem, stored, n, back>>
Yes == CASE Ask = "equal" -> hold = were [] Ask = "some" -> hold \cap were # {} [] Ask = "landed" -> hold \cap (were \cup (IF "s" \in were /\ ~due /\ ~stored THEN {"0"} ELSE {})) # {} [] OTHER -> TRUE
Settle == pc = "accepted" /\ pc' = "done" /\ hold' = (IF Yes THEN {"w"} ELSE hold) /\ UNCHANGED <<due, were, mem, stored, n, back>>
Next == Land \/ Store \/ Join \/ Forget \/ Retake \/ Accept \/ Settle
Spec == Init /\ [][Next]_vars
Kept == (pc = "done" /\ ~stored) => hold = {"w"}
Stays == (pc = "done" /\ stored) => "w" \notin hold
Old == ~back
SeenLanded == ~(pc = "done" /\ hold = {"w"} /\ mem = 1)
SeenJoined == ~(pc = "accepted" /\ "x" \in hold /\ ~stored)
=============================================================================
