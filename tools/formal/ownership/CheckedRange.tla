\* SPDX-License-Identifier: GPL-3.0-or-later
\* Reuse a checked range only if no intervening loss invalidated the holder check.
---- MODULE CheckedRange ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS Stores, MaxSt, MaxT, MaxOp, Opt, Bad
VARIABLES hold, gone, loss, lock, st, tk, rec, kept, nst, nt, nop
vars == <<hold, gone, loss, lock, st, tk, rec, kept, nst, nt, nop>>
P == {1, 2}
Bd(x) == x \in Bad
None == [p \in P |-> FALSE]
NoSt == [pc |-> "idle", p |-> 1, mine |-> FALSE]
NoRec == [pc |-> "idle", n |-> 0]
Init == hold = None /\ gone = [p \in P |-> TRUE] /\ loss = 0 /\ lock = "" /\ st = [s \in Stores |-> NoSt] /\ tk = [pc |-> "idle", mine |-> None] /\ rec = NoRec /\ kept = -1 /\ nst = 0 /\ nt = 0 /\ nop = 0
SGo(s, pc) == st' = [st EXCEPT ![s].pc = pc]
SBegin(s) == st[s].pc = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ \E p \in P : (\A o \in Stores : st[o].pc = "idle" \/ st[o].p # p) /\ st' = [st EXCEPT ![s] = [pc |-> IF Bd("number-first") THEN "early" ELSE "bits", p |-> p, mine |-> FALSE]] /\ UNCHANGED <<hold, gone, loss, lock, tk, rec, kept, nt, nop>>
SEarly(s) == st[s].pc = "early" /\ loss' = loss + 1 /\ SGo(s, "bits") /\ UNCHANGED <<hold, gone, lock, tk, rec, kept, nst, nt, nop>>
SBits(s) == st[s].pc = "bits" /\ hold' = [hold EXCEPT ![st[s].p] = FALSE] /\ st' = [st EXCEPT ![s].pc = IF Bd("number-first") THEN "over" ELSE "number", ![s].mine = TRUE] /\ UNCHANGED <<gone, loss, lock, tk, rec, kept, nst, nt, nop>>
SNumber(s) == st[s].pc = "number" /\ (IF Bd("no-number") THEN loss' = loss ELSE loss' = loss + 1) /\ SGo(s, "over") /\ UNCHANGED <<hold, gone, lock, tk, rec, kept, nst, nt, nop>>
SOver(s) == st[s].pc = "over" /\ gone' = [gone EXCEPT ![st[s].p] = @ \/ st[s].mine] /\ st' = [st EXCEPT ![s] = NoSt] /\ UNCHANGED <<hold, loss, lock, tk, rec, kept, nst, nt, nop>>
TBegin == tk.pc = "idle" /\ lock = "" /\ nt < MaxT /\ nt' = nt + 1 /\ lock' = "T" /\ \E ps \in (SUBSET P) \ {{}} : hold' = [p \in P |-> hold[p] /\ p \notin ps] /\ tk' = [pc |-> "number", mine |-> [p \in P |-> p \in ps]] /\ UNCHANGED <<gone, loss, st, rec, kept, nst, nop>>
TNumber == tk.pc = "number" /\ loss' = loss + 1 /\ tk' = [tk EXCEPT !.pc = "over"] /\ UNCHANGED <<hold, gone, lock, st, rec, kept, nst, nt, nop>>
TOver == tk.pc = "over" /\ lock' = "" /\ gone' = [p \in P |-> gone[p] \/ tk.mine[p]] /\ tk' = [pc |-> "idle", mine |-> None] /\ UNCHANGED <<hold, loss, st, rec, kept, nst, nt, nop>>

Take == rec.pc = "idle" /\ lock = "" /\ nop < MaxOp /\ nop' = nop + 1 /\ \E p \in P : hold' = [hold EXCEPT ![p] = TRUE] /\ gone' = [gone EXCEPT ![p] = FALSE] /\ st' = [s \in Stores |-> IF st[s].p = p THEN [st[s] EXCEPT !.mine = FALSE] ELSE st[s]]
  /\ UNCHANGED <<loss, lock, tk, rec, kept, nst, nt>>
KBegin == rec.pc = "idle" /\ nop < MaxOp /\ nop' = nop + 1 /\ rec' = [pc |-> "look", n |-> loss] /\ UNCHANGED <<hold, gone, loss, lock, st, tk, kept, nst, nt>>
KDone == kept' = (IF Bd("n-late") THEN -1 ELSE rec.n) /\ rec' = (IF Bd("n-late") THEN [rec EXCEPT !.pc = "late"] ELSE NoRec)
KLook == rec.pc = "look" /\ (lock = "" \/ Bd("no-lock")) /\ (IF "breath" \in Opt THEN IF hold[1] THEN rec' = [rec EXCEPT !.pc = "look2"] /\ kept' = kept ELSE rec' = NoRec /\ kept' = kept
                                                                       ELSE IF (Bd("part") /\ hold[1]) \/ (\A p \in P : hold[p]) THEN KDone ELSE rec' = NoRec /\ kept' = kept) /\ UNCHANGED <<hold, gone, loss, lock, st, tk, nst, nt, nop>>
KLook2 == rec.pc = "look2" /\ lock = "" /\ (IF hold[2] THEN KDone ELSE rec' = NoRec /\ kept' = kept) /\ UNCHANGED <<hold, gone, loss, lock, st, tk, nst, nt, nop>>
KLate == rec.pc = "late" /\ kept' = loss /\ rec' = NoRec /\ UNCHANGED <<hold, gone, loss, lock, st, tk, nst, nt, nop>>
Next == Take \/ KBegin \/ KLook \/ KLook2 \/ KLate \/ TBegin \/ TNumber \/ TOver \/ \E s \in Stores : SBegin(s) \/ SEarly(s) \/ SBits(s) \/ SNumber(s) \/ SOver(s)
Spec == Init /\ [][Next]_vars
Kept == kept = loss => \A p \in P : ~gone[p]
SeenKept == ~(kept = loss /\ loss > 0)
SeenRace == ~(kept = loss /\ \E p \in P : ~hold[p])
=============================================================================
