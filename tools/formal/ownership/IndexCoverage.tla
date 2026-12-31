\* SPDX-License-Identifier: GPL-3.0-or-later
\* Index data used to prove an overwrite must agree with the data the GPU later reads.
---- MODULE IndexCoverage ----

EXTENDS Integers, TLC
CONSTANTS MaxOp, MaxSt, Opt, Bad
VARIABLES idx, lease, ack, w, mem, px, truth, hold, d, nv, nop, nst, err
vars == <<idx, lease, ack, w, mem, px, truth, hold, d, nv, nop, nst, err>>
No == [pc |-> "idle", sure |-> FALSE, old |-> 0]
Init == idx \in {0, 1} /\ lease = FALSE /\ ack = FALSE /\ w = -1 /\ mem = 1 /\ px = 0 /\ truth = 1 /\ hold = {0} /\ d = No /\ nv = 2 /\ nop = 0 /\ nst = 0 /\ err = ""
Pending == d.pc \notin {"idle", "first"}
Store == nst < MaxSt /\ nst' = nst + 1 /\ ~(lease /\ ack /\ (Pending \/ w # -1)) /\ w = -1 /\ \E x \in {0, 1} : idx' = x /\ lease' = (IF lease /\ ack THEN FALSE ELSE lease) /\ UNCHANGED <<ack, w, mem, px, truth, hold, d, nv, nop, err>>

StoreT == nst < MaxSt /\ d.pc = "idle" /\ nst' = nst + 1 /\ mem' = nv /\ truth' = nv /\ nv' = nv + 1 /\ hold' = {0} /\ UNCHANGED <<idx, lease, ack, w, px, d, nop, err>>
Window == d.pc = "idle" /\ w = -1 /\ nop < MaxOp /\ nop' = nop + 1 /\ \E x \in {0, 1} : w' = x /\ UNCHANGED <<idx, lease, ack, mem, px, truth, hold, d, nv, nst, err>>
ChipW == w # -1 /\ idx' = w /\ w' = -1 /\ UNCHANGED <<lease, ack, mem, px, truth, hold, d, nv, nop, nst, err>>
Begin == d.pc = "idle" /\ nop < MaxOp /\ nop' = nop + 1 /\ d' = [No EXCEPT !.pc = IF "look-first" \in Bad THEN "first" ELSE "bind"] /\ UNCHANGED <<idx, lease, ack, w, mem, px, truth, hold, nv, nst, err>>
First == d.pc = "first" /\ w = -1 /\ d' = [d EXCEPT !.pc = "bind", !.sure = idx = 1] /\ UNCHANGED <<idx, lease, ack, w, mem, px, truth, hold, nv, nop, nst, err>>
Bind == d.pc = "bind" /\ lease' = TRUE /\ ack' = (IF lease THEN ack ELSE FALSE) /\ d' = [d EXCEPT !.pc = IF "look-first" \in Bad THEN "take" ELSE "look"] /\ UNCHANGED <<idx, w, mem, px, truth, hold, nv, nop, nst, err>>
Look == d.pc = "look" /\ (w = -1 \/ "pending" \in Bad) /\ ack' = (ack \/ "ack-first" \in Opt) /\ d' = [d EXCEPT !.pc = "take", !.sure = idx = 1 /\ (ack' \/ "early" \in Bad)] /\ UNCHANGED <<idx, lease, w, mem, px, truth, hold, nv, nop, nst, err>>
Accept == d.pc = "take" /\ (IF ~d.sure /\ 1 \notin hold THEN px' = mem ELSE px' = px) /\ hold' = {1} /\ d' = [d EXCEPT !.pc = "sent", !.old = truth] /\ UNCHANGED <<idx, lease, ack, w, mem, truth, nv, nop, nst, err>>
Ack == d.pc = "sent" /\ ack' = TRUE /\ d' = [d EXCEPT !.pc = "run"] /\ UNCHANGED <<idx, lease, w, mem, px, truth, hold, nv, nop, nst, err>>
Run == d.pc = "run" /\ w = -1 /\ d' = No /\ (IF idx = 1 THEN px' = nv /\ truth' = nv /\ nv' = nv + 1 /\ err' = err ELSE UNCHANGED <<px, truth, nv>> /\ err' = (IF err = "" /\ px # d.old THEN "old" ELSE err)) /\ UNCHANGED <<idx, lease, ack, w, mem, hold, nop, nst>>
Next == Store \/ StoreT \/ Window \/ ChipW \/ Begin \/ First \/ Bind \/ Look \/ Accept \/ Ack \/ Run
Spec == Init /\ [][Next]_vars
Right == err = ""
SeenSure == ~(d.pc = "sent" /\ d.sure /\ ~(1 \in hold /\ px = d.old))
SeenLate == ~(d.pc = "take" /\ ~ack /\ idx = 1)
=============================================================================
