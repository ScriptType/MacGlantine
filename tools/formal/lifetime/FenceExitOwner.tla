\* SPDX-License-Identifier: GPL-3.0-or-later
\* Cancellation must wake the fence worker and leave shutdown with a single owner.
---- MODULE FenceExitOwner ----

EXTENDS Naturals
CONSTANT Bug
VARIABLE q
Terminal == q.owner = "Gone" /\ q.worker = "Exited"
Init == \E early \in BOOLEAN, pending \in BOOLEAN:
  q = [early |-> early, pending |-> pending, owner |-> "Live", worker |-> "Cold",
       cached |-> FALSE, guard |-> FALSE, stopped |-> FALSE, cancelled |-> FALSE,
       notified |-> FALSE, holdWake |-> FALSE, invalid |-> FALSE, freed |-> FALSE]
Cache == /\ q.worker = "Cold" /\ q' = [q EXCEPT !.worker = "Ready", !.cached = Bug # "LateCache"]
Start == /\ q.worker = "Ready" /\ q' = [q EXCEPT !.worker = "Running"]
ClearImpl == /\ q.owner = "Live" /\ q.worker \notin {"Cold","Ready"}
             /\ q' = [q EXCEPT !.owner = "Joining"]
LockExit == /\ q.worker = "Running" /\ (q.early \/ q.owner = "Joining")
            /\ q' = [q EXCEPT !.worker = "Mark", !.guard = Bug # "NoGuard"]
Mark == /\ q.worker = "Mark"
        /\ q' = [q EXCEPT !.worker = "Cancel", !.stopped = Bug # "NoStop",
                 !.notified = Bug = "NotifyEarly"]
Cancel == /\ q.worker = "Cancel"
          /\ LET skip == Bug = "NullSkip" /\ q.owner # "Live"
                 invalid == q.owner = "Gone" \/ (Bug = "OldLookup" /\ q.owner # "Live")
              IN q' = [q EXCEPT !.worker = "Notify", !.cancelled = ~skip /\ ~invalid,
                       !.invalid = invalid, !.holdWake = ~skip /\ Bug # "MissHold",
                       !.freed = q.pending /\ Bug = "ReleasePending"]
Notify == /\ q.worker = "Notify" /\ q' = [q EXCEPT !.worker = "Exited", !.guard = FALSE,
                  !.notified = Bug # "MissForced"]
Join == /\ q.owner = "Joining" /\ (q.worker = "Exited" \/ Bug = "EarlyDestroy")
        /\ q' = [q EXCEPT !.owner = "Gone"]
Work == Cache \/ Start \/ ClearImpl \/ LockExit \/ Mark \/ Cancel \/ Notify \/ Join
Next == Work \/ (Terminal /\ UNCHANGED q)
Spec == Init /\ [][Next]_q /\ WF_q(Work)
Safe == /\ ~q.invalid /\ ~q.freed
        /\ (q.worker \notin {"Cold","Ready"} => q.cached)
        /\ (q.worker \in {"Mark","Cancel","Notify"} => q.guard)
        /\ (q.worker \in {"Cancel","Notify","Exited"} => q.stopped)
        /\ (q.worker \in {"Notify","Exited"} => q.cancelled /\ q.holdWake)
        /\ (q.notified = (q.worker = "Exited"))
        /\ (q.owner = "Gone" => q.worker = "Exited")
NoStall == Terminal \/ ENABLED Work
Progress == <>Terminal
ReachNull == ~(q.owner = "Joining" /\ q.worker = "Notify" /\ ~q.early /\ q.cancelled)
ReachEarly == ~(q.owner = "Live" /\ q.worker = "Exited")
ReachRetain == ~(Terminal /\ q.pending /\ ~q.freed /\ q.holdWake /\ q.notified)
ReachRace == ~(q.early /\ q.owner = "Joining" /\ q.worker = "Cancel")
=============================================================================
