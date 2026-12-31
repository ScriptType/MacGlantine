\* SPDX-License-Identifier: GPL-3.0-or-later
\* Publish the build result and notify waiters before another thread can destroy the pipeline.
---- MODULE PipelineNotification ----

EXTENDS Naturals
CONSTANT Policy
VARIABLE n
Terminal == n.owner = "done" /\ n.worker = "done"
Boot == n.kind = "boot"
Init ==
  \E kind \in {"boot","pendingOK","pendingFail"}:
    n = [kind |-> kind, worker |-> "driver", owner |-> IF kind = "boot" THEN "wait" ELSE "probe",
         lock |-> "none", failed |-> FALSE, ready |-> FALSE, tick |-> FALSE,
         notified |-> FALSE, blocked |-> FALSE, spurious |-> FALSE,
         adopted |-> FALSE, freed |-> FALSE]
Driver == /\ n.worker = "driver"
          /\ n' = [n EXCEPT !.worker = "lock", !.failed = n.kind # "pendingOK"]
Take == /\ n.worker = "lock" /\ n.lock = "none"
        /\ n' = [n EXCEPT !.worker = "mark", !.lock = "worker"]
Mark == /\ n.worker = "mark"
        /\ n' = [n EXCEPT !.worker = "notify", !.ready = TRUE]
Notify == /\ n.worker = "notify"
          /\ n' = [n EXCEPT !.worker = "unlock", !.notified = TRUE]
Unlock == /\ n.worker = "unlock"
          /\ n' = [n EXCEPT !.worker = "done", !.lock = "none"]
Retire == /\ n.owner = "wait" /\ n.failed
          /\ n' = [n EXCEPT !.owner = "tick"]
PassTick == /\ n.owner = "tick"
            /\ n' = [n EXCEPT !.owner = "probe", !.tick = TRUE]
AcquireFlag == /\ n.owner = "probe" /\ (n.ready \/ Policy = "NoFlag")
               /\ n' = [n EXCEPT !.owner = "try"]
Refuse == /\ n.owner = "try" /\ n.lock = "worker" /\ ~n.blocked
          /\ n' = [n EXCEPT !.owner = "probe", !.blocked = TRUE]
Spurious == /\ n.owner = "try" /\ n.lock = "none" /\ ~n.spurious
            /\ n' = [n EXCEPT !.owner = "probe", !.spurious = TRUE]
Try == /\ n.owner = "try"
       /\ LET bypass == Policy = "FlagOnly" \/ (Policy = "NotifyOnly" /\ n.notified)
          IN /\ n.lock = "none" \/ bypass
             /\ n' = [n EXCEPT !.owner = IF bypass THEN "consume" ELSE "release",
                      !.lock = IF bypass THEN @ ELSE "owner"]
Release == /\ n.owner = "release"
           /\ n' = [n EXCEPT !.owner = "consume", !.lock = "none"]
Consume == /\ n.owner = "consume"
           /\ n' = [n EXCEPT !.owner = "done", !.freed = Boot, !.adopted = ~Boot /\ ~n.failed]
Work == Driver \/ Take \/ Mark \/ Notify \/ Unlock \/ Retire \/ PassTick \/ AcquireFlag \/ Refuse \/ Spurious \/ Try \/ Release \/ Consume
Next == Work \/ (Terminal /\ UNCHANGED n)
Spec == Init /\ [][Next]_n /\ WF_n(Work)
Progress == <>Terminal
Quiescent == n.worker = "done" /\ n.ready /\ n.notified /\ n.lock = "none"
Lifetime == n.freed => n.tick /\ Quiescent
Adoption == (~Boot /\ n.owner = "done") => Quiescent /\ n.adopted = (n.kind = "pendingOK")
ReachBlocked == ~(Terminal /\ n.blocked /\ n.freed /\ n.tick)
ReachEarly == ~(n.worker = "lock" /\ n.owner = "probe" /\ Boot /\ ~n.ready /\ n.tick)
ReachPending == ~(Terminal /\ n.adopted /\ n.spurious)
ReachFailed == ~(Terminal /\ n.kind = "pendingFail" /\ ~n.adopted)
=============================================================================
