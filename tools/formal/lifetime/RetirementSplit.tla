\* SPDX-License-Identifier: GPL-3.0-or-later
\* A refused GPU wait is not completion.
---- MODULE RetirementSplit ----

EXTENDS Naturals
CONSTANT Bug
VARIABLES kind, closed, real, credit, cancel, epoch, waiter, seen, poll, granted
v == <<kind,closed,real,credit,cancel,epoch,waiter,seen,poll,granted>>
Init == /\ kind \in {"finishes", "hung", "unsubmitted"}
        /\ closed=FALSE /\ real=FALSE /\ credit=FALSE /\ cancel=FALSE /\ epoch=0
        /\ waiter="arm" /\ seen=0 /\ poll="new" /\ granted=FALSE
Close == /\ ~closed /\ closed'=TRUE
         /\ UNCHANGED <<kind,real,credit,cancel,epoch,waiter,seen,poll,granted>>
Signal == /\ kind="finishes" /\ ~real
          /\ real'=TRUE /\ credit'=TRUE /\ epoch'=epoch+1
          /\ UNCHANGED <<kind,closed,cancel,waiter,seen,poll,granted>>
Cancel == /\ closed /\ ~cancel /\ cancel'=TRUE
          /\ credit'=(credit \/ Bug="Max")
          /\ epoch'=(IF Bug="LostWake" THEN epoch ELSE epoch+1)
          /\ UNCHANGED <<kind,closed,real,waiter,seen,poll,granted>>
Poll == /\ poll="new"
        /\ poll'=(IF credit \/ (cancel /\ Bug="Snapshot") THEN "free" ELSE "held")
        /\ UNCHANGED <<kind,closed,real,credit,cancel,epoch,waiter,seen,granted>>
Arm == /\ waiter="arm" /\ waiter'="look" /\ seen'=epoch
       /\ UNCHANGED <<kind,closed,real,credit,cancel,epoch,poll,granted>>
Look == /\ waiter="look"
        /\ waiter'=(IF credit THEN "done" ELSE IF cancel THEN "aborted" ELSE "park")
        /\ UNCHANGED <<kind,closed,real,credit,cancel,epoch,seen,poll,granted>>
Wake == /\ waiter="park" /\ seen#epoch /\ waiter'="arm"
        /\ UNCHANGED <<kind,closed,real,credit,cancel,epoch,seen,poll,granted>>
Continue == /\ waiter \in {"done","aborted"} /\ waiter'="left"
            /\ granted'=(waiter="done" \/ Bug="VoidWait")
            /\ UNCHANGED <<kind,closed,real,credit,cancel,epoch,seen,poll>>
Next == Close \/ Signal \/ Cancel \/ Poll \/ Arm \/ Look \/ Wake \/ Continue
Spec == Init /\ [][Next]_v /\ WF_v(Next)
CreditHonest == credit=real
SnapshotHonest == poll="free" => real
NoCancelledUse == granted => real
NoLostWake == (waiter="park" /\ (credit \/ cancel)) => seen#epoch
Progress == <>(cancel /\ waiter="left" /\ poll#"new" /\ (kind="finishes" => real))
=============================================================================
