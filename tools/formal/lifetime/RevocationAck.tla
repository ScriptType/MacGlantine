\* SPDX-License-Identifier: GPL-3.0-or-later
\* In the generation fallback, the virtual CPU and revoker must not both miss the other's update.
---- MODULE RevocationAck ----

EXTENDS Naturals
CONSTANT RCpc
VARIABLES slot, generation, read, ack
vars == <<slot, generation, read, ack>>
Init == slot = "idle" /\ generation = 0 /\ read = 2 /\ ack = "none"
Announce == /\ slot = "idle" /\ slot' = "pending"
            /\ UNCHANGED <<generation, read, ack>>
Drain == /\ slot = "pending" /\ slot' = "visible"
         /\ UNCHANGED <<generation, read, ack>>
Sample == /\ read = 2 /\ (slot = "visible" \/ (RCpc /\ slot = "pending"))
          /\ read' = generation /\ UNCHANGED <<slot, generation, ack>>
Bump == /\ generation = 0 /\ generation' = 1 /\ UNCHANGED <<slot, read, ack>>
Probe == /\ generation = 1 /\ ack = "none"
         /\ ack' = IF slot = "visible" THEN "recheck" ELSE "outside"
         /\ UNCHANGED <<slot, generation, read>>
Next == Announce \/ Drain \/ Sample \/ Bump \/ Probe
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
NoDoubleMiss == ~(read = 0 /\ ack = "outside")
Progress == <>(slot = "visible" /\ read # 2 /\ ack # "none")
=============================================================================
