\* SPDX-License-Identifier: GPL-3.0-or-later
\* Resolve root slots from current bindings, distinguishing direct values, indirect entries and absent slots.
---- MODULE RootSlots ----

EXTENDS Naturals
CONSTANT Policy
VARIABLE b
Terminal == b.pc = "done" /\ ~b.pending
Direct == b.kind = "Direct"
Entry == b.kind = "Indirect"
Guest == b.kind \in {"Guest","Indirect"}
Expected == CASE Entry -> b.live + 8 [] b.kind = "Guest" -> 72 [] OTHER -> 0
Init ==
  \E k \in {"Direct","Indirect","Guest","NullHolder","Invalid"},
     h \in BOOLEAN, w \in BOOLEAN, t \in BOOLEAN:
    b = [pc |-> "detach", kind |-> k, live |-> IF k = "NullHolder" THEN 0 ELSE 128,
         snap |-> 0, compiled |-> 0, changed |-> FALSE, host |-> h, write |-> w,
         pending |-> k \in {"Guest","Indirect"}, tls |-> t, slot |-> 0, pointer |-> 0,
         accesses |-> {}, waits |-> {}, defers |-> {}, remakes |-> {}, tracked |-> FALSE,
         outcome |-> "none"]
Detach == /\ b.pc = "detach"
          /\ b' = [b EXCEPT !.pc = "translate", !.snap = b.live]
Change == /\ b.pc \in {"translate","resolve"} /\ (Direct \/ Entry) /\ ~b.changed
          /\ b' = [b EXCEPT !.live = 256, !.changed = TRUE]
Translate == /\ b.pc = "translate"
             /\ b' = [b EXCEPT !.pc = "resolve", !.compiled = IF Policy = "Borrow" THEN b.live ELSE b.snap]
Retire == /\ b.pending /\ b' = [b EXCEPT !.pending = FALSE]
Resolve ==
  /\ b.pc = "resolve"
  /\ LET word == IF Policy = "Freeze" THEN b.compiled ELSE b.live
         invalid == b.kind \in {"Invalid","NullHolder"}
         slot == CASE Entry -> IF Policy = "HolderSlot" THEN word ELSE word + 8
                   [] b.kind = "Guest" -> 72 [] OTHER -> 0
         tls == Policy = "StaleTLS" /\ Direct /\ b.tls
     IN b' = [b EXCEPT !.pc = CASE invalid -> "done"
                              [] tls -> "settle"
                              [] Direct /\ Policy # "FakeSlot" -> "done"
                              [] OTHER -> "read",
              !.slot = slot, !.tls = tls, !.pointer = IF Direct THEN word ELSE 0,
              !.accesses = IF Direct /\ Policy = "ProbeSize" THEN {slot+8} ELSE {},
              !.outcome = CASE invalid -> "reject" [] Direct -> "root" [] OTHER -> "none"]
Read == /\ b.pc = "read"
        /\ LET defer == (b.pending /\ b.host /\ ~b.write) \/ (Direct /\ Policy = "FakeSlot")
               wait == b.pending /\ ~defer
           IN b' = [b EXCEPT !.pc = CASE defer -> "settle" [] wait -> "wait" [] OTHER -> "done",
                    !.accesses = {b.slot}, !.tracked = ~(Entry /\ Policy = "Raw"),
                    !.tls = defer, !.defers = IF defer THEN {b.slot} ELSE {},
                    !.waits = IF wait THEN {b.slot} ELSE {},
                    !.outcome = IF defer \/ wait THEN "none" ELSE "read"]
Settle == /\ b.pc = "settle" /\ b.tls
          /\ \E feasible \in BOOLEAN :
              b' = [b EXCEPT !.pc = IF feasible THEN "done" ELSE "wait", !.tls = FALSE,
                    !.waits = IF feasible THEN {} ELSE {b.slot},
                    !.outcome = IF feasible THEN "window" ELSE "none"]

FinishWait == /\ b.pc = "wait" /\ ~b.pending /\ b.slot # 0
              /\ \E ok \in BOOLEAN : b' = [b EXCEPT !.pc = "done",
                   !.remakes = IF ok /\ b.defers # {} THEN {b.slot} ELSE {},
                   !.outcome = IF ok THEN "read" ELSE "reject"]
Work == Detach \/ Change \/ Translate \/ Retire \/ Resolve \/ Read \/ Settle \/ FinishWait
Next == Work \/ (Terminal /\ UNCHANGED b)
Spec == Init /\ [][Next]_b /\ WF_b(Work)
Progress == <>Terminal
Events == b.accesses \cup b.waits \cup b.defers \cup b.remakes
NoFiction == ~Guest => Events = {} /\ b.pc \notin {"read","wait","settle"}
Waitable == b.pc = "wait" => b.slot # 0
RightEntry == Guest => Events \subseteq {Expected}
Tracked == (Guest /\ b.pc = "done") => b.tracked /\ b.accesses = {Expected}
MayDefer == b.defers # {} => Guest /\ b.host /\ ~b.write
Snapshot == b.pc \notin {"detach","translate"} => b.compiled = b.snap
Fresh == (Direct /\ b.pc = "done") => b.pointer = b.live /\ b.outcome = "root"
ReachDirect == ~(Terminal /\ Direct /\ b.host /\ b.changed /\ b.pointer # b.compiled /\ Events = {})
ReachIndirect == ~(Terminal /\ Entry /\ b.changed /\ b.outcome = "read" /\ b.remakes = {264})
ReachWindow == ~(Terminal /\ Entry /\ b.outcome = "window" /\ b.defers = {Expected})
ReachWait == ~(Terminal /\ Entry /\ b.write /\ b.waits = {Expected} /\ b.outcome = "read")
ReachReject == ~(Terminal /\ b.kind = "NullHolder" /\ b.outcome = "reject" /\ Events = {})
=============================================================================
