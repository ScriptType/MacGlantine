\* SPDX-License-Identifier: GPL-3.0-or-later
\* A wait does not by itself give a caller authority to touch retired memory.
---- MODULE RetirementAuthority ----

EXTENDS Naturals
CONSTANT Bug
VARIABLES kind, failed, stopping, pc, pos, refs, granted, released, lease, retry, fault
v == <<kind,failed,stopping,pc,pos,refs,granted,released,lease,retry,fault>>
Pair == kind \in {"Map","Fallback","Layer","RMW"}
Last == IF Pair THEN 2 ELSE 1
Init == /\ kind \in {"Map","Fallback","Mirror","Layer","Host","Cached","Guest","Frame","RMW"}
        /\ failed \in 0..Last /\ stopping \in BOOLEAN
        /\ (kind="Guest" => (failed=1 \/ stopping))
        /\ pc="start" /\ pos=1 /\ refs={} /\ granted=FALSE /\ released=FALSE
        /\ lease=TRUE /\ retry=FALSE /\ fault=FALSE
Start == /\ pc="start" /\ refs'=(IF kind="Map" THEN {1,2} ELSE {})
         /\ pc'=(IF kind="Cached" THEN "busy" ELSE "wait")
         /\ UNCHANGED <<kind,failed,stopping,pos,granted,released,lease,retry,fault>>
Busy == /\ pc="busy" /\ pc'="wait"
        /\ UNCHANGED <<kind,failed,stopping,pos,refs,granted,released,lease,retry,fault>>
Wait == /\ pc="wait"
        /\ LET bypass == (Bug="HostZero" /\ kind="Host") \/ (Bug="VoidMirror" /\ kind="Mirror")
               short == (Bug="FirstOnly" /\ kind="Fallback") \/ (Bug="EarlyClear" /\ kind="Layer")
               skipRead == Bug="SkipRMW" /\ kind="RMW" /\ pos=2
               denied == (failed=pos /\ ~bypass /\ ~skipRead) \/
                         (Bug="StopDrops" /\ stopping /\ kind="Cached")
           IN /\ pc'=(IF kind="Guest" THEN "guest" ELSE IF denied THEN "abort"
                     ELSE IF short \/ pos=Last THEN "commit" ELSE "wait")
              /\ pos'=(IF pc'="wait" THEN pos+1 ELSE pos)
        /\ UNCHANGED <<kind,failed,stopping,refs,granted,released,lease,retry,fault>>
Commit == /\ pc="commit" /\ granted'=TRUE /\ pc'="done"
          /\ released'=(kind \in {"Fallback","Mirror","RMW"})
          /\ UNCHANGED <<kind,failed,stopping,pos,refs,lease,retry,fault>>
Abort == /\ pc="abort" /\ pc'=(IF kind="Cached" /\ Bug="RetryCancelled" THEN "busy" ELSE "done")
         /\ refs'=(IF kind="Map" /\ Bug="UndoOne" THEN refs \ {pos} ELSE {})
         /\ released'=(kind \in {"Fallback","Mirror","RMW"} /\ Bug="SignalAnyway")
         /\ retry'=(kind="Cached" /\ Bug="RetryCancelled")
         /\ granted'=(kind="Map" /\ Bug="PublishAlias")
         /\ fault'=(kind="Frame" /\ Bug#"LostFrame")
         /\ UNCHANGED <<kind,failed,stopping,pos,lease>>
Guest == /\ pc="guest" /\ pc'="done"
         /\ lease'=(IF failed=1 THEN ~(stopping /\ Bug="StopWins")
                    ELSE stopping /\ Bug="KeepStop")
         /\ UNCHANGED <<kind,failed,stopping,pos,refs,granted,released,retry,fault>>
Next == Start \/ Busy \/ Wait \/ Commit \/ Abort \/ Guest
Spec == Init /\ [][Next]_v /\ WF_v(Next)
NoDeniedAccess == granted => failed=0
NoCancelledSignal == released => failed=0
Rollback == (pc="done" /\ kind="Map") => refs=(IF failed=0 THEN {1,2} ELSE {})
StopDisposition == (kind="Guest" /\ pc="done") => lease=(failed=1)
NoFaultRetry == ~retry
HostOnce == (pc="done" /\ stopping /\ kind \in {"Cached","Host"}) => granted=(failed=0)
FrameLatched == (pc="done" /\ kind="Frame" /\ failed#0) => fault
Progress == <>(pc="done" /\ (kind="Guest" \/ failed#0 \/ granted))
=============================================================================
