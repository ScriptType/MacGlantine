\* SPDX-License-Identifier: GPL-3.0-or-later
\* Refusing a multi-part mapping must not treat a partial retirement as success.
---- MODULE RetirementGroup ----

EXTENDS Naturals
CONSTANT Bug
VARIABLES group, failed, pos, phase, published, refs, busy, pending, known, double, success
v == <<group,failed,pos,phase,published,refs,busy,pending,known,double,success>>
Pages == IF group THEN 1..3 ELSE {1}
Init == /\ group \in BOOLEAN /\ failed \in Pages \cup {0} /\ pos=1 /\ phase="map"
        /\ published={} /\ refs=(IF group THEN Pages ELSE {}) /\ busy={}
        /\ pending={} /\ known=FALSE /\ double=FALSE /\ success=FALSE
Map == /\ phase="map" /\ pos#failed /\ published'=published \cup {pos}
       /\ refs'=Pages /\ success'=(pos+1 \notin Pages)
       /\ phase'=(IF success' THEN "done" ELSE "map") /\ pos'=pos+1
       /\ UNCHANGED <<group,failed,busy,pending,known,double>>
Refuse == /\ phase="map" /\ pos=failed
          /\ success'=(Bug="FalseSuccess")
          /\ phase'=(IF success' THEN "done" ELSE IF published={} THEN "close" ELSE "unmap")
          /\ UNCHANGED <<group,failed,pos,published,refs,busy,pending,known,double>>
Unmap == /\ phase="unmap" /\ busy' \in SUBSET published
         /\ published'=(IF Bug="KeepPrefix" THEN published ELSE {})
         /\ double'=(Bug="DoubleClose") /\ phase'="hold"
         /\ UNCHANGED <<group,failed,pos,refs,pending,known,success>>
Hold == /\ phase="hold" /\ pending'=(IF Bug="SkipHold" THEN {} ELSE busy)
        /\ phase'="close" /\ UNCHANGED <<group,failed,pos,published,refs,busy,known,double,success>>
Close == /\ phase="close" /\ refs'=(IF Bug="Leak" THEN refs ELSE {})
         /\ phase'="done" /\ UNCHANGED <<group,failed,pos,published,busy,pending,known,double,success>>
Tick == /\ phase \in {"close","done"} /\ ~known /\ known'=TRUE /\ busy' \in SUBSET busy
        /\ UNCHANGED <<group,failed,pos,phase,published,refs,pending,double,success>>
Drain == /\ pending#{} /\ (known \/ Bug="CancelDrain")
         /\ pending#(IF Bug="CancelDrain" THEN {} ELSE busy)
         /\ pending'=(IF Bug="CancelDrain" THEN {} ELSE busy)
         /\ UNCHANGED <<group,failed,pos,phase,published,refs,busy,known,double,success>>
Next == Map \/ Refuse \/ Unmap \/ Hold \/ Close \/ Tick \/ Drain
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Honest == success => failed=0
NoAlias == phase="done" => published=(IF success THEN Pages ELSE {})
Once == ~double /\ (phase="done" => refs=(IF success THEN Pages ELSE {}))
Held == busy \subseteq (refs \cup pending)
Progress == <>(phase="done" /\ known /\ pending=busy)
=============================================================================
