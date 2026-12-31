\* SPDX-License-Identifier: GPL-3.0-or-later
\* An interrupted save-folder swap, creation or removal must have an unambiguous recovery.
---- MODULE SaveRestore ----

EXTENDS Naturals
CONSTANT Bug
Paths == 1..3
VARIABLES pc, idx, live, dirty, journal, possible, reliable, committed, discarded
v == <<pc,idx,live,dirty,journal,possible,reliable,committed,discarded>>
Init == /\ pc="start" /\ idx=1 /\ live={} /\ dirty={}
        /\ journal="none" /\ possible={journal} /\ reliable=FALSE
        /\ committed=FALSE /\ discarded=FALSE
Data == <<live,dirty,committed,discarded>>
Other == <<journal,possible,reliable>>
Move(from,to,n) == /\ pc=from /\ pc'=to /\ idx'=n /\ UNCHANGED <<Data,Other>>
Rename(from,to,j) == /\ pc=from /\ pc'=to /\ journal'=j /\ possible'=possible \cup {j}
                     /\ UNCHANGED <<idx,reliable,Data>>
Flush(from,to) == /\ pc=from /\ pc'=to /\ possible'={journal}
                  /\ UNCHANGED <<idx,journal,reliable,Data>>
Prepare == \/ Rename("start","intentSync","intent")
           \/ Flush("intentSync","undo")
           \/ Move("undo","stage",1)
           \/ Move("stage",IF idx=3 THEN "stagingSync" ELSE "stage",IF idx=3 THEN 1 ELSE idx+1)
           \/ Move("stagingSync","writeSwaps",1)
           \/ Rename("writeSwaps","swapsSync","swaps")
           \/ IF Bug="NoJournalSync" THEN Move("swapsSync","forward",1) ELSE Flush("swapsSync","forward")
Apply == /\ pc="forward" /\ idx \in Paths
         /\ live'=live \cup {idx} /\ dirty'=dirty \cup {idx}
         /\ pc'=(IF idx=3 THEN "parent" ELSE "forward") /\ idx'=(IF idx=3 THEN 1 ELSE idx+1)
         /\ UNCHANGED <<Other,committed,discarded>>
Parent == \/ Move("parent",IF idx=3 THEN "both" ELSE "parent",IF idx=3 THEN 1 ELSE idx+1)
          \/ Move("rollbackParent",IF idx=3 THEN "rollbackBoth" ELSE "rollbackParent",IF idx=3 THEN 1 ELSE idx+1)
Both == /\ pc \in {"both","rollbackBoth"}
        /\ pc'=(IF pc="both" THEN "commit" ELSE "remove")
        /\ dirty'=(IF (pc="both" /\ Bug="NoParentSync") \/ (pc="rollbackBoth" /\ Bug="NoUndoSync") THEN dirty ELSE {})
        /\ UNCHANGED <<idx,live,Other,committed,discarded>>
Commit == \/ Rename("commit","commitSync","committed")
          \/ /\ pc="commitSync" /\ pc'="trust" /\ possible'={journal} /\ committed'=TRUE
             /\ UNCHANGED <<idx,live,dirty,journal,reliable,discarded>>
          \/ /\ ~reliable /\ Move("commitSync",IF Bug="UndoAmbiguous" THEN "back" ELSE "unsettled",3)
Rollback == /\ pc \in {"back","backFailed"} /\ idx \in Paths
            /\ LET change == IF idx \in live THEN Bug#"SkipUndo" ELSE Bug="BlindSwap" /\ idx=1
               IN /\ live'=(IF change THEN (live \ {idx}) \cup ({idx} \ live) ELSE live)
                  /\ dirty'=(IF change THEN dirty \cup {idx} ELSE dirty)
            /\ pc'=(IF idx#1 THEN pc ELSE IF pc="back" THEN "rollbackParent" ELSE "blocked")
            /\ idx'=(IF idx=1 THEN 1 ELSE idx-1)
            /\ UNCHANGED <<Other,committed,discarded>>

FailedInverse == /\ ~reliable /\ pc \in {"back","backFailed"} /\ idx \in live
                 /\ pc'=(IF idx=1 THEN "blocked" ELSE "backFailed")
                 /\ idx'=(IF idx=1 THEN 1 ELSE idx-1) /\ UNCHANGED <<Data,Other>>
Finish == \/ Flush("trust","remove")
          \/ Rename("remove","removeSync","none")
          \/ Flush("removeSync","cleanup")
          \/ /\ pc="cleanup" /\ pc'="done" /\ discarded'=TRUE
             /\ UNCHANGED <<idx,live,dirty,Other,committed>>
Fail == /\ ~reliable
        /\ \/ /\ pc \in {"start","intentSync","undo","stage","stagingSync","writeSwaps","swapsSync"}
              /\ pc'="remove" /\ idx'=1
           \/ /\ pc \in {"forward","parent","both","commit"}
              /\ pc'="back" /\ idx'=3
           \/ /\ pc \in {"trust","back","rollbackParent","rollbackBoth","remove","removeSync"}
              /\ pc'="blocked" /\ idx'=1
        /\ UNCHANGED <<Data,Other>>
Crash == /\ pc#"done" /\ (~reliable \/ pc \in {"blocked","unsettled"})
         /\ journal' \in possible /\ possible'={journal'}
         /\ \E retained \in SUBSET dirty: live'=(live \ dirty) \cup retained
         /\ dirty'={} /\ pc'="dispatch" /\ idx'=1
         /\ committed'=(committed \/ journal'="committed") /\ UNCHANGED <<reliable,discarded>>
Recover == /\ pc="dispatch"
           /\ pc'=(CASE journal="committed" -> "trust" [] journal="swaps" -> "back"
                     [] journal="intent" -> "remove" [] OTHER -> "cleanup")
           /\ idx'=(IF journal="swaps" THEN 3 ELSE 1)
           /\ UNCHANGED <<Data,Other>>
Reliable == /\ ~reliable /\ reliable'=TRUE /\ UNCHANGED <<pc,idx,live,dirty,journal,possible,committed,discarded>>
Step == Prepare \/ Apply \/ Parent \/ Both \/ Commit \/ Rollback \/ FailedInverse \/ Finish \/ Fail \/ Crash \/ Recover
Next == Step \/ Reliable
Spec == Init /\ [][Next]_v /\ WF_v(Reliable) /\ WF_v(Step)
Whole == live={} \/ live=Paths
Recovered == pc="done" => Whole /\ (committed <=> live=Paths)
NoMixedAdmission == (journal="none" \/ (pc="dispatch" /\ journal="committed")) => Whole
DurableChoice == committed => live=Paths
StagingSafe == discarded => possible={"none"} /\ dirty={}
Progress == <>(pc="done")
=============================================================================
