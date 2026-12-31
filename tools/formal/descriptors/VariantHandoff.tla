\* SPDX-License-Identifier: GPL-3.0-or-later
\* Adopting an exact variant must neither displace an existing exact entry nor serve a stale translation.
---- MODULE VariantHandoff ----

EXTENDS Naturals
CONSTANT Bug
VARIABLE h
Terminal == h.pc = "done" /\ h.oldBuilt /\ h.released /\ h.tick
Init ==
  \E kind \in {"shared","exact","failedRecord"}, hasA \in BOOLEAN, old \in BOOLEAN:
   h = [pc |-> "poll", kind |-> kind, hasA |-> hasA, oldBuilt |-> old,
        result |-> "none", released |-> FALSE, polled |-> FALSE, shared |-> TRUE,
        exactA |-> IF hasA THEN "prior" ELSE "none", installed |-> "none",
        retired |-> "none", served |-> "none", tick |-> FALSE,
        kept |-> {"A","B"}, freed |-> FALSE, skipped |-> FALSE]
OldDone == /\ ~h.oldBuilt /\ h' = [h EXCEPT !.oldBuilt = TRUE]
Driver == /\ h.result = "none"
          /\ \E r \in (IF h.kind = "failedRecord" THEN {"fail"} ELSE {"ok","fail"}):
             h' = [h EXCEPT !.result = r]
Mark == /\ h.result # "none" /\ ~h.released /\ h' = [h EXCEPT !.released = TRUE]
Peek == /\ h.pc = "poll" /\ ~h.polled /\ ~h.released
        /\ h' = [h EXCEPT !.polled = TRUE]
Poll ==
  /\ h.pc = "poll"
  /\ IF h.kind = "failedRecord" THEN h.result = "fail" ELSE h.released
  /\ LET bad == h.result = "fail" /\ h.kind # "failedRecord"
         remove == ~bad /\ h.kind # "shared"
     IN h' = [h EXCEPT !.pc = IF remove THEN "lookup" ELSE "selected",
              !.shared = bad \/ (~remove /\ h.result = "ok"),
              !.retired = IF bad THEN "candidate" ELSE "old",
              !.installed = CASE bad -> "current" [] h.kind = "failedRecord" -> "none"
                              [] h.kind = "shared" -> "shared" [] OTHER -> "pendingA",
              !.served = IF remove THEN "none" ELSE "shared"]
Classify ==
  /\ h.pc = "lookup" /\ h.installed = "pendingA"
  /\ LET duplicate == h.hasA /\ Bug # "Clobber"
     IN h' = [h EXCEPT !.pc = "relookup",
              !.exactA = IF duplicate THEN @ ELSE "rebuilt",
              !.installed = IF duplicate THEN "prior" ELSE "A"]
Relookup ==
  /\ h.pc = "relookup" \/ (h.pc = "lookup" /\ h.kind = "failedRecord")
  /\ h' = [h EXCEPT !.pc = "selected", !.served = IF Bug = "WrongB" /\ h.kind = "exact" THEN "A" ELSE "B"]
Tick == /\ h.retired # "none" /\ ~h.tick /\ h' = [h EXCEPT !.tick = TRUE]
BuildOver == IF h.kind = "failedRecord" \/ h.retired = "candidate" THEN h.released ELSE h.oldBuilt
Forget == /\ h.pc = "selected" /\ h.tick /\ (BuildOver \/ Bug = "HintIsDone")
          /\ h' = [h EXCEPT !.pc = "pop", !.kept = CASE h.retired = "candidate" -> @
                        [] Bug = "OnlyA" -> @ \ {"A"} [] OTHER -> {}]
Pop == /\ h.pc = "pop" /\ h' = [h EXCEPT !.pc = "again", !.freed = TRUE]
Reuse == /\ h.pc = "again"
         /\ h' = [h EXCEPT !.pc = "done", !.skipped = h.retired = "old" /\ "B" \in h.kept]
Work == OldDone \/ Driver \/ Mark \/ Peek \/ Poll \/ Classify \/ Relookup \/ Tick \/ Forget \/ Pop \/ Reuse
Next == Work \/ (Terminal /\ UNCHANGED h)
Spec == Init /\ [][Next]_h /\ WF_h(Work)
Progress == <>Terminal
Safe == /\ (h.freed => h.tick /\ BuildOver)
        /\ (h.hasA => h.exactA = "prior") /\ ~h.skipped
        /\ (h.served # "none" => h.served = IF h.shared THEN "shared" ELSE "B")
        /\ (h.installed = "current" => h.result = "fail" /\ h.retired = "candidate")
        /\ (h.kind = "exact" /\ h.result = "ok" /\ h.served # "none" =>
              h.exactA # "none" /\ ~h.shared /\ h.served = "B")
ReachDuplicate == ~(Terminal /\ h.installed = "prior" /\ h.served = "B" /\ h.kept = {})
ReachPromotion == ~(Terminal /\ h.installed = "A" /\ h.served = "B" /\ h.polled /\ h.kept = {})
ReachBootRace == ~(h.pc = "selected" /\ h.kind = "failedRecord" /\ h.tick /\ ~h.released)
ReachRetain == ~(Terminal /\ h.installed = "current" /\ h.kept = {"A","B"})
=============================================================================
