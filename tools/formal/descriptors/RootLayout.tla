\* SPDX-License-Identifier: GPL-3.0-or-later
\* Compute variants must distinguish local-memory layouts when the program depends on them.
---- MODULE RootLayout ----

EXTENDS Naturals
CONSTANT Bug
VARIABLE c
A == <<8, IF c.kind = "Legacy" THEN 0 ELSE 2>>
B == CASE c.kind = "High" -> <<8,4>> [] c.kind = "Total" -> <<12,2>> [] OTHER -> A
Key(pair,side) == <<IF Bug = "NoTotal" THEN 0 ELSE pair[1],
                  CASE Bug = "NoHigh" -> 0
                    [] Bug = "LegacyRaw" /\ c.kind = "Legacy" -> 3
                    [] Bug = side -> 0 [] OTHER -> pair[2]>>
Ready == ~c.pending
Terminal == c.pc = "Done" /\ Ready
Init == \E kind \in {"High","Total","Legacy","Same"}, dep \in BOOLEAN,
           pending \in BOOLEAN, keep \in BOOLEAN:
    c = [kind |-> kind, dep |-> dep, pending |-> pending, keep |-> keep,
         pc |-> "PredictCompute", front |-> <<0,0>>, signature |-> <<0,0>>, hit |-> FALSE,
         variant |-> <<0,0>>, published |-> <<0,0>>, used |-> FALSE,
         probe |-> FALSE, stale |-> FALSE, invalid |-> FALSE, skipped |-> FALSE]
PredictCompute == /\ c.pc = "PredictCompute"
           /\ LET key == Key(B,"Front")
                  hit == key = Key(A,"PublishKey") /\ (~c.stale \/ Bug = "StaleFront")
              IN c' = [c EXCEPT !.pc = "Lookup", !.front = key, !.hit = hit,
                       !.signature = IF hit THEN A ELSE <<0,0>>, !.invalid = hit /\ c.stale]
FinishA == /\ c.pending
           /\ c' = [c EXCEPT !.pending = FALSE,
                   !.variant = IF Bug = "Leak" /\ c.pc \in {"Publish","Done"} THEN A ELSE @]
Invalidate == /\ ~c.stale /\ c.pc # "Done"
              /\ c' = [c EXCEPT !.stale = TRUE]
Lookup == /\ c.pc = "Lookup"
          /\ LET fits == CASE Bug = "PipeTotal" -> A[2] = B[2]
                           [] Bug = "PipeHigh" -> A[1] = B[1] [] OTHER -> A = B
                 reuse == Ready /\ (~c.dep \/ fits)
              IN c' = [c EXCEPT !.pc = "Publish", !.variant = IF reuse THEN A ELSE B,
                        !.probe = c.dep \/ Bug = "ExtraProbe"]
Publish == /\ c.pc = "Publish"
           /\ LET key == Key(B,"PublishKey")
                  skip == c.keep /\ (A = key \/ Bug = "SkipKey") /\ (~c.stale \/ Bug = "SkipStale")
                  use == ~c.stale \/ Bug = "PublishStale" \/ skip
              IN c' = [c EXCEPT !.pc = "Done", !.published = IF skip THEN A ELSE key,
                    !.skipped = skip, !.used = use]
Work == PredictCompute \/ FinishA \/ Invalidate \/ Lookup \/ Publish
Next == Work \/ (Terminal /\ UNCHANGED c)
Spec == Init /\ [][Next]_c /\ WF_c(Work)
Safe == /\ (c.pc # "PredictCompute" => c.front = B /\ ~c.invalid /\ (c.hit => c.signature = B))
        /\ (c.pc \in {"Publish","Done"} => (c.dep => c.variant = B) /\ (~c.dep => ~c.probe))
        /\ (c.pc = "Done" => c.used = ~c.stale /\ (c.used => c.published = B)
                            /\ (c.skipped => A = B /\ c.keep /\ ~c.stale))
Progress == <>Terminal
ReachHigh == ~(c.pc = "Done" /\ c.pending /\ c.dep /\ c.kind = "High" /\ c.used /\ ~c.hit)
ReachTotal == ~(c.pc = "Done" /\ Ready /\ c.dep /\ c.kind = "Total" /\ c.used /\ ~c.hit)
ReachFast == ~(c.pc = "Publish" /\ ~c.dep /\ Ready /\ A # B /\ c.variant = A /\ ~c.probe)
ReachSkip == ~(Terminal /\ c.kind = "Legacy" /\ c.skipped /\ c.hit)
ReachStale == ~(c.pc = "Done" /\ c.stale /\ c.keep /\ ~c.used /\ ~c.skipped /\ c.hit)
=============================================================================
