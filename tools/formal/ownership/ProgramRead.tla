\* SPDX-License-Identifier: GPL-3.0-or-later
\* Recheck the full program after its length is known and validate cached hits against current memory.
---- MODULE ProgramRead ----

EXTENDS Integers, FiniteSets
CONSTANTS MaxStores, Bad
VARIABLE s
vars == <<s>>
Pages == {1, 2}
Length(h) == IF h % 2 = 0 THEN 2 ELSE 1
Scope(h) == 1..Length(h)
Zero == [p \in Pages |-> 0]
Init == \E pending \in BOOLEAN : s = [pc |-> "count", try |-> 1, n |-> 0,
    ram |-> Zero, truth |-> [Zero EXCEPT ![2] = IF pending THEN 1 ELSE 0],
    pending |-> {}, seen |-> {}, clean |-> FALSE, probe |-> Zero, actual |-> Zero,
    old |-> FALSE, mismatch |-> FALSE, uncounted |-> FALSE]
Native == /\ s.n < MaxStores /\ s.pc # "end"
          /\ \E p \in Pages \ (s.seen \cup s.pending) : s' = [s EXCEPT !.n = @ + 1,
                    !.ram[p] = s.n + 2, !.truth[p] = s.n + 2]
Trap == /\ s.n < MaxStores /\ s.pc # "end"
        /\ \E p \in s.seen \ s.pending : s' = [s EXCEPT !.n = @ + 1, !.ram[p] = s.n + 2,
                    !.pending = @ \cup {p}]
Tell == \E p \in s.pending : s' = [s EXCEPT !.pending = @ \ {p}, !.truth[p] = s.ram[p],
                    !.clean = @ /\ (p \notin s.seen \/ Bad = "missed-tell")]
Land == s.pc # "end" /\ s.ram[2] < s.truth[2] /\ s' = [s EXCEPT !.ram[2] = s.truth[2]]
Count == s.pc = "count" /\ s' = [s EXCEPT !.pc = "probeH", !.seen = IF Bad = "late-header" THEN {} ELSE {1}]
ProbeH == s.pc = "probeH" /\ s' = [s EXCEPT !.pc = "probeB", !.probe[1] = s.ram[1], !.uncounted = 1 \notin s.seen]
Body(h) == IF Length(h) = 2 THEN s.ram[2] ELSE 0
ProbeB == s.pc = "probeB" /\ s' = [s EXCEPT !.pc = "close", !.probe[2] = Body(s.probe[1])]
Range == Scope(s.probe[1])
Close == s.pc = "close" /\ s' = [s EXCEPT !.pc = "take", !.seen = IF Bad = "first-only" THEN {1} ELSE Range]
Ready == \A p \in Range : s.ram[p] >= s.truth[p]
Fail == [s EXCEPT !.pc = IF s.try = 1 THEN "probeH" ELSE "end", !.try = 2, !.clean = FALSE, !.seen = {1}]
Take == /\ s.pc = "take"
        /\ s' = IF ~Ready /\ Bad # "admit-gpu-only" THEN Fail
                ELSE [s EXCEPT !.pc = IF Bad = "one-read" THEN "test" ELSE "readH",
                     !.actual = s.probe, !.clean = Bad # "late-subscribe"]
ReadH == s.pc = "readH" /\ s' = [s EXCEPT !.pc = "readB", !.actual[1] = s.ram[1]]
ReadB == s.pc = "readB" /\ s' = [s EXCEPT !.pc = "compare", !.actual[2] = Body(s.actual[1])]
Compare == /\ s.pc = "compare"
           /\ s' = IF (Length(s.actual[1]) # Length(s.probe[1])) \/ (s.actual # s.probe /\ Bad # "no-compare") THEN Fail
                   ELSE [s EXCEPT !.pc = "test", !.clean = @ \/ Bad = "late-subscribe"]
Fresh == \A p \in Scope(s.actual[1]) : s.actual[p] >= s.truth[p]
Test == /\ s.pc = "test"
        /\ s' = IF ~s.clean /\ Bad # "skip-after" THEN Fail
                ELSE [s EXCEPT !.pc = "register", !.old = ~Fresh, !.mismatch = s.actual # s.probe]
Register == s.pc = "register" /\ (s' = Fail \/ s' = [s EXCEPT !.pc = "cached"])
Use == s.pc = "cached" /\ s' = [s EXCEPT !.pc = "end", !.old = @ \/ ((s.clean \/ Bad = "trust-cache") /\ ~Fresh)]
Next == Native \/ Trap \/ Tell \/ Land \/ Count \/ ProbeH \/ ProbeB \/ Close \/ Take \/ ReadH \/ ReadB \/ Compare \/ Test \/ Register \/ Use
Spec == Init /\ [][Next]_vars
Right == ~s.old
Same == ~s.mismatch
Header == ~s.uncounted
Progress == s.pc = "end" \/ ENABLED Next
SeenRetry == ~(s.try = 2 /\ s.pc = "cached" /\ s.n > 0)
SeenLate == ~(s.pc = "cached" /\ ~s.clean /\ ~Fresh)
SeenGap == ~(s.pc = "compare" /\ 2 \in s.pending /\ Length(s.actual[1]) = 2 /\ s.actual[2] = s.ram[2] /\ s.actual[2] > s.truth[2])
SeenMiss == ~(s.pc = "take" /\ ~Ready)
=============================================================================
