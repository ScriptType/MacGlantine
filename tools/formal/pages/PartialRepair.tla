\* SPDX-License-Identifier: GPL-3.0-or-later
\* After omitting marked pages, repair the remaining requested bytes without claiming anything outside the request.
---- MODULE PartialRepair ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS Mode, Bad
VARIABLES b, g, r
vars == <<b,g,r>>
R == {1,2}
Full == Mode = "whole"
Guess == Mode \in {"guess","note"}
Noted == Mode = "note"
Original == [p \in R |-> IF p = 1 THEN IF Noted THEN {2} ELSE {0,1}
                           ELSE IF Mode = "guess" THEN {2} ELSE {0,3,4}]
Init == /\ b = [h |-> Original, mark |-> ~Noted, block |-> ~Noted, note |-> Noted,
                  dirty |-> FALSE, stale |-> TRUE, loss |-> 0]
        /\ g = "idle"
        /\ r = [pc |-> "join", busy |-> FALSE, before |-> 0, omit |-> FALSE,
                  approved |-> FALSE, probe |-> FALSE, clearAtProbe |-> FALSE, veto |-> FALSE, at |-> 0, seen |-> {},
                  paused |-> FALSE, passed |-> {}, got |-> {}, expected |-> {},
                  shrunk |-> FALSE, thinner |-> FALSE]
Free == r.pc \in {"join","scan","gap","pause","done"}
Live(p) == IF p = 1 /\ b.dirty THEN {0} ELSE b.h[p]
Need(p,guess) == 1 \notin Live(p) /\ (~guess \/ 0 \in Live(p))

Join == /\ r.pc = "join" /\ r' = [r EXCEPT !.pc = "scan", !.busy = TRUE, !.before = b.loss]
        /\ UNCHANGED <<b,g>>

Scan == /\ r.pc = "scan"
        /\ r' = [r EXCEPT !.pc = "gap", !.omit = b.mark \/ b.block \/ (Bad = "note-rest" /\ b.note)]
        /\ UNCHANGED <<b,g>>
Enter == /\ r.pc = "gap"
         /\ LET shrunk == Full /\ r.omit /\ Bad = "whole"
            IN /\ b' = [b EXCEPT !.stale = IF Full /\ ~shrunk THEN FALSE ELSE @]
               /\ \E p \in R : r' = [r EXCEPT !.pc = "page", !.at = p, !.shrunk = shrunk,
                                 !.approved = r.omit /\ b.mark /\ ~b.dirty]
         /\ UNCHANGED g
Pause == /\ r.pc = "page" /\ r.seen # {} /\ ~r.paused
         /\ r' = [r EXCEPT !.pc = "pause", !.paused = TRUE] /\ UNCHANGED <<b,g>>
Resume == /\ r.pc = "pause" /\ r' = [r EXCEPT !.pc = "page"] /\ UNCHANGED <<b,g>>
Probe == /\ r.pc = "page" /\ r' = [r EXCEPT !.pc = "test", !.probe = b.mark, !.clearAtProbe = ~b.dirty]
         /\ UNCHANGED <<b,g>>
Candidate == r.at = 1 /\ r.omit /\ (~Full \/ r.shrunk)
Pass == Candidate /\ CASE Bad \in {"blind","whole","weak"} -> TRUE
                       [] Bad = "pause" -> r.approved /\ ~b.dirty
                       [] Bad \in {"number","note-rest"} -> r.before = b.loss
                       [] Bad = "mark" -> r.probe
                       [] OTHER -> r.probe /\ ~b.dirty

Page == /\ r.pc = "test" /\ UNCHANGED g
        /\ LET p == r.at
               old == Need(p,Guess)
               move == ~Pass /\ Need(p,Guess /\ Bad # "guess")
               thin == p = 2 /\ move /\ 0 \in Live(p) /\ 1 \in r.seen
               drop == IF thin /\ 1 \notin r.passed THEN {3} ELSE {}
               wanted == IF old THEN {p} ELSE {}
               actual == IF move THEN {p} ELSE {}
           IN /\ r' = [r EXCEPT !.pc = IF r.seen = {} THEN "page" ELSE "finish",
                        !.seen = @ \cup {p}, !.at = 3-p, !.passed = IF Pass THEN @ \cup {p} ELSE @,
                        !.veto = @ \/ (Candidate /\ r.probe /\ r.clearAtProbe /\ b.dirty),
                        !.expected = @ \cup wanted, !.got = @ \cup actual,
                        !.thinner = @ \/ (thin /\ 1 \in r.passed)]
              /\ b' = [b EXCEPT !.h[p] = IF move THEN (Live(p) \cup {1}) \ drop ELSE @,
                          !.dirty = @ /\ ~(move /\ p = 1), !.note = @ /\ ~(move /\ p = 1)]
Finish == /\ r.pc = "finish" /\ r' = [r EXCEPT !.pc = "done"] /\ UNCHANGED g
          /\ b' = [b EXCEPT !.stale = @ \/ (Full /\ ~r.shrunk /\ (\E p \in R : 1 \notin b.h[p]))]

Locked == /\ g = "idle" /\ Free /\ ~Noted /\ g' = "locked" /\ UNCHANGED r
          /\ b' = [b EXCEPT !.h[1] = {0}, !.mark = FALSE, !.block = FALSE,
                     !.stale = TRUE, !.loss = @ + 1]
Land == /\ g = "idle" /\ Free /\ Noted /\ g' = "land" /\ UNCHANGED r
        /\ b' = [b EXCEPT !.h[1] = @ \cup {0}, !.note = FALSE]
Publish == /\ g = "idle" /\ ~Noted /\ g' = "bit" /\ b' = [b EXCEPT !.dirty = TRUE] /\ UNCHANGED r
Flag == /\ g = "bit" /\ g' = "flag" /\ b' = [b EXCEPT !.stale = TRUE] /\ UNCHANGED r
Clear == /\ g = "flag" /\ g' = "clear" /\ b' = [b EXCEPT !.mark = FALSE] /\ UNCHANGED r
Block == /\ g = "clear" /\ g' = "block" /\ b' = [b EXCEPT !.block = FALSE] /\ UNCHANGED r
Lost == /\ g = "block" /\ g' = "end" /\ b' = [b EXCEPT !.loss = @ + 1] /\ UNCHANGED r
Fold == /\ Free /\ b.dirty /\ b' = [b EXCEPT !.h[1] = {0}, !.dirty = FALSE,
               !.mark = FALSE, !.block = FALSE, !.stale = TRUE, !.loss = @ + 1] /\ UNCHANGED <<g,r>>
Quiesced == r.pc = "done" /\ g \in {"locked","end","land"} /\ UNCHANGED vars
Next == Quiesced \/ Join \/ Scan \/ Enter \/ Pause \/ Resume \/ Probe \/ Page \/ Finish \/ Locked \/ Land \/ Publish \/ Flag \/ Clear \/ Block \/ Lost \/ Fold
Spec == Init /\ [][Next]_vars
Done == r.pc = "done"
Settled == g \in {"idle","locked","end","land"}
Plan == r.expected = r.got
PriorPlan == Done /\ r.before > 0 => Plan
CleanGate == Done /\ Full /\ g = "idle" /\ (\A p \in R : 1 \in Live(p)) => ~b.stale
CleanSound == Done /\ Settled /\ ~b.stale => Full /\ (\A p \in R : 1 \in Live(p))
NextUse == Done /\ Settled /\ Need(1,Guess) => b.stale /\ ~b.mark /\ ~b.block /\ ~b.note
ThinSafe == (r.pc # "join" => r.busy) /\ (Mode # "guess" => {0,4} \subseteq b.h[2])
            /\ (r.thinner => {0,1,3,4} \subseteq b.h[2])
GapPlan == Done /\ g = "locked" /\ ~r.paused => Plan
PausePlan == Done /\ r.paused /\ r.approved /\ g = "locked" => Plan
DirtyPlan == Done /\ g = "bit" => Plan
PublishedAtEntry == Done /\ g = "bit" /\ ~r.approved /\ r.omit => Plan
SeenPrior == ~(Done /\ r.before > 0 /\ g = "locked" /\ r.got = R)
SeenPass == ~(Done /\ r.passed = {1} /\ r.got = {2} /\ r.thinner)
SeenRace == ~(Done /\ g = "bit" /\ r.veto /\ r.approved /\ r.got = R /\ ~b.dirty)
SeenPause == ~(Done /\ r.paused /\ g = "locked" /\ r.approved /\ r.got = R)
SeenGuess == ~(Done /\ r.passed = {1} /\ r.got = {} /\ 1 \notin b.h[2] /\ b.stale)
SeenLand == ~(Done /\ g = "land" /\ b.loss = 0 /\ r.got = R)
SeenWeak == ~(Done /\ g = "locked" /\ ~r.paused /\ ~Plan /\ NextUse)
=============================================================================
