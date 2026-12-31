\* SPDX-License-Identifier: GPL-3.0-or-later
\* A CPU observing a published sequence number must not see an older payload preceding it.
---- MODULE PublishPayload ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS MaxSave, Opt, Form, Num, Bad
VARIABLES mem, due, chip, at, rd, err
vars == <<mem, due, chip, at, rd, err>>
P == 1..4
Loose == IF Form = "long" THEN {1, 2} ELSE {}
Below == {p \in P : p < Num}
Saves == 1..MaxSave
Idle == [pc |-> "idle", n |-> 0, seen |-> {}]
Init == mem = [p \in P |-> 0] /\ due = [p \in P |-> {}] /\ chip = 0 /\ at = [s \in Saves |-> {}] /\ rd = Idle /\ err = ""
Next1 == chip + 1
Save == chip < MaxSave /\ chip' = Next1 /\ due' = [p \in P |-> due[p] \cup {Next1}] /\ at' = [at EXCEPT ![Next1] = P] /\ UNCHANGED <<mem, rd, err>>
Turn(s) == at[s] # {} /\ (Opt = "one" => \A o \in Saves : o < s => at[o] = {})
Before(x, p) == IF x \in Loose THEN p \notin Loose /\ "no-barrier" \notin Bad ELSE p \notin Loose /\ x < p
Place(s, p) == p \in at[s] /\ (CASE "number-first" \in Bad -> \A x \in at[s] : x <= p [] "no-order" \in Bad -> TRUE [] OTHER -> \A x \in at[s] : ~Before(x, p))
Land(s, p) == Turn(s) /\ Place(s, p) /\ at' = [at EXCEPT ![s] = @ \ {p}] /\ (IF s \in due[p] \/ "older-over" \in Bad THEN mem' = [mem EXCEPT ![p] = s] ELSE mem' = mem) /\ due' = [due EXCEPT ![p] = {x \in @ : x > s}] /\ UNCHANGED <<chip, rd, err>>
Hand == "page-early" \in Bad /\ chip > 0 /\ mem' = [mem EXCEPT ![Num] = chip] /\ due' = [due EXCEPT ![Num] = {}] /\ UNCHANGED <<chip, at, rd, err>>
Poll == rd.pc = "idle" /\ rd' = [pc |-> "data", n |-> mem[Num], seen |-> {}] /\ UNCHANGED <<mem, due, chip, at, err>>
Data(p) == rd.pc = "data" /\ p \in Below \ rd.seen /\ err' = (IF err = "" /\ mem[p] < rd.n THEN "torn" ELSE err) /\ rd' = (IF rd.seen \cup {p} = Below THEN Idle ELSE [rd EXCEPT !.seen = @ \cup {p}]) /\ UNCHANGED <<mem, due, chip, at>>
Next == Save \/ (\E s \in Saves, p \in P : Land(s, p)) \/ Hand \/ Poll \/ \E p \in P : Data(p)
Spec == Init /\ [][Next]_vars
Right == err = ""
Done == (\A s \in Saves : at[s] = {}) => \A p \in P : mem[p] = chip
SeenHalf == ~(rd.pc = "data" /\ rd.n > 0 /\ \E p \in Below : mem[p] > rd.n)
=============================================================================
