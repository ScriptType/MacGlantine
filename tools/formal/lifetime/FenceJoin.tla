\* SPDX-License-Identifier: GPL-3.0-or-later
\* Joining a completion to the last queued fence must not let it overtake earlier work.
---- MODULE FenceJoin ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS MaxP, Bad
VARIABLES p, kind, line, pend, unc, made, released, owe, th, run, over, bad, look
vars == <<p, kind, line, pend, unc, made, released, owe, th, run, over, bad, look>>
Bd(b) == b \in Bad
Init == p = 0 /\ kind = <<>> /\ line = <<>> /\ pend = {} /\ unc = <<>> /\ made = 0 /\ released = 0 /\ owe = 0 /\ th = "idle" /\ run = <<>> /\ over = {} /\ bad = FALSE /\ look = 0
New(k) == look = 0 /\ p < MaxP /\ p' = p + 1 /\ kind' = Append(kind, k)
Fence(ops) == line' = Append(line, [s |-> pend, ops |-> ops]) /\ pend' = {} /\ unc' = <<>> /\ made' = made + 1
Early(q) == \E i \in 1..(q - 1) : kind[i] # "ref" /\ i \notin over
Save == New("save") /\ pend' = pend \cup {p + 1} /\ UNCHANGED <<line, unc, made, released, owe, th, run, over, bad, look>>
Op == New("op") /\ unc' = Append(unc, p + 1) /\ UNCHANGED <<line, pend, made, released, owe, th, run, over, bad, look>>
Ref == New("ref") /\ Fence(unc) /\ owe' = (IF pend # {} \/ unc # <<>> THEN made + 1 ELSE owe) /\ UNCHANGED <<released, th, run, over, bad, look>>
Free == pend = {} /\ unc = <<>>
Now == owe <= released /\ Free
May == (pend = {} \/ Bd("over-save")) /\ (unc = <<>> \/ Bd("over-op")) /\ line # <<>>
Puts(q) == LET l == Len(line) IN line' = [line EXCEPT ![l].ops = IF Bd("first") THEN <<q>> \o @ ELSE Append(@, q)]
Done == /\ New("done")
        /\ IF Now THEN over' = over \cup {p + 1} /\ bad' = (bad \/ Early(p + 1)) /\ UNCHANGED <<line, pend, unc, made, owe, look>>
           ELSE /\ UNCHANGED <<over, bad>>
                /\ IF May THEN IF Bd("no-lock") THEN look' = p + 1 /\ UNCHANGED <<line, pend, unc, made, owe>>
                                ELSE Puts(p + 1) /\ owe' = (IF Bd("owe-stays") THEN owe ELSE made) /\ UNCHANGED <<pend, unc, made, look>>
                   ELSE Fence(Append(unc, p + 1)) /\ owe' = made + 1 /\ look' = look
        /\ UNCHANGED <<released, th, run>>
Second == look # 0 /\ look' = 0 /\ owe' = made /\ (IF line # <<>> THEN Puts(look) ELSE line' = line) /\ UNCHANGED <<p, kind, pend, unc, made, released, th, run, over, bad>>
Wait == th = "idle" /\ line # <<>> /\ th' = "wait" /\ run' = (IF Bd("early") THEN Head(line).ops ELSE run) /\ UNCHANGED <<p, kind, line, pend, unc, made, released, owe, over, bad, look>>
Take == th = "wait" /\ th' = "run" /\ run' = (IF Bd("early") THEN run ELSE Head(line).ops) /\ over' = over \cup Head(line).s /\ line' = Tail(line) /\ UNCHANGED <<p, kind, pend, unc, made, released, owe, bad, look>>
Runs == th = "run" /\ run # <<>> /\ run' = Tail(run) /\ over' = over \cup {Head(run)} /\ bad' = (bad \/ (kind[Head(run)] = "done" /\ Early(Head(run)))) /\ UNCHANGED <<p, kind, line, pend, unc, made, released, owe, th, look>>
Ends == th = "run" /\ run = <<>> /\ th' = "idle" /\ released' = released + 1 /\ UNCHANGED <<p, kind, line, pend, unc, made, owe, run, over, bad, look>>
Next == Save \/ Op \/ Ref \/ Done \/ Second \/ Wait \/ Take \/ Runs \/ Ends
Spec == Init /\ [][Next]_vars
Told == ~bad
All == line = <<>> /\ th = "idle" /\ look = 0 => \A i \in 1..p : kind[i] = "done" => i \in over
SeenJoined == ~(th = "wait" /\ Len(line) = 1 /\ line[1].s # {} /\ Len(line[1].ops) = 2)
===============================================================================
