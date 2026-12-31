\* SPDX-License-Identifier: GPL-3.0-or-later
\* A delayed query copy may use only the report that still owns the bytes.
---- MODULE QueryCopy ----

EXTENDS Integers, Sequences, TLC
CONSTANTS Opt, MaxOp, Bad
VARIABLES ahead, hold, due, mem, truth, val, st, cmds, mark, n, nop, ok
vars == <<ahead, hold, due, mem, truth, val, st, cmds, mark, n, nop, ok>>
R == {1, 2}
Bd(x) == x \in Bad
Init == hold = {"0"} /\ due = {} /\ mem = 1 /\ truth = 1 /\ val = [r \in R |-> 0] /\ st = [r \in R |-> "none"] /\ cmds = <<>> /\ ahead = 0 /\ mark = FALSE /\ n = 1 /\ nop = 0 /\ ok = [r \in R |-> FALSE]
Name(r) == IF r = 1 THEN "q1" ELSE "q2"
Op == nop < MaxOp /\ nop' = nop + 1
Asked == \E r \in R : st[r] = "asked"
Begin(r) == Op /\ ~Asked /\ st[r] = "none" /\ (r = 2 => st[1] # "none") /\ n' = n + 1 /\ truth' = n + 1 /\ val' = [val EXCEPT ![r] = n + 1] /\ hold' = {Name(r)} /\ due' = {Name(r)} /\ st' = [st EXCEPT ![r] = "begun"] /\ UNCHANGED <<ahead, mem, cmds, mark, ok>>
Ask(r) == st[r] = "begun" /\ ~Asked /\ st' = [st EXCEPT ![r] = "asked"] /\ ok' = [ok EXCEPT ![r] = "ask" \notin Opt \/ Name(r) \in hold] /\ UNCHANGED <<ahead, hold, due, mem, truth, val, cmds, mark, n, nop>>
Record(r) == st[r] = "asked" /\ st' = [st EXCEPT ![r] = "copied"] /\ cmds' = (IF ok[r] THEN Append(cmds, val[r]) ELSE cmds) /\ mark' = ~Bd("no-mark") /\ hold' = (IF Bd("ask-late-named") /\ ok[r] THEN hold \cup {"V"} ELSE hold) /\ UNCHANGED <<ahead, due, mem, truth, val, n, nop, ok>>
Land(r) == Name(r) \in due /\ due' = due \ {Name(r)} /\ mem' = val[r] /\ hold' = (IF Name(r) \in hold THEN (hold \ {Name(r)}) \cup {"0"} ELSE hold) /\ UNCHANGED <<ahead, truth, val, st, cmds, mark, n, nop, ok>>
Store == Op /\ n' = n + 1 /\ mem' = n + 1 /\ truth' = n + 1 /\ hold' = {"0"} /\ due' = {} /\ UNCHANGED <<ahead, val, st, cmds, mark, ok>>
T == Op /\ (~Asked \/ Bd("take-between")) /\ "V" \notin hold /\ "0" \in hold /\ hold' = hold \cup {"V"} /\ (IF mark THEN cmds' = Append(cmds, mem) /\ ahead' = ahead ELSE ahead' = mem /\ cmds' = cmds) /\ UNCHANGED <<due, mem, truth, val, st, mark, n, ok>>
Next == Store \/ T \/ \E r \in R : Begin(r) \/ Ask(r) \/ Record(r) \/ Land(r)
Spec == Init /\ [][Next]_vars
Good == "V" \in hold => (IF cmds = <<>> THEN ahead ELSE cmds[Len(cmds)]) = truth
SeenLeft == ~(\E r \in R : st[r] = "copied" /\ ~ok[r] /\ "V" \in hold)
SeenBehind == ~(\E r \in R : st[r] = "copied" /\ ok[r] /\ "V" \in hold /\ truth > val[r])
===============================================================================
