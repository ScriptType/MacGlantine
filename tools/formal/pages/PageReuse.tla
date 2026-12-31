\* SPDX-License-Identifier: GPL-3.0-or-later
\* A pending copy back must not write into memory after the allocator gives it to a new owner.
---- MODULE PageReuse ----

EXTENDS Integers, FiniteSets
CONSTANTS P, Rules
VARIABLES due, hold, mem, owner, land, stripe, free
vars == <<due, hold, mem, owner, land, stripe, free>>
Init == due = [p \in P |-> TRUE] /\ hold = [p \in P |-> "s"] /\ mem = [p \in P |-> "older"] /\ owner = [p \in P |-> "old"] /\ land = [st |-> "idle", p |-> 0] /\ stripe = [p \in P |-> 0] /\ free = [p \in P |-> "no"]
Plan == \E p \in P : land.st = "idle" /\ due[p] /\ stripe[p] = 0 /\ stripe' = [stripe EXCEPT ![p] = 1] /\ land' = [st |-> "planned", p |-> p] /\ UNCHANGED <<due, hold, mem, owner, free>>
Again == /\ "again" \in Rules /\ land.st = "planned" /\ land' = [land EXCEPT !.st = IF due[land.p] THEN "asked" ELSE "copied"] /\ UNCHANGED <<due, hold, mem, owner, stripe, free>>
Copy == /\ land.st = (IF "again" \in Rules THEN "asked" ELSE "planned") /\ mem' = [mem EXCEPT ![land.p] = "save"] /\ land' = [land EXCEPT !.st = "copied"] /\ UNCHANGED <<due, hold, owner, stripe, free>>
Landed == /\ land.st = "copied" /\ LET p == land.p IN hold' = [hold EXCEPT ![p] = IF due[p] THEN "0" ELSE @] /\ due' = [due EXCEPT ![p] = FALSE] /\ stripe' = [stripe EXCEPT ![p] = 0]
          /\ land' = [st |-> "idle", p |-> 0] /\ UNCHANGED <<mem, owner, free>>
Tell(p) == free[p] = "no" /\ ("told-first" \in Rules \/ owner[p] # "old") /\ ("stripe" \in Rules => stripe[p] = 0) /\ due' = [due EXCEPT ![p] = FALSE] /\ hold' = [hold EXCEPT ![p] = "0"] /\ free' = [free EXCEPT ![p] = "told"] /\ UNCHANGED <<mem, owner, land, stripe>>
Out(p) == owner[p] = "old" /\ ("told-first" \in Rules => free[p] = "told") /\ owner' = [owner EXCEPT ![p] = "new"] /\ UNCHANGED <<due, hold, mem, land, stripe, free>>
Write(p) == owner[p] = "new" /\ mem[p] # "new" /\ mem' = [mem EXCEPT ![p] = "new"] /\ owner' = [owner EXCEPT ![p] = "wrote"] /\ UNCHANGED <<due, hold, land, stripe, free>>
Next == Plan \/ Again \/ Copy \/ Landed \/ \E p \in P : Tell(p) \/ Out(p) \/ Write(p)
Spec == Init /\ [][Next]_vars
NewOwner == \A p \in P : owner[p] = "wrote" => mem[p] = "new"
Clean == \A p \in P : (owner[p] = "wrote" /\ free[p] = "told" /\ land.st = "idle") => ~due[p] /\ hold[p] = "0"
=============================================================================
