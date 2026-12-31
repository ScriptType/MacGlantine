\* SPDX-License-Identifier: GPL-3.0-or-later
\* Publishing only changed dependencies must retain all relevant members of a shared program family.
---- MODULE ProgramFamily ----

EXTENDS Naturals
CONSTANT Policy
VARIABLE f
Terminal == f.i = 5
Keys == {1,2,3}
Row(member,watch,wild,slots) == [member |-> member, watch |-> watch, wild |-> wild, slots |-> slots]
Empty == Row(FALSE,FALSE,FALSE,{})
Init ==
  \E kind \in (IF Policy = "IgnoreMember" THEN {"Mixed"} ELSE {"Mixed","Single","WG","Late","Multiple","Zero","Exact","Stale","Retry"}),
     skips \in BOOLEAN:
    f = [kind |-> kind, skips |-> skips, i |-> 0, known |-> {}, members |-> {}, expected |-> {},
         seen |-> FALSE, armed |-> FALSE, alias |-> FALSE, kept |-> {},
         raw |-> [k \in Keys |-> Empty], back |-> [k \in Keys |-> Empty], front |-> [k \in Keys |-> Empty],
         probes |-> 0, fresh |-> TRUE, hit |-> FALSE]
Key == CASE f.kind = "Single" -> 1
         [] f.kind = "Mixed" -> <<1,1,2,2,3>>[f.i+1]
         [] f.kind = "Multiple" -> <<1,2,3,3,1>>[f.i+1]
         [] OTHER -> <<1,1,2,2,3>>[f.i+1]
Shared == f.kind # "Exact" /\ ~(f.kind = "Mixed" /\ f.i = 0)
Watched == Shared /\ CASE f.kind = "Zero" -> FALSE
                        [] f.kind = "Mixed" -> f.i >= 2
                        [] f.kind \in {"Late","Multiple"} -> f.i = 3
                        [] f.kind = "Single" -> TRUE
                        [] OTHER -> f.i < 2
Slots == IF f.kind \in {"WG","Retry","Stale","Mixed"} /\ f.i >= 2 THEN {1} ELSE {}
Merge(old,new) == Row(old.member \/ new.member, old.watch \/ new.watch, old.wild \/ new.wild, old.slots \cup new.slots)
Same(a,b) == (a.member = b.member \/ Policy = "IgnoreMember") /\ a.slots = b.slots /\ a.wild = b.wild /\ (a.watch = b.watch \/ Policy = "IgnoreWatch")
Publish ==
  /\ ~Terminal
  /\ LET k == Key
         input == Row(Shared,Watched,FALSE,Slots)
         unchanged == k \in f.known /\ Same(f.back[k],Merge(f.back[k],input))
         skip == f.skips /\ k \in f.kept /\ Same(f.raw[k],input)
         probe == Shared /\ ~skip /\ ~unchanged /\ (Policy # "WatchedOnly" \/ Watched)
         family == IF probe THEN f.members \cup {k} ELSE f.members
         armed == f.armed \/ (probe /\ Watched)
         multi == armed /\ \E u,v \in family : u # v
         promote == ~f.alias /\ multi
         stale == f.kind = "Stale" /\ f.i >= 2
         publish == ~skip /\ ~unchanged
         affected == IF promote THEN family ELSE {}
         erased == IF Policy = "EraseIncoming" THEN {k} ELSE affected
         merged == Merge(f.back[k],input)
         incoming == [merged EXCEPT !.wild = @ \/ (probe /\ multi /\ Policy # "Overwrite")]
         update == [j \in Keys |-> CASE j = k /\ publish -> incoming
                       [] j \in affected /\ ~(stale /\ j = 1 /\ Policy # "Revive") -> [f.back[j] EXCEPT !.wild = TRUE]
                       [] OTHER -> f.back[j]]
         holds == IF publish THEN f.kept \ (erased \cup {k}) ELSE f.kept \cup {k}
     IN f' = [f EXCEPT !.i = @+1, !.known = @ \cup {k}, !.members = family,
             !.expected = IF Shared THEN @ \cup {k} ELSE @, !.seen = @ \/ Watched,
             !.kept = holds, !.armed = armed, !.alias = multi, !.hit = @ \/ skip,
             !.raw[k] = input, !.back = update, !.probes = IF probe THEN @+1 ELSE @,
             !.fresh = IF promote THEN holds \cap family = {} ELSE @,
             !.front = [j \in Keys |-> IF stale /\ j = 1 /\ Policy # "Revive" THEN Empty ELSE update[j]]]
Work == Publish
Next == Work \/ (Terminal /\ UNCHANGED f)
Spec == Init /\ [][Next]_f /\ WF_f(Work)
Progress == <>Terminal
Required == f.seen /\ \E u,v \in f.expected : u # v
Closed == Required => \A j \in f.expected : (f.kind = "Stale" /\ f.i >= 3 /\ j = 1) \/ f.front[j].wild
NoRevive == (f.kind = "Stale" /\ f.i >= 3) => ~f.front[1].wild
Precise == ~Required => \A j \in f.known : ~f.front[j].wild
Cost == (f.kind = "Single" /\ f.i # 0 => f.probes = 1) /\ (f.kind = "Exact" => f.probes = 0)
Erased == f.fresh
ReachWG == ~(Terminal /\ f.kind = "WG" /\ f.front[1].wild /\ f.front[2].wild /\ f.front[3].wild)
ReachLate == ~(Terminal /\ f.kind = "Late" /\ f.front[1].wild /\ f.skips)
ReachMultiple == ~(Terminal /\ f.kind = "Multiple" /\ f.front[1].wild /\ f.front[2].wild /\ f.front[3].wild)
ReachSkip == ~(Terminal /\ f.kind = "Single" /\ f.hit /\ f.probes = 1)
ReachMixed == ~(Terminal /\ f.kind = "Mixed" /\ f.front[1].wild /\ f.front[2].wild)
ReachExact == ~(Terminal /\ f.kind = "Exact" /\ ~f.alias /\ f.probes = 0)
=============================================================================
