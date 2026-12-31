\* SPDX-License-Identifier: GPL-3.0-or-later
\* A sparse image must account for newly mapped or replaced backing before reusing a clean result.
---- MODULE SparseBacking ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS MaxOp, MaxSt, MaxMap, Bad
VARIABLES map, shown, notice, told, mem, truth, hold, px, stale, rec, nop, nst, nmap, nv, err, solo, mark
vars == <<map, shown, notice, told, mem, truth, hold, px, stale, rec, nop, nst, nmap, nv, err, solo, mark>>
V == 1
Bs == {1, 2, 3}
Bd(x) == x \in Bad
Init == map = 0 /\ shown = 0 /\ notice = FALSE /\ told = FALSE /\ mem = [b \in Bs |-> b] /\ truth = [b \in Bs |-> b] /\ hold = [b \in Bs |-> {0}] /\ px = [p \in {"A", "B"} |-> 0] /\ stale = TRUE /\ rec = [pc |-> "idle", k |-> ""] /\ nop = 0 /\ nst = 0 /\ nmap = 0 /\ nv = 4 /\ err = "" /\ solo = FALSE /\ mark = FALSE

Remap == rec.pc = "idle" /\ nmap < MaxMap /\ nmap' = nmap + 1 /\ \E b \in {0, 2, 3} : b # map /\ map' = b /\ notice' = TRUE /\ told' = FALSE /\ UNCHANGED <<solo, mark, shown, mem, truth, hold, px, stale, rec, nop, nst, nv, err>>
Store == rec.pc = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ \E b \in Bs : LET seen == b = 1 \/ b = shown IN
  /\ mem' = [mem EXCEPT ![b] = nv] /\ truth' = [truth EXCEPT ![b] = nv] /\ nv' = nv + 1 /\ hold' = [hold EXCEPT ![b] = {0}] /\ stale' = (stale \/ (seen /\ V \in hold[b])) /\ told' = (told \/ (b = map /\ b # 0))
  /\ solo' = (solo /\ ~seen) /\ mark' = (mark /\ b # shown)
  /\ UNCHANGED <<map, shown, notice, px, rec, nop, nmap, err>>

Begin == rec.pc = "idle" /\ nop < MaxOp /\ nop' = nop + 1 /\ \E k \in {"use", "draw"} : rec' = [pc |-> IF Bd("no-check") \/ Bd("check-late") THEN "ask" ELSE "check", k |-> k] /\ UNCHANGED <<solo, mark, map, shown, notice, told, mem, truth, hold, px, stale, nst, nmap, nv, err>>
Moved == /\ shown' = map /\ notice' = FALSE
  /\ solo' = (Bd("keep-alone") /\ solo) /\ mark' = (Bd("keep-mark") /\ mark)
  /\ LET alone == shown # 0 /\ hold[shown] = {V}
         gone == IF shown = 0 THEN hold ELSE [hold EXCEPT ![shown] = IF @ = {V} THEN {0} ELSE @ \ {V}]
         born == IF map = 0 THEN gone ELSE [gone EXCEPT ![map] = IF Bd("counts-clean") THEN @ \cup {V} ELSE @]
         quiet == Bd("counts-clean") \/ Bd("flag-kept") \/ (Bd("only-told") /\ ~told) IN
     /\ mem' = (IF alone /\ ~Bd("no-save") THEN [mem EXCEPT ![shown] = px["B"]] ELSE mem) /\ hold' = born /\ stale' = (IF quiet THEN stale ELSE TRUE)
Check == rec.pc = "check" /\ rec' = [rec EXCEPT !.pc = "ask"] /\ (IF notice THEN Moved ELSE UNCHANGED <<shown, notice, mem, hold, stale, solo, mark>>) /\ UNCHANGED <<map, told, truth, px, nop, nst, nmap, nv, err>>
After == IF Bd("check-late") THEN "late" ELSE "go"
Ask == rec.pc = "ask" /\ rec' = [rec EXCEPT !.pc = IF stale THEN "take" ELSE After] /\ UNCHANGED <<solo, mark, map, shown, notice, told, mem, truth, hold, px, stale, nop, nst, nmap, nv, err>>
Late == rec.pc = "late" /\ rec' = [rec EXCEPT !.pc = "go"] /\ (IF notice THEN Moved ELSE UNCHANGED <<shown, notice, mem, hold, stale, solo, mark>>) /\ UNCHANGED <<map, told, truth, px, nop, nst, nmap, nv, err>>
Take == rec.pc = "take" /\ rec' = [rec EXCEPT !.pc = After] /\ stale' = FALSE
  /\ mark' = (shown # 0) /\ solo' = solo
  /\ px' = [p \in {"A", "B"} |-> LET b == IF p = "A" THEN 1 ELSE shown IN IF b = 0 \/ (b # 0 /\ V \in hold[b]) THEN px[p] ELSE mem[b]]
  /\ hold' = [b \in Bs |-> IF b = 1 \/ b = shown THEN hold[b] \cup {V} ELSE hold[b]] /\ UNCHANGED <<map, shown, notice, told, mem, truth, nop, nst, nmap, nv, err>>
Fine == px["A"] = truth[1] /\ (map # 0 => px["B"] = truth[map])
Go == rec.pc = "go" /\ rec' = [pc |-> "idle", k |-> ""] /\ err' = (IF err = "" /\ ~Fine THEN "old" ELSE err)
  /\ (IF rec.k = "use" THEN UNCHANGED <<truth, hold, px, nv>>
      ELSE \E ps \in {{"A"}, {"B"}, {"A", "B"}} : LET bs == {IF p = "A" THEN 1 ELSE shown : p \in ps} \ {0} IN
        /\ truth' = [b \in Bs |-> IF b \in bs THEN nv ELSE truth[b]] /\ px' = [p \in {"A", "B"} |-> IF p \in ps THEN nv ELSE px[p]] /\ nv' = nv + 1 /\ hold' = [b \in Bs |-> IF b \in bs /\ V \in hold[b] THEN {V} ELSE hold[b]])
  /\ solo' = (IF rec.k = "use" THEN solo ELSE hold'[1] = {V} /\ (shown = 0 \/ hold'[shown] = {V}))
  /\ UNCHANGED <<map, shown, notice, told, mem, stale, nop, nst, nmap, mark>>
Next == Remap \/ Store \/ Begin \/ Check \/ Ask \/ Late \/ Take \/ Go
Spec == Init /\ [][Next]_vars
Right == err = ""

Holders == \A b \in Bs : (0 \in hold[b] => mem[b] = truth[b]) /\ (V \in hold[b] => b \in {1, shown})
SoloValid == rec.pc = "ask" /\ map # 0 /\ solo => hold[1] = {V} /\ hold[map] = {V}
MarkValid == rec.pc = "ask" /\ map # 0 /\ mark => V \in hold[map]
SeenNewPage == ~(rec.pc = "check" /\ notice /\ shown # 0 /\ map # 0 /\ map # shown /\ mark /\ solo /\ ~told)
SeenBirth == ~(rec.pc = "check" /\ notice /\ ~stale /\ map # 0 /\ ~told)
SeenSave == ~(rec.pc = "check" /\ notice /\ shown # 0 /\ hold[shown] = {V})

StartRace == rec.pc = "idle" /\ \E live \in BOOLEAN :
  rec' = [pc |-> "lookup", installed |-> live, first |-> ~live, epoch |-> 0, sampled |-> 0,
          actual |-> 1, found |-> 0, listed |-> IF live THEN 1 ELSE 0,
          size |-> IF live THEN 1 ELSE 0, version |-> 0, own |-> 0, repeat |-> 0]
MapMore == rec.pc # "idle" /\ rec.pc # "done" /\ rec.actual <= MaxMap /\
  rec' = [rec EXCEPT !.actual = @ + 1, !.epoch = @ + 1,
          !.listed = IF rec.installed THEN rec.actual + 1 ELSE @,
          !.size = IF rec.installed THEN rec.actual + 1 ELSE @,
          !.version = IF rec.installed THEN @ + 1 ELSE @]
Lookup == rec.pc = "lookup" /\ rec' = [rec EXCEPT !.sampled = rec.epoch, !.found = rec.actual, !.pc = "publish"]
PublishList == rec.pc = "publish" /\ rec' = [rec EXCEPT !.installed = TRUE,
  !.pc = IF ~rec.installed \/ rec.listed = rec.found THEN "retry" ELSE "size",
  !.size = IF ~rec.installed THEN rec.found ELSE @,
  !.listed = rec.found, !.version = @ + 1, !.own = rec.version + 1]
ApplySize == rec.pc = "size" /\ rec' = [rec EXCEPT !.size = rec.found, !.pc = "version"]
NewestSize == rec.pc = "version" /\ rec' = [rec EXCEPT !.pc = "retry",
  !.size = IF rec.version # rec.own /\ ~Bd("no-version") THEN rec.listed ELSE @]
Retry == rec.pc = "retry" /\ LET again == rec.sampled # rec.epoch /\ ~Bd("no-epoch") IN
  rec' = [rec EXCEPT !.pc = IF again THEN "lookup" ELSE "done", !.repeat = IF again THEN @ + 1 ELSE @]
RaceNext == /\ (StartRace \/ MapMore \/ Lookup \/ PublishList \/ ApplySize \/ NewestSize \/ Retry)
            /\ UNCHANGED <<map, shown, notice, told, mem, truth, hold, px, stale, nop, nst, nmap, nv, err, solo, mark>>
SpecRace == Init /\ [][RaceNext]_vars
Listed == rec.pc = "done" => rec.listed = rec.actual
Sized == rec.pc = "done" => rec.size = rec.actual
SeenTwice == ~(rec.pc = "done" /\ rec.first /\ rec.repeat = 2)
SeenRepair == ~(rec.pc = "version" /\ rec.listed # rec.size)

=============================================================================
