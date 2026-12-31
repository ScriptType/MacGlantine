\* SPDX-License-Identifier: GPL-3.0-or-later
\* A recorded command is not yet executed; window reads, writes, saves and fences must respect that separation.
---- MODULE DeviceQueue ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS MaxOp, MaxSt, MaxQ, Opt, Bad
VARIABLES hold, due, mem, truth, px, sv, q, fs, since, sav, floor, nop, nst, err, sub, bt, lw, lr, sn, db, gw, nf, sg
vars == <<hold, due, mem, truth, px, sv, q, fs, since, sav, floor, nop, nst, err, sub, bt, lw, lr, sn, db, gw, nf, sg>>
T == <<sub, bt, lw, lr, sn, db, gw, nf, sg>>
V == 1
SV == 2
C(k, val, want) == [k |-> k, val |-> val, want |-> want, fr |-> 0]

Frozen(c) == c.fr # 0 /\ c.fr <= sg
Has(k) == \E i \in 1..Len(q) : q[i].k = k
Init == hold = {0} /\ due = FALSE /\ mem = 1 /\ truth = 1 /\ px = 0 /\ sv = 0 /\ q = <<>> /\ fs = <<>> /\ sub = 0 /\ bt = 1 /\ lw = 0 /\ lr = 0 /\ sn = FALSE /\ db = 0 /\ gw = FALSE /\ nf = 0 /\ sg = 0 /\ since = FALSE /\ sav = "" /\ floor = 1 /\ nop = 0 /\ nst = 0 /\ err = ""
Flag(e) == err' = IF err = "" THEN e ELSE err
Rec(n) == ~gw /\ nop < MaxOp /\ nop' = nop + 1 /\ Len(q) + n <= MaxQ
ReadWindow == Rec(1) /\ (0 \in hold \/ "over-newer" \in Bad) /\ q' = Append(q, C("r", 0, {truth})) /\ UNCHANGED <<hold, due, mem, truth, px, sv, fs, since, sav, floor, nst, err>> /\ UNCHANGED T
WriteWindow == Rec(1) /\ 0 \in hold /\ (~due \/ "over-due" \in Bad) /\ \E hit \in BOOLEAN : LET n == truth + 1 IN
  /\ truth' = (IF hit THEN n ELSE truth) /\ q' = Append(q, C("w", IF hit THEN n ELSE 0, {})) /\ hold' = {0} /\ UNCHANGED <<due, mem, px, sv, fs, since, sav, floor, nst, err>> /\ lw' = bt /\ UNCHANGED <<sub, bt, lr, sn, db, gw, nf, sg>>

Close == q' = Append(q, C("e", bt, {})) /\ sub' = Len(q) + 1 /\ bt' = bt + 1
Use == Rec(2) /\ \E how \in {"none", "cpu", "chip", "save"} :
  /\ (how = "none" <=> V \in hold) /\ (how \in {"cpu", "chip"} => 0 \in hold) /\ (how = "save" => hold = {SV})
  /\ (how = "cpu" => ~Has("w") \/ "read-early" \in Bad) /\ (how = "chip" => "chip" \in Opt)
  /\ q' = q \o (CASE how = "none" -> <<>> [] how = "cpu" -> <<C("u", mem, {})>> [] how = "chip" -> <<C("c", 0, {})>> [] how = "save" -> <<C("t", 0, {})>>) \o <<C("d", 0, {truth})>>
  /\ hold' = hold \cup {V} /\ UNCHANGED <<due, mem, truth, px, sv, fs, since, sav, floor, nst, err>> /\ UNCHANGED T
Draw == Rec(1) /\ V \in hold /\ \E hit \in BOOLEAN : LET n == truth + 1 IN
  /\ truth' = (IF hit THEN n ELSE truth) /\ q' = Append(q, C("v", IF hit THEN n ELSE 0, {})) /\ hold' = {V} /\ since' = TRUE /\ UNCHANGED <<due, mem, px, sv, fs, sav, floor, nst, err>> /\ UNCHANGED T

Beside == "beside" \in Bad /\ Rec(2) /\ {0, V} \subseteq hold /\ ~due /\ \E a, b \in BOOLEAN : LET n == truth + 1  m == (IF a THEN n ELSE truth) + 1 IN
  /\ truth' = (IF b THEN m ELSE IF a THEN n ELSE truth) /\ q' = q \o <<C("w", IF a THEN n ELSE 0, {}), C("v", IF b THEN m ELSE 0, {})>> /\ hold' = {V} /\ since' = TRUE /\ lw' = bt /\ UNCHANGED <<due, mem, px, sv, fs, sav, floor, nst, err, sub, bt, lr, sn, db, gw, nf, sg>>
Save == Len(q) < MaxQ /\ sav = "" /\ V \in hold /\ hold \cap {0, SV} = {} /\ hold' = hold \cup {SV} /\ due' = TRUE /\ sav' = "rec" /\ q' = Append(q, C("s", 0, {})) /\ UNCHANGED <<mem, truth, px, sv, fs, since, floor, nop, nst, err>> /\ ~gw /\ sn' = TRUE /\ UNCHANGED <<sub, bt, lw, lr, db, gw, nf, sg>>

CpuWrite == Rec(1) /\ LET n == truth + 1  busy == (Has("r") /\ "write-early-r" \notin Bad) \/ (Has("w") /\ "write-early-w" \notin Bad) \/ Has("c") IN
  /\ truth' = n /\ hold' = {0} /\ due' = FALSE
  /\ \/ ~busy /\ mem' = n /\ q' = q
     \/ busy /\ "chip" \in Opt /\ ~due /\ 0 \in hold /\ mem' = mem /\ q' = Append(q, C("w", n, {}))
  /\ Flag(IF ~busy /\ n < floor THEN "back" ELSE "") /\ UNCHANGED <<px, sv, fs, since, sav, floor, nst>> /\ (IF q' = q THEN UNCHANGED T ELSE lw' = bt /\ UNCHANGED <<sub, bt, lr, sn, db, gw, nf, sg>>)
Store == nst < MaxSt /\ ("lease" \in Opt => ~Has("r") /\ (~Has("c") \/ "copy-free" \in Bad)) /\ ~Has("w") /\ nst' = nst + 1 /\ LET n == truth + 1 IN
  /\ truth' = n /\ mem' = n /\ hold' = {0} /\ due' = FALSE /\ q' = [i \in 1..Len(q) |-> IF q[i].k \in {"r", "d"} /\ ~Frozen(q[i]) THEN [q[i] EXCEPT !.want = @ \cup {n}] ELSE q[i]]
  /\ UNCHANGED <<px, sv, fs, since, sav, floor, nop, err>> /\ UNCHANGED T

Hand == V \in hold /\ 0 \notin hold /\ ~(Has("v") \/ Has("u") \/ Has("c") \/ Has("t")) /\ mem' = px /\ hold' = hold \cup {0} /\ due' = FALSE /\ Flag(IF px < mem THEN "back" ELSE "") /\ UNCHANGED <<truth, px, sv, q, fs, since, sav, floor, nop, nst>> /\ UNCHANGED T
Fence == Rec(1) /\ Len(fs) < 3 /\ (since /\ hold \cap {0, SV} = {} => "fence-no-save" \in Bad) /\ since' = FALSE
  /\ LET real == "all-real" \in Opt \/ sn \/ (lw > db /\ lw > lr /\ "cover-all" \notin Bad) IN
     /\ fs' = Append(fs, [n |-> truth, at |-> ~real, own |-> real /\ sn, b |-> IF real THEN bt ELSE 0, id |-> nf + 1])
     /\ lr' = (IF real THEN bt ELSE lr) /\ sn' = FALSE
     /\ nf' = nf + 1 /\ LET p == [i \in 1..Len(q) |-> IF q[i].fr = 0 THEN [q[i] EXCEPT !.fr = nf + 1] ELSE q[i]] IN (IF real /\ "share" \notin Opt THEN q' = Append(p, C("e", bt, {})) /\ sub' = Len(q) + 1 /\ bt' = bt + 1 ELSE q' = p /\ UNCHANGED <<sub, bt>>)
  /\ UNCHANGED <<hold, due, mem, truth, px, sv, sav, floor, nst, err, lw, db, gw, sg>>
Submit == ~gw /\ Len(q) > sub /\ Close /\ UNCHANGED <<hold, due, mem, truth, px, sv, fs, since, sav, floor, nop, nst, err, lw, lr, sn, db, gw, nf, sg>>
GameWait == "no-wait" \notin Opt /\ Rec(1) /\ fs # <<>> /\ ("wait-unsent" \in Bad \/ \A i \in 1..Len(fs) : fs[i].b < bt) /\ gw' = TRUE /\ UNCHANGED <<hold, due, mem, truth, px, sv, q, fs, since, sav, floor, nst, err, sub, bt, lw, lr, sn, db, nf, sg>>
GameGoes == gw /\ fs = <<>> /\ gw' = FALSE /\ UNCHANGED <<hold, due, mem, truth, px, sv, q, fs, since, sav, floor, nop, nst, err, sub, bt, lw, lr, sn, db, nf, sg>>
Signal == \E i \in 1..Len(fs) : (i = 1 \/ "no-line" \in Bad) /\ fs[i].at /\ (~fs[i].own \/ "land-late" \in Bad) /\ Flag(IF mem < fs[i].n THEN "fence" ELSE "") /\ floor' = (IF fs[i].n > floor THEN fs[i].n ELSE floor)
  /\ fs' = [k \in 1..(Len(fs) - 1) |-> IF k < i THEN fs[k] ELSE fs[k + 1]] /\ UNCHANGED <<hold, due, mem, truth, px, sv, q, since, sav, nop, nst>> /\ sg' = (IF fs[i].id > sg THEN fs[i].id ELSE sg) /\ UNCHANGED <<sub, bt, lw, lr, sn, db, gw, nf>>
Land == sav = "ready" /\ sav' = "" /\ fs' = [k \in 1..Len(fs) |-> [fs[k] EXCEPT !.own = FALSE]] /\ due' = FALSE /\ mem' = (IF due THEN sv ELSE mem) /\ hold' = (IF SV \in hold THEN (hold \ {SV}) \cup {0} ELSE hold) /\ Flag(IF due /\ sv < mem THEN "back" ELSE "") /\ UNCHANGED <<truth, px, sv, q, since, floor, nop, nst>> /\ sn' = FALSE /\ UNCHANGED <<sub, bt, lw, lr, db, gw, nf, sg>>
Chip == sub > 0 /\ LET c == Head(q) IN
  /\ q' = Tail(q) /\ sub' = sub - 1 /\ db' = (IF c.k = "e" THEN c.val ELSE db)
  /\ mem' = (IF c.k = "w" /\ c.val # 0 THEN c.val ELSE mem)
  /\ px' = (CASE c.k = "u" -> c.val [] c.k = "c" -> mem [] c.k = "t" -> sv [] c.k = "v" /\ c.val # 0 -> c.val [] OTHER -> px)
  /\ sv' = (IF c.k = "s" THEN px ELSE sv) /\ sav' = (IF c.k = "s" THEN "taken" ELSE IF c.k = "e" /\ sav = "taken" THEN "ready" ELSE sav)
  /\ fs' = (IF c.k = "e" THEN [k \in 1..Len(fs) |-> IF fs[k].b <= c.val THEN [fs[k] EXCEPT !.at = TRUE] ELSE fs[k]] ELSE fs)
  /\ Flag(IF c.k = "r" /\ mem \notin c.want THEN "read" ELSE IF c.k = "d" /\ px \notin c.want THEN "use" ELSE IF c.k = "w" /\ c.val # 0 /\ c.val < mem THEN "back" ELSE "")
  /\ UNCHANGED <<hold, due, truth, since, floor, nop, nst, bt, lw, lr, sn, gw, nf, sg>>
Next == ReadWindow \/ WriteWindow \/ Use \/ Draw \/ Beside \/ Save \/ CpuWrite \/ Store \/ Hand \/ Fence \/ Submit \/ GameWait \/ GameGoes \/ Signal \/ Land \/ Chip
Spec == Init /\ [][Next]_vars
Right == err = ""
Quiet == q = <<>> => \A h \in hold : (IF h = 0 THEN mem ELSE IF h = V THEN px ELSE sv) = truth
SeenLate == ~(Has("r") /\ 0 \notin hold)
SeenChip == ~(Has("r") /\ Has("w"))
SeenReuse == ~(\E i \in 1..Len(q) : q[i].k = "r" /\ Frozen(q[i]))
SeenOwed == ~(\E i \in 1..Len(fs) : fs[i].at /\ fs[i].own)
SeenShare == ~(\E i \in 1..Len(fs) : fs[i].b = bt /\ lw = bt /\ mem > fs[i].n)
SeenRide == ~(\E i \in 1..Len(q) : q[i].k = "w" /\ \E j \in 1..Len(fs) : fs[j].b = bt /\ q[i].val > fs[j].n)
SeenLine == ~(Len(fs) = 2 /\ fs[1].b > 0 /\ ~fs[1].at /\ fs[2].b = 0)
NotStuck == ~(gw /\ fs # <<>> /\ sub = 0 /\ ~(fs[1].at /\ (~fs[1].own \/ sav = "ready")))
=============================================================================
