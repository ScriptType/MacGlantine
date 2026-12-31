\* SPDX-License-Identifier: GPL-3.0-or-later
\* A page whose GPU write was not copied back at a fence must not expose stale bytes to readers.
---- MODULE ReaderPages ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS MaxW, MaxF, MaxMap, MaxRead, Bad
VARIABLES ep, rec, sub, dev, mem, fs, floor, map, open, tlb, mark, r, nf, nm, nr, rw, err
vars == <<ep, rec, sub, dev, mem, fs, floor, map, open, tlb, mark, r, nf, nm, nr, rw, err>>
Ad == {1, 2}
Cores == {"A", "B"}
Rd == Cores \cup {"S"}
Bd(x) == x \in Bad
Idle == [pc |-> "idle", a |-> 1, want |-> 0, e |-> 0]
Marked(m) == IF Bd("by-address") THEN 1 \in m ELSE m # {}
Shut == IF Bd("by-address") THEN {1} ELSE Ad
Init == ep = 0 /\ rec = 0 /\ sub = 0 /\ dev = 0 /\ mem = 0 /\ fs = <<>> /\ floor = 0 /\ map = {1} /\ open = {1} /\ tlb = [c \in Cores |-> {}] /\ mark = {} /\ r = [c \in Rd |-> Idle] /\ nf = 0 /\ nm = 0 /\ nr = 0 /\ rw = FALSE /\ err = ""
Max(x, y) == IF x > y THEN x ELSE y
Seen(v) == err' = IF err = "" /\ v < floor THEN "old" ELSE err

Write == ~rw /\ rec < MaxW /\ rec' = rec + 1 /\ open' = (IF Marked(mark) THEN open ELSE open \ Shut) /\ UNCHANGED <<ep, sub, dev, mem, fs, floor, map, tlb, mark, r, nf, nm, nr, rw, err>>
Fence == ~rw /\ nf < MaxF /\ nf' = nf + 1 /\ LET owe == mem < rec /\ Marked(mark) IN
  /\ fs' = Append(fs, [n |-> rec, owe |-> owe])
  /\ tlb' = (IF ~owe /\ mem < rec /\ ~Bd("untold") THEN [c \in Cores |-> tlb[c] \cap open] ELSE tlb)
  /\ UNCHANGED <<ep, rec, sub, dev, mem, floor, map, open, mark, r, nm, nr, rw, err>>
Submit == ~rw /\ sub < rec /\ sub' = rec /\ UNCHANGED <<ep, rec, dev, mem, fs, floor, map, open, tlb, mark, r, nf, nm, nr, rw, err>>
RecWait == ~rw /\ (sub = rec \/ Bd("unsent")) /\ (\E c \in Rd : r[c].pc # "idle") /\ rw' = TRUE /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, open, tlb, mark, r, nf, nm, nr, err>>
RecGoes == rw /\ (\A c \in Rd : r[c].pc = "idle") /\ rw' = FALSE /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, open, tlb, mark, r, nf, nm, nr, err>>
Chip == dev < sub /\ dev' = dev + 1 /\ UNCHANGED <<ep, rec, sub, mem, fs, floor, map, open, tlb, mark, r, nf, nm, nr, rw, err>>
Land == \E i \in 1..Len(fs) : fs[i].owe /\ dev >= fs[i].n /\ mem < fs[i].n /\ mem' = fs[i].n /\ UNCHANGED <<ep, rec, sub, dev, fs, floor, map, open, tlb, mark, r, nf, nm, nr, rw, err>>
Signal == fs # <<>> /\ dev >= Head(fs).n /\ (Head(fs).owe => mem >= Head(fs).n) /\ floor' = Max(floor, Head(fs).n) /\ fs' = Tail(fs) /\ UNCHANGED <<ep, rec, sub, dev, mem, map, open, tlb, mark, r, nf, nm, nr, rw, err>>

Read(c, a) == r[c].pc = "idle" /\ a \in map /\ a \in open \cup tlb[c] /\ nr < MaxRead /\ nr' = nr + 1 /\ Seen(mem) /\ tlb' = (IF a \in open THEN [tlb EXCEPT ![c] = @ \cup {a}] ELSE tlb) /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, open, mark, r, nf, nm, rw>>
Trap(c, a) == r[c].pc = "idle" /\ a \in map /\ a \notin open \cup tlb[c] /\ nr < MaxRead /\ nr' = nr + 1 /\ r' = [r EXCEPT ![c] = [pc |-> "mark", a |-> a, want |-> 0, e |-> 0]] /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, open, tlb, mark, nf, nm, rw, err>>
Asks == r["S"].pc = "idle" /\ nr < MaxRead /\ nr' = nr + 1
  /\ (IF Bd("service-blind") \/ mem >= rec \/ open # {} \/ (Bd("service-mark") /\ Marked(mark)) THEN Seen(mem) /\ r' = r ELSE err' = err /\ \E a \in map : r' = [r EXCEPT !["S"] = [pc |-> "mark", a |-> a, want |-> 0, e |-> 0]])
  /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, open, tlb, mark, nf, nm, rw>>
To(c, pc) == r' = [r EXCEPT ![c].pc = pc]
Opens(c) == open' = open \cup (map \cap (IF Bd("by-address") THEN {r[c].a} ELSE Ad))
First(c) == r[c].pc = "mark" /\ (IF Bd("look-first") THEN r' = [r EXCEPT ![c].pc = "look", ![c].want = rec] /\ mark' = mark ELSE r' = [r EXCEPT ![c].pc = "look", ![c].e = ep] /\ mark' = mark \cup {r[c].a}) /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, open, tlb, nf, nm, nr, rw, err>>
Look(c) == r[c].pc = "look" /\ (IF Bd("look-first") THEN To(c, "bring") /\ mark' = mark \cup {r[c].a} ELSE r' = [r EXCEPT ![c].pc = "bring", ![c].want = rec] /\ mark' = mark) /\ (IF Bd("open-first") THEN Opens(c) ELSE open' = open) /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, tlb, nf, nm, nr, rw, err>>
Bring(c) == r[c].pc = "bring" /\ dev >= r[c].want /\ mem' = Max(mem, r[c].want) /\ To(c, "open") /\ UNCHANGED <<ep, rec, sub, dev, fs, floor, map, open, tlb, mark, nf, nm, nr, rw, err>>
Open(c) == r[c].pc = "open" /\ (IF (Marked(mark) /\ (r[c].e = ep \/ Bd("no-epoch"))) \/ Bd("open-blind") \/ Bd("look-first") THEN Opens(c) /\ Seen(mem) /\ r' = [r EXCEPT ![c] = Idle] ELSE To(c, "mark") /\ UNCHANGED <<ep, open, err>>) /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, map, tlb, mark, nf, nm, nr, rw>>

Gain == nm < MaxMap /\ 2 \notin map /\ nm' = nm + 1 /\ map' = Ad /\ open' = (IF open # {} \/ mem >= rec \/ Bd("born-open") \/ (Bd("born-mark") /\ Marked(mark)) THEN open \cup {2} ELSE open) /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, tlb, mark, r, nf, nr, rw, err>>
Lose == nm < MaxMap /\ 2 \in map /\ nm' = nm + 1 /\ map' = {1} /\ open' = open \ {2} /\ tlb' = [c \in Cores |-> tlb[c] \ {2}] /\ mark' = mark \ {2} /\ (\A c \in Rd : r[c].pc # "idle" => r[c].a # 2) /\ (mark = {2} => mem >= rec) /\ UNCHANGED <<ep, rec, sub, dev, mem, fs, floor, r, nf, nr, rw, err>>
Drop == nm < MaxMap /\ mark # {} /\ nm' = nm + 1 /\ ep' = ep + 1 /\ mark' = {} /\ open' = (IF mem < rec /\ ~Bd("drop-open") THEN {} ELSE open) /\ UNCHANGED <<rec, sub, dev, mem, fs, floor, map, tlb, r, nf, nr, rw, err>>
Next == Write \/ Fence \/ Submit \/ RecWait \/ RecGoes \/ Chip \/ Land \/ Signal \/ Asks \/ Gain \/ Lose \/ Drop \/ (\E c \in Cores, a \in Ad : Read(c, a) \/ Trap(c, a)) \/ \E c \in Rd : First(c) \/ Look(c) \/ Bring(c) \/ Open(c)
Spec == Init /\ [][Next]_vars
Right == err = ""
NotStuck == ~(rw /\ \E c \in Rd : r[c].pc = "bring" /\ r[c].want > sub)
SeenSpared == ~(floor > mem)
SeenBoth == ~(r["A"].pc = "bring" /\ r["B"].pc = "bring" /\ rec > r["A"].want)
SeenAgain == ~(\E c \in Rd : r[c].pc = "open" /\ mark = {})
=============================================================================
