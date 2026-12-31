\* SPDX-License-Identifier: GPL-3.0-or-later
\* A block mark may stand for all pages only while each still belongs to the same view and mapping edge.
---- MODULE BlockMark ----

EXTENDS Integers, FiniteSets, Sequences, TLC
CONSTANTS Stores, MaxSt, MaxT, MaxOp, Bad
VARIABLES hold, gone, whole, block, loss, lock, st, tk, rec, kept, nst, nt, nop, err
vars == <<hold, gone, whole, block, loss, lock, st, tk, rec, kept, nst, nt, nop, err>>
P == {1, 2}
K == {11, 12, 21}
Vw(k) == k \div 10
Vs(c) == {Vw(k) : k \in c}
Bd(x) == x \in Bad
NoSt == [pc |-> "idle", p |-> 1, rem |-> {}, hit |-> FALSE]
NoTk == [pc |-> "idle", ps |-> {}, left |-> {}, c |-> {}, rem |-> [p \in P |-> {}], hit |-> FALSE]
NoRec == [pc |-> "idle", k |-> 11, p |-> 1, n |-> 0, g |-> FALSE, ok |-> TRUE, by |-> ""]
Init == hold = [p \in P |-> {}] /\ gone = [p \in P |-> K] /\ whole = [p \in P |-> 0] /\ block = 0 /\ loss = [v \in {1, 2} |-> 0] /\ lock = "" /\ st = [s \in Stores |-> NoSt] /\ tk = NoTk /\ rec = NoRec
        /\ kept = [k |-> 0, n |-> 0] /\ nst = 0 /\ nt = 0 /\ nop = 0 /\ err = ""
More(c) == loss' = [v \in {1, 2} |-> IF v \in Vs(c) THEN loss[v] + 1 ELSE loss[v]]

SGo(s, pc) == st' = [st EXCEPT ![s].pc = pc]
AfterBits == IF Bd("loss-first-store") THEN "loss1" ELSE IF Bd("block-first-store") THEN "b1" ELSE "w1"
AfterPage == IF Bd("block-first-store") \/ Bd("skip-store") THEN "loss" ELSE "b1"
AfterBlock == IF Bd("block-first-store") THEN "w1" ELSE "loss"
SBits(s) == st[s].pc = "idle" /\ nst < MaxSt /\ nst' = nst + 1 /\ \E p \in P : (\A o \in Stores : st[o].pc = "idle" \/ st[o].p # p) /\ hold' = [hold EXCEPT ![p] = {}] /\ st' = [st EXCEPT ![s] = [pc |-> AfterBits, p |-> p, rem |-> K, hit |-> FALSE]]
  /\ UNCHANGED <<gone, whole, block, loss, lock, tk, rec, kept, nt, nop, err>>
SLoss1(s) == st[s].pc = "loss1" /\ More(K) /\ SGo(s, "w1") /\ UNCHANGED <<hold, gone, whole, block, lock, tk, rec, kept, nst, nt, nop, err>>
SPageR(s) == st[s].pc = "w1" /\ SGo(s, IF whole[st[s].p] # 0 THEN "overwrite" ELSE IF Bd("skip-zero-store") THEN "loss" ELSE AfterPage) /\ UNCHANGED <<hold, gone, whole, block, loss, lock, tk, rec, kept, nst, nt, nop, err>>
SPageW(s) == st[s].pc = "overwrite" /\ whole' = [whole EXCEPT ![st[s].p] = 0] /\ SGo(s, AfterPage) /\ UNCHANGED <<hold, gone, block, loss, lock, tk, rec, kept, nst, nt, nop, err>>
SBlockR(s) == st[s].pc = "b1" /\ SGo(s, IF block # 0 THEN "b2" ELSE AfterBlock) /\ UNCHANGED <<hold, gone, whole, block, loss, lock, tk, rec, kept, nst, nt, nop, err>>
SBlockW(s) == st[s].pc = "b2" /\ block' = 0 /\ SGo(s, AfterBlock) /\ UNCHANGED <<hold, gone, whole, loss, lock, tk, rec, kept, nst, nt, nop, err>>
SLoss(s) == st[s].pc = "loss" /\ (IF Bd("loss-first-store") THEN loss' = loss ELSE More(K)) /\ SGo(s, "over") /\ UNCHANGED <<hold, gone, whole, block, lock, tk, rec, kept, nst, nt, nop, err>>
SOver(s) == st[s].pc = "over" /\ gone' = [gone EXCEPT ![st[s].p] = @ \cup st[s].rem] /\ st' = [st EXCEPT ![s] = NoSt] /\ UNCHANGED <<hold, whole, block, loss, lock, tk, rec, kept, nst, nt, nop, err>>
Store(s) == SBits(s) \/ SLoss1(s) \/ SPageR(s) \/ SPageW(s) \/ SBlockR(s) \/ SBlockW(s) \/ SLoss(s) \/ SOver(s)

TGo(pc) == tk' = [tk EXCEPT !.pc = pc]
TBegin == tk.pc = "idle" /\ lock = "" /\ nt < MaxT /\ nt' = nt + 1 /\ lock' = "T" /\ \E ps \in (SUBSET P) \ {{}}, c \in {K, {11}, {12}, {21}, {11, 12}, {12, 21}} :
  /\ hold' = [p \in P |-> IF p \in ps THEN hold[p] \ c ELSE hold[p]]
  /\ tk' = [pc |-> IF Bd("loss-first-lock") THEN "loss1" ELSE IF Bd("block-first-lock") THEN "b1" ELSE "w", ps |-> ps, left |-> ps, c |-> c, rem |-> [p \in P |-> IF p \in ps THEN c ELSE {}], hit |-> FALSE]
  /\ UNCHANGED <<gone, whole, block, loss, st, rec, kept, nst, nop, err>>
TLoss1 == tk.pc = "loss1" /\ More(tk.c) /\ TGo("w") /\ UNCHANGED <<hold, gone, whole, block, lock, st, rec, kept, nst, nt, nop, err>>
TPage == tk.pc = "w" /\ tk.left # {} /\ LET p == CHOOSE x \in tk.left : \A y \in tk.left : x <= y  mine == whole[p] \in tk.c IN
  /\ whole' = (IF mine THEN [whole EXCEPT ![p] = 0] ELSE whole) /\ tk' = [tk EXCEPT !.left = @ \ {p}, !.hit = @ \/ mine] /\ UNCHANGED <<hold, gone, block, loss, lock, st, rec, kept, nst, nt, nop, err>>
TPages == tk.pc = "w" /\ tk.left = {} /\ TGo(IF Bd("block-first-lock") \/ Bd("skip-lock") \/ (Bd("skip-zero-lock") /\ ~tk.hit) THEN "loss" ELSE "b1") /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, rec, kept, nst, nt, nop, err>>
TBlockR == tk.pc = "b1" /\ TGo(IF block \in tk.c THEN "b2" ELSE IF Bd("block-first-lock") THEN "w" ELSE "loss") /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, rec, kept, nst, nt, nop, err>>
TBlockW == tk.pc = "b2" /\ block' = 0 /\ TGo(IF Bd("block-first-lock") THEN "w" ELSE "loss") /\ UNCHANGED <<hold, gone, whole, loss, lock, st, rec, kept, nst, nt, nop, err>>
TLoss == tk.pc = "loss" /\ (IF Bd("loss-first-lock") THEN loss' = loss ELSE More(tk.c)) /\ TGo("over") /\ UNCHANGED <<hold, gone, whole, block, lock, st, rec, kept, nst, nt, nop, err>>
TOver == tk.pc = "over" /\ gone' = [p \in P |-> gone[p] \cup tk.rem[p]] /\ lock' = "" /\ tk' = NoTk /\ UNCHANGED <<hold, whole, block, loss, st, rec, kept, nst, nt, nop, err>>
Locked == TBegin \/ TLoss1 \/ TPage \/ TPages \/ TBlockR \/ TBlockW \/ TLoss \/ TOver

RGo(pc) == rec' = [rec EXCEPT !.pc = pc]
RTake == rec.pc = "idle" /\ lock = "" /\ nop < MaxOp /\ nop' = nop + 1 /\ lock' = "R" /\ \E k \in K, p \in P, takes \in BOOLEAN :
  /\ rec' = [NoRec EXCEPT !.pc = "m1", !.k = k, !.p = p]
  /\ hold' = (IF takes THEN [hold EXCEPT ![p] = @ \cup {k}] ELSE hold) /\ gone' = (IF takes THEN [gone EXCEPT ![p] = @ \ {k}] ELSE gone)
  /\ st' = (IF takes THEN [s \in Stores |-> IF st[s].p = p THEN [st[s] EXCEPT !.rem = @ \ {k}] ELSE st[s]] ELSE st) /\ UNCHANGED <<whole, block, loss, tk, kept, nst, nt, err>>
RSay == rec.pc = "m1" /\ whole' = [whole EXCEPT ![rec.p] = rec.k] /\ RGo("m2") /\ UNCHANGED <<hold, gone, block, loss, lock, st, tk, kept, nst, nt, nop, err>>
RLook == rec.pc = "m2" /\ (IF rec.k \in hold[rec.p] THEN lock' = "" /\ rec' = NoRec ELSE lock' = lock /\ RGo("m3")) /\ UNCHANGED <<hold, gone, whole, block, loss, st, tk, kept, nst, nt, nop, err>>
RBack == rec.pc = "m3" /\ whole' = [whole EXCEPT ![rec.p] = 0] /\ RGo(IF Bd("skip-setter") THEN "m5" ELSE "m4") /\ UNCHANGED <<hold, gone, block, loss, lock, st, tk, kept, nst, nt, nop, err>>
RBackB == rec.pc = "m4" /\ block' = 0 /\ RGo("m5") /\ UNCHANGED <<hold, gone, whole, loss, lock, st, tk, kept, nst, nt, nop, err>>
RFree == rec.pc = "m5" /\ lock' = "" /\ rec' = NoRec /\ UNCHANGED <<hold, gone, whole, block, loss, st, tk, kept, nst, nt, nop, err>>
KBegin == rec.pc = "idle" /\ nop < MaxOp /\ nop' = nop + 1 /\ \E k \in K : rec' = [NoRec EXCEPT !.pc = "exclusive", !.k = k, !.n = loss[Vw(k)], !.g = (\E p \in P : k \in gone[p])] /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, tk, kept, nst, nt, err>>
KBlock == rec.pc = "exclusive" /\ rec' = (IF block = rec.k THEN [rec EXCEPT !.pc = "yes", !.by = "block"] ELSE [rec EXCEPT !.pc = "k2", !.p = 1]) /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, tk, kept, nst, nt, nop, err>>
Fits(p) == whole[p] = rec.k \/ (Bd("part") /\ p = 2) \/ (Bd("edge") /\ Vw(whole[p]) = Vw(rec.k))
KPage == rec.pc = "k2" /\ rec' = (IF ~Fits(rec.p) THEN NoRec ELSE IF rec.p = 1 THEN [rec EXCEPT !.p = 2] ELSE [rec EXCEPT !.pc = IF Bd("look-first") THEN "second-order" ELSE "first-order", !.p = 1, !.by = "pages"]) /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, tk, kept, nst, nt, nop, err>>
KSay == rec.pc = "first-order" /\ block' = rec.k /\ RGo(IF Bd("look-first") THEN "yes" ELSE "second-order") /\ UNCHANGED <<hold, gone, whole, loss, lock, st, tk, kept, nst, nt, nop, err>>
KLook == rec.pc = "second-order" /\ rec' = (IF ~Fits(rec.p) THEN [rec EXCEPT !.pc = IF Bd("look-first") THEN "yes" ELSE "s3"] ELSE IF rec.p = 1 THEN [rec EXCEPT !.p = 2] ELSE [rec EXCEPT !.pc = IF Bd("look-first") THEN "first-order" ELSE "yes"])
  /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, tk, kept, nst, nt, nop, err>>
KBack == rec.pc = "s3" /\ block' = 0 /\ RGo("yes") /\ UNCHANGED <<hold, gone, whole, loss, lock, st, tk, kept, nst, nt, nop, err>>

KYes == rec.pc = "yes" /\ err' = (IF err = "" /\ rec.g /\ ~(rec.by = "pages" /\ Bad \cap {"part", "edge"} # {}) THEN "read by " \o rec.by ELSE err)
  /\ kept' = (IF Bad \cap {"part", "edge"} # {} /\ rec.by = "pages" THEN kept ELSE [k |-> rec.k, n |-> IF Bd("n-late") THEN loss[Vw(rec.k)] ELSE rec.n]) /\ rec' = NoRec /\ UNCHANGED <<hold, gone, whole, block, loss, lock, st, tk, nst, nt, nop>>
Recorder == RTake \/ RSay \/ RLook \/ RBack \/ RBackB \/ RFree \/ KBegin \/ KBlock \/ KPage \/ KSay \/ KLook \/ KBack \/ KYes
Next == Recorder \/ Locked \/ \E s \in Stores : Store(s)
Spec == Init /\ [][Next]_vars
Right == err = ""
Kept == kept.k # 0 /\ loss[Vw(kept.k)] = kept.n => \A p \in P : kept.k \notin gone[p]

Still == rec.pc = "idle" /\ tk.pc = "idle" /\ \A s \in Stores : st[s].pc = "idle"
Marks == Still => (\A p \in P : whole[p] # 0 => whole[p] \in hold[p]) /\ (block # 0 => \A p \in P : block \in hold[p])
SeenBlock == ~(rec.pc = "yes" /\ rec.by = "block")
SeenBack == rec.pc # "s3"
SeenOther == ~(Still /\ block # 0 /\ \E p \in P : whole[p] \notin {0, block})
SeenZero == ~(\E s \in Stores : st[s].pc = "b2" /\ whole[st[s].p] = 0 /\ tk.pc = "b1")
=============================================================================
