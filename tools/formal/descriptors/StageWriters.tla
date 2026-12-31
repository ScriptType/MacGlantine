\* SPDX-License-Identifier: GPL-3.0-or-later
\* A later binding must not hide a possible writer retained by another stage.
---- MODULE StageWriters ----

EXTENDS Naturals
CONSTANT Policy
VARIABLE s
A == 4096
B == 134217736
C == 268435480
Cap == 67108864
FrontRange(p) == [lo |-> p - (p % 256), hi |-> p + (IF s.guess THEN Cap ELSE 64) + 256]
BackRange(p) == LET base == p - (p % 256) IN
                [lo |-> base, hi |-> IF s.guess THEN p + Cap ELSE base + 255 + 64]
Predict(p) == IF p = 0 THEN {} ELSE {FrontRange(p)}
Bind(p) == IF p = 0 THEN {} ELSE {BackRange(p)}
Covers(pred, actual) == \A r \in actual : \E q \in pred : q.lo <= r.lo /\ r.hi <= q.hi
Terminal == s.pc = "done"
Unknown == s.kind \in {"UnknownRoot","UnknownEntry"}
Indirect == s.kind \in {"Indirect","UnknownEntry","NullHolder","NullEntry"}
FromGuest == Indirect \/ s.kind = "Guest"
ValidEntry == FromGuest /\ s.kind # "NullHolder"
Init ==
  \E k \in {"Direct","Indirect","Guest","Null","NullHolder","NullEntry",
            "UnknownRoot","UnknownEntry","Sibling"},
     g \in BOOLEAN, r \in BOOLEAN:
  \E q \in (IF k \in {"Indirect","Guest","NullEntry"} THEN {"clean","store","writer"} ELSE {"clean"}):
   s = [pc |-> "lookup", kind |-> k, guess |-> g, replace |-> r, pending |-> q, initial |-> q,
        root |-> IF k \in {"Null","NullHolder"} THEN 0 ELSE A,
        entry |-> IF q # "clean" THEN C ELSE IF k = "NullEntry" THEN 0 ELSE B,
        packet |-> 0, predicted |-> {}, stale |-> {}, actual |-> {},
        wild |-> FALSE, unknown |-> FALSE, lost |-> FALSE, read |-> FALSE,
        overlaid |-> FALSE, moved |-> FALSE, keep |-> FALSE]
Retire == /\ s.pending # "clean"
          /\ s' = [s EXCEPT !.pending = "clean", !.entry = IF s.kind = "NullEntry" THEN 0 ELSE B]
Lookup == /\ s.pc = "lookup"
          /\ s' = [s EXCEPT !.pc = "predict", !.stale = IF s.replace THEN {} ELSE Predict(C),
                            !.wild = s.kind = "Sibling"]
Resolve == CASE Policy = "Legacy" /\ s.kind = "Direct" -> 0
              [] Unknown \/ s.kind = "NullHolder" -> 0
              [] ~FromGuest -> s.root
              [] s.pending = "store" /\ Policy # "NoOverlay" -> IF s.kind = "NullEntry" THEN 0 ELSE B
              [] OTHER -> s.entry
PredictSlot ==
  /\ s.pc = "predict"
  /\ ~ValidEntry \/ s.pending # "writer" \/ Policy = "NoDrain"
  /\ LET fresh == IF Policy = "StopAtSibling" /\ s.wild THEN {} ELSE Predict(Resolve)
         overflow == ~s.replace /\ fresh # {} /\ ~(fresh \subseteq s.stale)
         poison == (Unknown /\ Policy # "NoPoison") \/ overflow
         masked == s.replace /\ Policy = "ClearAfter"
     IN s' = [s EXCEPT !.pc = "capture", !.predicted = s.stale \cup fresh,
              !.stale = IF overflow THEN {} ELSE s.stale \cup fresh,
              !.wild = @ \/ (Unknown /\ Policy # "NoWildcard") \/ overflow,
              !.unknown = poison /\ ~masked, !.lost = poison /\ Policy # "NoLost",
              !.read = ValidEntry /\ ~Unknown,
              !.overlaid = ValidEntry /\ s.pending = "store" /\ Policy # "NoOverlay"]
Capture == /\ s.pc = "capture"
           /\ s' = [s EXCEPT !.packet = s.root, !.pc = "queued"]
Reload == /\ s.pc = "queued" /\ ~s.moved /\ ~FromGuest
          /\ s' = [s EXCEPT !.root = B, !.moved = TRUE]
Replay == /\ s.pc = "queued" /\ s.pending = "clean"
          /\ LET word == IF Policy = "BorrowLive" THEN s.root ELSE s.packet
                 p == CASE s.kind = "Guest" -> s.entry
                        [] Indirect -> IF word = 0 THEN 0 ELSE s.entry
                        [] OTHER -> word
             IN s' = [s EXCEPT !.pc = "bound", !.actual = Bind(p) \cup (IF s.replace THEN {} ELSE Bind(C))]

Sweep == /\ s.pc = "bound"
         /\ s' = [s EXCEPT !.pc = "next", !.unknown = @ /\ s.lost]
Follow == /\ s.pc = "next"
          /\ \E keep \in BOOLEAN : s' = [s EXCEPT !.pc = "done", !.keep = keep,
               !.predicted = IF keep THEN s.stale ELSE {}, !.wild = keep /\ s.unknown,
               !.actual = IF keep THEN @ ELSE {}]
Work == Retire \/ Lookup \/ PredictSlot \/ Capture \/ Reload \/ Replay \/ Sweep \/ Follow
Next == Work \/ (Terminal /\ UNCHANGED s)
Spec == Init /\ [][Next]_s /\ WF_s(Work)
Progress == <>Terminal
Immediate == s.pc = "bound" => s.wild \/ Covers(s.predicted,s.actual)
Conservative == (Unknown /\ s.pc = "capture") => s.wild
Retained == (Terminal /\ s.keep) => s.wild \/ Covers(s.predicted,s.actual)
ReadEntry == (s.pc = "bound" /\ ValidEntry /\ ~Unknown) => s.read
ReachDirect == ~(s.pc = "bound" /\ s.kind = "Direct" /\ s.moved /\ ~s.wild /\ s.actual = Bind(A))
ReachIndirect == ~(s.pc = "bound" /\ s.kind = "Indirect" /\ s.overlaid /\ ~s.wild /\ s.actual = Bind(B))
ReachDrain == ~(s.pc = "bound" /\ s.kind = "Indirect" /\ s.initial = "writer" /\ ~s.wild /\ s.actual = Bind(B))
ReachUnknown == ~(Terminal /\ s.keep /\ s.replace /\ s.wild /\ s.kind = "UnknownEntry" /\ s.actual # {})
ReachRetain == ~(Terminal /\ s.keep /\ s.kind = "Sibling" /\ ~s.wild /\ s.actual = Bind(A))
ReachOverflow == ~(Terminal /\ s.keep /\ ~s.replace /\ s.wild /\ s.kind = "Direct")
ReachClear == ~(Terminal /\ ~s.keep /\ s.kind = "UnknownRoot" /\ ~s.wild /\ s.actual = {})
=============================================================================
