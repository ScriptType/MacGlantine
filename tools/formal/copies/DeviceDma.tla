\* SPDX-License-Identifier: GPL-3.0-or-later
\* Distinguish immediate source sampling from a later device read, and leave no pending write after refusal.
---- MODULE DeviceDma ----

EXTENDS Naturals
CONSTANTS Mode, Bad, Witness
VARIABLE t
Hot == {"memory","sourceWindow","aliasWindow","targetWindow","buffer","image","debt"}
Cold == {"targetBuffer","targetImage","targetDebt","targetNote"}
Shapes == {"split","overlap","unaligned","demoted","held","odd","disabled","aliasT","noSlice","idle"}
Origins == IF Mode = "refusal" THEN Hot \cup Cold \cup Shapes ELSE Hot
Init == \E k \in Origins :
  t = [k |-> k, pc |-> "check", why |-> "", map |-> "same",
       s |-> IF k \in {"sourceWindow","aliasWindow","buffer","image","debt"} THEN 0 ELSE 1,
       buf |-> IF k = "buffer" THEN 1 ELSE 0, other |-> IF k \in {"image","debt"} THEN 1 ELSE 0,
       d |-> IF k \in Cold \cup {"targetWindow"} THEN 0 ELSE 2,
       sa |-> 1, db |-> 2, take |-> 0, snap |-> 0, route |-> "",
       prior |-> k \in {"sourceWindow","aliasWindow","targetWindow"}, draw |-> k \in Hot,
       stores |-> {}, tried |-> {}, delayed |-> {}, a |-> FALSE, b |-> FALSE,
       stamped |-> {}, ack |-> FALSE, pend |-> {}, queue |-> FALSE, ran |-> FALSE,
       emits |-> 0, stale |-> FALSE, told |-> "", closed |-> FALSE,
       read |-> "", next |-> "", caught |-> FALSE, after |-> {},
       owed |-> k = "targetDebt", second |-> 0, err |-> ""]

PendingS == t.prior /\ t.k \in {"sourceWindow","aliasWindow"}
PendingT == t.prior /\ t.k = "targetWindow"
Prior == t.prior /\ t' = [t EXCEPT !.prior = FALSE,
           !.s = IF PendingS THEN 1 ELSE @, !.d = IF PendingT THEN 2 ELSE @]
Draw == t.draw /\ ~PendingT /\ t' = [t EXCEPT !.draw = FALSE,
          !.err = IF t.d # 2 THEN "draw" ELSE @]

Busy(x) == IF x = "a" THEN PendingS \/ (t.a /\ t.ack /\ ~t.ran)
           ELSE t.draw \/ PendingT \/ t.next = "chain" \/ (t.b /\ t.ack /\ ~t.ran)
Try == t.queue /\ \E x \in {"a","b"} \ (t.stores \cup t.tried) :
       Busy(x) /\ t' = [t EXCEPT !.tried = @ \cup {x}]
Store == t.read = "" /\ \E x \in {"a","b"} \ t.stores : ~Busy(x) /\
         t' = [t EXCEPT !.stores = @ \cup {x}, !.delayed = @ \cup (t.tried \cap {x}),
                !.s = IF x = "a" THEN 3 ELSE @, !.sa = IF x = "a" THEN 3 ELSE @,
                !.d = IF x = "b" THEN 4 ELSE @, !.db = IF x = "b" THEN 4 ELSE @,
                !.after = IF t.told # "" THEN @ \cup {x} ELSE @,
                !.owed = @ /\ x # "b", !.stale = @ \/ x = "b"]
Go(p) == [t EXCEPT !.pc = p]
Reject(reason) == [Go("legacy") EXCEPT !.why = reason]
Check == t.pc = "check" /\ (t.k \in Hot \/ (Bad = "over" /\ t.k = "targetDebt")) /\ t' = Go("src")
Shape == t.pc = "check" /\ t.k \in Shapes /\ t' = Reject(t.k)
TargetNo == t.pc = "check" /\ t.k \in Cold /\ t' = Reject(t.k)

Foreign == t.k \in {"buffer","image","debt"} /\ t.sa = 1
Repaired == IF ~Foreign THEN t.s ELSE IF t.k = "buffer" THEN t.buf ELSE t.other
Stage == t.pc = "src" /\ (~PendingS \/ Bad = "hot-stage" \/ (Bad = "one-name" /\ t.k = "aliasWindow")) /\ ~Foreign /\
         t' = [Go("dst") EXCEPT !.route = "stage", !.snap = t.s, !.take = t.sa]
Window == t.pc = "src" /\ PendingS /\ t' = [Go("dst") EXCEPT
          !.route = "window", !.a = Bad # "no-src", !.stamped = {"a"}]
Buffer == t.pc = "src" /\ Foreign /\ t' = [Go("dst") EXCEPT !.route = "buffer",
          !.snap = IF Bad = "foreign" THEN t.buf ELSE Repaired, !.take = t.sa]
SourceMiss == t.pc = "src" /\ Mode = "refusal" /\ PendingS /\
              t' = [Reject("armA") EXCEPT !.stamped = {"a"}]
BufferMiss == t.pc = "src" /\ Mode = "refusal" /\ Foreign /\ t' = Reject("noBuffer")
TargetMiss == t.pc = "dst" /\ Mode = "refusal" /\ \E why \in {"bookB","armB"} :
              t' = [Reject(why) EXCEPT !.stamped = IF why = "armB" THEN @ \cup {"b"} ELSE @,
                     !.pend = IF Bad = "leak" THEN {"primary"} ELSE @]
Names == {"primary","alias"}
Target == t.pc = "dst" /\ t' = [Go("validate") EXCEPT !.b = Bad # "no-dst",
          !.stamped = @ \cup {"b"}, !.pend = IF Bad = "premature" THEN Names ELSE @]

Remap == Mode = "remap" /\ t.map = "same" /\
         (t.pc \in {"src","dst","validate"} \/ (Bad = "gap" /\ t.pc = "emit")) /\
         \E x \in {"a","b"} : (IF x = "a" THEN ~PendingS ELSE ~t.draw /\ ~PendingT) /\
         t' = [t EXCEPT !.map = x, !.s = IF x = "a" THEN 5 ELSE @,
             !.sa = IF x = "a" THEN 5 ELSE @, !.d = IF x = "b" THEN 6 ELSE @,
             !.db = IF x = "b" THEN 6 ELSE @]
Changed == t.pc = "validate" /\ t.map # "same" /\ t' = Reject("version")
Validate == t.pc = "validate" /\ (t.map = "same" \/ Bad = "version") /\ t' = Go("publish")
Publish == t.pc = "publish" /\ t' = [Go("ack") EXCEPT
           !.pend = IF Bad = "alias" THEN {"primary"} ELSE Names]
Ack == t.pc = "ack" /\ t' = [Go("record") EXCEPT !.ack = Bad # "ack",
       !.emits = IF Bad = "early" THEN 1 ELSE 0]
Expected == IF t.route = "window" THEN t.sa ELSE t.take
Record == t.pc = "record" /\ t' = [Go("emit") EXCEPT !.queue = TRUE,
          !.take = Expected, !.db = Expected]
Emit == t.pc = "emit" /\ t' = [Go("fence") EXCEPT !.stale = @ \/ Bad # "lost",
        !.emits = CASE Bad = "lost" -> 0 [] Bad = "twice" -> 2 [] OTHER -> @ + 1]

Actual == IF t.route = "window" THEN t.s ELSE t.snap
Chip == t.queue /\ t.pc # "emit" /\ ~t.ran /\ (~t.draw \/ Bad = "draw") /\ (~t.prior \/ Bad = "prior") /\
        t' = [t EXCEPT !.ran = TRUE, !.d = Actual, !.pend = {},
               !.err = IF Actual # t.take THEN "src" ELSE IF t.db # Actual THEN "dst" ELSE @]

Land == t.owed /\ t' = [t EXCEPT !.owed = FALSE, !.d = 2,
        !.err = IF t.ran /\ t.db # 2 THEN "late" ELSE @]

Fallback == t.pc = "legacy" /\ ~t.prior /\ (~t.draw \/ (Bad = "half" /\ t.why = "armB" /\ t.a)) /\
            t' = [Go("fence") EXCEPT !.owed = FALSE, !.take = Repaired, !.d = Repaired, !.db = t.sa,
                   !.emits = 1, !.stale = TRUE, !.err = IF Repaired # t.sa THEN "legacy" ELSE @]

Behind == Mode = "legacy" /\ t.pc = "fence" /\ t.queue /\ t.next = "" /\
          \E x \in {"read","replace"} : t' = [t EXCEPT !.next = x, !.caught = ~t.ran]
Capture == t.next = "read" /\ ("alias" \notin t.pend \/ Bad = "unsafe") /\
           t' = [t EXCEPT !.next = "done", !.err = IF t.d # t.db THEN "legacy" ELSE @]
Mirror == t.next = "replace" /\ (t.ran \/ Bad = "blind") /\
          t' = [t EXCEPT !.next = "done", !.d = 7, !.db = 7]

Chain == Mode = "pair" /\ t.pc = "fence" /\ t.next = "" /\
         t' = [t EXCEPT !.next = "chain", !.second = t.db, !.caught = ~t.ran]
Consume == t.next = "chain" /\ (t.ran \/ Bad = "ahead") /\
           t' = [t EXCEPT !.next = "done", !.err = IF t.d # t.second THEN "chain" ELSE @]
Fence == t.pc = "fence" /\ (Mode \notin {"legacy","pair"} \/ t.next = "done") /\ t' = Go("tell")
Close == t.pc = "tell" /\ t.queue /\ ~t.ran /\ ~t.closed /\ t' = [t EXCEPT !.closed = TRUE]
Tell == t.pc = "tell" /\ (~t.queue \/ t.ran \/ t.closed \/ Bad = "done") /\
        t' = [Go("read") EXCEPT !.told = IF t.queue /\ ~t.ran THEN "early" ELSE "late"]
Read == t.pc = "read" /\ \E addr \in {"cpu","primary","alias","view"} :
        (CASE addr = "cpu" -> ~t.closed \/ t.ran [] addr = "view" -> ~t.queue \/ t.ran
          [] OTHER -> addr \notin t.pend) /\
        LET seen == IF addr = "view" /\ ~t.stale THEN 2 ELSE t.d IN
        t' = [Go("end") EXCEPT !.read = addr, !.err = IF seen # t.db THEN "read" ELSE @]
Finish == t.pc = "end" /\ (~t.queue \/ t.ran) /\ ~t.draw /\ ~t.prior /\ UNCHANGED t
Next == Prior \/ Draw \/ Try \/ Store \/ Check \/ Shape \/ TargetNo \/ Stage \/ Window \/ Buffer \/ SourceMiss \/ BufferMiss \/ TargetMiss \/ Target \/ Remap \/ Changed \/ Validate \/ Publish \/ Ack \/ Record \/ Emit \/ Chip \/ Land \/ Fallback \/ Behind \/ Capture \/ Mirror \/ Chain \/ Consume \/ Fence \/ Close \/ Tell \/ Read \/ Finish
Spec == Init /\ [][Next]_t
Order == (t.emits > 0 /\ t.why = "") => t.queue
OneEmit == t.pc \in {"fence","tell","read","end"} => t.emits = 1 /\ t.stale
NoHalf == t.why # "" => ~t.queue /\ t.pend = {} /\ (t.pc = "legacy" => t.emits = 0)
CorrectSource == t.err # "src"
CorrectTarget == t.err # "dst"
OldRead == t.err # "draw"
DoneRead == t.err # "read"
LegacyRead == t.err # "legacy"
NoLate == t.err # "late"
Chained == t.err # "chain"
Mapped == t.queue => t.map = "same"
Protected == t.queue => (t.route = "window" => t.a) /\ t.b /\ t.ack /\ t.k \in Hot

SeenRefused == ~(t.pc = "end" /\ t.why = Witness /\ t.emits = 1 /\ ~t.queue /\
                 (Witness \in {"armB","bookB"} => t.a))
SeenRemap == ~(t.pc = "end" /\ t.why = "version" /\ t.map = Witness /\ t.a /\ t.b)
SeenQueued == ~(t.pc = "fence" /\ t.k = Witness /\ t.queue /\ ~t.ran /\ t.draw /\
                (t.k \in {"sourceWindow","aliasWindow","targetWindow"} => t.prior) /\
                (t.k \in {"buffer","image","debt"} => t.route = "buffer"))
SeenEarly == ~(t.pc = "end" /\ t.read = Witness /\ t.told = "early" /\ t.ran /\ t.closed)
SeenStores == ~(t.pc = "end" /\ t.delayed = {"a","b"} /\ t.db = 4 /\ t.s = 3)
SeenBefore == ~(t.pc = "end" /\ t.take = 3 /\ t.db = 3 /\ t.stores = {"a","b"} /\ t.route = "stage")
SeenSnap == ~(t.pc = "end" /\ t.route = "stage" /\ t.take = 1 /\ t.s = 3 /\ t.db = 1)
SeenAfter == ~(t.pc = "end" /\ t.after = {"a","b"} /\ t.db = 4 /\ t.s = 3)
SeenPair == ~(t.pc = "end" /\ t.caught /\ t.next = "done" /\ t.second = 1)
SeenBehind == ~(t.pc = "end" /\ t.caught /\ t.next = "done" /\ t.db = (IF Witness = "read" THEN 1 ELSE 7))
===============================================================================
