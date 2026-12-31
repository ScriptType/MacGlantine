\* SPDX-License-Identifier: GPL-3.0-or-later
\* A delayed report must respect intervening command-stream stores to the count and timestamp separately.
---- MODULE ReportStores ----

EXTENDS Naturals, Sequences
CONSTANTS Drop, Name, Size, Part, Land, Deliver, Now, Form, Look, Overlay, Exempt, Max
VARIABLE t
W == {1,2}
Z == [w \in W |-> 0]
Init == t = [n |-> 0, ram |-> Z, want |-> Z, of |-> Z, b |-> Z, st |-> {}, line |-> <<>>, name |-> 0, ch |-> {}, s |-> 0, cur |-> [id |-> 0, ws |-> {}], f |-> 0, lk |-> {},
             part |-> {}, turn |-> Z, old |-> FALSE, miss |-> FALSE, missold |-> FALSE, seen |-> {}]
Can == t.n < Max /\ t.s = 0
Id == t.n + 1
Put(g, ws, v) == [w \in W |-> IF w \in ws THEN v ELSE g[w]]
See(a, x) == [a EXCEPT !.seen = @ \cup {x}]
Wide(r) == IF Size = "Wide" THEN W ELSE r.ws
Full(r) == r.cut = r.ws
High(xs) == IF xs = {} THEN 0 ELSE CHOOSE x \in xs : \A y \in xs : y <= x

DropAt(a, ws) ==
  LET hit(r) == r.k = "r" /\ (IF Drop = "All" THEN r.id \in a.ch ELSE r.id = a.name) /\ Wide(r) \cap ws # {}
      new == [i \in 1..Len(a.line) |-> IF hit(a.line[i]) THEN [a.line[i] EXCEPT !.cut = IF Part = "Whole" THEN a.line[i].ws ELSE @ \cup (ws \cap a.line[i].ws), !.o = @ \/ a.line[i].id # a.name] ELSE a.line[i]]
      gone == {new[i].id : i \in {j \in 1..Len(new) : new[j].k = "r" /\ Full(new[j])}}
      left == {x \in a.ch : x \notin gone}
      nm == IF a.name \notin gone THEN a.name ELSE IF Name = "Older" /\ Drop = "All" THEN High(left) ELSE 0
      lose == UNION {{w \in a.line[i].ws \ ws : a.want[w] = a.line[i].id} : i \in {j \in 1..Len(new) : hit(a.line[j]) /\ a.line[j].ws = W}}
  IN [a EXCEPT !.line = new, !.name = nm, !.ch = {x \in @ : x <= nm}, !.part = IF Part = "Whole" THEN @ \cup lose ELSE @,
        !.seen = @ \cup (IF nm # a.name /\ nm # 0 THEN {"left"} ELSE {})]
Tell(a) == LET ws == {w \in W : a.b[w] # 0} IN DropAt([a EXCEPT !.of = [w \in W |-> IF w \in ws THEN a.b[w] ELSE @[w]], !.b = Z], ws)
Touch(ws) == \E i \in 1..Len(t.line) : t.line[i].ws \cap ws # {}

Report == Can /\ \E ws \in {{1},W} :
  LET a == IF Deliver /\ t.b # Z THEN See(Tell(t), "delivered") ELSE t IN
  t' = [a EXCEPT !.n = Id, !.want = Put(@, ws, Id), !.of = Put(@, ws, Id), !.part = @ \ ws,
        !.line = Append(@, [k |-> "r", id |-> Id, ws |-> ws, cut |-> {}, o |-> FALSE]), !.name = Id, !.ch = @ \cup {Id}]
Hold(a, ws) == See([a EXCEPT !.n = Id, !.want = Put(@, ws, Id), !.of = Put(@, ws, Id), !.st = @ \cup {Id}, !.line = Append(@, [k |-> "s", id |-> Id, ws |-> ws, cut |-> {}, o |-> FALSE])], "held")
On(ws, k) == {i \in 1..Len(t.line) : t.line[i].k = k /\ t.line[i].ws \cap ws # {} /\ ~Full(t.line[i])}
Holds(ws) == (Form = "Held" /\ Touch(ws)) \/ (Form = "HeldTwo" /\ (On(ws, "s") # {} \/ \E i \in On(ws, "r") : t.line[i].id # t.name))
Drops == Form \in {"Early","HeldTwo"}
Begin(ws) == IF Holds(ws) THEN Hold(t, ws) ELSE [(IF Drops THEN DropAt(t, ws) ELSE t) EXCEPT !.n = Id, !.s = 1, !.cur = [id |-> Id, ws |-> ws], !.st = @ \cup {Id}]
SOpen == Can /\ \E ws \in {{1},{2},W} : (Form = "Wait" => ~Touch(ws)) /\ t' = Begin(ws)
Bytes(a, ws, v) == [a EXCEPT !.ram = Put(@, ws, v), !.want = Put(@, ws, v), !.turn = Put(@, ws, v), !.part = @ \ ws]
SByte == t.s = 1 /\ t' = Bytes([t EXCEPT !.s = 2], t.cur.ws, t.cur.id)
SEnd == t.s = 2 /\ LET a == [t EXCEPT !.s = 0, !.of = Put(@, t.cur.ws, t.cur.id), !.b = Put(@, t.cur.ws, 0)] IN t' = IF Drops THEN DropAt(a, t.cur.ws) ELSE a
Free == t.name = 0 /\ (Look = "Line" => \A i \in 1..Len(t.line) : t.line[i].k # "s")
Const == Can /\ Free /\ \E ws \in {{1},{2},W} : t' = See(Bytes([t EXCEPT !.n = Id, !.b = Put(@, ws, Id), !.st = @ \cup {Id}], ws, Id), "const")
Flush == t.s = 0 /\ t.b # Z /\ t' = Tell(t)
AtOnce == Now # "No" /\ Can /\ LET a == IF Deliver /\ t.b # Z THEN Tell(t) ELSE t
                                  d == IF Now = "Drops" THEN DropAt(a, {1}) ELSE a IN
  t' = IF Holds({1}) THEN Hold(a, {1}) ELSE See(Bytes([d EXCEPT !.n = Id, !.of = Put(@, {1}, Id), !.st = @ \cup {Id}], {1}, Id), "now")

Hd == Head(t.line)
Pop(a, ws) == [a EXCEPT !.f = 0, !.lk = {}, !.line = Tail(@), !.old = @ \/ \E w \in ws : a.ram[w] > Hd.id, !.ram = Put(@, ws, Hd.id), !.turn = Put(@, Hd.ws, Hd.id),
            !.name = IF @ = Hd.id THEN 0 ELSE @, !.ch = @ \ {Hd.id}, !.miss = @ \/ ws # Hd.ws, !.missold = @ \/ (ws # Hd.ws /\ Hd.o)]
FLook == t.f = 0 /\ t.line # <<>> /\ t' = IF Hd.k = "r" /\ Full(Hd) THEN See(Pop(t, {}), IF Hd.o THEN "dropped older" ELSE "dropped") ELSE [t EXCEPT !.f = 1, !.lk = Hd.ws \ Hd.cut]
FLand == t.f = 1 /\ LET ws == IF Land = "Split" THEN t.lk ELSE Hd.ws \ Hd.cut IN
         t' = See(Pop(t, ws), IF ws = {} THEN "dropped between" ELSE IF t.s # 0 THEN "landed in a store" ELSE "landed")
Work == Report \/ SOpen \/ SByte \/ SEnd \/ Const \/ Flush \/ AtOnce \/ FLook \/ FLand
Done == t.n >= Max /\ t.s = 0 /\ t.line = <<>> /\ t.b = Z
Next == Work \/ (Done /\ UNCHANGED t)
Spec == Init /\ [][Next]_t /\ WF_t(Work)
Progress == <>Done

NoOlder == ~t.old

Final == (t.line = <<>> /\ t.s = 0) => \A w \in W : t.ram[w] = t.want[w] \/ (Exempt /\ w \in t.part)

Number == (t.s = 0 /\ t.b = Z) => t.of = t.want

Found == Drops => \A i \in 1..Len(t.line) : (t.line[i].k = "r" /\ ~Full(t.line[i])) => t.line[i].id \in t.ch

Read(w) == LET h == {i \in 1..Len(t.line) : t.line[i].k = "s" /\ w \in t.line[i].ws} IN IF Overlay /\ h # {} THEN t.line[High(h)].id ELSE t.ram[w]
View == t.s = 0 => \A w \in W : t.want[w] \in t.st => Read(w) = t.want[w]

Turn == t.s = 0 => t.ram = t.turn

Shown == ~t.miss
OlderShown == ~t.missold
Reach == ~(Done /\ {"left","dropped older"} \subseteq t.seen)
ReachIn == ~(Done /\ {"landed in a store","dropped between"} \subseteq t.seen)
ReachBatch == ~(Done /\ {"const","delivered","landed"} \subseteq t.seen)
ReachHeld == ~(Done /\ {"held","const","landed"} \subseteq t.seen)
===============================================================================
