\* SPDX-License-Identifier: GPL-3.0-or-later
\* Ownership follows a backing allocation and offset, not a device address that can be reused.
---- MODULE BackingMap ----

EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS Frames, Addrs, Map0, Views, Cover, Ops, MaxOp, MaxSt, MaxMap, NSave, NoCopy, NoSave, Fix, Bad
VARIABLES st, map, truthF, fen, floor, nop, nst, nmap, err
vars == <<st, map, truthF, fen, floor, nop, nst, nmap, err>>

Edges == {<<v, a>> \in Views \X Addrs : a \in Cover[v]}
SaveN == {<<-1, i>> : i \in 1..NSave}
Mem == <<0, 0>>
None == <<-2, 0>>
IsEdge(h) == h \in Edges
NoSaveRec == [on |-> FALSE, b |-> [f \in Frames |-> -1], via |-> [f \in Frames |-> 0], ok |-> TRUE]
F(m, e) == m[e[2]]
Same(m, e) == IF "edge" \in Fix THEN {e} ELSE {d \in Edges : d[1] = e[1] /\ F(m, d) = F(m, e)}
Max(a, b) == IF a > b THEN a ELSE b
In(s, q) == \E i \in 1..Len(q) : q[i] = s
Pos(s, q) == CHOOSE i \in 1..Len(q) : q[i] = s
Content(t, f, h) == IF h = Mem THEN t.mem[f] ELSE IF IsEdge(h) THEN t.px[h] ELSE IF t.sv[h].ok THEN t.sv[h].b[f] ELSE 0
Unknown(t, h) == h \in SaveN /\ ~t.sv[h].ok

Init == /\ map = Map0 /\ truthF = 0
        /\ st = [hold |-> [f \in Frames |-> {Mem}], due |-> [f \in Frames |-> <<>>], note |-> [f \in Frames |-> None], mem |-> [f \in Frames |-> 1], truth |-> [f \in Frames |-> 1],
                 px |-> [e \in Edges |-> 0], cv |-> [e \in Edges |-> 0], sv |-> [s \in SaveN |-> NoSaveRec]]
        /\ fen = [on |-> FALSE, s |-> {}, n |-> [f \in Frames |-> 0]] /\ floor = [f \in Frames |-> 1] /\ nop = 0 /\ nst = 0 /\ nmap = 0 /\ err = ""
Free(t) == {s \in SaveN : ~t.sv[s].on}

Record(t, D) == LET E == {d \in D : d[2] \in t.hold[d[1]] /\ Mem \notin t.hold[d[1]] /\ t.hold[d[1]] \cap SaveN = {} /\ d[2][1] \notin NoSave}
                    fs == {d[1] : d \in E} IN
  IF E = {} \/ Free(t) = {} THEN t
  ELSE LET s == CHOOSE x \in Free(t) : TRUE  of(f) == (CHOOSE d \in E : d[1] = f)[2] IN
       [t EXCEPT !.sv[s] = [on |-> TRUE, ok |-> TRUE, b |-> [f \in Frames |-> IF f \in fs THEN t.px[of(f)] ELSE -1], via |-> [f \in Frames |-> IF f \in fs THEN of(f)[2] ELSE 0]],
                 !.hold = [f \in Frames |-> IF f \in fs THEN @[f] \cup {s} ELSE @[f]], !.due = [f \in Frames |-> IF f \in fs THEN Append(@[f], s) ELSE @[f]]]

Sources(t, f, e) == {h \in t.hold[f] : h # e /\ ~(IsEdge(h) /\ <<h[1], e[1]>> \in NoCopy) /\ ~Unknown(t, h)}
Move(t, f, e, last) ==
  LET S0 == Sources(t, f, e)
      t1 == IF S0 = {} /\ "f-way" \in Fix /\ \E h \in t.hold[f] : IsEdge(h) THEN Record(t, {<<f, CHOOSE h \in t.hold[f] : IsEdge(h)>>}) ELSE t
      S == Sources(t1, f, e)
      h == IF last /\ \E x \in S : x # Mem THEN CHOOSE x \in S : x # Mem ELSE IF Mem \in S THEN Mem ELSE CHOOSE x \in S : TRUE IN
  IF S = {} THEN IF \E x \in t.hold[f] : Unknown(t, x) THEN [t EXCEPT !.px[e] = 0, !.hold[f] = @ \cup {e}] ELSE t
  ELSE [t1 EXCEPT !.px[e] = Content(t1, f, h), !.hold[f] = @ \cup {e}]
Settle(t, f, last) == IF t.note[f] = None THEN t
  ELSE LET e == t.note[f]  u == Move([t EXCEPT !.hold[f] = @ \ {e}], f, e, last) IN
       [u EXCEPT !.px[e] = IF t.cv[e] # 0 THEN t.cv[e] ELSE @, !.cv[e] = 0, !.hold[f] = {e}, !.note[f] = None]
Take(t, m, e, last) == LET f == F(m, e)  u == Settle(t, f, last) IN
  IF e \in u.hold[f] THEN u ELSE LET w == Move(u, f, e, last) IN IF e \in w.hold[f] THEN [w EXCEPT !.hold[f] = @ \cup Same(m, e)] ELSE w
Over(t, m, e) == LET f == F(m, e) IN
  [t EXCEPT !.truth[f] = @ + 1, !.px[e] = t.truth[f] + 1, !.hold[f] = Same(m, e), !.note[f] = None]
RECURSIVE OverAll(_, _, _, _)
OverAll(t, m, v, A) == IF A = {} THEN t ELSE LET a == CHOOSE x \in A : \A y \in A : x <= y IN OverAll(Over(t, m, <<v, a>>), m, v, A \ {a})
RECURSIVE SettleAll(_, _)
SettleAll(t, R) == IF R = {} THEN t ELSE LET f == CHOOSE x \in R : TRUE IN SettleAll(Settle(t, f, FALSE), R \ {f})
RECURSIVE SaveAll(_, _)
Lack(t) == {f \in Frames : Mem \notin t.hold[f] /\ t.hold[f] \cap SaveN = {} /\ \E h \in t.hold[f] : IsEdge(h) /\ h[1] \notin NoSave}
SaveAll(t, n) == IF n = 0 \/ Lack(t) = {} THEN t ELSE LET f == CHOOSE x \in Lack(t) : TRUE  e == CHOOSE h \in t.hold[f] : IsEdge(h) /\ h[1] \notin NoSave IN SaveAll(Record(t, {<<f, e>>}), n - 1)

Lose(t, f, e) == LET u == IF t.note[f] = e /\ "m-no-settle" \notin Bad THEN Settle(t, f, FALSE) ELSE t IN
  IF e \notin u.hold[f] THEN u
  ELSE IF u.hold[f] # {e} THEN [u EXCEPT !.hold[f] = @ \ {e}]
  ELSE IF "m-save" \in Fix THEN LET w == Record(u, {<<f, e>>}) IN IF w.hold[f] # {e} THEN [w EXCEPT !.hold[f] = @ \ {e}] ELSE w
  ELSE IF "leave" \in Bad THEN [u EXCEPT !.hold[f] = {Mem}] ELSE u
RECURSIVE LoseAll(_, _, _)
LoseAll(t, f, E) == IF E = {} THEN t
  ELSE IF "m-together" \in Bad THEN IF \E e \in E : t.hold[f] = {e} THEN Lose(t, f, CHOOSE e \in E : t.hold[f] = {e}) ELSE [t EXCEPT !.hold[f] = IF @ \ E = {} THEN {Mem} ELSE @ \ E]
  ELSE LET e == CHOOSE x \in E : TRUE IN LoseAll(Lose(t, f, e), f, E \ {e})

Flag(e) == err' = IF err = "" THEN e ELSE err
Blocked(f) == "q-wait" \in Fix /\ \A h \in st.hold[f] : Unknown(st, h)
Can(e) == F(map, e) # 0 /\ ~Blocked(F(map, e))
Room(n) == Cardinality(Free(st)) >= n
Need == IF NoCopy = {} \/ "room-1" \in Bad THEN 1 ELSE 2
Rec(k) == k \in Ops /\ nop < MaxOp /\ nop' = nop + 1 /\ UNCHANGED <<map, truthF, floor, nst, nmap>>
Use == Rec("use") /\ \E e \in Edges, l \in BOOLEAN : Can(e) /\ Room(Need) /\ LET t == Take(st, map, e, l) IN st' = t /\ Flag(IF t.px[e] < st.truth[F(map, e)] THEN "use" ELSE "") /\ UNCHANGED fen
Draw == Rec("draw") /\ \E e \in Edges, hit \in BOOLEAN, l \in BOOLEAN : Can(e) /\ Room(Need) /\
  LET f == F(map, e)  t == Take(st, map, e, l)
      u == IF e \in t.hold[f] THEN [t EXCEPT !.hold[f] = Same(map, e)] ELSE t IN
  /\ st' = IF hit THEN [u EXCEPT !.truth[f] = @ + 1, !.px[e] = t.truth[f] + 1] ELSE u
  /\ Flag(IF t.px[e] < st.truth[f] THEN "use" ELSE "") /\ UNCHANGED fen
Sure == Rec("sure") /\ \E v \in Views : LET A == {a \in Cover[v] : map[a] # 0} IN A # {} /\ st' = OverAll(st, map, v, A) /\ UNCHANGED <<fen, err>>
Clear == Rec("clear") /\ \E e \in Edges, hit \in BOOLEAN : Can(e) /\ Room(Need) /\
  LET f == F(map, e)  t == Settle(st, f, FALSE)  c == t.truth[f] + 1
      u == IF hit THEN [t EXCEPT !.truth[f] = c, !.px[e] = c] ELSE t IN
  /\ st' = IF e \in t.hold[f] THEN [u EXCEPT !.hold[f] = Same(map, e)] ELSE [u EXCEPT !.note[f] = e, !.cv[e] = IF hit THEN c ELSE 0]
  /\ UNCHANGED <<fen, err>>

Dma == Rec("dma") /\ \E e, d \in Edges, l \in BOOLEAN : Can(e) /\ F(map, d) # 0 /\ e # d /\ Room(Need) /\
  LET t == Take(st, map, e, l) IN st' = Over(t, map, d) /\ Flag(IF t.px[e] < st.truth[F(map, e)] THEN "use" ELSE "") /\ UNCHANGED fen
Save == Rec("save") /\ Room(Need) /\ \E v \in Views : LET t == Record(st, {<<F(map, <<v, a>>), <<v, a>>>> : a \in {b \in Cover[v] : map[b] # 0}}) IN t # st /\ st' = t /\ UNCHANGED <<fen, err>>

Query == Rec("query") /\ Room(Need) /\ \E a \in Addrs : map[a] # 0 /\
  LET f == map[a]  s == CHOOSE x \in Free(st) : TRUE  n == st.truth[f] + 1 IN
  /\ st' = [st EXCEPT !.truth[f] = n, !.hold[f] = IF "query-late" \in Bad THEN @ ELSE {s}, !.note[f] = None, !.due[f] = Append(@, s), !.sv[s] = [on |-> TRUE, ok |-> FALSE, b |-> [NoSaveRec.b EXCEPT ![f] = n], via |-> [NoSaveRec.via EXCEPT ![f] = a]]]
  /\ UNCHANGED <<fen, err>>
Known == \E s \in SaveN : st.sv[s].on /\ ~st.sv[s].ok /\ st' = [st EXCEPT !.sv[s].ok = TRUE] /\ UNCHANGED <<map, truthF, fen, floor, nop, nst, nmap, err>>
Fence == Rec("fence") /\ ~fen.on /\ Room(NSave) /\ LET t == SaveAll(SettleAll(st, Frames), NSave) IN st' = t /\ fen' = [on |-> TRUE, s |-> {s \in SaveN : t.sv[s].on}, n |-> t.truth] /\ UNCHANGED err
FenceBusy == Rec("fence") /\ ~fen.on /\ ~Room(NSave) /\ (\A f \in Frames : st.note[f] = None) /\ Lack(st) = {} /\ st' = st /\ fen' = [on |-> TRUE, s |-> {s \in SaveN : st.sv[s].on}, n |-> st.truth] /\ UNCHANGED err

Remap == nmap < MaxMap /\ \E a \in Addrs, g \in Frames \cup {0} : g # map[a] /\ Room(Need) /\
  /\ st' = IF map[a] = 0 THEN st ELSE LoseAll(st, map[a], {e \in Edges : e[2] = a})
  /\ map' = [map EXCEPT ![a] = g] /\ nmap' = nmap + 1 /\ UNCHANGED <<truthF, fen, floor, nop, nst, err>>

Reborn == nmap < MaxMap /\ "reborn" \in Ops /\ \E f \in Frames : (\A a \in Addrs : map[a] # f) /\
  LET n == st.truth[f] + 1  t == [st EXCEPT !.mem[f] = n, !.truth[f] = n] IN
  /\ st' = IF "birth-untold" \in Bad THEN t ELSE [t EXCEPT !.hold[f] = {Mem}, !.due[f] = <<>>, !.note[f] = None]
  /\ floor' = [floor EXCEPT ![f] = n] /\ nmap' = nmap + 1 /\ UNCHANGED <<map, truthF, fen, nop, nst, err>>
Store == nst < MaxSt /\ \E f \in Frames : LET n == st.truth[f] + 1 IN
  /\ st' = [st EXCEPT !.mem[f] = n, !.truth[f] = n, !.hold[f] = {Mem}, !.due[f] = <<>>, !.note[f] = None]
  /\ floor' = [floor EXCEPT ![f] = n] /\ nst' = nst + 1 /\ UNCHANGED <<map, truthF, fen, nop, nmap, err>>

Land == \E s \in SaveN : st.sv[s].on /\ st.sv[s].ok /\
  LET all == {f \in Frames : st.sv[s].b[f] # -1 /\ In(s, st.due[f])}
      may == {f \in all : "land-mapped" \in Bad => map[st.sv[s].via[f]] = f} IN
  \E D \in SUBSET may : (D # {} \/ all = {}) /\ (("part" \notin Ops) => D = may) /\
  LET rest == all \ D
      keep(f) == f \in rest /\ s \in st.hold[f]
      full(f) == f \in D \/ ("credit-all" \in Bad /\ f \in all) IN
  /\ st' = [st EXCEPT !.mem = [f \in Frames |-> IF f \in D THEN st.sv[s].b[f] ELSE @[f]],
                      !.due = [f \in Frames |-> IF f \in D THEN SubSeq(@[f], Pos(s, @[f]) + 1, Len(@[f])) ELSE @[f]],
                      !.hold = [f \in Frames |-> IF s \in @[f] /\ (~keep(f) \/ full(f)) THEN (@[f] \ {s}) \cup (IF full(f) THEN {Mem} ELSE {}) ELSE @[f]],
                      !.sv[s] = IF rest = {} THEN NoSaveRec ELSE [@ EXCEPT !.b = [f \in Frames |-> IF f \in rest THEN @[f] ELSE -1]]]
  /\ fen' = [fen EXCEPT !.s = IF rest = {} THEN @ \ {s} ELSE @]
  /\ Flag(IF \E f \in D : st.sv[s].b[f] < st.mem[f] THEN "back" ELSE "") /\ UNCHANGED <<map, truthF, floor, nop, nst, nmap>>
GhostSave == \E f \in Frames, e \in Edges : F(map, e) # f /\ st.hold[f] = {e} /\ Free(st) # {} /\ e[1] \notin NoSave /\ st' = Record(st, {<<f, e>>}) /\ UNCHANGED <<map, truthF, fen, floor, nop, nst, nmap, err>>
GhostEnd == \E f \in Frames, e \in Edges : F(map, e) # f /\ e \in st.hold[f] /\ st.hold[f] # {e} /\ st' = [st EXCEPT !.hold[f] = @ \ {e}] /\ UNCHANGED <<map, truthF, fen, floor, nop, nst, nmap, err>>
Release == fen.on /\ fen.s = {} /\ Flag(IF \E f \in Frames : st.mem[f] < fen.n[f] THEN "fence" ELSE "") /\ floor' = [f \in Frames |-> Max(floor[f], fen.n[f])]
           /\ fen' = [on |-> FALSE, s |-> {}, n |-> [f \in Frames |-> 0]] /\ UNCHANGED <<st, map, truthF, nop, nst, nmap>>
Go == Land \/ Known \/ Release \/ GhostSave \/ GhostEnd
Next == Go \/ Use \/ Draw \/ Sure \/ Clear \/ Dma \/ Save \/ Query \/ Fence \/ FenceBusy \/ Remap \/ Reborn \/ Store
Spec == Init /\ [][Next]_vars

NoOldUse == err # "use"
NoOldFence == err # "fence"
NeverBack == err # "back"
Kept == \A f \in Frames : st.mem[f] >= floor[f]
I1 == \A f \in Frames : st.note[f] = None => \A h \in st.hold[f] : Unknown(st, h) \/ Content(st, f, h) = st.truth[f]
I2 == \A f \in Frames : st.hold[f] # {}
I5 == (~ENABLED Go) => ~fen.on /\ \A s \in SaveN : ~st.sv[s].on
=============================================================================
