\* SPDX-License-Identifier: GPL-3.0-or-later
\* An internal alias copy must account for overwritten holders without inventing a guest write.
---- MODULE AliasCopy ----

EXTENDS BackingMap
VARIABLES heir, gone
varsJ == <<vars, heir, gone>>
NoEdge == <<0, 0>>
Living(e) == e[1] \notin gone
LosesAll(t, f) == [t EXCEPT !.hold[f] = {Mem}, !.truth[f] = t.mem[f], !.due[f] = <<>>]
Over1(t, f, d) == IF d \notin t.hold[f] THEN t ELSE IF t.hold[f] # {d} THEN [t EXCEPT !.hold[f] = @ \ {d}] ELSE IF "target-stays" \in Bad THEN t ELSE LosesAll(t, f)
RECURSIVE JoinAll(_, _, _, _, _)
JoinAll(t, v, w, named, A) == IF A = {} THEN t ELSE LET a == CHOOSE x \in A : TRUE  f == map[a]  e == <<v, a>>  d == <<w, a>>
    held == e \in t.hold[f]
    u == IF named /\ held THEN [t EXCEPT !.hold[f] = @ \cup {d}] ELSE Over1(t, f, d) IN
  JoinAll([u EXCEPT !.px[d] = t.px[e]], v, w, named, A \ {a})
RECURSIVE DropAll(_, _, _)
DropAll(t, w, A) == IF A = {} THEN t ELSE LET a == CHOOSE x \in A : TRUE IN DropAll(Over1(t, map[a], <<w, a>>), w, A \ {a})
Both(v, w) == {a \in Cover[v] \cap Cover[w] : map[a] # 0}
Join == Rec("join") /\ UNCHANGED <<fen, err, gone>> /\ \E v, w \in Views \ gone, named \in BOOLEAN : v # w /\ Both(v, w) # {} /\
  LET t == JoinAll(st, v, w, named, Both(v, w))
      u == IF ~named /\ "all-dropped" \in Bad THEN DropAll(t, w, {a \in Cover[w] : map[a] # 0}) ELSE t IN
  /\ st' = u
  /\ heir' = [e \in Edges |-> IF e[1] = v /\ e[2] \in Both(v, w) THEN IF ~named /\ e \in st.hold[map[e[2]]] THEN <<w, e[2]>> ELSE NoEdge ELSE IF e[1] = w \/ heir[e][1] = w THEN NoEdge ELSE heir[e]]
RECURSIVE LeaveAll(_, _)
LeaveAll(t, E) == IF E = {} THEN t ELSE LET e == CHOOSE x \in E : TRUE  f == F(map, e)  d == heir[e] IN
  LeaveAll(IF e \notin t.hold[f] THEN t
           ELSE IF t.hold[f] # {e} THEN [t EXCEPT !.hold[f] = @ \ {e}]
           ELSE LET s == Record(t, {<<f, e>>}) IN IF s.hold[f] # {e} THEN [s EXCEPT !.hold[f] = @ \ {e}]
           ELSE IF d # NoEdge /\ Living(d) /\ F(map, d) = f THEN IF "no-heir" \in Bad THEN [t EXCEPT !.hold[f] = {Mem}, !.due[f] = <<>>] ELSE [t EXCEPT !.hold[f] = {d}]
           ELSE LosesAll(t, f), E \ {e})
LeaveJ == Rec("goes") /\ (\A x \in Views : x \in NoSave \/ Room(1)) /\ UNCHANGED <<fen, err>> /\ \E v \in Views \ gone :
  st' = LeaveAll(st, {e \in Edges : e[1] = v /\ F(map, e) # 0}) /\ gone' = gone \cup {v} /\ heir' = [e \in Edges |-> IF e[1] = v \/ heir[e][1] = v THEN NoEdge ELSE heir[e]]

Quiet == \A e \in Edges : e[1] \in gone => (st'.px[e] = st.px[e] /\ (e \in st'.hold[F(map, e)] => e \in st.hold[F(map, e)]))
Others == (Use \/ Draw \/ Sure \/ Save \/ Store \/ Land) /\ Quiet /\ UNCHANGED gone
          /\ heir' = [e \in Edges |-> IF heir[e] # NoEdge /\ "heir-always" \notin Bad /\ (st'.px[e] # st.px[e] \/ st'.px[heir[e]] # st.px[heir[e]]) THEN NoEdge ELSE heir[e]]
SpecJ == Init /\ heir = [e \in Edges |-> NoEdge] /\ gone = {} /\ [][Join \/ LeaveJ \/ Others]_varsJ
NeverEmpty == \A f \in Frames : st.hold[f] # {}

KeepsFar == \A f \in Frames : (\A a \in Addrs : map[a] = f => a \notin Cover[1]) => st.truth[f] >= Max(floor[f], IF nop > 0 /\ \E e \in Edges : F(map, e) = f /\ Living(e) THEN CHOOSE n \in {st.px[e] : e \in {x \in Edges : F(map, x) = f}} : \A e \in Edges : F(map, e) = f => st.px[e] <= n ELSE 0)
SeenLoss == ~(\E f \in Frames : st.hold[f] = {Mem} /\ nop > 1 /\ \E e \in Edges : F(map, e) = f /\ st.px[e] > st.truth[f])
SeenHeir == ~(gone # {} /\ \E f \in Frames, e \in Edges : Living(e) /\ st.hold[f] = {e} /\ nop = 3 /\ st.mem[f] < st.truth[f])
=============================================================================
