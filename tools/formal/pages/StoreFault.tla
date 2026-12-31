\* SPDX-License-Identifier: GPL-3.0-or-later
\* A faulting store may take over bytes only after reconciling outstanding saves and page protection.
---- MODULE StoreFault ----

EXTENDS WholePage
Hand(t) == /\ th[t].st = "want" /\ (rec.k = "idle" \/ ("hand-unlocked" \in Bad /\ rec.ph \in {"acc", "read"}))
           /\ lk = 0 /\ fo = {} /\ LET p == PG(th[t].x) IN
              /\ page[p] = "closed" /\ Stripe(p)
              /\ LET Has(x) == hold[x] \cup (IF sh[x] # 0 THEN {sh[x]} ELSE {})
                     h0 == [x \in X |-> IF PG(x) = p THEN Eff(x) ELSE hold[x]]
                     givers(x) == h0[x] \cap (IF "one" \in Opt THEN {1} ELSE Views)
                     T == {x \in B(p) : 0 \notin h0[x] /\ givers(x) # {} /\ (~In(QN, due[x]) \/ "hand-report" \in Bad)}
                     h1 == [x \in X |-> IF x \in T THEN h0[x] \cup {0} ELSE h0[x]]
                     d == [x \in X |-> IF x \in T /\ "hand-keeps-due" \notin Bad THEN <<>> ELSE due[x]]
                     may == \A x \in B(p) : (0 \in h1[x] /\ d[x] = <<>>) \/ (QN \in h1[x] /\ \A i \in 1..Len(d[x]) : d[x][i] = QN)
                     go == may \/ "hand-all" \in Bad
                     h == IF go THEN [x \in X |-> IF PG(x) # p THEN h1[x] ELSE IF may THEN Struck(h1, p)[x] ELSE {0}] ELSE h1 IN
                 /\ T # {}
                 /\ mem' = [x \in X |-> IF x \in T THEN px[CHOOSE v \in givers(x) : TRUE][x] ELSE mem[x]]
                 /\ hold' = h /\ due' = d /\ bit' = [x \in X |-> bit[x] /\ PG(x) # p] /\ sh' = [x \in X |-> IF PG(x) = p THEN 0 ELSE sh[x]]
                 /\ stale' = [v \in Views |-> stale[v] \/ \E x \in X : v \in Has(x) /\ v \notin h[x]] /\ alone' = [v \in Views |-> alone[v] /\ \A x \in X : h[x] = {v}]
                 /\ wh' = [q \in Pages |-> IF wh[q] # 0 /\ \E x \in B(q) : wh[q] \in Has(x) /\ wh[q] \notin h[x] THEN 0 ELSE wh[q]]
                 /\ word' = [word EXCEPT ![p] = IF Plain(h, d, p) THEN 0 ELSE GEN]
                 /\ cnt' = (IF go THEN [v \in Views |-> [cnt[v] EXCEPT ![p] = FALSE]] ELSE cnt)
                 /\ sv' = (IF go /\ "debt-later" \notin Opt THEN [sv EXCEPT ![SV] = [x \in X |-> IF PG(x) = p /\ ~In(SV, d[x]) THEN -1 ELSE @[x]]] ELSE sv)
                 /\ Flag(IF \E x \in T : In(QN, due[x]) THEN "early" ELSE "")
           /\ UNCHANGED <<px, truth, page, lk, fo, rec, th, nop, nst, nf, kn>>
NextH == Next \/ \E t \in Threads : Hand(t)
SpecH == Init /\ [][NextH]_vars

NotEarly == err # "early"
SeenHandSave == ~(\E x \in X : sv[SV][x] # -1 /\ hold[x] = {0} /\ due[x] = <<>> /\ page[PG(x)] = "closed" /\ ~cnt[1][PG(x)] /\ ~cnt[2][PG(x)])
SeenHandOther == ~(\E x, y \in X : PG(x) = PG(y) /\ 0 \in hold[x] /\ 1 \in hold[x] /\ hold[y] = {2} /\ page[PG(x)] = "closed" /\ mem[x] > 1 /\ rec.k = "idle")
SeenHandReport == ~(\E x, y \in X : PG(x) = PG(y) /\ page[PG(x)] = "open" /\ due[x] = <<QN>> /\ mem[y] > 1 /\ nst = 0)
=============================================================================
