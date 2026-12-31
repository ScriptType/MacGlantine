\* SPDX-License-Identifier: GPL-3.0-or-later
\* Mapping changes must not reopen a page still needed by a live view, retired view or save.
---- MODULE PageClosure ----

EXTENDS RetiredView
VARIABLE cr
varsC == <<vars, cr>>
Live(t, f) == \E e \in Edges : e \in t.hold[f] /\ e[1] \notin t.gone
Owed(t, f) == (\E s \in SaveN : t.sv[s].on /\ t.sv[s].b[f] # -1 /\ "no-ticket-debt" \notin Bad) \/ (\E e \in Edges : e \in t.hold[f] /\ e[1] \in t.gone /\ "retired-no-debt" \notin Bad)
Closed(t, c, f) == c[f] # 0 \/ Owed(t, f)
Shows(m, f) == {a \in Addrs : m[a] = f}
Steps1 == Land \/ Release \/ GhostSave \/ GhostEnd \/ Use \/ Draw \/ Sure \/ Retire \/ Save \/ Fence \/ FenceBusy
Count1 == cr' = [f \in Frames |-> IF ~Live(st', f) THEN 0 ELSE IF cr[f] # 0 THEN cr[f] ELSE IF \E e \in Edges : e \in st'.hold[f] /\ e \notin st.hold[f] /\ F(map, e) = f THEN (CHOOSE e \in Edges : e \in st'.hold[f] /\ e \notin st.hold[f] /\ F(map, e) = f)[2] ELSE 0]
RemapC == Remap /\ cr' = [f \in Frames |-> IF cr[f] = 0 \/ (map'[cr[f]] = f) THEN (IF Live(st', f) THEN cr[f] ELSE 0)
                          ELSE IF Live(st', f) /\ Shows(map', f) # {} /\ "alias-dropped" \notin Bad THEN CHOOSE a \in Shows(map', f) : TRUE ELSE 0]
StoreC == Store /\ (\A f \in Frames : st'.mem[f] # st.mem[f] => Closed(st, cr, f)) /\ cr' = [f \in Frames |-> IF Live(st', f) THEN cr[f] ELSE 0]
StoreOpen == nst < MaxSt /\ \E f \in Frames : ~Closed(st, cr, f) /\ LET n == st.truth[f] + 1 IN
             st' = [st EXCEPT !.mem[f] = n, !.truth[f] = n] /\ floor' = [floor EXCEPT ![f] = n] /\ nst' = nst + 1 /\ UNCHANGED <<map, truthF, fen, nop, nmap, err, cr>>
RebornC == Reborn /\ cr' = [f \in Frames |-> IF Live(st', f) THEN cr[f] ELSE 0]
NextC == (Steps1 /\ Count1) \/ RemapC \/ StoreC \/ StoreOpen \/ RebornC
SpecC == Init /\ cr = [f \in Frames |-> 0] /\ [][NextC]_varsC
OpenPlain == \A f \in Frames : ~Closed(st, cr, f) => st.hold[f] = {Mem} /\ st.due[f] = <<>>
SeenBack == ~(nmap > 1 /\ \E s \in SaveN, f \in Frames : st.sv[s].on /\ In(s, st.due[f]) /\ map = Map0 /\ nst > 0)
SeenPassed == ~(\E f \in Frames : cr[f] # 0 /\ nmap > 0 /\ Map0[cr[f]] = f /\ \E a \in Addrs : Map0[a] = f /\ map[a] # f)
SeenOpen == ~(nst > 0 /\ nmap > 0 /\ \E f \in Frames : ~Closed(st, cr, f) /\ st.mem[f] > 2)
=============================================================================
