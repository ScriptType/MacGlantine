\* SPDX-License-Identifier: GPL-3.0-or-later
\* Returning a page must retire its reader marks without allowing an old reader to mark the new allocation.
---- MODULE ReaderLifetime ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS R, MaxN, MaxUse, MaxTell, MaxRead, Bad
VARIABLES use, mark, settled, cnt, late, n, gpu, ot, told, rd, nt, nr, err
vars == <<use, mark, settled, cnt, late, n, gpu, ot, told, rd, nt, nr, err>>
Bd(b) == b \in Bad
Max(a, b) == IF a > b THEN a ELSE b
Idle == [pc |-> "idle", u |-> 0, goal |-> 0, c |-> 0, to |-> 0]
Init == use = 1 /\ mark = FALSE /\ settled = FALSE /\ cnt = 0 /\ late = FALSE /\ n = 0 /\ gpu = 0 /\ ot = 0 /\ told = 0 /\ rd = [r \in R |-> Idle] /\ nt = 0 /\ nr = 0 /\ err = FALSE
Write == n < MaxN /\ n' = n + 1 /\ ot' = (IF mark THEN n + 1 ELSE ot) /\ UNCHANGED <<use, mark, settled, cnt, late, gpu, told, rd, nt, nr, err>>
Chip == gpu < n /\ gpu' = gpu + 1 /\ UNCHANGED <<use, mark, settled, cnt, late, n, ot, told, rd, nt, nr, err>>
Tell == nt < MaxTell /\ told < n /\ (gpu >= n \/ (~mark /\ gpu >= ot)) /\ told' = n /\ nt' = nt + 1 /\ UNCHANGED <<use, mark, settled, cnt, late, n, gpu, ot, rd, nr, err>>
Give == use < MaxUse /\ ~late /\ use' = use + 1 /\ cnt' = cnt + 1 /\ (IF Bd("give-late") THEN late' = TRUE /\ UNCHANGED <<mark, settled>> ELSE late' = FALSE /\ mark' = FALSE /\ settled' = (settled /\ Bd("one-mark")))
        /\ ot' = (IF Bd("sign-back") THEN 0 ELSE ot) /\ UNCHANGED <<n, gpu, told, rd, nt, nr, err>>
Late == late /\ late' = FALSE /\ mark' = FALSE /\ settled' = FALSE /\ UNCHANGED <<use, cnt, n, gpu, ot, told, rd, nt, nr, err>>
Go(r, x) == rd' = [rd EXCEPT ![r] = x]
At(r, p) == rd[r].pc = p
Rest == UNCHANGED <<use, cnt, late, n, gpu, told, nt>>
Begin(r) == At(r, "idle") /\ nr < MaxRead /\ nr' = nr + 1 /\ Go(r, [Idle EXCEPT !.pc = IF settled THEN "read" ELSE "mark", !.u = use, !.goal = told]) /\ UNCHANGED <<mark, settled, ot, err>> /\ Rest
Mark(r) == At(r, "mark") /\ mark' = TRUE /\ Go(r, [rd[r] EXCEPT !.pc = "raise", !.c = cnt]) /\ UNCHANGED <<settled, ot, nr, err>> /\ Rest
Raise(r) == At(r, "raise") /\ ot' = Max(ot, n) /\ Go(r, [rd[r] EXCEPT !.pc = "ask"]) /\ UNCHANGED <<mark, settled, nr, err>> /\ Rest
Ask(r) == At(r, "ask") /\ Go(r, [rd[r] EXCEPT !.pc = "wait", !.to = told]) /\ UNCHANGED <<mark, settled, ot, nr, err>> /\ Rest
Wait(r) == At(r, "wait") /\ gpu >= rd[r].to /\ Go(r, [rd[r] EXCEPT !.pc = "settle"]) /\ UNCHANGED <<mark, settled, ot, nr, err>> /\ Rest
Same(r) == rd[r].c = cnt \/ Bd("settle-blind")
Settle(r) == At(r, "settle") /\ (IF Bd("settle-open") THEN settled' = settled /\ Go(r, [rd[r] EXCEPT !.pc = IF Same(r) THEN "settle2" ELSE "read"]) ELSE settled' = (settled \/ Same(r)) /\ Go(r, [rd[r] EXCEPT !.pc = "read"])) /\ UNCHANGED <<mark, ot, nr, err>> /\ Rest
Settle2(r) == At(r, "settle2") /\ settled' = TRUE /\ Go(r, [rd[r] EXCEPT !.pc = "read"]) /\ UNCHANGED <<mark, ot, nr, err>> /\ Rest
Read(r) == At(r, "read") /\ err' = (err \/ (rd[r].u = use /\ gpu < rd[r].goal)) /\ Go(r, Idle) /\ UNCHANGED <<mark, settled, ot, nr>> /\ Rest
Next == Write \/ Chip \/ Tell \/ Give \/ Late \/ (\E r \in R : Begin(r) \/ Mark(r) \/ Raise(r) \/ Ask(r) \/ Wait(r) \/ Settle(r) \/ Settle2(r) \/ Read(r))
Spec == Init /\ [][Next]_vars
Good == ~err
SeenEarly == ~(use = 2 /\ told > gpu)
SeenSettled == ~(use = 2 /\ settled /\ ~late)
===============================================================================
