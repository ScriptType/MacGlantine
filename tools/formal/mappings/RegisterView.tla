\* SPDX-License-Identifier: GPL-3.0-or-later
\* A view registered during a remap must not keep an address that is already leaving.
---- MODULE RegisterView ----

EXTENDS Integers, TLC
CONSTANTS MaxCh, Bad
VARIABLES table, list, inn, going, num, u, uv, w, e, ev, en, el, nch
vars == <<table, list, inn, going, num, u, uv, w, e, ev, en, el, nch>>
Bd(x) == x \in Bad
Init == table \in {0, 1} /\ list = 0 /\ inn = FALSE /\ going = FALSE /\ num = 0 /\ u = "idle" /\ uv = 0 /\ w = 0 /\ e = "start" /\ ev = 0 /\ en = 0 /\ el = FALSE /\ nch = 0

Tell == u = "idle" /\ nch < MaxCh /\ nch' = nch + 1 /\ \E v \in {0, 1, 2} : v # table /\ uv' = v /\ going' = TRUE /\ list' = (IF inn THEN 0 ELSE list) /\ u' = "table" /\ UNCHANGED <<table, inn, num, w, e, ev, en, el>>
Table == u = "table" /\ table' = uv /\ u' = (IF Bd("going-first") THEN "over" ELSE "num") /\ UNCHANGED <<list, inn, going, num, uv, w, e, ev, en, el, nch>>
Num == u = "num" /\ num' = (IF uv = 0 /\ Bd("no-number") THEN num ELSE num + 1) /\ u' = (IF Bd("going-first") THEN (IF uv # 0 THEN "look" ELSE "idle") ELSE "over") /\ UNCHANGED <<table, list, inn, going, uv, w, e, ev, en, el, nch>>
Over == u = "over" /\ going' = FALSE /\ u' = (IF Bd("going-first") THEN "num" ELSE IF uv # 0 /\ inn THEN "look" ELSE "idle") /\ UNCHANGED <<table, list, inn, num, uv, w, e, ev, en, el, nch>>
WalkLook == u = "look" /\ w' = table /\ u' = "put" /\ UNCHANGED <<table, list, inn, going, num, uv, e, ev, en, el, nch>>
WalkPut == u = "put" /\ list' = (IF inn THEN w ELSE list) /\ u' = "idle" /\ UNCHANGED <<table, inn, going, num, uv, w, e, ev, en, el, nch>>

Sample == e \in {"start", "again"} /\ en' = num /\ e' = "look" /\ UNCHANGED <<table, list, inn, going, num, u, uv, w, ev, el, nch>>
Look == e = "look" /\ ev' = table /\ e' = "put" /\ UNCHANGED <<table, list, inn, going, num, u, uv, w, en, el, nch>>
Put == e = "put" /\ inn' = TRUE /\ el' = (going /\ ~inn /\ ~Bd("no-going")) /\ list' = (IF going /\ inn /\ ~Bd("no-going") THEN 0 ELSE ev) /\ e' = "test" /\ en' = (IF Bd("number-late") THEN num ELSE en) /\ UNCHANGED <<table, going, num, u, uv, w, ev, nch>>
Test == e = "test" /\ e' = (IF (el \/ num # en) /\ ~Bd("no-again") THEN "again" ELSE "done") /\ UNCHANGED <<table, list, inn, going, num, u, uv, w, ev, en, el, nch>>
Next == Tell \/ Table \/ Num \/ Over \/ WalkLook \/ WalkPut \/ Sample \/ Look \/ Put \/ Test
Spec == Init /\ [][Next]_vars
Right == (e = "done" /\ u = "idle") => list = table
NoGone == (e = "done" /\ u \in {"table", "num"}) => list = 0
SeenGoing == ~(e = "test" /\ el)
SeenChanged == ~(e = "test" /\ num # en /\ ~el /\ uv = 0)
SeenBoth == ~(u = "put" /\ e = "put" /\ w # ev)
=============================================================================
