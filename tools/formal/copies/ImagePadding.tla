\* SPDX-License-Identifier: GPL-3.0-or-later
\* A save cannot credit memory for image padding merely because the saving image has no texel there.
---- MODULE ImagePadding ----

EXTENDS Integers, TLC
CONSTANTS Form, Shows, Core, MaxNew, Bad
VARIABLES new, mem, bval, there, hold, due, ended, err, forced, asked
vars == <<new, mem, bval, there, hold, due, ended, err, forced, asked>>
Bd(b) == b \in Bad
Init == new = 0 /\ mem = 0 /\ bval = 0 /\ there = FALSE /\ hold = {"m"} /\ due = FALSE /\ ended = FALSE /\ err = FALSE /\ forced = FALSE /\ asked = FALSE
DrawB == Shows /\ new < MaxNew /\ new' = new + 1 /\ bval' = new + 1 /\ there' = TRUE /\ hold' = {"b"} /\ ended' = FALSE /\ UNCHANGED <<mem, due, err, forced, asked>>
DrawA == hold # {"a"} /\ hold' = {"a"} /\ ended' = FALSE /\ asked' = there /\ UNCHANGED <<new, mem, bval, there, due, err, forced>>
SaveA == "a" \in hold /\ "m" \notin hold /\ ~due /\ due' = TRUE /\ hold' = hold \cup {"s"} /\ UNCHANGED <<new, mem, bval, there, ended, err, forced, asked>>
Joins == Form = "memory" \/ (Form = "asks" /\ ~(IF Bd("asks-late") THEN asked ELSE there))
EndA == due /\ due' = FALSE /\ hold' = (IF "s" \in hold THEN (hold \ {"s"}) \cup (IF Joins THEN {"m"} ELSE {}) ELSE hold) /\ ended' = ("s" \in hold) /\ UNCHANGED <<new, mem, bval, there, err, forced, asked>>
UseB == there /\ bval' = (IF "b" \notin hold /\ "m" \in hold THEN mem ELSE bval) /\ hold' = hold \cup {"b"} /\ err' = (err \/ bval' # new) /\ UNCHANGED <<new, mem, there, due, ended, forced, asked>>
SaveB == "b" \in hold /\ "m" \notin hold /\ mem' = bval /\ hold' = hold \cup {"m"} /\ UNCHANGED <<new, bval, there, due, ended, err, forced, asked>>
Open == Core /\ new < MaxNew /\ ~due /\ forced' = (forced \/ ("m" \notin hold /\ ended)) /\ new' = new + 1 /\ mem' = new + 1 /\ hold' = {"m"} /\ ended' = FALSE /\ UNCHANGED <<bval, there, due, err, asked>>
Next == DrawB \/ DrawA \/ SaveA \/ EndA \/ UseB \/ SaveB \/ Open
Spec == Init /\ [][Next]_vars
Good == ~err
Free == ~forced
SeenKept == ~(there /\ hold = {"a", "b"} /\ bval = new /\ mem < new)
===============================================================================
