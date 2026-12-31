\* SPDX-License-Identifier: GPL-3.0-or-later
\* A core waiting for a page must progress without another guest command under the stated fairness assumptions.
---- MODULE WaitProgress ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS N, Way, Bad
VARIABLES cur, sent, done, tick, fenced, landed, core, page, used
vars == <<cur, sent, done, tick, fenced, landed, core, page, used>>
Bd(b) == b \in Bad
I == 1..N
Init == cur = 1 /\ sent = 0 /\ done = 0 /\ tick = [i \in I |-> 0] /\ fenced = [i \in I |-> FALSE] /\ landed = [i \in I |-> FALSE] /\ core = "run" /\ page = 0 /\ used = FALSE
Owed(i) == tick[i] # 0 /\ ~landed[i]
Record(i) == core = "run" /\ tick[i] = 0 /\ (\A k \in I : k < i => tick[k] # 0) /\ tick' = [tick EXCEPT ![i] = cur] /\ UNCHANGED <<cur, sent, done, fenced, landed, core, page, used>>
Fences == [i \in I |-> fenced[i] \/ tick[i] # 0]
Picture == core = "run" /\ cur < N + 3 /\ sent' = cur /\ cur' = cur + 1 /\ fenced' = Fences /\ UNCHANGED <<done, tick, landed, core, page, used>>
Chip == done < sent /\ done' = done + 1 /\ UNCHANGED <<cur, sent, tick, fenced, landed, core, page, used>>
Land(i) == Way = "fence" /\ Owed(i) /\ fenced[i] /\ done >= tick[i] /\ landed' = [landed EXCEPT ![i] = TRUE] /\ UNCHANGED <<cur, sent, done, tick, fenced, core, page, used>>
Ask(i) == core = "run" /\ Owed(i) /\ core' = "asks" /\ page' = i /\ UNCHANGED <<cur, sent, done, tick, fenced, landed, used>>
Now == [i \in I |-> landed[i] \/ (Way = "left" /\ tick[i] # 0 /\ done >= tick[i])]
Hands == /\ tick[page] = cur /\ ~Bd("today") /\ ~(Bd("real-only") /\ ~\E i \in I : fenced[i] /\ tick[i] = cur) /\ ~(Bd("once-ever") /\ used) /\ ~Bd("last-tick")
Answer == /\ core = "asks" /\ landed' = Now
          /\ IF Now[page] THEN core' = "run" /\ page' = 0 /\ UNCHANGED <<cur, sent, fenced, used>>
             ELSE /\ UNCHANGED <<core, page>>
                  /\ (IF Hands THEN sent' = cur /\ cur' = cur + 1 /\ used' = TRUE /\ fenced' = (IF Bd("no-fence") THEN fenced ELSE Fences) ELSE UNCHANGED <<cur, sent, used, fenced>>)
          /\ UNCHANGED <<done, tick>>
Next == Picture \/ Chip \/ Answer \/ (\E i \in I : Record(i) \/ Ask(i) \/ Land(i))
Spec == Init /\ [][Next]_vars /\ WF_vars(Chip) /\ WF_vars(Answer) /\ \A i \in I : WF_vars(Land(i))
Goes == (core = "asks") ~> (core = "run")
===============================================================================
