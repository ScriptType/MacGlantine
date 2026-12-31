\* SPDX-License-Identifier: GPL-3.0-or-later
\* Skipping a marked page must agree with the ordinary ownership walk at the page decision.
---- MODULE MarkedPage ----

EXTENDS Integers, FiniteSets, TLC
CONSTANTS Mode, Bad
VARIABLES b, g, r
vars == <<b,g,r>>
X == {1,2}
M == [x \in X |-> {0}]
NoG == [pc |-> "idle", x |-> 0, w |-> 0]
NoR == [pc |-> "idle", hit |-> "no", plan |-> {}, guess |-> FALSE, before |-> FALSE, outcome |-> ""]
Init == /\ b = [h |-> M, w |-> 0, mixed |-> FALSE, sh |-> {}, bits |-> {}, leads |-> {}, dirty |-> FALSE,
                  mark |-> "no", stale |-> TRUE, prefix |-> FALSE]
        /\ g = NoG /\ r = NoR
Idle == r.pc = "idle"
Free == r.pc \in {"idle","pause","plan"}
Quiet == g.pc = "idle"
Wide == Mode = "joint"
Other == Mode \in {"joint","note"}
Live == IF b.w = 0 \/ ~b.dirty THEN {} ELSE b.bits \cap b.leads
Base(x) == IF x \in b.sh THEN {0,b.w} ELSE b.h[x]
Eff(x) == IF x \in Live THEN {0} ELSE Base(x)
All == \A x \in X : 1 \in Eff(x)
Owes == {x \in X : 1 \notin Eff(x) /\ 0 \in Eff(x)}
RawHoles == {x \in X : 1 \notin b.h[x]}
Mixed == b.w = 1 /\ b.mixed
Eligible(k) == (\A x \in X : b.h[x] \subseteq {0,k}) /\ (\E x \in X : k \in b.h[x])

Account(t,h) == LET lost == \E x \in X : 1 \in t.h[x] /\ 1 \notin h[x]
                    endNote == \E x \in X : t.h[x] # h[x] /\ h[x] \cap {0,1} # {}
                IN [t EXCEPT !.h = h, !.stale = @ \/ lost,
                      !.mark = IF (@ = "full" /\ lost) \/ (@ = "note" /\ endNote) THEN "no" ELSE @]

Folded == IF b.w = 0 THEN b ELSE
          LET shared == Account(b,[x \in X |-> Base(x)])
              struck == Account(shared,[x \in X |-> Eff(x)])
          IN [struck EXCEPT !.w = 0, !.mixed = FALSE, !.sh = {}, !.bits = b.bits \ Live,
                            !.leads = IF b.dirty THEN {} ELSE @, !.dirty = FALSE]
Fold == /\ Free /\ b.w # 0 /\ b' = Folded /\ UNCHANGED <<g,r>>
NameIt == /\ Free /\ b.w = 0 /\ \E k \in (IF Other THEN X ELSE {1}):
             Eligible(k) /\ b' = [b EXCEPT !.w = k, !.mixed = (\E x \in X : b.h[x] # {k})]
          /\ UNCHANGED <<g,r>>

Sure == /\ Idle /\ b.w = 1
        /\ b' = Account([b EXCEPT !.mixed = FALSE, !.sh = {}, !.bits = b.bits \ Live,
                           !.leads = IF b.dirty THEN {} ELSE @, !.dirty = FALSE], [x \in X |-> {1}])
        /\ UNCHANGED <<g,r>>
Draw == /\ Idle /\ b.w = 1
        /\ b' = Account([b EXCEPT !.mixed = @ /\ ~All, !.sh = IF Bad = "drop" THEN {} ELSE b.sh \cap b.bits],
                        [x \in X |-> IF 1 \in Eff(x) THEN {1} ELSE b.h[x]])
        /\ UNCHANGED <<g,r>>
WriteOther == /\ Idle /\ Other /\ \E x \in X : b' = Account(Folded,[Folded.h EXCEPT ![x] = {2}])
              /\ UNCHANGED <<g,r>>
Land == /\ Free /\ Other /\ b.w = 0 /\ \E x \in X : 2 \in b.h[x] /\ b' = Account(b,[b.h EXCEPT ![x] = @ \cup {0}])
        /\ UNCHANGED <<g,r>>

Rebirth == /\ Idle /\ Wide /\ b.mark \in {"full","note"}
           /\ b' = [Folded EXCEPT !.h = [x \in X |-> IF x = 1 THEN {0,1} ELSE {0}],
                                  !.prefix = FALSE, !.stale = TRUE, !.mark = "old"]
           /\ UNCHANGED <<g,r>>

Start == /\ Quiet /\ b.w # 0 /\ \E x \in X : g' = [pc |-> "bit", x |-> x, w |-> b.w]
         /\ UNCHANGED <<b,r>>
Bit == /\ g.pc = "bit" /\ b' = [b EXCEPT !.bits = @ \cup {g.x}]
       /\ g' = [g EXCEPT !.pc = "which"] /\ UNCHANGED r
Which == /\ g.pc = "which" /\ b' = [b EXCEPT !.leads = @ \cup {g.x}]
         /\ g' = [g EXCEPT !.pc = "publish"] /\ UNCHANGED r
Publish == /\ g.pc = "publish" /\ b' = [b EXCEPT !.dirty = TRUE]
           /\ g' = [g EXCEPT !.pc = "again"] /\ UNCHANGED r
Again == /\ g.pc = "again" /\ g' = [g EXCEPT !.pc = IF b.w = g.w THEN "stale" ELSE "retry"]
         /\ UNCHANGED <<b,r>>
Stale == /\ g.pc = "stale" /\ g' = [g EXCEPT !.pc = "zero"]
         /\ b' = [b EXCEPT !.stale = @ \/ g.w = 1] /\ UNCHANGED r
Zero == /\ g.pc = "zero" /\ b' = [b EXCEPT !.mark = "no"] /\ g' = NoG /\ UNCHANGED r
Stored(x) == Account(Folded,[Folded.h EXCEPT ![x] = {0}])
Retry == /\ g.pc = "retry" /\ Free /\ g' = NoG /\ b' = [Stored(g.x) EXCEPT !.bits = @ \ {g.x}] /\ UNCHANGED r
Locked == /\ Quiet /\ Free /\ \E x \in X : b' = Stored(x) /\ UNCHANGED <<g,r>>

Say == /\ r.pc \in {"idle","plan"} /\ b.mark \notin {"full","note"}
       /\ b' = [b EXCEPT !.mark = "full"] /\ r' = [r EXCEPT !.pc = "look"] /\ UNCHANGED g
Back == IF r.plan = {} THEN "idle" ELSE "plan"
Look == /\ r.pc = "look" /\ UNCHANGED g
        /\ IF All \/ (Bad = "early" /\ Mixed /\ RawHoles \ b.sh # {})
           THEN /\ UNCHANGED b /\ r' = [r EXCEPT !.pc = Back]
           ELSE /\ b' = [b EXCEPT !.mark = "note"] /\ r' = [r EXCEPT !.pc = "note"]
Note == /\ r.pc = "note" /\ b' = [b EXCEPT !.mark = IF Owes = {} THEN @ ELSE "no"]
        /\ r' = [r EXCEPT !.pc = Back] /\ UNCHANGED g

Prefix == /\ Idle /\ b.prefix /\ b' = [b EXCEPT !.prefix = FALSE, !.stale = TRUE] /\ UNCHANGED <<g,r>>
Take0 == /\ Idle /\ b.stale /\ ~(b.prefix /\ b.mark = "full")
         /\ b' = [b EXCEPT !.stale = FALSE, !.prefix = TRUE] /\ UNCHANGED g
         /\ \E t \in (IF Other THEN BOOLEAN ELSE {FALSE}) : r' = [NoR EXCEPT !.pc = "page", !.guess = t]
Pause == /\ r.pc = "page" /\ r' = [r EXCEPT !.pc = "pause", !.hit = IF Bad = "pause" /\ Mixed THEN b.mark ELSE "no"]
         /\ UNCHANGED <<b,g>>
Resume == /\ r.pc = "pause" /\ r' = [r EXCEPT !.pc = "page"] /\ UNCHANGED <<b,g>>
Probe == /\ r.pc = "page" /\ r' = [r EXCEPT !.pc = "check", !.before = ~b.dirty, !.hit = IF Bad = "pause" /\ @ = "full" THEN @ ELSE b.mark]
         /\ UNCHANGED <<b,g>>
Certified == r.hit = "full" \/ (r.guess /\ r.hit = "note") \/ (Bad = "slot" /\ r.hit = "old")
CanPass == Mixed /\ Certified /\ (~b.dirty \/ Bad = "no-bit")

GuessOnly == b.w # 1 /\ r.hit = "note" /\ (r.guess \/ Bad = "real") /\ ~b.dirty
Need == {x \in X : 1 \notin Eff(x) /\ (~r.guess \/ 0 \in Eff(x))}
Pass == /\ r.pc = "check" /\ (CanPass \/ GuessOnly)
        /\ r' = [r EXCEPT !.pc = "passed", !.outcome = IF Need # {} THEN "miss" ELSE IF CanPass THEN "skip" ELSE "guess"]
        /\ UNCHANGED <<b,g>>

Walk == /\ r.pc = "check" /\ ~(CanPass \/ GuessOnly)
        /\ r' = [r EXCEPT !.pc = "walked", !.plan = Need,
                  !.outcome = IF Mixed /\ Certified /\ b.dirty THEN "veto" ELSE "walk"]
        /\ b' = IF b.w = 1 THEN [b EXCEPT !.sh = @ \cup Need, !.bits = @ \ Live,
                    !.leads = IF b.dirty THEN {} ELSE @, !.dirty = FALSE]
                ELSE Account(Folded,[x \in X |-> IF x \in Need THEN Folded.h[x] \cup {1} ELSE Folded.h[x]])
        /\ UNCHANGED g
Finish == /\ r.pc \in {"passed","walked"}
          /\ b' = [b EXCEPT !.stale = @ \/ (\E x \in X : 1 \notin b.h[x] /\ ~(x \in b.sh /\ x \notin Live))]
          /\ r' = IF r.plan = {} THEN NoR ELSE [NoR EXCEPT !.pc = "plan", !.plan = r.plan]
          /\ UNCHANGED g
Accept == /\ r.pc = "plan" /\ r' = NoR /\ UNCHANGED <<b,g>>
Refuse == /\ r.pc = "plan" /\ r' = NoR /\ UNCHANGED g
          /\ \E x \in r.plan : /\ {0,1} \subseteq Folded.h[x]
               /\ LET t == Account(Folded,[Folded.h EXCEPT ![x] = @ \ {1}])
                  IN b' = IF b.mark = "full" /\ (Bad = "refuse" \/ (Bad = "refuse-share" /\ x \in b.sh \cap RawHoles))
                     THEN [t EXCEPT !.mark = "full"] ELSE t
Next == Fold \/ NameIt \/ Sure \/ Draw \/ WriteOther \/ Land \/ Rebirth \/ Start \/ Bit \/ Which \/ Publish \/ Again \/ Stale \/ Zero \/ Retry \/ Locked \/ Say \/ Look \/ Note \/ Prefix \/ Take0 \/ Pause \/ Resume \/ Probe \/ Pass \/ Walk \/ Finish \/ Accept \/ Refuse
Spec == Init /\ [][Next]_vars
PlanEqual == r.outcome # "miss"
Stable == r.pc \notin {"look","note"}
RawCovered == Stable /\ b.mark = "full" /\ b.w = 1 => RawHoles \subseteq b.sh
WholeTrue == Stable /\ b.mark = "full" /\ Live = {} => All
NoteTrue == Stable /\ b.mark = "note" /\ Live = {} => Owes = {}
NoteElsewhere == Stable /\ b.w = 1 => b.mark # "note"
CleanTrue == r.pc \in {"idle","plan"} /\ Quiet /\ ~b.stale => b.prefix /\ All
Legal == (b.w # 0 => Eligible(b.w)) /\ (b.sh # {} => b.w # 0)
         /\ (b.w # 0 /\ ~b.mixed => \A x \in X : b.h[x] = {b.w})
SeenHole == ~(r.outcome = "skip" /\ RawHoles # {} /\ RawHoles \subseteq b.sh)
SeenRace == ~(r.outcome = "skip" /\ g.pc = "again" /\ Live # {})
SeenVeto == ~(r.outcome = "veto" /\ r.before /\ r.plan # {} /\ b.sh # {})
SeenGuess == ~(r.outcome = "guess" /\ ~All /\ b.w = 2)
SeenOverlap == ~(r.pc = "pause" /\ Live # {} /\ b.mark = "full")
SeenOld == ~(r.outcome = "walk" /\ r.hit = "old" /\ Mixed /\ r.plan # {})
=============================================================================
