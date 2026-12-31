\* SPDX-License-Identifier: GPL-3.0-or-later
\* Keep each staging allocation protected through row copies, upload and the required barrier.
---- MODULE RowStaging ----

EXTENDS Naturals, Sequences
CONSTANT Bug
VARIABLE s
Rows == s.shape \in {"Rows","Large"}
Count == IF Rows THEN 2 ELSE IF s.shape = "Late" THEN 1 ELSE 0
Eligible == s.shape = "Rows" /\ (s.setup \/ ~s.pending)
Level == IF s.site = "Tile" THEN 1 ELSE 2
Descriptor(i) == IF i = 1 THEN <<0,3,Level>> ELSE <<3,5,Level>>
Expected == <<Descriptor(1),Descriptor(2)>>
Effective == IF s.window /\ Bug # "NoOpenLift" THEN s.current ELSE s.lifted
Terminal == s.pc = "Done" \/ (s.pc = "Submitted" /\ (s.cancel \/ s.free))
Init ==
  \E setup \in BOOLEAN, pending \in BOOLEAN, site \in {"Chunk","Tile"}, shape \in {"Rows","Large","Late","Padding"}:
  s = [setup |-> setup, pending |-> pending, site |-> site, shape |-> shape,
       pc |-> "Plan", window |-> setup /\ Bug # "NoWindow", direct |-> FALSE,
       current |-> 1, known |-> 0, issued |-> 0, lifted |-> 0, recorded |-> 0,
       reads |-> <<>>, output |-> <<>>, free |-> FALSE, cancel |-> FALSE,
       barrier |-> FALSE, published |-> FALSE, late |-> FALSE, crossed |-> FALSE]
Plan == /\ s.pc = "Plan"
        /\ LET direct == Eligible \/ (Bug = "NoGuard" /\ s.shape = "Rows")
                     \/ (Bug = "OverLimit" /\ s.shape = "Large")
           IN s' = [s EXCEPT !.direct = direct,
                     !.pc = CASE direct \/ (Bug = "StageEmpty" /\ Count = 0) -> "Reserve"
                             [] Count = 0 \/ (Bug = "SkipLate" /\ ~Rows) -> "Done"
                             [] OTHER -> "Read"]
Reserve == /\ s.pc = "Reserve"
           /\ \E pressure \in BOOLEAN :
              LET tick == IF pressure /\ ~s.window THEN s.current+1 ELSE s.current
              IN s' = [s EXCEPT !.issued = IF Bug = "PreReserveTick" THEN s.current ELSE tick,
                       !.lifted = IF Bug = "PreReserveTick" THEN s.current ELSE tick,
                       !.window = (s.window \/ (Bug # "NoWindow" /\ Bug # "NoLocal"))
                           /\ ~(Bug = "PreReserveTick" /\ tick > s.current),
                       !.current = tick, !.pc = IF s.direct THEN "Read" ELSE "Memcpy"]

Interpose == /\ s.pc = "Read" /\ s.direct /\ ~s.setup /\ ~s.late
             /\ s' = [s EXCEPT !.late = TRUE]
Read == /\ s.pc = "Read"
        /\ LET i == Len(s.reads)+1
               desc == CASE Bug = "WrongOffset" /\ i = 2 -> <<2,5,Level>>
                         [] Bug = "NoRebase" /\ s.site = "Tile" -> <<0,3,2>>
                         [] OTHER -> Descriptor(i)
           IN \E flush \in (IF s.pending \/ s.late THEN BOOLEAN ELSE {FALSE}):
             s' = [s EXCEPT !.reads = Append(@,IF Bug = "Reorder" THEN 3-i ELSE i),
                       !.output = IF s.direct THEN Append(s.output,desc) ELSE s.output,
                       !.current = IF flush THEN s.current+1 ELSE s.current,
                       !.crossed = s.crossed \/ (flush /\ s.issued # 0),
                       !.pc = CASE i < Count -> "Read" [] ~Rows -> "Done"
                              [] s.direct -> "Record" [] OTHER -> "Reserve"]
Memcpy == /\ s.pc = "Memcpy"
          /\ s' = [s EXCEPT !.output = Expected, !.pc = "Record"]
Record == /\ s.pc = "Record"
          /\ s' = [s EXCEPT !.recorded = s.current,
                   !.pc = IF ~s.setup THEN "Close" ELSE "Barrier",
                   !.published = Bug = "EarlyPublish"]
Barrier == /\ s.pc = "Barrier"
           /\ s' = [s EXCEPT !.barrier = TRUE, !.pc = "Publish"]
Publish == /\ s.pc = "Publish"
           /\ s' = [s EXCEPT !.published = TRUE,
                    !.pc = IF ~s.setup THEN "Submit" ELSE "Close"]
Close == /\ s.pc = "Close"
         /\ s' = [s EXCEPT !.window = FALSE,
                    !.pc = IF ~s.setup THEN "Barrier" ELSE "Submit",
                    !.lifted = IF s.window /\ Bug # "NoCloseLift" THEN s.current ELSE s.lifted]
Submit == /\ s.pc = "Submit"
          /\ \E cancel \in BOOLEAN : s' = [s EXCEPT !.cancel = cancel, !.pc = "Submitted",
                  !.current = @+1, !.free = s.free \/ (cancel /\ Bug = "CancelReuse")]
Complete == /\ ~s.cancel /\ s.known+1 < s.current
            /\ s' = [s EXCEPT !.known = @+1]
Reuse == /\ s.issued # 0 /\ ~s.free /\ ~s.cancel /\ Effective <= s.known
         /\ s' = [s EXCEPT !.free = TRUE]
Work == Plan \/ Reserve \/ Interpose \/ Read \/ Memcpy \/ Record \/ Barrier \/ Publish \/ Close \/ Submit \/ Complete \/ Reuse
Next == Work \/ (Terminal /\ UNCHANGED s)
Spec == Init /\ [][Next]_s /\ WF_s(Work)
Safe == /\ (s.direct => s.shape = "Rows")
        /\ (s.direct => Eligible)
        /\ (s.issued # 0 => Rows)
        /\ (s.free => ~s.cancel /\ s.recorded # 0 /\ s.known >= s.recorded)
        /\ (s.pc = "Done" => ~Rows /\ Len(s.reads) = Count /\ s.issued = 0 /\ ~s.published)
        /\ (s.recorded # 0 => s.reads = <<1,2>> /\ s.output = Expected)
        /\ (s.published => s.barrier /\ s.recorded # 0)
Progress == <>Terminal
ReachProtected == ~(s.late /\ ~s.setup /\ s.crossed /\ s.free /\ s.known >= s.recorded)
ReachInnerClose == ~(~s.setup /\ s.crossed /\ s.pc = "Barrier" /\ ~s.window /\ s.lifted = s.recorded)
ReachDirect == ~(s.direct /\ ~s.setup /\ s.site = "Chunk" /\ s.free)
ReachLift == ~(s.direct /\ s.crossed /\ s.site = "Tile" /\ s.known >= s.issued /\ s.pc = "Submit" /\ ~s.free)
ReachScratch == ~(~s.setup /\ s.pending /\ s.shape = "Rows" /\ ~s.direct /\ s.free)
ReachLarge == ~(s.setup /\ s.shape = "Large" /\ ~s.direct /\ s.free)
ReachLate == ~(s.shape = "Late" /\ s.pc = "Done" /\ Len(s.reads) = 1)
ReachCancel == ~(s.crossed /\ s.cancel /\ ~s.free)
=============================================================================
