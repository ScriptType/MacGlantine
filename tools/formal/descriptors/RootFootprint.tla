\* SPDX-License-Identifier: GPL-3.0-or-later
\* Predicted graphics writes must cover the slots reached through root tables.
---- MODULE RootFootprint ----

EXTENDS Naturals
CONSTANT Bug
VARIABLE f
Terminal == f.pc = "Done"
Root == f.mode = "Root"
Indirect == f.shape \in {"Indirect","ZeroHolder","ZeroTerminal","Unsafe"}
Width == CASE f.shape = "Word" -> 4 [] f.shape = "Sized" -> 16 [] OTHER -> 8
Writing == f.shape \notin {"Word","Sized","Read"}
Capacity == IF f.words <= 21 THEN 20 ELSE 52
Offset == CASE f.edge = "Last" -> 2048-Width [] f.edge = "Cross" -> 2052-Width
            [] f.edge = "Bad" -> 3 [] OTHER -> 252
Valid == ~Root \/ (Offset % 4 = 0 /\ Offset + Width <= 2048)
Unsafe == Writing /\ (~Valid \/ f.shape \in {"Unsafe","Miss"})
Null == f.shape \in {"ZeroHolder","ZeroTerminal","Null"}
Ptr(root,word,overlay) == CASE Null -> 0 [] ~root -> 8201
                          [] Indirect -> IF overlay THEN 4361 ELSE 3331
                          [] OTHER -> word
Expected == IF Valid THEN Ptr(Root,781,TRUE) ELSE 0
Reach == IF f.shape = "Dynamic" THEN 67108864 ELSE 33
Base(a) == (a \div 256)*256
Fits(a,b,lo,hi) == lo <= a /\ b <= hi
Init == \E mode \in {"Root","Enabled","Off","Unloaded","Other"},
           shape \in {"Direct","Dynamic","Indirect","ZeroHolder","ZeroTerminal","Null","Unsafe","Miss","Word","Read","Sized"},
           edge \in {"Last","Cross","Bad","Inner"}, words \in {20,21,52,53}:
    f = [mode |-> mode, shape |-> shape, edge |-> edge, words |-> words, pc |-> "Predict",
         front |-> 781, back |-> 0, packet |-> 0, detached |-> 0, reloaded |-> FALSE,
         root |-> FALSE, wild |-> FALSE, stale |-> FALSE, lo |-> 0, hi |-> 0,
         pointer |-> 0, descriptor |-> FALSE, deferred |-> FALSE, tracked |-> FALSE,
         payload |-> FALSE, memo |-> FALSE, escaped |-> FALSE, invalid |-> FALSE,
         pushed |-> FALSE, fallback |-> FALSE, inherited |-> FALSE]
Predict == /\ f.pc = "Predict"
           /\ LET root == Root \/ (Bug = "Enabled" /\ f.mode = "Enabled")
                             \/ (Bug = "Unloaded" /\ f.mode = "Unloaded")
                             \/ (Bug = "Other" /\ f.mode = "Other")
                             \/ (Bug = "Off" /\ f.mode = "Off")
                  ok == Valid \/ (Bug = "Bounds" /\ f.edge = "Cross") \/ (Bug = "Alignment" /\ f.edge = "Bad")
                  p == IF ok THEN Ptr(root,f.front,Bug # "Overlay") ELSE 0
                  wild == Unsafe /\ Bug # "OmitWild"
                  add == p # 0 /\ Writing /\ ~(Bug = "DropIndirect" /\ Indirect)
              IN f' = [f EXCEPT !.pc = "Capture", !.root = root, !.invalid = ok /\ ~Valid,
                     !.wild = wild, !.stale = wild /\ Bug # "ClearNew",
                     !.lo = IF add THEN IF Bug = "NoAlign" THEN p ELSE Base(p) ELSE 0,
                     !.hi = IF add THEN p+Reach+(IF Bug = "Short" THEN 0 ELSE 256) ELSE 0]
Capture == /\ f.pc = "Capture"
           /\ f' = [f EXCEPT !.pc = "Sync", !.packet = f.front, !.detached = f.front]
Reload == /\ ~f.reloaded /\ f.pc \in {"Sync","Bind"}
          /\ f' = [f EXCEPT !.front = 1551, !.reloaded = TRUE,
                         !.detached = IF Bug = "Borrow" THEN 1551 ELSE @]
Sync == /\ f.pc = "Sync"
        /\ f' = [f EXCEPT !.pc = "Bind", !.back = IF Bug = "Live" THEN f.front ELSE f.packet]
Bind == /\ f.pc = "Bind"
        /\ LET slot == Valid /\ Indirect /\ f.shape # "ZeroHolder"
               p == IF Valid THEN Ptr(f.root,f.back,Bug # "RawTerminal") ELSE 0
               ordinary == ~f.root \/ slot
               push == f.words <= (IF Bug = "ForceMax" THEN 52 ELSE Capacity) \/ Bug = "Overflow"
           IN f' = [f EXCEPT !.pc = "Carry", !.pointer = p,
                  !.descriptor = ordinary \/ Bug = "Fictitious",
                  !.deferred = (f.root /\ ~Indirect /\ Bug = "DeferDirect") \/ (Writing /\ Bug = "DeferWriter"),
                  !.tracked = slot /\ Bug # "Untracked", !.memo = f.root /\ Bug = "PageMemo",
                  !.payload = p # 0 /\ Bug # "Bypass", !.escaped = f.root /\ Bug = "Alias",
                  !.pushed = push, !.fallback = ~push /\ Bug # "Truncate"]
Carry == /\ f.pc = "Carry"
         /\ f' = [f EXCEPT !.pc = "Replace", !.inherited = f.stale \/
                  (Bug # "DropRange" /\ Writing /\ f.pointer # 0 /\ f.lo < f.hi /\ ~Unsafe)]
Replace == /\ f.pc = "Replace"
           /\ f' = [f EXCEPT !.pc = "Done", !.stale = FALSE, !.inherited = FALSE,
                       !.back = IF Bug = "CacheRoot" THEN f.packet ELSE f.front]
Work == Predict \/ Capture \/ Reload \/ Sync \/ Bind \/ Carry \/ Replace
Next == Work \/ (Terminal /\ UNCHANGED f)
Spec == Init /\ [][Next]_f /\ WF_f(Work)
Safe == /\ (f.pc # "Predict" => f.root = Root /\ ~f.invalid /\ (Unsafe => f.wild))
        /\ (f.pc \notin {"Predict","Capture"} => f.detached = 781 /\ f.packet = 781)
        /\ (f.pc \in {"Carry","Replace","Done"} =>
              /\ f.pointer = Expected /\ ~f.memo /\ ~f.escaped /\ f.payload = (Expected # 0)
              /\ (Root /\ (~Indirect \/ ~Valid \/ f.shape = "ZeroHolder") => ~f.descriptor /\ ~f.deferred)
              /\ (Writing => ~f.deferred)
              /\ (Indirect /\ Valid /\ f.shape # "ZeroHolder" => f.tracked /\ f.descriptor)
              /\ (Writing /\ Expected # 0 => f.wild \/ Fits(Base(Expected),
                      (IF f.shape = "Dynamic" THEN Expected ELSE Base(Expected)+255)+Reach,f.lo,f.hi))
              /\ f.pushed = (f.words <= Capacity) /\ f.fallback = ~f.pushed)
        /\ (f.pc = "Replace" /\ (Unsafe \/ (Writing /\ Expected # 0)) => f.inherited)
        /\ (Terminal => ~f.stale /\ ~f.inherited /\ (Root => f.back = f.front))
Progress == <>Terminal
ReachDirect == ~(f.pc = "Carry" /\ Root /\ f.shape = "Direct" /\ f.edge = "Last" /\ f.reloaded /\ f.pushed)
ReachOverlay == ~(f.pc = "Carry" /\ Root /\ f.shape = "Indirect" /\ f.pointer = 4361 /\ f.fallback)
ReachOrdinary == ~(f.pc = "Carry" /\ f.mode = "Enabled" /\ f.pointer = 8201 /\ f.descriptor)
ReachFallback == ~(f.pc = "Carry" /\ Root /\ f.shape = "Sized" /\ f.edge = "Last" /\ f.fallback)
ReachNull == ~(f.pc = "Carry" /\ Root /\ f.shape = "ZeroHolder" /\ Valid /\ ~f.descriptor)
ReachStale == ~(f.pc = "Replace" /\ Root /\ f.shape = "Unsafe" /\ f.inherited)
=============================================================================
