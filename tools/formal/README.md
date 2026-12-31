<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Checking emulator protocols with TLA+

What if a page changes owners **after** a GPU write-back checks its destination but **before** it copies the bytes? A normal test may never schedule those steps in that order. A model lets us ask which orders are possible and whether any of them violate a rule.

Each `.tla` file is a small state machine written in TLA+. TLC explores the states reachable by its actions for a given set of bounds. It can show a sequence of actions that breaks a rule. The models run without the emulator, a GPU, a game or any guest data.

## Start here

1. [PageReuse](pages/PageReuse.tla) has two pages. Follow `Plan`, `Tell`, `Out`, `Write` and `Copy` to see why checking ownership once is not enough.
2. [RevocationAck](lifetime/RevocationAck.tla) has one virtual CPU and one protection change. Compare the `LDAR` and `LDAPR` cases. They model two ordering assumptions, not an instruction-set simulator.
3. [WaitProgress](lifetime/WaitProgress.tla) asks a different question: can a core waiting for a page continue if the guest sends no more commands?

### Install

Use Python 3.10 or later (standard library only) and a Java 21 JDK with `java` on `PATH`. Download `tla2tools.jar` from the official [TLA+ tools releases](https://github.com/tlaplus/tlaplus/releases). The [upstream repository](https://github.com/tlaplus/tlaplus) also links to the rolling build. The JAR is not bundled. The reference checks used the TLA+ Tools **2.0** development build, upstream revision `7c00e6c`, JAR SHA-256 `b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7`. Other versions may print a different diagnostic or find a different first counterexample. Compare the tool version before changing an expectation.

### Run

From this directory, set `TLA2TOOLS` to the downloaded file (or pass `--jar` on each run):

```sh
export TLA2TOOLS="$HOME/Downloads/tla2tools.jar"
python3 run.py PageReuse --list
python3 run.py PageReuse
python3 run.py PageReuse --case no-stripe --trace
python3 run.py RevocationAck
python3 run.py WaitProgress
```

`--list` needs no Java. Names are case-sensitive. `--case` explicitly requests one case from either tier. Without a model name, the runner selects all models.

| Command | Selection |
|---|---|
| `python3 run.py` | **Quick** (default): 145 cases, one planted fault in every model and one small exhaustive search in 69 models. |
| `python3 run.py PageReuse --full` | All cases for one model, including its quick cases. |
| `python3 run.py all --list` | Show all 1,319 cases with their kind, expected result and available historical state counts. |
| `python3 run.py all` | **Full**: run all 1,319 cases. `--full` without a model is equivalent. Some searches exceed 100 million distinct states each. |

**Quick exceptions:** `BlockMark`, `CleanDraw`, `DeviceQueue`, `MixedPage`, `ReaderPages`, `Remap` and `StoreFault` have no archived exhaustive case below one million distinct states. Quick runs check a fault only for each of these and name them before starting. Use `--full` to check their positive cases. In one run on an Apple silicon Mac with the default limits, all 145 quick cases matched expectations in **2 min 6 s** of wall time. Peak resident memory was **1.18 GiB** for the largest TLC process and **23 MiB** for the Python runner, measured separately. These are reference measurements, not limits.

The runner starts one JVM at a time with one TLC worker, a 2,048 MiB Java heap and a two-hour limit **per case**. The heap is not a limit on total process memory or disk. Adjust with `--heap 3072 --timeout 14400`, for example. Temporary configurations, helper modules and state files stay outside the source tree. Allow ample temporary disk space for a full run.

A zero exit means **all selected cases matched their expectations**, not that every case was safe. The runner continues after a mismatch, timeout or memory cutoff. Any such result makes the final exit nonzero. Interrupting the runner or losing access to a required file or program stops the remaining cases. If SIGTERM arrives during the brief interval when Python is still creating the Java process, the child may outlive the runner; once creation completes, the runner can stop and reap it. A timeout, memory cutoff or incomplete search is **not finished**, not a pass. An unexpected success of a negative case or a different violation is a failure. The last line counts cases run, passed, failed, unfinished and not started within the selection. `--trace` also prints TLC output for expected results.

`DeviceQueue` / `long-7` is a particularly large positive case. It was searched to the end: 301,640,209 distinct states, about an hour with one worker, 2 GB of memory and up to 37 GB of temporary files. To run it separately, run `python3 run.py DeviceQueue --case long-7`.

### Read a counterexample

Open `PageReuse.tla` next to the `no-stripe` trace. `Init` describes the first state; `Next` lists the possible actions. A prime means “in the next state”: `owner'` is the new owner, while `UNCHANGED` lists fields the action leaves alone. An **invariant** must be true in every reachable state. A **temporal property** can instead require that a waiting operation eventually proceeds, subject to the model's fairness assumptions.

Find `Invariant NewOwner is violated`, then read the numbered states in order. In one failing order, `Plan` sees an old save, `Tell` cancels the debt, `Out` gives away the page, `Write` stores the new owner's bytes and `Copy` overwrites them. In the last state `owner[p]` is `"wrote"` but `mem[p]` is `"save"`. The `stripe` case makes the handover wait for the copy's critical section. A progress failure may end in `Stuttering` or a return to a previous state instead: look for the action that can no longer run. See [rejected ideas](rejected.md) for other examples.

### Read or add a case

[cases.tsv](cases.tsv) is the single case table. It contains 1,319 cases for 76 modules. `WholePage` also hosts a second suite, `overwrite-*`, for a full write clearing the stale flag. There are 436 cases expecting an exhausted search (`good`) and 883 expecting a counterexample. The `kind` column distinguishes a `fault` that must break a rule from a `witness` that must reach an interesting state; both require a counterexample. A `limit` demonstrates the boundary of a guarantee.

`tier` is the smallest selection containing a case. `archive_states` is the number of distinct states explored before exhaustion or the first violation. Counts are available for 1,224 cases; `?` means the archive did not establish the count. These numbers guided the quick selection, not the pass criteria.

- **Fault controls:** deliberately remove a condition or change an order. The exact broken invariant, temporal property or deadlock must be observed. An arbitrary error is not evidence.
- **Reachability witnesses:** deliberately assert that a state is never reached, often with a name beginning `Seen` or `Reach`. A violation shows that the interesting path was exercised, not that the implementation is wrong.
- **Limits and alternatives:** some configurations demonstrate why a stronger guarantee fails. A case label names an experiment, not necessarily a shipped setting. For example `PartialRepair` / `weak-next-only` deliberately checks the next use without asserting the stronger `Plan` rule.

The `expect` column is `holds`, the exact name of the failed check, or `Deadlock`. `spec`, `invariants`, `property` and `deadlock` select the behavior and checks; some bounded models have intentional terminal states. `constants` uses semicolon-separated assignments: `=` for TLC values, `:=` for TLA+ expressions that need a generated module. Optional columns require a counterexample length (`depth`), ordered action subsequence (`trace`), actions producing successors (`coverage`) or distinct state count (`states`). In a full run of the three models with coverage checks, the positive cases together must also exercise every action in the single-line `Next` disjunction. Keep the final row count accurate. Pair a new rule with a fault that breaks it and a witness if the rule might otherwise never be exercised.

## When you change the code

Run `python3 drift.py` in a checkout, or `python3 drift.py --source ../../src` to give the source directory explicitly. No Java or Git history is needed. It checks 887 distinct file/name pairs in [bindings.tsv](bindings.tsv). A binding records code a person compared with a model. A group can cover several models. The source links below are **starting points**, not a claim that every called function is tracked.

1. Read the changed functions, their callers and the assumptions in the corresponding models. Compare with the last reviewed source using your version control. The check reports changed or missing windows, not what the difference means.
2. If a change affects ownership, ordering, retries, cancellation or which bytes are touched, update the actions and controls first. Check for new callers and new functions not yet in the table. Rerun the affected models, including all controls and witnesses. Review any unexpected counterexample before accepting new behavior.
3. After comparing code and model, update the reviewed SHA-256 values in `bindings.tsv` in the same change. The tool prints current candidate hashes; **do not accept them blindly**. `all` compares the complete set of recognized definitions with that name. `listed` requires each reviewed window to remain present but allows other overloads. For `listed`, check which candidate actually replaces each old window. Keep source paths relative to `src`. To add a name, add its group and mode with a provisional 64-zero digest, update the final row count and run the check to see candidates. Never submit the provisional value. Get another reader to check the binding, then rerun the drift check.

The script uses a text heuristic, not a C++ parser. It ignores comments, literals and simple `#if 0` branches when looking for definitions, but does not evaluate arbitrary preprocessor expressions. It hashes the original lines from the matched name through the closing brace at the same indentation, including comments and normalized newlines. Formatting changes can trigger it. It can miss changes to declarations, macros, helper functions, new callers or unlisted overloads. An empty table is an error. A clean result means only that the recorded source windows still match.

## What the checks do not prove

TLC explores only the page counts, byte classes, operations, threads and scheduling distinctions represented by a case. Atomic actions in a model stand for steps a human must justify in the implementation. A passing case does not prove that the C++ code implements those actions, that a driver or processor follows the assumptions, or that unbounded executions are correct. A progress property under fairness says nothing about a deadline, throughput or frame time. Save-folder recovery assumes the modeled filesystem operations; it is not a test of a real disk or a snapshot of a running machine.

## Model index

A *view* is a cache entry or another user of guest memory. A *holder* has the current bytes of a range. A *save* in the coherence models is a pending copy back to memory, not a saved game. A *debt* records bytes or a page still owed by a transfer or report. A *lease* protects memory against a conflicting access. A *stripe* is a lock shared by operations on the same page. `SaveRestore` concerns game save folders, not quick save.

### Who has the current bytes?

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [Ownership](ownership/Ownership.tla) | A read must get current bytes, and copying, clearing, saving or losing a view must preserve ownership. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Take`, `Written`, `Save` | coherence |
| [ViewFlags](ownership/ViewFlags.tla) | Clean and exclusive flags must track ownership across full writes, copies, remaps and holder eviction. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Account`, `Renew`, `Alone`, `Clean` | coherence |
| [ExclusiveRange](ownership/ExclusiveRange.tla) | A partial draw may skip the ownership update only while its range is proved exclusive. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `KeepSole`, `PartNumber`; [nx2_coh_book_op.inc](../../src/video_core/nx2_coh_book_op.inc) `PartHeld` | coherence |
| [ExclusiveVersion](ownership/ExclusiveVersion.tla) | An exclusive-range shortcut must expire on relevant ownership changes, including changes represented by store bits. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `PartNumber`, `SayAlone`; [nx2_coh_book_op.inc](../../src/video_core/nx2_coh_book_op.inc) `ShortAccepted` | coherence |
| [CleanDraw](ownership/CleanDraw.tla) | A draw with clean inputs may skip bookkeeping only if its exclusive output remains valid through acceptance. | [nx2_coh_book_op.inc](../../src/video_core/nx2_coh_book_op.inc) `OpQuiet`, `QuietUnderWay`, `ShortAccepted` | coherence |
| [ConcurrentAccess](ownership/ConcurrentAccess.tla) | Lock-free flag reads, leases, page opening and submission must not expose stale bytes or circular waits. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Clean`, `Open`, `Stored`; [nx2_coh.cpp](../../src/video_core/nx2_coh.cpp) `StoreSectionEnd` | coherence |
| [AliasedOutputs](ownership/AliasedOutputs.tla) | When several outputs alias one place, merge only the outputs still entitled to write at acceptance. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Together`; [nx2_coh_book_op.inc](../../src/video_core/nx2_coh_book_op.inc) `KeepForMerge`; [vk_book_merge.cpp](../../src/video_core/renderer_vulkan/vk_book_merge.cpp) `Merge` | coherence |
| [PlanOnce](ownership/PlanOnce.tla) | Multiple bindings of one view must not cause the same byte to be planned twice. | [nx2_coh_op.cpp](../../src/video_core/nx2_coh_op.cpp) `Add`, `Take`, `Widen` | coherence |
| [RefusedTransfer](ownership/RefusedTransfer.tla) | Determine which read guarantees remain when the only current holder cannot transfer or save its bytes. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Refused`, `Take`, `Instead` | coherence |
| [RefusedWriter](ownership/RefusedWriter.tla) | Recheck who still holds the bytes before settling a writer whose transfer was refused. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Refused`, `Instead` | coherence |
| [LossCounter](ownership/LossCounter.tla) | Sample the loss counter before checking pages, and invalidate cached evidence when ownership changes. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `DropHolder`, `KeepMarked`, `Kept` | coherence |
| [CheckedRange](ownership/CheckedRange.tla) | Reuse a checked range only if no intervening loss invalidated the holder check. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `HoldsAll`, `Kept`, `KeepMarked` | coherence |
| [ProgramRead](ownership/ProgramRead.tla) | Recheck the full program after its length is known and validate cached hits against current memory. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `Entered`; [shader_cache.cpp](../../src/video_core/shader_cache.cpp) `ReadBookProgram`, `ProgramStillCurrent` (untracked) | coherence |
| [IndexCoverage](ownership/IndexCoverage.tla) | Index data used to prove an overwrite must agree with the data the GPU later reads. | [nx2_book_looks.inc](../../src/video_core/texture_cache/nx2_book_looks.inc) `ClearReachesAll`; [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `WindowReadPending` | coherence |
| [SnapshotValidity](ownership/SnapshotValidity.tla) | Reuse captured bytes only when ownership, outstanding window writes and change evidence still permit it. | [nx2_coh_book_decide.inc](../../src/video_core/nx2_coh_book_decide.inc) `ProveSnapshot`, `SnapshotStands`; [buffer_cache.h](../../src/video_core/buffer_cache/buffer_cache.h) `SameInMemory` | completion |

### Address mappings and backing lifetime

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [BackingMap](mappings/BackingMap.tla) | Ownership follows a backing allocation and offset, not a device address that can be reused. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `MovePlace`, `GivenAway`; [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `Place` | coherence |
| [Remap](mappings/Remap.tla) | Remapping must preserve sole copies and reconcile masks, pending reports and page reopening. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `Unmapped`, `Remapped`; [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `MovePlace` | coherence |
| [LastUnmap](mappings/LastUnmap.tla) | The last unmap and process exit must clear the old page's address and protection state. | [nx2_page_gate.h](../../src/common/nx2_page_gate.h) `RemoveAddress`, `ForgetProcess`; [memory.cpp](../../src/core/memory.cpp) `ForgetAddresses` | guest-aliases |
| [GuestAliases](mappings/GuestAliases.tla) | Closing a physical page to writes must cover every guest alias. | [nx2_page_gate.h](../../src/common/nx2_page_gate.h) `AddAddress`, `ForEachAddress`; [device_memory_manager.inc](../../src/core/device_memory_manager.inc) `CloseOtherAddresses` | guest-aliases |
| [DeviceAliases](mappings/DeviceAliases.tla) | Publishing a device alias must not leave a window in which a protected page is writable. | [device_memory_manager.inc](../../src/core/device_memory_manager.inc) `AddDevicePage`, `GatherOtherAddresses`, `Map` | device-aliases |
| [LeaseDomain](mappings/LeaseDomain.tla) | Changing the lease domain must not introduce a lock cycle with a mapping change. | [hv_vm.cpp](../../src/core/arm/hypervisor/hv_vm.cpp) `Attach`, `Detach`, `LeaseDomainFor`; [nx2_direct_hook.h](../../src/common/nx2_direct_hook.h) `SetLeaseDomain` | device-aliases |
| [RegisterView](mappings/RegisterView.tla) | A view registered during a remap must not keep an address that is already leaving. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `Entered`, `Unmapped`, `Resolve` | coherence |
| [SparseBacking](mappings/SparseBacking.tla) | A sparse image must account for newly mapped or replaced backing before reusing a clean result. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `ImagePlaces`, `Remapped`; [texture_cache.h](../../src/video_core/texture_cache/texture_cache.h) `RefreshForBook` | coherence |
| [RetiredView](mappings/RetiredView.tla) | A departing view must retain its sole bytes by backing until they are transferred or released. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Leave`, `HolderGoes`, `Sole`; [nx2_coh_book_saves.inc](../../src/video_core/nx2_coh_book_saves.inc) `Leaving` | coherence |
| [TiledImageOrder](mappings/TiledImageOrder.tla) | A tiled image keeps the declared byte order from creation through subsequent copies and reads. | [nx2_tile_order.cpp](../../src/video_core/nx2_tile_order.cpp) `Declare`; [texture_cache.h](../../src/video_core/texture_cache/texture_cache.h) `InsertImage` | tiled-images |
| [QueueOwnership](mappings/QueueOwnership.tla) | Queued mapping work must keep the original address space and page tables alive. | [gpu_thread.cpp](../../src/video_core/gpu_thread.cpp) `RunPageTableChange`; [gpu_thread.h](../../src/video_core/gpu_thread.h) `RunCommand` | command-queue |

### Page protection and store tracking

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [PageClosure](pages/PageClosure.tla) | Mapping changes must not reopen a page still needed by a live view, retired view or save. | [nx2_coh_book_gate.inc](../../src/video_core/nx2_coh_book_gate.inc) `CloseFor`, `GateMoves`, `PageClosed` | coherence |
| [PageObligations](pages/PageObligations.tla) | Each live view and pending save must keep its page closed until its obligation is released exactly once. | [device_memory_manager.inc](../../src/core/device_memory_manager.inc) `TakeDebt`; [nx2_coh_book_gate.inc](../../src/video_core/nx2_coh_book_gate.inc) `GateSettles`, `GiveBack` | coherence |
| [PageInteractions](pages/PageInteractions.tla) | Page masks, pending reports, holder eviction and reopening must agree on who has each byte. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Open`, `KeepRoom`; [nx2_coh_book_mask.inc](../../src/video_core/nx2_coh_book_mask.inc) `Fold` | coherence |
| [OpenPage](pages/OpenPage.tla) | Reopening a page must account for pending report bytes and concurrent stores. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Open`, `ReportEnds`; [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `Opened` | coherence |
| [PageReuse](pages/PageReuse.tla) | A pending copy back must not write into memory after the allocator gives it to a new owner. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `GivenAway`, `Landing`; [memory.cpp](../../src/core/memory.cpp) `MarkAndStoreAt` | coherence |
| [StoreFault](pages/StoreFault.tla) | A faulting store may take over bytes only after reconciling outstanding saves and page protection. | [nx2_coh_book_step3.inc](../../src/video_core/nx2_coh_book_step3.inc) `ForcedOpen`; [vk_rasterizer.cpp](../../src/video_core/renderer_vulkan/vk_rasterizer.cpp) `TryForceOpen` | coherence |
| [StoreMask](pages/StoreMask.tla) | A store using a page bit must recheck the page state and survive conversion to explicit ranges. | [nx2_coh_book_mask.inc](../../src/video_core/nx2_coh_book_mask.inc) `LeaveBits`, `Fold`, `SetWord` | coherence |
| [MixedPage](pages/MixedPage.tla) | A named page shared with memory must distinguish newly stored bytes from bytes already fetched. | [nx2_coh_book_mask.inc](../../src/video_core/nx2_coh_book_mask.inc) `Share`, `TakeBits`, `WriteMixed` | coherence |
| [BlockMark](pages/BlockMark.tla) | A block mark may stand for all pages only while each still belongs to the same view and mapping edge. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `ForgetBlock`, `AllMarked`, `MarkPages` | coherence |
| [WholePage](pages/WholePage.tla) | A whole-page mark must imply that the view holds every byte, including concurrent store effects. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `MarkPages`, `AllMarked`, `Covered` | coherence |
| [MarkedPage](pages/MarkedPage.tla) | Skipping a marked page must agree with the ordinary ownership walk at the page decision. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Marked`, `Take`; [nx2_coh_book_mask.inc](../../src/video_core/nx2_coh_book_mask.inc) `PassesOver` | coherence |
| [PartialRepair](pages/PartialRepair.tla) | After omitting marked pages, repair the remaining requested bytes without claiming anything outside the request. | [nx2_coh_op.cpp](../../src/video_core/nx2_coh_op.cpp) `Take`; [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `MarkedUntil`, `Thin` | coherence |
| [ReaderPages](pages/ReaderPages.tla) | A page whose GPU write was not copied back at a fence must not expose stale bytes to readers. | [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `TellEarly`, `AccessTick`; [vk_rasterizer.cpp](../../src/video_core/renderer_vulkan/vk_rasterizer.cpp) `OpenForBook` | coherence |
| [ReaderLifetime](pages/ReaderLifetime.tla) | Returning a page must retire its reader marks without allowing an old reader to mark the new allocation. | [nx2_early_done.h](../../src/common/nx2_early_done.h) `GivenAway`, `MarkForGood`, `MarkRound` | completion |

### Copies, DMA and write-back

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [CopyMirror](copies/CopyMirror.tla) | A device copy, its CPU mirror and its completion signal must agree about the bytes copied. | [nx2_coh_book_decide.inc](../../src/video_core/nx2_coh_book_decide.inc) `CaptureMirror`, `MirrorLands`; [buffer_cache.h](../../src/video_core/buffer_cache/buffer_cache.h) `DMACopy` | coherence |
| [AliasCopy](copies/AliasCopy.tla) | An internal alias copy must account for overwritten holders without inventing a guest write. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `BufferJoined`, `ImageCopied`; [nx2_coh_book_step3.inc](../../src/video_core/nx2_coh_book_step3.inc) `Joined` | coherence |
| [DeviceQueue](copies/DeviceQueue.tla) | A recorded command is not yet executed; window reads, writes, saves and fences must respect that separation. | [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `NoteGpuAccess`, `WindowReadPending`; [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `MayWindow` | coherence |
| [DeviceDma](copies/DeviceDma.tla) | Distinguish immediate source sampling from a later device read, and leave no pending write after refusal. | [buffer_cache.h](../../src/video_core/buffer_cache/buffer_cache.h) `DMACopyDirect`, `DirectDmaCopy`, `PublishGuestWrite` | coherence |
| [WriteBackTicket](copies/WriteBackTicket.tla) | A save ticket must identify the original backing and copy only bytes still owed there. | [nx2_coh_book_decide.inc](../../src/video_core/nx2_coh_book_decide.inc) `LandTicket`; [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `Landing`, `Landed` | coherence |
| [PublishPayload](copies/PublishPayload.tla) | A CPU observing a published sequence number must not see an older payload preceding it. | [nx2_coh_book_saves.inc](../../src/video_core/nx2_coh_book_saves.inc) `ForSaveRuns`, `LandSave`; [vk_book_saves.cpp](../../src/video_core/renderer_vulkan/vk_book_saves.cpp) `Land` | coherence |
| [RowStaging](copies/RowStaging.tla) | Keep each staging allocation protected through row copies, upload and the required barrier. | [texture_cache.h](../../src/video_core/texture_cache/texture_cache.h) `StagingWindow`, `UploadImageRows`; [vk_texture_cache.cpp](../../src/video_core/renderer_vulkan/vk_texture_cache.cpp) `UploadMemory` | staging |
| [SaveAllocation](copies/SaveAllocation.tla) | Failure to allocate space after naming a save must not discard the only copy or leak its page obligation. | [nx2_coh_book_saves.inc](../../src/video_core/nx2_coh_book_saves.inc) `Leaving`, `EndSave`; [vk_book_saves.cpp](../../src/video_core/renderer_vulkan/vk_book_saves.cpp) `Room` | save-allocation |
| [ImagePadding](copies/ImagePadding.tla) | A save cannot credit memory for image padding merely because the saving image has no texel there. | [nx2_coh_book_texels.inc](../../src/video_core/nx2_coh_book_texels.inc) `PlacesBare`, `NobodyShows`; [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `LandedWithout` | completion |
| [DeferredLayer](copies/DeferredLayer.tla) | Reuse a deferred layer-load decision only while the underlying mapping and ownership evidence remain valid. | [nx2_coh_book.cpp](../../src/video_core/nx2_coh_book.cpp) `KeepLater`, `KeepLoad`; [nx2_coh_book_decide.inc](../../src/video_core/nx2_coh_book_decide.inc) `LoadsLayers` | completion |

### Query reports, releases and store reservations

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [ReportStores](reports/ReportStores.tla) | A delayed report must respect intervening command-stream stores to the count and timestamp separately. | [query_cache.h](../../src/video_core/query_cache/query_cache.h) `StoreReport`, `InvalidateOlder`, `WriteReport` | report-stores |
| [QueryCopy](reports/QueryCopy.tla) | A delayed query copy may use only the report that still owns the bytes. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `ReportWritten`, `ReportOver`; [query_cache.h](../../src/video_core/query_cache/query_cache.h) `WriteReport` | coherence |
| [ReportObligations](reports/ReportObligations.tla) | Early completion must leave the page protected until outstanding report obligations are met. | [fence_manager.h](../../src/video_core/fence_manager.h) `NoteReportsDue`; [device_memory_manager.inc](../../src/core/device_memory_manager.inc) `OwePages`, `EndReports` | completion |
| [ReportWait](reports/ReportWait.tla) | A reader must wait for the reports covered by the announced completion before using their bytes. | [device_memory_manager.inc](../../src/core/device_memory_manager.inc) `OnlyLaterReportsLocked`, `ReadsWait`; [fence_manager.h](../../src/video_core/fence_manager.h) `WaitPage` | completion |
| [ReleaseCoverage](reports/ReleaseCoverage.tla) | A release must protect the writes it promises even outside the first page of a semaphore region. | [nx2_held_words.h](../../src/video_core/nx2_held_words.h) `Enter`, `Land`; [vk_rasterizer.cpp](../../src/video_core/renderer_vulkan/vk_rasterizer.cpp) `TellWord` | completion |
| [DelayedWord](reports/DelayedWord.tla) | A held release or reduction must not overwrite a new owner of the page. | [nx2_coh_book_feed.inc](../../src/video_core/nx2_coh_book_feed.inc) `GivenAway`, `TakeReport`; [nx2_held_done.h](../../src/video_core/nx2_held_done.h) `LandHeldIn` | completion |
| [MacroStores](reports/MacroStores.tla) | Macro writes and reductions must reach guest memory exactly once in command order. | [draw_prep.cpp](../../src/video_core/draw_prep.cpp) `MmeStore`; [memory_manager.cpp](../../src/video_core/memory_manager.cpp) `ReduceWord`, `WriteBlock` | command-queue |
| [ReservationWord](reports/ReservationWord.tla) | A report store and first page lease must arbitrate on one atomic word without losing a wakeup. | [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `DeviceWriteBegin`, `DeviceWriteEnd`, `StoreEnds` | completion |
| [AdmissionGate](reports/AdmissionGate.tla) | Once admission collides with a report, new reservations must not postpone it indefinitely. | [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `DeviceWriteBegin`, `StoreEnds`; [device_memory_manager.inc](../../src/core/device_memory_manager.inc) `LeasesReach` | completion |

### Descriptors and pipeline publication

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [RootFootprint](descriptors/RootFootprint.tla) | Predicted graphics writes must cover the slots reached through root tables. | [maxwell_3d.h](../../src/video_core/engines/maxwell_3d.h) `RootTables`; [draw_prep.cpp](../../src/video_core/draw_prep.cpp) `CaptureSync`, `ApplySync` | RootFootprint |
| [RootLayout](descriptors/RootLayout.tla) | Compute variants must distinguish local-memory layouts when the program depends on them. | [shader_environment.cpp](../../src/video_core/shader_environment.cpp) `LocalMemorySize`; [draw_prep.cpp](../../src/video_core/draw_prep.cpp) `ComputeKey` | RootLayout |
| [RootSlots](descriptors/RootSlots.tla) | Resolve root slots from current bindings, distinguishing direct values, indirect entries and absent slots. | [buffer_cache.h](../../src/video_core/buffer_cache/buffer_cache.h) `BindGraphicsRootStorageBuffer`, `SettleDeferredPointer`; [draw_prep.cpp](../../src/video_core/draw_prep.cpp) `PredictPointer` | descriptors |
| [PipelineNotification](descriptors/PipelineNotification.tla) | Publish the build result and notify waiters before another thread can destroy the pipeline. | [vk_compute_pipeline.cpp](../../src/video_core/renderer_vulkan/vk_compute_pipeline.cpp) `OnBuilt`; [vk_compute_pipeline.h](../../src/video_core/renderer_vulkan/vk_compute_pipeline.h) `BuildOver` | descriptors |
| [VariantHandoff](descriptors/VariantHandoff.tla) | Adopting an exact variant must neither displace an existing exact entry nor serve a stale translation. | [vk_pipeline_cache.cpp](../../src/video_core/renderer_vulkan/vk_pipeline_cache.cpp) `Install`, `RebuildIfUnboundSlotFilled` | descriptors |
| [ProgramFamily](descriptors/ProgramFamily.tla) | Publishing only changed dependencies must retain all relevant members of a shared program family. | [draw_prep.cpp](../../src/video_core/draw_prep.cpp) `ComputeFamily`, `ObserveComputeFamily`, `PrepPublishCompute` | descriptors |
| [StageWriters](descriptors/StageWriters.tla) | A later binding must not hide a possible writer retained by another stage. | [draw_prep.cpp](../../src/video_core/draw_prep.cpp) `AddSlots`, `PredictGraphics`, `PredictStorage` | descriptors |

### GPU retirement, fences and shutdown

| Model | Rule or question | Source entry points | Binding group |
|---|---|---|---|
| [RetirementSplit](lifetime/RetirementSplit.tla) | A refused GPU wait is not completion. | [vk_master_semaphore.cpp](../../src/video_core/renderer_vulkan/vk_master_semaphore.cpp) `ReleaseWaiters`, `Refresh` | RetirementSplit |
| [RetirementAuthority](lifetime/RetirementAuthority.tla) | A wait does not by itself give a caller authority to touch retired memory. | [memory.cpp](../../src/core/memory.cpp) `TryHostAccess`, `RetireBacking`; [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `WaitBacking` | RetirementAuthority |
| [RetirementGroup](lifetime/RetirementGroup.tla) | Refusing a multi-part mapping must not treat a partial retirement as success. | [k_page_table_base.cpp](../../src/core/hle/kernel/k_page_table_base.cpp) `Operate`, `HoldInFlight`; [k_memory_manager.cpp](../../src/core/hle/kernel/k_memory_manager.cpp) `TryClose` | RetirementGroup |
| [RevocationAck](lifetime/RevocationAck.tla) | On the generation fallback, the virtual CPU and revoker must not both miss the other's update. This does not cover successful API invalidation or completion of a requested recheck. | [hv_vm.h](../../src/core/arm/hypervisor/hv_vm.h) `SetInGuest`, `TlbGeneration`; [hv_vm.cpp](../../src/core/arm/hypervisor/hv_vm.cpp) `EnterGuest`, `AcknowledgeRevocation` | RevocationAck |
| [RestoreProtection](lifetime/RestoreProtection.tla) | Reinstall lost protections and acknowledge them on the cores before relying on a direct-memory lease. | [vk_direct_memory.cpp](../../src/video_core/renderer_vulkan/vk_direct_memory.cpp) `AcknowledgeProtection`, `Acquire` | coherence |
| [FenceExitOwner](lifetime/FenceExitOwner.tla) | Cancellation must wake the fence worker and leave shutdown with a single owner. | [fence_manager.h](../../src/video_core/fence_manager.h) `StopFenceThread`, `ReleaseThreadFunc` | FenceExitOwner |
| [SaveRestore](lifetime/SaveRestore.tla) | An interrupted save-folder swap, creation or removal must have an unambiguous recovery. | [save_history.cpp](../../src/frontend_common/save_history.cpp) `Restore`, `RecoverAtStart`, `RollBack` | SaveRestore |
| [WaitProgress](lifetime/WaitProgress.tla) | A core waiting for a page must progress without another guest command under the stated fairness assumptions. | [fence_manager.h](../../src/video_core/fence_manager.h) `HandOverFence`, `WaitPage`, `WakePageWaiters`; [vk_rasterizer.cpp](../../src/video_core/renderer_vulkan/vk_rasterizer.cpp) `BringOwed` | completion |
| [FenceJoin](lifetime/FenceJoin.tla) | Joining a completion to the last queued fence must not let it overtake earlier work. | [fence_manager.h](../../src/video_core/fence_manager.h) `JoinLastFence`, `SignalHeldFence` | completion |
| [PendingWrites](lifetime/PendingWrites.tla) | A page must not be returned while any fragment of a GPU write to it can still run. | [mark_ticks.h](../../src/video_core/buffer_cache/mark_ticks.h) `Note`, `Any`; [buffer_cache.h](../../src/video_core/buffer_cache/buffer_cache.h) `NoteGpuMark`, `PendingReadbackTick` | pending-writes |
