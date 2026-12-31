<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Shortcuts that failed in the models

Each row describes a failing configuration, not a claim that the current emulator contains the fault. Reproduce one with `python3 run.py PageReuse --case again-only --trace`, substituting the model and case below.

| Idea | Counterexample | Model and case | Broken rule |
|---|---|---|---|
| Recheck that a write-back is still owed instead of locking the page through the copy. | Even the second check can finish before the page changes hands. An old save overwrites the new owner's store. | [PageReuse](pages/PageReuse.tla) `again-only` | `NewOwner` |
| Let the CPU sample the generation while its announcement is still pending. | The CPU sees the old generation, then the revoker sees the CPU as outside. Neither notices the other's change. | [RevocationAck](lifetime/RevocationAck.tla) `LDAPR` | `NoDoubleMiss` |
| Always keep the last output when two outputs cover the same memory. | Only the earlier output actually writes. Choosing the later output loses that write. | [AliasedOutputs](ownership/AliasedOutputs.tla) `last-2` | `Right` |
| Check the destination of a delayed reduction, unlock, then write. | The page can be returned and used by someone else between the check and the write. | [DelayedWord](reports/DelayedWord.tla) `bad-no-stripe-reduce` | `Foreign` |
| Publish the payload number separately from data still waiting to land. | A reader can see the new number and then read older data. | [PublishPayload](copies/PublishPayload.tla) `long-number-in-the-rest` | `Right` |
| Wait for a fence without ensuring that the outstanding work gets a fence. | The last guest command can leave a core waiting forever. No further command is guaranteed to arrive. | [WaitProgress](lifetime/WaitProgress.tla) `bad-no-fence` | `Goes` |
