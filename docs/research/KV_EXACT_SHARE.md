# How much of older attention should stay exact?

**Keeping more older records exact improved prediction at every tested allocation.** At virtually identical storage, 48 exact records plus 15 summaries gives the strongest hybrid on both opened panels. It still trails 64 exact records. A separate append-only test shows that a bounded bank can closely reproduce its batch-built version. Choosing which records stay exact is the larger unresolved problem. [Previous exact-and-summary experiment](KV_MIXED_MEMORY.md)

![Prediction against 64 exact records improves with more exact slots. Residual summaries add their largest gains when few exact records remain.](../demo/kv-exact-share.png)

| Exact slots in the hybrid | Web gain vs exact64 | Scotland gain vs exact64 | Web gain from residual summaries | Scotland gain from residual summaries |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −0.01451 [−0.01998, −0.00952] | −0.04083 [−0.06131, −0.02464] | +0.01173 [0.00905, 0.01456] | +0.02052 [0.01436, 0.02767] |
| 16 | −0.00963 [−0.01381, −0.00601] | −0.02858 [−0.04272, −0.01649] | +0.00628 [0.00423, 0.00836] | +0.00784 [0.00537, 0.01053] |
| 32 | −0.00564 [−0.00885, −0.00290] | −0.01741 [−0.02809, −0.01024] | +0.00298 [0.00125, 0.00473] | +0.00285 [0.00051, 0.00646] |
| 48 | −0.00227 [−0.00444, −0.00029] | −0.01053 [−0.01628, −0.00498] | +0.00171 [0.00028, 0.00321] | −0.00041 [−0.00329, 0.00328] |

Gains are reductions in ordinary next-token loss in nats/token, with simultaneous paired intervals. To isolate the contribution of the summaries, remove them while keeping the same exact records. The 48-slot mixture gains **+0.00031 [−0.00225, 0.00291]** versus exact64 on older-absent web targets, and **−0.00210 [−0.00637, 0.00523]** on Scotland. Its ordinary web interval crosses the registered −0.003 margin, so no hybrid qualifies for a fresh transfer stage. The two panels contain **23,680 / 9,391** ordinary and older-absent web targets across 160 host groups and **8,192 / 2,263** Scottish targets across eight council pairs.

All hybrids retain 63 physical key/value slots plus residual counts for **5.91 MiB** across the 12 edited layers. Each source record contributes to exactly one exact or summarized slot. Exact64 uses **6.00 MiB**. The 48-record hybrid has ordinary perplexity **9.795 / 13.173**, versus **9.772 / 13.035** for exact64.

## What happens when older records arrive incrementally?

The append test keeps the first old record and the latest 47. An evicted record goes into exactly one of 15 groups. Its group is determined by a fixed angle of the key's two coordinates averaged across heads. The bank stores a BF16 mean key, a BF16 mean value and an integer count for each group. Each update reads only the current packet and the new chunk. To isolate update error, compare with a one-shot packet with the very same policy and assignments.

The streaming packets preserve exactly the same retained records and group counts as the one-shot build. The ordinary loss difference between any stream and its one-shot counterpart is at most **0.00053 nats/token** in these paired panel means. The older-absent differences are at most **0.00043**. On web, key/value RMS error from rounding is **0.00983 / 0.00254** with 16-record append chunks, and **0.00662 / 0.00173** with 64-record chunks. Both pass the numeric replay thresholds. The one-shot FIFO policy already trails the prefix-voted 48-record hybrid by **0.00881 [0.00190, 0.01500]** ordinary nats/token on web and **0.02545 [0.01235, 0.03743]** on Scotland. In this comparison the selection-policy gap is substantially larger than the rounding drift. The replay streams native keys and values from a frozen offline donor. The evidence covers the bounded memory update at one history length.

Lean verifies three facts for a fixed group assignment. Merging count and sum leaves the exact arithmetic mean independent of chunking. A previous mean error is scaled by the old fraction of the updated count before the new rounding. A two-record mean cannot recover the identity of the first record for every pair. That last fact is why retaining a representative and retaining a recoverable original are distinct memory designs. [Lean proof](StreamMean.lean) · [Axiom audit](StreamMean.audit)

The corrected non-Bala HiPerGator array **55153396** passed the append and reader fixture and completed both deterministic panels. All four common controls exactly reproduce archived scores. Initial array **55153333** stopped before scoring because the transferred reader built too few unit weights when exact slots outnumbered summarized slots. The corrected reader constructs one unit weight per exact slot. [Web audit](kv-exact-share-web.json) · [Scottish audit](kv-exact-share-scot.json)
