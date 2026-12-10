# Can attention decide which older records should stay exact?

**Attention-based retention improves ordinary prediction over keeping the most recent records.** The improvement holds in both opened text panels at both tested history lengths. Persistent scores keep substantially older records, but the extra predictive gain over using only the latest chunk of votes remains unresolved on web text. [Previous exact-budget and append comparison](KV_EXACT_SHARE.md)

![Paired prediction gains over recency and the ages retained by each policy across later layers](../demo/kv-causal-admission.png)

| Ordinary loss reduction | Web 383 older | Web 767 older | Scotland 383 older | Scotland 767 older |
| --- | ---: | ---: | ---: | ---: |
| Persistent attention vs FIFO | +0.00902 [0.00136, 0.01497] | +0.00796 [0.00018, 0.01359] | +0.02649 [0.00582, 0.04602] | +0.02817 [0.01267, 0.04342] |
| Latest-chunk attention vs FIFO | +0.00786 [0.00330, 0.01210] | +0.00650 [0.00187, 0.01035] | +0.01735 [0.00882, 0.02903] | +0.01480 [0.00858, 0.02434] |
| Persistent vs latest-chunk attention | +0.00116 [−0.00383, 0.00581] | +0.00146 [−0.00297, 0.00552] | +0.00913 [−0.01047, 0.02583] | +0.01338 [0.00069, 0.02630] |
| Persistent attention vs rotated votes | +0.01372 [0.00930, 0.01902] | +0.01153 [0.00739, 0.01583] | +0.03221 [0.01597, 0.05023] | +0.02820 [0.00997, 0.04780] |

Values are paired reductions in next-token loss, in nats/token, with simultaneous intervals across histories and metrics. The ordinary target sets are identical across history lengths within each panel: 23,680 tokens across 160 web host groups and 8,192 across eight Scottish council pairs. The older-absent subset varies with the length. At 767 older tokens, persistence improves older-absent loss over FIFO by **+0.00697 [0.00125, 0.01267]** on web and **+0.00904 [−0.00029, 0.02084]** on Scotland. The registered web criterion required an advantage over the latest-chunk rule as well as over FIFO and rotated votes. Persistence misses that criterion.

At 767 older tokens, ordinary perplexity for FIFO, persistent attention, batch-voted 48 exact plus 15 summaries, and 64 exact records is **9.884, 9.805, 9.795, 9.772** on web and **13.519, 13.143, 13.173, 13.035** on Scotland. The 767-token comparisons of persistent attention with either batch reference remain unresolved on both panels.

## What the streaming bank observes

The bank keeps the first older record, the newest 16, and up to 31 other exact records. It also keeps 15 residual summaries. Each 16-record append updates exact-record priorities using attention from older queries that have already arrived. Queries cannot vote for future or current records. Evicted originals enter a residual summary once. The next update reads only the resident state and new chunk. It never retrieves an original from a summary. The persistent packet is **6,196,968 bytes**, including 3,456 bytes for resident IDs and priorities, under the **6,291,456-byte** exact64 ceiling across 12 later layers.

At 767 older tokens, the unpinned exact records average **105 / 124** tokens of age under the persistent rule on web and Scotland, **42 / 44** under latest-chunk attention, and **23 / 23** under FIFO. Rotating votes retains even older records, about **209 / 212** tokens of age, but degrades prediction relative to the persistent rule. Persistent attention overlaps **50% / 46%** of the non-anchor slots in the batch-voted reference, compared with **19% / 16%** for FIFO. The ordinary gain over FIFO has no resolved change between the two tested history lengths.

Lean verifies that, conditional on identical subsequent credits for a continuously resident record, an initial score difference decays by the decay factor raised to the number of updates. It also verifies that an evicted original cannot reenter if the only exact sources are resident and new records. The first result concerns a score recurrence. Which records the scheduler chooses depends on rankings and on the subsequent state. [Lean checks](AdmissionRecurrence.lean) · [Axiom audit](AdmissionRecurrence.audit)

The bounded controller consumes chunks of native Q/K/V produced from frozen causal donor states. The evidence covers admission and readout on those states. The shortened donor uses a contiguous crop and resets its position origin. The short-reference ordinary loss drifts by less than **0.00015 nats/token** across origins, while the five archived 767-token controls reproduce their scores exactly. Corrected HiPerGator array **55154175** passed the causal masking and continuation fixtures and completed both non-Bala replays. Initial array **55154094** hit a missing helper in the CPU fixture before scoring. [Web audit](kv-causal-admission-web.json) · [Scottish audit](kv-causal-admission-scot.json)
