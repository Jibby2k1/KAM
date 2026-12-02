# Independent WikiText key-direction replication

The earlier TinyStories fit found a small secondary improvement from shaping keys with norm-restored SiLU. This replication freezes a separately qualified WikiText-103 byte corpus from the publisher's training archive. It uses 160,000 unique fitting windows, a 256-article development panel and a 256-article held panel, with one 129-byte window per scoring article and 32,768 supervised bytes per checkpoint. The source excludes all exact aligned-window duplicates and prior corpus overlap before assigning roles. The three 10,000,128-parameter arms share their initial parameters and training tape within each of three seeds. They use the same 128-byte context, eager AdamW and L4 BF16 Flash SDPA. Only the fixed key map differs.

| Budget and held metric | Identity | First layer key shaping | All layers key shaping |
| --- | ---: | ---: | ---: |
| 4,883 updates, byte NLL ↓ | **1.38536** | 1.38701 | 1.38829 |
| 4,883 updates, byte perplexity ↓ | **3.99626** | 4.00288 | 4.00797 |
| 4,883 updates, next-byte accuracy ↑ | 59.4096% | **59.4248%** | 59.3424% |
| Matched optimizer time, byte NLL ↓ | **1.35569** | 1.36307 | 1.36546 |
| Matched optimizer time, byte perplexity ↓ | **3.87946** | 3.90818 | 3.91754 |
| Matched optimizer time, next-byte accuracy ↑ | **60.1664%** | 59.9559% | 59.8918% |
| Median training labels/s at fixed exposure ↑ | **212,005** | 205,916 | 195,210 |

At fixed exposure, all-layer shaping increases loss by **+0.00293 [0.00036, 0.00551]** nats per byte. One of three seeds favors shaping, and the preregistered improvement gate misses. At matched optimizer time, first-layer shaping increases loss by **+0.00738 [0.00407, 0.01061]**, with higher loss in every seed. It passes the separate noninferiority test against all-layer shaping. First layer minus all-layer loss is **−0.00239 [−0.00591, 0.00096]**, with the upper endpoint below **+0.003**. These intervals resample 256 article groups while giving fixed equal weights to the three paired seeds.

At equal exposure, all arms score checkpoints after exactly **10,000,384** training labels. Identity reaches **6,176–6,304** updates at the audited approximately 60-second boundary, first-layer shaping reaches **6,016–6,144**, and all-layer shaping reaches **5,664–5,792**. Median synchronized optimizer-loop time for fixed exposure is **47.17 / 48.57 / 51.23 seconds**. These timings include the training loop and separately account for development and serialization. The fixed-exposure result isolates the map at matched data. The time-matched gap also includes the opportunity cost of fewer updates.

The evidence concerns key shaping in a small bank-free comparator on these byte windows. The TinyStories secondary effect fails to transfer. Whole-corpus publisher-token perplexity and pretrained KAM adapter results have separate protocols.

## Custody and replay

HPG UF DSI L4 fit array `53764134` completed all three seeds in **3:11 / 3:12 / 3:14**. CPU audit `53765878` completed in **0:33** and independently verified all 63 regular checkpoints, nine timed checkpoints, complete AdamW states, fixed training-prefix commitments, and usable time brackets in all seeds. After the fit seal `a93b4237…`, the separate CPU role release `53766219` completed in **0:20**. UF DSI L4 held scorer `53766366` completed in **0:15** with private held wire receipt `ceff2c49…`. All jobs exited `0:0`.

[Aggregate metrics and locked decisions](held-aggregate.json) · [Source qualification](../wikitext_key_direction_source/README.md) · [Fit handoff](fit-stage/FIT_HANDOFF_E249.md) · [Held handoff](held-stage/HELD_HANDOFF_E249.md) · [Checksums](SHA256SUMS)
