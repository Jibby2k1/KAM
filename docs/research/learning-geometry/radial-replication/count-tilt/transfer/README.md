# What transferred to wire stories and reviews?

A 50/50 blend beat both components in all eight transfer tests. On Reuters, dot perplexity fell from 124.19 for the better component to 97.29. On movie reviews it fell from 155.10 to 124.43. The learned gate improved on a constant weight on reviews but hurt on Reuters in all nine starts for both architectures. Stronger smoothing with a refitted constant weight beat the original static blend in all four tests. These sources are new to this comparison and appeared in other KAM studies.

| Perplexity ↓ | Wire dot | Wire radial | Reviews dot | Reviews radial |
|---|---:|---:|---:|---:|
| Counts | 158.75 | 158.75 | 155.10 | 155.10 |
| Decoder | 124.19 | 123.44 | 203.41 | 198.56 |
| Equal blend | 97.29 | 96.85 | 124.43 | 123.30 |
| Constant weight | 100.93 | 100.23 | 124.40 | 123.39 |
| Learned gate | 104.21 | 103.54 | 121.84 | 120.80 |
| Stronger smoothing alone | 134.90 | 134.90 | 133.91 | 133.91 |
| Stronger smoothing with its own constant weight | 99.57 | 98.89 | 119.62 | 118.88 |

The better component switched between corpora. The equal blend still helped in both. The logistic gate passed only four of twelve comparisons. Against the static blend, the dot gate saved 0.02076 nats on reviews [0.01862, 0.02288] and lost 0.03195 on Reuters [0.02755, 0.03626]. Both intervals are adjusted. Its learned reliance on entropy, disagreement and frequency did not provide a reliable way to combine predictions across sources. The stronger smoothing arm changed both the count distribution and the fitted neural share, so the comparison cannot isolate either change. No radial advantage was tested.

Each source contributes 1,024 articles and 153,600 next tokens. These are the frozen first 151 tokens of each eligible document. No document hashes or contiguous 32-token sequences overlapped the screened reference sets. Length selection favors longer wire stories. No review class balancing was applied. No guarantee of independent authors or events. See the [sampling design](SAMPLING.md) and [selection checks](audit.log).

All 18 decoder replays matched archived traces and dev coefficients exactly. The same static and logistic weights were used on both corpora. The 28 comparisons retain the 44-slot Bonferroni correction in the [protocol](REPLICATION.md). Neither residual qualified for the remaining 16 slots. The bootstrap resamples nine starts and 32 blocks of 32 documents per corpus. The [scores](scores.csv) exponentiate mean loss. The [tests](tests.csv) use positive savings for better predictions. Private documents and model receipts are excluded. The scoring script uses the independent count reference in the adjacent correction study.
