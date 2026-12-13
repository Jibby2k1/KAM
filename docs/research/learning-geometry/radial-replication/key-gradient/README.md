# Can the same prediction rule teach two different lessons?

On five text sources, training both layers with the key-length derivative lowered calibrated perplexity from 166.11 to 163.23. The second layer alone beat the first alone in all nine starts on loss and eight on rank. Neither municipal transcripts nor textbooks established a layer preference. None of the five comparisons passed across all three previously evaluated panels.

![Learning curves](learning.png)

## One extra term

A query scores a key by taking their dot product and subtracting half the squared key length, before scaling. Keep that forward calculation identical. During learning, let each layer either differentiate the length penalty or treat it as a constant. All gradients through the dot product remain active.

For one key, collect the scaled derivatives from all queries into weights $g_i$. With the penalty detached the gradient is $x=\sum_i g_i q_i$. Restoring it gives $y=x-(\sum_i g_i)k$. For example, take $x=(1,1)$, $k=(2,0)$ and $\sum_i g_i=1$. Then $y=(-1,1)$. The signal turns 90 degrees without changing length. The component perpendicular to the key stays fixed. This is a local statement before projection, clipping and AdamW. The [Lean analysis](proof/README.md) proves the identity for fixed incoming weights. Five [numerical fixtures](fixture.py) check the implementation separately.

## How large was the change?

Calibrated perplexity at update 2048. Lower is better. The letters identify the files' training conditions. D is a matched dot model from the original runs.

| Evaluation panel | Both C | Neither N | First only A | Second only B | Dot D |
|---|---:|---:|---:|---:|---:|
| Five text sources |163.23|166.11|165.51|163.77|165.82|
| Municipal transcripts |166.85|166.38|165.90|166.58|171.67|
| Seven textbooks |176.52|178.03|177.49|176.42|180.31|

![Paired comparisons](endpoints.png)

On text, both versus neither saved 17.45 millinats per target [3.52, 34.59] and reduced mean log rank by 15.06 thousandths [4.79, 29.66]. Second alone versus first alone saved 10.59 [2.47, 22.88] and reduced log rank by 7.02 thousandths [0.29, 18.17]. Adding the second derivative path to the first helped on both metrics. Adding the first to the second remained uncertain. Blocking both paths left the comparison with dot unresolved in every panel. The plots show savings, while the CSV files report first minus second.

The early separation is easy to overinterpret. At update 128 the full gradient saved 38.57, 27.15 and 19.57 millinats on text, speech and books. By 512 speech had reversed. At 2048 the corresponding savings were 17.45, −2.78 and 8.54. Top-one accuracy moved by +0.095, −0.158 and +0.081 percentage points. On text, tokens seen at least ten times contributed 17.24 of the 17.45 saved, weighted by frequency. The loss interaction C−A−B+N was +0.30, +4.53 and +3.59 millinats, negative in 5, 4 and 3 of nine starts respectively. These secondary observations do not establish synergy or a per-token frequency effect.

## What was matched

Nine starts, width 192, two blocks, 32 windows of 150 targets per update, 9,830,400 target presentations per fit. Cross-fitted count guidance ended after 1,024 updates. The next 1,024 used ordinary training. Temperatures came from development data. Evaluation used 256 windows per text source, 616 municipal meetings and 880 textbook modules, each with 150 targets. Average within source, then equally across sources in each panel. These panels were already open.

The [registered design](PLAN.md) required both endpoints in each panel, eight favorable starts and exclusion of zero by Bonferroni-adjusted bootstrap intervals across 30 comparisons. The 180,000 paired draws resampled starts and text blocks, shared calendar months or chapters within books. The source sets remain fixed. Previous frozen score edits measure sensitivity at inference. Retraining here changes the entire learning trajectory. Neither experiment alone establishes how a larger decoder learns.

[Scores](scores.csv) · [Comparisons](tests.csv) · [Sources](sources.csv) · [Independent checks](verify.log) · [Analysis](analysis.py) · [Secondary analysis](secondary.py)

Eight single-L4 jobs used 1,497 GPU seconds. The independent audit verified 36 training runs, original controls, all 105 trajectory rows, 525 source rows and 30 comparisons. The plotting script works from the aggregate tables. Training and audit scripts require the original local input arrays and run receipts, excluded from this aggregate release.
