# Which change helped the mixture?

Stronger smoothing improved the blend in all ten model–source comparisons at the original neural weight. Averaging both orders of change, refitting that weight on development articles gave back some of the gain in all ten. Both dot and radial decoders added value over smoothed counts. Full attention beat the short-window control in only one of ten tests with the same refitted weight and stronger smoothing. These five previously scored sources support complementary prediction at this scale. They leave the role of long-range retrieval unresolved.

![Savings and adjusted intervals](cross.png)

## Perplexity by source

| Source | Decoder | Original | Smooth only | Weight only | Both | Local, same weight | Local, refit | Smoothed counts |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | 100.93 | 98.03 | 103.17 | 99.57 | 100.66 | 99.33 | 134.90 |
| Reuters | radial | 100.23 | 97.45 | 102.32 | 98.89 | 100.32 | 99.20 | 134.90 |
| Reviews | dot | 124.40 | 119.61 | 125.31 | 119.62 | 116.15 | 115.63 | 133.91 |
| Reviews | radial | 123.39 | 118.85 | 124.26 | 118.88 | 115.86 | 115.43 | 133.91 |
| XSum | dot | 99.04 | 97.76 | 99.56 | 97.75 | 95.91 | 95.64 | 109.81 |
| XSum | radial | 98.28 | 97.10 | 98.78 | 97.11 | 95.61 | 95.38 | 109.81 |
| arXiv | dot | 114.05 | 109.46 | 115.59 | 110.20 | 111.60 | 111.04 | 128.70 |
| arXiv | radial | 113.90 | 109.39 | 115.30 | 110.03 | 110.77 | 110.27 | 128.70 |
| C4 | dot | 159.93 | 154.61 | 161.90 | 155.42 | 153.75 | 152.79 | 186.27 |
| C4 | radial | 159.21 | 154.08 | 161.04 | 154.82 | 153.20 | 152.41 | 186.27 |

Lower is better. The first four columns after decoder keep the full decoder fixed. Both means stronger smoothing with the neural share refitted on development documents. The local columns also use stronger smoothing.

| Change | Wins | Losses | Inconclusive |
|---|---:|---:|---:|
| Smoothing averaged over both orders | 10 | 0 | 0 |
| Weight averaged over both orders | 0 | 10 | 0 |
| Smoothing at the original weight | 10 | 0 | 0 |
| Weight change at original smoothing | 0 | 10 | 0 |
| Full vs local at original settings | 1 | 6 | 3 |
| Full vs local with stronger smoothing, same weight | 1 | 6 | 3 |
| Full vs local with stronger smoothing, own weights | 0 | 6 | 4 |
| Blend vs smoothed counts alone | 10 | 0 | 0 |

Loss counts apply the win rule in reverse as a descriptive check.

## Why the gate can point in the wrong direction

For a realized next token with decoder probability n and table probability c, the slope of log probability at an equal blend is 2(n − c)/(n + c). A positive mean slope favors increasing the decoder share near 50%. A negative slope favors decreasing it. This is a retrospective sensitivity, since it requires the answer.

We compared Reuters and movie reviews using the standard table. We binned count entropy in half-nat bands and prefix frequency into six ranges, weighting each cell by the smaller of the two source counts. The common mass was 78.1%. After matching, dot slopes averaged +0.157 on Reuters and −0.169 on reviews. Radial slopes averaged +0.161 and −0.155. Yet the dot gate gave the decoder 38.0% and 39.0% respectively. The radial gate gave it 38.6% and 39.7%. The average gate barely moved while the preferred direction around an equal blend reversed.

These descriptive comparisons leave differences within bins and in other features. An average share cannot measure whether a gate allocated weight correctly on individual examples. The effect of refitting also depends on which table we start from. On XSum with dot attention, refitting after smoothing improved perplexity slightly from 97.757 to 97.751 even though the average contribution across both orders was negative.

[Separate count-only analysis](escape/README.md) shows why smoothing itself helped. Across five sources, the two-token level accounted for 68–80% of the table's log-loss improvement.

## The four predictions

At a given target let p and q be the standard and more strongly smoothed count probabilities. The alternate table doubles the escape pseudo-count at both context depths. Let n be the decoder probability and a and b the original and refitted neural shares. Each development weight minimizes log loss on the same disjoint 512 news and 512 medical windows.

    M(p,a) = (1−a)p + an
    L(p,a) = −log M(p,a)
    smoothing saving = [L(p,a) − L(q,a) + L(p,b) − L(q,b)] / 2
    weight saving    = [L(p,a) − L(p,b) + L(q,a) − L(q,b)] / 2

Adding the last two lines cancels the middle predictions. The result is exactly the original loss minus the new loss. The allocation depends on the convention of giving both orders equal weight. The [Lean proof](Cross.lean) and [axiom audit](cross.log) also establish the sign of the interaction. When q exceeds p and b is smaller than a, the smoother gives a larger log-loss saving at b. Targets where q falls can reverse the effect. No population sign follows from the identity alone.

## Reading the evidence

Each decoder has two attention blocks of width 192. The local control is retrained from the same initialization with each attention block limited to the current and previous two positions. Stacking and local input mixing extend its effective span. Full attention allows all preceding tokens within the 150-position window. This comparison changes the learning problem and cannot identify the specific earlier tokens responsible for differences. The architecture labels distinguish ordinary dot attention from dot scores with a key norm penalty. We did not test superiority between those labels.

These five panels have already been evaluated. Reuters and movie reviews each contribute 153,600 targets. XSum, arXiv and C4 each contribute 230,400. We cross nine paired initializations with blocks of 32 documents, using 100,000 paired bootstrap draws and Bonferroni limits over 80 comparisons. The registered rule requires a positive lower bound and eight favorable starts. Block resampling does not remove all possible dependence across related articles. The task is next-token prediction at this training scale. A fall in perplexity does not show success on general reasoning or retrieval.

[Scores](scores.csv) · [Comparisons](tests.csv) · [Weight diagnostics](shift.csv) · [Cell summaries](cells.csv) · [Protocol](PLAN.md) · [Checks](independent.log)

The training and audit scripts require the original private input arrays and receipts. Only aggregate results are included.

The initial eight jobs stopped before saving predictions because the aggregation reshape specified two unknown dimensions. Correcting the shape to seven score columns passed checks on both panel sizes. We repeated the full comparison with the same frozen plan, inputs and seeds. The failed jobs used 236 L4 seconds in aggregate.
