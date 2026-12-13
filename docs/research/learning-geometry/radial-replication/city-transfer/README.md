# Does radial training transfer to new city governments?

Across 533 previously unscored Seattle and Long Beach meetings, full radial attention lowered calibrated perplexity from 157.68 to 153.66 and improved the rank of the correct token. Both measures favored radial in both cities and in eight of nine starts. The training interventions did not identify a decisive layer or establish that differentiating the key length penalty caused the gain.

## How large was the gain?

The 2.55% reduction in perplexity corresponds to a saving of 25.83 millinats per target [9.79, 40.32]. Mean log rank fell by 0.01797 [0.00589, 0.02835]. Both adjusted intervals exclude zero. Top-one accuracy rose by 0.13 percentage points, a smaller descriptive gain. The results extend the [earlier speech comparison](../ranking/README.md) to two additional governments in the same corpus.

| City | Dot perplexity | Full radial perplexity | Loss saved, millinats | Log rank reduction |
|---|---:|---:|---:|---:|
| Seattle | 144.50 | 141.88 | 18.32 | 0.01319 |
| Long Beach | 172.07 | 166.43 | 33.35 | 0.02276 |

| Update 2,048, equal city weights | Raw NLL | Calibrated NLL | Perplexity | Top one | Mean log rank ↓ | MRR ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Dot | 5.07777 | 5.06058 | 157.68 | 11.20% | 3.22660 | 0.19985 |
| Full radial | 5.05093 | 5.03475 | 153.66 | 11.33% | 3.20863 | 0.20155 |
| Neither derivative | 5.05248 | 5.03659 | 153.94 | 11.43% | 3.20837 | 0.20228 |
| First only | 5.04624 | 5.03098 | 153.08 | 11.46% | 3.20511 | 0.20274 |
| Second only | 5.05241 | 5.03505 | 153.71 | 11.39% | 3.20928 | 0.20196 |

![Trajectories across the two cities](learning.png)

## What can we attribute to learning?

Full radial beat dot under the registered rule. The other three tests remained unresolved. Activating both direct derivatives versus neither saved 1.84 millinats [−18.20, 25.58]. The radial rule with both derivatives stopped saved 23.99 versus dot [−6.58, 48.58]. Those estimates cannot establish that the forward rule is sufficient or that the derivatives are dispensable. The earlier second-layer preference on five text sources did not replicate. First-only gave the lowest observed perplexity here. Selecting it after viewing these meetings would require another holdout.

![Adjusted intervals and individual city means](intervals.png)

## What better rank tells us

The true token's probability p and rank r obey rp ≤ 1. Its loss therefore splits into log r plus a nonnegative remainder. Of the 25.83 millinats saved, 17.97 came from a lower rank floor and 7.86 from the remaining gap. This is an accounting identity. It cannot attribute causality or establish a retrieval circuit. A positive temperature adjustment leaves rank unchanged.

[Try the interactive example](https://www.raulv.dev/KAM/rank-lab.html) or see the [Lean proof](proof/README.md) for a further split of the gap. Our recorded arrays do not separate mass below the target from the lead of stronger competitors.

## Robustness and replication

In a post hoc check, full radial had lower calibrated loss averaged across starts on 184 of 257 Seattle meetings and 228 of 276 Long Beach meetings. Removing one month and one start together left the mean loss saving positive in all 936 combinations, ranging from 22.69 to 29.52 millinats. Rank also retained its direction in all 936. These overlapping [deletion checks](deletions.csv) are descriptive.

All 45 fits matched the original training traces, training rows and development diagnostics before score access. Two implementations verified the paired analysis. Eight completed jobs used 1,584 L4 seconds, plus 295 on the initial failed attempts. The audit checked 105 summary rows, 945 start-level rows and all eight adjusted decisions.

## What the experiment isolates

We trained a 192-wide, two-layer decoder on the same news and medical text with the same batch order, optimizer and nine initializations. Each fit saw 2,048 updates with 32 sequences of 150 targets per update. The first half received a cross-fitted count teacher, then every arm continued with ordinary next-token training. We used the same stream tokenizer and tested that changing later tokens left earlier input flags intact.

Dot attention scores a key by the scaled query–key inner product. Radial attention subtracts half the key's squared length before scaling. Detaching that penalty keeps its value at fixed weights, while removing only its direct contribution to the gradient. The learned weights can diverge after the first update.

| Arm | Score rule | Which layers differentiate the penalty? |
|---|---|---|
| D | Dot | No penalty |
| C | Radial | Both |
| N | Radial | Neither |
| A | Radial | First only |
| B | Radial | Second only |

C versus D tests the end-to-end training recipe. C versus N asks whether the direct derivative helps a model that already uses the radial rule. B versus A tests the previously observed second-layer preference. N versus D retains the forward penalty with its direct derivative blocked. The last comparison still changes the training trajectory.

## What is new here?

The [MeetingBank corpus](https://doi.org/10.5281/zenodo.7983743) supplied 257 Seattle and 276 Long Beach meetings. We reconstructed prior screening from the selection code and original receipts. All 35 Seattle and 31 Long Beach meetings inspected by the earlier evidence branch were excluded, including rejected candidates. The remaining meetings were new to these decoders. The earlier language-model panel covered Denver, King County and Alameda. The corpus, subject matter and some speakers can still overlap. This is a transfer test across governments in a shared domain.

We used the middle 151 tokens of the longest eligible agenda transcript per meeting, scoring 150 targets each. The 63,960 within-window sequences of length 32 were unique and passed screening against 11,318,743 reference fingerprints. This screen cannot exclude paraphrases. The two cities contributed 79,950 distinct scored positions per model in total. We retained private text and reversible token arrays outside this release under the archive's CC BY-NC-ND 4.0 terms.

## How to read the scores

Each city receives half the weight. Within a city every meeting receives equal weight. Perplexity is the exponential of the combined calibrated mean negative log likelihood. We fit one positive inverse temperature per model and checkpoint using only the original development data. Correct-token rank starts at one, with ties broken by smaller token ID. Average log rank and mean reciprocal rank summarize different parts of the ordering. Rank and top-one accuracy are unaffected by a positive temperature.

The [registered analysis](PLAN.md) resamples nine paired starts and 104 shared calendar months with replacement across 200,000 draws. A sampled month carries all its meetings in both cities. The uncertainty conditions on these cities and the data order, and may miss dependence across months. We adjusted the eight primary intervals together by Bonferroni. Passing requires exclusion of zero, eight of nine favorable starts, agreement in both cities and agreement on both calibrated loss and log rank. The opposite signs establish a loss. Other cases remain unresolved. Only update 2,048 counts toward the decision. The plots display savings while the tables record first minus second.

[Full score table](scores.csv) · [Start-level estimates](starts.csv) · [Paired tests](tests.csv) · [Independent audit](verify.log) · [Training code](run.py)

The figures can be regenerated from the aggregate tables. Full replay requires local corpus inputs, metadata and previous run receipts. The first submission failed at a string conversion in the replay check before any holdout scores were saved. We corrected the serialization, retained the original registration and verified the change against every reference record.
