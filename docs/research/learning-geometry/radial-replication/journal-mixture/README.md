# What transferred to six journals?

On 153,600 targets from 1,024 new journal abstracts, a fixed equal blend reached 84.74–85.09 perplexity versus 104.31 for counts and 109.55–110.49 for the neural models. All four blends beat both inputs on loss, rank and top-one accuracy. Signed training improved neural loss and rank for both scorers. After blending, neither scorer passed the combined test for a signed advantage.

## Same training, new abstracts

We replayed 96 neural fits with their original development calibration. Each scorer crossed six starts, four orders and two training rules. SS-C permits signed weights during training, CC-C clamps them, and both use clamped inference. Each mixture gives the neural and count predictors equal weight. Lower perplexity and higher top-one accuracy are better.

| Predictor | Dot perplexity | Dot top one | Radial perplexity | Radial top one |
|---|---:|---:|---:|---:|
| Shared counts | 104.31 | 18.73% | 104.31 | 18.73% |
| CC-C | 110.49 | 17.28% | 110.42 | 17.30% |
| SS-C | 109.55 | 17.21% | 109.72 | 17.26% |
| Counts + CC-C | 85.09 | 19.40% | 84.86 | 19.44% |
| Counts + SS-C | 84.89 | 19.35% | 84.74 | 19.40% |

![Prediction results](joint.png)

## What did the blend keep?

Signed training saved 8.61 [5.08, 12.73] millinats per target for dot and 6.40 [2.69, 9.29] for radial. Mixing reduced these to 2.41 [0.55, 4.59] and 1.34 [−0.34, 2.77]. These point estimates retain 28% and 21% of the respective gains. Both fell significantly below half under the specified bootstrap. Even for dot, where blended loss improved, the log rank interval included zero. Signed blends lost 0.046 and 0.041 percentage points of top-one accuracy relative to clamped blends.

When the count table assigns the actual token more probability than the geometric mean of the two neural estimates, mixing preserves less than half the absolute log change. This [proved threshold](proof/README.md) applies to both wins and losses. On the high-count side the blend retained roughly a quarter of each. The signed models made most of their net gains on this side. For example, dot gained 6.95 millinats there and only 1.66 on the other side, measured over all targets. This explains the attenuation arithmetically. Identifying the side requires the true token.

![Contribution of gains and losses](joint_mechanism.png)

## How far does this travel?

![Journal sensitivity](joint_journals.png)

All supported pooled directions kept their signs after deleting each journal in turn. The 50,000 paired bootstrap draws resample starts, orders and journal-months within journals, retaining original journal weights. Nominal 95% family coverage uses Bonferroni adjustment across 44 comparisons. Only three months per journal limit calibration. Shared calendar events can couple journals. The sample favors long abstracts, and two journals supply 697 works. The result supports complementarity on this fixed mix with added lookup cost. It gives no general radial advantage or evidence of equal inference cost.

[Source selection](SOURCE.md) · [Protocol](PLAN.md) · [Attribution rule](MECHANISM.md) · [Scores](scores.csv) · [Tests](tests.csv) · [Decisions](decision.log) · [Independent check](independent.log)
