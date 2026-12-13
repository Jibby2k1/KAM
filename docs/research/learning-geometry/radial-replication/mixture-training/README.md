# Does the neural model learn to complement the count table?

Training with a count table hurt the very blend it was meant to improve. On 153,600 targets from 1,024 previously studied RFC abstracts, dot perplexity rose from 123.89 to 137.50 and radial from 123.56 to 137.49. Both lost in every one of 24 paired fits per scorer. Keep ordinary training and combine predictions afterward.

## What changed

Each predictor gets half the vote at deployment. During ordinary training every target has weight one. Training directly for an equal blend gives each target a neural gradient coefficient p/(p+c), where p and c are its neural and count probabilities. A token the model barely predicts can therefore carry very little signal. A control passes the coefficient to the next training window at the same position. That preserves the distribution within each batch on its own trajectory.

![Weights across training](weights.png)

Starting near 0.098, the mean coefficient reached 0.330 for dot and 0.332 for radial on a fixed training probe. The displaced control reached about 0.49. This divergence leaves both assignment and subsequent changes in gradient scale in play.

## What changed on the RFC abstracts

| Scorer | Training | Blend perplexity | Blend top one | Neural perplexity |
|---|---|---:|---:|---:|
| Dot | Ordinary | 123.89 | 15.08% | 156.54 |
| Dot | Direct | 137.50 | 14.34% | 626.60 |
| Dot | Displaced | 126.22 | 14.97% | 163.99 |
| Radial | Ordinary | 123.56 | 15.09% | 156.54 |
| Radial | Direct | 137.49 | 14.37% | 631.68 |
| Radial | Displaced | 125.73 | 14.97% | 163.63 |

Direct training increased blend loss relative to ordinary training by 0.1042 [0.0914, 0.1174] nats per target for dot and 0.1068 [0.0954, 0.1169] for radial. The standalone increases were 1.3870 [1.3427, 1.4309] and 1.3950 [1.3507, 1.4376]. Direct also lost to the displaced control on loss, log rank and top one in both deployments. Both advancement criteria failed.

![Paired comparisons](training.png)

The figure and [tests](tests.csv) express savings, so negative values indicate harm to the proposed arm. Each scorer crosses six starts with four data orders. We used 50,000 paired bootstrap draws across starts, orders and abstracts with Bonferroni adjustment across 36 tests for 95% family coverage. All models use width 192, three local positions and 4,096 updates. This is an opened panel with fixed training data. No cross-source or scorer superiority claim follows.

## Why the mathematics matters

[The derivative](proof/README.md) is exact for the raw blend. The detached surrogate can have a different second derivative. In the [population model](population/README.md), an unrestricted predictor can sacrifice standalone quality to improve a blend. Here even the deployed blend got worse. The theorem alone cannot explain that result. Training used raw probabilities from four out-of-fold count tables. Deployment used separately calibrated components and the full training table. Finite training, parameter sharing and the change in predictor all remain possible explanations.

![Binary curvature example](curvature.png)

[Protocol](PLAN.md) · [Scores](scores.csv) · [Decisions](decision.log) · [Independent audit](audit_gradient.log) · [Interactive example](https://www.raulv.dev/KAM/mixture-optimum.html)
