# Does the gain survive ordinary training?

With ordinary next-token training, radial attention lowered calibrated perplexity from 161.93 to 158.49 on 533 previously scored meetings. Both loss and correct-token rank improved in all nine paired starts and in both city averages. Early count guidance helped both models. Whether it helped radial more remains unresolved.

| Training | Attention | Raw perplexity | Calibrated perplexity | Top one | Mean reciprocal rank |
|---|---|---:|---:|---:|---:|
| Ordinary | Dot | 165.33 | 161.93 | 11.14% | 0.1987 |
| Ordinary | Radial | 161.78 | 158.49 | 11.27% | 0.2003 |
| Early counts | Dot | 160.42 | 157.68 | 11.20% | 0.1998 |
| Early counts | Radial | 156.17 | 153.66 | 11.33% | 0.2016 |

The ordinary comparison saves 21.48 millinats per target [9.95, 35.21] and reduces mean log rank by 0.01473 [0.00656, 0.02440]. Count guidance saves 30.93 [19.44, 41.79] for radial and 26.58 [15.97, 36.83] for dot. The difference in those savings is 4.35 [−14.85, 22.83]. The data allow either model to benefit more. Both count-guided runs beat both ordinary runs on mean calibrated loss.

![Loss savings over seven checkpoints](split.png)

## What changed in the predicted distribution?

At step 32 the costs from strong competitors and probability below the target nearly cancel. By step 128 the right token has moved up the list on average. At step 2,048 the ordinary radial saving breaks down as follows.

* **14.73 millinats saved from rank.** A token in position r can have probability at most 1/r. Moving up reduces the minimum loss allowed by that ordering.
* **8.71 saved within the leading set.** The target pays a smaller penalty for unequal probabilities among the tokens ranked at or above it, including the target itself.
* **1.97 spent on the remaining tokens.** The cost of probability below the target rises slightly. The set changes with rank, so this comparison does not isolate a fixed group of words.

The [proved identity](../city-transfer/proof/README.md) adds these terms before rounding. They describe how probability changes, without identifying which context caused the changes. Positive temperature scaling preserves rank.

## Scope and checks

This follow-up reuses the [city transfer panel](../city-transfer/README.md) from [MeetingBank](https://doi.org/10.5281/zenodo.7983743). It adds ordinary-training scores on 257 Seattle and 276 Long Beach meetings, 79,950 target positions per fit. The count-guided results were already known. The earlier [five-source comparison](../ranking/README.md) was inconclusive for ordinary training at the final checkpoint. A general pretraining advantage remains open.

The two-layer width-192 decoders shared tokenization, batches and optimization. Each saw 2,048 updates of 4,800 targets. C replaces 10% of the hard target with a cross-fitted count distribution for the first half. L always uses the hard target. All 36 trajectories matched original training and development records before score access. All 18 count-guided replays reproduced previous scores within 1e-11. Eight L4 jobs used 1,250 GPU seconds.

Each city has half the weight. Perplexity exponentiates mean loss after averaging. We calibrated only on development data. The [analysis plan](PLAN.md) pairs nine starts and 104 shared calendar months in 200,000 bootstrap draws. Intervals adjust for eight two-sided comparisons at family level 95% using Bonferroni. They condition on these two cities and may miss dependence across months. Tables of contrasts use first minus second while savings above reverse the sign. Only final loss and log rank determine decisions. Full replay requires the original data and archived training records.

[Scores](scores.csv) · [Starts](starts.csv) · [Tests](tests.csv) · [Decomposition](decomposition.csv) · [Checks](audit.log) · [Analysis](stats.py)
