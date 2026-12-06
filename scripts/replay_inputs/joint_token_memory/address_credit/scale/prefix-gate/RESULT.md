# A prefix-only gate loses to the trained gate on report text

We asked whether a compact rule can tell when a frozen geometric memory read will help, using only the predictions available before the next token. The rule beats a single global weight by **0.0030 nats/token** in both genres for the correct-label model. The existing end-to-end trained gate has lower loss in all six arm-by-genre comparisons. No arm meets the predeclared advancement rule.

Each genre has **24,576 targets per seed across eight previously evaluated documents**. Three paired seeds use the same text and final 8.39M training exposure. Positive differences favor the prefix rule. Intervals jointly resample documents and seeds.

| Genre | Model | Prefix gain over global | Prefix gain over trained |
| --- | --- | ---: | ---: |
| GAO oversight | Correct labels | +0.00300 [0.00227, 0.00387] | −0.01305 [−0.01448, −0.01153] |
| GAO oversight | NLL-only dot | +0.00093 [−0.00046, 0.00217] | −0.01402 [−0.01583, −0.01198] |
| GAO oversight | Age-shifted labels | +0.00015 [−0.00111, 0.00119] | −0.01364 [−0.01555, −0.01180] |
| USGS science | Correct labels | +0.00300 [0.00201, 0.00403] | −0.01537 [−0.01752, −0.01314] |
| USGS science | NLL-only dot | +0.00089 [0.00002, 0.00173] | −0.01627 [−0.01807, −0.01453] |
| USGS science | Age-shifted labels | +0.00022 [−0.00022, 0.00074] | −0.01523 [−0.01668, −0.01363] |

## How the rule works

The rule divides prefixes into eight groups by exact top-token agreement, total variation at least 0.05, and maximum geometric slot vote at least 0.25. It picks each group's gate by likelihood on **196,608 web validation targets**, using 21 weights at intervals of 0.05. A group below 1,024 targets or 20 hosts receives the validation-selected global weight. Both rules freeze before the report replay. The models, candidate positions, vote weights, and mixture dose are identical.

Two groups hold 97.1–97.3% of correct-label validation positions. Both have above-threshold branch variation and below-threshold maximum slot vote. Their top predictions agree in one group and disagree in the other. For all three correct-label seeds, the fitted gate is 0.20 on agreement and 0.10 on disagreement, compared with 0.15 globally. The gain over the global rule shows that this small distinction has predictive signal in the two opened report genres. The comparison with the trained gate quantifies how much adaptation the rule misses.

For branch distributions $(1-a)p+a u$ and $(1-b)p+b v$, outside the union of the two vote lists the absolute difference at a token is $|b-a|p$. Summing it only needs the base probability outside the union. Inside, the replay sums all duplicate votes for each token exactly. A full-vocabulary fixture checked the sparse calculation of both total variation and top-token agreement. [Lean proof](SparseMixtureDistance.lean) · [Axiom audit](SparseMixtureDistance.audit)

The advancement rule required at least 0.002 nats/token lower NLL than both trained and global gates in each genre, positive paired document intervals, and positive effects in at least two seeds. The checkpoint's original trained-gate NLL is reproduced to within $1.55\times10^{-8}$ nats/token over the report groups. The result concerns this coarse feature rule on two previously opened report families. The aggregate also reports lexical-only and target-aware oracle scores. [Aggregate evidence](summary.json) · [Course figure and worked gate example](https://www.raulv.dev/KAM/research-archive.html#prefix-gate-reports)
