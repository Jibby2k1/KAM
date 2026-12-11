# Learning to reweight longer count memory

Authentic longer histories improve a fixed predictor on Statistics Canada and NASA Science. This follow-up asks whether a contextual reader improves further by reweighting tokens already supported by the longer count memory. Both learned readers improve their own frozen decoder. Neither clears the registered margin against the separately trained count baseline. [Independent authentic-history comparison](AUTHENTIC_LONG_MEMORY.md)

![Fixed-window learning and score-change curves with separate full-set endpoint contrasts](../demo/learned-long-memory.png)

## Matched experiment

The decoder sees the same short input in all arms. The external history supplies older candidates with positive suffix support. Matched dot and SiLU cosine readers use 32-dimensional query and key projections, paired initial weights, and the same candidate tokens. Each has a separately trained control that rotates score changes among eligible tokens in canonical order. All five arms start from the same decoder and optimizer state within seed. Each sees 2,097,152 supervised bytes over 1,024 updates in each of three seeds. Fit and archived development are disjoint by host.

Each eligible count weight is multiplied by the exponential of a bounded score change and renormalized within the original evidence mass. The score change subtracts the initial score map. This yields identical output probabilities at initialization while permitting a nonzero first-update gradient. The derivative at zero for token $i$ is its original weight times its directional score change minus the weighted mean of all directional score changes. Lean 4.23.0 checks centered mass conservation, identity at initialization, and the nonzero tangent criterion for two positively weighted tokens. The audit reports propext, Classical.choice and Quot.sound. [Lean proof](IdentityTilt.lean)

## Results

The endpoint has 68,241 targets from 112 archived development hosts. Gain is in millinats per target. Paired intervals resample hosts with three fixed training seeds.

| Reader | Perplexity | Gain over trained counts | Gain over trained rotation | Gain over own count replay | Gain over own rotated replay |
|---|---:|---:|---:|---:|---:|
| Trained counts | 20.2726 | | | | |
| Dot | 20.2691 | +0.173 [−0.119, +0.471] | −0.054 [−0.345, +0.242] | +0.638 [+0.452, +0.833] | +0.924 [+0.621, +1.234] |
| SiLU | 20.2625 | +0.497 [+0.212, +0.792] | +0.760 [+0.458, +1.071] | +0.630 [+0.448, +0.819] | +0.887 [+0.594, +1.180] |

The registered requirement was at least +1.000 against all four controls, an interval above zero, and positive gains in all three seeds. SiLU gains +0.324 [+0.088, +0.561] over dot, with one negative seed. The trained rotation perplexities are 20.2680 for dot and 20.2779 for SiLU. [Aggregate data and exposure receipts](LEARNED_LONG_MEMORY_RESULTS.json)

On the same decoder, 66% of dot's and 72% of SiLU's improvement over counts comes from tied candidates. The broader eligible cases account for the rest. At initialization the real and rotated gradients have cosines of 0.07–0.32 across seeds and score families. Equal starting predictions therefore leave different update directions. The comparison evaluates the learned readers on archived development. Natural transfer of the learned correction remains open.

HiPerGator RTX 6000 jobs 55228248–55228250, 55228504 and 55228538 completed successfully, including 15 training cells and three gradient diagnostics. The early curves use a common 32-window slice. The endpoint plot covers the full archived split.

## How much could the bounded reader improve?

Hold the decoder, count gate, candidate set and total evidence mass fixed. An oracle that sees the target can give its token the maximum tilt and every competitor the minimum. If the eligible mass is $M$ and the target starts with mass $m$, the maximum target mass is $2Mm/(M+m)$. The factor two comes from the permitted ratio between the largest and smallest multipliers. Lean verifies the inequality after canceling the common minimum multiplier. The bounds are attained pointwise at the two endpoints. [Lean proof](BoundedTilt.lean)

The three HiPerGator replays in job 55229009 reproduce the count likelihoods, candidate scopes and denominators on the same 68,241 targets.

| Frozen decoder | Ceiling gain over own counts | From ties | From broader candidates |
|---|---:|---:|---:|
| Count | +30.944 [+28.971, +33.017] | 22.675 | 8.270 |
| Dot | +30.941 [+28.972, +33.016] | 22.667 | 8.274 |
| SiLU | +30.934 [+28.964, +33.007] | 22.670 | 8.264 |

Units are millinats per target. The learned heads recover about 2% of their respective hindsight ceilings. The probability cap and available candidates leave room for gains on these examples. How much of this room is predictable from the visible prefix remains open. [Aggregate ceiling values](LEARNED_LONG_MEMORY_ORACLE.json)
