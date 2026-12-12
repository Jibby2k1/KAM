# When the values swap, do both answers follow?

The [context experiment](../context-prior/README.md) showed that these small networks use their prefixes. Does that mean they can associate a particular name with its stated value? **Neither model solved a complete four-answer set at any of six checkpoints.** Even allowing different decision thresholds for the two names could rescue at most 6.29% of dot quartets and 7.08% of radial quartets at the final checkpoint.

![Signed responses to the same evidence change and the threshold ceiling over training](binding.png)

## Try one quartet

Consider two settings named `normalized` and `endpoints`. In the first configuration they equal 1 and 0. In the second they equal 0 and 1. Ask for each setting separately in each configuration. The four correct answers are 1, 0, 0, 1. An answer that always copies the last digit scores 50% but never solves all four.

We extracted real argument names and opposite Boolean defaults from Python function definitions with corresponding named documentation entries. The textual screen found only 13 functions with two opposite defaults repeated explicitly. We therefore used **constructed prompts** with actual and swapped settings encoded as 0 or 1. This is a controlled test of a short association task. It does not measure comprehension of unmodified documentation, coding ability or the theoretical capacity of either architecture.

We crossed the evidence swap, a swap of two unrelated settings, the order of the two relevant names, the placement of the two blocks and the requested name. Both swaps change exactly two token positions, preserve token counts and leave at least 16 recent tokens intact. All 1,408 prompts passed the 32-token overlap screen described in the [intake](INTAKE.md). There were 44 functions in 33 modules across six packages. A parser matching the requested name to its assignment got every answer right. Predictors using only the last 16 tokens were limited to 50%.

## How to read the diagonal

Take the log odds of digit 1 over digit 0. For each name, subtract the score when its assigned value is 0 from the score when its value is 1 and divide by two. We want both responses positive. A movement toward the same digit for both names puts one response above zero and the other below. That is the downward diagonal in the plot.

| At 1,024 updates | Dot | Radial |
|---|---:|---:|
| Individual answer accuracy | 49.998% | 49.996% |
| Binary log loss in nats | 1.225 | 1.244 |
| Complete quartets | 0 / 12,672 | 0 / 12,672 |
| Best possible with one threshold per quartet | 3 / 12,672 | 4 / 12,672 |
| Best possible with two thresholds per quartet | 797 / 12,672 | 897 / 12,672 |
| Signed response to relevant swap | 0.0000054 | 0.0000236 |
| Absolute response to unrelated swap | 0.002115 | 0.002647 |

Each model has 352 distinct quartets repeated across 36 fits. These repetitions share the same prompts. The [frozen test](PLAN.md) required both a meaningful correctly directed response beyond the irrelevant edit and complete successes. Both criteria failed. Signed and absolute changes play different roles here. The signed average can be small because changes cancel. The geometry below separates cancellation from response magnitude.

## Why a threshold cannot repair the ranking

Order the rows by assignment and the columns by requested name so the two positive labels are on the diagonal. Write the four scores as

    u + a + q + b       u + a − q − b
    u − a + q − b       u − a − q + b

Here u is the mean, a the assignment effect shared across queries, q the query effect shared across assignments, and b the interaction. These four numbers are just signed averages of the observed scores. They describe outputs and do not assume any particular internal representation.

A shared threshold exists exactly when the smaller positive score exceeds the larger negative score. Comparing the four pairs gives **b > max(|a|, |q|)**. Separate thresholds remove the query offsets, but both remaining responses b + a and b − a must be positive. That is equivalent to **b > |a|**. A nondecreasing transformation followed by a shared threshold cannot reverse an incorrect ordering.

The average of the two squared responses is a² + b². At the final checkpoint, summing b² and dividing by the sum of a² + b² gives 7.04% for dot and 6.92% for radial. Roughly 93% of the squared response was shared between the two queries. This fraction is descriptive and does not measure how often the interaction has the correct sign. The threshold analysis is post hoc. No radial advantage was established.

[Six Lean theorems](Binding.lean) prove the two threshold conditions, the ordering obstruction and squared-response identities for real-valued scores. The [Lean 4.23.0 audit](proof.log) used warnings as errors and lists only standard axioms. The proof does not assert that a different readout, trained interaction or multilayer network cannot solve this problem.

## Audit and reproduction

The same 1.71M-parameter news and PubMed networks were evaluated with no task training. Nine starts, two training samples and two orders yielded 72 fits. The 18 L4 tasks used 854 GPU seconds. All 432 checkpoint hashes and training traces matched. An independent implementation reproduced the final contrasts and bounds. The [aggregate analysis](analyze.py) and [plot](plot.py) require NumPy and Matplotlib. The figure uses anonymous paired responses. The [inventory](inventory.py), [construction](build.py), [training](scale.py), [extraction](extract.py) and [geometry calculations](geometry.py) document the original run layout and require the original package versions, tokenizer and private tensors. Raw source text and individual identifiers are excluded.
