# Did the feedforward layers learn when to mix?

A reader trained to combine adjacent pieces immediately eventually prefers immediate mixing. A second reader trained on the same text with a one-token delay learns the opposite preference. [Trading embedding tables](../piece-learning/README.md) placed most of this difference in the reader. Here we split the reader into attention (A), both feedforward networks including their input normalizations (M), and position plus final normalization and output weights (R).

**Early swaps point to the feedforward layers. Later, a straight path gives them most of the credit too, but the original swap test fails.** This measures sensitivity to the timing of a local input transformation. It provides no evidence that radial attention beats dot attention, or that the same components account for an equivalent share of ordinary prediction gains.

![Discrete swap attribution at two training times](xpiecereader-v1/credits.png)

## How the comparison works

Use nine paired starts for each of dot and radial decoders on the same one-pass stream. Score the first 512 previously examined rows each from XSum and arXiv, 150 next-token targets per row. Average over both rules for earlier positions. Subtract the loss with immediate mixing at the current position from the loss with delayed mixing. Positive preference favors immediate mixing. Hold the embedding table fixed and measure the change in preference between readers. The two tables give separate checks on the same starts.

At 128 updates we moved the three groups one at a time in all six orders. Averaging the marginal changes over orders and tables gave M **75.7–78.6%** of the reader gap. The margin over the other two groups combined was positive for nine of nine starts in each comparison and its adjusted interval excluded zero. The [plan](xpiecereader-v1/PLAN.md) specifies 120,000 paired draws over starts and eight-row blocks and Bonferroni adjustment over 48 estimates.

### Why the final swap failed

A Frankenstein reader can predict badly just because its parts no longer work together. Compare its mean loss over the four history and current combinations with the average of the two intact readers on that table. Our limit was +0.05 nats per target. At 1,024 updates the worst excess reached 0.12507. Only the two orders replacing M first stayed under the limit across every comparison. Both use the very same first edge. Keeping just those paths after seeing their losses cannot rescue the registered test.

![Loss damage and attribution by order](xpiecepaths-v1/paths.png)

### Follow the slope instead

We then tried a separate [joint intervention](xpieceinterpolate-v1/PLAN.md). Linearly interpolate all three groups from the delayed to the immediate reader. At each point, take the preference gradient with respect to each group and project it onto the change in that group’s parameters. Integrate the resulting slopes with composite Simpson quadrature. The three integrals sum to the endpoint preference change up to numerical error.

![Stepwise damage, preference and partial slopes](xpieceinterpolate-v1/joint.png)

All 120 interior means cleared the limit, with a maximum excess of 0.01547. This checks the sampled means only. The M share was **81.39–84.60%** on this path. For example, with dot attention on XSum and the immediate model’s table, the changes from A, M and R were 0.02117, 0.47095 and 0.08584 nats per target. Dividing the middle value by the sum gives 81.48%.

The joint and six-order mean shares differed by at most 0.299 percentage points on these data. [The proof and counterexample](xpieceproof-v1/REPORT.md) explain how the shares can diverge even if all corner values and the entire diagonal are known. Try the [interactive example](https://www.raulv.dev/KAM/results.html#mix-credit).

## Recheck the evidence

Run `python3 verify.py` from this directory to reproduce the ranges, damage checks and 16-interval integrals from the released means. In xpieceproof-v1 run `python3 compare.py` to align the eight estimates against all 48 final swap paths. With a Lean 4.23.0 project using Mathlib v4.23.0, run `lake env lean -DwarningAsError=true Attribution.lean` with the path to the proof. The [axiom audit](xpieceproof-v1/audit.log) covers ten statements. These checks use aggregates. Individual training traces and block resamples remain private.
