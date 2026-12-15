# Why do paired features learn to add?

We gave the model two ways to combine information. Adding two particular features measures magnitude. Subtracting them distinguishes whether two coordinates have the same sign. The model favored addition almost immediately. A controlled first update shows how much of the preference comes from the features' nonzero means.

![Initial magnitude and contrast maps and the evolution of the trained coefficients](planes.png)

## Two coordinates, two shapes

Call the coordinates x and y. Start with a = |x+y| and b = |x−y|. The sum a+b equals twice the larger absolute coordinate. The difference a−b is positive exactly when xy is positive. At (2,1) the two features are 3 and 1. At (2,−1) they are 1 and 3. Adding produces 4 in both cases. Subtracting produces 2 and −2.

The learned query adds a vector u a + v b. Rewrite it as

    (u+v)(a+b)/2 + (u−v)(a−b)/2.

If u and v point together with similar length, the first term dominates in coefficient space. Before measuring, divide each projection and offset by its projection length and multiply its output column by the same length. This keeps the response fixed. Pool the squared norms of u+v over 48 planes per block and divide by the pooled squared norms of u+v and u−v together. Equal contributions give 50%. At initialization the readout is zero and the share is undefined.

[Lean checks](Planes.lean) cover the scalar decomposition, energy identity, comparison, max formula and sign test. [Axiom audit](Planes.log). The first two maps in the figure are the initial basis. The projection angles and offsets move during training, so the exact max and product-sign formulas need not hold in the original coordinates later.

## What the 16 starts show

| Starting projections | Block | First update | Update 32 | Update 512 | Shuffled at 512 | Centered first update |
|---|---:|---:|---:|---:|---:|---:|
| Random perpendicular | 1 | 87.2% | 94.9% | 90.7% | 49.4% | 51.8% |
| Random perpendicular | 2 | 89.2% | 95.9% | 84.8% | 50.6% | 49.9% |
| Sum and difference | 1 | 88.4% | 94.5% | 90.9% | 49.7% | 49.3% |
| Sum and difference | 2 | 89.0% | 96.1% | 84.6% | 50.2% | 50.6% |

The shuffled control pairs each first output column with every other second column in its head. At update 512 every start favored addition over both the 50% reference and this control in both blocks. The random perpendicular first block exceeded the shuffled control by 41.35 percentage points [39.80, 42.84].

As a function check, sample 256 directions around the unit circle in every plane. Keeping just the sum term at step 512 leaves 2.18% and 3.91% relative squared reconstruction error for the two sum-and-difference blocks. The response components need not be orthogonal. Neither the coefficient share nor this circle experiment measures the fraction of information, token predictions or actual activation energy explained.

## An intervention before the first prediction changes

At a zero readout the forward predictions and upstream derivatives are unchanged if we subtract a constant from a feature. But the gradient of its output weight already depends on that feature. For one channel, write g for the upstream derivative at each position and μ for the feature mean.

    Σ g a = μ Σ g + Σ g (a−μ).

Both absolute projections have positive means, so their first terms point in the same direction. Centering removes that shared contribution. In block one with random perpendicular projections, the sum share of the raw gradient fell from 88.3% to 51.8%. Restoring the original root mean square after centering gave 52.0%. Reflecting fluctuations around the original mean retained 92.1%. The preference is visible before AdamW.

We replayed each initial training batch on CPU, using 32 windows of 150 positions. Matrix products matched direct differentiation. We held the native clipping multiplier fixed for counterfactual AdamW updates. The maximum difference between CPU and archived L4 native first-step shares was below 0.000008. Centering and rescaled centering both reduced the share in every tested block and initialization under the decision rule. The effect concerns the first update. Whether it improves learned predictions is unresolved.

## Scope and checks

This is a retrospective analysis of [paired-query training](../paired-queries/). We checked the archive hashes for 32 files, the 40 nonzero checkpoint cells and the algebraic response reconstruction. Intervals use 100,000 paired bootstrap draws over 16 starts, with separate Bonferroni corrections over eight final geometry and 24 first-update contrasts. The threshold additionally required 13 favorable starts. No assessment of fresh text enters this diagnostic.

[Trajectories](trajectory.csv) · [Final controls](gates.csv) · [First update](first.csv). O and P are random perpendicular and sum-and-difference starts. I and X are descriptive independent-angle and axis starts. Coefficient shares and errors are fractions.
