# Both blocks benefited from the curves on familiar text

By update 512, each block gained from keeping its own learned curves in all four training variants on both Reuters and BillSum. We could not establish that either block contributed more to the growth from 128 to 512. Neither block showed a reliable advantage on Europe PMC or Kubernetes.

![Four checkpoint trajectories split by block](parts.png)

These interventions compare the trained model to a version with one or both query corrections replaced by an affine fit. Lines connect four measurements. The tests concern steps 128 and 512 and their difference.

## A worked example

Start with both query maps straightened. Restore one original block. Then restore the other. Repeat in the opposite order and average the two benefits for each block. With random perpendicular initialization and original training at step 512, the savings were as follows, in millinats per target.

| Sample | First block | Second block | Both |
|---|---:|---:|---:|
| Reuters | 0.189 [0.073, 0.326] | 0.272 [0.125, 0.505] | 0.460 |
| BillSum | 0.299 [0.131, 0.505] | 0.196 [0.084, 0.341] | 0.495 |

On Reuters, restoring the first block saved 0.18892 when it went first and 0.18828 when it went last. Their average is 0.18860. Both contributions add to the total before rounding. Across all panels, variants and checkpoints, no panel-mean contribution reversed sign when the restoration order changed. This does not imply that the blocks act independently. The interaction changed reliably in one case, centered diagonal Reuters, by −0.010 [−0.021, −0.001] millinats.

## Testing which block gained more

Let a be loss with both maps straightened, x with just the first block curved, y with just the second curved and b with both curved.

    First  = ((a − x) + (y − b)) / 2
    Second = ((a − y) + (x − b)) / 2
    First − Second = y − x.

So the difference in growth depends only on how the two mixed versions change relative to each other. [Four Lean identities](Growth.lean) establish this cancellation and its implications for the comparison. [Axiom audit](Growth.log).

From step 128 to 512 the second block's contribution grew reliably in all eight familiar comparisons. The first block's grew reliably in six. The difference between those counts does not tell us which block grew more. In the example above, first minus second growth was −0.091 [−0.351, 0.096] on Reuters and +0.068 [−0.158, 0.330] on BillSum. None of the 16 direct comparisons across the four panels passed the dominance criterion.

## Does the balance depend on the sample?

At the final checkpoint, point estimates favored the second block on Reuters and the first on BillSum across all variants. In an exploratory comparison of first minus second on BillSum versus Reuters, the two centered variants cleared the adjusted rule, +0.273 [0.016, 0.558] and +0.250 [0.025, 0.496]. Neither original variant cleared it. No difference in growth between these samples cleared it. This does not establish that centering caused a change or that the blocks specialize by domain.

## Scope and audit

This replay used [the same four checkpoints](../curve-time/) and [full-head affine replacements](../affine-query/) fitted on the same 256 training windows. A second block always receives the state produced by the actual first block in that intervention. These are within-decoder effects on previously examined panels. They do not establish a gain over separately trained dot attention. The [geometry of the response](../curve-factors/) alone cannot tell us which factor improves token predictions.

All 25 HPG L4 jobs finished, 16 on Joel Harley and nine on SPS, totaling 785 GPU-seconds. All 32 bundles reproduced parent training and checkpoint records, excluding timing. We checked parameter preservation, restoration and the identities per window. A variable-name collision interrupted the first local CSV export. After renaming only the writer, we reran verification on the same files. Independent calculations reproduced all 256 loss, perplexity and accuracy summaries and 128 tests.

We used 100,000 paired bootstrap draws across starts and source units (512 windows per familiar panel, six journals or 82 Kubernetes groups), 95% Bonferroni adjustment and 13 agreeing starts out of 16. The eight exploratory comparisons have a separate adjustment. Windows can share articles and language, which limits population inference.

[Restoration orders](order.csv) · [Adjusted tests](gates.csv) · [Model scores](metrics.csv) · [Exploratory sample comparison](source.csv) · [Plot](plot.py). CSV losses use nats. O and P denote random perpendicular and diagonal initialization, N and C original and centered training. First and last in the model scores identify the sole curved block.
