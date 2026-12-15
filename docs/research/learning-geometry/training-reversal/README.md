# A branch can help fit the training data and hurt elsewhere

We reran the [paired query comparison](../paired-queries/) to measure what the model had learned on its original training windows. Removing the branch costs log loss on every training source and helps on both previously examined evaluation sources. All 16 starts show the same direction within each source for both main initializations. The model uses the branch. That use does not consistently help prediction across sources.

![Loss after branch removal over training and across five sources](reversal.png)

## One intervention, opposite effects

The trained attention head adds a learned residual to pairs of query coordinates. Freeze every weight and set that residual to zero. On training probes we checked that copying the remaining weights into a plain dot decoder gave exactly the same output as this switch. Restoring the branch recovered the original predictions.

The table reports **extra millinats of loss after removal**. Positive means the branch helped before we removed it. Source splits on training data are post hoc. The last two rows reuse the earlier evaluation results and are not new replications.

| Source | Windows | Orthogonal | Sum and difference |
|---|---:|---:|---:|
| ACL training abstracts | 907 | +1.915 | +1.919 |
| Reuters training news | 1,348 | +5.931 | +5.898 |
| BillSum training text | 1,329 | +6.485 | +6.464 |
| Europe PMC evaluation abstracts | 256 | −2.115 | −2.145 |
| Kubernetes evaluation text | 100 | −4.328 | −4.316 |

All three training sources contribute. Even among the 2,279 training windows without consecutive standalone space tokens, deleting the orthogonal branch cost 4.284 millinats. This rules out a direct accounting explanation confined to windows with that pattern. It leaves open whether formatting changed the weights during training.

The time course uses the same 512 training windows at each checkpoint. The orthogonal deletion cost grew from 0.894 at update 128 to 3.008 at 256 and 4.700 at 512. These are training measurements. There is no corresponding time course on unseen data.

## Does training with the branch leave a better dot model?

For the orthogonal model, removal cost 5.120 [4.438, 5.849] millinats relative to its own native training fit. The resulting dot decoder also trailed a model trained with dot throughout by 3.375 [2.832, 3.935]. This comparison asks whether the remaining weights are better, a different question from whether the trained head used its branch.

We selected one score multiplier shared across both layers for each model and edit using 512 training windows. On the remaining 3,584 training windows (537,600 targets), the removal cost against the native orthogonal model fell to 3.120 [2.635, 3.664]. The removed model still trailed scaled dot by 1.394 [1.014, 1.771] and the scaled model trained with a removable linear branch by 2.050 [1.698, 2.433]. Neither main arm won any of its six comparisons in any start. No main optimum hit a grid endpoint.

This is evidence against improved training fit after removal. It cannot resolve the generalization effect of training with a disposable branch. Memorization, source shift and domain-specific usefulness remain confounded. A matched exposure experiment would need the same windows to act as seen and unseen examples across different fits.

## Checks

Seven arms × 16 starts, 25 single-L4 allocations (19 Joel Harley and six SPS), 747 allocated GPU seconds. All training-loss sequences, initial and final parameter digests, batch orders and applicable projection paths matched the original runs. The training intervention used no held panels for selection. Two implementations reproduced 12 comparisons using 100,000 paired bootstrap draws over starts conditional on training data, with simultaneous 95% intervals adjusted over 12. The CSV uses savings, the reverse of the cost sign above.

As a post hoc sensitivity check, the evaluation abstract panel comes from six journals with 4, 9, 36, 39, 78 and 90 windows. The orthogonal deletion saving stayed positive when dropping any one journal (1.898–2.440 millinats). Resampling journals and starts together yielded [0.960, 3.626] using 50,000 draws adjusted over eight sensitivity comparisons. All six individual journal means favored removal. Six groups offer limited evidence about other journals.

[Protocol](PLAN.md) · [Losses and accuracy](metrics.csv) · [Contrasts](gates.csv) · [Training curve](learning.csv) · [Source breakdown](by-source.csv) · [Journal sensitivity](journals.csv)
