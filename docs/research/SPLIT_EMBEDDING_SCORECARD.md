# Split input and output embedding correction

All 15 fits ran on the broader word-boundary tape with dot attention, three seeds and 2,048 updates. The split, input-only and output-only arms each add 17,904 parameters. Tied and untied embeddings supply separate baselines. The input and output tables in each split checkpoint can be represented exactly by either one-sided architecture. [Equivalence proof and replay](SPLIT_EMBEDDING_EQUIVALENCE.md)

At 256 updates, splitting beats tying and output-only correction on all four opened sources, while input-only correction leads split. At 2,048, split still beats tying on all four sources. It does not clear the comparison against both one-sided controls, and fully untied leads split by 0.041–0.047 bits per byte, with all intervals above zero for the split cost. The opened advancement gate misses, so this comparison does not advance to a fresh held trial.

Both split paths matter at the final checkpoint. Removing the input correction costs 0.663–0.836 bits per byte, and removing the output correction costs 0.023–0.030. These within-checkpoint effects differ from gains against separately trained models. The leading direction holds about 99.90% of squared input residual mass and 99.48% of output residual mass on the final checkpoints.

Results are in bits per raw byte. Positive gains favor split over the control and positive cost favors full untying. Each checkpoint and family uses simultaneous paired group and seed intervals. HPG 55027405 and 55027406 completed.

## federal-held

32 groups and 65,536 scored bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| split_cost_vs_untied | +0.04126 | [+0.02787, +0.05149] |
| split_gain_over_input | +0.02697 | [-0.00153, +0.06095] |
| split_gain_over_output | -0.00078 | [-0.02404, +0.01567] |
| split_gain_over_tied | +0.03755 | [+0.01715, +0.06353] |

## transfer-held

128 groups and 2,373,861 scored bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| split_cost_vs_untied | +0.04351 | [+0.02918, +0.05880] |
| split_gain_over_input | +0.01781 | [-0.00184, +0.04882] |
| split_gain_over_output | -0.00783 | [-0.02586, +0.00852] |
| split_gain_over_tied | +0.03827 | [+0.01942, +0.05704] |

## uk-held

32 groups and 65,527 scored bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| split_cost_vs_untied | +0.04707 | [+0.03508, +0.05563] |
| split_gain_over_input | +0.01819 | [-0.00543, +0.06527] |
| split_gain_over_output | -0.00401 | [-0.02341, +0.01296] |
| split_gain_over_tied | +0.03020 | [+0.01114, +0.05723] |

## web-held

256 groups and 304,886 scored bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| split_cost_vs_untied | +0.04656 | [+0.03603, +0.05420] |
| split_gain_over_input | +0.00692 | [-0.00937, +0.02341] |
| split_gain_over_output | -0.00823 | [-0.02704, +0.01062] |
| split_gain_over_tied | +0.01547 | [+0.00879, +0.02309] |

[Aggregate results for both checkpoints and all frozen removals](SPLIT_EMBEDDING_OPENED.json)

## Joint removal

A secondary analysis on the same opened groups compares the penalty from removing both corrections with the sum of the two individual removal penalties. The joint penalty exceeds that sum on all four sources at both checkpoints. The estimates range from 0.0019–0.0033 bits per byte at step 256 and 0.0195–0.0261 at step 2,048. All eight simultaneous intervals exclude zero. This measures nonadditivity within the trained split model. The gain over a separately trained one-sided model remains unresolved. [Paired joint-removal analysis](SPLIT_EMBEDDING_REMOVAL_INTERACTION.json)
