# Longer training with gradient-aligned embedding initialization

All 15 fits trained for 2,048 updates on the broader word-boundary tape. The three split models start with identical logits, use the same 17,904 extra parameters and differ in their coefficient initialization. The reference arms are tied and fully untied. These four panels were already opened.

The aligned initialization clears the prespecified opened advancement rule on web text and congressional reports. At 256 updates it beats both compact controls on all four opened sources. At 2,048 it remains ahead of the shuffle control on all four, and ahead of the random control by the 0.005 practical margin on the two qualifying sources. Fully untied has lower point loss on all four final panels, with resolved intervals on three. The opened result releases a separate independently sourced evaluation.

At 2,048, the cosine between the cumulative input and output table updates averages 0.965 for aligned, 0.939 for random, 0.935 for shuffled, and 0.136 for full untying. These are geometric properties of the trained tables. They do not show that increasing the cosine is beneficial.

Values are bits per raw byte. Gains favor alignment and positive aligned cost favors untying. The simultaneous intervals pair seeds and source groups within checkpoint. HPG 55029611 and 55029612 completed.

## federal-held at step 2048

32 groups and 65,536 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.01718 | [+0.00849, +0.02570] |
| aligned_gain_over_random | +0.01890 | [+0.00284, +0.04125] |
| aligned_gain_over_shuffled | +0.03756 | [+0.02378, +0.05493] |
| aligned_gain_over_tied | +0.06162 | [+0.03561, +0.09087] |

## transfer-held at step 2048

128 groups and 2,373,861 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.00630 | [-0.01302, +0.01785] |
| aligned_gain_over_random | +0.03164 | [+0.01566, +0.05112] |
| aligned_gain_over_shuffled | +0.04268 | [+0.03184, +0.06131] |
| aligned_gain_over_tied | +0.07547 | [+0.05452, +0.10754] |

## uk-held at step 2048

32 groups and 65,527 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.02723 | [+0.01175, +0.04226] |
| aligned_gain_over_random | +0.01134 | [-0.00006, +0.02960] |
| aligned_gain_over_shuffled | +0.02637 | [+0.01029, +0.04337] |
| aligned_gain_over_tied | +0.05005 | [+0.03214, +0.07650] |

## web-held at step 2048

256 groups and 304,886 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.02297 | [+0.00877, +0.03027] |
| aligned_gain_over_random | +0.01962 | [+0.00521, +0.03942] |
| aligned_gain_over_shuffled | +0.02908 | [+0.02067, +0.03970] |
| aligned_gain_over_tied | +0.03906 | [+0.02941, +0.04981] |

## federal-held at step 256

32 groups and 65,536 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.01409 | [+0.00667, +0.02395] |
| aligned_gain_over_random | +0.04042 | [+0.03321, +0.05124] |
| aligned_gain_over_shuffled | +0.04650 | [+0.03626, +0.06424] |
| aligned_gain_over_tied | +0.11058 | [+0.09477, +0.13371] |

## transfer-held at step 256

128 groups and 2,373,861 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.01387 | [+0.00556, +0.02206] |
| aligned_gain_over_random | +0.03157 | [+0.02576, +0.03962] |
| aligned_gain_over_shuffled | +0.04947 | [+0.03267, +0.08379] |
| aligned_gain_over_tied | +0.10343 | [+0.09016, +0.12565] |

## uk-held at step 256

32 groups and 65,527 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.01614 | [+0.00544, +0.02718] |
| aligned_gain_over_random | +0.03842 | [+0.03036, +0.04552] |
| aligned_gain_over_shuffled | +0.05335 | [+0.03468, +0.07788] |
| aligned_gain_over_tied | +0.10454 | [+0.08673, +0.12846] |

## web-held at step 256

256 groups and 304,886 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | +0.01705 | [+0.01157, +0.02524] |
| aligned_gain_over_random | +0.04093 | [+0.03334, +0.05178] |
| aligned_gain_over_shuffled | +0.04229 | [+0.03923, +0.04556] |
| aligned_gain_over_tied | +0.10207 | [+0.09063, +0.11992] |
