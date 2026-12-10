# How the aligned correction spreads across token rows

The top sixteen training target IDs were fixed by frequency. With the aligned checkpoint frozen, retain the corrections for those IDs only, retain only the other rows, or remove all correction rows. The shared table and the rest of the model remain fixed. Native scores replayed within the registered tolerance and an independent CPU aggregation reproduced all 24 simultaneous intervals.

At step 256, retaining only the top sixteen rows preserved 87–91% of the benefit measured by removing all corrections. At 2,048 updates it preserved 82–89%. The cost of removing the other rows increased from 0.043–0.050 to 0.130–0.176 bits per byte. The frequent rows still account for most of the frozen correction effect, while the other rows become more consequential. The earlier space-only result uses different, fit-only windows, so this table compares the two longer checkpoints on the same four opened roles.

The retained percentages are descriptive ratios of paired point effects. Error bars in the course figure refer to the loss increase, using simultaneous intervals. These interventions do not measure how a permanently restricted model would train.

| Evaluation source | Update | Frequent-row benefit retained | Loss increase without other rows | Simultaneous interval |
| --- | ---: | ---: | ---: | ---: |
| federal-held | 256 | 87.9% | 0.04995 | [0.04157, 0.05984] |
| federal-held | 2048 | 82.1% | 0.17633 | [0.14126, 0.21151] |
| transfer-held | 256 | 87.1% | 0.04765 | [0.03972, 0.05785] |
| transfer-held | 2048 | 82.1% | 0.16549 | [0.13427, 0.19155] |
| uk-held | 256 | 89.5% | 0.04726 | [0.03774, 0.05808] |
| uk-held | 2048 | 85.9% | 0.13846 | [0.11541, 0.15993] |
| web-held | 256 | 90.9% | 0.04349 | [0.03752, 0.05105] |
| web-held | 2048 | 88.7% | 0.13037 | [0.10512, 0.16047] |

HPG replay 55030487 completed. [Full aggregate](GRADIENT_ALIGNMENT_TOKEN_TRAJECTORY.json)
