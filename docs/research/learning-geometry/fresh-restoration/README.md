# Key and value restoration replicated across both sources

![Fresh paired results](effects.png)

The original prefix helped both models on both new panels. Restoring its keys and values together recovered 99.4–99.9% of the mean donor deficit across the four cells. In every cell the joint gain exceeded the sum of the two separate gains. This interaction passed all prespecified criteria. Mixed activations may be unnatural, so this establishes complementarity under this intervention. Both architectures exhibit the effect.

## Can a predictor that only copies explain the gain?

Group every vocabulary item by whether it occurs in the original older prefix, the donor older prefix and the retained recent inputs. Consider the tokens absent from all three. Measure how much the original history improves conditional log loss among those tokens. Assign zero contribution to targets outside the group. This diagnostic uses both possible histories and its mean has all targets in the denominator.

| Source | Model | Original over donor | Within absent group | Joint repair | Interaction |
|---|---|---:|---:|---:|---:|
| Reuters | Dot | 129.56 | 52.42 [24.41, 83.51] | 129.39 | 181.30 |
| Reuters | Radial | 140.61 | 56.90 [26.26, 90.02] | 139.89 | 212.00 |
| BillSum | Dot | 122.84 | 14.43 [−24.73, 62.68] | 122.16 | 317.56 |
| BillSum | Radial | 128.05 | 18.19 [−21.88, 63.82] | 127.49 | 367.68 |

Millinats per target. Positive means lower loss for original or restored states. On Reuters the within-absent contribution is 40.46% of each model’s mean benefit. The shared proportion is descriptive. This conflicts with an explanation in which the only change among all absent targets is a common rescaling. [Formal statement](null.md). BillSum failed the confirmation rule for that endpoint. It had just 186 absent targets, falling to 99 after screening. On the 56 screened bills the descriptive contribution fell to 3.13 for dot and 5.64 for radial. Joint repair still saved 91.97 and 95.38. No broad claim about absent vocabulary transfer, semantic retrieval or architectural superiority follows.

## What was held out?

New documents from the same source archives as the earlier study. No 16-token match with the training, calibration or four prior diagnostic panels. The Reuters-21578 continuation has 256 windows, 1,024 targets, 675 absent, 128 donor blocks. The BillSum shard yielded 96 qualifying bills, 384 targets, 47 donor blocks. Related bills can share substantial content outside the scored windows. The secondary screen removes entire donor blocks if any member has five-word set overlap of at least 25% of the smaller set with a training or calibration bill, leaving 56 windows in 28 blocks. Earlier separate experiments have some 16-token overlaps with BillSum. No project-wide or tokenizer freshness claim. The training procedure and 16 paired starts were reused.

The models read a 151-token window with four scored targets after input positions 63, 87, 111, 135. Restore both layers’ older keys and values while keeping the most recent 16 inputs. Including the first retained position too reproduced exact native logits. All 32 GPU jobs reproduced parameter, optimizer, history and stream references. Scores are mean log loss over the four target positions, not full-window perplexity. All 16 contrasts use 100,000 seed and donor-block bootstrap draws, two-sided percentile tails 0.025/16, 13 or more paired signs and every donor-block deletion in agreement. Two implementations reproduced the intervals.

[Adjusted estimates](tests.csv) · [Native metrics, swaps and sensitivity](details.csv) · [Earlier restoration comparison](../paired-restoration/README.md) · [Training corpus](../training-coverage/README.md). Machine-readable losses use nats. In the tables wire means Reuters and bill means BillSum. Read share as a ratio of two estimates. Only aggregate results are released.

Reuters-21578 Distribution 1.0, ApteMod, Reuters Ltd. and Carnegie Group, obtained via NLTK for research. BillSum by Kornilova and Eidelman from the FiscalNote training shard. These are same-source continuations. We applied the prior source-specific document-order rules, excluded identities and title families and screened exact token overlaps before scoring. We exhausted all 4,451 remaining candidate bills. This is a new-document comparison with identical model fits.
