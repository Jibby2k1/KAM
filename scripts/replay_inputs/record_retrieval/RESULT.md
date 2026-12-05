# Learning the right answer and learning the right record

**An answer-only objective produced two incompatible algorithms at nearly identical checkerboard accuracy.** In one seed the models found the correct record and read its value. In the other two seeds, across all three score maps, they suppressed the correct record, read a neighbor that matched only one field, and reversed its label. Directly supervising the address removed this behavior in all three observed seeds. Additive dot reached the same final retrieval accuracy as either nonlinear score.

![Where each answer-only product reader routes and how accuracy changes when only labels change](../../../docs/demo/media/record-shortcut.png)

## Matched experiment and controls

The earlier raw-token reader remained near chance even on its training examples. A typed parser now extracts each record's two categorical fields and its payload, and extracts two query fields from the same input tokens. It does not use the correct record to construct inputs. A learned router compares query fields with independently initialized key fields. A separate affine reader maps the weighted payload to answer logits. Additive dot, SiLU-shaped dot, and an explicit product correction to the two field affinities use the same 1,602 parameters and identical starting weights within seed. Each score runs with answer-only training and with an additional cross-entropy for the correct record. The six cells each use the previous experiment's exact 262,144 answer targets per fit, while changing the input representation and the model. This experiment compares score maps and supervision inside that shared new architecture, rather than isolating the parser's effect against the previous decoder.

Held panels reuse the original 64- and 96-token input roles, with 2,048 complementary query pairs each. The separate nine-record panel has 4,608 pairs with held conjunctions and random payload assignments with label counts constrained to four and five. The parser ignores position and filler once it has extracted the records, so scoring the width-96 carrier does not demonstrate learned long-distance recall. The nine-record cohort changes the number of candidate records. The fixed symbolic matching oracle scores every pair correctly, and both one-field masks give exactly 50% per-world accuracy on all original checkerboard panels. [Frozen protocol](PROTOCOL.md) · [Earlier raw-token comparison](../paired_table_retrieval/RESULT.md)

## Geometry and behavior through training

![Row selection and paired answer learning with two fields, plus actual query-to-record affinity matrices](../../../docs/demo/media/record-learning.png)

| Score and objective | Correct first row, four records | Both answers, four records | Both answers, nine records |
| --- | ---: | ---: | ---: |
| Additive dot, answer only | 33.33% | 99.77% | 74.66% |
| SiLU, answer only | 33.33% | 99.77% | 74.61% |
| Product, answer only | 33.33% | 100.00% | 72.31% |
| Additive dot, with address loss | 100.00% | 100.00% | 100.00% |
| SiLU, with address loss | 100.00% | 100.00% | 100.00% |
| Product, with address loss | 100.00% | 100.00% | 100.00% |

At update 16, additive dot with address supervision first-ranks the correct record **51.50%** of the time while getting both answers right only **8.20%**. Its address score keeps improving and the value reader catches up by update 64 (**98.76%** address, **98.75%** paired answers). The visualized affinity matrices use seed 881449, one of the fits that eventually learned the inverse-neighbor strategy without address supervision. The curves average all three seeds. At the fixed final checkpoint the primary address gain for adding supervision to additive dot is **+66.67 points**, with paired changes **[0, +100, +100]**. The three-seed Student interval is **[−76.76, +210.09]** points, reflecting the small number of independent fits. The perfect supervised scores are exact on the frozen panels, and do not estimate population performance.

All three supervised score maps finish with identical exact-match results. The product increases mean mass on the correct row from **98.36% to 99.98%** relative to dot, even though their final accuracy is the same. SiLU changes that mass by about **0.00001 percentage points**. Concentration is a distinct outcome from choosing the right row or producing the right answer.

## What the shortcut actually reads

The answer-only seeds **881449** and **881461** place about **74–75%** of their mass on one neighbor and **23–25%** on the diagonal record, with **less than 1%** on the correct record in the exhaustive-label diagnostic. The two seeds prefer opposite field directions, and all score maps preserve the same seed split. For example, the product model in seed 881449 predominantly reads the wrong row sharing only the second field. Forcing it to read the A payload produces a raw B-minus-A margin **+2.91**. Forcing the B payload produces **−2.92**. This flips the interpretation of the learned payloads. Gold-address forcing is correct on **0%** of cases for both shortcut seeds and on **100%** for the seed that learned the correct route. This is independent of the experiment's value-edit intervention. In the supervised additive-dot case, flipping the target payload instead of a matched other payload reduces the original-label margin by **22.61 logits** on average. Forced gold minus matched sham adds **15.25 logits**. These two tests intervene on value content and address separately.

To check the structure, keep records, row positions and the query unchanged while enumerating every assignment of A and B. The two answer-only shortcut seeds, which nearly saturate the historical checkerboards, yield **66.67%** both-correct across all balanced assignments, about **40%** on unbalanced assignments, and **0%** when every row has the same label. The exact-lookup seed and all address-supervised fits stay at **100%** in each condition. The outcomes closely match the simple rule of reading one wrong neighbor and returning its opposite. Lean exhausts the label assignments and checks that the rule is correct on **4/6 balanced**, **4/10 unbalanced**, and **0/2 uniform** cases. The general proof of negating the sum of all other rows supplies a separate shortcut for count-balanced data. The learned route here instead concentrated on one wrong neighbor. [Fixed label intervention](LABEL_BALANCE.md) · [Reconstructed route categories](balance-characterization.safe.json) · [Lean enumeration and alternate shortcut](BalancedExclusion.lean)

## Readout audit and limits

The [paired affine readout identity](DECOMPOSITION.md) reconstructs logits from the addressing mass on records with the correct label, a learned value contrast, and a reader bias. Across all frozen checkpoints in the three cohorts the maximum measured logit reconstruction error is **0.00000381**. Per-world and strict paired outcome checks agree away from the fixed numerical tie band. This decomposition is exact for this value-independent router and affine two-payload readout. In the answer-only fits, seed initialization selects which of two observed mechanisms fits the generated examples. No result here provides an asymptotic convergence theorem, evidence about topology, or natural-text transfer.

## Replay

Run the [fit and held scorer](run.py) with the [pinned generator](panel.py), [record model](model.py) and [nine-record generator](larger.py). The [readout audit](decompose.py), [exhaustive-label scorer](label_balance.py), [route reconstruction](characterize_balance.py) and [main summary](report.py) reproduce the separate measurement paths. [Aggregate report](summary.safe.json) · [Asset generator](export_geometry.py)

HPG L4 fixture **54306407**, fit array **54306408**, held array **54306409**, decomposition array **54306445**, and label-count array **54306850** all completed with exit code 0:0. The completed arrays used uf-dsi and reserved no new Bala GPUs. Held fit access was gated on all three complete fit tasks, and the count diagnostic was locked after validation and before held scores were collected.
