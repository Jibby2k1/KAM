# What the models learned from opposite answers with identical questions

The trained models remained at chance on unseen field pairs. At the original context length, training made models more likely to change their predictions when the table changed. It made them about equally likely to change in the right direction and in the wrong direction. Neither contextual SiLU nor changing the static KAM score solved the lookup under this recipe.

![Both-correct versus both-wrong trajectories, a matched evidence edit, and attention to the target position](../../../docs/demo/media/table-retrieval-learning.png)

## A test where local text cannot leak the answer

Each generated table has four records, two categorical fields, and a balanced binary value assignment. The two scored worlds use identical record addresses, an identical final question and opposite labels, verified by lookup. The training role includes both checkerboards and arbitrary balanced assignments. The main held panels use checkerboards. They query all four records in both worlds, leaving no single-field shortcut. All 24 symbols in each field appear in each role, while exact field pairs are disjoint. Each fit observes 288 field pairs and 262,144 supervised answers. Each held width observes 144 field pairs in 512 table layouts. Width 64 shares at least 33 final input tokens per pair, and width 96 shares at least 65. The width comparison changes both distance and amount of distractor text. This is a generated composition holdout, with no claim about natural WikiSQL coverage. [Frozen protocol](PROTOCOL.md) · [Independent tuple and layout audit](panel-audit.safe.json)

The five KAM arms have 29,474 parameters, equal starting tensors within seeds and the same eager projection, score-shaping and Flash operation shapes. The widened dot arm has 29,516 parameters and a different feedforward-to-bank allocation. The matched fit uses identical target exposure and optimizer settings. Timings are logged descriptively. The original three seeds completed all six arms at five fixed ages, with held access after completion of every fit.

## Paired results

| Model | Width 64 per-world correct | Width 64 both correct | Width 64 both wrong | Width 96 both correct |
| --- | ---: | ---: | ---: | ---: |
| Widened dot | 50.30% | 18.57% | 17.97% | 0.20% |
| Identity KAM | 49.81% | 15.43% | 15.80% | 0.00% |
| Contextual Q SiLU | 49.86% | 9.07% | 9.34% | 0.00% |
| Contextual K SiLU | 49.97% | 14.49% | 14.55% | 0.00% |
| Contextual Q and K SiLU | 49.92% | 14.36% | 14.52% | 5.44% |
| Static bank SiLU | 49.67% | 10.34% | 10.99% | 3.92% |

The primary contextual-Q/K-minus-identity change in width-64 both-correct is **−1.07 [−46.09, +43.94] percentage points**, with seed effects of **−8.79, −14.06, +19.63**. Final width-64 held NLL is 0.69314–0.69322 across the six displayed arms, close to the no-information baseline of log 2. On the width-96 held panel, contextual Q/K gets both worlds right on **5.44%**, and gets both wrong on **5.44%**. Identity KAM answers both worlds the same way in every final width-96 case. Uncertainty intervals use the three paired fits, with both test layouts fixed. The long-panel positive completion is entirely from one seed and has no direction advantage.

When labels are opposite, a model changes its prediction exactly in the pairs where it gets both right or both wrong. Chance-correcting the completion rate for that flip rate recovers per-world accuracy minus 50%. The [paired accounting proof](PairedChoiceAccounting.lean) verifies the identity. Some heads assign substantial mass to the target position, but the mass alone cannot distinguish value-token attention from selective lookup.

## The intervention and an equivalence found during analysis

On width 96, substituting the target cell's opposite value loses **−0.00362 [−0.01765, +0.01040]** original-label logits relative to the matched wrong-cell edit for identity KAM, and **−0.01215 [−0.06248, +0.03818]** for contextual Q/K. Positive would indicate a stronger correctly oriented response to the target than to the wrong cell. Several other arms have similarly small, uncertain responses.

The registered target-restoration contrast is **algebraically identical** to the target-flip contrast when both complementary worlds are averaged with signed labels. Swapping the worlds interchanges the two paired presentations and reverses the margin orientation, so the pooled numbers agree. The scorer retains both for reproducibility. The figure reports the unique contrast once, and the Lean audit checks the equivalence. This prevents a single measurement from being read as two independent tests of necessity and sufficiency.

[The exact constructive dot read](THEOREM.md) solves the same logical lookup when handed separated field representations. The learned null says that none of these end-to-end models acquired that address and readout reliably under the tested training recipe. It leaves open whether training exposure, representation of the records, or value transport is the binding constraint.

## In-role and forced-address follow-up

Exact training-tape replay remains near binary chance, so the held result cannot be explained solely by unseen conjunctions. An independent gold-address intervention strongly helps one seed and harms another with the same identity KAM architecture. [Tape replay, seed-resolved intervention and figure](ADDRESS_RESULT.md)

## Reproduction

The [generator](panel.py), [model and intervention runner](fit.py), [runner source seal](SOURCE.sha256), [panel audit](audit_panels.py) and [score and figure verifier](report.py) are included. The [aggregate receipt](summary.safe.json) gives per-seed intervals, both-wrong rates, headwise target masses, effective ranks, and bank-off endpoint values. HPG fixture 54305514, fit tasks 54305515_0–2, and held tasks 54305516_0–2 finished with exit code 0:0. The 18 fits and held scoring used UF DSI L4 jobs without new Bala reservations.
