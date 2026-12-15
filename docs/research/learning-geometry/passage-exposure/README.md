# Is the branch useful only on text it saw?

The [previous comparison](../training-reversal/) found opposite effects on training and evaluation text. Changing the source also changed which examples were familiar. Here we hold the passages fixed and change which ones the model sees during training.

![Benefit of the paired branch over four passes](exposure.png)

## The difference between use and advantage

For the orthogonal query, removing the learned branch increased loss by 4.288 millinats per token on seen passages and 3.667 [3.100, 4.269] on unseen passages. About 86% of the mean benefit remained. The seen advantage grew from 0.0025 at update 112 to 0.184 at 224 and 0.621 [0.511, 0.748] at 448. This was below the prespecified 1 millinat threshold. The effect persisted when repeated spaces were excluded from scoring.

Compare instead to an independently trained dot model. The unseen advantage shrinks to 1.523 [1.133, 1.890] millinats. The paired model with its trained branch switched off starts at a disadvantage to dot. A large drop after removing a component can therefore overstate the value of including it during training.

| Query | Unseen NLL | Unseen accuracy | Branch benefit seen | Branch benefit unseen | Difference |
|---|---:|---:|---:|---:|---:|
| Dot | 3.60049 | 31.376% | — | — | — |
| Orthogonal | 3.59897 | 31.403% | 4.288 | 3.667 | 0.621 |
| Sum and difference | 3.59896 | 31.401% | 4.273 | 3.658 | 0.615 |
| Linear control | 3.60005 | 31.384% | 1.766 | 0.869 | 0.897 |

NLL is in nats per token. The final three columns are millinats per token. Neither nonlinear model cleared the 5 millinat threshold against dot. Both had a smaller exposure difference than the linear control. The orthogonal difference minus linear was −0.276 [−0.395, −0.149]. No evidence here that nonlinear queries are especially sensitive to having seen a passage.

## How widely did the difference appear?

Across matched pairs, 62.1% favored the seen assignment for orthogonal, 61.7% for sum and difference and 74.9% for linear, counting ties as half. The corresponding medians and trimmed means also cleared the secondary tests. Small effects extend across many pairs. They do not meet the primary magnitude rule.

## What changed between fits?

At each of 16 starts, two fits shared 3,072 windows. We matched 512 pairs within source by repeated-space count, then randomized which member went into each fit. Both fits scored the same 1,024 windows. Each role has 76,800 targets per start. Training included 448 updates per fit over four passes. The intervention switches the query residual off with all weights frozen, with a backbone transplant and restoration check. All 128 fits ran across 25 L4 jobs, 654 GPU seconds. The data were previously opened. No two windows shared a contiguous 32-token span. Shorter overlaps are possible.

The intervals are simultaneous paired bootstrap intervals conditional on this corpus, with 100,000 draws over 16 start and assignment combinations, adjusted over 18 primary or nine secondary contrasts. The 8,192 pair observations reuse data. Replacing 512 passages at once cannot isolate any single passage's influence. This experiment rules out a simple sign reversal from withholding familiar-source passages in this setting. It leaves source composition and the difference in training budgets unresolved.

[Worked interaction and Lean proof](DERIVATION.md) · [Primary tests](gates.csv) · [All measurements](metrics.csv) · [Pair diagnostics](pair-summary.csv) · [Secondary tests](pair-gates.csv)

In the primary file, unseen_cost is the negative of unseen benefit. D, O, P and L denote the four rows above. The accuracy rows in the measurements file report native minus deleted accuracy as benefit.
