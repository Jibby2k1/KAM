# A third of the labels can reverse the learned direction

On the controlled clause-pair task, randomly flipping about one third of the labels leaves the signed covariance moment pointed toward the true interaction. Flipping the same number of largest-gap labels reverses it. That happens in **all 12 fits at each of 128, 512 and 2,048 labels**. The maximum discrepancy between the measured projection and the registered gap-weighted prediction is **4.60×10⁻⁸** across all 108 fit, age and policy combinations. [Registered protocol](PROTOCOL.md) · [Exact aggregate](moment-corruption.safe.json.gz)

The difference comes from which labels carry the signal. A label on a family with a larger true score gap contributes more to the projection of the signed moment. At the 2,048-label budget, the 682 random flips carry **33.26%** of total gap, averaged across fits. The same count concentrated at the largest gaps carries **58.81%**. A flipped contribution becomes negative. Reversal begins when the flipped families carry more than half the gap sum. For example, flipping only the family with gap 3 among gaps 1, 1 and 3 gives a signed sum of −1. [Derivation and assumptions](THEORY.md) · [Ten checked finite statements](ClauseSignedMoment.lean)

| Direction-fitting labels | Random flipped gap share | Largest-gap flipped share | Signed-moment cosine, clean | Random | Largest-gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 32.03% | 57.98% | +0.854 | +0.517 | −0.292 |
| 512 | 32.79% | 58.89% | +0.959 | +0.733 | −0.515 |
| 2,048 | 33.26% | 58.81% | +0.988 | +0.910 | −0.773 |

The last three columns measure alignment with the known unit teacher, where +1 is the same direction and −1 is its reverse. In the largest-gap regime, adding labels makes the average alignment more negative. The stock-weighted first descent and direct ridge point in the same broad direction as the signed moment, and the direct ridge mean cosine reaches **−0.934** at 2,048. [Replay code](run_moment_corruption.py)

![Uniform and largest-gap corruption compared by gap share, fitted alignment and held strict accuracy.](../../../docs/demo/media/clause-moment-corruption.png)

[Vector figure](../../../docs/demo/media/clause-moment-corruption.pdf) · [Reproducible plot](plot_moment_corruption.py)

## Held behavior at unseen lengths

Every fitted direction gets the same disjoint 256 clean calibration labels, which choose a single nonnegative score multiplier. This calibration can turn an unhelpful direction off. It cannot rotate or reverse it. In the largest-gap regime it sets all **108** learned multipliers to zero across the fits, budgets and three estimators. Their scores then equal the **49.91%** stock-only reference on the clean held families. Direct ridge at 2,048 labels recovers **100.00%** under clean training labels and **93.87%** under random flips. For the signed moment the corresponding descriptive scores are **96.09%** and **83.55%**. Each reported accuracy uses 36,864 clean held families across unseen lengths 8, 12 and 16 and requires the correct rank in both relabelings. [Held counts and mean negative log likelihood](moment-corruption.safe.json.gz)

This study constructs label errors using the unobserved true gaps so that it can test a precise failure condition. It says how these estimators react under that condition. It leaves the prevalence of such errors on real language tasks and the effect of training separately parameterized nonlinear models unresolved. The fixed calibration constraint explains why a backwards direction gives the stock result here.

## Exact replay

Two CPU runs on Torch 2.10.0 reproduced the same private fit-lock digest `92ed5766e8cec21b6f50388e5a3df34728cdcb338c18f08d5419f2ee700912da` before held generation. The largest independently recomputed ridge objective-gap bound was **7.37×10⁻⁹** across the 108 fitted ridge models. Both held runs returned the same aggregate digest `d7ca4740ea144f45c7a5d9061d126c4b513cd485acccbd074ae5528a65760c66`. The downloaded gzip expands to those bytes. [Fixture and replay instructions](README.md)
