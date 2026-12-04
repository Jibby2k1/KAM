# Training on the weakest margins improves strict binding modestly

Giving more training weight to the weakest corner of each quartet improves strict held learning-curve area for both nonlinear query heads under doubled nuisance. SiLU gains **1.69 [1.20, 2.18] points** and quadratic gains **1.29 [0.80, 1.78] points**, with simultaneous intervals across the two primary effects. Both estimates fall short of the prespecified 2-point minimum. Both meet the seed-consistency and ordinary-nuisance preservation criteria. [Frozen protocol](JOINT_MARGIN_PROTOCOL.md) · [Per-fit and per-age aggregate](joint-margin.safe.json)

![Matched ordinary-loss and joint-loss learning curves at doubled nuisance, with primary paired effects and the practical threshold](../../../docs/demo/media/query-joint-margin.png)

[Vector figure](../../../docs/demo/media/query-joint-margin.pdf) · [Plot source](plot_joint_margin.py)

| Both cues in the query | Doubled nuisance learning-curve gain | Positive paired seeds | Doubled nuisance terminal strict accuracy | Ordinary nuisance terminal effect |
| --- | ---: | ---: | ---: | ---: |
| SiLU | +1.69 [1.20, 2.18] points | 12/12 | 93.36% → 94.66% | +0.65 [0.04, 1.39] points |
| Quadratic | +1.29 [0.80, 1.78] points | 11/12 | 93.32% → 94.88% | 0.00 [−0.13, +0.13] points |

Secondary terminal intervals resample the same 12 paired fits. On doubled nuisance, pointwise prediction NLL falls by **0.00744 [0.00410, 0.01126]** for SiLU and **0.00986 [0.00410, 0.01692]** for quadratic. Within-quartet margin dispersion also falls. The doubled-minus-ordinary learning-curve benefit is **−0.16 [−0.55, +0.30] points** for SiLU and **+0.02 [−0.31, +0.38]** for quadratic. This supports a modest optimization change under the tested generator. Extra robustness in learning-curve area remains unresolved.

Colocated affine stays at zero strict accuracy. A joint loss can put more gradient on the weakest margin and still faces the same expressivity bound. Splitting the factors restores the affine witness because the query–key dot product can perform the multiplication directly. These controls distinguish a training objective from a representational change. [Checked score-bound comparison](README.md) · [Exact loss and margin derivation](../../../docs/research/QUARTET_OBJECTIVE.md)

The replay uses 144 fits, 2,016 checkpoints and disjoint magnitude combinations. It verifies exact matching initial outputs and gradients, the original AdamW schedule and identical sample exposure. Held scoring reauthenticates the training and development seal before constructing either held panel. Independent one- and four-worker held replays produce identical aggregate bytes. No native language or new model checkpoint was used. [Runner](run_joint_margin.py) · [Generated objective fixture](fixture_joint_margin.py)
