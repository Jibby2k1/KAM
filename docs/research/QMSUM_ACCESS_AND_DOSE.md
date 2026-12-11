# Evidence access and state write strength

The frozen 32K reader benefits when annotated older evidence is
made available alongside recent context. That evidence recovers
**15.1%** of the prediction gap from recent-only to the full
transcript. A separate state-restoration experiment shows that
the rank-16 signed direction helps at small strength and hurts
at full strength. Both results use new interventions on the
previously scored 19 QMSum test groups.

## How much does selected evidence recover on its own?

| Retained context comparison | Gain (nats per reference token) | Paired 95% |
| --- | ---: | ---: |
| Annotated older evidence over recent-only | +0.457 | [0.348, 0.566] |
| Annotated over exact-length matched older content | +0.299 | [0.206, 0.397] |
| Matched older content over recent-only | +0.158 | [0.099, 0.216] |
| Intact transcript over recent-only | +3.022 | [2.783, 3.261] |

The final 512 transcript tokens, query, template, reference,
and all original positions are preserved. Unavailable older
embedding vectors are zeroed. Both restricted evidence variants
preserve the same exact number of older tokens. All prompts reuse
the previously sealed QMSum test group set. The restricted
reader is evaluated at its existing weights; no model is trained
in this comparison.

## Why a locally good rank-16 write can fail

If p is the erased-state next-token distribution and u the
projected logit direction, write a fraction a of that direction.
For reference token y, its change in loss is

$$
a\left(\mathbb{E}_p[u] - u_y\right)
+ \log\mathbb{E}_p[\exp(a u)] - a\mathbb{E}_p[u].
$$

The first term is the signed first-order change. The remaining
term is nonnegative and equals the KL divergence from the
baseline distribution to the updated prediction. All observed
terms have a direct finite computation. The diagnostic evaluates
a float32 affine readout and float64 accounting while keeping
the same frozen projections and original token positions.

For the signed projection, the infinitesimal gain has slope
**+0.700 [0.553, 0.865]** nats per token per unit strength.
At a quarter write, the tangent predicts a gain of **0.175** and
the normalization penalty is **0.090**, leaving **+0.085
[0.065, 0.104]**. At full strength the penalty grows to **1.118**,
leaving **−0.418 [−0.718, −0.183]**. Evidence PCA also has a
positive mean initial slope yet loses at full strength.
The small-dose numbers diagnose the original failed intervention.
They do not select a deployed strength or establish a learned
inference-time policy. [Lean log-partition bound](StaticBiasCalibration.lean)

![Restricted annotated content and rank-16 restoration strength on the same 19 QMSum groups](../demo/qmsum-access-dose.png)

Jobs 55198199, 55199150 and 55199293 reproduce the original tape,
run the interventions, and calculate the paired aggregate.
[Access and dose summary](qmsum-access-dose.json) ·
[Native evidence qualification](QMSUM_NATIVE_EVIDENCE.md) ·
[Matched rank-16 restoration](QMSUM_STATE_RESTORATION.md)
