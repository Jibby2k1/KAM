# Where the extra prediction change comes from

In the exact replay on 24 Natural Questions articles with the evidence removed, the protected edit shifted the full prediction farther than its matched sham. For the SiLU routing variant, the registered test attributes the larger share to changes in the relative probabilities among other tokens. For the odd-correction routing variant, that contribution is positive, while the dominance test remains unresolved. [Preregistered decomposition](PROSPECT.md) · [Earlier finite-dose comparison](../EVALUATION_RESULT.md)

| Protected minus sham, millinats per supplied token | Odd correction [simultaneous 95% interval] | SiLU [simultaneous 95% interval] |
| --- | ---: | ---: |
| Whole-distribution KL | +1.982 [0.706, 3.258] | +2.262 [0.986, 3.538] |
| Gold token versus all others | +0.362 [−0.914, 1.638] | +0.467 [−0.809, 1.743] |
| Weighted KL among the other tokens | +1.620 [0.344, 2.896] | +1.796 [0.520, 3.072] |
| Other-token increase minus gold-event increase | +1.257 [−0.019, 2.533] | +1.329 [0.053, 2.605] |

The simultaneous lower limit on the last contrast clears zero for SiLU. For the odd-correction variant it falls just below zero. These are within-route decisions on the same fixed articles and seeds. The test does not establish a difference between routes. The calculation separates the probability assigned to the gold token from the composition of the remaining probability mass. An edit can preserve the former closely while redistributing the latter. The [Lean chain rule and witness](formal/GoldConditionalKL.lean) establish this distinction algebraically.

## Verification

Six non-Bala HPG GPU jobs **54287280–54287285** completed **1,164** total batch-one forwards. Independent CPU job **54289770** reproduced **1,152 of 1,152** archived answer-loss words and **864 of 864** archived full-KL words exactly. Maximum per-token decomposition error was **4.44 × 10⁻¹⁶ nats**. This is a repeated diagnostic on the already evaluated removed-evidence article role. [Aggregate and receipts](gold-kl-grade-54289770.safe.json) SHA-256 `7436c751647fc6eae4d7add43b5b8d51d8826169e9a74aeaf510af755b0bc1c5`. [Figure replay](plot_gold_kl.py)
