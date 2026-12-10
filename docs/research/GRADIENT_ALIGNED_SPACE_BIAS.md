# A constant logit reproduces the first-update space effect

Use the first-step checkpoint from the aligned embedding pilot. Remove only the output correction for the standalone ASCII space token, preserving the input correction, the shared table and every other output logit. Recover the native context-dependent difference in the space logit on each token-prediction position. Compare two scalars estimated on the 48 fit calibration hosts: the mean native logit difference and the maximum-likelihood bias for the space event. Score on the independent 48 fit-audit hosts. Both evaluations use the same frozen one-step checkpoint and three paired seeds.

Let $z$ be the space logit minus the log-sum of all other logits, and let $y$ indicate whether the target is space. Changing only that logit by $b$ changes its NLL by $\operatorname{softplus}(z+b)-\operatorname{softplus}(z)-yb$. Conditional token probabilities given a nonspace target stay exactly the same. The likelihood-optimal scalar on calibration solves $\sum_i\sigma(z_i+b)=\sum_i y_i$. Lean verifies the odds multiplier and conditional complement identities. [Lean proof](SingleTokenBias.lean) · [Compiler and axiom audit](SingleTokenBias.audit)

| Space correction | Audit gain over removing the space output row | Simultaneous interval |
| --- | ---: | ---: |
| Native context-dependent correction | +0.010871 | [+0.010307, +0.011529] |
| Constant from the mean native shift | +0.010802 | [+0.010235, +0.011458] |
| Constant minus native, paired | −0.000069 | [−0.000098, −0.000041] |

The equal-shift constant retains 99.36% of the native first-step gain in point estimates. The native space delta varies by about 0.0027–0.0040 logit units across audit positions within a seed. On this tokenizer and at this age, the space correction primarily performs an almost constant odds adjustment. That statement applies to the space output contribution. Input and other-slot effects remain in the frozen model.

Solving the separate scalar calibration problem yields offsets of 4.31–4.67 logits and a gain of 0.7433 [0.6872, 0.8030] bits per byte on the fit audit. This larger intervention answers how much loss is available from calibrating this binary event to convergence. It has a different optimization budget from the one native AdamW update. Final-checkpoint native calibration and the nonspace conditional loss are separate comparisons.
