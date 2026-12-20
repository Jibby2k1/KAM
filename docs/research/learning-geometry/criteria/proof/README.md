# What does a training signal miss?

[Attention](Singleton.lean) · [Error statistics](Potential.lean) · [Four-row counterexample](Reversal.lean) · [Compiler and axiom checks](audit.log) · [Numerical checks](example.log)

## One visible key

A query with one visible key gives its value weight $\exp(s)/\exp(s)=1$ at every finite real score $s$. This identity persists through any finite stack. If the entering states agree, and the two models share the value paths and the maps after attention, every head supplies the same value. Their next states agree too. Induction gives the result for any depth. Thus changing only the query and key scoring functions is a negative control in this setting. Value projections, positional inputs, residual operations and feed-forward layers can still change a one-token state. The argument assumes the score enters only through the normalized weight. Extra keys, score-dependent gates and numerical overflow fall outside the proof.

For a hidden vector with preactivations $u_j$, pointwise activation $f$ and linear readout weights $w_j$, move the incoming and outgoing channels together by a permutation $p$. The readout is unchanged because the sum just changes order. If only the incoming channels move, the change in each output is exactly

$$\sum_j w_j\left[f(u_{p(j)})-f(u_j)\right].$$

This need not be nonzero. The argument compares deterministic maps at fixed parameters. Conclusions about a refitted classifier require measurements of the refit.

## Error entropy sees repeated mistakes

For each example let $y$ be a binary hit label, $p$ its forecast, and $r=y-p$ the residual. Use the uniform empirical Gaussian information potential with all ordered pairs including the diagonal,

$$V_t=\frac{1}{n^2}\sum_{i,j}\exp\!\left[-t(r_i-r_j)^2\right],\qquad H_t=-\log V_t.$$

Here $t$ is a common fixed precision. Constants shared by both forecasts at a given precision leave rankings unchanged. This is a finite-sample criterion. It is distinct from the entropy of a token distribution.

**A shared bias disappears.** Adding the same constant to all predictions preserves every pairwise residual difference. Every statistic that applies a fixed function to those differences and sums with fixed pair weights stays equal. On one hit and one miss, all constant forecasts have this same statistic. Their mean log loss is $-\tfrac12\log(p(1-p))$, minimized uniquely at $p=1/2$ for interior probabilities. The gap arises because $p(1-p)=1/4-(p-1/2)^2$.

**A zero mean can still hide a reversal.** Here the labels stay fixed, and both forecasters have exactly zero mean residual. Lower loss and lower error entropy each look desirable in isolation. They order the forecasters in opposite ways.

| Quantity | A | B |
|---|---:|---:|
| Labels | 1, 1, 0, 0 | 1, 1, 0, 0 |
| Hit probabilities | .9, .7, .1, .3 | .2, .2, .8, .8 |
| Residuals | .1, .3, −.1, −.3 | .8, .8, −.8, −.8 |
| Mean log loss, nats | **0.231** | 1.609 |
| Error entropy at $t=100$, nats | 1.359 | **0.693** |

For every $t\ge100$, B receives at least eight unit terms from 16 ordered pairs. Each error repeats twice. Therefore $V_t(B)\ge1/2$. For A, only four pairs coincide and all other distances are at least .2. Each of those other kernel values is at most $e^{-4}\le1/5$, so $V_t(A)\le(4+12/5)/16=2/5$. Hence $H_t(B)<H_t(A)$ although **B gives less probability to every correct outcome**. Zero mean residual is only calibration in the aggregate.

## What can an anchor restore?

For weights summing to one, the squared score decomposes exactly as

$$\sum_i w_i r_i^2=\tfrac12\sum_{i,j}w_iw_j(r_i-r_j)^2+\left(\sum_i w_i r_i\right)^2.$$

A mean anchor restores the missing location information for this quadratic **distance**. It cannot repair the Gaussian reversal above since both means are zero.

Measuring Gaussian similarity to zero instead, $C_t=\operatorname{mean}_i\exp(-t r_i^2)$, favors A on every row for any $t>0$. But on the two balanced labels this separate criterion prefers the constant .9 forecast over .5 for every $t\ge100$. The .9 forecast gets a large reward for the hit while its penalty on the miss saturates. At $t=100$, the two mean log losses are 1.204 and 0.693 nats, respectively. Thus each comparison requires its own likelihood check. The examples establish counterexamples to a general guarantee. They do not measure how often a training procedure encounters these configurations.

## Reproduce

Use Lean 4.23.0 with compiled Mathlib v4.23.0 on LEAN_PATH. Run `bash proof.sh` here, setting LEAN_BIN if needed. The script rebuilds in a temporary directory, treats warnings as errors and checks the axiom output against the names of all 22 theorems. The only reported axioms are propext, Classical.choice and Quot.sound. Run `python3 -B example.py` for independent arithmetic checks of the tables, eight kernel scales, and 512 randomized examples of the other identities. Numerical checks are subject to rounding.
