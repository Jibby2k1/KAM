# Which part of a memory gate helps?

**Reversing the residual hurt. Sharpening the ordinary gate helped more than following the residual in all nine seed-by-source comparisons.** The difference between them cleared a paired 95% interval on Web. APNIC and DataCite were less decisive.

A memory gate chooses how much to trust earlier words instead of the decoder's own next-word probabilities. A bad average score could reflect the total weight given to memory, the sharpness of the decision, or which prefixes the gate trusts. We isolated the third possibility by removing the fitted intercept and slope from the logit difference between a Fisher-weighted regression and ordinary least squares. That leftover direction is the **residual**. Its sign is defined using Fisher minus ordinary.

The three fits all favored the positive direction. Calibration retained their full steps of +0.5692, +0.5454 and +0.6645. The prespecified reversal test failed. On each of the nine evaluations the derivative at zero was positive. The tangent inequality below rules out a gain at **every** negative step on that sample, including the steps between plotted points.

![The fitted steps lie on the positive side of the response curve. The separate slope control saves more log loss in every panel.](direction.png)

## Three sources, one step per seed

Gains are millinats saved per target relative to the ordinary gate. Brackets are pointwise paired 95% intervals. The centered slope control gives more weight to memory above a fitted logit threshold and less below it. The intercept control changes all copy probabilities in the same direction.

| Source | Groups | Targets | Residual | Centered slope | Intercept |
|---|---:|---:|---:|---:|---:|
| Web | 64 hosts | 53,999 | +0.291 [+0.048, +0.533] | +1.281 [+0.788, +1.792] | +0.120 [−0.134, +0.382] |
| APNIC | 44 dates | 68,510 | +0.738 [+0.447, +1.011] | +1.055 [+0.591, +1.582] | +0.949 [+0.664, +1.250] |
| DataCite | 31 dates | 36,896 | +0.696 [+0.009, +1.671] | +1.561 [+0.957, +2.202] | +2.106 [+1.341, +3.272] |

The direct paired advantage of the slope control over the residual was +0.990 [+0.404, +1.601] on Web, +0.317 [−0.213, +0.924] on APNIC and +0.865 [−0.234, +1.886] on DataCite. The original Fisher-minus-ordinary change had a *negative* weighted slope against the ordinary logit in every seed, from −0.114 to −0.109. The supervised slope controls went in the opposite direction. This makes sharpening a plausible part of the explanation. These separate interventions cannot tell us how much of the original loss each component caused.

Where did the residual's positive gain come from? The observed word was in memory on 38,205 Web, 48,088 APNIC and 26,344 DataCite positions. Retrospectively splitting contributions by this event gives the following accounting. Each contribution uses all targets as its denominator.

| Source | In memory | Absent | Total | Change in average memory share, percentage points |
|---|---:|---:|---:|---:|
| Web | +1.828 | −1.537 | +0.291 | −0.0145 |
| APNIC | +2.092 | −1.354 | +0.738 | −0.0443 |
| DataCite | +2.070 | −1.374 | +0.696 | −0.0402 |

Rounding can affect totals. The residual preserves the training share by construction. On the three source panels its normalized magnitude exceeded one and needed clipping at just six positions summed across seeds.

## Scope

This exploratory replay used fixed native predictions and memory votes at step 128, with gate maps transported from step zero. It tests how a scalar adjustment changes a frozen forecast. All three sources were previously examined. The 24,000 paired resamples retain the three seeds together within each host or date and recompute token denominators. Their intervals are unadjusted. Hundreds of words from one date do not count as hundreds of independent replications. This evidence does not establish an advantage for Fisher-weighted training, a general optimizer, or a fresh publisher.

## A finite-sample intervention

At a fixed prefix, the ordinary gate has logit $o$, probability $g=\sigma(o)$ and slope $w=g(1-g)$. Write $f$ for the Fisher-weighted logit. Both logits include the existing stock offset and the clipped fitted contribution.

On training positions alone, regress $f-o$ on $(1,o)$ by weighted least squares with weights $w$. Divide the remaining residual by its largest absolute value, calling the result $r$. Other partitions use this same transform and clip to $[-1,1]$. The gate at step $t$ is

$$
g_t = g + t w r, \qquad -1\le t\le 1.
$$

Here $t=0$ preserves the ordinary gate. Positive $t$ follows the residual and negative $t$ reverses it. Even at $+1$, this operation need not reproduce the original Fisher-weighted gate.

There are three useful facts.

1. **Valid probability.** The largest change is $g(1-g)$. Thus $g^2\le g_t\le 1-(1-g)^2$. An initially interior probability stays interior.
2. **Two exact training moments.** The normal equations give $\sum_i w_i r_i=\sum_i o_i w_i r_i=0$. Hence every step preserves both $\sum_i g_i$ and $\sum_i o_i g_i$ on the fit sample. The first sum measures total probability assigned to the memory component. Neither equality is assumed on other text. This says nothing about the number of observed words that occur in memory.
3. **A computable sign.** Let $p$ and $c$ be the native and memory probabilities of the word that actually occurs, $q=(1-g)p+gc>0$, and $b=gc/q$. This last quantity is the posterior responsibility of memory. Since $g$ is interior and $0\le b\le1$, the signed response $a=r(b-g)$ has $|a|<1$. The new probability obeys

$$
\frac{q_t}{q}=1+t\,a,\qquad
F(t)=\frac{1}{n}\sum_i\log(1+t a_i).
$$

This log-score gain uses a word label only to fit and evaluate a direction. The deployed gate uses the prefix and fixed coefficient. If memory assigns zero to the observed word, $b=0$ and $a=-rg$. An observed word in memory can also have $b<g$ when the native predictor gave that word more probability.

## A constructive guarantee

Put $m=\frac{1}{n}\sum_i a_i$. On any nonempty fixed sample, $F(t)\le tm$ by the log tangent. Thus the wrong sign cannot help. If $m=0$, no allowed step improves this sample. Conversely, the feasible choice $t=m/3$ satisfies

$$
F(m/3)\ \ge\ m^2/6.
$$

For a direct proof, use $\log(1+x)\ge x/(1+x)$ for $x>-1$. At $x\ge-1/3$ this is at least $x-\tfrac32x^2$. Substitute $x_i=m a_i/3$ and average, using $a_i^2\le1$. Thus $m\ne0$ is necessary and sufficient for some strictly positive empirical improvement. This is a conservative certificate. The actual fit maximizes $F$ over the full interval. Its derivative is the mean of $a_i/(1+t a_i)$, decreasing strictly unless every response vanishes.

As a numerical example, take $g=0.2$, $r=0.5$, $p=0.1$, $c=0$. Then $q=0.08$, $a=-0.1$ and at $t=-1$ the gate drops to $0.12$. The word probability rises to $0.088$, a log gain of $\log(1.1)$. The example illustrates one row. The two moment conditions constrain the *whole* fit sample.

The [Lean proof](CueDirection.lean) verifies the probability bounds, probability ratio, moment conservation given the orthogonality equations, upper bound, sign exclusion and constructive lower bound. The [audit](CueDirection.audit) checks all seven theorems with Lean and Mathlib 4.23.0, warnings as errors, and only standard axioms. The normal equations in floating point, numerical optimization, finite data and source transfer require separate checks. The statement concerns a one-dimensional curve in forecast space. It gives no population guarantee or comparison of general optimizers.

## What would distinguish useful allocation from a generic correction?

The [protocol](PROTOCOL.md) fits each coefficient on 128 hosts and lets 64 disjoint hosts choose a shrinkage factor, including zero. Zero counts as rejecting the change. The same scalar fit and selection apply to a constant direction, a centered slope, a residual from shuffled Fisher weights and a randomized residual control. These have the same number of fitted scalar steps, with different possible step sizes in probability space. For a reversal, all three seeds must have negative training slopes, negative fitted and selected coefficients, and clear the ordinary gate and all four controls in each seed with paired lower 95% endpoints above zero on the source being discussed.

Calibration can reject the direction even if its training gain is guaranteed. All three source panels have been examined before. Intervals carry the three seeds together within paired host or date resamples and are descriptive. No optimum is chosen from their curves.

## Worked example where reversal really would help

To see what the negative result excludes, construct four synthetic prefixes in two pairs. In each pair both prefixes have the same ordinary gate $g$ and the same native probability $p=0.1$ for their observed words. Give the first prefix a visible residual cue of $+1$ and the second a cue of $-1$. These cues balance within each gate value. For this example only, assign memory probability zero on the first and $2p(1-g)/(1-2g)$ on the second.

| Ordinary gate | Memory probabilities for observed words | New gates at step −1 | Relative change in each observed probability |
|---|---:|---:|---:|
| 1/5 | 0 and 4/15 | 1/25 and 9/25 | ×1.20 |
| 1/3 | 0 and 2/5 | 1/9 and 5/9 | ×1.33… |

Any rule using only $g$ gives both members of a pair the same new gate $h$. The product of their two target-probability ratios is

$$
1-\left(\frac{h-g}{1-g}\right)^2\le1.
$$

Thus no such rule can improve their joint log score, even if it is nonlinear. Reversing the supplied cue instead gives $g^2$ and $2g-g^2$, conserving the pair's total memory weight while multiplying **both** target probabilities by $1+g$. The four-prefix mean gain is $\tfrac12\log(1.6)$ nats. That cue is deliberately informative. This existence example cannot establish that any learned gate discovers it. The [four additional Lean identities](CuePair.lean) and [compiler audit](CuePair.audit) check the per-pair algebra in units of the native target probability.

## Reproduction

The [aggregate file](DIRECTION.json) records the selected scalars and fit and calibration log scores, clipping fractions, group counts, paired intervals, contrasts and per-seed curves. The [experiment protocol](PROTOCOL.md) fixes controls and decisions. [The Python implementation](direction.py) implements the scalar algorithm and grouped scoring with a [generated test](test_direction.py). The distributed files contain no source text, individual forecasts or grouped scores. They allow independent checking of recorded arithmetic, synthetic behavior, and the figure. Rebuilding the model forecasts or resampling the original groups requires separate data.

Run these commands from this directory in an environment with NumPy, SciPy and Matplotlib.

```sh
python test_direction.py
python verify.py
python plot_direction.py
```

The [plotting script](plot_direction.py) produces a PNG and a [vector PDF](direction.pdf). To check the proofs, place the two Lean files in a project with Lean and Mathlib 4.23.0 and run the following commands in that project.

```sh
lake env lean -DwarningAsError=true CueDirection.lean
lake env lean -DwarningAsError=true CuePair.lean
```
