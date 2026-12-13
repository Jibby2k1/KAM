# Smooth both sides to preserve the right answer

Suppose the next token is A three times out of four. Blend the model with a fair coin before scoring. A model that always says A now produces exactly 75% A after blending. Scoring the blended output against observed tokens alone rewards a model that assigns **zero** standalone probability to B. If we also blend the labels with the same fair coin, the target becomes 62.5% A. To match that, the model itself must say 75% A. Lean checks both strict preferences in `witness`.

## The training rule

Fix one context and a nonempty finite vocabulary. Let q be the true conditional law, p the neural report, c a fixed strictly positive distribution, and M(p) = (p+c)/2. The experiment uses c uniform over 2,046 tokens. For outcome y the [protocol](../PLAN.md) scores

$$
  S(p,y)=-\log M(p)_y-\sum_i c_i\log M(p)_i
  =2\,\mathrm{CE}\left((e_y+c)/2,M(p)\right).
$$

The factor of two retains the observed-token term's coefficient. Using log(p+c) in the implementation removes the constant 2 log 2 from S. The hybrid is the arithmetic mean of S and ordinary negative log likelihood. The Lean definition `score` uses one copy of CE and `protocol` scales it by two exactly as above.

Averaging labels replaces the one-hot vector by q. Subtracting the expectation at p=q cancels the target entropy. Write D for KL(q ‖ p) and R for KL(M(q) ‖ M(p)). The following are **population excess losses relative to reporting q**.

| Training rule | Excess | For p different from q with finite D |
|---|---:|---:|
| Ordinary | D | D > 0 |
| Matched, protocol scale | 2R | 0 < 2R < D |
| Hybrid, protocol scale | D/2 + R | D/2 < D/2 + R < D |
| Matched, unscaled CE | R | 0 < R < D/2 |
| Half ordinary, half unscaled CE | (D+R)/2 | D/2 < (D+R)/2 < 3D/4 |

**Smaller excess means a softer penalty for the same mistake.** These inequalities compare different objectives at one report. They cannot rank trained predictors on ordinary log loss.

## Why the bounds hold

1. The tangent inequality a log(a/b) ≥ a−b is strict for unequal positive a and b. Sum over the smoothed distributions. Both total one, and M is injective, so every p different from q gives strictly positive R. The optimum is unique over the full simplex, including its boundary.
2. For a=qᵢ, b=pᵢ, u=cᵢ and t=(a+u)/(b+u), the same tangent inequality gives a log t ≤ a log(a/b) + bt − a. Also u log t ≤ ut − u, strictly when a differs from b. Add them. The correction terms sum to zero because (b+u)t=a+u. Thus (a+u) log t ≤ a log(a/b), strictly on every differing coordinate. Summing proves 2R < D.
3. The first result needs no support assumption on p. The second uses `covered q p`, meaning every positive qᵢ has positive pᵢ. At zero qᵢ the ordinary summand is zero. Missing positive mass makes ordinary and hybrid losses infinite by convention. The Lean comparisons involving D only claim the covered case, avoiding any interpretation of Lean's real log at zero as a finite penalty.

## What the optimizer sees

At truth, each coordinate of the protocol expected loss has derivative −1 with respect to pᵢ. Feasible probability changes sum to zero. For qᵢ positive the ordinary diagonal curvature in probability coordinates is 1/qᵢ. The protocol curvature is 1/(qᵢ+cᵢ). Its ratio to ordinary is qᵢ/(qᵢ+cᵢ), and the hybrid ratio is half of one plus half that ratio. The same bounds hold for feasible tangent directions by summing against squared changes. At a token of probability cᵢ/99 the matched ratio is 1% and the hybrid ratio is 50.5%. Uniform smoothing can help limit extreme curvature in probability space while weakening the relative penalty on rare tokens. This does not bound parameter-space conditioning.

For softmax logits z, define wᵢ=(1[i=y]+cᵢ)pᵢ/(pᵢ+cᵢ). The chain rule gives

$$
  \partial S/\partial z_j=p_j\sum_i w_i-w_j.
$$

The observed-token weight probe records only pᵧ/(pᵧ+cᵧ). The extra distribution term changes the whole gradient. In particular the matched logit derivative at y tends to zero as pᵧ tends to zero for fixed positive cᵧ, while the hybrid derivative tends to −1/2. Thus even a strictly proper loss can give weak feedback on confident errors. These logit implications are analytic deductions. Lean checks the scalar probability derivatives and curvature ratios.

Everything holds pointwise for a reference fixed given the context, shared by prediction and label and independent of the realized outcome conditional on that context. A jointly learned or label-dependent reference needs separate analysis. The unrestricted population optimum gives no guarantee about finite models, optimization, generalization, calibration, rank, or a different deployment blend.

## Audit

Run `sh proof.sh` with Lean and Mathlib 4.23.0 available. The script uses the local installation when present. [Proper.lean](Proper.lean) includes the one-hot identity, expectation, strict propriety, contraction, both scalings, binary reversal, and scalar curvature. [audit.log](audit.log) lists all 22 theorems with warnings treated as errors and only propext, Classical.choice and Quot.sound.
