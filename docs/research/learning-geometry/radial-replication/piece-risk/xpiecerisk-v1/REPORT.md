# When does a small correction improve log loss?

**A negative initial slope guarantees a nonempty interval of improvements on that same finite panel.** How far one can move depends on how unevenly the correction changes target probabilities. In particular a negative slope can coexist with a worse full correction.

## The result

Fix observed target positions i with strictly positive probabilities pᵢ under a baseline and qᵢ under a candidate. Repeat observations as separate positions. Write E for the arithmetic mean over positions.

- The mixture probability is (1−t)pᵢ + tqᵢ. Let L(t) be its mean negative natural log.
- Define rᵢ = qᵢ/pᵢ − 1, d = −E[rᵢ] and M = E[rᵢ²]. M is an uncentered second moment on the scored targets.
- For 0 ≤ t ≤ 1/2, **td ≤ L(t) − L(0) ≤ td + 2t²M**. The right derivative at zero is d.
- If d < 0 then M > 0. Every **0 < t ≤ min(1/2, −d/(4M))** saves at least −td/2 nats per target. This is a sufficient step bound. It need not be optimal.

The scalar inequality follows by applying log u ≤ u−1 to 1+x and its reciprocal. For x ≥ −1/2 the remainder above −x is between zero and x²/(1+x) ≤ 2x². Substitute x = trᵢ and average. Dividing by positive t squeezes the right difference quotient to d. The explicit step makes the upper remainder no more than half the predicted gain.

## What this explains

The [original table](../xpiecemass-v1/scores.csv) gives the following comparisons against the unmodified baseline. Positive savings favor the protected candidate.

| Panel | d at zero | Savings at t = 1, nats per target |
| --- | ---: | ---: |
| XSum | −0.043613 | +0.015355 |
| arXiv | −0.025779 | −0.003927 |

Taking the reported slopes as accurate, the arXiv correction starts in a helpful direction but loses at full strength. The theorem supplies no numerical step from these summaries alone because they omit M. A [separate numerical replay](../xpieceriskfit-v1/moments.csv) supplies the missing second moments. The bound uses observed targets, so selecting a step this way on a test panel would reuse its labels. A step chosen on a separate development panel would still require evaluation for transfer. No additional data were scored here.

## Protected mass

For a finite vocabulary and a subset S, let C be the original distribution and X the proposed distribution, both strictly positive. Inside S multiply each X entry by C(S)/X(S). Outside S retain C exactly. Lean proves positivity, preservation of total mass and of the mass on S, including the empty-set case. For i outside S it also proves that every interpolation between the original and corrected probabilities after the same affine backoff bᵢ + αᵢCᵢ equals the original probability. This corresponds to the protected branches of [evaluate.py](../xpiecemass-v1/evaluate.py). It does not extend to the unrestricted branch.

## Verification

[Risk.lean](Risk.lean) proves the statements in real arithmetic. The derivative is expressed directly as the limit of the right difference quotient. The Python implementation, observed slopes, floating-point errors and generalization to new data are outside the formal claims. The log-loss results need only positive target probabilities. They do not require an assumption of independent observations.

Use `lake env lean -DwarningAsError=true Risk.lean` with Mathlib v4.23.0. [Lean 4.23.0 audit](audit.log) checked all twelve theorems with warnings treated as errors. Only propext, Classical.choice and Quot.sound appear.
