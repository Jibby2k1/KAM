# A sharp limit on how much the inverse can reweight a token

The raw neural prediction p and count prediction c are probability laws on a finite vocabulary. The [equal-weight inverse](../partner/README.md) maps them to q by multiplying p by Y and then normalizing.

    Yᵢ = (pᵢ+cᵢ)/(2pᵢ+cᵢ)       μ = Σ pᵢYᵢ       qᵢ = pᵢYᵢ/μ

**The second moment of q/p under p is at most 17/16.** Equivalently, the Pearson χ² divergence from p to q, with p in the denominator, is at most 1/16. The root mean square change in the likelihood ratio from 1 is at most 1/4. The second-moment result permits zero entries, with null terms contributing zero. The log-score result below assumes p is everywhere positive.

## Why the constant is sharp

The count law limits which coordinates can be heavily upweighted. In fact, for any scalar d the coordinate identity below follows by clearing denominators.

    pY² + (c/2)(1−Y−d)² = (3/2−2d)pY + (d−1/2)p + d²c/2

Sum the identity and set d = 2μ−1. Completing the square gives an exact certificate with two nonnegative remainders.

    (17/16 − Σ qᵢ²/pᵢ) μ²
      = (1−7μ/4)² + Σ (cᵢ/2)(1−Yᵢ−(2μ−1))²

With two outcomes take p = (1/5, 4/5) and c = (1, 0). Then μ = 4/7, q = (3/10, 7/10), and both remainders vanish. This witness allows the count component to put zero mass on one outcome. Strictly smoothed count laws can approach this example continuously. This differs from the [total variation extremizer](Weights.md), where the first mass is 1/3.

## A finite change in log loss

For 0 ≤ h ≤ 1 consider the predictor that multiplies q by (q/p)ʰ and normalizes. Its normalizer is E_q[(q/p)ʰ]. The exponential secant inequality gives

    (X/M)ʰ ≤ (1−h) + hX/M,   X=q/p,   M=17/16.

Averaging under q and applying the second-moment bound shows that the normalizer is at most Mʰ. Thus the additional log probability of an observed label y relative to q is at least

    h [ log(qᵧ/pᵧ) − log(17/16) ].

The Lean theorem covers each token. Averaging gives the same bound with the observed mean raw-to-inverse NLL saving G replacing the log ratio. This holds even with different predictions at each position. Sharpness is claimed for the second moment. Interpolation can be loose for 0 < h < 1.

Across 192 previously scored fit and source combinations the smallest G was 0.08159618 nats per token. Subtract log(17/16) and multiply by h. This guarantees at least 0.00419431 extra nats at h = 0.2 and 0.02097155 at h = 1 on these labels. The [eight group minima](lower.csv) cover two sources, two scorers and two training objectives with 24 fits each. Transfer and improvement over a calibrated blend remain separate empirical questions.

![Guaranteed additional savings across the observed range](envelope.png)

## Unequal weights

For A ≥ 0 and k > 0 let dᵢ = Akcᵢ/(pᵢ+kcᵢ), m = Σ pᵢdᵢ and Xᵢ = (1+dᵢ)/(1+m). This gives a normalized likelihood ratio. The key identity, with p and c denoting one coordinate, is

    p(d−m)² + kc(A−d−m/k)² = (A−2m/k−2m)pd + m²p + (m²/k)c.

After summing and dropping the second square, the variance of d is bounded by Am−(1+1/k)m². Dividing by (1+m)² and completing a square gives

    Σ pᵢ(Xᵢ−1)² ≤ A² / [4(A+1+1/k)].

The binary extremizer places all count mass on an event of p-mass k/[1+k(A+2)]. In particular let 0 < β ≤ 1, 0 < λ < 1, r=λ/(1−λ), A=(1−β)/β and k=βr. For x=c/p on the support of p, the unnormalized ratio becomes (1+rx)/(1+βrx). The bound becomes λ(1−β)²/(4β), attained at event probability βλ/(1+βλ). At equal weights this recovers 1/16 and 1/5. The general theorem concerns the stated ratio. It does not derive optimality of a training procedure.

## Verification

Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0. The script rebuilds [Anchor](../training-reference/anchor/proof/Anchor.lean) and [Link](../partner/Link.lean), then checks 9 statements in Second.lean, 14 in General.lean and 27 in Weights.lean. The [audit](audit.log) treats warnings as errors and checks axiom dependencies. Lean verifies real arithmetic. The observed scores and numerical implementation require separate checks.
