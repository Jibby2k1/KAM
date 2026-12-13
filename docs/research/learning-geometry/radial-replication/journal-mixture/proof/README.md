# How much of a neural advantage survives a half mixture?

Take the calibrated probabilities assigned to the actual next token. Write $s$ for signed training, $b$ for clamped training and $c$ for the shared count predictor. They must be positive. Mix probabilities with equal weights, then compute log loss in nats.

## One target

For any neural probability $p$, let $L(p)=-\log p$. The hyperbolic cosine is $\cosh x=(e^x+e^{-x})/2$. Factoring the arithmetic mean gives

$$
\frac{p+c}{2}
= e^{(\log p+\log c)/2}\cosh\left(\frac{\log(p/c)}{2}\right).
$$

Taking negative logs gives the exact saving over the mean component loss

$$
L\left(\frac{p+c}{2}\right)
= \frac{L(p)+L(c)}{2}-G(p,c),
\qquad G(p,c)=\log\cosh\left(\frac{\log(p/c)}{2}\right).
$$

The gap $G$ is symmetric, nonnegative and zero exactly when the probabilities agree. It measures disagreement on the observed token. A large gap alone cannot tell us which predictor was better.

## Comparing training rules

Define $A=L(b)-L(s)$ so a positive value favors signed training. Subtract the two mixture losses. The shared count loss cancels, giving

$$
A_{\rm mix}=\tfrac12 A+G(s,c)-G(b,c).
$$

The same identity holds for finite means taken over the same targets. Compute the gaps **before averaging**. If reporting the change from the original neural advantage, the interaction is $A_{\rm mix}-A=G(s,c)-G(b,c)-A/2$.

## The exact halfway point

For $s\ne b$, compare the count probability with $\sqrt{sb}$. Below it, the mixture retains more than half of the original absolute margin. Above it, the mixture retains less than half. At equality it retains exactly half.

To see the cutoff, compare the gaps by exponentiating twice their values. After clearing positive denominators, the difference has the sign of

$$
b(s+c)^2-s(b+c)^2=(s-b)(sb-c^2).
$$

For example, $s=0.40$ and $b=0.10$ give a neural advantage of $\log 4\approx1.3863$ nats and a halfway point at $c=0.20$.

| Count probability | Mixed advantage in nats | Margin retained |
|---:|---:|---|
| 0.05 | 1.0986 | More than half |
| 0.20 | 0.6931 | Exactly half |
| 0.80 | 0.2877 | Less than half |

These are illustrative probabilities. The cutoff applies per target. It cannot be applied to average probabilities to determine the aggregate winner. The [related mixture proof](../../count-mixture/proof/README.md) gives an explicit reversal. The identities imply no top-one, rank, transfer or training guarantee.

## Verification

[JointMix.lean](JointMix.lean) checks the decomposition, paired identity, gap properties, absolute-margin cutoff and finite averages. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The [axiom audit](audit.log) covers all 12 theorems with warnings treated as errors.
