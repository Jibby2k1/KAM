# Three votes, two ways to spend probability

A scalar logit boost can match the **total probability** that interpolation gives a set of three distinct votes. The boost preserves the model's odds among those tokens. Interpolation moves their conditional probabilities toward equal shares. The difference matters most for tokens the model originally considered unlikely.

## A worked example

Give A, B and C one vote each. Use interpolation weight $\alpha=0.15$. Choose the scalar boost to match the new total probability on A, B and C.

| Token | Original | Matched boost | Interpolation | Fraction of baseline gradient retained during mixed training |
|---|---:|---:|---:|---:|
| A | 0.2400 | 0.3240 | 0.2540 | 80.3% |
| B | 0.0500 | 0.0675 | 0.0925 | 45.9% |
| C | 0.0100 | 0.0135 | 0.0585 | 14.5% |
| D, unvoted | 0.7000 | 0.5950 | 0.5950 | 100% |

Both edits raise total voted probability from 0.30 to 0.405. For this example $b=1.38787$ and each voted logit rises by about $0.46262$. If C is observed, interpolation saves **1.466 nats** over the matched boost. If A is observed, it costs 0.243 nats. The final column applies when that row is the observed label, with fixed votes and mixing weight. [Recompute the example](example.py) or inspect the [numerical check](example.log).

## The exact equivalence test

Take a finite vocabulary with strictly positive probabilities $p_i$ and a vote distribution $v_i$. For $0\le\alpha<1$ write

$$r_i=(1-\alpha)p_i+\alpha v_i,\qquad
T_d(i)=\frac{p_i e^{d_i}}{Z},\quad Z=\sum_j p_j e^{d_j}.$$

Using $d_i=\log(r_i/p_i)$ gives $Z=1$ and $T_d=r$. Any matching edit differs from these offsets by a common additive constant. For the restricted edit $d_i=bv_i$, a single unvoted token forces $Z=1/(1-\alpha)$. Exact agreement then holds if and only if every token satisfies

$$b v_i=\log\left(1+\frac{\alpha v_i}{(1-\alpha)p_i}\right).$$

This test covers unequal vote weights, including repeated tokens after combining votes. With an unvoted token, $\alpha=1$ cannot be realized by finite logits because interpolation assigns that token zero mass.

## Matching the total on three distinct votes

Let $S$ be the voted set, $v_i=1/3$ on $S$ and zero elsewhere. Put $P=\sum_{i\in S}p_i$ and $Q=(1-\alpha)P+\alpha$. For the coefficient multiplying $v_i$, choose

$$b=3\log\left(1+\frac{\alpha}{(1-\alpha)P}\right).$$

Each voted logit receives $b/3$. This coefficient depends on the current context through $P$. If an unvoted token exists, this is the unique coefficient matching $Q$. Outside $S$, the two predictions agree. Inside $S$,

$$T_{bv}(i)=Q\,p_i/P,\qquad
r_i-T_{bv}(i)=\alpha\left(\frac13-\frac{p_i}{P}\right).$$

For $0<\alpha<1$ they therefore coincide on all tokens exactly when the three initial probabilities all equal $P/3$. The proof also covers any nonempty set of equally weighted votes.

## Which part improves log loss?

Given a true distribution $q$, let $H=\sum_{i\in S}q_i$. The log-loss saving from the matched boost is

$$G_{\rm set}=H\log(Q/P)+(1-H)\log(1-\alpha).$$

Interpolation adds a within-set term

$$G_{\rm mix}=G_{\rm set}+
\sum_{i\in S}q_i\log\left(\frac{r_i/Q}{p_i/P}\right).$$

The last term isolates redistribution among votes. For an observed label use a point mass for $q$. The decomposition compares against the per-context matched boost. A single shared $b$ over varying contexts need not match their support masses.

For general votes the gain has slope $\sum_i q_i(v_i-p_i)/r_i$ and second derivative $-\sum_i q_i((v_i-p_i)/r_i)^2$. Lean proves strict concavity when $v$ and $p$ differ at any token with positive target mass. Some positive interpolation weight improves the expected gain over the original model exactly when $\sum_i q_i v_i/p_i>1$. For three equal votes the condition is $\sum_{i\in S}q_i/p_i>3$. This is an existence test on a specified law. It does not select a transferable weight.

## Training with fixed votes

For the observed token $y$, let $z=\log p_y$ be its **normalized log probability**. Freeze $v_y$ and $\alpha$. Then

$$\ell(z)=-\log[(1-\alpha)e^z+\alpha v_y],\qquad
\ell'(z)=-R,\qquad R=\frac{(1-\alpha)e^z}{(1-\alpha)e^z+\alpha v_y}.$$

- On a miss, $R=1$. The extra loss is $-\log(1-\alpha)$ and the gradient is unchanged.
- On a hit with $0<\alpha<1$, $0<R<1$ and $R'(z)=R(1-R)>0$. The update is most attenuated where the baseline probability is low. Less than half the gradient remains exactly when $\alpha v_y>(1-\alpha)p_y$.

Along any differentiable scalar parameter path, the mixed loss derivative is the baseline negative-log-likelihood derivative multiplied by $R$. If vote selection or the weight changes with the model, extra terms or discontinuities may enter. These are per-example statements. They establish no training improvement or effect on generalization.

## Replay

Run `bash proof.sh` with Lean 4.23.0 and matching Mathlib on the local search path. The [audit](audit.log) covers 65 theorems with warnings treated as errors. [Density](Density.lean) and [Anchor](Anchor.lean) check the normalization. [Support](Support.lean), [Equality](Equality.lean) and [Three](Three.lean) cover the vote geometry. [Decomposition](Decomposition.lean), [Slope](Slope.lean) and [Concavity](Concavity.lean) cover loss changes and optimization. [Training](Training.lean) checks the responsibility and chain rule.
