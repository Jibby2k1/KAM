# A shortcut can erase a training error signal

A reader can drive a residual moment to zero while assigning **zero weight to the feature that determines the label probability**. If only the shortcut weight changes, every improvement in that moment from a zero shortcut weight makes predictions worse when the correlation reverses.

## A worked case

Let $U=AB$ be the product of two fair independent signs. A third sign $C$ usually agrees with $U$ during training and usually disagrees at test. The label has probability $0.5+0.2U$. The shortcut reader predicts $0.5+0.25C$. Training has correlation $0.8$ and test has correlation $-0.8$.

| Reader | Squared direct moment, train | Projected moment, train | Brier, train | Brier, test |
|---|---:|---:|---:|---:|
| Constant half | 0.0400 | 0.072 | 0.2500 | 0.2500 |
| Shortcut alone | 0 | 0.072 | 0.2325 | 0.3925 |
| True probability | 0 | 0 | 0.2100 | 0.2100 |

The direct moment sees no remaining error along $U$ for either of the last two readers. The projected moment distinguishes them. These are exact population values, with binary Brier loss $(Y-p)^2$.

## Why this distribution?

Use $P(A=a,B=b)=1/4$, $P(C=t\mid A=a,B=b)=(1+\rho abt)/2$ and $P(Y=1\mid A,B,C)=1/2+\delta AB$. Here $a,b,t$ are signs, $|\rho|\le1$ and $|\delta|\le1/2$. The four pairs $(U,C)=(s,t)$ have mass $(1+\rho st)/4$. Fairness of both signs and the correlation fix these masses. The binary conditional mean fixes the label law on occupied cells. Reversal changes only the shortcut distribution.

For $p=1/2+uU+cC$, the restriction $|u|+|c|\le1/2$ makes every prediction valid. Write $e=\delta-u$. The error in the conditional mean is $eU-cC$. The centered label noise has zero conditional expectation and variance $1/4-\delta^2$.

## Geometry of the error

Since $U^2=C^2=1$ and $\mathbb E[UC]=\rho$, the direct moment and Brier risk are

$$
D_\rho=\mathbb E[(Y-p)U]=e-\rho c,\qquad
R_\rho=\tfrac14-\delta^2+e^2+c^2-2\rho ec.
$$

The direct score measures one projection. The remaining excess risk is visible in the decomposition

$$R_\rho-(\tfrac14-\delta^2)=D_\rho^2+(1-\rho^2)c^2.$$

Holding $u$ fixed and starting at $c=0$, let $G=D_\rho(0)^2-D_\rho(c)^2$. Subtraction gives the exact cost under reversal

$$R_{-\rho}(c)-R_{-\rho}(0)=G+(1+\rho^2)c^2.$$

For a test correlation $-k\rho$ with $k\ge0$ and $|k\rho|\le1$, the cost is $kG+(1+k\rho^2)c^2$. It is at least $c^2$ whenever $G>0$. This includes a test environment with no shortcut correlation.

The Brier-optimal shortcut weight at fixed $u$ is $t=\rho e$ when feasible. Completing the square gives $R_\rho(c)-R_\rho(t)=(c-t)^2$. Moving from zero to $t$ saves $t^2$ in training and costs $3t^2$ under equal reversal. The worked example instead chooses the weight that exactly zeros the direct moment.

## What projection recovers

Project $U$ away from $C$. Then $U-\rho C$ is orthogonal to $C$, with squared norm $1-\rho^2$. Its residual moment is

$$M_\rho=\mathbb E[(Y-p)(U-\rho C)]=e(1-\rho^2).$$

For $|\rho|<1$, dividing by $1-\rho^2$ recovers $e$. The raw moment shrinks near perfect correlation. At $|\rho|=1$ it vanishes for every reader, and training risk depends on $u+\rho c$ alone.

Three limitations matter.

- A zero projected moment permits any feasible $c$ when $u=\delta$. Excess risk then equals $c^2$.
- Using a coefficient $a$ under actual correlation $\rho$ gives $e(1-\rho a)+(a-\rho)c$. A frozen training projection generally loses orthogonality after a shift.
- These formulas concern affine **probabilities**, a fixed population law and a change of $c$ alone. They establish no parameter update rule, neural logit identity or finite-source estimator guarantee.

One check uses both environments. Averaging the two Brier risks leaves excess $e^2+c^2$, minimized uniquely at $u=\delta,c=0$. For $\rho\ne0$, direct moments equal to zero in both environments also identify that reader.

## Formal verification

[Law](Law.lean) enumerates all 16 atoms and checks the priors and conditional means. [Reader](Reader.lean) calculates risk and moments. [Geometry](Geometry.lean) checks identification and degeneracy. [Reversal](Reversal.lean) proves the transfer cost and feasible shortcut improvement. [Projection](Projection.lean) checks coefficient mismatch, identification across environments and the worked example.

Run `bash proof.sh` with Lean 4.23.0 and its matching Mathlib on the local search path. The [audit](audit.log) records every theorem and its axiom dependencies. Polynomial identities hold over the reals. Their statistical interpretations use the probability bounds above.
