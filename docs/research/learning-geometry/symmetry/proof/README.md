# Why two learning signals agree on the training bank

**The bank puts each row on both sides of the same decision.** When every assignment receives the same weight as its reverse, the average query and reference scores agree for every parameter setting. Switching between them or averaging the two gives the same learning signal. Agreement on this design provides no independent evidence that the reference signal predicts what a new query needs.

## One exchange explains the identity

Take distinct rows $q,r,a,b$ from a matched cell. A score matrix $s$ gives the log odds of matching $q$ to $a$ and $r$ to $b$ instead of the other way around.

$$
h=s_{qa}+s_{rb}-s_{qb}-s_{ra},\qquad p=\frac{e^h}{1+e^h}.
$$

Let $u_i$ be the one-hot label minus the original forecast, and let $g_{ij}=u_i^\top u_j$. Define two contributions.

$$
Q=(p-\tfrac12)(g_{qa}-g_{qb}),\qquad
R=(p-\tfrac12)(g_{rb}-g_{ra}).
$$

Exchanging $q$ and $r$ leaves $a,b$ in place. The log odds change sign and $p$ becomes $1-p$. Thus $Q(r,q,a,b)=R(q,r,a,b)$. This holds for any shared score matrix. The score can come from a learned projection or a nonlinear map.

A cell of $n\ge4$ rows gives each query $(n-1)\binom{n-2}{2}$ arrangements. Average these within each query, then average across all queries. Cells may have different sizes. Each reversed assignment has the same weight as the original. With $\tau(q,r,a,b)=(r,q,a,b)$, the exact identity for any weights is

$$
\sum_x w_x(Q_x-R_x)=\sum_x(w_x-w_{\tau x})Q_x.
$$

Consequently $\bar Q(\theta)=\bar R(\theta)$ throughout parameter space under symmetric weights. Their derivatives coincide wherever defined. A single global mixing coefficient also cancels, even if it depends on $\theta$. Removing reversed queries or changing weights can break the guarantee. Accidental equality remains possible.

## What the score measures

The averaged logit edit for query $q$ is $d_q=\operatorname{mean}_{r,a,b}(p-\tfrac12)(u_a-u_b)$. The mean of $u_q^\top d_q$ over queries is exactly $\bar Q$. The actual log probability after editing includes the softmax normalization, so its finite change requires a separate calculation.

For the four-point conditional matrix entropy in nats, let $E_{ij}=\exp(-t\lVert u_i-u_j\rVert^2)$ at precision $t$. The normalized ratio and entropy saving over uniform matching are

$$
S(p)=\tfrac45+\tfrac1{10}\{p(E_{qa}+E_{rb})+(1-p)(E_{qb}+E_{ra})\},
\qquad G=\log S(p)-\log S(1/2).
$$

At zero precision both ratios equal one. Differentiating each exponential contributes a negative squared distance. After subtraction the individual squared norms cancel and the cross terms supply a factor of two. Thus

$$
G'(0)=\tfrac15(Q+R),\qquad
\bar G'(0)=\tfrac25\bar Q\quad\text{under complete training enumeration}.
$$

The first derivative uses precision as its variable. The earlier gradient identity uses model parameters. Neither establishes equality of finite-width entropy with alignment or log probability.

## An external query can lose while entropy stays fixed

Use one external query and three bank rows. All original forecasts give equal probability to both classes.

| Row | Observed class | Scalar feature |
|---|---:|---:|
| Query | 0 | $\theta$ |
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 1 | $\theta$ |

Use products of the features as scores. Each bank row takes a turn as reference with the two remaining rows as candidates. Write $c=\tfrac23(\operatorname{sigmoid}(\theta^2)-\tfrac12)$. Then $\bar Q=-c$ and $\bar R=c$. At $\theta=1$ the scores and their derivatives have opposite signs.

When row 1 or 2 is the reference, its residual equals the query residual. When row 3 is the reference, the candidate residuals coincide. In each case the two assignment sums of exponentials tie. The entropy saving is exactly zero at every width. The averaged logit edit is $(-c,c)$, so at $\theta=1$ the correct class probability falls below one half. This example proves the discrepancy is possible. Its frequency on real data is an empirical question.

## Verification

[Roles](Roles.lean) proves the counting and exchange steps. [Training](Training.lean) checks the imbalance, objective and derivative identities. [Enumeration](Enumeration.lean) connects the mean edit to query alignment. [Precision](Precision.lean) starts from the displayed ratio and proves its log-saving derivative. [Outside](Outside.lean) checks the external example including the actual log probability.

With Lean 4.23.0 and built Mathlib v4.23.0 and dependencies on LEAN_PATH, run **bash proof.sh** in this directory. Optionally set LEAN_BIN to the Lean executable. The [script](proof.sh) treats warnings as errors and checks all 44 theorem names against the [axiom audit](audit.log). Only propext, Classical.choice and Quot.sound occur. The proofs use exact real arithmetic. They do not certify an implementation, numerical gradients or out-of-sample performance.
