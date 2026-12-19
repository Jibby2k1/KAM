# Can the router know which edit to make?

**A memory can offer the right change for every possible token while giving no clue which one comes next.** For the centered matching rule below, there is a sharp test for whether *any* choice made before the answer can improve expected log probability. At least one available direction must have a nonzero projection onto the conditional forecast error.

## Three memories and two possible answers

Suppose the original forecast assigns each answer probability one half. The three donor forecasts are also uniform. Their observed labels were 0, 1, 1. The two unlike donor pairs can move probability toward either answer. The like pair does nothing.

Let $q$ be the true probability of 0 given all visible information, including memory. With the scaling below, the best alignment after learning the label is always $1/3$. The best expected alignment from a single advance choice is $|2q-1|/3$.

| True chance of 0 | Hindsight alignment | Predictable alignment | Lost to cancellation |
|---:|---:|---:|---:|
| 50% | 1/3 | 0 | 1/3 |
| 75% | 1/3 | 1/6 | 1/6 |
| 100% | 1/3 | 1/3 | 0 |

At 50% even a router knowing the exact conditional probabilities has no useful move. The two answers call for opposite edits equally often. The [binary proof](Binary.lean) checks the formulas for every $q$ in the unit interval. These numbers measure alignment, a local directional score. The log probability of the edited forecast includes a cost.

## What the oracle is allowed to know

Fix one visible input and its memory. Let $Q$ be the conditional law of the next token $Y$, allowing zero probabilities, and $P$ the frozen, strictly positive forecast. An oracle knows $Q$ and chooses one edit before $Y$ is drawn. A fitted model may have only a rough estimate of $Q$.

For $m$ donors, each residual $R_a$ is the donor's one-hot label minus its original forecast. An unordered pair $e=(a,b)$ has direction $A_e=(R_a-R_b)/(m(m-1))$. With assignment probabilities $r_{ej}$ and nonnegative reference weights summing to one within each pair,

$$
g_e=\sum_j w_{ej}(2r_{ej}-1),\qquad x=\sum_e g_e A_e .
$$

Each $|g_e|\le 1$. Every vector in this box can be realized by setting $r_{ej}=(1+g_e)/2$. [Bound.lean](Bound.lean) proves this reduction. A router sharing parameters across inputs or pairs may realize fewer choices.

## Where hindsight loses its value

Write $f_e(y)=A_e(y)-P^\top A_e$. For one label, alignment is $x_y-P^\top x$. A router that knows the label can set every sign separately for that answer. A router that knows only the law must first average the signed scores.

$$
H=\sum_e \mathbb E_Q |f_e(Y)|,\qquad
B=\sum_e |\mathbb E_Q f_e(Y)|=\sum_e |(Q-P)^\top A_e|.
$$

[Oracle.lean](Oracle.lean) proves that $B$ is attained by choosing the sign of each projected residual. Zero is a valid choice at ties. The inequality $g_e z\le |z|$ proves optimality pair by pair.

Define $a_e=\mathbb E_Q\max(f_e(Y),0)$ and $b_e=\mathbb E_Q\max(-f_e(Y),0)$. The pair contributes $a_e+b_e$ to hindsight and $|a_e-b_e|$ to predictable alignment. [Cancellation.lean](Cancellation.lean) proves

$$
H-B=2\sum_e \min(a_e,b_e).
$$

Equality $H=B$ holds exactly when, for every pair, at least one of the two masses vanishes. Labels with zero conditional probability have no effect. Zero predictable alignment has a different criterion. Every direction must be orthogonal to $Q-P$, which can happen even if $Q\ne P$.

## From alignment to log probability

Let $P_x(i)=P(i)e^{x_i}/\sum_j P(j)e^{x_j}$. Measure gain in nats, positive for an improvement. For any fixed edit,

$$
\begin{aligned}
G(x)&=\mathbb E_Q[\log P_x(Y)-\log P(Y)]\\
&=(Q-P)^\top x-D_{\rm KL}(P\Vert P_x)\\
&=D_{\rm KL}(Q\Vert P)-D_{\rm KL}(Q\Vert P_x).
\end{aligned}
$$

The first equality after the definition follows by subtracting the shared log normalizer. The second follows by cancellation of the true distribution's log terms. For any allowed edit,

$$
G(x)\le\min\{B,D_{\rm KL}(Q\Vert P)\}.
$$

Thus the difference $H-G(x)$ is the sum of three nonnegative quantities. They are the cancellation $H-B$, the shortfall $B-(Q-P)^\top x$ in choosing the edit, and the cost $D_{\rm KL}(P\Vert P_x)$ of shifting the forecast. See [Gain.lean](Gain.lean) and [Information.lean](Information.lean).

**Some allowed edit improves expected log probability if and only if $B>0$.** The bound gives necessity. For sufficiency take the alignment-maximizing edit $x^*$ and scale it by $t$. The derivative of $G(tx^*)$ at zero is $B$. A positive derivative gives a strict improvement for all sufficiently small positive $t$, and the scaled coefficients stay inside the box. [Ray.lean](Ray.lean) proves this argument including feasibility of the assignment probabilities. The full step may overshoot.

When $Q=P$, every advance choice has gain $-D_{\rm KL}(P\Vert P_x)$. The neutral edit achieves zero, and only a constant shift across logits can tie it. Calibration here means correctness conditional on the *entire visible input and memory*. Calibration in confidence bins alone is insufficient.

## Scope and verification

The result is pointwise in the visible input. It does not identify the true conditional law from one outcome, guarantee learnability or justify averaging over inputs with different conditional laws. Hindsight alignment and hindsight log gain are distinct quantities. Estimating either from observed labels does not establish the value of a deployable router.

Use Lean 4.23.0 and built Mathlib v4.23.0 with dependencies on LEAN_PATH. Run **bash proof.sh** in this directory, optionally setting LEAN_BIN to the executable. The [script](proof.sh) checks 21 reused and 45 new theorems, treats warnings as errors and compares every name with the [axiom report](audit.log). Only propext, Classical.choice and Quot.sound occur.
