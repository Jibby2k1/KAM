# The least disruptive way to change a prediction

Imagine trying to make a language model assign more probability to a token it has not yet seen in the current passage. Two edits can change the odds at the same initial rate. One might also scramble which individual tokens the model prefers. Can we find a direction that causes less of that side effect?

**Yes, for the local cost measured on fitting prefixes.** The proof gives its unique optimum with a small penalty on the length of the edit. There is a stronger result. Compared with the shortest edit at equal mean response, the optimizer also reduces the original cost before the penalty is added, strictly if the directions differ.

![A line of equal response touches an ellipse. Exchanging the coordinate costs reverses the ranking of two fixed directions.](example.png)

## A worked example

Take two coordinates with the same response to the edit. Every point on the dashed line satisfies $x_1+x_2=1$. The shortest step from the origin is $G=(0.5,0.5)$. Suppose that changing the second coordinate costs nine times as much as changing the first. Within-group energy is $C(x,x)=x_1^2+9x_2^2$. Set the length penalty to 0.001 times the average cost, giving $λ=0.005$.

Write $s=x_1$. The regularized energy along the line is $1.005s^2+9.005(1-s)^2$. Setting its derivative to zero gives $s=9.005/10.010$. The green arrow $Q$ spends most of its movement on the first coordinate. Its tip touches the first regularized cost contour that reaches the line.

| Direction | Coordinates | Fitting energy | Fitting energy with penalty | Energy after swapping costs |
|---|---|---:|---:|---:|
| Shortest G | (0.5000, 0.5000) | 2.5000 | 2.5025 | 2.5000 |
| Constrained Q | (0.8996, 0.1004) | 0.9000 | 0.9041 | 7.2936 |

This is a synthetic example. Switching the two costs to $9x_1^2+x_2^2$ reverses the comparison while keeping the response exactly the same. The [example code](example.py) checks the two energy identities using exact rational arithmetic. The [numerical values](example.csv) are rounded for display.

## From token predictions to a quadratic cost

Use the existing calibration multiplier on the vocabulary weights $W_i$ and bias. At a fixed prefix, the distribution is $p$, the set $E$ contains new token IDs and $F$ contains those visible through the current input. Assume both have positive probability. Let $r=p(E)$ and write $u,v$ for the means of the row vectors $W_i$ conditional on $E,F$. An edit $t x$ to the last hidden state after normalization adds $t W_i^T x$ to each logit. The [earlier log-odds derivation](../group-odds/fisher.md) gives initial slope $(u-v)^T x$ and within-group Fisher energy equal to the weighted sum of the two conditional variances of $W_i^T x$.

Average over fitting prefixes. The mean slope becomes $m^T x$ for $m=\operatorname{mean}(u-v)$. With $W$ storing the vocabulary rows, the matrix of the average within-group cost is

$$
C=\operatorname{mean}\left[W^T\operatorname{diag}(p)W-r uu^T-(1-r)vv^T\right].
$$

Equivalently, each prefix contributes a sum of outer products of rows centered at their own group mean, weighted by $p_i$. Thus $C(x,x)$ is a sum of weighted squares. The theorems `covarianceNonneg` and `covarianceSymm` verify these properties given that representation. The identification of the fitting code with this expression is a mathematical derivation and a numerical fixture. Lean does not execute the tensor program.

## Exact solve and the energy gap

[ConstrainedOdds.lean](ConstrainedOdds.lean) uses real linear functionals and symmetric bilinear forms. Its $m$ denotes the map $x\mapsto m^T x$, and $R$ denotes the reference inner product. In the solver, $R$ is Euclidean, $A=C+λR$ and $λ=0.001\operatorname{tr}(C)/192$. Positive trace is required for this choice to give positive regularization.

Assume $m$ is nonzero, $C$ is symmetric positive semidefinite, $R$ symmetric positive definite, $λ>0$ and an exact solve $A(w,\cdot)=m$ has been supplied. Then $A$ is positive definite, $w$ is nonzero and $m(w)=A(w,w)>0$. Normalizing gives

$$
Q=\frac{w}{m(w)},\qquad m(Q)=1,\qquad A(Q,Q)=\frac{1}{m(w)}.
$$

Take any other feasible $x$ and set $d=x-Q$. Since $m(d)=0$, the cross term $A(Q,d)=m(d)/m(w)$ vanishes. Expanding the square proves the exact excess identity

$$
A(x,x)-A(Q,Q)=A(d,d)\ge λR(d,d).
$$

Equality of the two objective values forces $d=0$. This establishes uniqueness and bounds the distance of a feasible approximate candidate from the optimizer. The more general `residualIdentity` retains $2A(Q,d)$ when stationarity or feasibility is missing. The theorem assumes an exact solve and does not certify the error of a floating-point solver.

## Why the penalty still permits a stronger conclusion

Suppose also that $R(g,\cdot)=m$ and let $G=g/m(g)$. The same argument in the reference metric shows that $G$ is the shortest feasible step. In the Euclidean implementation $G=m/(m^T m)$. Put $d=G-Q$. The two excess identities give

$$
A(G,G)-A(Q,Q)=C(d,d)+λR(d,d),\qquad R(Q,Q)-R(G,G)=R(d,d).
$$

Subtract the length penalty from the first comparison and use the second. This yields the exact unpenalized improvement

$$
\boxed{C(G,G)-C(Q,Q)=C(d,d)+2λR(d,d).}
$$

The factor two includes both the penalty in the excess and the greater length of $Q$. This comparison uses the special shortest-step baseline $G$. It need not hold against an arbitrary direction such as the trained probe $Z$.

## What would have to transfer?

For held energy $T$, the theorem `fixedVectorTransfer` gives a sufficient condition. Suppose $C(G,G)-T(G,G)\le ε_1$ and $T(Q,Q)-C(Q,Q)\le ε_2$. A fitting advantage greater than $ε_1+ε_2$ guarantees $T(Q,Q)<T(G,G)$. These error bounds are assumptions. The calculation provides no estimates or sample complexity for them. The mean response can also change on new prefixes.

The empirical protocol checks the fixed vectors separately from its finite edits. Those edits rescale each direction at every prefix to match total Fisher length and orient the step toward a calibrated odds offset. This changes the constraint. The theorem alone cannot predict the ordering of those edits, finite KL, label loss, attention rules or new-source performance. A direct group offset can preserve both conditional distributions exactly, whereas a hidden-state direction must pass through the fixed vocabulary matrix.

## Verification

Run `sh proof.sh` from this directory with Lean 4.23.0 and matching Mathlib available. The script treats warnings as errors and compares each theorem's axiom report against the three standard axioms `propext`, `Classical.choice` and `Quot.sound`. All 17 checks passed. [Verification log](verify.log) · [Axiom audit](audit.log) · [Lean source](ConstrainedOdds.lean)
