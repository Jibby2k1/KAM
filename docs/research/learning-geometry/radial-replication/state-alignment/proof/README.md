# What a perfect alignment can tell us

Consider two models reading the same prefixes. Stack their first-layer states as rows of $X$ and $Y$. In [the experiment](../PLAN.md), $X$ comes from CC training and $Y$ from CS training. The fit uses no centering or labels. It asks whether a single length-preserving map can make those two sets of states coincide. Reflections are allowed.

## The certificate

Write $X^\top Y=U\Sigma V^\top$ and use $u_k,v_k$ for the corresponding singular vectors, written as rows when multiplying by a map. The fitted transformation is $Q=UV^\top$, so $u_k Q=v_k$. The inverse direction uses $Q^\top$.

For any orthogonal map $T$, let $E(T)=\|XT-Y\|_F^2$. Expanding the squares gives

$$
E(T)=\|X\|_F^2+\|Y\|_F^2-2\underbrace{\sum_k\sigma_k\langle u_kT,v_k\rangle}_{\operatorname{tr}(T^\top X^\top Y)}.
$$

The inner products cannot exceed one because each vector has unit length. The map $Q$ attains one in every direction. Consequently it maximizes the trace and minimizes squared error, including against the unmodified donor $T=I$. The exact price of using a different map is

$$
E(T)-E(Q)=\sum_k\sigma_k\|u_k T-v_k\|^2
\;\ge\;\sigma_{\min}\|T-Q\|_F^2.
$$

If the trace is within $\varepsilon$ of its maximum and $\sigma_{\min}>0$, then $\|T-Q\|_F^2\le 2\varepsilon/\sigma_{\min}$. A weakly constrained direction can therefore leave considerable uncertainty in the map. These inequalities use **sums** of squared errors and exact orthogonal matrices. Divide the error by the number of scalar entries to obtain mean squared error. The numerical rank safeguard checks a separate floating-point condition.

## A perfect match can still hurt

Take one coordinate. The donor state is $-1$ and the recipient's own state is $+1$. The reflection $Q=-1$ matches the recipient exactly. Now give the correct token logit 2 and its competitor the received coordinate $x$. The correct token's loss is $\log(e^2+e^x)-2$.

| Input to the same decoder | State | Squared error | Correct-token loss |
|---|---:|---:|---:|
| Unchanged donor | −1 | 4 | 0.0486 nats |
| Reflected donor | +1 | 0 | 0.3133 nats |

The correct token still wins, but the decoder gives its competitor more probability. A perfect match recovers the recipient's prediction here. The raw donor had been more useful for this target.

## Scope and verification

[Alignment.lean](Alignment.lean) proves the result from a supplied exact singular factorization with orthonormal bases and nonnegative singular values. It also checks the counterexample's two errors and strict loss ordering. The decimal values above are illustrative. The proof does not verify the numerical SVD implementation, generalization beyond the fit rows, or the effects of the intervention on the actual network. Evaluating the paired and shuffled fits on held-out states and actual token predictions addresses separate empirical questions.

Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib available on the Lean path. The [axiom audit](audit.log) lists 16 theorems checked with warnings treated as errors.
