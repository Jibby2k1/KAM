# E526 · Positive rank-one gradient updates

E526 checks a local invariant of two exact-real objectives on finite rank-one factors. The observed labels are assumed sign-consistent. Choose query and key signs \(s_i,t_j\in\{-1,+1\}\) for the available graph, and write the original factors as \(s_i u_i,t_j v_j\). Gauging replaces sign labels with positive targets. The ridge penalty stays the same. In the statements below each \(u_i,v_j\) starts strictly positive. Weights \(w_{ij}\) are nonnegative, with zero denoting an unobserved edge.

## Squared loss and the E524 scaling

For one half the weighted squared residual plus the usual factor ridge penalty, let the gauged targets \(y_{ij}\) be nonnegative. Define

\[
C_i=\lambda+\sum_j w_{ij}v_j^2,\qquad
D_i=\sum_j w_{ij}y_{ij}v_j .
\]

Lean checks the full finite objective's coordinate derivative \(C_i u_i-D_i\) and the transposed derivative for \(v_j\). A simultaneous plain gradient step uses the original \(u,v\) on both right sides:

\[
u_i^+=(1-\eta C_i)u_i+\eta D_i .
\]

The analogous formula holds for \(v_j^+\) with the column curvature. Both tapes stay strictly positive if \(\eta\ge0\) and \(\eta C<1\) for every row and column. The proof also covers a variable step schedule that satisfies this condition at every pre-step state. Given any nonnegative common upper bound \(B\) on those curvatures, \(\eta=1/(1+B)\) suffices for that step. If the bound is missed the signs can change. With one edge, target one, factors \(1,2\), no ridge and step one, the next factors are \(-1,1\).

The E524 degree-two graph uses weights \(1/32\) on observed edges and \(\lambda=2^{-7}/16=1/2048\). If every magnitude is at most \(A\), both axes have curvature at most \(1/2048+A^2/16\). The exact replay uses \(A=2\) and \(\eta=.04\), giving \(\eta C\le513/51200\). This is a conditional calculation for plain gradient. E524's historical random-initialized Adam follows a different update.

## Logistic loss

Lean checks the scalar derivative of \(\log(1+\exp(-z))\), the exact finite-objective partial derivatives, and their simultaneous plain-gradient update

\[
u_i^+=(1-\eta\lambda)u_i+\eta\sum_j
       \frac{w_{ij}v_j}{1+\exp(u_i v_j)} .
\]

Again there is a symmetric right-factor formula. Both tapes stay strictly positive when \(\eta\ge0\) and \(\eta\lambda<1\). The nonnegative drive needs no state-dependent bound for this sign conclusion. At equality the zero-weight example sends both tapes to zero. Both objectives have a stationary all-zero pair.

## What is identified

The new sign-only path theorem reuses the existing bipartite connectivity infrastructure. With nonzero factors, a strict fit of sign-consistent observations forces the held sign for endpoints in the same connected component, even when observed product magnitudes differ. The bundled predecessor supplies the exact-score recovery and disconnected gauge arguments. E526 also checks entrywise logistic/squared chart symmetry and the signed squared update equivariance.

The positive chart supplies the factor signs at initialization. The proof says the registered updates preserve that chart. It supplies no claim that random factors discover a chart, that a disconnected panel learns its missing orientation, or that the stated step size gives loss descent or convergence. No claim extends to Adam, finite precision, or a model with rank above one.

## Replay

Lean 4.23.0 and built Mathlib 4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6. Python 3.10 or newer for the generated checks. The archival BipartiteScoreGauge dependency keeps its original bytes and is excluded from the new theorem count. The independent tests cover 1,024 exact rational squared objectives, 128 high-precision logistic coordinate-update rosters, 256 scalar logistic derivatives, and all 256 sign maps in a small connected/disconnected comparison.

~~~sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
~~~
