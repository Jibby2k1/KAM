# Convergence of a fixed expert read

Let \(w\) hold expert values for one scalar read, with a fixed coefficient vector \(a\) and target \(y\). Plain gradient descent minimizes \(\tfrac12(\langle a,w\rangle-y)^2\) at a constant step \(\eta\). The verified gradient is \(r(w)a\), where \(r(w)=\langle a,w\rangle-y\). Set \(A=\|a\|^2\) and \(q=1-\eta A\). The residual obeys \(r_{t+1}=qr_t\), contracts strictly when nonzero for \(0<\eta A<2\), and converges to zero. For \(A>0\) the path is explicit.

\[
\alpha_t=\frac{1-q^t}{A},\qquad
r_t=q^t r_0,\qquad
w_t=w_0-\alpha_t r_0 a.
\]

In the nonoscillating range \(0\le\eta A\le1\), \(\alpha_t\) is nondecreasing. The total distance traveled through step \(N\) is exactly \(\alpha_N |r_0|\|a\|\). The result applies to one repeated target with fixed support weights in exact real arithmetic. [Lean source](FixedReadLeastSquares.lean)

## A certificate for the selected set

Suppose each candidate has an affine score \(s_i(w)=b_i+\langle p_i,w\rangle\). On the fixed-read path, an included candidate \(i\) stays ahead of an excluded candidate \(j\) throughout steps \(0\) to \(N\) whenever their score gap is positive at both endpoints and \(0\le\eta A\le1\). The endpoint gap is computed directly from the start state.

\[
g_{ij}(N)=g_{ij}(0)+\alpha_N r_0\langle p_j-p_i,a\rangle.
\]

The linear dependence on \(\alpha_t\in[0,\alpha_N]\) proves the whole interval certificate. The routed version assumes a sound exact top-set selector and that its selected branch actually applies this fixed gradient step. Under these assumptions the realized routed trajectory equals the certified path and keeps the selected set through \(N\). An explicit case with \(q=-1/2\) has positive endpoint gaps at steps zero and two but a negative gap at step one, while the residual still contracts.

Moving query/key scores, normalized score drift, changing weights within an unchanged support, AdamW, and changing examples require separate arguments. The certificate complements the existing generic perturbation and frozen-head convergence results. [Exact top-set perturbation analysis](../../../docs/research/HardRouterStability.lean), [routed trajectory comparison](../../../docs/research/RoutedTrainingStability.lean), [frozen logistic head analysis](../../../docs/research/FrozenHeadConvergence.lean)

## Verify

Eleven public theorems compiled with Lean 4.23.0 under warnings as errors. The audit contains only `propext`, `Classical.choice` and `Quot.sound`. [Axiom audit](lean-audit.txt)

```sh
proof=scripts/replay_inputs/fixed_read_least_squares/verify_lean.py
python3.11 -B "$proof"
python3.11 -B "$proof" --mathlib "$mathlib" --lake "$lake" --lean "$lean"
```

The first command checks the archived source fingerprint and theorem list. The second recompiles using the specified Lean executables and pinned Mathlib checkout, then checks the rebuilt audit against the archive.
