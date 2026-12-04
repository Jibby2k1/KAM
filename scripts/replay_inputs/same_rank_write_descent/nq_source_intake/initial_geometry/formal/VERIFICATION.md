# Bound alignment with the leading gradient direction

Let \(H=\sum_i \sigma_i u_i v_i^\top\) be the initial paired cross-moment projected outside the parent value-output span. Its normalized squared singular values are \(w_i=\sigma_i^2/\sum_j\sigma_j^2\). If \(P\) is an orthogonal projector onto a candidate write space, orthonormality of the \(v_i\) gives

\[
E=\frac{\|PH\|_F^2}{\|H\|_F^2}
  = \sum_i w_i\,\|P u_i\|^2.
\]

Each projected unit vector retains at most its original squared norm. Thus \(E\le w_1\|P u_1\|^2+1-w_1\). When \(w_1>0\),

\[
\|P u_1\|^2 \ge 1-\frac{1-E}{w_1}.
\]

The checked theorems verify the finite weighted upper bound on the tail and the resulting lower bound on the leading direction, given the displayed energy expansion. In the recorded Natural Questions design basis, the top mode has 90.19%–92.48% of paired-complement energy. The within-bin shuffled basis therefore preserves at least **97.2%** of the leading mode’s squared norm across all six cells, even though its mean principal angle from the paired span is about 47°. The bound applies to a direction of the initial paired basis-role gradient. Training behavior and out-of-sample alignment are separate measurements. [Aggregate and figure](../RESULT.md)

Lean 4.23.0 with Mathlib v4.23.0 checks three statements with warnings treated as errors. The recorded axioms are propositional extensionality, classical choice and quotient soundness.

    sh check.sh /path/to/mathlib /path/to/lean
