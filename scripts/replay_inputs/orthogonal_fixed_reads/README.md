# Orthogonal fixed expert reads

Let a fixed scalar read have coefficients \(a\), target \(y\), and residual \(r_a(w)=\langle a,w\rangle-y\) on values \(w\). One plain gradient step updates \(w\) by \(-\eta r_a(w)a\). The change in another fixed read's residual is exactly

\[
r_b(U_a w)-r_b(w)=-\eta r_a(w)\langle b,a\rangle.
\]

When \(\eta r_a(w)\ne 0\), the second residual is unchanged precisely when the read coefficients are orthogonal. Disjoint Euclidean coordinate supports suffice. For orthogonal read vectors, the full parameter updates commute with arbitrary fixed step sizes and targets. The existing general batch-order analysis gives a counterexample when orthogonality holds only for the first-step gradients. [Single-read definitions](../fixed_read_least_squares/FixedReadLeastSquares.lean) · [General batch-order analysis](../../../docs/research/BatchOrderDynamics.lean)

## Scheduled exposure

For any realized schedule of pairwise orthogonal fixed reads, read \(i\) has residual \(r_i(w_0)(1-\eta_i\|a_i\|^2)^{c_i(t)}\) after \(t\) updates, where \(c_i(t)\) counts exposures to that read. For a finite family, the full value vector is the starting value plus the sum of each read's independent single-read path displacement at its own count. Two schedules with the same exposure count for every read leave identical parameters.

A read's residual converges to zero if its exposure count grows without bound and \(0<\eta_i\|a_i\|^2<2\). When those conditions hold for every member of the finite family, the complete state converges to

\[
w_0-\sum_i \frac{r_i(w_0)}{\|a_i\|^2}a_i,
\]

which meets every fixed target. [Lean source](OrthogonalFixedReads.lean)

## Protecting an overlapping read

For a nonzero old read vector \(a\), set \(p=b-\langle a,b\rangle a / \|a\|^2\). Updating along \(-\eta r_b(w)p\) preserves the old residual exactly. The new residual is multiplied by \(1-\eta\|p\|^2\), with \(\|p\|^2=\|b\|^2-\langle a,b\rangle^2/\|a\|^2\). The proof covers exact real arithmetic, fixed scalar reads and targets, and plain updates with no optimizer state. Moving routing scores or weights, overlapping unprojected reads, and AdamW introduce separate dynamics.

## Verification

Lean 4.23.0 compiled both the pinned base and the extension with warnings as errors. The audit contains 18 public theorem rows and only standard axioms. No checkpoint, numerical experiment or parameter data is part of the proof. [Axiom audit](lean-audit.txt)

```sh
proof=scripts/replay_inputs/orthogonal_fixed_reads/verify_lean.py
python3 -B "$proof"
python3 -B "$proof" --mathlib "$mathlib" --lake "$lake" --lean "$lean"
```

The first command verifies the public source and archive fingerprints. The second builds both modules in a fresh directory and checks its axiom report byte-for-byte against the archive.
