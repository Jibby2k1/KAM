# Why the spectral start can recover the correct comparison signs

Let \(H\) have entry 1 at each observed comparison in the eight-by-eight four-offset graph and 0 elsewhere. Flip exactly one observed entry to \(-1\). A simultaneous circular permutation on the query and key axes moves the corrupted row to 0 while keeping its offset. There are four resulting cases.

Lean verifies that **every entry of both \((HH^{\mathsf T})^3\) and \((H^{\mathsf T}H)^3\) is positive** in all four cases. An independent integer fixture checks both matrices for all 32 distinct one-error locations. The smallest cube entry is 88. For offsets 0 and 3 there are negative entries at the first and second powers, so checking only the unpowered Gram's off-diagonal signs would leave those cases unresolved.

## From positive matrix entries to signs

If every entry of a symmetric real matrix \(A\) is positive, replacing \(x\) by \(|x|\) preserves its squared norm and weakly raises \(x^{\mathsf T}Ax\). For a mixed-sign vector, the terms between opposite signs make this increase strict. A maximizing eigenvector therefore has one weak sign throughout. If its eigenvalue is positive, each row's dot product with a nonnegative nonzero eigenvector is positive, so every coordinate is strictly positive. Flipping the vector gives the strictly negative orientation. If the leading eigenspace had two independent vectors, a nonzero combination could have a zero coordinate, contradicting the same argument. The Lean statements check the quadratic inequalities, sign conclusion and orientation of the right singular vector by an unaffected column.

The two Grams are positive semidefinite and cubing preserves their largest eigenspaces. Their leading vectors are therefore both strictly signed. Orient the left vector positively. Any unaffected column of the original corrupted bank has a nonnegative dot product with it and at least one strictly positive summand, which fixes the positive orientation of the right vector. For signed teacher factors, the observed bank is \(D_u H D_v\) with diagonal sign matrices \(D_u,D_v\). Its two Grams are orthogonal sign conjugates. Undoing the gauges recovers both teacher factor signs up to one common sign. The asymptotic power iteration needs a nonzero original projection on the leading space.

## Exact finite replay of the recorded starts

Replay the 48 recorded noisy four-offset starts from E567 in their two teacher worlds. Express their initial binary64 coordinates exactly as dyadics and apply the corresponding signed Gram 64 times with integer arithmetic. Positive normalization at each update has no effect on signs. Apply the transpose once to recover the corresponding key direction. The replay finds the correct signs on all 16 factors in every world at step 64 up to a simultaneous global flip. Every tape enters the correct sign pattern permanently across the checked ages by step 12. This is an exact diagnostic of the original generated starts. The proof supplies the geometry for this graph and this corruption model. It leaves finite-time behavior on unseen initializers and other graphs to separate analysis.

## Replay

Use Lean 4.23.0, built Mathlib at `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 with the E567 NumPy environment. The replay checks nine new theorem statements and uses only standard axioms. Point the final argument at the exact E567 source tree and its original local aggregate.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3 /absolute/noisy_rank_one_learning
```
