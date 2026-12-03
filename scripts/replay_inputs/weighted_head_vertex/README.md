# A finite vertex reduction for fixed weighted heads

In the [fixed shared bank](../scalar_joint_write_coverage/README.md), a head's lowest attainable limiting write at a given signed coordinate \(b_i\) has first coordinate \((1-b_i^2)/2\). Fix a positive weight vector \(w\) summing to one. The lowest aggregate first coordinate at signed mean \(B\) is

\[
 \min_{b\in[-1,1]^n:\sum_i w_i b_i=B} \sum_i w_i(1-b_i^2)/2.
\]

The feasible slice is compact and nonempty for \(|B|\le1\), so an optimizer exists. Every optimizer has at most one coordinate strictly inside \([-1,1]\). To see this, suppose coordinates \(i,j\) are both interior. Perturb them by \(\delta/w_i,-\delta/w_j\), and also use the opposite perturbation. Choose a positive \(\delta\) small enough that both writes remain feasible. Their costs sum to twice the original cost minus \(\delta^2(1/w_i+1/w_j)\), so both cannot cost at least the optimum.

Choose a pivot \(j\) and set the other coordinates to signs. Compute \(M=\sum_{i\ne j}w_i\sigma_i\) and \(t=(B-M)/w_j\). Keep that case exactly when \(|t|\le1\), then score it by \(w_j(1-t^2)/2\). The minimum across all eligible cases is the lower boundary. Lean verifies compactness and attainment, the at-most-one-interior condition, existence of a pivot, and the pivot cost formula. The independent rational fixture validates each candidate against its actual weighted coordinates and checks minimization on three discrete test grids. Its equal-weight closed-form calculation checks an additional 205 cases.

The fixed weights here are positive. A zero-weight head can be removed before applying this reduction. The head queries are independent and share the same declared key and value tables. Negative output weights and distinct learned value maps change the geometric problem.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```
