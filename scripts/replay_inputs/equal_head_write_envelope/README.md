# Exact write geometry for two equal heads

Use the four antipodal keys, equal base masses and shared two-dimensional values from the [single-head witness](../scalar_joint_write_coverage/README.md). Each head chooses an independent unrestricted real query. The two-head read takes the arithmetic mean of the two writes.

One head writes \((s,b)=(p_0+p_1,p_2-p_3)\). Its finite-query image is exactly

\[
 |b|<1,\qquad (1-b^2)/2\le s<1-|b|.
\]

The closure replaces the two strict inequalities by weak inequalities. For the inverse construction set \(a=\sqrt{2s-1+b^2}\) and take probabilities \((s+a)/2,(s-a)/2,(1-s+b)/2,(1-s-b)/2\). They are strictly positive and their two opposite products are equal. Dividing them by their common geometric mean yields exponential weights with opposite log scores.

Two equal heads write \((S,B)\). Their finite-query image is exactly

\[
 |B|<1,\qquad |B|(1-|B|)< S<1-|B|.
\]

The closure uses weak inequalities. To see the lower bound for \(B\ge0\), let \(b_0+b_1=2B\). The product \((1-b_0)(1-b_1)\ge0\) yields \(b_0^2+b_1^2\le4B^2-4B+2\), so summing the two one-head lower bounds gives \(S\ge B(1-B)\). For \(B\le0\), use \((1+b_0)(1+b_1)\ge0\).

For any eligible point at or above the single-head lower bound, let both heads write the same pair. Below it, set \(x=\sqrt{1-B^2-2S}\). The two signed coordinates \(B+x,B-x\) each lie in \([-1,1]\). Select their one-head lower-bound writes. Their mean is exactly \((S,B)\). The strict two-head lower inequality makes both signed coordinates strictly interior and gives an exact finite-query construction. At boundary points the construction uses limits.

The two-head lower boundary \(F(B)=|B|(1-|B|)\) is 1-Lipschitz on \([-1,1]\). Hence its height is the **exact \(L^1\) distance** from any vertical-edge target \((0,B)\) to the two-head closure. The upper bound is attained at \((F(B),B)\), and Lipschitz continuity supplies the lower bound for every alternate signed coordinate. In particular, at \(B=1/2\) the distance is \(1/4\).

This is arithmetic pooling of independent heads over identical fixed keys and values. Learned per-head value transformations and signed output projections change the allowed writes. The result describes representational reach and requires no training assumptions.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

The replay checks the inherited fixed-key and head-mixture source hashes, rebuilds with warnings as errors, audits six statements for standard axioms and reproduces the independent rational fixture.
