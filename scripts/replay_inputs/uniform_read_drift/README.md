# Worst-case drift of uniform reads

For sorted real displacements \(x_0\le\cdots\le x_{n-1}\), the sum of any \(k\) distinct coordinates lies between the sums of the first and last \(k\). Both endpoint subsets have cardinality \(k\) and attain the corresponding bound. Thus for \(1\le k\le n\) the sharp absolute drift of a uniform read is

\[
\frac{1}{k}\max\left\{\left|\sum_{i<k}x_i\right|,
                         \left|\sum_{i\ge n-k}x_i\right|\right\}.
\]

The proof treats duplicate displacement values as separate positions. Zero drift for every uniform read forces every coordinate displacement to vanish when \(0<k<n\). The proof compares two reads sharing \(k-1\) coordinates and differing at one coordinate. [Lean source](UniformReadDrift.lean)

## A read with one new address

Suppose the old-bank displacement sums to zero, \(0<k<n\), and every old uniform size-\(k\) read has absolute mean drift at most \(c\). A read combining \(k-1\) old coordinates with one new address can derive at most

\[
c\frac{n-k+1}{n-k}
\]

absolute drift from its shared old coordinates, using \(1/k\) weights. For each possible final old coordinate outside the shared set, complete the shared set to an admissible old read. Averaging these bounds and using the zero-sum condition gives the stated inequality. For \(n=32\) and \(k=8\), the multiplier is \(25/24\). This result requires no ordering of the old displacement vector.

The certificate concerns uniform reads, exact real arithmetic, and a cap over every size-\(k\) old subset. A cap measured only on sampled reads, changing retrieval weights, and floating-point implementations require separate justification.

## Verification

Lean 4.23.0 verified ten theorems with warnings as errors. The axiom report contains only the standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/uniform_read_drift/check.sh "$mathlib" "$lean" "$lake"
```
