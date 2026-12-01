# Exact algebraic form of the angular test

Let \(0\le r,s<1\) be normalized radii, \(0\le c\le1\) the normalized absolute dot, and \(0\le t\le\pi/2\) the angular tolerance. Set \(S=\arcsin r+\arcsin s\) and \(d(x)=\sqrt{1-x^2}\). Lean verifies the exact identities

\[
U=r\,d(s)+d(r)\,s=\sin S,
\qquad
V=d(r)d(s)-rs=\cos S.
\]

The guard \(V>\sin t\) is equivalent to \(S+t<\pi/2\). On that branch, \(c>U\cos t+V\sin t\) is equivalent to \(\arcsin c-S>t\). The real-arithmetic decision using both comparisons therefore matches the original strict arcsine gap on the whole declared input range. The square-root test can use precomputed sine and cosine of a fixed tolerance. [Lean source](AlgebraicAngularGuard.lean)

The guard matters. A checked example has both cap angles equal to \(\pi/3\), \(c=1\), and zero tolerance. The unguarded sine comparison passes, while the arcsine gap is negative. This is an exact branch error. Floating-point rounding and implementation fallback remain separate checks. [Geometric sign certificate](../angular_dot_certificate/README.md)

## Verification

Lean 4.23.0 verified eight theorems with warnings treated as errors. The audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/algebraic_angular_guard/check.sh "$mathlib" "$lean" "$lake"
```
