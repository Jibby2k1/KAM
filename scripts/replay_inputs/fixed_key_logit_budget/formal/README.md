# E721 sharp score-factor threshold certificate

A finite bank has nonnegative anchor masses \(w_i\) with positive total and scalar payoffs \(y_i\). To test a target threshold \(T\), put \(c_i=w_i(y_i-T)\). If the relative weights satisfy \(1\le r_i\le R\), the exact support value of the signed numerator is
\[
\max_r \sum_i r_i c_i
= \sum_{i:c_i>0} R\,c_i+\sum_{i:c_i\le0} c_i.
\]
The displayed corner uses \(R\) on positive coefficients and \(1\) elsewhere. Each term is individually maximal at that endpoint. The extremizer is admissible, including \(R=1\) and zero coefficients.

For the normalized write \(\bar y_r=\sum_i r_i w_i y_i/\sum_i r_i w_i\), the sign of \(\bar y_r-T\) is the sign of the signed numerator. Lean verifies that strictly negative support is equivalent to strict exclusion everywhere in the full factor cube. Zero support gives a global weak inequality and exact threshold attainment at the corner.

## Connection to anchored softmax

Write \(w_i=e^{s_i}\), with \(s\) the exact anchored logits. A perturbation \(d\) with \(\max d-\min d\le\rho\) gives relative factors \(e^{d_i-\min d}\) in \([1,e^\rho]\); the common multiplier cancels. The opposite direction is exact for freely chosen logit coordinates, by setting \(d_i=\log r_i\). Lean checks both directions, as well as the numerator with \(e^{s_i+\rho}(y_i-T)\) on positive deviations and \(e^{s_i}(y_i-T)\) on negative deviations.

For a fixed-key query the perturbation must also lie in the actual score image. The full cube is an outer relaxation of that image. Strictly negative support excludes the same-key write at that radius. A nonnegative support leaves it unresolved. The two-key control gives exact boundary \(2/3\) at a realized \(\log 2\) shift. A pair of identical keys, which always sees one shared score, preserves its \(1/2\) write even when the free factor cube permits \(2/3\).

## Coordinate tolerance

For a vector target \(u\), fixed witness \(a\) and coordinate tolerance \(\varepsilon\), every coordinate-close value satisfies
\[
a^\mathsf T v\ \ge\ a^\mathsf T u-\|a\|_1\varepsilon.
\]
The proof commutes the linear witness with the softmax write and applies the sharp scalar test at this necessary threshold. This supplies the real-arithmetic justification for a strictly negative certified upper endpoint in the separately implemented E721 numeric procedure. The outward numerical enclosures are checked by that separate procedure. The exclusion applies to the tested radius and its fixed-key score image.

## Replay

Run check.sh with absolute paths to a built Mathlib v4.23.0 checkout, the Lean 4.23.0 executable and optionally a Python 3.11+ executable. The script verifies all source digests, compiles with warnings treated as errors, reproduces the standard-axiom audit and reruns the independent rational fixture. It enumerates all box vertices for 256 generated cases, checks 1,024 interior factor vectors, and checks exact negative, zero and positive thresholds plus a vector tolerance control.
