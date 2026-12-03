# Fixed head mixtures have a discrete write boundary

The antipodal bank has four fixed keys \(e_1,-e_1,e_2,-e_2\), equal base masses and shared value vectors \((1,0),(1,0),(0,1),(0,-1)\). Each head independently chooses a real two-dimensional query and writes \((s,b)=(p_0+p_1,p_2-p_3)\). A weighted head mixture adds these writes with fixed nonnegative scalar coefficients \(w_i\) summing to one.

For each head, equal opposite-key probability products imply \(2s-1+b^2\ge0\). Since \(|b|\le1\), there is a sign \(\sigma\in\{-1,1\}\) such that \(|b-\sigma|=1-|b|\le2s\). Sum these estimates with the mixture weights. Every mixture write \((S,B)\) is at distance at most \(2S\) in the second coordinate from one of the finitely many signed sums \(\sum_i w_i\sigma_i\). The bound remains valid in the closure because the union of finitely many such closed regions is closed.

At \(S=0\) every mixture limit is therefore one of these signed sums. Conversely both points \((0,1)\) and \((0,-1)\) are exposed limits of one head. The queries are independent, so for any chosen signs we can approach the corresponding point in each head simultaneously. The exact closure on the vertical edge is

\[
  \overline{\mathcal W_{\boldsymbol w}}\cap\{S=0\}
  =\left\{\left(0,\sum_i w_i\sigma_i\right):\sigma_i\in\{-1,1\}\right\}.
\]

Two equal heads give vertical grid points \(-1,0,1\). The point \((0,1/2)\) is **exactly \(1/4\) away in \(L^1\)**. Its distance to any grid point in the second coordinate is at least \(1/2\). The triangle inequality gives \(1/2\le2S+|B-1/2|\), and the write \((1/4,1/2)\) attains the lower bound in closure by averaging the zero-query write \((1/2,0)\) with the exposed limit \((0,1)\).

If the two mixing weights can change with the desired read, weights \((1+B)/2\) and \((1-B)/2\) place every \((0,B)\) on this edge in closure. These are results about independently queried identical fixed banks pooled in a shared value basis. Learned per-head value maps, signed linear output maps, and changes to the keys, masks or payloads change the premises. Finite queries in the stated bank have positive \(s\) in every head.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

The replay checks the inherited fixed-key results, rebuilds with warnings as errors, audits the nine theorem statements for standard axioms and reproduces the rational fixture.
