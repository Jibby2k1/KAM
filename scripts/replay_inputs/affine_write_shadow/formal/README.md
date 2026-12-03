# E738 · Equal write tangents and finite response

## An exact four-slot counterexample

Use the uniform probability row \(p=(1/4,1/4,1/4,1/4)\), scores \(h=(1,-1,0,0)\) and \(g=(0,0,1,-1)\), and scalar values \(v=(1,0,3,2)\). Under the \(p\)-weighted inner product, both score directions are centered, their inner product is zero, and both have RMS \(1/\sqrt{2}<1\). The baseline write is \(3/2\). For \(z\) equal to \(h\) or \(g\), define \(W_z(\beta)=\sum_i p_i e^{\beta z_i}v_i/\sum_i p_i e^{\beta z_i}\). Lean checks both covariance calculations and differentiates both actual normalized writes at zero. Both tangents are the nonzero \(1/4\).

With \(t=e^\beta\), the exact finite gap is

\[
W_g(\beta)-W_h(\beta)
 = \frac{2(t+t^{-1}-2)}{2+t+t^{-1}}
 = 2\left(\frac{t-1}{t+1}\right)^2.
\]

It is positive at every nonzero dose, including negative doses, and its ratio to \(\beta^2\) tends to \(1/2\) at zero. At \(t=2\) the writes are \(14/9\) and \(16/9\), giving a gap of \(2/9\). The witness holds the bank and the two score directions fixed at the same dose. A comparison that chooses a new affine direction or dose after a finite edit is a separate optimization.

## A certificate for the linear trust ball

Let \(B\) send coefficients in a declared score chart to the write tangent, and let \(t\) denote the desired write tangent. For \(\|a\|\le1\) and \(\|u\|\le1\),

\[
\max(0,\langle u,t\rangle-\|B^*u\|)\;\le\;\|t-Ba\|.
\]

The adjoint pairing bounds the dual contribution from a feasible coefficient by \(\|B^*u\|\). Cauchy–Schwarz bounds the remaining dual contribution by the tangent error. Any feasible \(a\) gives an upper bound on the infimum of the feasible errors. The checked exact primal–dual gap decomposes into a residual-alignment term and a score-chart support term. The theorem uses a supplied witness and requires no fitted labels or optimizer convergence. Its exclusion scope is the declared linear chart and coefficient ball.

If the realized target and candidate write changes at a common dose \(\beta\) differ from their respective linear terms by at most \(\epsilon_t,\epsilon_c\), their finite mismatch is bounded above by \(|\beta|\|t-Ba\|+\epsilon_t+\epsilon_c\). It is bounded below by the dual lower bound multiplied by \(|\beta|\), minus the same remainder budget, clipped at zero. The remainders are explicit premises. Routing changes or a downstream suffix require independent control before a certificate can extend to those operations.

## Replay and scope

E694 and E702 establish normalized-write derivative identities, and E712 gives directional query-ball support bounds. This package isolates a tangent-matching failure with strict finite separation and formalizes the elementary linear certificate used by the E729 diagnostic. Its results concern exact finite-bank real arithmetic and abstract norm inequalities.

The independent generated fixture checks 159 rational exponential parameters and 8,192 trust-ball comparisons across 128 rectangular maps. Additional controls include an exactly attained dual interval and witnesses for failure of either unit-ball premise. No model state or experiment rows enter replay.

Replay with Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

The check validates the manifest, builds both modules with warnings as errors, compares the standard-axiom audit for all 18 statements, and reproduces the independent fixture.
