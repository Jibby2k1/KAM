# E741 · Scalar closure and joint fixed-key reach

## Exact scalar coverage

Take a finite nonempty bank of duplicate-compressed key groups, positive base masses \(w_i\), and scalar group payoffs \(y_i\). A query \(q\) ranges over the whole real normed vector space of the model, with fixed continuous linear scores \(s_i(q)\). The write is

\[
 W_y(q)=\sum_i \frac{w_i e^{s_i(q)}}{\sum_j w_j e^{s_j(q)}}y_i .
\]

A declared finite set \(E\) covers score maximizers if every query has at least one maximum-score group in \(E\). Assume each member of \(E\) is strictly exposed by some query, meaning its score is strictly higher than every other group’s score there. A strictly exposing ray concentrates the softmax on its exposed group. With \(\ell=\min_i y_i\) and \(m=\max_i y_i\), Lean proves

\[
\begin{aligned}
 m\in\overline{\operatorname{range}(W_y)}
    &\iff (\exists i\in E)\;y_i=m,\\
 \ell\in\overline{\operatorname{range}(W_y)}
    &\iff (\exists i\in E)\;y_i=\ell,\\
 \overline{\operatorname{range}(W_y)}=[\ell,m]
    &\iff \text{both endpoint conditions hold}.
\end{aligned}
\]

For necessity, every score maximizer in \(E\) carries at least its base-mass fraction \(w_i/\sum_j w_j\). If every exposed payoff is below \(m\), the finite minimum of \((m-y_i)w_i/\sum_j w_j\) over \(E\) is positive. It bounds the deficit from \(m\) for every query and hence for every limit. Applying the same argument to \(-y\) handles the lower endpoint. For sufficiency, the exposed endpoints are limits. For any strictly intermediate target, there are two finite queries with writes on opposite sides. Continuity along their line segment makes that target an actual finite-query write. The closure theorem also covers constant payoffs.

## Joint coverage can fail even with every scalar interval covered

On the four fixed keys \((e_1,-e_1,e_2,-e_2)\) with equal base masses, use the two-dimensional payloads \((1,0),(1,0),(0,1),(0,-1)\). Every key is strictly exposed. Consequently the closure of the writes after any scalar linear projection fills the interval of that projection’s minimum and maximum payloads. Lean proves this for every linear functional, including one that is constant on the payloads.

Write the two-dimensional output as \((s,b)=(p_0+p_1,p_2-p_3)\). The two antipodal probability products are equal, and normalization gives \(2s-1+b^2=(p_0-p_1)^2\). The midpoint \((0,0)\) of the last two payloads belongs to the convex hull but is excluded from the joint write closure. Its \(L^1\) distance to the joint range and closure is exactly \(1/2\), attained by the uniform query.

E723 supplied the mass floor and exposed-ray limit reused here. E700 characterized the two-observable antipodal reach region. The new result connects the exposed endpoints to exact scalar closure and shows how that guarantee coexists with E700’s joint obstruction. These statements use positive fixed bases, fixed values and an unrestricted real query on one bank. A bounded query, changed keys, query-dependent mask or finite-precision score path requires a separate reach analysis.

## Replay

The independent fixture checks 25,515 mass-floor inequalities, 191 exactly realized scalar interior values, and 1,225 antipodal rows. It also checks a non-exposed middle payoff with exact maximum \(1/3\) and a separate four-coordinate payload witness.

Run with Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

Replay verifies the manifest and the two exact E723 source pins, rebuilds both new modules with warnings as errors, audits 17 new theorem statements for standard axioms, and reproduces the independent fixture.
