# Does combining correct witnesses give a tighter certificate?

A wrong key that beats two real correct keys must beat every point on the segment between them. The [Lean result](KamVirtualWitness.lean) means that a convex combination can certify continued access to the correct value even if that mixture is absent from the candidate bank. A symmetric four-key example raises the certificate from **0.383 to 0.532**. Here we ask how often this happens in trained representations.

At a proposed perturbation radius, each wrong key is blocked for an interval of mixing weights. Each interval follows from the score gap exceeding the radius times the key separation. A sweep counts the wrong keys blocked by each weight. Bisect the radius and directly verify the final mixture on the original inequalities. For each initially correct query with at least two witnesses, we test all pairs among the four strongest actual witnesses. Endpoints retain the original single-key bound. The algorithm passes the symmetric example, dense numerical comparisons, repeated keys, and an orthogonal change of coordinates. [Fixed procedure](PAIR_MIXTURE_PROTOCOL.md)

| Final model | Recent with any gain | Recent with at least 10% gain | Distant with any gain | Distant with at least 10% gain |
| --- | ---: | ---: | ---: | ---: |
| Correct labels | 73/286 | 16/286 | 42/214 | 17/214 |
| Dot | 58/240 | 17/240 | 7/129 | 3/129 |
| Shifted labels | 45/239 | 12/239 | 9/118 | 3/118 |

Every denominator includes only initially correct queries with multiple candidate positions carrying the correct value. The median gain is zero in every arm and band. In the supervised model, the mean gain is **0.00159 [0.00070, 0.00271]** normalized-query units nearby and **0.00132 [0.00025, 0.00287]** farther away, with paired host-and-seed intervals. The distant mean includes rare gains above 10%. No zero single-key certificate becomes positive above the numeric reporting threshold.

Two-key mixtures can therefore provide a stronger certificate on a minority of these trained queries. They often leave the gap to the previously found support-loss endpoint unchanged. That limits what this particular relaxation can tell us about the exact robustness radius. The evaluation is on fixed key banks with target labels supplied to the retrospective analysis. It does not change inference. [Aggregate outcomes](mix-summary.json) · [Verified theorem and audit](KamVirtualWitness.audit)

All nine HPG CPU jobs in array 54420920 completed. The public report includes aggregate measurements. Per-query receipts remain in the private evidence archive.
