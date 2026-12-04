# Can fractional background masks match stock attention?

This diagnostic follows the hard-mask selector, whose 47 distance-feasible WikiSQL development families had zero stock-mass matches at the registered 20% tolerance. Its sole empirical inputs are the frozen stock profiles and distance roster. Its outcome is a stock geometry measurement. The 48 families and three fixed fits remain the original development split. [Hard-mask protocol](PROTOCOL.md)

For each distance-feasible family, vectorize the equal-fit means over the eight registered layers and 32 query heads. Write \(e\) for non-anchor evidence and \(b_k\) for background candidate \(k\) in the original distance order. With \(D=256\), solve

\[
 d_*=\min_{\alpha\geq0,\;\sum_k\alpha_k=1}
 \frac{\bigl\|\sum_k\alpha_k b_k-e\bigr\|_1}{D}.
\]

The equal-cardinality group masks are feasible individually. A convex mixture has per-token attenuation in \([0,1]\), preserves their total attenuation budget even when groups overlap, and admits the induced mixture of their distance-caliper match assignments. At fixed stock Q/K and normalizer the local sender mass becomes the convex combination of masses. Recomputing a model after cuts can change its later states. This stock diagnostic estimates no behavioral effect. [Checked finite identities and lower bound](../../../../docs/research/AttentionMassMixture.lean)

Form a feasible simplex point for the upper bound and a signed vector \(s\in[-1,1]^D\) for the lower bound \(\max(0,\min_k s^\top(b_k-e)/D)\). Recompute both in float64 from the admitted profiles. Divide the bounds by the mean of \(e\). Require the relative gap to be no greater than \(10^{-7}\) for a numerical decision. Resolve a match only when the upper bound is below \(0.20-10^{-8}\), and a miss when the lower bound is above \(0.20+10^{-8}\). Preserve a separate ambiguous status for other positive-target cases. A zero target mean or unavailable geometry stays in the full denominator under its own status. Use the nearest and best single-group relative errors as the existing reference. Report counts and summaries across families, including the relative certified gap and best-single minus fractional error. Publish aggregate summaries only. Report the measured profiles' finite-precision scope. A fractionally feasible family leaves the original hard-mask comparator unavailable.

Pin the original stock-mass receipt and its profile manifest, the geometry receipt and the development fit authority. Only read those stock-only inputs. Retain both this diagnostic and the edited source specificity experiment as separate receipts. A hull miss applies to the frozen top-eight distance candidates.
