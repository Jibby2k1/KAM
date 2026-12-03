# E721 · How much must the dot logits move to recover the radial write?

The trained-head tests find many original prepared-key dot queries that match native radial writes, even though the closest probability refit misses at the same precision. The numerical search also stops on many rows. This diagnostic asks an invariant narrower question. With the keys, mask and values fixed, how much oscillation in the change to the refit's logits is necessary to reach the native write?

## Frozen trained comparison and certified observable budget

Use the original E704 label-free E697 commissioning and archived assessment carriers at the three earlier selected sites. Do not access task labels, the E703 or E711 held roles, or any answer output. Replay the original prepared keys, native probabilities and contracted values at the same stock check. The reference is the exact softmax of the stored binary64 effective KL-refit query evaluated on the exact represented keys. This chooses a concrete mathematical dot anchor, even when the numerical forward-KL optimum has a small moment residual.

A candidate query may change the anchored logits by \(\delta\) with oscillation \(\max_i\delta_i-\min_i\delta_i\) at most a fixed radius. The allowed radii are 1/8, 1/4, 1/2, 1, 2 and 4 nats. This condition has the same meaning under an invertible change of key coordinates and their inverse query transformation. No query norm is imposed independently.

For the finite witness choose the unnormalized vector \(a=U_{\rm native}-U_{\rm refit}\) computed with the independently replayed FP64 probabilities, freeze its actual binary64 entries and take \(y_i=a^\mathsf T v_i\). Use the exact threshold \(t=a^\mathsf T U_{\rm native}-\|a\|_1 \epsilon\), where \(\epsilon\) is the registered E704 pre-OV sup-coordinate fit tolerance. The threshold is evaluated on the exact binary source probabilities with mass normalization and the measured value operands. A row close enough to the vector had to reach \(t\) under this witness. Optimizing over all positive logit multipliers in \([1,e^\rho]\) relaxes the same-key family and yields the rigorous scalar test. If the certified upper bound on
\[
 \sum_{i:y_i>t} e^{s_i+\rho}(y_i-t)
 +\sum_{i:y_i<t} e^{s_i}(y_i-t)
\]
is strictly negative, the target write cannot be matched within tolerance by any query in the registered oscillation budget. A common shift of the anchored score \(s_i\) cancels. Use exact products or outward enclosures for all arithmetic and the exponential. A nonnegative or indecisive bound leaves the budget unresolved. The relaxed boundary can be sharp when the keys can realize the corresponding two-level logit shift.

## Readouts and scientific scope

Compute the original direct fitter's independent numerical solution on the same row. For a candidate certify the actual fixed-key logit-change oscillation and check the write using the same tolerance. A proven outside candidate can still lie within the write hull by a different query. A positive witness and a certified exclusion at one budget may never occur on the same row; independently test that contradiction before emitting pooled results.

Report all attempts and numerical gaps by seed/site, budget and archived role. Separate both-world families, E704 geometry-qualified views, concrete fitted matches within a budget, explicit certified exclusions and unresolved views. Use mathematically meaningful finite matched checks against a two-key equality fixture and one unattainable thin-range control. A failure to exclude at large radius carries no global capacity conclusion. A certificate is about this scalar bound, and the fit is about the full native write. Only pooled counts and summaries leave HiPerGator.
