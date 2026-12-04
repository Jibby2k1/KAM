# Can a centered evidence direction be matched on Natural Questions?

This preregistration defines a **physical-only development check**. The original upstream donor study stopped with 11/52 fully matched articles. Its two independently interpolated donors often had different radial components after rounding. This study reuses the same source-qualified 52 development articles and their frozen captures after decoder block 16 at the last question token. It constructs opposite signs of one evidence-associated displacement around the same intact recipient. The original stop remains binding. No held data or answer scores are part of this check. [Original experiment and stop](../nq_upstream_development/RESULT.md)

## Geometric construction

For each of the 12 frozen states of an article (three fits, top-four linear and SiLU, steps 64 and 256), let \(x_I\) be the intact residual immediately before adding the adapter write \(u_I\) and \(r_I\) the represented outgoing row. Let \(u_S\) and \(u_R\) be the pre-add same-article sham and witness-removed writes. Use the projection \(P=I-\hat r_I\hat r_I^\top\), where \(\hat r_I=r_I/\|r_I\|_2\). Define
\[
t=P(u_S-u_R),\qquad v=t/\|t\|_2.
\]
A zero outgoing row, a zero raw contrast, or \(\|t\|_2\le10^{-12}\|u_S-u_R\|_2\) makes a state unavailable. Positive \(v\) points toward the sham relative to removal in the projected space. It is built from the annotation-derived donor contrast. The direction can include correlations with the editing operation.

The same preprojection Gaussian \(g\) is used across the 12 states in this article to keep the initial sham vector fixed in residual coordinates. Seed NumPy PCG64 with the first 16 SHA-256 bytes interpreted as an unsigned little-endian integer, using ASCII `kam-nq-tangent-sham-v1:{protocol_sha256}:{opaque_article_id}`. Draw one 4,096-dimensional FP64 standard normal vector. Project out both unit directions \(\hat r_I\) and \(v\) twice, then normalize to obtain \(z\). Require stable normalization (projected norm above \(10^{-12}\|g\|_2\)) and the intended orthogonality checks to absolute tolerance \(10^{-12}\). The resulting \(z\) depends on the declared axes through projection and uses no task scores.

The four ideal added writes are \(u_I+dv,u_I-dv,u_I+dz,u_I-dz\). In exact arithmetic these have equally sized outgoing displacements, all orthogonal to \(r_I\), and all four outgoing endpoints have squared norm \(\|r_I\|_2^2+d^2\). The sham tests whether the contrast direction has more downstream influence than a similarly sized control direction. This would be a directional local sensitivity test, separate from transplanting either whole donor or testing whether the adapter is necessary.

## Represented dose and decision

Use one target dose \(d=0.01\max_j\|r_{I,j}-x_{I,j}\|_2\) for all 12 states of an article, where the maximum uses the exact archived represented rows. Require \(d>0\) and \(d\le c_j=\frac12\|t_j\|_2\) in every state. This caps all nominal doses by half the measured contrast scale and keeps the original 1% scale floor. For each of the four signed unit directions \(q\), replay the native write rounding/addition as \(\operatorname{BF16}(x_I+\operatorname{BF16}(u_I+\alpha q))\). Evaluate doses in FP64 against the archived \(r_I\). Use 40 deterministic monotone norm bisections on \([0,c_j]\), selecting the nearer endpoint, with smaller \(\alpha\) on a tie. The cap must reach the target for each sign. Cast and add use the archive's BF16 convention. No answer labels, logits or score fields are consulted in this computation.

A state is admitted only if:

- The original and all four outgoing BF16 row words are pairwise distinct.
- Each dose lies within \([0.95d,1.05d]\) and the maximum minus the minimum dose is at most \(0.05d\).
- All four radial cosines to \(r_I\) have absolute magnitude at most 0.10 and the largest minus the smallest is at most 0.10.
- Every realized displacement has cosine at least 0.95 with its own signed target direction.
- For each of the two plus/minus pairs, the outgoing midpoint is within \(0.10d\) of the untouched outgoing row.

The dose conditions control size, the radial and midpoint conditions control rounding-induced departures from centering, and the directional condition rejects unintended directions. Count each cause at the state level, preserving separate causes when multiple checks fail. Require all 12 states on each article and at least **24/52 articles, including at least eight per width band**, to establish development feasibility. Lower coverage closes this version of the intervention. An owner-only CPU worker authenticates the original stock bytes and exports aggregate counts, neither article identities nor edit plans. No model inference or donor-edited outcomes are authorized by this protocol. A passing physical check can motivate a separate scored preregistration, including the signed finite difference along \(v\) versus \(z\) and an independent confirmation.
