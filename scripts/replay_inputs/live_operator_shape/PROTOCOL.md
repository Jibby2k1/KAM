# Late shape change in the learned live-token value map

The published per-head trajectories report norms, distances and cosines to update 64. Those quantities already separate norm change from direction change in each head's endpoint displacement. A different question is whether a fit's late value-map shape moves beyond the directions available in its own early whole-operator trajectory, and whether SiLU makes that departure larger under the same top-four routing policy.

## Checkpoints and unit

Use the archived top-four linear and top-four SiLU Llama fits at updates 64, 128, 192 and 256. Pair seeds 731201, 731211 and 731221. Include all four registered adapter sites at zero-based layers 7, 15, 23 and 31, corresponding to blocks 8, 16, 24 and 32. The archived fitted shapes, initialization, exposure, and source training protocol must agree with their immutable fit authority. The authority SHA-256 is e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477. Independently verify the original training protocol, all six exact training receipts and all 24 checkpoint hashes and embedded identities before use. CPU loads the original FP32 checkpoint tensors and computes the operators in FP64. The inputs are strictly the prospect, training-only authority, training protocol, training receipts and pinned checkpoints.

## Gauge-free estimand

At update \(t\) let \(M_t=(U_t O_t)(V_t D_t)\). Here \(D,U\) are the trained down and up projections, \(O\) is the trained head-output map before up, and \(V\) is the value third of the combined QKV weight. The map is in fixed outer residual coordinates and takes one RMS-normalized residual input. It is the sum of the four head operators evaluated on that same single input with unit read weight at each head. It is invariant to changes in the internal factorization that preserve the whole product. A real query can assign different positions and probabilities to every head.

Set \(q_t=M_t/\|M_t\|_F\). The two early whole-map directions span \(E=\operatorname{span}\{q_{64},q_{128}\}\) in the vector space of matrices. Define
$$
D_{\mathrm{late}}=q_{256}-q_{192},\qquad
T=\left\|D_{\mathrm{late}}-P_E D_{\mathrm{late}}\right\|_F .
$$
This is the distance of the normalized late increment from its best linear prediction using the two early maps. It is unchanged by independently rescaling each checkpoint operator by a positive scalar. A zero value covers both a constant late shape and nonzero motion contained in the early span. Record the late chord \(\|D_{\mathrm{late}}\|_F\), its projected component, the early sine, its signed early cosine, the four unnormalized norms and, when the chord exceeds \(10^{-10}\), the share \(T^2/\|D_{\mathrm{late}}\|_F^2\). This whole-operator projection differs from projecting a matrix onto another fit's singular output or input plane.

For each seed average \(T_{\mathrm{SiLU}}-T_{\mathrm{linear}}\) equally across the four fixed sites. The sole primary is the equal-weight mean of the three seed contrasts. The selected shape departure is supported at a mean of at least **0.05** and a positive contrast in **every** fixed seed. Exact-zero seed contrasts fail the sign criterion. A result below the gate leaves selective SiLU reorientation unsupported at this target. Report all three paired values and the fixed site values with their original units. The seeds are fixed repetitions, and layers and ages are repeated measurements within each fit. These summaries do not estimate a population confidence interval.

## Numerical guard and independent calculation

Work with left/right factorizations of rank at most 64 per age. One economy QR of the concatenated left factors and one of the concatenated transposed right factors embed all four physical operators in common orthonormal bases. These preserve all outer Frobenius products while limiting the largest operator core to 256 by 256. Reorthogonalize the normalized early second direction once against the first in the common core. Require all four norms to exceed \(10^{-10}\) times the greatest of the four and the resulting early sine to exceed \(10^{-3}\). This prospect compares well-resolved two-dimensional early spans. A zero or numerically near-collinear early pair stops the full matched analysis. There is no switch to a one-dimensional estimand and no partial pooling. Keep the computed components at native diagnostic precision even when a result is tiny.

Independently compute each raw Gram entry directly from the thin factors as \(\operatorname{tr}[(L_s^\top L_t)(R_t R_s^\top)]\). Require the normalized Gram entries to agree with the common-core calculation within \(2\times10^{-11}\) absolute. For normalized Gram \(g\), form \(z_0=g_{64,256}-g_{64,192}\), \(z_1=g_{128,256}-g_{128,192}\), and \(c=g_{64,128}\). Compute the separate subtraction check
$$
T^2 = g_{256,256}+g_{192,192}-2g_{192,256}
      - z_0^2 - \frac{(z_1-cz_0)^2}{1-c^2}.
$$
This expression can lose precision when the early maps nearly coincide. Require agreement with the directly normed residual within \(2\times10^{-11}+128\epsilon/\sin^2(\theta_{\mathrm{early}})\), where \(\epsilon\) is FP64 machine epsilon. Use the direct projection for the decision. Keep the signed raw Gram residual as a diagnostic. Require the squared parallel plus squared orthogonal norm to reproduce squared late chord within \(2\times10^{-11}\) and report residual orthogonality. Only clamp sub- \(2\times10^{-11}\) excursions outside a mathematically bounded reported fraction or cosine. A guard failure stops without a primary estimate. These are deterministic floating-point consistency checks.

The generated fixture must compare with explicit dense matrices, include a reparameterized internal basis and an orthogonal change of outer coordinates, isolate pure positive late rescaling, and exhibit both zero and positive novelty at the same late chord. It must reject early rank ambiguity and tampered checkpoint bytes. No new inference, fitting or reading of per-example result archives enters this study.

## Meaning of the result

If the gate passes, the archived SiLU fits show greater late departure from their own early whole-value map span under the fixed observation. It does not identify a particular head, natural token distribution, retrieval behavior, causal evidence use, or training limit. A negative comparison can matter for experiment selection by reducing the case for additional interventions targeting SiLU-specific value operators. Even a large \(T\) leaves the model's native routing and answer effects open.
