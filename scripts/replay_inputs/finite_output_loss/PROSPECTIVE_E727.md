# E727 · What pays for a score edit at the output?

This secondary mechanism test is sealed before E716 held scoring and leaves the E716 decision unchanged. Reuse the six frozen E716 checkpoints, the two adaptation-only coefficients and their physically replayed logits on the one original 128-story held role. Use every source story and the same exact stock fallbacks. No new fit, direction, model access or selection. The output is a pooled diagnostic.

For stock logit vector \(z\), realized edited logits \(z+d\), stock probability \(p\), edited probability \(p_d\), and true byte \(y\), the finite gain in negative log likelihood is exactly
\[
 \ell(z,y)-\ell(z+d,y)
 = \underbrace{d_y-\langle p,d\rangle}_{\text{target correction}} -
   \underbrace{D_{\mathrm{KL}}(p\|p_d)}_{\text{output movement cost}}.
\]
The first term asks how strongly the actual next byte was moved relative to the stock distribution. The second term is independent of the label once the edit is issued. It is nonnegative and zero for a constant shift. All quantities are invariant to common shifts of \(d\). The exact identity allows an arbitrary realized suffix, including discrete route changes, because it is stated at the logits. For a context with true conditional distribution \(\pi\), the expected correction is \(\langle \pi-p,d\rangle\). If a context is exactly calibrated, the expected gain is the negative movement cost. This conditional claim does not use the held bytes as an estimate of calibration at each individual context.

On each exact held row independently compute stable FP64 stock and edited log partition, the selected byte gain, the target correction, the movement cost and the output-logit oscillation. Require maximum per-row identity discrepancy no greater than \(2\times 10^{-12}\) nats and reconstructed movement cost no smaller than \(-2\times10^{-12}\) nats. An edit with exact stock bytes must return exact zero for both terms. Verify the same represented probability support and paired indexing as the E716 grader. A failure stops this diagnostic and cannot alter E716.

For the two trained directions report the paired equal-model whole-story mean correction, cost and net gain, together with residual-minus-affine contrasts in each term. Use the same 20,000 whole-story draws and seed as E716. For the six secondary diagnostics, use simultaneous two-sided empirical levels \(0.05/12\) and \(1-0.05/12\) for the positional set correction and cost of each arm plus the two component contrasts. Report net gain and its unchanged parent interval separately. Model architecture summaries and oscillation are descriptive. No inferential subgroup analysis or case inspection. Keep labels and terminal vectors on HiPerGator and only return authenticated pooled summaries. If the parent held grade never completes, no owner diagnostic runs and nothing numeric is claimed.
