# E066 finite prediction risk with nested information

**The value of finer information under squared loss equals the weighted squared displacement of the conditional means.** For fine classes $f$ with masses $p_f$, local event weights sum exactly to one inside each class. The predictor $m_f$ is the weighted outcome mean of that class. For a coarsening $g$ and any coarse predictor $b$, Lean proves

$$
R(b \circ g) - R(m) = \sum_f p_f \bigl(m_f - b(g(f))\bigr)^2.
$$

All masses and within-class weights are nonnegative and normalized exactly. The difference is nonnegative and equals zero precisely when $m_f = b(g(f))$ on every positive-mass fine class. The proof also accepts exact weighted residual centering in place of the explicit fine mean. A second decomposition verifies the coarse conditional mean as the mass-weighted average of the fine means in each coarse fiber. It proves optimality among coarse-measurable predictors, with a harmless zero convention for null fibers. An independent finite additive noise draw with mean zero adds the same second moment to every fixed predictor's risk.

## Counterexamples

**Within-arm adaptation.** Both toy architectures have an optimal static risk of 2 and an adaptive risk of 1. The prediction uses an observed prefix and is invariant to changes in the unseen event. The bank's internal activation changes when clamped. Its contribution to the readout is zero, so the clamp changes risk by zero, and the difference between the two within-arm gains is zero. This demonstrates that a test of within-arm adaptation leaves the architecture interaction and useful bank contribution open.

**Transfer across laws.** The observed feature and outcome map are fixed. The latent-teacher mixture shifts from probability `3/4` to `1/4` for its positive sign. A fixed source predictor has squared risk `3/4` under the source law and `7/4` under the shifted law. A fixed conservative baseline has risk 1 under both. The exact conditional mean under the shifted law still attains `3/4`, and Lean proves that both laws' own conditional means are optimal over all predictors of the observed prefix.

The scope is a finite weighted squared-loss model. The theorem uses exact within-law conditional means and requires no Gaussian conjugacy. E290 samples discrete uniformly distributed visible cues and Gaussian episode coefficients and observation noise. Under its idealized linear Gaussian law with the true features, the ridge precision ratio is 0.25 and the ridge predictor is the posterior mean. The empirical behavior of the learned feature maps, numerical solves and bank clamp requires separate measurement. The noise theorem applies to a separate independent additive target-noise term under a fixed prediction rule.

The initial release description called E290's coefficient prior uniform. The generator samples Gaussian coefficients. This documentation correction leaves both proof source files, their checks and the generated finite fixtures unchanged.

## Verification and replay

- Lean 4.23.0 and Mathlib v4.23.0 compiled both source modules and the named audit with warnings treated as errors.
- The independent Python fixture formed flattened joint laws with exact rational weights. It checked 22,464 weighted risk decompositions across 5,616 law/coarsening combinations, including null fibers. It also checked 1,024 independent-noise risk comparisons and both controlled counterexamples.
- The package is standalone. The replay uses an existing built Mathlib checkout and the pinned Lean executable.

```sh
./check.sh /path/to/mathlib /path/to/lean python3
```
