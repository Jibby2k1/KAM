# How much class information reaches the emitted token?

The class allocator changes probability across groups of older evidence while preserving each group's token distribution. Some groups can emit the same token. The local decoder can also emit that token. We measured both sources of overlap separately along the cue direction that transferred between sources. [Allocation intervention](CUE_ALLOCATION_AND_CONTINUATION.md)

![Fisher curvature along the frozen cue and the spectrum of the six-feature prediction geometry](../demo/class-information.png)

## Information in the prediction

Fix an input. Let class $c$ have probability $p_c$ and emit token $y$ with fixed probability $B(y\mid c)$. Compare the original class law with a changed law $q_c$. The KL divergence of the joint class-and-token law equals the KL divergence between $p$ and $q$. The same within-class conditional cancels from the likelihood ratio. Lean checks the equality for finite nonzero conditional support. [Lean proof](ClassConditionalKL.lean)

If we observe only the token, a change in its probability sums the contributions of every class that could emit it. The token-level score is the expected class score conditional on the observed token. Its variance loses exactly the conditional variance of the class score. The same argument applies when the model also mixes memory probabilities with its local predictor. This describes Fisher curvature at the original predictor along the tested directions. It measures how strongly probabilities respond to a small change in scores.

| Opened panel | Targets | After merging class aliases | In the final next-token distribution |
|---|---:|---:|---:|
| Archived web text | 68,241 | 99.72–99.79% | 57.56–62.69% |
| Python proposals | 42,939 | 99.81–99.87% | 59.23–63.76% |
| Commons debates | 58,331 | 99.74–99.83% | 56.27–60.52% |

Ranges describe the three paired seeds. Revealing an emitted memory token preserves almost all of the original cue's curvature. Blending with the local and outside-eligible branches loses substantially more in this comparison. The entropy-based effective rank of the observed six-feature spectrum is **1.42–1.53** when calculated from the mean ordered spectrum in the registered feature coordinates. This statistic depends on feature scaling and summarizes how unevenly updates move the output. The positive spectra retain weak directions. [Gram matrices and spectra](CLASS_INFORMATION_TRANSMISSION_RESULTS.json)

Each of the three HiPerGator cells in job 55231626 completes the sparse token-alias check, a finite-difference fixture, and positive-semidefinite contraction checks. The experiment reopens the existing scored panels. It leaves the separate RFC and astrophysics source roles untouched and does not use these panels to select a cold checkpoint.

At fixed local and memory distributions, increasing the memory mixture increases the fraction of Fisher curvature retained along a memory update. This pointwise relation concerns sensitivity. Predictive gains still depend on whether the exposed directions help the observed targets. [Lean scalar inequality](ClassGate.lean)
