# A local decoder can see nine tokens at most, and usually only six

Hold the parameters, sequence length, absolute positions and token-tag lookup table fixed. Change the input token identities anywhere except the window ending at position i. The local decoder's output vector at i stays the same if the window contains nine tokens, including the current input. **Starting at zero-based position 12, six tokens suffice.** In a 150-prediction window the sharper result covers 138 positions (92%). Every position predicts the following token.

## Where the extra tokens enter

Each of the two attention blocks can use the current position and two earlier ones. Without any preprocessing, the stacked blocks would have a five-token receptive field. A Boolean feature computed before attention can itself inspect four earlier tokens.

| Stage | Maximum previous positions | After the boundary |
|---|---:|---:|
| Feature and input embedding | 4 | 1 from position 8 |
| First block plus feature gate | 6 | 3 from position 10 |
| Second block and readout | 8 | 5 from position 12 |

In [masks.py](../masks.py), start with the ending tag of the current token. Check the inner tags of up to four consecutive predecessors. Each successful check increments a count n, and a failure switches off the remaining checks. The flag is true exactly when n is positive and 2n ≤ i. Wrapped entries from the tensor roll are ignored by the position guard. At i ≥ 8 the second condition holds for every possible count. The first condition only requires checking the ending tag here and the inner tag one step back. The Lean proof establishes both the count bound and the reduction to the first check.

In [base.py](../base.py), twice the Boolean flag is either zero or two. Only lag one can satisfy the strict embedding-mix test. The feature gate after block one reuses the same flag. In [context.py](../context.py), the local mask keeps offsets 0, 1 and 2. The dot and radial score formulas in [train.py](../train.py) use the same masked neighborhoods. Per-position normalization, residual paths, nonlinearities and readout operations add no token offsets.

## What Lean checks

[Context.lean](Context.lean) models a sequence as a stream indexed by natural numbers. The proof applies to a finite sequence extended arbitrarily past the evaluated position. The theorem `compose` adds two causal lookback radii. The theorem `combine` takes their maximum for two branches combined pointwise. The scan, flag, optional predecessor and gate are explicit. Each attention block is an arbitrary deterministic function of the position and three hidden vectors. At the beginning of a stream, subtraction clamps to zero and the position lets the block ignore missing entries.

The theorem `nine_tokens` proves the uniform radius of eight. The theorem `six_tokens` proves a radius of five from position 12 onward. The boundary is meaningful. At output 11 the oldest available feature is at position 7. For that feature a count of four fails the position test while three passes. Changing token 3 can flip the flag. At output 12 the oldest feature is at 8 and can depend on token 7. The two final Lean theorems give explicit Boolean examples routing the oldest accessible state through each block. These show the bounds are tight for the abstract class. They do not say that a trained network attains them.

The proof assumes the stated deterministic dependencies. It does not verify Python, floating-point kernels, actual learned sensitivity or the information retained in trained parameters. A full-context anchor in a mixture can depend on earlier tokens. Only the restricted component has the proved bound. Run `lake env lean -DwarningAsError=true Context.lean` with Lean and Mathlib 4.23.0. The [audit](audit.log) covers all 20 theorems and lists only standard axioms.
