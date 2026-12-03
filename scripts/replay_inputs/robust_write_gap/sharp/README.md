# Sharp score-oscillation and write bounds

For a finite normalized nonnegative row with finite score edits, let ω bound the largest relative logit difference. Write ρ = exp(ω/2). The normalized probability change in L1 is at most 2(ρ−1)/(ρ+1), which equals 2 tanh(ω/4).

To prove the bound, treat the normalized likelihood ratio as a random variable with stock expectation one. If the ratio lies in [a,b], the secant of its absolute deviation about one bounds its expected deviation by 2(1−a)(b−1)/(b−a). The relative score constraint gives b ≤ ρ²a. The largest remaining bound is reached at a = 1/ρ and b = ρ. Two ratios attain it under stock weights ρ/(ρ+1) and 1/(ρ+1). This derivation also handles a constant likelihood ratio.

For fixed aligned slots, the new proof multiplies this sharp probability bound by the radius of the old values about any common center and adds the largest per-slot change in value. The values can include the fixed output projection, with its perturbation incorporated into the per-slot changes. This is a real-arithmetic theorem. A replay on concrete captured tensors still needs a numerical scope statement.

To replay with Lean 4.23.0 and a built Mathlib v4.23.0:

```sh
sh check.sh /path/to/mathlib /absolute/path/to/lean /path/to/RobustWriteGap.lean
```

The check compiles the existing general write-gap source and both new modules with warnings as errors, then compares the five public theorem audits against a receipt listing only standard axioms.
