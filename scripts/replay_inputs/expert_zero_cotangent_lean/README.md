# E065 ordered binary32 zero-cotangent erasure

**Skipping exactly zero rows preserves the ordered fold in the signed finite model.** The proof applies independently to each supported bank and feature. Masked rows map to a sentinel outside the target range. Filtering for a target then retains precisely its original unmasked subsequence, in its original order. Each omitted event leaves every reachable accumulator unchanged.

## Model and proof

`foldl_filter_eq_of_invariant` works for any transition that preserves a specified state domain and is the identity for each dropped event on that domain. `foldl_map_eq_of_invariant` transfers the result to a shape-preserving map of event positions. `sentinel_mask_preserves_fold` requires every feature of a dropped row to have zero magnitude. `binary32_exact_mask_preserves_fold` instantiates that soundness requirement with an executable all-features test and uses bank size as the sentinel. A missed zero row costs work. Dropping a nonzero row can change the result, even when its only nonzero feature is the least positive subnormal.

The finite binary32 coordinate unit is (2^{-149}), the least positive subnormal. Subnormal absolute coordinates span 1 through (2^{23}-1). Normal coordinates use a 24-bit significand multiplied by a power of two, with coordinate shift from 0 through 253. The model stores the zero sign separately and uses signed integer coordinates for all nonzero values. A successful rounded sum must choose a nearest finite coordinate, and an exactly representable sum must return exactly. For every nonzero integer exact sum, a same-sign unit is strictly closer than zero. Lean proves that a successful nearest finite rounding has zero magnitude exactly when the exact sum was zero. This argument uses gradual underflow and does not require a specific choice between nonzero equidistant candidates. [IEEE 754-2019](https://standards.ieee.org/ieee/754/6210/)

The signed-zero table makes `-0 + -0` the only negative-zero result within the model. Mixed zero signs and exact cancellation use positive zero under round to nearest. Starting with `+0` makes negative-zero accumulator states unreachable. From an initial `-0`, removing a sole `+0` changes the signed result, so initialization matters. A row is skippable when every feature is either signed zero. Subnormals, cancellation within a nonzero row and near-zero values do not qualify. The fixture also demonstrates that reordering retained terms changes a rounded result.

## Application boundary

The theorem is about an ordered, gradual-underflow, partial finite arithmetic model. A failed finite evaluation is an absorbing abstract marker. The model does not represent IEEE infinity or NaN payloads, saturation, traps, exception flags, flush-to-zero, parallel regrouping or CUDA/Triton compilation. A machine-level use needs a stable per-bank encounter order, exact signed-zero magnitude detection, canonical positive-zero initialization, finite operands and successful finite additions implementing the stated rounded transition. The E292 implementation and runtime must establish those separately. [NVIDIA PTX add reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-add)

## Verification and replay

Lean 4.23.0 compiled the source and audit modules with warnings treated as errors. All 23 named theorem reports use at most `propext` and `Quot.sound`. The independent generated fixture checked 299,592 finite-grid fold comparisons, 30,000 random binary32 input pairs and 15 boundary pairs against host binary32 packing, and 9,216 support-feature folds over 768 stable-sentinel cases. It exercised signed zeros, both subnormal signs, near-normal boundaries, ties, cancellation, explicit overflow, a wrong mask with the same omission count and a reordering witness. The fixture is a CPU check.

Supply a built Mathlib v4.23.0 checkout and the Lean 4.23.0 executable. Python 3.9 or later runs the fixture. The replay uses the already built libraries and checks their checkout commitment.

```sh
./check.sh /path/to/mathlib /path/to/lean python3
```

The package contains only proof and fixture sources and their verification records. It is independent of the E292 stage and of repository imports.
