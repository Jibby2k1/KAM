# E704 · Fixed-key value-write refit

Given exactly the same prepared key and value rows, E704 asks whether a different pure dot query can reproduce the native write. The original E697 forward-KL fit preserves key means. Reproducing one value mean can require a larger forward-KL error to the native row. It may also be impossible on a particular bank, as in the independently proven E700 antipodal example.

## API

```python
from value_refit_e704 import fit_value_write

fit = fit_value_write(keys, values, p, r, post_ov=local_output_projection)
```

Each input is a finite NumPy `float64` array. `keys` and `values` share the same ordered finite causal support; `p` and `r` must be positive throughout that support. Supply the exact earlier E697 same-key forward-KL result as `r`. Omitting it uses the local E697 source only if its digest matches. There are no arbitrary key offsets or value changes. The optional `post_ov` is indexed `[output_coordinate, value_coordinate]` and is the contribution of this head through a fixed output projection. The post-OV errors are descriptive and the relative error uses the target head's projected norm. A zero projected target gives a null relative error. No decoder suffix is evaluated.

`ValueFit.status == "attained-numerically"` records a checked effectively issued query on these keys with positive full support and both centered and direct recomputation of the entire write within `1e-9 + 1e-8 * max(1, max(abs(target_write)))`. Input admissions issue `ValueFitError`. The three rank fields are numerical SVD diagnoses with cutoff `64 * eps(float64) * max(matrix.shape) * largest_singular_value`. The chart first scales relative key columns, uses original column ordinal for greedy pivot ties, and reorthogonalizes and checks the reconstructed span. The solve uses the actual cross-covariance Jacobian, bounded damped steps and at most two fixed coordinate escapes. It has an 80-iteration cap, a 384-nat represented logit-span cap, and verifies the final query with an independent dot reduction. Unresolved and rank-deficient rows remain in the denominator. Solver stops do not establish global impossibility.

The fit object contains row arrays for in-place verification. They are not public output. Use a separate owner-local aggregate wrapper if scoring real carriers. The fixture requires NumPy and has no runtime model dependencies.

## Outward local radius

The separate E702 certificate concerns the exact real pure-dot query represented by the stored binary64 query. All contractions of the measured anchor, key and value words and proposed inverse are exact integer contractions. Directed exponential intervals then bound the distance between the exact normalized exponential row and the measured anchor. Center keys and values at an arbitrary common row. If the probability L1 difference is at most `a`, the covariance operator error is at most `3 a D_V D_K`, by expanding the covariance and bounding one cross-moment difference and two mean-product differences. The reported diameters bound the square root of the sum of squared coordinate ranges. Transcendental intervals use documented correctly rounded Decimal exponential plus adjacent representable decimals. The far tail uses `exp(-64) < 2^-64`. [Python Decimal documentation](https://docs.python.org/3/library/decimal.html#decimal.Decimal.exp)

For a proposed right inverse `R` and the exact cross-covariance `J`, the code checks an outward upper bound `η < 1` for `||I - JR||₂`. Then `R(JR)⁻¹` is an exact right inverse with norm at most `||R||_F / (1-η)`. With the E702 upper bound `L = D_V D_K² (||R||_F / (1-η))²` the output encloses `3/(8L)` downward and the exact desired write distance upward. The target-inside flag uses the exact bounds before serialization. This sufficient Euclidean radius is separate from the numerical sup-coordinate tolerance and may be conservative. A missed certificate does not establish infeasibility, including at a rank-zero chart.

## Replay

Run Python 3.11 with NumPy and one BLAS thread. Optional source arguments run the tested fallback from the pinned historical E697 module.

```sh
OPENBLAS_NUM_THREADS=1 python3.11 -B fixture_e704.py --profile
sh check.sh /absolute/python3.11 /absolute/project_e697.py
```

The replay verifies the exact (3/64) scalar outward radius, analytic E700 unreachable and reachable examples, a rank-zero E702 cubic that still admits a write match, three invalid-reference controls, exact rational enclosures, a separate probability/direct-write calculator and a finite-difference covariance check. Twelve independently generated write perturbations in a 257-row bank with 16 key/value coordinates are all checked end-to-end. The generated receipt records no model rows or timings.
