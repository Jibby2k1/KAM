# E460 certified full-matrix directional ranking

This generated study separates a shared feature family’s expressibility from a finite low-rank optimizer. The full FP64 matrix uses the same ordinary annotated availability likelihood and adds one of three paired objectives. The genuine directional loss averages all exclusive comparisons within each twin and weights twins uniformly. Swapping the direction retains identical comparisons and intentionally supplies wrong signs. Smooth worst uses a fixed soft maximum over negative gaps. The ordinary arm supplies the main estimate of incremental value.

## Registered generated outcome

All 50 fit cells certified their computed objective gap. The largest independent bound was 9.957×10⁻⁷ nats, and the largest fit used 49 of 240 allowed optimizer calls. Each fit then used an independent per-list gradient calculation and an extra same-arithmetic replay. Maximum total evaluations were 51. Original train-tuning selected dose 2 for genuine, swapped and smooth. All held data were generated after the train-only selection was fixed and hashed within the run.

On 160 clean held twins, ordinary strict reversal was 156/160 and correct direction was 160/160. Genuine all-pairs and smooth worst each reached 160/160 for both outcomes. Swapped signs reached 0/160 for both. The genuine strict difference versus ordinary was +2.50 points, paired interval [0,+7.50], with two of five favorable source draws. The directional difference was zero. The registered incremental gate missed. The same experiment confirms clean expressibility and learned recovery from a wrong-direction frozen starting point.

Cloning one exclusive key onto an opposing key made strict and directional success impossible in every tested arm. The common score-offset control preserved every exact score difference and prevented ordinary strict reversal. These two interventions test separate scope. They leave a natural language reader, a new dataset and the factored E457 optimization result untouched.

## Why the objectives are convex

The logits and the paired gaps are affine in the effective full `W`. Ordinary mean-positive log-softmax has a convex log-sum-exp term and a linear positive-score average. Logistic softplus is convex. The smooth worst objective composes a convex nondecreasing softplus with log-mean-exp of the affine negative gaps. Averaging with nonnegative weights preserves convexity. For `m` cross pairs, `max(−gap)−τ log m ≤ τ logmeanexp(−gap/τ) ≤ max(−gap)`. Softplus is increasing and 1-Lipschitz, so the same error bound applies to the smoothed worst logistic penalty. The ridge adds strong convexity with coefficient `.10`. Completing the square in the strong lower tangent yields `||∇f(W)||²/(2 λ)`, the bound formalized in E449. E460 computes gradients in FP64 and compares vectorized and independent outer-product formulas. Its certificates are checked finite-arithmetic estimates of the exact mathematical bound.

## Replay and prospective compute

Use Python 3.11, NumPy and SciPy. The run is generated only and uses one CPU thread. The observed original local run was about one second. The receipt binds the software versions. Source and model weights from any earlier study are unnecessary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c E460_STAGE.sha256
python -B run_e460.py > replay.json
cmp GENERATED_E460.safe.json replay.json
```

The future native project in `PROSPECTIVE_E460.md` is a new constructed unseen-component study with an explicit historical training-exclusion gate. Source counts come first. At 384 fit pairs with 50 candidates per endpoint, about 38,400 occurrence vectors require roughly 113 MiB at width 384 in FP64. A 384×384 matrix requires about 1.13 MiB, and 10 L-BFGS correction pairs require about 22.5 MiB before transient buffers. An initial one-worker CPU pilot with a 2 GiB memory cap and batched packed feature contractions is the smallest practical next systems check. No native dense Cartesian feature matrices should be formed. Use the source candidate width and exclusive-count histogram to project a wall bound and enforce finite work before fitting. These are estimates, with no native timing or learning result in this package.
