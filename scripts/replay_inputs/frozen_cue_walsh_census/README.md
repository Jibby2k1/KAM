# E316 · Census of target cue products in frozen representations

The exhaustive response-free census finds **no consistent decrease** in direct target-product cue energy share from the 32-dimensional hidden state to the normalized four-dimensional output. The mean pre-minus-post share is **−0.660 percentage points** for adaptive KAM and **−0.137 points** for adaptive widened dot. Three of five KAM seeds and four of five dot seeds have a positive pre-minus-post difference. Both miss the registered mean drop above five points and leave-one-seed-out requirement.

The strongest adaptive KAM seed, **290047**, is also the highest recorded KAM seed on the E308 teacher reconstruction checks, at **0.208 pre-head R²** and **0.195 post-head R²**. In E316 the two target products account for **94.06%** of its pre-head cue energy and **97.43%** of its post-head cue energy. At the post-head location their respective covariance block norms are **0.16286** and **5.72 × 10⁻⁷**. The same first-product concentration is visible before the head. This single-seed asymmetry motivates separate factor supervision. A weak direct Walsh coefficient leaves open nonlinear recovery from the representation.

The fixed finite domain contains **6,561** scalar tuples and **16** balanced sign worlds per tuple. The census uses **104,976** unique bare inputs per model, 20 frozen final models, 10 family-specific initial models and three feature locations. A separate readback checks the 10 extra adaptive initial twins on CPU. The original E290 held domains and scalar response labels stay outside the census. The five fitted seed differences are reported descriptively.

## Aggregate replay

From this directory in KAM, run:

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_walsh_census_e316.py | cmp - verification.json
python3 -B fixture_e316.py | cmp - generated-cpu-safe.json
```

The verifier authenticates the published [E290 development](../joint_prefix_ridge_development/README.md) and [E308 extraction/probe](../frozen_teacher_feature_recovery/README.md) ancestors. For a scratch copy use `--e290` and `--e308` to point to the respective exact directories. It checks 90 location summaries, original roster bindings, all Walsh shares and signed flip energies, the registered paired interpretation and 24 secondary paired summaries. Per-model activations and checkpoint tensors remain in owner-side custody. The fixture requires Python 3.10 or newer, while the aggregate-only verifier works on Python 3.9.

The [registered protocol](PROSPECTIVE_E316.md), [original stage manifest](HPG_E316_STAGE.sha256), [checkpoint roster](checkpoint-roster.json), [aggregate](aggregate.json) and [verification](verification.json) describe the scoped L4 result, job 53793488.
