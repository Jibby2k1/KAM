# E525 · Fit-history geometry audit

This source-only stage replays E509's exact original fit selection, authenticates the original frozen E451/E419 fit feature arrays, and computes three width- and support-matched geometry selectors with the fixed E511 reserve, quotas and projection. The owner releases only aggregate geometry and no roster or training result.

The original E509 owner configuration remains unchanged. A bound in-process receiver observes the output of the authenticated E509 source census, compares it with its exact original counts and commitment and then restores the original module binding. It does not change eligibility or pair selection. Numeric processing uses only E451's original fit encoding receipt and feature payload. Original token references remap independently into the sealed exact candidate bank and derived exclusive-key mean. No lexical score, model, checkpoint weights, tuning role or assessment role are required.

## Generated replay

Use Python 3.11 with NumPy and threadpoolctl. The E509 and E476 source folders are unchanged dependency inputs. The full-shape test synthesizes 1,340 components at width 384, including the 235 anchors, 128 reserve and 261 quota slots. It verifies a matched positive and null toy, separate width-cap behavior, a direct primal ridge check and independent greedy pivot replay. Timing varies by machine.

```sh
shasum -a 256 -c E525_STAGE.sha256
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -B fixture_e525.py \
  /absolute/mashqa_broader_fit_capacity_e509 \
  /absolute/mashqa_shared_mass_wrapper_e476
```

## Owner-only execution

Use the original E509 Python environment, mode-0600 config and canonical owner paths. Supply the exact fit encoding receipt SHA and binary feature SHA from the protected original E451 statistics or safe fit encoding receipt. The driver independently requires both to match the immutable original E451 selection pins after replaying E509. The encoding directory contains only the role's `encoding.safe.json` and `features.private.npz`. The owner must preserve the 208 width ceiling. A historical anchor above it returns a counts-only stop, while a new group above it is counted and removed before reserve formation. No reroll after any selection. No HPG submission or model fit is part of this source package.

```sh
python3 -B owner_e525.py --stage-sha256 "$E525_STAGE_PIN" \
  --e509-source /absolute/mashqa_broader_fit_capacity_e509 \
  --e509-aggregate /absolute/original-e509/aggregate.safe.json \
  --e476-source /absolute/mashqa_shared_mass_wrapper_e476 \
  --config "$FIT_ONLY_CONFIG" --config-sha256 "$FIT_ONLY_CONFIG_SHA" \
  --fit-features "$ORIGINAL_E451_FIT_FEATURES" \
  --encoding-sha256 "$ORIGINAL_E451_FIT_ENCODING_PIN" \
  --features-sha256 "$ORIGINAL_E451_FIT_FEATURES_PIN" \
  --output /absolute/new-private-e525-output
```

The separate hash and geometric choices match exactly in ordered arity, intersection class, padded candidate width and anchor-derived query novelty bins. Actual unpadded lengths may differ inside a bin and are reported. Fresh-source accuracy remains unresolved even if the reserved fit-history geometry manipulation succeeds.
