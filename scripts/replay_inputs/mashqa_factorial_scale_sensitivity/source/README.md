# E496 owner-local scale sensitivity

Run this source-only release against the already verified protected E491 score analysis. The user-defined relative scale is common to all components and seeds within each compared fit arm. There are two fixed closed intervals, $[9/10,11/10]$ and $[1/2,2]$. The analysis uses exact saved floats, treats equality as a strict failure, and preserves the native order and ties under positive rescaling. [Frozen protocol](PROSPECTIVE_E496.md)

The archive contains source code and the generated receipt only. Obtain the separate exact E491 and E487 source directories and the authorized owner receipts. No model weights are needed. E491 exact fields and order verification are reused. All source and blind rank checks finish before opening the original owner join. Ratio one must reproduce all original per-arm, per-cell strict patterns and all four metric points and their per-seed values in all seven fixed scopes.

## Verify

Use Python 3.11+ with NumPy. The generated fixture independently reconstructs exact `Fraction` scores, enumerates every potential threshold directly and validates the aggregated event sweep, including coincident strict cutoffs. It never opens native rows.

```sh
shasum -a 256 -c E496_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B fixture_e496.py /absolute/e491/source > generated-replay.json
cmp generated-replay.json GENERATED_E496.safe.json
```

## Protected owner replay

Use the immutable external SHA-256 of every supplied receipt. The E491 and E487 source paths are complete authenticated source directories. E491 and E487 grade paths are their original safe JSON aggregates. `--rank` takes the E486 blind rank directory. `--selection` and `--bridge` take the E486 safe receipt files. The output name must be fresh. Stdout returns only its SHA-256.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B owner_e496.py \
  --stage-sha256 "$E496_STAGE_PIN" \
  --e491-source /absolute/e491/source --e491-grade /absolute/owner/e491-aggregate.safe.json --e491-grade-sha256 "$E491_GRADE_PIN" \
  --e487-source /absolute/e487/source --e487-grade /absolute/owner/e487-aggregate.safe.json --e487-grade-sha256 "$E487_GRADE_PIN" \
  --rank /absolute/owner/e486-rank --rank-sha256 "$E486_RANK_PIN" \
  --selection /absolute/owner/e486-fit/selection.safe.json --selection-sha256 "$E486_SELECTION_PIN" \
  --bridge /absolute/owner/e486-bridge/bridge.safe.json --bridge-sha256 "$E486_BRIDGE_PIN" \
  --materialization /absolute/owner/e466/materialization.safe.json \
  --tokens /absolute/owner/e466/tokens --owner /absolute/owner/e466/owner-private \
  --output /absolute/owner/new-e496-aggregate.safe.json
```

The seven stratified reports include exact fractions and percentage points for center, direction and interaction extrema; strict signed per-trial robustness counts; source-only singleton counts and their interaction cap; and closed endpoint strict cell counts. The `strict_pattern_cell_order` is `[ordinary, center_only, direction_only, both]`, in E491's direction-first bit convention. The aggregate interaction extrema include both exact cutoff points and open spans. Neither the actual per-unit thresholds nor any individual order, score, support or identity is written. Interval ranges apply to strict ordering. Hybrid top-five metrics are only replayed at the original scale of 1. Native top-five metrics stay invariant because positive exact scaling preserves every within-query ordering and tie. The diagnostic leaves all previous model decisions intact.
