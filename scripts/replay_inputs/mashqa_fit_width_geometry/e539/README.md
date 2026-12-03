# E539 · In-place single-width-bin fit geometry

E525 stopped at width 208 because of one original historical bank with 246 candidates. E539 independently replays the same stop, then appends only a 256-width bin. The already approved descriptor, original HPG feature/token/support lease, protected source and exact geometry algorithm remain in place.

The wrapper verifies the exact original E525 safe stop, prior plan bytes, independent descriptor/lease pins and unchanged E525 v2 source. It uses the original in-place reader. It changes only the effective width ceiling list inside one process and restores that list after the call. No protected array, plan, or source is transferred or exported by this package.

## Generated replay

Run with Python 3.11, NumPy and threadpoolctl. Keep the exact original public E525 v2 source folder.

```sh
shasum -a 256 -c E539_STAGE.sha256
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -B fixture_e539.py \
  /absolute/mashqa_fit_geometry_e525/stage-v2 | cmp - GENERATED_E539.safe.json
```

The 1,340-case fixture verifies old and new cap behavior, the one newly accepted historical anchor, identical quotas and fixed reserve, unchanged .02 thresholds, independent stale-plan and wrong-width failures, and reuse of the previous descriptor wire. The stage made no native requests.

## Owner on-cluster replay

Use the prior E525 source bundle already approved on HPG, the existing previously approved private descriptor, and the safe stop originally produced by E525 in place. All paths are absolute and canonical. Use the same CPU math environment, at most two reported math threads, and a new owner-only output file. Their contents stay in the existing protected locations if a path is missing or validation stops.

```sh
python3 -B e539.py --stage-sha256 "$E539_STAGE_PIN" \
  --e525-v2-source "$EXACT_E525_SOURCE_ALREADY_ON_HPG" \
  --e525-safe-stop "$ORIGINAL_E525_SAFE_STOP_ON_HPG" \
  --existing-approved-plan "$ORIGINAL_E525_PLAN_ALREADY_ON_HPG" \
  --output "$FRESH_HPG_OWNER_E539_AGGREGATE"
```

The wrapper prints only the aggregate's SHA. It performs no fitting or held evaluation. A miss is a result at the fixed .02 source-geometry gate. Keep the aggregate owner-local unless a separate release is approved.
