# E545 · Reference-targeted selection in existing fit history

The three selection rules use one reduced candidate pool, one 235-component historical anchor set and identical integer quotas for 261 new components. E545 locks a separate 128-component fit reference set before selection and uses the same 128 audit components as E539. The reference-targeted rule selects candidates by their conditional ridge variance reduction averaged over the reference. The raw-novelty and hash rules use the exact inherited selection operators. All native inputs stay in their existing protected fit locations.

## Generated replay

Use Python 3.11 with NumPy and threadpoolctl alongside the exact pinned E539 and E525 v2 source trees. The fixture includes an independently solved rational example, a distribution-shift negative with the same selections, exact match against the inherited ordinal feature construction, and a 1,340-case flow with original width and quota geometry. The fixture witnesses that all three roster commitments precede audit projection.

```sh
shasum -a 256 -c E545_STAGE.sha256
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -B fixture_e545.py \
  /absolute/mashqa_fit_geometry_e539/stage-v1 \
  /absolute/mashqa_fit_geometry_e525/stage-v2 | cmp - GENERATED_E545.safe.json
```

The generated controls check the algorithm. They supply no empirical result about training, native held performance or deployment transfer. The registered `.02` decision applies only to the independent original fit-reserve audit against the same-pool hash control. The E539 outcome remains in its original experiment. The reference-to-audit coupling bounds the observed change between those two empirical populations under a common gain operator. It uses floating-point distances, and its output contains only aggregate statistics.

## Owner in-place command

Bind the stage digest and the already authorized, canonical owner-local paths. Use the exact E539 and E525 v2 source folders, the original E539 and E525 safe receipts, and the existing approved E525 plan. This wrapper pins the originals itself. Use the existing trusted HPG CPU environment with two math threads and a fresh owner-only output directory. The measuring phases enforce the inherited 300-second geometry ceiling. The CPU scheduler wall limit independently bounds source authentication and reading. The original fit artifacts stay at their inherited paths. A source pin or insufficient quota stops the prospective comparison.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python3 -B owner_e545.py --stage-sha256 "$E545_STAGE_PIN" \
  --e539-source "$EXACT_E539_SOURCE_ALREADY_ON_HPG" \
  --e539-safe "$ORIGINAL_E539_SAFE_ON_HPG" \
  --e525-v2-source "$EXACT_E525_V2_ALREADY_ON_HPG" \
  --e525-safe-stop "$ORIGINAL_E525_SAFE_STOP_ON_HPG" \
  --existing-approved-plan "$ORIGINAL_APPROVED_PLAN" \
  --output "$FRESH_OWNER_E545_SAFE"
```

The command prints only the new aggregate SHA-256. The new result stays in owner custody unless separately released. The authenticated original fit feature archive physically serves all roles in this experiment. The selection function receives only normalized contrasts for the anchor, reference and candidate roles. Audit contrasts are constructed after the three commitments. The audit reports paired residuals and aggregate geometry checks without publishing roster handles, raw coordinates, individual scores or coupling matches.
