# E427 · FinQA twin ranking diagnostics

The [prospective protocol](PROSPECTIVE_E427.md) freezes an exploratory reanalysis of the complete E424 official development panel. These files contain generated checks and source only. The owner runs the native diagnostic inside the same rank/address custody.

## Generated replay

Run with Python 3.11 and NumPy. For predictable local CPU use, set the BLAS thread count to one.

```bash
shasum -a 256 -c E427_SOURCE.sha256
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fixture_e427.py
```

The printed JSON must equal `GENERATED_FIXTURE.safe.json`. The independent cutoff fixture exhausts every ternary score assignment on pools of one through six, every nonempty support subset and every nonrelevant rival subset. It tests exact stable-rank parity and removes rival or background rows independently for each role-specific failure label.

## Owner-local replay

Reuse the exact authorized inputs of owner-grade E424 v2. All paths refer to already archived artifacts. Keep the destination fresh. The command prints only the safe aggregate SHA-256.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B diagnose_e427.py \
  --e424-aggregate /absolute/owner/owner-E424-aggregate-v2.safe.json \
  --projection /absolute/owner/finqa-dev-projection \
  --rank-receipt /absolute/owner/e424-rank/rank.safe.json \
  --rank-data /absolute/owner/e424-rank/ranking.private.npz \
  --rank-pin 859dcfa7fba95d01ce2e6b795de50bf30283577a0078d5ff693c197d17eb29fb \
  --selection /absolute/owner/e424-fit/selection.safe.json \
  --selection-pin 3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8 \
  --lexical-receipt /absolute/owner/e424-lexical/lexical.safe.json \
  --lexical-data /absolute/owner/e424-lexical/lexical-rank.private.npz \
  --lexical-pin 322c24c60fcefeb7495238c8e95403dd6ddfcc0ccb747918fc98901ad2fbc158 \
  --output /absolute/owner/e427-aggregate-v1.safe.json
```

The dense, lexical, selection and projection pins are cross-checked with the immutable aggregate. The source loader confirms all pair identities and report components. The sole further blind carrier pass projects candidate kind. No per-row records or evidence leave custody, and no model predictions, execution programs or answer labels are needed.

## Main output fields

- `twin_joint_transition_frozen_cosine_to_true` gives exact old-by-new counts for each shared fitted seed, ordered as neither, R-only, C-only, and both.
- `twin_joint_change_decomposition` distinguishes which diagnostic bits account for changes in the joint numerator.
- `twin_full_panel` gives unit-equal margins and rates plus paired uncertainty over the original report and fitted-seed groupings. Fields ending in `_pp` are fraction differences times 100, including those derived from unit normalized margins.
- `twin_exclusive_comparison_census` gives stored-score signs and ties by candidate type pair. Each Cartesian comparison is a count. Repeated comparisons from a twin carry no separate cluster inference.
- `twins_within_query_paired_type_sensitivity` conditions on the fixed twins containing both same-type and cross-type comparisons, and contrasts their within-twin win fractions with shared clusters/seeds.
- `twin_endpoint_cutoff_frozen_cosine_to_true` counts exact changes in which nonrelevant roles alone would block complete retrieval. Both-complete, strict and joint remain distinct metrics on the original twin unit.
- `type_only_control_exact_numerators` includes ordinal-stable pure type scores and checks the exact zero strict numerator. BM25 and the learned type-calibrated control appear alongside all other frozen E424 arms.

The blocker categories use frozen scores and would change only when deleting particular competing rows. The results can distinguish sufficient obstructions in this cohort. They leave causal attribution to the learning mechanism open.
