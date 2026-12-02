# E455 paired-query midpoint diagnostic

E455 uses the original E451 score fields on the same ordered MASH-QA inventory. It checks whether strict reversal is impossible under any per-candidate offset common to the two queries. For the difference `D=s1−s2`, the optimal common-bias worst margin is half of `min D[A]−max D[B]`, where `A` and `B` are the two exclusive annotated support sets. The optimum comes from subtracting each candidate’s score midpoint from both queries. See E454 for the corresponding exact-real guarantee.

The midpoint computation uses both aligned query score fields and uses no answer labels. Its output is an oracle for this paired-input question. The setup does not assume the second query is available in ordinary retrieval. The test uses the complete original 411-component literal `_test` cohort. Literal `_val` is a separate verification role. The package preserves each parent fit, rank and held role seal and opens no new source data.

## Local verification

Use Python 3.11, NumPy and PyTorch. The generated fixture requires no model checkpoint or corpus. It checks a finite common-bias search, exact dyadic order against independent rational arithmetic, strict tie handling, seal mismatch, five failure cases and source feasibility.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
shasum -a 256 -c E455_STAGE.sha256
python -B fixture_e455.py > generated-replay.json
cmp GENERATED_E455.safe.json generated-replay.json
```

## Owner-local stages

Use absolute canonical paths and fresh output folders. `STAGE_SHA` is the SHA-256 of this package’s `E455_STAGE.sha256`. Original `HANDOFF`, `SELECTION` and `RANK` arguments refer to the exact E450 handoff safe file, E451 selection folder and E451 role rank folder under owner custody. The inherited E451 stage pin is frozen internally. The E450 stage pin is `4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1`. Use one role’s original E450 `TOKENS` folder and literal role throughout.

```sh
python -B stage_e455.py blind --role "$ROLE" --stage-sha256 "$STAGE_SHA" \
  --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" --e450-stage-sha256 "$E450_STAGE_SHA" \
  --selection "$SELECTION" --selection-sha256 "$SELECTION_SHA" \
  --rank "$RANK" --rank-sha256 "$RANK_SHA" --tokens "$TOKENS" --output "$MIDPOINT"
```

The command prints the exact `midpoint.safe.json` pin. The companion `midpoint.private.npz` records complete midpoint candidate rankings and descending exact-equality class numbers. Those two private artifacts seal before requesting owner labels. No row or candidate is removed. `HELD_LABELS`, `HELD_TWINS` and `HELD_STRATA` are the separate original E450 owner files or directories for the same role.

```sh
python -B stage_e455.py grade --role "$ROLE" --stage-sha256 "$STAGE_SHA" \
  --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" --e450-stage-sha256 "$E450_STAGE_SHA" \
  --selection "$SELECTION" --selection-sha256 "$SELECTION_SHA" \
  --rank "$RANK" --rank-sha256 "$RANK_SHA" --tokens "$TOKENS" \
  --midpoint "$MIDPOINT" --midpoint-sha256 "$MIDPOINT_SHA" \
  --labels "$HELD_LABELS" --twins "$HELD_TWINS" --strata "$HELD_STRATA" --output "$AGGREGATE_OUT"
```

The only report for publication is `aggregate.safe.json`. It contains scoped counts, margin quantiles, ordinary retrieval and strict/joint rates, and paired bootstrap intervals. Each strict trial is original success, direction wrong (`G<0`), direction tied (`G=0`), or reparable under this oracle (`G>0` and original failure). Reparability is split by exactly zero or negative original limiting margin. All partition signs and rankings are computed from the exact binary64 values. Approximate magnitude quantiles do not determine any category. Source feasibility reports shared union and individual endpoint arity separately.
