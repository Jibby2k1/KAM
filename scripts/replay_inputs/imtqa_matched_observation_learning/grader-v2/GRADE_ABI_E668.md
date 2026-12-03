# E668 independent owner grade v2

This package grades the fixed IM-TQA projection and the complete frozen ranker scores. It uses the locked E668 prospect, source projection, train-only fit, independent tune diagnostic and held score receipts. The fit, tune, assessment and owner paths remain role-separated. The grader reads fit/tune role receipts and the authenticated fit state, plus the blind assessment carrier. It never opens the private source crosswalk or fit/tune candidate or supervision contents. The held owner-key loader runs only after the full blind score path passes.

The v2 source stage corrects histogram-key representation in the E666 source-replay comparison. The original source v1 stopped before projection. The grader v2 binds only the corrected source and correspondingly repinned ranker. The grade code, outcome formulas and decision are otherwise unchanged.

### Before the held key

Verify the exact source, ranker and grade manifests. Recheck the original project authorization and admission bindings, role counts, complete original bank widths, stable ordinal ranks, and genuine fitted-arm gates. The fit-state norm and its rounded served coefficients are checked independently on the stored numerical arrays. The same six frozen encoder asset and runtime receipts, including the exact three canaries, bind fit, tune and assessment. The assessment CSR, four full score/rank grids, encoded atom references and baseline anchor are authenticated. The atom index must exhaust the declared full domain and stay identical for recurrent bank requests. Duplicate encoded inputs must have equal candidate scores within a query. The grader validates these commitments without executing the encoder.

### Outcomes

The primary is the equal-table lane interaction on all 74 tables and 152 questions. Each query passes a lane only if its gold score strictly exceeds every original rival. A represented tie loses the lane test and uses original physical ordinal for complete-bank ranking. The exact estimand is (Y_RR − Y_CR) − (Y_RC − Y_CC). Here the first index names the trained rival schedule and the second the held rival lane. A same-row rival differs on the column axis.

Resample all 52 project-dependence components in paired whole-component draws. Canonical first bank order fixes the component order. Each sampled component contributes every table and arm it contains. The draw divides by its actual number of table instances, with a common draw matrix across arms and contrasts. Use PCG64 seed 666119 and 20,000 draws with exact rational 95% linear percentile endpoints. A positive decision needs interaction at least 1/10 and lower endpoint strictly above zero. Absolute anchor and mixed controls, strict both-lane and complete-bank outcomes, margin diagnostics, exact duplicate census, centered held dose and component sensitivity accompany the primary.

The reported scope is one fixed structural carrier and matched rival schedules. No raw rankings, candidate or question text, identities, labels, per-item errors, or owner-only reference metadata is returned.

### Owner replay

```sh
python3.11 -B grader/grade_e668.py \
  --grader-stage-sha256 GRADE_STAGE \
  --source-stage /absolute/E668/source_project_v2 --source-stage-sha256 SOURCE_STAGE \
  --ranker-stage /absolute/E668/ranker-v2 --ranker-stage-sha256 RANKER_STAGE \
  --project-dir /absolute/OWNER_PROJECT --projection-sha256 PROJECTION \
  --fit-dir /absolute/OWNER_FIT --fit-lock-sha256 FIT_LOCK \
  --score-dir /absolute/OWNER_SCORE --rank-sha256 RANK_RECEIPT --compact-sha256 COMPACT \
  --assessment-worker-sha256 BLIND_ROLE --assessment-owner-sha256 OWNER_RECEIPT \
  --output /absolute/OWNER_OUTPUT/assessment.safe.json
```

The output path must be fresh, with an owner-only parent. The invocation emits the safe aggregate digest. A validation stop reports only a bounded code.

### Generated checks

In the assembled study, run `shasum -a 256 -c E668_GRADE_STAGE.sha256` from the grader directory, then `python3.11 -B fixture_grade_e668.py`. The checks use only generated candidate banks and scores. The exact primary is 2 in a crossover fixture and 0 in the no-effect fixture. A separate rational oracle enumerates all draws on unequal clusters. Re-sealed atom/score or ordinal changes and unsealed source or compact input bytes cannot reach the held key. The valid generated receipt path exercises the actual source loader and the ranker's uncompressed writer.
