# TimeDial owner-side aggregate grade

The grader preserves all 1,104 original challenge questions. Its primary result is author 2-best accuracy, the fraction whose predicted top two contain both correct option identities. It evaluates four reader outputs and gives two extra pooled views by averaging the canonical logits for each context condition. The mirror is realigned with the fixed half-turn before ranking. Ascending canonical index resolves exact score ties. Both-layout accuracy requires both individual views to be correct under that convention. The stricter tie-free count is separate.

Other results include top-two overlap F1, tie and literal-collision counts, false selections per available distractor rule, per-rule-pair scores, and full-minus-hidden accuracy. Absolute KAM and dot rates weight the three existing checkpoints equally. The comparisons pair KAM and dot at the same seed and score the same questions. The shared 20,000-draw seed-38917 component bootstrap resamples complete connected source proxy components and divides by the actual question count of each draw. The implementation uses NumPy PCG64 with multinomial component multiplicities and linearly interpolated percentile limits. Original DailyDialog parent IDs are absent. The intervals are conditional on the three fixed checkpoint pairs.

The registered positive native comparison needs at least +2 percentage points in full-native KAM minus dot 2-best accuracy, a strictly positive paired 95% lower bound, and at least two favorable seed pairs. The secondary context interaction is the full-minus-hide gap for KAM minus the same gap for dot. Its +2-point threshold is reported independently and jointly with the primary gate. An interval and seed signs are available for this secondary result. These are frozen reader comparisons on the official challenge with a fixed local prompt.

Run locally after the prediction-only seal and all source-staging digests have been authenticated independently. The owner-private directory holds the source projector's custody and grade-key files. The grader does not open the reader wire or the raw author source.

```sh
shasum -a 256 -c E389_GRADE.sha256
python3.11 grade_e389.py \
  --results /owner/readers \
  --reader-receipt /owner/projected/reader-stage/reader-receipt.json \
  --receipt-sha256 READER_RECEIPT_PIN --stage-sha256 READER_STAGE_PIN \
  --seal /owner/prediction-only.safe.json --seal-sha256 PREDICTION_ONLY_PIN \
  --source /owner/projected/source.safe.json --source-receipt-sha256 SOURCE_RECEIPT_PIN \
  --custody /owner/projected/owner-private/custody.private.json --custody-sha256 CUSTODY_PIN \
  --grade-key /owner/projected/owner-private/grade-key.private.json \
  --output /owner/grade.safe.json
```

The grader requires all seven exact terminal files first, then verifies the admission and prediction bytes named in the seal. It verifies source and grade-key commitments before joining scores with the owner key. The output file is new and contains only aggregate results, public-safe source seals and counts. All numeric tests here use generated fixtures.

```sh
python3.11 fixture_grade_e389.py --output check.safe.json
cmp GENERATED_GRADE_E389.safe.json check.safe.json
```
