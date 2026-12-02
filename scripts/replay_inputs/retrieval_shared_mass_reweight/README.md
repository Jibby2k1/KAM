# E474 shared-positive mass reweighting

The treatment changes weight on existing positive support positions. It keeps the full candidate bank, inference score, rank-16 parameterization and train-derived model settings. For each admitted fit twin, let `a` and `b` be the original sums of within-query weights on the shared support. Balance assigns `(a+b)/2` to each shared group. Swap assigns the original other endpoint’s mass. All three arms use the original ordinary list loss with equal endpoint weighting. Shared and exclusive groups stay uniform within each endpoint. The exact scalar motivation and its bounds come from E469.

The correction is the signed transfer in shared total mass times the difference between that endpoint’s shared and exclusive mean negative log-probabilities. Its zero-shift value and gradient replay the native mean-positive reductions exactly in the generated FP32 check. Relative to independently assembled direct target weights, the generated gradient difference is at most 7.46×10⁻⁹. The six-key controlled slopes are `+1/2`, `−85/96`, and `−109/48` for original, balanced and swapped. Swap itself flips the sign there, which is why it is a matched dose control rather than a pure null.

All 15 generated D384/rank16/B32 cells used identical seed-specific initial state and exact train draw tape across arms. Their three-step schedule tests implementation only. The ordinary query tape can end mid-epoch. In the generated fixture the net balanced shared mass was `0,−1/24,+1/24,−1/12,0` relative to ordinary across the five saved tapes. Swap was exactly twice the difference. The intervention preserves exact shared mass per complete selected twin even when realized endpoint visits differ. The native assessment would report realized differences without moving or retiming any training query.

## Fit-side handoff interface

`proposed(corpus, document_of_query, normalized_sentence_by_occurrence)` accepts original E450 owner-local fit or tuning coordinates and rejects held roles. The document list has an authenticated opaque physical document ID per query. The last array uses 32-byte normalized sentence commitments at every original candidate occurrence. Its local order must agree with the original label and token inventory. A future custodian must derive that map from the original authorized E450 text projection with the exact E448/E450 normalization and verify the all-list occurrence join. The file contains no raw text and should stay in owner custody. The procedure uses structural original support only, with no score or model inputs.

For the `fit` role only, `weights(corpus, chosen_twins)` produces a packed flat common mask and per-query FP32 shift. Derive this plan from `proposed` once. The train batch uses the ordinary E451 `Panel`, dimensions, full candidate coordinates and model. `packed_batch` returns same ordinary inputs plus the shared mask and shift. `reweighted_nll` is the only changed objective call. `exposure` totals exact rational design weights on the visits of any original stock query tape. Evaluation uses the original model scores with a grade-only twin join. No native wrapper or job is present in this package. E466 is a constructed original-training assessment cohort of 772 twins and its source history and independent assessment gate must authenticate before model assessment.

## Replay

Use Python 3.11, NumPy and PyTorch. Verify the source checksums and execute the generated-only fixture. It records the reproducible exact state, geometry, tape and numerical comparison hashes. No source records, native labels, model weights or cluster calls are involved.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c E474_STAGE.sha256
python -B fixture_e474.py > generated-replay.json
cmp GENERATED_E474.safe.json generated-replay.json
```
