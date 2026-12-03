# E580 and E581 · ConditionalQA frozen-score transfer

Run locally with Python 3.11, NumPy and threadpoolctl from an approved owner-only directory. Generated validation also uses tokenizers and the already pinned public E5 tokenizer. No native data, encoder weights, fit weights, scores or labels are bundled. The source matches E572's rendered full-bank display and E574's fixed original development and project-held original author-training roles. Read the prospective protocol for scope, scoring and the interpretation gate.

## Verify before owner use

```sh
shasum -a 256 -c E580_E581_STAGE.sha256
python3 -B fixture_e580_e581.py \
  --e572-stage "$EXACT_E572_STAGE" --tokenizer "$EXACT_E419_TOKENIZER" \
  --e495-stage "$EXACT_E495_STAGE" --e451-source "$EXACT_E451_LEXICAL_SOURCE_DIR" \
  | cmp - GENERATED.safe.json
```

The fixture uses generated normalized features and matrices with the original numerical shapes. It verifies complete mock role counts, compares the exact original FP64 scoring kernel on compatible banks, tests short-bank stable ranks and exact ties, and independently recomputes the original lexical and dev hybrid calibration. A bad calibration stops before held artifact access. Corrupted blind ranks stop before the owner gold path.

## Four owner-only commands

The input configurations are private JSON with exactly the keys below. All paths are canonical and absolute. Every output is a fresh folder under an owner-only directory. Run each command under its own external 15-minute watchdog. Each successful command prints the corresponding completion receipt SHA-256. Files needed by the next phase are identified by those digests.

1. `python3 -B score_e580.py --phase calibration --stage-sha256 "$STAGE_PIN" --config "$DEV_RANK_CONFIG" --output "$DEV_RANK_DIR"`
2. `python3 -B grade_e581.py --phase calibration --stage-sha256 "$STAGE_PIN" --config "$DEV_GRADE_CONFIG" --output "$CALIBRATION_DIR"`
3. `python3 -B score_e580.py --phase held --stage-sha256 "$STAGE_PIN" --config "$HELD_RANK_CONFIG" --output "$HELD_RANK_DIR"`
4. `python3 -B grade_e581.py --phase held --stage-sha256 "$STAGE_PIN" --config "$HELD_GRADE_CONFIG" --output "$HELD_GRADE_DIR"`

The calibration and held rank configs share `handoff` (exact role handoff safe JSON), `handoff_sha256`, `materializer_stage_sha256`, `blind` (E572 or E582 blind-reader directory), `encoding` (directory with E419 features and receipt), and `encoding_sha256`. Only the held rank config adds `calibration` (path to calibration.safe.json), `calibration_sha256`, `e495_stage` (frozen public source directory), and `fit` (approved owner-only historical fit directory).

The calibration and held grade configs share `handoff`, `handoff_sha256`, `materializer_stage_sha256`, `rank` (the role's rank output directory), `rank_sha256`, and `gold` (path to the role's owner-only grading key). Only the held grade config adds the two calibration fields above. Rank configurations contain zero gold paths. The owner phase authenticates all score bytes and stable lists before the supplied gold key is read.

Use E582's exact development-stage hash. Its E572-shaped handoff has the E566 role selection and E570 combined lineage commitments with zero selected dev shared-component pairs and zero selected cross-role components. Held uses exact E572 stage c1931b64099a48917592f8afa0d21efbc07c64895060609f8faf94b8aad0f388. The E495 fit directory needs only the owner-approved selection.safe.json (5a31d150eb9266c57a3946071caf9644c1986c4a73bedfb4a817977cf380e2c0) and matrices.private.npz (6357f46238f992bc244acbdb59672267bd53ac4d48676be6a7ac0786e377fd78). The original E495 verification admits the full fit certificate and never reads the separate fit projectors. Neither config accepts an archive of source text or labels alongside the matrices. If these fitted weights are unavailable under current permissions, the held scoring comparison stops.

## Outputs and interpretation

- Both rank directories contain owner-only ranking.private.npz and rank.safe.json. Scores are FP64 arm-by-flat-occurrence, ordinal ranks int32, occurrence pointers int64, candidate references int32, and opaque request handles uint8. There are no support or pair arrays.
- Calibration writes only calibration.safe.json with the frozen nine-weight grid and chosen weight. Changes to the materializer, official dev role or arithmetic invalidate the replay.
- Held grade writes only aggregate.safe.json. It reports paired directional correctness separately from raw strict reversal and from support coverage. Short banks use min(k,width). Every pair has both endpoints, at the denominator fixed in the source receipts. Intervals are conditional on the frozen E495 model and draw whole components in committed owner-key order.
- The numeric files are content and remain owner-only. Source ancestry through ShARC's historical GOV.UK documents, publisher scenario parentage, and broad prior model exposure do not admit a general overlap-free claim. Oracle capacity and the original E451 learned factors are separate studies.
