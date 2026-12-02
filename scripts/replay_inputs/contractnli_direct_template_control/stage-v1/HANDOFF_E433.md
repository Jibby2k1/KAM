# E433 direct template comparator

Use the exact E430 native numeric/lexical and opaque training label bundles. E433 reads the original sealed E430 selection receipt SHA-256 `c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247`. The E430 source manifest and configuration are carried byte-for-byte. E433 can authenticate the E430 rank receipt without reading its candidate scores. The E433 output is a separate blind supplement.

## Fit

```text
python3.11 -B stage_e433.py fit --stage-sha256 STAGE --device cuda --output OUT_FIT
  --parent-e430-selection E430_SELECTION_SAFE_JSON
  --parent-e430-selection-sha256 E430_SELECTION_SHA
  --fit-bundle FIT_NUMERIC --fit-token-pin FIT_TOKEN --fit-encoding-pin FIT_E5
  --fit-lexical FIT_LEXICAL --fit-lexical-pin FIT_LEXICAL_PIN
  --fit-labels FIT_LABELS --fit-labels-pin TRAIN_SOURCE_PIN
  --tuning-bundle TUNE_NUMERIC --tuning-token-pin TUNE_TOKEN --tuning-encoding-pin TUNE_E5
  --tuning-lexical TUNE_LEXICAL --tuning-lexical-pin TUNE_LEXICAL_PIN
  --tuning-labels TUNE_LABELS --tuning-labels-pin TRAIN_SOURCE_PIN
```

All E430 role flags keep their original ABI. Exact same input bindings as the parent selection are required. Supply one visible NVIDIA RTX PRO 6000 Blackwell Server Edition with PyTorch 2.8.0+cu128 for the original-runtime comparison. Explicit `--device cpu` uses a separately documented portable runtime. A CPU clock cannot be compared directly with the parent RTX timing. The runtime flag is recorded at fit and at scoring.

The five registered E430 seeds, 3,530 original native train-internal questions, all candidates, full matching tape hashes and selected E430 rate/age are checked. Each direct ridge path runs the original 256-step tape and retains the inherited age checkpoint. This is 15 runs and 3,840 actual optimizer updates. The selection receipt records each run's synchronized full and selected-age fit clocks, tuning candidate metrics, original parent **total suite** fit clock and scope, inherited selected prefix exposure, 17 known-template coefficient rows and the selected ridge. It also records aggregate feature displacement and bounded independent FP64 gradients at the selected weights. These diagnostic norms provide no convergence certificate.

`OUT_FIT` contains `selection.safe.json`, private `template-keys.private.npz` and five private beta checkpoint files. Each checkpoint has the sole FP32 `beta` matrix with shape `17×384`. The private template NPZ stores the exact canonical SHA-256 key bytes in sorted row order. Required keys derive from full deduplicated E430 token rows, including special positions. All checkpoints and internal selection logic verify before E433 can access a held bundle.

## Blind rank

```text
python3.11 -B stage_e433.py rank --stage-sha256 STAGE --device cuda --output OUT_RANK
  --parent-e430-selection E430_SELECTION_SAFE_JSON
  --parent-e430-selection-sha256 E430_SELECTION_SHA
  --selection-dir OUT_FIT --selection-sha256 E433_SELECTION_SHA
  --parent-e430-rank-receipt EXACT_E430_RANK_SAFE_JSON --parent-e430-rank-sha256 E430_RANK_PIN
  --role official-test
  --held-bundle HELD_NUMERIC --held-token-pin HELD_TOKEN --held-encoding-pin HELD_E5
  --held-lexical HELD_LEXICAL --held-lexical-pin HELD_LEXICAL_PIN
```

The optional official-development role uses its own exact original E430 rank receipt. All states, the parent rank receipt identity and native source roles authenticate before any native numeric input. The test bundle must match every original E430 blind token, feature and lexical digest and the same full candidate count. The command sees neither native support targets nor earlier model score arrays. Unknown full-token identities use bit-exact E430 frozen FP64 cosine. Their fallback counts and the per-role temperature invariance flags appear in the safe rank receipt.

`ranking.private.npz` has exact `scores` float64 and `ranked_ordinals` int32 shape `[5,candidates]`, plus `candidate_indptr` int64 length `rows+1`. The score archive preserves known-template native FP32 values losslessly and unknown-template FP64 values exactly. Its only arm is `template_direct`, with the original five seed values in order. Stable original local candidate ordinal breaks ties. The safe rank receipt binds E433 selection, original E430 selection and exact E430 parent rank receipts and records zero gold access. Add this method to the immutable E430 owner inputs by verified role, offset and occurrence equality. Keep original E430 thresholds and decisions unchanged. Report this as known-template evidence annotation localization.

## Generated qualification

`python3.11 -B fixture_e433.py` checks all five paired seeds, deterministic coefficient replay, preexisting q/k factorization equivalence, exact full-token key alignment, FP64 gradient against independent autograd, E430 rate/age exposure identity, unseen exact frozen fallback and stable score order. It rejects changed parent carrier or checkpoint contents. Optional `--device cuda` checks the same generated paths on the original named GPU runtime. The source stage contains no native outcome or asset.
