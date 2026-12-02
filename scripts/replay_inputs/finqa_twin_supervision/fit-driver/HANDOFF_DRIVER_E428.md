# E428 matched twin fit and blind ranking

The E428 driver verifies both complete pinned ancestor source manifests in addition to its own manifest. The shape, features, seeds, optimizer and tape use the byte-identical E424 trainer implementation. E428 fit accepts only the original disjoint internal train roles, the qualified numeric twin receipts, and the archived E424 internal selection. The source prospect remains unchanged.

## Runtime and admission

The approved parent E424 selection receipt is SHA-256 `3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8`. Its true branch selected learning rate .01 and age 256, in B32 batches. Use one visible NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.8.0+cu128, and the original E424 CUDA environment. For every seed the emitted receipt records the hardware, runtime and exact tape evidence. Blind ranking checks that the complete recorded runtime stamp matches before opening its input.

The only qualified numeric train pair receipts are these.

| Role | Pairs | Components | Directed comparisons | Receipt SHA-256 |
|---|---:|---:|---:|---|
| Fit | 384 | 271 | 1,072 | `f8e66ef60d1d9563677bf4bb0d58d184eb1f515a13b11658efe9a31fe2848645` |
| Tuning | 60 | 46 | 168 | `76e71448aaaf3b78e08fec67da1eb6a55e86750bf22bfce394cbe1bbd8187a9a` |

Each role's exact six-file numeric bundle and opaque label receipt stay unchanged from E424. Pair JSONL is admitted only from the separate mode-0600, receipt-backed role directory. The driver checks structural identity, candidate types, exact frozen-cosine matches and all three admitted census counts again.

Run `python fixture_driver_e428.py` for the generated CPU qualification. Optional `--device cuda` runs the same generated check on one visible GPU. The fixture needs no native source or archive. It generates and verifies its own independent E424 selection with all five seeds, uses a four-file blind role with no key, and tests both completed and stopped seals through the rank ingress.

## Fit

Use canonical absolute paths and a fresh output under an existing owner directory.

```text
python fit_e428.py --driver-sha256 DRIVER --device cuda --output FRESH_FIT
  --parent-selection-dir E424_DIR --parent-selection-sha256 E424_SELECTION
  --fit-bundle FIT --fit-token-receipt-sha256 FIT_TOKEN --fit-encoding-sha256 FIT_ENC
  --fit-label-receipt-sha256 FIT_LABEL --fit-twins-dir FIT_TWINS --fit-twins-sha256 FIT_TWIN_PIN
  --tuning-bundle TUNE --tuning-token-receipt-sha256 TUNE_TOKEN --tuning-encoding-sha256 TUNE_ENC
  --tuning-label-receipt-sha256 TUNE_LABEL --tuning-twins-dir TUNE_TWINS --tuning-twins-sha256 TUNE_TWIN_PIN
```

The driver authenticates the full original E424 selection but re-trains only the five selected NLL runs. Before any auxiliary update, it matches all five E424 selected U/V states bitwise, including signed zero. It also matches tuning logits bitwise against a separately instantiated model loaded from the archived weights and matches all three selected tuning metrics exactly against the archive. It authenticates the full original tapes and reuses the selected update prefixes. A bitwise or tuning mismatch leaves no E428 selection and stops progression.

Each of the eight objective–λ branches then uses the same five seeds, base objective, pair-coordinate packets and E424 update tapes. At the frozen 256-step age this fits 40 auxiliary runs and five baseline replays, totaling 11,520 parameter updates across all fits. A single seed has 8,154 query exposures. The native role canary itself uses no extra exposures. The selection receipt records all pair and query exposure counts, the replay flags, objective and source bindings, complete tuning grid, and the selected shared λ if the guard admits one.

The final SHA-256 printed is for `selection.safe.json`. Only `status=selected` with all 15 private checkpoint NPZs is rankable. A frozen guard failure writes `status=stopped-no-eligible-auxiliary-weight`, `chosen_lambda=null` and no states. Keep that receipt as the terminal E428 event.

## Blind official-development score

Use a separate invocation only after a selected E428 fit closes.

```text
python rank_e428.py --driver-sha256 DRIVER --device cuda --output FRESH_RANK
  --selection-dir FRESH_FIT --selection-sha256 E428_SELECTION
  --dev-bundle EXACT_BLIND_DEV --dev-token-receipt-sha256 DEV_TOKEN --dev-encoding-sha256 DEV_ENC
```

All 15 checkpoints, selection criteria, ancestry and runtime pass before any held artifact read. The ingress accepts exactly the existing four-file E419 official-development bundle. Original candidate order is retained on all 883 questions and 26,834 positions. The author test and all owner targets are outside the CLI.

`rank.safe.json` fields are `study`, `role`, `protocol_sha256`, `driver_sha256`, `selection_sha256`, `parent_selection_sha256`, `token_receipt_sha256`, `encoding_receipt_sha256`, `tokens_sha256`, `features_sha256`, `blind_input_sha256`, `source_safe_sha256`, `rows`, `candidates`, `arms`, `ranking_sha256`, and `native_gold_opened`. The study is `kam-finqa-matched-twin-loss-e428-v1`. The role is `official-development`. Each exact arm record is `{arm,seed}`. The numeric score NPZ has `scores` float32 and `ranked_ordinals` int32 with shape 15 × 26,834, plus `candidate_indptr` int64 length 884. The method-major order is `nll_only`, `genuine_twin`, `matched_background`, each with seeds 424013, 424031, 424043, 424057 and 424069. Rank slices contain local ordinal order, with original ordinal as the tie rule.

The source owner may apply the separately registered E428 grading rule after verifying the sealed arrays. The original official test source qualification failed, so this stage supports the already evaluated native development source as a follow-up.
