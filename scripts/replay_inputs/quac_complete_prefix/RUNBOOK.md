# Run the QuAC source-only preflight

Use Python 3.11 or newer. The two historical directories are the exact existing E515 and E518 source stages. The three linked receipts can be loaded from the repository or from an owner copy with the same bytes. The script authenticates the frozen prospect, both stage manifests, each of their entries, and all three public receipts before opening the separate owner source. Both phases reproduce the six E515 geometry variants and all four E518 policy dictionaries, including their original selection commitments.

Set `quac_repo` to the current public checkout, `quac_e515` and `quac_e518` to the exact extracted historical stages, and `quac_owner` to a private directory for the new safe receipts. Set `quac_source` to the owner copy of author validation `val_v0.2.json`, distributed as `val.private.json` in E515 custody. Keep the original file in place. This operation does no download, reviewer issuance, tokenization, training or inference.

Run the invented-data fixture first. It uses the public historical code and receipts and writes only temporary invented rows.

```sh
python3.11 -B fixture_quac_prefix_preflight.py \
  --e515-stage "$quac_e515" --e518-stage "$quac_e518" \
  --e515-capture "$quac_repo/scripts/replay_inputs/quac_span_capacity/receipts/capture.safe.json" \
  --e515-capacity "$quac_repo/scripts/replay_inputs/quac_span_capacity/receipts/capacity.safe.json" \
  --e518-receipt "$quac_repo/scripts/replay_inputs/quac_common_history/receipts/common-history.safe.json"
```

Phase 1 reports distinct dialogue pairs with identical displayed titles, raw section and complete original question–answer history. Distinct original physical dialogue records have distinct native turn IDs. That establishes the row linkage and leaves author/session identity unverified. Within-source aliases, ordered prior intervals and current questions are checked against both passing literal answers and exact valid alternatives. Repeated in-body lexical matches are descriptive. The old 12-token whitespace-block property appears only as a selected-cohort sensitivity.

```sh
python3.11 -B quac_prefix_preflight.py --phase repeat \
  --protocol "$quac_repo/scripts/replay_inputs/quac_complete_prefix/PROSPECT.md" \
  --protocol-sha256 39599faec560eb3dab4acd41422b25845800d1e7f3996f751746c2f295d072bf \
  --e515-stage "$quac_e515" --e518-stage "$quac_e518" \
  --e515-capture "$quac_repo/scripts/replay_inputs/quac_span_capacity/receipts/capture.safe.json" \
  --e515-capacity "$quac_repo/scripts/replay_inputs/quac_span_capacity/receipts/capacity.safe.json" \
  --e518-receipt "$quac_repo/scripts/replay_inputs/quac_common_history/receipts/common-history.safe.json" \
  --source "$quac_source" --output "$quac_owner/repeat.safe.json"
```

Only a result of `repeat-below-provisional-source-floor` enables phase 2. Record the printed repeat SHA-256 as `quac_repeat_sha` outside the worker. Rerun the same command with `--phase complete-prefix` and the new output and extra gate argument shown below. The fallback independently replays the original repeat counts on the exact same source. It measures the whole common prefix before the earlier question and puts adjacent pairs first in each connected component. The later question's omitted native turns include the earlier target turn. The separate intervening-turn total excludes it.

```sh
--repeat-receipt "$quac_owner/repeat.safe.json" "$quac_repeat_sha" \
--output "$quac_owner/complete-prefix.safe.json"
```

A preliminary count of 200 components enables later source design. It leaves semantic adequacy, project-history exclusions, source masks under the native tokenizer and frozen-reader competence to independent procedures. Outputs contain counts and input/authority commitments. The original source remains in owner custody.
