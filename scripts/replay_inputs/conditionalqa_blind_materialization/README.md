# E572 · Source-locked ConditionalQA owner handoff

This package replays E570 on its pinned original author-training source, with the official development component exclusions unchanged. It materializes exactly 401 pairs and 802 endpoints for later consideration. No scorer or model is loaded. The public source pack carries neither native data nor the products described below. Native source counts and provenance come from the existing E570 public-safe receipt. Native materialization needs separate owner execution.

## Generated replay

Use Python 3.11, NumPy, and tokenizers. The fixture uses the pinned public E5 tokenizer and the two pinned public reader/reference source files. It imports only the serialized numeric read routine and E451 lexical function for generated tests. No model weights are loaded. It checks winner reconstruction, retention of duplicate and blank original slots, identical per-pair banks, a 401/374/802 synthetic denominator, established E419 ABI acceptance and bit-identical generated BM25 from numeric lexical terms. Under a forbidden gold field, the tokenizer subprocess exits before writing blind data. The owner key and complete marker stay absent in that test.

```sh
shasum -a 256 -c E572_STAGE.sha256
python3 -B fixture_e572.py \
  --e570-source "$EXACT_E570_STAGE" --e566-source "$EXACT_E566_STAGE" \
  --tokenizer "$EXACT_E419_TOKENIZER" --encoding-source "$PINNED_E419_EMBED_SOURCE" \
  --lexical-source "$PINNED_E451_INHERITED_LEXICAL_SOURCE" \
  | cmp - GENERATED_E572.safe.json
```

The encoder source is E419 `embed_finqa_e5.py` SHA-256 `3d93016444e279aeb4e2a6f7d347abf4f7c2606c83a6b131292b51561a70fa3e`. The BM25 reference source is E451's inherited `lexical_e441.py` SHA-256 `5ce5933ee15d2775c984d291bfcf25cbc4b2fb3bc9074cd74c60b727c62c8a87`. The tokenizer receives no lexical dictionary or known model program from the fixture. Any local nonstandard dependency path must be specified before actual launch.

## Owner materialization after custody approval

Reuse exact E570 and E566 inputs from their approved owner directories. Use absolute canonical mode-0600 raw asset and key paths. The stage output parent is owner-only, and the output directory must be new. Use a fresh owner-only nonce per intentionally distinct release. The nonce is for opacity and row order, with fixed membership unchanged.

```sh
umask 077
python3 -c 'import secrets,sys; open(sys.argv[1],"xb").write(secrets.token_bytes(32))' "$FRESH_OWNER_RELEASE_KEY"
E572_KEY_SHA=$(shasum -a 256 "$FRESH_OWNER_RELEASE_KEY" | cut -d ' ' -f1)
python3 -B materialize_e572.py --stage-sha256 "$E572_STAGE_PIN" \
  --e570-source "$EXACT_E570_STAGE" --e570-safe "$EXACT_E570_SOURCE_SAFE" \
  --e566-source "$EXACT_E566_STAGE" --e566-safe "$EXACT_E566_DEV_SAFE" \
  --original-train-questions "$EXISTING_OWNER_ORIGINAL_TRAIN" \
  --development-exclusion-questions "$EXISTING_OWNER_DEV" \
  --shared-document-carrier "$EXISTING_OWNER_SHARED_DOCS" \
  --owner-release-key "$FRESH_OWNER_RELEASE_KEY" --owner-release-key-sha256 "$E572_KEY_SHA" \
  --release-id "$UNIQUE_NONIDENTIFYING_RELEASE_ID" --tokenizer "$EXACT_E419_TOKENIZER" \
  --output "$FRESH_OWNER_RELEASE_DIRECTORY"
```

The command prints just the safe handoff SHA-256. Reserve the final `handoff.safe.json` as the completion marker. The anonymous reader tokenization pipe is always local. Partial outputs remain private and have no complete receipt. Reauthenticate the three numerical files, the blind receipt and the exact source scope before a later blind encoder reads them. A future grade authenticates complete ranks before checking the independent owner key.

- `blind-reader/tokens.private.npz` and `token-receipt.safe.json` match the original E419 ragged integer carrier contract. The same type-0 source-text candidates maintain every original bank position, including empty and duplicate occurrences.
- `blind-reader/request-index.private.npz` has only `request_ids: uint8[N,32]` in the same global endpoint order. No pair rows, raw IDs or support-specific fields appear in the blind role.
- `blind-reader/lexical-terms.private.npz` carries three pairs of integer sequence or occurrence maps. Query words are `query_word_indptr` and `query_words`. Deduplicated lexical passage sequences are `candidate_word_sequence_indptr` and `candidate_words`. Original occurrence maps are `candidate_word_reference` and `candidate_indptr`. Assemble the BM25 candidate list after expansion in original ordinal order. The local dictionary is never retained.
- `owner-grading/gold.private.json` binds the exact blind receipt and both request and token digests. Its owner-only pairs map two ordinals to the separate exact support sets. The per-pair bank width and strong/nonadjacent/different-section shapes remain with the scorekeeper. Pair IDs also serve as one-pair-per-component analysis groups.

## Scope of any later compute

Token IDs and lexical integers are source-derived content. All files above remain owner-local under E572. The existing offline E419 encoder can run on owner-local CPU with its pinned intfloat E5 FP32 checkpoint and no raw transfer. Every later top-k list uses exactly `min(k, bank_width)` candidates. The handoff separately counts complete banks below five. Use the final aggregate width and occurrence census to size that run and authenticate local checkpoint and runtime canaries before scoring. HPG is an option only if separate scope and authorization establish the matching approved data custody in place. This stage does not authorize transfer of token arrays, lexical content, text, publisher IDs, labels, raw outputs or other protected artifacts.

Keep ConditionalQA attribution and the publisher’s CC BY-SA 4.0 and academic-use scope with this replay. The ranking comparison remains prospective. Its frozen MASH scorer and cosine/lexical controls, transfer policy, seed pairing and decision thresholds need a separate lock before any model output. E570 reports no lineage-looking optional source field. It does not establish absence or complete scenario-parentage. The ConditionalQA authors attest historical GOV.UK corpus overlap with ShARC, and exact ShARC and broader prior KAM lineage scans are unresolved. [Source protocol](PROSPECTIVE_E572.md) · [Input locks](SOURCE_LOCK_E572.json)
