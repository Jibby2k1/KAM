# ContractNLI centered evidence-span projector

This source-only stage fixes the original ContractNLI candidate inventory for each same-document entailment twin. All publisher spans remain in occurrence order. Each E5 passage sees the tagged original target span and one exact original neighbor on either side where present. Empty or whitespace-only targets retain their candidate slots. Deduplication shares token-array storage without merging any candidate occurrence. The separate lexical control scores only each exact original target span against the author hypothesis.

The unchanged E419 encoder ABI, frozen model file identities and long-input policy are in `e419/`. The generated fixture executes the actual pinned E419 numeric admission without loading its model. It also checks independent training projection, exact native safe role commitments, whitespace, Unicode offsets, exact-target BM25 alignment and a sequence longer than one physical E5 chunk. Native candidate token lengths and model results require an owner run.

## Source-only check

Run `PYTHON=/path/to/python3.11 ./check.sh` with Python 3.11 and NumPy installed. The check compares all package SHA256 hashes and the exact generated aggregate. For actual E5 tokenization, use the Rust `tokenizers` Python binding and the tokenizer file matching `e419/E5_LOCK.json`.

## Owner-local preparation

For each command choose a new output path. Prepare a regular 32-byte owner-only file (mode `0600`) for `NONCE`, and use the same file for the independent training replay. `TRAIN_JSON` is the verified original decoded publisher training JSON. `TRAIN_ROLES` is a fresh owner-only directory and `TRAIN_VERIFY` a fresh verification filename. Invoke from the package root.

```sh
python3.11 -B owner_train_e430.py --train "$TRAIN_JSON" --nonce "$NONCE" --output "$TRAIN_ROLES"
python3.11 -B owner_train_e430.py --train "$TRAIN_JSON" --nonce "$NONCE" \
  --compare "$TRAIN_ROLES" --output "$TRAIN_VERIFY"
```

Capture the first command’s SHA256 as `TRAIN_SHA` and the second as `TRAIN_VERIFY_SHA`. Both receipts bind the same exact official training source and prior count verifier. The fit and tuning native annotations stay in `owner-keys/fit-supports.private.jsonl` and `owner-keys/tuning-supports.private.jsonl`. The output JSONL ABI is `{ordinal,component,support_ordinals}`, where ordinals refer to original spans in that row’s unmodified inventory. `train-source.safe.json` and the independent verifier’s role dictionaries carry the attested `owner_support_sha256` hashes and count geometry.

```sh
python3.11 -B project_tokens_e430.py --role fit --source "$TRAIN_ROLES" --verifier "$TRAIN_VERIFY" \
  --training-source-sha256 "$TRAIN_SHA" --training-verifier-sha256 "$TRAIN_VERIFY_SHA" \
  --tokenizer "$TOKENIZER" --output "$FIT_TOK"
python3.11 -B project_tokens_e430.py --role official-test --source "$TEST_SOURCE" \
  --verifier "$TEST_VERIFY" --tokenizer "$TOKENIZER" --output "$HELD_TOK"
```

Use `tuning` and `official-development` for the remaining roles. The publisher `TEST_SOURCE` and development source directory each contain the exact previously verified `aggregate.safe.json` and owner-local `reader.private.json`. Set `TEST_VERIFY` and its development analogue to the independent safe projection receipts. Native role commitments are fixed in the projector. Token output has `tokens.private.npz`, `token-receipt.safe.json` and `offsets.owner-private.json`. The numeric file and receipt are the only required candidate inputs to the separately authorized encoding stage. Raw text, owner offsets and support keys remain in owner custody.

```sh
python3.11 -B lexical_e430.py --role official-test --source "$TEST_SOURCE" --verifier "$TEST_VERIFY" \
  --tokens "$HELD_TOK/tokens.private.npz" --token-receipt "$HELD_TOK/token-receipt.safe.json" \
  --token-receipt-sha256 "$HELD_TOK_SHA" --output "$HELD_LEX"
```

`HELD_TOK_SHA` is the SHA256 printed by the held token command. Fit and tuning lexical runs require both training hashes as above. The result `lexical.private.npz` stores a flat float64 `scores` vector and int64 `candidate_indptr`; ranks use the stable original candidate order on ties. `lexical-receipt.safe.json` binds exact source, tokenizer output and score bytes. Both stages check the original candidate occurrence partition, and the lexical stage opens no support key.
