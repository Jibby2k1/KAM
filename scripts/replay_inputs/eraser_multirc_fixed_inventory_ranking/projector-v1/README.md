# E437 · MultiRC source rejoin and E5 handoff

[The frozen prospect](PROSPECTIVE_E437.md) preserves the E435 role and source decisions. This bundle contains source and a generated fixture. The exact withheld data remains with its authorized owner.

The primary source-test floor remains missed with 79 components and 158 endpoints. Publisher validation is a separate 54-component, 108-endpoint role. The registered pooled 133-component view is descriptive and is formed only downstream from the distinct role outputs if used. Fit contains 2,466 clean questions in 297 train components, and internal tuning contains 779 questions in 95 other train components.

## Reproduce the generated checks

Use Python 3.11, NumPy and Tokenizers with the pinned E419 tokenizer.

```bash
shasum -a 256 -c E437_STAGE.sha256
python -B fixture_e437.py --tokenizer /absolute/e5/tokenizer.json
```

The fixture matches `GENERATED_E437.safe.json`. It confirms duplicate sentence occurrences retain their original ordinals, answer options never enter the neutral carrier, held twins share exact candidate vectors, and original E419 reader routines accept every generated binary role. No model load is needed for this check.

## Owner source rejoin

The stage pin is the SHA-256 of `E437_STAGE.sha256`. The source step replays the original E435 census exactly before materialization. The transport has already completed, so reuse its verified owner archive and count receipt. Supply a fresh output directory and a purpose-generated 32-byte owner-only nonce. The nonce's SHA-256 binds opaque identities across the paired artifacts.

```bash
python -B handoff_e437.py project \
  --stage-sha256 "$E437_STAGE_PIN" \
  --archive /absolute/owner/multirc.tar.gz \
  --e435-census /absolute/owner/e435-multirc-source-census-v3.safe.json \
  --owner-nonce /absolute/owner/e437-nonce.private \
  --owner-nonce-sha256 "$E437_NONCE_PIN" \
  --output /absolute/owner/e437-projection
```

The program prints the safe handoff SHA-256. The raw owner archive, nonce and all outputs remain in approved research custody.

- `blind-roles/ROLE/reader.private.json` holds one original ordered sentence inventory and original question list per private opaque document ID. No options or labels appear.
- `support-roles/ROLE/role-labels.private.jsonl` holds exactly ordinal, component and support_ordinals plus a separate safe receipt. The synthetic ordinal is the flattened question in reader order.
- `twin-roles/ROLE/role-twins.private.json` exists only for each separate held role. It binds both query ordinals to one opaque document/component and original candidate width.
- `handoff.safe.json` contains only counts and commitments.

## Separate blind tokenization and optional encoding

Run `tokens` for each of `fit`, `tuning`, `official-development` and `official-test` into a distinct output directory. This process needs only the chosen role's neutral file, safe handoff and exact E5 tokenizer.

```bash
python -B handoff_e437.py tokens \
  --stage-sha256 "$E437_STAGE_PIN" --role official-test \
  --handoff /absolute/owner/e437-projection/handoff.safe.json \
  --handoff-sha256 "$E437_HANDOFF_PIN" \
  --blind /absolute/owner/e437-projection/blind-roles/official-test/reader.private.json \
  --tokenizer /absolute/e5/tokenizer.json \
  --output /absolute/owner/e437-tokens-official-test
```

The program prints that role's token receipt SHA-256. The token folder contains exactly `tokens.private.npz` and `token-receipt.safe.json`. True support ledgers and twin joins must stay in the owner-side evaluator role. E419 expects exactly the token payload and receipt below, the pinned local checkpoint assets and no network service.

```bash
python -B e419/embed_finqa_e5.py \
  --assets /absolute/e5 \
  --tokens /absolute/owner/e437-tokens-official-test/tokens.private.npz \
  --receipt /absolute/owner/e437-tokens-official-test/token-receipt.safe.json \
  --receipt-sha256 "$E437_TOKEN_RECEIPT_PIN" --device cuda \
  --output /absolute/owner/e437-e5-official-test
```

This last command is the downstream encoder interface only. No encoder, model fitting or rank results are included in this bundle.
