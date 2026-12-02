# E450 MASH-QA source-only owner handoff

E450 replays the exact E448 literal full-release source geometry before projecting four separate roles. `official-test` keeps all 411 native support twins and `official-development` keeps 401 separate verification twins. The study records conservative release document components rather than certified original article IDs. Literal file names are preserved despite the reversal of the published validation and test counts. Fit and tune have independent train-only component assignment and at most 5,600 and 1,000 endpoints. Whole exact candidate inventories and original free-form question text drive the frozen E419 token stage. Native answer values, support ordinals, per-twin joins, source IDs and title/URL hints stay outside the scorer wire.

Run from the sibling directory containing `mashqa_e450_handoff`, with Python 3.11, NumPy and tokenizers. `$TOKENIZER` is the exact published E5 tokenizer.json. `$EXACT_ZIP` is the mode-0600 publisher archive with the pinned hash. Each output is a fresh absolute path in owner storage. The `E450_STAGE.sha256` SHA-enforced manifest is read before native data. The commands print only the respective safe receipt SHA256.

```sh
python3.11 -B mashqa_e450_handoff/fixture_e450.py --tokenizer "$TOKENIZER"
# An owner-held existing 32-byte mode-0600 nonce may be substituted.
umask 077
python3.11 -c 'import secrets,sys; open(sys.argv[1],"xb").write(secrets.token_bytes(32))' "$OWNER_NONCE"
NONCE_SHA=$(shasum -a 256 "$OWNER_NONCE" | cut -d ' ' -f 1)
STAGE_SHA=$(shasum -a 256 mashqa_e450_handoff/E450_STAGE.sha256 | cut -d ' ' -f 1)
python3.11 -B mashqa_e450_handoff/handoff_e450.py project --stage-sha256 "$STAGE_SHA" \
  --archive "$EXACT_ZIP" --paper-envelope mashqa_full_source_e448/owner-phase-a-v1/aggregate.safe.json \
  --source-graph mashqa_file_roles_e448_v2/owner-audit-v2/source-before-annotation.safe.json \
  --capacity mashqa_file_roles_e448_v2/owner-audit-v2/capacity.safe.json \
  --owner-nonce "$OWNER_NONCE" --owner-nonce-sha256 "$NONCE_SHA" --output "$HANDOFF"
HANDOFF_SHA=$(shasum -a 256 "$HANDOFF/handoff.safe.json" | cut -d ' ' -f 1)
# ROLE is fit, tuning, official-development, or official-test.
python3.11 -B mashqa_e450_handoff/handoff_e450.py tokens --stage-sha256 "$STAGE_SHA" \
  --handoff "$HANDOFF/handoff.safe.json" --handoff-sha256 "$HANDOFF_SHA" \
  --blind "$HANDOFF/blind-roles/$ROLE/reader.private.json" --role "$ROLE" \
  --tokenizer "$TOKENIZER" --output "$TOKENS_OUT"
```

The token process reads the neutral role payload, aggregate handoff receipt and verified tokenizer only. E419 receives the numeric `tokens.private.npz` and `token-receipt.safe.json` using its unchanged passed receipt digest. Original labels and twin structure are under `support-roles` and `twin-roles`. Add `role-strata.private.json` only to the owner evaluator, after label-free predictions seal. `official-development` does not participate in tuning. No model encoding or ranking occurs in this package.
