# E481 source-only admission replay

This stage audits all originally eligible endpoints inside the original 383 MASH-QA components represented in the E450 tuning cohort. It requires the exact archived source and parent receipts already used by E450, E461, E466, and E476. It uses owner-local CPU, NumPy, PyTorch for the inherited imports, and the original pinned E5 `tokenizer.json` through `tokenizers`. No model is instantiated or loaded. The entire archive is hashed for authenticity and only the literal full `_train` ZIP member is decompressed. Annotation objects are decoded only for groups authenticated as original tuning. The command takes no assessment input or model results.

Verify the distributed archive pin and stage manifest first. No native archives, model files, role rows or owner keys travel with this package. Existing parent source roots must be available under their original names for manifest verification. The owner can execute with the already validated Python and tokenizer environment.

```sh
shasum -a 256 -c E481_STAGE.sha256
python3 -B capacity_e481.py \
  --stage-sha256 "$E481_STAGE_PIN" \
  --parents /absolute/owner/prior-parent-root \
  --e476-stage /absolute/owner/mashqa_shared_mass_wrapper_e476 \
  --e476-stop /absolute/owner/original-e476-stop/provision.safe.json \
  --e466-stage /absolute/owner/mashqa_unused_train_assessment_e466/stage-v1 \
  --archive /absolute/owner/official-mashqa.zip \
  --e450-handoff /absolute/owner/old-e450-release/handoff.safe.json \
  --owner-nonce /absolute/owner/old-e450-nonce.private \
  --e461-receipt /absolute/owner/old-e461-release/projection.safe.json \
  --e461-membership /absolute/owner/old-e461-release/owner-private/pure-train-members.private.jsonl \
  --e448-graph /absolute/owner/source-before-annotation.safe.json \
  --e448-capacity /absolute/owner/capacity.safe.json \
  --tokenizer /absolute/owner/pinned-e5/tokenizer.json \
  --output /absolute/owner/new-e481-source-capacity
```

The E450 handoff must be adjacent to the original `support-roles/fit` and `support-roles/tuning` folders. Only their exact previously committed E450 role receipts and support ledgers are used for the historical fit/tune identity join. The E461 input is only the earlier pure-train membership and safe receipt. The E461 assessment schedule is unnecessary. Absolute paths and the original owner-only file modes are required by the parent contracts. A failure authenticating the original stopped receipt, matched capped inventory, or source identities exits before writing. A valid source-capacity pass or miss writes only `capacity.safe.json`, and returns its SHA-256. The decision requires at least 64 qualifying components in the exact old tuning group set, and never authorizes training directly.

## Generated verification

```sh
python3 -B fixture_e481.py \
  --parents /absolute/owner/prior-parent-root \
  --e476-stage /absolute/owner/mashqa_shared_mass_wrapper_e476 \
  --e466-stage /absolute/owner/mashqa_unused_train_assessment_e466/stage-v1 \
  --tokenizer /absolute/owner/pinned-e5/tokenizer.json > fixture-replay.json
cmp fixture-replay.json GENERATED_E481.safe.json
```

The generated fixture checks no unauthorized JSON annotation object reaches decoding, the role join rejects substitution/reuse, the old cap initially verifies against both blind and support bytes, the expansion introduces eligible cases, and both source admission outcomes behave as registered. The fixture uses the actual hash-pinned E5 tokenizer on invented text.

## Future fit bridge scope

A positive capacity receipt is one source admission input to a separately frozen E481 training stage. Authenticate the exact old E476 negative by its own SHA and the exact positive E481 receipt by a new SHA. Reproduce the original E476 fit-only eligible component count 235 and each prior fit coordinate, normalized and support commitment. Reauthenticate both original E451 numeric train and tuning roles and the original true-arm rate/age. Feed only the rederived original fit target weights into the unchanged E476 training core and original 1,000-endpoint tuning metrics. A separately scoped expanded diagnostic may run with its own later declared role receipts. Do not mark the old E476 receipt admitted or pass it to its rejecting fit command. The new wrapper would consume both independently authenticated historical receipts and record that the original tuning report scope stays fixed, with no tuning-based rate, age, seed or criterion change. Assess the complete original E466 blind cohort only after all 15 new states seal under the previously fixed thresholds.
