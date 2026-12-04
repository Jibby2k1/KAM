# Issue the three new Natural Questions learning roles

This selective source renderer requires a separately approved materialization prospect. It consumes the exact completed prefix45 intake aggregate and the three protected pointers committed by that result. No model runs. No answers are decoded as text or published. The same original rendered token arrays, annotated target continuation, and exact within-article donor geometry must reproduce their source commitments before any artifact is released.

## Independent registration

Use canonical compact sorted JSON ending in a newline, and commit its digest independently with the new prospect. Fill the digest placeholders from the completed source release. The registration authorizes only source materialization.

```json
{
  "study": "kam-nq-write-learning-materialization-registration-v1",
  "protocol_sha256": "<materialization prospect>",
  "source_seal_sha256": "<completed source-intake.safe.json>",
  "source_roster_sha256": "<expanded_source_roster_sha256 in intake>",
  "intake_implementation_sha256": "2f913591676c79ec1f3336a7a80a3a07a7f3734d173128ea4e6b890bf046c390",
  "membership_sha256_by_role": {
    "basis": "<basis.private.json>",
    "optimizer": "<optimizer.private.json>",
    "development": "<development.private.json>"
  },
  "role_counts_by_width": {
    "basis": {"2k-4k": 8, "4k-8k": 8},
    "optimizer": {"2k-4k": 16, "4k-8k": 16},
    "development": {"2k-4k": 8, "4k-8k": 8}
  },
  "authorize_training_labels_for": ["basis", "optimizer"],
  "development_orientation_owner_only": true,
  "model_execution_authorized": false,
  "scoring_authorized": false
}
```

## Run in owner custody

Verify the exact code manifest and the authenticated tokenizer and source package manifests before execution. Use the same offline Python 3.11 and PyArrow environment as the intake. The new stage also needs the exact prefix45 intake code and the previously registered `materialize_fresh_spans.py` and `materialize_prefix27_role.py` modules. Put the freshly checked package first on `PYTHONPATH`, then these named dependencies and the same archived source modules used by the intake. Only provide the source directory of ranks 28–45.

```sh
python -BWerror fixture_learning_roles.py
python -BWerror materialize_learning_roles.py \
  --protocol "$MATERIALIZATION_PROTOCOL" --protocol-sha256 "$REGISTERED_PROTOCOL_SHA" \
  --registration "$MATERIALIZATION_REGISTRATION" --registration-sha256 "$REGISTERED_JSON_SHA" \
  --source-seal-dir "$EXACT_COMPLETED_PREFIX45" --source-seal-sha256 "$PREFIX45_SAFE_SHA" \
  --authority "$ORIGINAL_OFFICIAL_REGISTRY" --appended-shards "$NEW_18_SOURCE_SHARDS" \
  --intake-key "$PREFIX45_OWNER_KEY" --tokenizer-root "$LLAMA_TOKENIZER_ROOT" \
  --out "$FRESH_SEPARATE_OWNER_OUTPUT"
```

The exact registration, source seal, implementation, three pointer digests and cross-role pointer/case/component uniqueness are checked before opening any new shard or loading tokenization. Each used compressed source object is verified against its original member digest. Its footer and exact one-based selected ordinals are re-read using the established selective row helper. Row groups may contain other rows. The helper restores only the committed exact ordinals. Each selected row reproduces the original case HMAC, target and view commitments, complete-prompt width, and the half-open source donor ranges. The original graph computation is bound through the authenticated intake and distinct protected component commitments. Source replay needs neither older role manifests nor any ranks ≤27, so it cannot regenerate old component HMACs here. No previous role path exists in this runner's inputs.

The prompt bands are 2049–4096 and 4097–8128 inclusive. A continuation spans at most 32 tokens under the existing source geometry. Therefore any admitted old geometry necessarily satisfies the new exact physical `prompt_width + len(target) - 1 <= 8192` guard. Even the conservative independent maxima give 8159. The source estimates zero declared over-limit cases conditional on exact replay. The materializer checks every actual case, records maximum native length by role and in aggregate, and refuses any partial issuance if a case fails parity or its native bound.

## Wire and role boundary

Both training roles publish separate protected token and range files. The development split has separate `worker/` and `owner/` directories. All files are mode 0600 and directories owner-private. Send only the matching role files to each later stage. The basis and optimizer fit stages have no path to the development owner file in their issued input bundle.

| File | Exact per-case shape |
| --- | --- |
| `basis/tokens.private.json`, `optimizer/tokens.private.json` | `id, width_band, prompt_width, views:{I,S,R}, target` |
| `basis/ranges.private.json`, `optimizer/ranges.private.json` | `id, width_band, prompt_width, receiver, spans:{W,C,D}` |
| `development/worker/tokens.private.json` | `id, width_band, prompt_width, views:[three token arrays]` |
| `development/worker/ranges.private.json` | `id, width_band, prompt_width, receiver, spans:[three half-open ranges]` |
| `development/owner/orientation.private.json` | `id, width_band, prompt_width, view_roles, span_roles, target, target_sha256` |

I is original intact, S is the editorial sham, and R is the witness-removed prompt. W is the exact annotation-designated witness, C is the matched editorial control, and D is the same donor used in both replacements. The original represented words in all prompt arrays are unchanged. Development view order is determined by a protected per-case HMAC under the new protocol digest. Its range order is physical by token coordinate. A future teacher-forced development scorer will need a separately authorized owner-side use of the target continuation. The source renderer never supplies any of its tokens outside of the development owner tape. Documents still naturally reveal information in their prompt content and can reveal differences between views.

All wire envelopes carry the protocol, registration, source seal/roster/registry, intake implementation and role membership digests, the explicit role and the ordered rows. The ranges additionally bind their paired token wire SHA-256. The development orientation binds the token and range files. The safe receipt contains counts, native widths and whole-file hashes only.
