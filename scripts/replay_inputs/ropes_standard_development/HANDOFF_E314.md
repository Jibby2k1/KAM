# E314 standard ROPES development benchmark handoff

`PROSPECTIVE_E314.md` freezes the official development denominator, the one short-answer prompt, the inherited seven checkpoint configuration, exact author scoring and the protected sensitivity. The present package contains code and generated fixture receipts only. No native role packet or completion was created. The original E311 archive remained the source authority. The local receipt verifies that the author scorer and an independent implementation match on eight generated units, the scored practice bundle requires all seven model terminals, gold changes do not affect blind reader inputs, and native tokenization and the unequal-size component bootstrap were checked independently.

## Source-only custodian phase

Use only already-approved exact E311 archive/source assets and the registered HPG Llama tokenizer, or the matching local tokenizer archive. Build native roles in an owner-only destination. Only `inference/` belongs in the model-side role. Keep `scorer/gold.json` in the scorer custody separately. There are no test data operations. `source-receipt.json` carries whole-file hashes and a label-free length histogram. It binds 51 full source components and the 447-row seven-component restricted scope derived again from the exact E311 graph.

```sh
python3.11 -B materialize_e314.py --archive "$ROPES_ARCHIVE" --sciq "$SCIQ_ARCHIVE" \
  --openbook "$OPENBOOK_PROJECTION" --eqasc "$EQASC_DEV" \
  --tokenizer "$EXACT_LLAMA_TOKENIZER_DIR" --output "$PRIVATE_CUSTODY"
```

`materialize_e314.py` uses Transformers 5.14.0 and tokenizers 0.22.2. Its encoder prompt honors the original role and fields. No author gold or component memberships are present in blind wire rows. Source-clean denotes exact scoped author-train and named cross-source exclusions, not verified pretraining independence.

## HPG inference after authorization

The same seven BF16/SDPA checkpoints were previously sealed by E144. Use the existing read-only model root `/blue/bala1s/rvalle1/kam_llama3_factorial_v1` with its exact base and adapters and the existing PyTorch 2.8.0 environment. An archived identity pin does not establish current HPG path presence. The source archive stage has its own manifest, per-slot generated timing and parity, and 20-minute physical budget. The RTX PRO 6000 array uses `joel.harley` account with at most two concurrent tasks. No Bala reservation is requested. Both path arguments should already exist. The model-side inference packet must visibly consist of only `source-receipt.json` and `blind-wire.json`.

```sh
sbatch "$STAGE/e314_ropes.sbatch" "$STAGE" "$STAGE_MANIFEST_PIN" \
  "$PRIVATE_INFERENCE_ROOT" "$SOURCE_RECEIPT_PIN" "$WORK" "$MODEL_ROOT"
```

Each task verifies model/adapter/tokenizer commitments and actual EOS IDs. It runs generated heterogeneous B8 vs singleton and repeated B8 continuation canaries and checks actual cached positional handling. Forced 64-token timing on the measured widest native shape uses generated token rows only. A generated parity or resource miss produces a no-selection stop. The stage uses exact native sorted B8 and reorders predictions to original ordinals. Peak memory and native elapsed times are measured separately for each checkpoint. All seven terminal archives must report completion for grading.

## Authorized CPU grading

Give the scorer the immutable upstream [author evaluator file](https://raw.githubusercontent.com/allenai/contrast-sets/e2b87316ba7b30093bc9ffbc340e6550cab79f67/ropes/evaluate_contrast_set.py), exactly 6,442 bytes, SHA-256 `defc2b6fd711bf00e8757d38f516ab553d930322565bb6449e8ea9ffb9465a97`. The source-only package carries its verified revision/blob identity and the independently implemented check. The grader verifies the author file and all blind outputs before reading the scorer-only role. The function calls the author ordinary dataset-level evaluation for every model and both prespecified scopes and independently checks per-item metrics. [Author scorer source](https://github.com/allenai/contrast-sets/blob/e2b87316ba7b30093bc9ffbc340e6550cab79f67/ropes/evaluate_contrast_set.py).

```sh
python3.11 -B grade_e314.py --source "$INFERENCE_SOURCE_RECEIPT" --source-pin "$SOURCE_RECEIPT_PIN" \
  --work "$WORK" --gold "$SCORER_GOLD" --author "$EXACT_AUTHOR_SCORER" --output "$AGGREGATE"
```

Retain `AGGREGATE`, source/manifest hashes and safe scheduler and generated admissions. The raw prediction files stay in authorized scorer custody. Report percentages and the crossed paired full-panel contrasts, with source-clean leave-one-component sensitivity alongside. The fixture command is `python3.11 -B fixture_e314.py --author "$EXACT_AUTHOR_SCORER" --tokenizer "$EXACT_LLAMA_TOKENIZER_DIR"`; it uses generated cases and the original tokenizer, and loads no model.
