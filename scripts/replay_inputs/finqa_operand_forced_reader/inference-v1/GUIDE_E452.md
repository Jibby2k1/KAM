# E452 forced single-program replay

Use exact E447 preflight at SHA-256 `38bf2484a13a89b8798f0d6ade4a87f0a69e9c5d211e13dc1f146ff3aa9362b8` and original model receipt `94da0b0d9549733d577ae5c32eaf89700cd6c22790233ebf45e2746280201843`. The original E434 input and exact tokenizer assets are pinned in the inherited stage. Their original bytes are unchanged. Keep the preflight and input files mode 0600. Run on the same E447 physical runtime. Use a fresh absolute score output directory.

```sh
python3 -B run_e452.py --stage-sha256 "$E452_STAGE_SHA" --blind-input "$E434_BLIND_INPUT" \
  --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --preflight-safe "$E447_PREFLIGHT" --preflight-sha256 38bf2484a13a89b8798f0d6ade4a87f0a69e9c5d211e13dc1f146ff3aa9362b8 \
  --model-receipt "$BACKBONE_RECEIPT" --model-receipt-sha256 94da0b0d9549733d577ae5c32eaf89700cd6c22790233ebf45e2746280201843 \
  --output "$NEW_E452_SCORE_DIRECTORY"
```

Generated replay uses the pinned tokenizer files. The strict replay also uses PyTorch for generated CPU logits and requires no weights or native input.

```sh
shasum -a 256 -c E452_STAGE.sha256
shasum -a 256 -c E447_GRAMMAR.sha256
python3 -B fixture_e452.py --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --verify-cpu-mask | cmp - GENERATED_E452.safe.json
```
