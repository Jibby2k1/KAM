# E447 finite-decoder source replay

No native file is needed for the generated replay. Use Python 3.10 or newer and the exact pinned tokenizer files. The archived generated fixture also runs the real PyTorch mask on CPU using synthetic logits.

```sh
shasum -a 256 -c E447_GRAMMAR.sha256
python3 -B fixture_grammar_e447.py --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --verify-cpu-mask | cmp - GENERATED_GRAMMAR_E447.safe.json
```

The fixture checks the frozen source's renderer constants, actual tokenizer vocabulary, independently computed BPE eligibility over every prefix of a 37-string grammar, both numeric scanners on generated probes, grouping and exact parent grammar acceptance. Omit `--verify-cpu-mask` to run the CPU lexical and byte checks without PyTorch. The fixture then records that the mask check was skipped.

## Owner-local preflight

Preflight takes only the original mode-0600 E434 reader JSONL and the two exact tokenizer files. It emits only count aggregates and returns their SHA-256. Outputs must be canonical absolute paths that do not exist.

```sh
python3 -B run_grammar_e447.py --mode preflight --stage-sha256 "$E447_GRAMMAR_STAGE_SHA" \
  --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --blind-input "$E434_BLIND_INPUT" --output "$NEW_E447_COVERAGE"
```

## Optional physical runner

The same command in `--mode run` needs `--preflight-sha256`, `--model-receipt` and `--model-receipt-sha256` as extra arguments. The output instead names a fresh directory for two private files. Inference replays exact preflight bytes, checks the physical runtime and full model receipt, rebuilds all grammar menus from the unchanged carrier, and requires the model's tokenizer to reproduce the exact prompt tokens. It writes `predictions.private.jsonl` with the original four field names and a separate E447 `predictions.safe.json`. Each completion has validated canonical text, a token count that includes the forced end-of-turn token, and the `eos` stop reason. Both files are mode 0600. No source key or owner-grade entry point is present.

The generated qualification does not exercise a physical model, Transformers generation, native prompt census or author metric. Those scopes require their own execution receipts.
