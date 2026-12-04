# Blind Ohio three-format stock scoring

The worker applies the [frozen response prospect](../NUMERICAL_RESPONSE_PROSPECT.md) to the exact 864-view Ohio engineering role, in wire order. Both the stock identity and B1 read come from the pinned original `census_ohio_stock.py` and its unchanged WikiSQL singleton helper. Use the same authenticated untouched Llama checkpoint, archived RTX runtime and full native BF16 vocabulary head. All scoring is unpadded, uncached B1 in Flash-only SDPA. The worker neither opens nor requires labels, source records, county membership, or decoded completions. The safe owner issuance must authenticate the blind wire and all-or-none prefill status. The deployment launcher is responsible for verifying the stage manifest entries and exact input pins before running this worker.

~~~sh
python -BWerror response_stock.py \
  --wire "$BLIND_WIRE" --wire-sha256 "$BLIND_WIRE_SHA" \
  --issuance "$SAFE_ISSUANCE" --issuance-sha256 "$SAFE_ISSUANCE_SHA" \
  --protocol "$NUMERICAL_PROSPECT" --protocol-sha256 b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b \
  --stage-manifest "$STOCK_STAGE_MANIFEST" --stage-sha256 "$STOCK_STAGE_SHA" \
  --stock-helper "$PINNED_OHIO_STOCK_PY" --native-helper "$PINNED_WIKISQL_SINGLETON_PY" \
  --model-root "$ARCHIVED_LLAMA_ROOT" --output-dir "$NEW_WORKER_OUTPUT_DIR"
~~~

The worker checks that the exact equal-width 14-token instruction substitutions preserve every remaining user, table, menu and assistant-start token. It checks the prefill adds exactly the two registered tokens after the identical original prompt. `original_abc` reads logits in `32,33,34` order. `answer_prefill_abc` reads logits in `362,426,356` order and is issued for all views or none. These are exact FP32 promotions of full-vocabulary BF16 words. Unrestricted argmax uses the full vocabulary and the lowest ID on ties.

`direct_decimal` stores only the generated suffix token IDs and a terminal kind. Every step replays the fully delivered prefix plus those already emitted words. It uses unrestricted native argmax with no filtering or parsing. EOS `128001` and EOT `128009` are recorded in the suffix and immediately stop the trace as `eos` or `eot`. `token_cap` records exactly ten emissions without either stop token. Syntax and correctness are owner-side checks.

The first shortest and last longest original prompts are distinct blind views even when their widths tie. Score both complete paths twice, independent from the beginning. Compare each 128,256-word FP32-promoted full-vocabulary vector, including all active decimal steps and whichever letter arms were issued. Also compare the response IDs, terminal and output record themselves. No canary scoring payload is released separately. The complete worker tape reuses the first replay once per canary and otherwise preserves the original opaque wire order. `canary_compared_words` is 128,256 times the number of matched full-vector steps over both canaries.

`response-scores.private.json` contains `records`, each `{id, original_abc, [answer_prefill_abc], direct_decimal}`. Both letter members have `{choice_logits,top1_token_id}` and `direct_decimal` has `{generated_token_ids,stop}`. The companion `response-worker.safe.json` has the same technical metadata and `score_tape_sha256` in place of `records`. `phase=blind_response_formats`. The worker writes a new private output directory and prints only the safe receipt filename and digest. It does not submit any jobs.

The generated check uses CPU mock logits and exact inherited source hooks without opening any model or data. Run it with the same two pinned helper sources.

~~~sh
python -BWerror fixture_response_stock.py \
  --stock-helper "$PINNED_OHIO_STOCK_PY" --native-helper "$PINNED_WIKISQL_SINGLETON_PY" \
  --protocol "$NUMERICAL_PROSPECT"
~~~
