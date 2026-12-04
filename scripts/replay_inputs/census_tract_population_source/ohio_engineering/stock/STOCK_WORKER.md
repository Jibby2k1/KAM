# Blind Ohio stock worker

This is a generated-fixture-validated worker for the exact [Ohio engineering prospect](../PROSPECT.md). It runs the untouched archived Llama reader and consumes the complete blind 864-view token wire. It does not open any label, geometry, Census archive or raw source. The externally authenticated safe role issuance provides source provenance, selected geometry and the worker-wire commitment. Keep its owner orientation in a physically separate custody directory. This worker does not submit a job.

The older WikiSQL triad worker's compact three-row projection can supply menu scores, but it cannot provide unrestricted argmax. The new worker reuses the exact archived WikiSQL singleton B1 stock helper instead. Supply the original KAM `scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py` (SHA `5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4`). The worker calls its model-byte authentication, untouched model loader and full-vocabulary B1 read unchanged. It separately verifies the A/B/C token convention and forces the Flash SDPA backend. The model root is the same as the NQ runtime, `/blue/bala1s/$USER/kam_llama3_factorial_v1`. Current constants require one HPG RTX PRO 6000, Torch `2.8.0+cu128` and CUDA `12.8`, FP32 precision `highest` and TF32 disabled. The deployment shell should authenticate all staged source files before starting the worker. No role-index reconstruction from public metadata occurs in this job.

Use the root-issued protected `worker/wire.private.json` and separate `issuance.safe.json` SHA pins. The safe issuance and this worker use the same prospect SHA `0264d6b14b01ea2291465f62991078a91eac9603e8502025d37042906726d89a`. The parent directory for `--output-dir` must be owner-only. The wire and per-view output preserve the already frozen shuffled order. The two canaries use the first shortest and last longest wire rows. They remain distinct even when all rows share the same width, and each is repeated once. Compare all 256,512 FP32-promoted full-vocabulary score words before writing a receipt. No score-driven early stop occurs other than fidelity or technical failures.

~~~sh
python -BWerror census_ohio_stock.py \
  --wire "$BLIND_WIRE" --wire-sha256 "$BLIND_WIRE_SHA" \
  --issuance "$SAFE_ISSUANCE" --issuance-sha256 "$ISSUANCE_SHA" \
  --protocol "$OHIO_PROSPECT" --protocol-sha256 0264d6b14b01ea2291465f62991078a91eac9603e8502025d37042906726d89a \
  --stage-manifest "$STOCK_SOURCE_MANIFEST" --stage-sha256 "$STOCK_SOURCE_SHA" \
  --native-helper "$PINNED_WIKISQL_STOCK_HELPER" --model-root "$ARCHIVED_LLAMA_ROOT" \
  --output-dir "$NEW_WORKER_OUTPUT_DIR"
~~~

Outputs are `stock-scores.private.json` with native score rows `{id,choice_logits,top1_token_id}`, in wire order, and `stock-worker.safe.json` with identical control metadata and the private tape SHA instead of `records`. `choice_logits` are the exact float32 promotions of the three native BF16 output words. The unrestricted argmax uses all 128,256 native scores and chooses the lowest token index on tied maxima. It is not inferred from the three menu logits. The two distinct study slugs are `kam-census-ohio-blind-stock-worker-results-v1` and `kam-census-ohio-blind-stock-worker-safe-v1`; `phase` is `blind_stock` in both. No score array, prompt word or owner orientation appears in the safe receipt. Filename and digest are the only stdout payload.

The CPU mock fixture loads the pinned helper source without loading models. It tests an 864-row invented wire, signed BF16-word promotion and full-vocabulary repeats including non-menu drift, preservation of order and ties, no owner orientation in inputs, frozen source pins and exact output receipt binding.

~~~sh
python -BWerror fixture_census_ohio_stock.py --native-helper "$PINNED_WIKISQL_STOCK_HELPER" --protocol "$OHIO_PROSPECT"
~~~
