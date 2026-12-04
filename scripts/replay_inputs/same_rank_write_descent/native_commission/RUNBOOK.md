# Stage the native generated-only commissioning checks

The [prospect](PROSPECT.md) freezes one old fit and one block. The worker is staged but has not executed on CUDA. The CPU fixture uses an invented reader and the actual published route and coefficient modules. It also exercises the original checkpoint state loader with an invented file at the production adapter dimensions. No production weights, language corpus or real example is needed for the fixture.

From the scratch package, put these KAM paths on `PYTHONPATH`: the root, `scripts`, `scripts/replay_inputs/same_rank_write_descent`, `scripts/replay_inputs/live_operator_shape`, and `scripts/replay_inputs/live_token_fit_loss`. The CPU environment must provide PyTorch, Transformers and the existing route imports. Local verification used Python 3.11 at `/Users/jibby2k1/micromamba/envs/neurobench-caiman-1.13.1/bin/python3.11` plus `/private/tmp/kam-dec01/drop-scalar-benchmark-prospective/pydeps` on `PYTHONPATH`. The actual device run must use the archived single RTX runtime, with its exact version and native stock model bytes. The operator helper validates the fixed training receipts and only the appointed fit snapshot is loaded.

~~~sh
python -BWerror fixture_native_rank_commission.py
python -BWerror native_rank_commission.py \
  --phase small \
  --native-helper "$PINNED_WIKISQL_SINGLETON_RUN_STOCK" \
  --model-root "$ARCHIVED_LLAMA_ROOT" --fit-work "$ARCHIVED_LIVE_TOKEN_FIT_ROOT" \
  --fit-authority "$PINNED_FIT_AUTHORITY" --protocol PROSPECT.md \
  --protocol-sha256 cb8eeda3d5c32aec8089de2f04f03b5b1b7a865953e9899d7ee1121175c82249 \
  --out "$FRESH_OUTPUT_DIR/small.safe.json"
~~~

The native-helper path is the historical `scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py` source with SHA `5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4`. The original model root is `/blue/bala1s/$USER/kam_llama3_factorial_v1`, the fit work is `/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1`, and the archived `fit-authority.json` is from `scripts/replay_inputs/live_token_fit_loss`. Check the complete staged dependency manifest outside the worker. It checks its directly imported mechanism and loader hashes internally, and the trusted stock helper authenticates archived model weights and metadata.

After the small checks pass, the same CLI accepts `--phase 2k --route top4-silu` and `--phase 8k --route top4-silu`, with a fresh output for each. Substituting `soft-odd` or `top4-odd` chooses its own independently recorded canary. Run each 2K lane before its corresponding 8K lane. Long phases take one SGD step and keep identical native parity gates. The complete emitted aggregate contains only technical generated summaries and hashes. A runtime or memory failure leaves no successful receipt and supplies no task-performance evidence.

At 8K, the original top-four route still forms exact full score and mask arrays. Dense score materialization is approximately 1 GiB for the principal four-head FP32 score tensor alone. New buffers, copies and mask intermediates add memory. Half the frozen decoder nevertheless participates in activation backward, so its gradients with respect to inputs require saved states even while its weights receive no gradients. Scoring only the final vocabulary row avoids another context-length-times-vocabulary memory term. The SGD path differentiates the archived native casts and operators using the framework's backward definition. It does not claim the lattice-valued BF16 map has a classical derivative. Report when a finite FP32 update changes the represented BF16 weight but leaves the final BF16 scores unchanged, or when the issued weight itself stays at stock.
