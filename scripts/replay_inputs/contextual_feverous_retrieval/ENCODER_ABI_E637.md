# E637 keyless frozen E5 worker

The worker binds the E636 prospect `ad3f19047e6b56857e93e518b352642c6307c2fa719077c2cd4b9219806a12ac`, E635 safe partition, the exact independent blind projection receipt and text-source receipt commitment, the assembled source manifest, and the inherited E419 encoder source and model lock. E419's pinned RTX PyTorch version, model assets, masked FP32 mean pooling, FP64 norm reduction and FP32 normalized features are retained. E637 uses fixed B32 rather than the earlier variable batch planner. The worker records the installed Transformers, tokenizers and NumPy versions. The explicit FP64 coordinate-order dot defines the E637 cosine. The prior variable-batch execution and other downstream dot kernels have no claimed bit equivalence.

## Token and score wire

The externally pinned `token-wire.safe.json` names the exact keyless `token-wire.private.npz`. Its nine arrays are `tokens:<i4`, `token_indptr:<i8`, `query_ref:<i4`, `bare_ref:<i4`, `true_ref:<i4`, `sham_ref:<i4`, `sham_from:<i4`, `candidate_indptr:<i8`, and `request_ids:|S64`. Sequence rows are global exact token atoms. Every bank retains its original physical candidate order. For every bank, `sham_from` is a complete original-ordinal permutation and `true_ref[base+sham_from]` equals `sham_ref` exactly. The worker recomputes moved counts and the original logical token total across query, bare and true. It checks sorted unique opaque request IDs, active role prefixes, complete scope and exact arrays. The ordered token stream commitment includes each row's two-byte length prefixed to its raw little-endian token IDs. A separately derived pass checks the ordered commitment before and after native numerical evaluation.

Every active token atom is encoded once in the primary schedule. Use the smallest E419 width bucket enclosing it, with B32 in ascending width and atom order. Final partial batches use a generated two-token dummy that cannot equal an admitted atom. The generated admission checks exact repeats, order reversal, duplicate equality and distinguishability. A separate generated alternate-width check permits a max difference of `3e-5` in normalized vectors. Native equality claims refer to the chosen canonical width and fixed B32 only. The first primary batch at each occupied width is rerun in its identical geometry as a technical repeat. The first eight opaque requests receive an independent scalar score replay across all three arms. True and sham scores use the same complete multiset and exact source-ordinal permutation. The compact return contains only scoring arrays, no embeddings.

The initial safe timing receipt is `e5-admission.safe.json`. It records the worst synchronized generated B32 time at each occupied width. The projection applies 1.25 to elapsed setup, primary and technical replay workloads at these width-specific rates, a generated score-work estimate, and eight fixed seconds for scoring setup and sealing. All executed padded slots include generated and technical repeats for the 48M ceiling. The app wall is enforced independently throughout. A complete score receipt binds the admission SHA, elapsed application time and actual executed counts. Any rejected run writes a typed safe stop if its output path was created.

`e5-scores.private.npz` exact members are `scores:<f8[3,N]`, `candidate_indptr:<i8[527]`, and `request_ids:|S64[526]`. Score axis order is `bare,true,sham`. The externally published safe receipt for this bundle is named `e5-scores.safe.json`; reading local scores for grading still requires the owner's separate protocol and pins.

## Owner-authorized physical command

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B encode_e637.py \
  --assets "$pinned_e5_assets" --e419-source "$e419_encoder_source" \
  --tokens "$blind_dir/token-wire.private.npz" --receipt "$blind_dir/token-wire.safe.json" \
  --stage-manifest "$assembled_manifest" --stage-sha256 "$assembled_sha" \
  --receipt-sha256 "$token_receipt_sha" --source-text-receipt-sha256 "$text_receipt_sha" \
  --output "$fresh_score_dir"
```

The assembled manifest must include this module and its sibling `E5_LOCK.json`. The worker emits the complete `e5-scores.safe.json` SHA only on successful completion.

## Generated replay

```sh
shasum -a 256 -c E637_ENCODER.sha256
python3 -B fixture_encode_e637.py > /tmp/e637-encoder-generated-replay.json
cmp encode-generated.safe.json /tmp/e637-encoder-generated-replay.json
```

The generated replay uses a deterministic synthetic forward function. It covers 526 requests, all ten widths, exact bit replay and 13 corrupted-input or admission failures. Native inputs, actual model inference and physical timing are outside this fixture.
