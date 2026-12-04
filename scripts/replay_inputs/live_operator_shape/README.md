# Reproduce the late operator-shape contrast

This CPU worker uses the 24 registered top-four linear and SiLU adapter checkpoints at updates 64, 128, 192 and 256. It verifies the exact training-only SHA authority, original training protocol, the six matched fit receipts and the stored tensor bytes and identities before using them. It loads no backbone, tokens, held examples or score archive.

Use Python with PyTorch, its NumPy dependency, and the pinned historical helper `fit_probe_layout.py` on the Python path. This is the only repository module needed. It is in the public KAM repo under `scripts/replay_inputs/live_token_fit_loss/`, beside the public `fit-authority.json`. Both files are hash-verified by the worker.

    python -B fixture_live_operator_shape.py

    PYTHONPATH="$FIT_LAYOUT_DIRECTORY" python -B live_operator_shape.py \
      --work "$ORIGINAL_FIT_DIRECTORY" \
      --fit-authority "$FIT_LAYOUT_DIRECTORY/fit-authority.json" \
      --protocol PROTOCOL.md \
      --protocol-sha256 "$FROZEN_PROSPECT_SHA256" \
      --out "$NEW_RESULT_PATH"

The generated test needs PyTorch alone and includes a residual width of 4,096 with rank-64 factors. The separate registered run needs the original `training.json`, six `train-SEED-ARM.json` receipts and the 24 `adapter-SEED-ARM-AGE.pt` files directly under the work directory. The worker checks the exact protocol SHA independently supplied by the caller, writes the result atomically and prints its SHA. A numerical or input admission failure leaves the proposed result path absent.

An archived PyTorch identity can contain a tuple where its paired JSON receipt contains an array. Compare their canonical JSON values, as in the original archive loader. The checkpoint hash, envelope, step and tensor contract stay fixed.

The output includes the exact fit and checkpoint commitments, CPU precision, per-fit/site diagnostics in `fits[].arms.<arm>.sites`, and the fixed paired estimates in `primary.by_fixed_seed`. The fields `late_novel_shape`, `late_normalized_chord` and `late_early_span_component` distinguish exterior motion, total late shape motion and early-span motion. The independent Gram and orthogonality residuals are retained as numeric diagnostics. The primary scalar is `primary.mean_silu_minus_linear`, with `primary.selective_late_shape_departure_supported` holding only at the frozen 0.05 gate and a positive direction in all three fits. The receipt carries scalar diagnostics and lineage only. No parameter tensors or per-example results are exported.

[Projection derivation and Lean audit](formal/DERIVATION.md)
