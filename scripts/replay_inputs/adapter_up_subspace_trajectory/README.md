# Run the checkpoint-only adapter up-span audit

[Prospective comparison and decision rule](PROTOCOL.md)

The worker reuses `registered_fits` and `load_state` from the original `live_operator_shape.py`. Put that file and the original `fit_probe_layout.py` on `PYTHONPATH`. The worker independently pins the exact inherited loader and imports it only after checking its source bytes. The inherited loader checks the second helper and immutable fit authority, plus the complete original training/checkpoint roster. Use Python 3.11 with CPU PyTorch and NumPy. Local generated checks used PyTorch 2.10.0. The historical HPG operator workflow used PyTorch 2.8.0.

~~~sh
export PYTHONPATH="$OPERATOR_SOURCE_DIR:$FIT_LAYOUT_SOURCE_DIR"
python -BWerror fixture_up_subspace_trajectory.py
python -B up_subspace_trajectory.py \
  --work "$ORIGINAL_FIT_DIRECTORY" \
  --fit-authority "$FIT_AUTHORITY_JSON" \
  --protocol PROTOCOL.md \
  --protocol-sha256 3a202bcd7fbba0f70dc3db4db81e31e08ef81e80a86d068729f270614d6fb764 \
  --out "$NEW_OWNER_OUTPUT_DIR/up-subspace.safe.json"
~~~

The known fit root is the same one used by the archived operator-shape worker. It must expose exactly the expected input filenames, `training.json`, six `train-SEED-ARM.json` receipts, and the 24 `adapter-SEED-ARM-AGE.pt` checkpoints. The script does not scan other entries. `OPERATOR_SOURCE_DIR` is KAM `scripts/replay_inputs/live_operator_shape`; `FIT_LAYOUT_SOURCE_DIR` and its `fit-authority.json` are under `scripts/replay_inputs/live_token_fit_loss`. Only the derived summary JSON and its printed SHA leave the worker. A changed input, rank stop, or numerical identity failure leaves the new output path absent. The output cannot replace an existing file.

The four site entries contain 36 within-fit age pairs, 12 same-age arm pairs, and 24 same-age fit-pair comparisons per representation per site. Each also has 24 same-checkpoint stored/BF16 comparisons. This gives 672 pair comparisons in the complete fixed report. The primary is `primary.stored_fp32` and the sensitivity estimate is `primary.rounded_bf16`. The full audit should fit in a modest CPU allocation because it reads each checkpoint once and retains the bases for only one site at a time. Do not open a backbone, article tape, archived prediction file, or fresh source for this geometry-only test.

The generated fixtures cover known spectra and explicit dense-projector parity, the BF16 recast rank guard, hidden-coordinate metamorphism, fixed role completeness, positive/negative/mixed primary decisions, and 24 invented saved checkpoints through the original state loader. The test fixtures contain no actual checkpoint weights. Do not report generated summaries as measurements of the trained arms.
