# E214 staged inference and separate custody grader

The version-pinned source bundle contains the unchanged E200 grader and inference stage, the prospective E214 thresholds and controls, and the new inference and custody code. Verify `E214_STAGE.sha256`, `E200_GRADER.sha256`, `E200_STAGE.sha256`, `E190_STAGE.sha256` and `INHERITED_E180.sha256` after extracting. The GPU runner accepts the registered E200 Llama model root and exact blinded E190 inference wire only. Use a new private output parent. Keep the role map and the E200 private records in the custody phase.

```bash
sbatch --chdir="$stage" --output="$work/slurm-%j.out" \
  "$stage/e214_layerwise.sbatch" "$stage" "$model" "$blind" "$work" \
  "$stage_sha" "$measurement_sha" "$lock_sha" "$fixture_sha"
```

The GPU stage performs the hook-vs-no-hook raw-logit test on all ten generated modes and all three model configurations. Generated full-suite B8 elapsed and memory admission governs access to the already frozen 256-row blind wire. Inference seals three files of private per-word scalar summaries and the paired original NLL and greedy rows. The inference stage has no role-map option. Activate grading only after complete inference. Keep the score-seal digest as `E214_SEAL_SHA`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3.11 -B grade_layerwise.py \
  --e200-run "$E200_PRIVATE_COMPLETE" --run "$E214_PRIVATE_COMPLETE" \
  --seal "$E214_SEAL_SHA" --roles "$E180_ROLES_PRIVATE" --output "$NEW_AGGREGATE"
```

The grader binds both score seals and reads the three exact historical files, the three new private files and the timing admissions. It tests all 7,680 word NLL encodings and greedy rows before opening the semantic orientation sidecar. If parity fails, the only output is aggregate mismatch counts. On success, return the aggregate-only report. No target hidden vectors, individual hidden traces, native vocabulary scores or source records belong in an exported result. This measurement uses the same positions and checkpoints as the exploratory E200 cohort and makes no depth-causality claim.

For CPU fixture replay, use a Python 3.11 environment with NumPy, PyTorch, Transformers 5.14 and the same KAM library import path as E200. From an unpacked source directory, run `python3.11 -B fixture_layerwise.py new-generated-receipt.json`. The fixture creates its own BF16 tiny Llama and reads only the pinned source metadata and its generated examples.
