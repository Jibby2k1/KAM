# E265 matched K1 and widened dot graph replay

Extract the stage archive into a fresh owner-only stage folder, and create a separate owner-only output parent. Submit the frozen three-slot array with at most two concurrent L4 tasks. The wrapper sets that array by default.

    sbatch --array=0-2%2 "$STAGE/e265_graph.sbatch" "$STAGE" "$OUTPUT_PARENT" "$E265_STAGE_SHA256"

Each slot runs the two widths and seals its own terminal. The run folder is OUTPUT_PARENT/run-JOBID-SLOT. Collect the terminal, associated aggregate or stop file, and recorded SHA-256 values. Feed the three verified terminals to the independent CPU verifier under the same PyTorch module.

    PYTHONPATH="$STAGE:$STAGE/scripts" python -B "$STAGE/verify_e265.py" \
      --terminal "$T0" "$S0" --terminal "$T1" "$S1" --terminal "$T2" "$S2" --output "$COMBINED"

The combined receipt releases graph timing only when every K1 numerical check passes. It reports practical stock-to-fixed savings separately from the remaining widened-dot gap. The [prospective protocol](PROSPECTIVE_E265.md) freezes the exact checks and phase clocks.

The generated local fixture exercises all four models at both sequence widths on CPU with seven updates per width. It detects a deliberately perturbed K1 gradient and regenerates six full tapes for the synthetic combined receipt, including a stopped-seed timing-release check.
