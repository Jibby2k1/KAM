# E255 independent CPU grade stage

Use a fresh owner-only remote source directory for the archive contents and a separate existing owner-only output parent. The CPU-only worker uses the existing E209 custody root under the Bala storage path and a UF DSI CPU allocation. Pass the already verified E248 CPU aggregate and the exact independently recorded terminal paths and SHA-256 values for all three GPU arms.

    sbatch "$STAGE/e255_grade.sbatch" "$STAGE" "$OUTPUT_PARENT" "$E255_STAGE_SHA256" \
      --e248-summary "$E248_SUMMARY" "$E248_SUMMARY_SHA256" \
      --terminal "$E248_T0" "$E248_T0_SHA256" \
      --terminal "$E248_T1" "$E248_T1_SHA256" \
      --terminal "$E248_T2" "$E248_T2_SHA256"

The original calibration run path defaults to result-calibration/calibration-53749040 inside the registered E209 custody root. If the same exact sealed run uses a different directory, append an absolute calibration-run argument within that root. The worker checks the calibration run's terminal and score manifest regardless of path. Held inference is the exact result-held/held-53750769 directory, with the established E209 scorer role and original offset artifacts at their prior paths.

The worker emits a pre-role admission receipt with the three-entry E248 terminal index, score and offset commitments, and replayed work-unit census. If all validations and the inherited grade readback pass, it emits aggregate.json after grade. A stop receipt identifies the blocked phase. Collect only these aggregate or count-and-digest outputs from the job-specific run directory.

The primary interval, separate NLL and ties, and timing scope are frozen in [the prospective protocol](PROSPECTIVE_E255.md). The local generated check validates the E248 authorization barrier, independent hash, candidate-sign invariance, competing tie paths, equivalence decision, and original seven-arm grade readback. It uses only generated tokens and scores.

    python -B fixture_e255.py --output /path/to/fresh-generated-check.json
    cmp generated-e255-fixture.json /path/to/fresh-generated-check.json
