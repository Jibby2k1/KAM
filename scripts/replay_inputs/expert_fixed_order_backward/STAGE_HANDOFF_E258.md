# E258 generated fixed-order expert backward handoff

Extract the stage archive into a fresh owner-only directory. Create a separate existing owner-only output parent. Request one L4 under UF DSI and pass the stage manifest pin.

    sbatch "$STAGE/e258_gpu.sbatch" "$STAGE" "$OUTPUT_PARENT" "$E258_STAGE_SHA256"

The wrapper verifies the complete source archive. The Python runner independently verifies 159 original E006 source hashes and the frozen preceding context. It builds two-layer K1 models and text-free synthetic inputs in memory. The run-specific result is aggregate.json on complete receipt, or stop.json on failure. The compiled Triton cache also stays in the dedicated output parent. The worker records the installed Triton version and actual compiled kernel PTX digest on success.

The supplied generated CPU fixture exercises the exact serial reference, the autograd boundary, stock repeats, signed-zero and subnormal checks, and seven matched model and optimizer updates in both precisions at batch 4 and width 48. CUDA compilation, CUDA graph fidelity and speed remain the L4 worker's checks.

    PYTHONPATH="$STAGE:$STAGE/scripts" python -B "$STAGE/readiness_e258.py" \
      --local --output "$FRESH_CPU_CHECK"

The controls, input geometry, scope and exact stop rule are frozen in [the prospective protocol](PROSPECTIVE_E258.md).
