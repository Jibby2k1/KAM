# E251 single-L4 generated readiness handoff

This stage extends the pinned tiny vector and causal CPU checks with a generated full-size E229 model check. The stage includes the original attention wrapper, E229 source authentication, frozen timing and geometry controls, the generated CPU fixture, and the single-job L4 entry point.

Unpack the stage archive into a fresh owner-only stage directory and create a separate owner-only output parent. Pass the E251 GPU manifest SHA-256 as the final argument.

    sbatch "$STAGE/e251_gpu.sbatch" "$STAGE" "$OUTPUT_PARENT" "$E251_GPU_MANIFEST_SHA256"

The runner authenticates the same readonly E229 history and representation manifest through the inherited absolute cluster paths. It builds fresh random model parameters and byte IDs. Numerical checks cover all three layers at the full 16 by 128 shape. The job writes a six-block timing and readiness aggregate or a generated execution stop receipt in the job-specific output folder. The numerical and timing criteria are frozen in [the GPU protocol](GPU_PROTOCOL_E251.md).

The generated CPU fixture runs the 10M shell at the same batch and sequence dimensions under BF16 autocast with math SDPA. It verifies the wrapper, bitwise identity, signed zeros, original and scalar gradients, geometry, and causal controls. The L4 Flash measurement is separate.
