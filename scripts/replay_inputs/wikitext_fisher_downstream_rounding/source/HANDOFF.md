# Running E262 on HPG

The bounded precision diagnostic uses the exact E257 B16 row order, query coordinates and directions on three original final `key-first` states. It accepts only the original `development-windows.u8` and its frozen E249 source receipt. Reuse the same two path arguments from successful E257 job 53767684. The original model tree and the exact fit/release/timing receipts already live on HPG and are fixed in the stage. Use a fresh output and log directory.

```sh
sbatch --parsable "$STAGE/e262_probe.sbatch" "$STAGE" "$E262_STAGE_SHA" \
  "$NEW_OUTPUT" "$E249_SOURCE_RECEIPT" "$E249_DEVELOPMENT_WINDOWS"
```

`E262_STAGE_SHA` is the independently checked SHA-256 of `E262_STAGE.sha256`. The scheduler reserves one UF DSI L4 for at most 12 minutes. A generated B16 experiment runs before the development file opens. Read `generated-admission.json` first. It reports whether exact BF16 endpoint and no-op checks, generated finite-difference and adjoint controls, right-side causal isolation, and the resource projection passed. An unsupported Torch forward AD operation or a numerical mismatch is recorded here and blocks the native input read. Since CPU and actual HPG kernels differ, the generated HPG receipt is required even after the CPU fixture.

`aggregate.json` is safe for readback after checking the scheduler result. It contains grouped means over 16 reused articles and 16 query sites, three original parameter/file pin audits, exact old full-development replay status, fixed-radii Fisher and KL arithmetic, and per-seed precision classifications. FP32 replaces operations in the same frozen model and changes the numerical residual trajectory. Results diagnose the two-scale estimator; quality claims require independent held data and a separate protocol.
