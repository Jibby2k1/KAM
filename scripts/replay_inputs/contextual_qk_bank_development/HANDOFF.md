# E301 contextual Q/K geometry crossed with a persistent learned bank

This source-only stage runs the frozen protocol in `PROSPECTIVE_E301.md` and numeric lock `LOCK_E301.json`. `generated-checks.json` is the local CPU source/custody fixture. `generated-cpu-canary.json` verifies FP32 identity on six arms, five seeds and both physical widths and is not permission to fit. The standalone archived ModernDecoder and memory source come from the prior E290 stage, with the public rotary helper byte-copied separately. No model downloads or natural data are needed.

## Matched computation and data

The original base feed-forward GEMMs keep exactly their shared weight/shape layout. The conventional branch computes an extra 11 SwiGLU channels from the same FF normalized input and applies a separately computed zero-initialized output projection without a second output bias. Its sum is `(state + original_FF) + extra_FF`. The bank model adds the learned sparse residual after the same original FF update, with a bank query equal to that residual state. Every projection branch uses its own rank-four map from stock projected coordinates with fixed initially zero outward matrix. The next operations are FP32 per-head L2 normalization, rotary rotation in FP32, casting to the actual projected precision, then causal SDPA with fixed `scale=sqrt(8)`. These settings match the initial function and full parameter count across all map arms within each decoder. Across decoders the stored total is 26,108 versus 26,066, a 0.161% gap. The attention value projection follows the common original path.

On GPU the training path uses FP32 stored weights, BF16 forward autocast and forced Flash SDPA. FP32 math independently checks parity at both widths. The forward autocast scope ends before backward, with cache disabled, so a prior step's rounded weights cannot be reused after a parameter update. The deterministic fused AdamW settings and complete source tape are identical across arms within each fit seed. Timing excludes source preparation, checkpoint I/O, development, allocator reset, and geometry probes. CUDA event time, elapsed wall clocks and reserved/allocated peaks are distinct. Same measured wall comparisons use observed age brackets and never interpolate a score.

The fit schedule comprises 97 complete 21-update epochs and an 11-update tail. Each complete epoch exposes all 84 ordered fit pairs twice. The tail exposes all 84 once with four fixed ordered edges repeated once. Each update presents eight complete eight-row groups. Every full role wire is independently parsed and fingerprinted. Each development width contains 384 paired groups. Held novel and held familiar have 768 and 756 groups per width under independently seeded contexts. The registered novel role changes directed query order. The fit contains all 66 unordered alias pairs, and all 24 novel directed pairs occur reversed in fit. For the equality readout in particular, this does not test unseen unordered alias composition.

One requested value is replaced in the held target control with the locked mask token. The sham masks the nearest nonrequested value, with smaller original position breaking a tie. Exact distance matching is impossible for distinct physical positions before one prediction point. The source receipt therefore reports observed token-distance offsets. Both interventions preserve length, geometry, and the query suffix. Query-only keeps the same physical length and replaces the entire prefix with the mask. An intervention distribution of mask tokens differs from training. The held clamp directly zeroes the learned-bank residual at both layers. These are mechanistic diagnostics and do not identify language behaviour.

## Launch sequence on HPG

Extract the source-only archive to a fresh absolute `STAGE` and create a fresh absolute `WORK`, both under authorized non-Bala storage. Use registered one-L4 UF DSI jobs with at most two simultaneous fit tasks and no Bala reservation. The root stage authorization pins the outward `E301_STAGE.sha256` digest. Wait for `COMPLETED 0:0` separately at each phase and record each output digest before using it as the next phase's input.

```sh
MANIFEST=<exact E301_STAGE.sha256 file digest>
CANARY="$WORK/generated-l4-canary.json"
sbatch "$STAGE/e301_canary.sbatch" "$STAGE" "$MANIFEST" "$CANARY"
# After exact CUDA parity and the submitted resource gate pass:
CANARY_PIN=$(sha256sum "$CANARY" | cut -d ' ' -f 1)
sbatch "$STAGE/e301_fit.sbatch" "$STAGE" "$MANIFEST" "$WORK" "$CANARY" "$CANARY_PIN"
# After all 30 fit terminals are complete:
DEV="$WORK/development-release.json"
sbatch "$STAGE/e301_development.sbatch" "$STAGE" "$MANIFEST" "$WORK" "$CANARY" "$CANARY_PIN" "$DEV"
# Only after development decision.held_release is true:
DEV_PIN=$(sha256sum "$DEV" | cut -d ' ' -f 1)
sbatch "$STAGE/e301_held.sbatch" "$STAGE" "$MANIFEST" "$WORK" "$CANARY" "$CANARY_PIN" "$DEV" "$DEV_PIN" "$WORK/held-aggregate.json"
```

The actual generated L4 readiness gate requires raw all-token logits equal in FP32 and BF16 across every matched arm at both widths, nonzero audited optimizer updates, and an individually timed worst-arm fit projection below 520 seconds and 6 GiB peak allocator budget. The GPU fit has a 650-second in-process cap and 12-minute Slurm maximum. The host reducer authenticates 30 completed row receipts and all 180 checkpoint files. Only the fixed final age supplies competence and held weights. Advancement requires both accuracy thresholds for both designated map arms of both decoders on at least four of the same five seeds. An independent measured L4 held-resource projection must fit within the separate 15-minute cap. The held driver verifies all release hashes again before making any held panels.

Held reports standard task accuracy/NLL, strict complete quartets, clock and resource receipts, matched target/sham and bank-clamp effects, and the frozen width-80 novel paired both-SiLU-minus-affine gates. Interactions and other dimensions remain descriptive. The bootstrap resamples common source quartets and paired fit-seed rows with 8,192 crossed draws. Archive only the safe aggregate receipts, code, and scheduler accounting. The final result excludes per-row data and per-arm checkpoints.
