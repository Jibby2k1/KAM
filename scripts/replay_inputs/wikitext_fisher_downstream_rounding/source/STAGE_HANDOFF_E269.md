# E269 three-state downstream precision diagnostic

Extract the source archive into a fresh owner-only stage directory. Use the same authenticated E249 source receipt and original development-window arguments as successful E262 job 53769045. Use a fresh job output directory that does not yet exist and an existing parent for it.

    sbatch --parsable "$STAGE/e269_probe.sbatch" "$STAGE" "$E269_STAGE_SHA256" \
      "$NEW_OUTPUT" "$E249_SOURCE_RECEIPT" "$E249_DEVELOPMENT_WINDOWS"

The wrapper verifies both the E269 stage pin and the original E262 files. It reserves one UF DSI L4 for 12 minutes on the pinned stack. Bring over generated-admission.json, aggregate.json or stop.json, and the corresponding digest as aggregate-only readback. The generated full B16 gate runs before development window bytes open. The selected 16 rows, query sites, model states, tangent bases and signed radii stay identical to E262. The benchmark first exactly replays the native BF16, rounded and unrounded FP32 controls and direct JVP. Read the three mode decisions by direction and jointly with the residual and midpoint fractions described in [the prospective protocol](PROSPECTIVE_E269.md).

The local CPU fixture uses a generated B2 by 128 panel with the actual source-authenticated model. It checks both physical rounding sites, unhooked and factorial returns, exact CPU backend replay, causal guards, finite-difference and adjoint checks, and the pass, opposite-sign, below-floor and overshoot branches. The GPU generated gate separately runs at full B16 under Flash and FP32 math.
