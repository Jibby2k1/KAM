# E232 v2 generated-only handoff

Use a separate fresh v2 path and preserve the v1 failure. [The source-pin repair](SOURCE_PIN_REPAIR.md) records the exact parser display discrepancy and original artifact digests. Extract the sealed source archive into a fresh location, then verify the source and pre-generated manifests. Use the unchanged E225, E222 and E214 source stages. The exact E222 generated GPU receipt from job 53752863 authenticates the inherited runtime and blind carrier geometry.

```sh
sha256sum -c E232_STAGE.sha256
sha256sum -c PRE_GENERATED_E232.sha256
sbatch "$e232/e232_generated_only.sbatch" "$e232" "$e225" "$e222" "$e214" "$model" "$e222_receipt" "$existing_output_parent" "$e232_manifest_sha256"
```

This is a single untouched checkpoint on one Joel RTX for up to 15 minutes. It first replays the generated CPU fixture, then verifies the actual stock RMSNorm and E225 output bits over B8×64/96/128/192. It independently seals the required realized BF16 gates for both blind centers at pre and post RMSNorm. The wrapper has no native, scorer or role input.

Outputs are in a fresh private `e232-v2-generated-<job-id>` directory and include `admission.json`, `summary.json`, `process-status.txt` and the CPU fixture replay. A numerical miss keeps the generated result and prevents the source from qualifying. A technical failure leaves a stopped receipt. No artifact contains model weights, raw hidden/vocabulary tensors, roster items or semantic roles.

The later 256-word E225 cohort is reused and needs separate authorization. Score math and signed no-op/E225 replay gates are implemented as in-memory helpers without any custody path in this stage. A later authorized continuation would stage the exact 2,560 no-op and 4,096 late pre-arm scalar readbacks before opening the blinded roles. One positive or negative generated qualification does not establish a native NLL effect.
