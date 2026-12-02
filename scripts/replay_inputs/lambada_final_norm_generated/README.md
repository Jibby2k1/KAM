# E232 generated final-RMSNorm qualification

HPG RTX job 53759745 completed the generated-only E232 v2 stage with all registered raw and precision gates positive. The stage used one untouched Llama-3-8B-Instruct, four physical B8 widths (64, 96, 128 and 192), and both blinded centers in each width. It measured the fixed late RMSNorm and the original target-only vocabulary head.

- All 40 unedited whole-tensor RMSNorm checks matched the live stock BF16 bits. Each of the capture-only, original pre-norm no-op and post-norm no-op branches matched the unhooked raw vocabulary output in 40 mode/width comparisons.
- All 64 direct E225 pre-RMSNorm recomputed replay comparisons matched the full raw vocabulary output and original score components. The implementation also reproduced the entire live edited RMSNorm output in these 64 comparisons.
- All 16 generated pre/post BF16 geometry cells passed across width and blind center. The maximum remaining interaction after projection, as a fraction of the original, was 8.87% pre-norm and 8.60% post-norm. The largest projected-versus-rotated displacement mismatch was 0.386% and 0.169% of the intended RMS displacement, respectively.

The original HPG v1 job 53757435 stopped at the CPU source pin before loading the checkpoint. The installed Transformers 5.14.0 file was byte-identical across the two environments. Python 3.13 omitted empty fields when printing the AST. V2 pins the exact source bytes and explicit AST fields and retains both original parser fingerprints and the failed log digest. See `source/SOURCE_PIN_REPAIR.md`. The staged scientific protocol and effect thresholds are the exact v1 bytes.

Run `bash verify_public.sh` for offline replay of the generated aggregate and both source manifests. The package requires only Python 3.8 or newer for the aggregate check. Reproducing the GPU generation also requires the frozen E214, E222 and E225 source stages and the unchanged E222 generated admission, plus the licensed registered checkpoint and hardware. See `source/STAGE_HANDOFF.md`.

The admitted scope is generated execution fidelity for an intervention at the final RMSNorm on this one checkpoint. The native continuation has its own seal, movement match and role custody. E232 contains no native experiment result.
