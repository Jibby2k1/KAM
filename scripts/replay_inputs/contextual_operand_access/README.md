# E315 · Restore access to the known operands

On the original generated width-48 development inputs, adding +6 to the correct operand keys at the last query in both attention blocks raises strict equality from **1/11,520** with matched sham positions to **8,353/11,520** with target positions. The paired gain is **72.50 percentage points [41.94, 96.07]** and favorable in all five paired seeds. Stock Flash gives **108/11,520** and the neutral replacement gives **106/11,520** on the same checkpoint and context pairs. At width 80, the same target and sham intervention produces **8,124/11,520** and **0/11,520** respectively. Width 80 is descriptive. A strict success requires every view in the equality quartet to be correct.

The experiment preserves the original input and value tensors and changes only the last query's incoming attention read in the chosen blocks. The matched target/sham comparison supplies the operand positions externally. It tests whether the frozen computation can use that address, while an inference-time mechanism to find those positions on fresh inputs remains to be tested. The original E301 assessment stays closed. Diagnostic latency is outside the serving-speed scope.

The exact Flash baseline matches all **60/60** checkpoint-width metrics in the original E301 development seal. An all-layer zero-bias shadow qualifies in **60/60** cells. The worst prediction mismatch is **0.293%** and the largest task mean absolute NLL drift is **0.000940 nats**, under the fixed 1% and 0.02 nats thresholds. Every checked all-layer shadow has some BF16 logit drift. The primary comparison uses the same replacement arithmetic for target and sham.

## Aggregate replay

From this directory in KAM, run:

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_operand_access_e315.py | cmp - verification.json
```

The verifier reads the prior development-only package at [contextual_qk_bank_development](../contextual_qk_bank_development/README.md). For a package copied to scratch, point `--e301` to that exact ancestor directory. Standard-library verification independently checks the pin chain, all original native scores, all neutral thresholds, **648** aggregate arm/task reductions, the strict integer point estimate and its paired seed signs. The case-level crossed bootstrap interval is the exact sealed GPU readback, authenticated by digest and checked against the gate. Its 384 paired case vectors are outside the public package, so the interval cannot be re-estimated from the published arm aggregates alone.

The [registered protocol](PROSPECTIVE_E315.md), [original source manifest](HPG_E315_STAGE.sha256), [aggregate](aggregate.json) and [verification](verification.json) come from the scoped L4 study, job 53793773. Checkpoint files, original E301 held locks, input rows, logits and per-context arrays remain in owner-side custody.
