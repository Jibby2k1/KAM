# Oracle address and value intervention

Replay the **128 archived shifted 8K 2WikiMultiHopQA questions** with the three frozen endpoint-only, position-varied Llama fits. Each question has two candidate orders. This already-scored diagnostic role is separate from the fresh fact-swap role for a learned correction. Freeze the checkpoint, token IDs, positions, option order and layer 24 final query. The original archive supplies independently annotated bridge blocks. Full Flash provides the reader reference and same-position donor values. [Archived source and position control](../../../docs/research/DIRECT_ROUTE_POSITION_TEST.md) · [Earlier fixed-route mass control](../../../docs/research/GROUPED_READ_MASS.md)

## Interventions

| Arm | Read at layer 24 final query |
| --- | --- |
| Protected | Original sparse route and values |
| Flash | Full original causal attention throughout the model |
| Gold address | Force the first eligible annotated bridge block into an optional slot if missing |
| Sham address | Replace the same optional slots with causal non-evidence blocks from the surrounding background |
| Gold value | Use the gold address and replace the selected bridge block's values with same-token, same-position Flash values from layer 24 |
| Sham value | Keep the identical gold route and transplant same-position Flash values at a selected non-evidence block of the same size |
| Self value | Transplant the protected values into their identical slots on each edited route |

Leave current, previous and first protected blocks in place. Keep the same number of blocks and the same recipient Q, K, causal mask, positions and output projection during the value-only comparisons. Reuse native sparse contraction. Check all edits are confined to the specified read, exact self-transplant terminal logits, archived protected and Flash choice margins, and finite donor and recipient values. Match sham and gold block count and document any difference in realized edit size. Give checkpoint and source hash mismatches and failed parity checks no scientific interpretation.

## Decision

Report both-order exact choice, signed answer margin, two-option target NLL and per-seed results on all evaluable questions, paired by whole question. Show the common cohort across seeds and the number of questions rejected for intervention feasibility separately. For the value diagnosis, require at least 80 jointly evaluable questions and a Flash both-order score of at least 50%. The two primary gains are gold value versus gold address alone and gold value versus sham value. Continue to a learned correction only if both mean gains in strict both-order accuracy are at least **5 percentage points**, both 95% paired lower bounds are above zero and at least two of the three fitted seed effects are positive against both controls. This is a practical decision rule for this mechanistic pilot. Report estimates even if the gate fails. A positive gold-versus-sham address effect describes correct-address delivery on this role. A null result at one layer cannot close the broader value-path hypothesis.

The held fact-swap study is a separate, conditional stage. It freezes an evidence-derived value correction and compares protected with a parameter-matched dot route at equal retained budget. Fit and evaluate on distinct source families. Change only the decisive evidence while keeping questions, candidate options, placement and budget fixed. Include same-answer edits, both choice orders, and an evidence-only competence control. The inference path receives only observed inputs.

## Owner replay on HiPerGator

The native canary and full panel use the pinned RTX PRO 6000 runtime. The shell driver sets up PyTorch 2.8.0 and the existing `kam` Python environment, then resolves the archived model, adapters, and position fixture. Verify owner access to those inputs before submitting. The original runtime modules came from KAM commit `88456d50`. The successful stage archive SHA-256 is `3005662746996ccd200d3c9a938c4da9717a06716e46fab42ff8a91b2273a3ed`.

To prepare a source-equivalent stage from public code, create a fresh mode-0700 directory, copy this study's `oracle.sbatch`, `evaluate.py`, `intervention.py`, and `reduce_results.py` into it, and unpack `git archive 88456d50 kam scripts` under its `runtime/` directory. Generate the source manifest from the stage root.

```sh
find runtime -type f -exec sha256sum {} + > SOURCE.sha256
sha256sum oracle.sbatch evaluate.py intervention.py reduce_results.py >> SOURCE.sha256
```

Use a GPU account outside Bala for `oracle.sbatch "$stage" pilot`. After successful parity verification, run `oracle.sbatch "$stage" held` as a GPU array indexed 0–2, one seed per GPU. Run `oracle.sbatch "$stage" reduce` on a CPU after the entire array passes. The reducer writes `assessment.safe.json` with aggregate metrics. The individual replay tapes stay with the owner.
