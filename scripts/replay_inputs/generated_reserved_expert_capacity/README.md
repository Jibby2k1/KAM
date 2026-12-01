# Expert retention under exact optimizer-state freezing

Five generated arms use 32 value rows and 32 matching key rows with 512 bank scalars. All see the same two-coordinate cue. A shared six-scalar selector learns the cue-only assignment from a separate generated calibration stream. Each reserved arm fits the old task in its first 16 rows, keeps the second 16 rows cold until the switch, and fixes old keys and their AdamW state afterward. The preceding experiment deliberately copied old expert values to isolate support sharing. Here the reserved rows keep their random initialization and the matched contrast isolates how AdamW treats zero-gradient protected values. [Prior generated study](../generated_expert_retention/README.md), [frozen protocol](protocol.json)

| Arm | Active rows per query | Old seen NLL change | Old values and Adam state preserved |
| --- | ---: | ---: | :--- |
| Reserved top four, exact freeze | 4 | 0.00000 | Yes |
| Reserved top four, zero old value gradient | 4 | +0.02423 [0.02274, 0.02594] | No |
| Reserved top four, zero old value gradient and no old decay | 4 | −0.00150 [−0.00164, −0.00137] | No |
| Reserved full read, exact freeze | 16 | 0.00000 | Yes |
| Open full read | 32 | +0.02479 [0.02217, 0.02756] | No |

The exact and two gradient-mask top-four arms matched new-task logits, gradients, keys, values, and AdamW buffers bitwise on all **768** supervised switch updates across six seeds. Exact old value states remained at step **192**. Zero-gradient branches advanced those states to **320**. With decay of 0.04 the current-gradient mask raised old-task NLL by **0.02423 nats** relative to exact isolation. The no-old-decay sensitivity moved old values by roughly **2.1%** in relative L2 while slightly improving NLL, reversing the sign. Thus old value motion occurs with inherited momentum, and decay drove the observed loss increase for this fixture. The reserved full read is a same-capacity control showing perfect preservation at full within-half width. The open full comparison matches exposure and stored parameters. Its reader considers more values per query and learns its own phase-A boundary. [Aggregate outcomes](../../../results/general_benchmarks_evidence_loss/ld-generated-reserved-expert-capacity-summary.json.gz)

All **36** seen old and new acquisition checks passed. The learned selector classified all withheld opposite-sign cross-layout cues correctly in every seed. Both exact reserved models reached **100%** old and new task accuracy on that layout. On smaller cue margins under near cancellation, owner accuracy averaged **98.14% [94.43, 100.00]**. Final exact-reserved answer accuracy was **97.97% old** and **98.31% new** there. Open full old accuracy fell from **100%** to **2.88%** on this stress layout after the switch, and final new accuracy was **99.98%**. The near-cancel split deliberately challenges this generated cue rule. Natural task ownership requires independent qualification.

Every reserved fit used exactly **16** rows in each phase and left its other **16** unvisited in that phase. Across both phases, all **32** rows were selected in every arm and seed. Among reserved top-four fits, **6–9** rows in each phase averaged at least 1% of routing mass. Active-row and mass counts describe support use under the fixed budget and matched exposure. Throughput is a separate measurement.

## Verify or replay

From the KAM root, use `python3.11 -B scripts/replay_inputs/generated_reserved_expert_capacity/archive.py`. This uses NumPy to recompute paired intervals and verify archived state and accuracy checks. `--prepare` restores the two exact aggregate output directories in a fresh path. The independent run used a different Python hash seed and reproduced all non-timing fields and all exact fixture hashes. [Replay verification](../../../results/general_benchmarks_evidence_loss/ld-generated-reserved-expert-capacity-replay-verification.json)

To execute again, use Python 3.11, NumPy 2.4.6, PyTorch 2.10.0 and the pinned KAM sources. Set `repo` to the KAM checkout and `work` to a fresh directory. Use one CPU thread.

```sh
runner=scripts/replay_inputs/generated_reserved_expert_capacity/run.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B "$runner" freeze --repo "$repo" --work "$work"
python3.11 -B "$runner" run --repo "$repo" --work "$work"
```
