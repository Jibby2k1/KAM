# Fixed-weight delayed-copy phase and context crop

The seven-arm contextual geometry screen found a descriptive delayed-copy gain for Q/K SiLU at width 48 and a loss at width 80. This follow-up applies four position and context conditions to 1,024 fresh generated episodes. The final checkpoints, learned-bank paths, and inherited causal masks stay fixed. The primary contrast is T4 minus T0. [Parent study](../contextual_qk_geometry/README.md) · [Frozen protocol](phase-protocol.json)

| Condition | Width | Offset | Marker phase | Query phase | T0 accuracy | T4 accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide native | 80 | 0 | 0 | 79 | 15.72% | 14.94% |
| Wide aligned | 80 | −32 | −32 | 47 | 24.19% | 32.58% |
| Short native | 48 | 0 | 0 | 47 | 26.24% | 34.31% |
| Short shifted | 48 | +32 | 32 | 79 | 15.66% | 14.88% |

The two wide conditions have identical tokens, delays, answer events, weights, masks, and shape. The short context keeps the wide episode’s last 47 tokens and restores the delayed-copy task marker at local position zero. That keeps the requested event and delay exact. The crop removes earlier context and changes the marker arrangement. The wide offset changes every absolute phase, including the task marker, and gives the early prefix negative phases. [Input seal](receipts/input-seal.json)

The T4 advantage changed from **−0.78 pp** at wide native to **+8.07 pp** at short native, a difference of **+8.85 pp [3.97, 14.55]**. With the exact same wide tokens, the −32 offset restored **9.18 pp [4.66, 14.19]** of the T4 advantage, in the same direction for all three seeds. T4 itself rose **17.64 pp** and T0 **8.46 pp**. The aligned-wide versus native-short difference was small at the observed point estimate. The reproduction and phase-contribution gates both passed. The evidence supports a global input-phase contribution on this generated delayed-copy panel. The query, answer event, task marker, and remaining prefix are still changed together by the wide offset. [Aggregate result](receipts/result.json)

All 15 phase-zero checkpoints reproduced 168,000 diagnostic FP32 logit elements bit for bit in an independent fixture. The generated input archive and seal also replayed byte for byte. The scoring and fidelity loop used one CPU worker and took 28.44 s wall and 27.72 s process CPU under the recorded host load. [Fidelity receipt](receipts/independent-fidelity.json)

## Replay

```sh
package=scripts/replay_inputs/contextual_qk_delayed_copy_phase
python3.11 -B "$package/verify_public.py" --data
```

The public verifier checks all receipts and parent links. The optional data stage regenerates the exact input archive in memory using NumPy 2.4.6. The original data array, checkpoints and optimizer tensors remain in scratch. Exact model replay uses authorized access to the original parent scratch layout with its pinned source, manifest, fit receipts, and checkpoint files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B "$package/phase_diagnostic.py" freeze --parent "$ORIGINAL_PARENT" --work "$WORK"
python3.11 -B "$package/phase_diagnostic.py" score --parent "$ORIGINAL_PARENT" --work "$WORK"
```

An independent fit of the published parent protocol has its own receipts. A fresh fixed-weight replication would prospectively pin those receipts and checkpoints before scoring the registered conditions.
