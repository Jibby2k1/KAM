# E137 · Does more training repair neutral readout?

The [four-layout study](../contextual_copy_digit_factorial/README.md) found that swapping the final digit strongly changed familiar-lag preferences on generated delayed copy. Its registered interpretation remained unresolved because three layouts failed their competence controls. This pilot asks whether the same architecture and training objective can achieve known-code competence with a fixed budget increase. [Frozen protocol](protocol.json)

For the first and last registered seeds, resume all four layouts from exactly 1,024 steps and continue each for 1,024 AdamW updates on fresh shared bodies and the same 24 known codes. Verify bitwise first-step equivalence of both model and optimizer states with two independent loads for each continuation. Two independent 256-body development banks select the strongest wrong lag and test the locked choice. Only known query codes are rendered. Coupling is the probability of the symbol at a lag above the independent uniform expectation, and the margin is requested minus calibrated strongest wrong. [Data and lineage seal](receipts/manifest.json) · [Calibration seal](receipts/calibration/receipt.json)

| Last three tokens | Exact at 1,024 | Exact at 2,048 | Paired change | Known margin at 2,048 |
| --- | ---: | ---: | ---: | ---: |
| Neutral, high, low | 43.60% | 85.35% | +41.75 pp [38.10, 45.28] | +63.82 pp [59.30, 68.41] |
| Neutral, low, high | 47.23% | 96.15% | +48.92 pp [36.91, 61.02] | +79.30 pp [78.13, 80.44] |
| High, low, neutral | 20.70% | 23.93% | +3.22 pp [2.12, 4.41] | −0.29 pp [−0.90, +0.26] |
| Low, high, neutral | 20.54% | 24.57% | +4.03 pp [0.66, 7.54] | −0.86 pp [−1.57, −0.03] |

**Registered decision is no-go.** Both direct modes passed. Neither neutral mode reached 30% exact accuracy and a +3 pp margin in both seeds. The best of the four neutral seed/layout accuracies was 27.67%, and all four neutral margins were negative. The cue-blind modal control reached 23.76% on these bodies, close to its exact population value of 23.59% for 24 independent eight-class values. The measured continuation gives no competent neutral contrast at the prespecified budget. This two-seed generated result leaves the mechanism in the earlier study unresolved. Zero held-code query forwards occurred, and the proposed new holdout did not open. Intervals are paired over both seed and body axes. [Counts, paired metrics and decision](receipts/assessment/receipt.json)

## Replay

The public verifier uses aggregate metrics and receipts. It checks pin lineage, the eight bitwise resume fixtures, the matched arithmetic, two-worker cap, known-code-only budget, and every gate. The public bundle contains no checkpoints, per-example logits, probability profiles or body archives.

```sh
package=scripts/replay_inputs/contextual_copy_neutral_competence
python3.11 -B "$package/verify_public.py"
```

A full replay requires the exact retained [E132](../contextual_copy_digit_factorial/README.md) scratch root with checkpoint and input hashes, its pinned [E123](../contextual_qk_rotary_copy_transfer/README.md) and [E126](../contextual_copy_delay_address/README.md) predecessor stages, and the [upstream geometry stage](../contextual_qk_geometry/README.md). Use the retained original scratch roots for the lock; archived aggregate receipts do not reconstruct trained tensors. In a fresh scratch destination, run the same Python 3.11, Torch 2.10.0 and NumPy 2.4.6 protocol.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
common=(--parent "$PARENT" --prior "$PRIOR" --geometry "$GEOMETRY" --e132 "$E132" --work "$WORK")
python3.11 -B "$package/pilot.py" freeze "${common[@]}"
python3.11 -B "$package/pilot.py" wave "${common[@]}" --run-log "$WAVE"
python3.11 -B "$package/pilot.py" calibration "${common[@]}"
python3.11 -B "$package/pilot.py" assessment "${common[@]}"
python3.11 -B "$package/verify_pilot.py" "$WORK" --scratch-profiles
```

Independent verification reproduced four named input archives and their manifest byte for byte and checked all 384 rival choices in scratch. The bounded wave used 8,192 fitted updates and 12,582,912 fitted token visits. The two-worker fit wave took 159.72 s. One-worker calibration and assessment took 18.53 and 21.00 s across 3,072 B64 calls and 9,437,184 token visits. The timings reflect host load. [Independent verification](receipts/independent-verification.json)
