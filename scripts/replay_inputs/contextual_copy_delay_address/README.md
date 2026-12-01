# E126 · Which positions do the copy models use?

This generated diagnostic reuses the six final bank-free T4 checkpoints from the [rotary and additive comparison](../contextual_qk_rotary_copy_transfer/README.md). Each model saw 24 complete delay codes during training. All high and low digit tokens were familiar, and eight pairings were held out. We test whether the output follows the requested lag or a familiar rival on an unseen code. [Prospective design](DESIGN.md) · [Frozen protocol](protocol.json)

Two independent banks each contain 512 width-48 bodies. We append all 32 two-digit queries to each body and leave its prior tokens unchanged. Coupling at a lag is the mean probability the model assigns to that lag’s literal symbol, minus the independent uniform expectation of 12.5%. For each model and query code, calibration picks the strongest wrong lag. For novel codes it separately picks the strongest known lag. These choices are sealed before the confirmation bank is opened. [Input identity](receipts/input-seal.json) · [Calibration seal](receipts/calibration/selection-seal.json)

| Held-out measure | Rotary, primary | Additive, descriptive |
| --- | ---: | ---: |
| Known-code exact accuracy | 46.47% | 57.98% |
| Known requested lag minus strongest wrong lag | +6.03 pp [−0.05, +16.18] | +14.19 pp [−0.18, +42.42] |
| Novel-code exact accuracy | 12.92% | 12.67% |
| Novel requested-lag coupling | +0.16 pp [−0.24, +0.54] | +0.15 pp [−0.37, +0.70] |
| Novel strongest-known-lag coupling | +21.83 pp [17.24, 30.24] | +32.59 pp [20.86, 49.21] |
| Novel strongest known lag minus requested lag | +21.67 pp [16.98, 30.09] | +32.43 pp [20.73, 48.94] |
| Novel requested lag minus strongest wrong lag | −21.75 pp [−30.32, −16.98] | −32.43 pp [−48.94, −20.73] |

**Registered decision: unresolved.** The rotary known-code accuracy cleared 30%, but the requested-minus-wrong interval crossed zero. This failed the required competence control, even though the mean cleared 3 percentage points. The additive control also missed. The rotary known-code margin effects were −0.12, +16.25 and +1.96 pp across the paired seeds. Its novel known-rival advantages were +17.51, +30.25 and +17.25 pp. Intervals resample the three seed indices and shared bodies as crossed axes. [Aggregate and per-seed readout](receipts/confirmation/result.json) · [Complete coupling profiles](receipts/confirmation/lag-means.json)

The wrong-position effect is descriptive evidence of a strong association with a familiar position on this generated fixture. A post hoc check found that every chosen familiar rival shares the low digit with the novel query, 24/24 for each arm. This signature is compatible with heavy dependence on one input digit. The assay measures behavior by output coupling and cannot localize an internal computation. [Frozen rival choices](receipts/calibration/rivals.json)

## Replay

Run the public verifier with Python 3.11. Its optional data validation requires NumPy 2.4.6 and regenerates both bank files in memory. The verifier reconstructs all 192 calibration choices, eight confirmation coupling summaries per model, and the registered decisions. Full bootstrap and exact accuracy checks use the forward replay because the public artifact retains aggregate profiles only.

```sh
package=scripts/replay_inputs/contextual_copy_delay_address
python3.11 -B "$package/verify_public.py" --data
```

To replay forwards against the original weights, point `PARENT` to the retained parent scratch root containing the exact E123 sources, its `locked-v1` input and fit receipts, and its six final weights. `GEOMETRY` is the pinned [contextual geometry source stage](../contextual_qk_geometry/README.md). Set `WORK` to a fresh scratch path. The replay checks original checkpoint and receipt hashes. An independent E123 refit can test the design with a new lineage, with a separate source and input lock.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for phase in freeze calibrate confirm; do
  python3.11 -B "$package/lag_profile.py" "$phase" --parent "$PARENT" --geometry "$GEOMETRY" --work "$WORK" || break
done
python3.11 -B "$package/verify_aggregate.py" "$WORK"
```

The locked CPU runner used Torch 2.10.0, one compute thread and one interop thread. Calibration and confirmation took 48.8 and 57.3 wall seconds under the recorded host load. All inference used 3,072 B64 calls, with 9,437,184 token visits and zero new fits. Generated rows, probabilities, logits, optimizer state and weights stay in scratch.
