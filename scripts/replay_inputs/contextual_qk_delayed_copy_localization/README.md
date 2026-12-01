# Input-position localization of the delayed-copy phase effect

Use the same 1,024 fresh width-80 delayed-copy episodes for every intervention, with the three fixed T0 and T4 checkpoint pairs. Independently shift the final query, the requested earlier copy event, the task marker, and the remaining 77 prior tokens by −32. The 16 masks span every subset of these groups. Token sequence, weights, inherited attention masks, event, delay, and answer stay fixed. [Frozen protocol](localization-protocol.json) · [Input seal](receipts/input-seal.json)

The full shift restored **11.56 points [9.77, 13.41]** of the T4 advantage over T0, with the same direction across all three seeds. The requested event alone recovered **6.97 points**, with a simultaneous lower bound of **4.59 points**, and trailed the full shift by **4.59 points**. Query-only and marker-only restored **0.00** and **0.03 points** at the point estimates. [Aggregate result](receipts/result.json)

Shifting the query, event, and other prior positions, for 79 of 80 tokens, was the sole proper subset that met the simultaneous 3-point noninferiority rule versus the full shift. Its observed T4 advantage was **0.10 points** above the full shift, with a simultaneous lower bound of **−2.28 points**. Omitting the event from the full shift cost **9.86 points**, and omitting the other prior positions cost **4.30 points**. These were the two prespecified omission gates that passed. The paired uncertainty is conditional on the three checkpoints and resamples shared episodes. The result supports an input-position contribution from the event and the surrounding history under the tested interventions. [Subset and omission tables](receipts/result.json)

The position selector reads the final delay code to locate the event, so it can change an earlier embedding as a function of the final token. Partial masks can also produce duplicate and nonmonotone position indices. The attention mask continues to use original token order. The test concerns these input-level interventions, and a separate study would be needed to identify decoder layers or a causal serving policy.

The six checkpoint fixtures matched **268,800** native and global-shift logit elements bit for bit and verified all **216** inherited causal masks. Independent data replay regenerated the exact archive. The fixed-weight score used 1,536 B64 calls and 7,864,320 token visits in 35.84 s wall on one CPU worker. [Replay receipt](receipts/independent-input-fidelity.json)

## Replay

```sh
package=scripts/replay_inputs/contextual_qk_delayed_copy_localization
python3.11 -B "$package/verify_public.py" --data
```

The data verifier regenerates the inputs in memory with NumPy 2.4.6. The package contains aggregate outcomes and exact source only. Exact weight replay uses authorized access to the original geometry and phase scratch layouts. [Geometry study](../contextual_qk_geometry/README.md) · [Phase/crop study](../contextual_qk_delayed_copy_phase/README.md)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B "$package/localize.py" freeze --parent "$GEOMETRY" --phase-root "$PHASE" --work "$WORK"
python3.11 -B "$package/localize.py" score --parent "$GEOMETRY" --phase-root "$PHASE" --work "$WORK"
```
