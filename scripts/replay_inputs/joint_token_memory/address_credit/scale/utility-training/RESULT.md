# Nominal utility weighting does not improve held address training

Utility weighting emphasizes training targets for which a hypothetical correct memory vote would help the current model. It also increases the unscaled gradient norm. We crossed the weight assignment with norm restoration so that a preference for useful targets had a fair comparison against a shuffle of the same weights.

The fixed-norm utility arm fails all four prespecified held likelihood comparisons. Relative to original correct-label training, it retrieves fewer eligible correct tokens on both NumPy and PostgreSQL. The intervals for the direct geometric-read increment include zero on both projects.

| Held source | Original correct-label PPL / recovery | Norm-matched utility PPL / recovery | Norm-matched shuffled PPL / recovery | NLL gain vs original | NLL gain vs matched shuffle |
|---|---:|---:|---:|---:|---:|
| NumPy | 251.12 / 34.95% | 253.66 / 33.59% | 256.33 / 34.49% | −0.01006 [−0.02726, 0.00736] | +0.01046 [−0.00779, 0.03163] |
| PostgreSQL | 88.14 / 33.69% | 89.54 / 30.48% | 88.50 / 33.14% | −0.01577 [−0.03429, −0.00003] | −0.01167 [−0.02952, 0.00384] |

The likelihood unit is nats per token. Positive values favor utility. Each interval pairs report families and seeds. Eligible recovery falls by −1.35 [−2.38, −0.46] percentage points on NumPy and −3.20 [−4.64, −1.81] on PostgreSQL against original credit. The unscaled utility objective has no consistent advantage over the original or shuffled objective either. Report-level and seed-level intervals and all seven arms are in the aggregate.

The original correct-label arm still leads ordinary dot at the point estimates. Dot reaches 257.91 PPL and 28.97% eligible recovery on NumPy, and 91.37 PPL and 25.15% on PostgreSQL. Each publisher contributes 18,432 targets from 12 exact-overlap-audited documents. The eligible counts are 6,696 and 4,234. Only 48 NumPy and 792 PostgreSQL assessed prefixes are absent from the old edition under the exact 32-token definition. The study concerns held documentation and small from-scratch decoders.

The finding separates measured need for a read from the value of emphasizing a nominal vote during optimization. It uses width 192, three paired seeds, and 8,388,608 supervised training targets. The auxiliary gradient norm is matched at the score interface. Parameter adjoints and optimizer updates may still differ. The lower figure panels show learning trajectories on previously opened FineWeb-Edu, with no checkpoint selection on those outcomes.

All 12 new fits and 21 evaluations completed on HiPerGator. The score report verifies archived native control scores at all five checkpoints before aggregating. The published data contain only aggregate quantities.

- [Training protocol](FIT_PROTOCOL.md)
- [Source and overlap protocol](TRANSFER_PROTOCOL.md)
- [Aggregate scores, intervals, and trajectories](held-summary.json)
- [Why shuffled weights can change gradient strength](../utility-gradient/RESULT.md)
