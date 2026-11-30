# How many supported papers are needed to certify abstention cost?

The QASPER and Natural Questions experiments choose cutoffs using measured calibration F1. A new study can ask for a guarantee on the mean supported F1 it would lose on future papers from the same supported population. For a fixed score and cutoff, a supported paper loses its ordinary answer F1 if the override fires and zero otherwise. This loss is bounded in \([0,1]\). It decreases as the cutoff increases. Averaging over the same fixed checkpoints preserves those properties. [QASPER operating rules](QASPER_EVIDENCE_SUFFICIENCY.md#score-fit-and-cutoff) · [Conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html)

For \(n\) exchangeable supported calibration papers, an upper rule replaces the missing held-out paper's loss by one. Allow a cutoff \(t\) when

\[
\sum_{i=1}^{n} L_i(t) + 1 \le (n+1)\alpha .
\]

Use a fixed ordered threshold grid with the known zero-cost no-override policy as its most conservative point. For a uniform held-out assignment on the augmented set, every eligible policy meets the full-set bound. Each selected cutoff is at least as conservative as the least full-set cutoff that meets the budget. Thus its loss on the omitted paper is bounded by the same paper's loss at that full-set cutoff. Averaging over the omitted index gives marginal expected F1 loss at most \(\alpha\). The no-override fallback is covered by the same comparison. This argument controls mean loss over exchangeable supported papers and requires the candidate score and grid to be fixed. It provides a marginal bound, so split-specific conditional losses and cross-domain changes still need measurement. [Lean monotonicity, augmentation, and averaging proofs](ValidationSelection.lean)

| Supported calibration papers | Minimum augmented cost, even with zero observed loss | Clears the 1-point budget |
| ---: | ---: | --- |
| 48 in the fresh QASPER study | 2.04 F1 points | No |
| 72 in the Natural Questions cutoff study | 1.37 F1 points | No |
| 99 in a future study | 1.00 F1 point | At zero measured loss |

With observed mean loss \(\bar L < \alpha\), the inequality requires \(n \ge (1-\alpha)/(\alpha-\bar L)\). If the locked QASPER blend's observed mean loss of 0.775 F1 points persisted, a 1-point target would take about 441 supported calibration papers with this rule. Its 1.515-point worst-checkpoint loss would take about 203 for a 2-point per-checkpoint target. A shared threshold can be chosen to satisfy each augmented budget because all supported losses decrease in the same cutoff order. These sample counts describe an illustrative risk-control design. The completed comparisons retain their original empirical caps and paired test intervals.

## Separate augmentation by length

For \(k\) equally weighted fixed strata with \(n_g\) supported calibration papers apiece, applying the same worst-case augmentation independently adds \(k^{-1}\sum_g 1/(n_g+1)\) to the average risk bound. With total \(N=\sum_g n_g\), Cauchy–Schwarz makes this floor at least \(k/(N+k)\), with equality when the counts are equal. At three length bands, a one-point mean budget therefore needs at least **297** supported papers even if every measured loss is zero. For a pool of 100 papers, the lower bound from separate augmentation is **2.91 F1 points**. This result concerns independent per-band augmentation under equal mixture weights. [Finite-sum lower bound and numeric corollary](ValidationSelection.lean) · [Matched article supply](NQ_NATIVE_CAPACITY.md)
