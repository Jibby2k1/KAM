# A tight fractional bound for two fit-history moments

The CPU calculation on HiPerGator, job **53936509**, verifies one candidate-space bound using all 235 archived anchors and the same 849 potential observations under 261 slots in 117 strata. It works with exact dyadic values of the reproduced FP64 projected features. Outward entrywise bounds and the exact quota support function enclose the optimum over fractional exposure weights.

| Target moment | Fractional lower | Fractional upper | Archived hash gain |
| --- | ---: | ---: | ---: |
| Audit | 0.07628144 | 0.07637588 | 0.03548211 |
| Reference | 0.07981376 | 0.07991508 | 0.03853062 |

For both moments, the feasible fractional lower bound already exceeds the archived hash scalar by more than 0.02. The fractional relaxation therefore leaves that much headroom while the corresponding integer question stays open. A separate error bound on the archived scalar would be needed to compare against the ideal exact hash gain. The original targeted selection on the audit improved by 0.008654. [Exact bracket and runtime](aggregate.safe.json) · [Numerical enclosure derivation](README.md) · [Original observed fit-history decision](../mashqa_reference_target_geometry/RESULT.md)
