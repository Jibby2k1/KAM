# Late distance preservation also transfers to 2Wiki

In all six fixed 2Wiki fit-and-arm cells, the question profiles continue moving from update 192 to 256. Their RMS motion is **0.00958–0.01031 AUC units**, above the fixed 0.005 floor. A distance scale fit on half the families predicts pair distances on the other half with **1.22–1.63%** relative RMS residual in all 12 held folds. All satisfy the registered common-similarity criterion. This repeats the late HotpotQA result on independent questions. [Frozen distance comparison](PROTOCOL.md) · [Exact aggregate](metric-strain.safe.json) · [HotpotQA result](../../hotpot_neighbor_recurrence/metric_strain/RESULT.md)

| Transition | Mean RMS motion | Mean held distance residual |
| --- | ---: | ---: |
| 64 → 128 | 0.05063 | 7.03% |
| 128 → 192 | 0.01931 | 2.77% |
| 192 → 256 | 0.00996 | 1.36% |

The fitted late scales range from **0.99429 to 1.00015**, close to one. A common mean displacement explains **4.62–7.64%** of squared movement across six cells. People can therefore see the nearest-neighbor graph stabilize while the underlying score profiles continue to move. The late maximum held-pair error across folds is **0.01492** in the same RMS coordinate units. Paired architecture differences are descriptive, and both arms meet the shared geometric condition. [Prior neighbor transfer](../RESULT.md) · [Distance algebra in Lean](../../hotpot_neighbor_recurrence/metric_strain/formal/DERIVATION.md)

The CPU job **54147400** completed in **3 seconds** on HiPerGator. It loaded only the signed derived geometry for the exact 148 unlinked 2Wiki families, with fixed 74/74 cross-fitting folds and whole mirrored profiles. The safe aggregate SHA-256 is **c8e1ecd71b9d043992711e30e22c34d68a73b781c5edb11a2282f6f3b294d752**. [Batch](strain.sbatch) · [Reducer](grade_twowiki_strain.py)
