# Bound the drift of every unseen uniform old read

For old reads supported on a fixed union, split the new coefficient vector into its novel-address part $v$ and shared part. Project the shared part off the observed old span to obtain $p$. Update along $v+\alpha p$ with $0\le\alpha\le1$; every observed fixed old output stays constant. Set $\beta_v=b^Tv>0$ and $\beta_p=b^Tp\ge0$. The new residual contracts by $1-\eta(\beta_v+\alpha\beta_p)$. For a unit target shift, the limiting displacement on the old union is $\alpha p/(\beta_v+\alpha\beta_p)$.

The largest possible drift across all uniform top-eight old reads is $\alpha M/(\beta_v+\alpha\beta_p)$, where $M$ is the greater absolute average of the eight lowest and eight highest entries of $p$. Both extremal supports are attainable. For cap $d$, feasibility reduces to $\alpha(M-d\beta_p)\le d\beta_v$, so the largest feasible blend follows from one division and clipping. This selects the fastest blend for a common step within the tested family. The same bound holds at every update when the residual factor is in $[0,1)$. [Frozen design and preflight correction](protocol.json) · [Pre-outcome lock](lock.json)

Eight new generated seeds tested four nested constraint counts. All rows below give median steps to a 1% new residual, with freezing at **44**.

| Protected rank | Cap 0.01 | Cap 0.05 | Cap 0.10 | Cap 0.20 | Cap 0.40 | Full projection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 44 | 42 | 39 | 35 | 25 | 5.5 |
| 16 | 44 | 42 | 40 | 36 | 28.5 | 11 |
| 24 | 44 | 43 | 42 | 40 | 35 | 23.5 |
| 32 | 44 | 44 | 44 | 44 | 44 | 44 |

The small caps sharply reduce the update saving found for unrestricted projection. In this panel, the largest certified full-projection drift ranged from **0.830** at rank four to **0.988** at rank 24 across the corresponding seeds. It was numerically zero at full rank. The rule covers all $\binom{32}{8}$ uniform old reads. A separate small enumeration independently checked the extremal formula on **43,680** supports. This is a fixed-route, equal-step blend guarantee. Optimizing over other directions, matching update norms, and measuring natural-task retention require separate comparisons. [Aggregate](../../../results/general_benchmarks_evidence_loss/ld-generated-fixed-read-drift-budget.json)

Run the signed replay with NumPy 2.4.6 and a fresh output path. Separate Python hash seeds reproduced the same aggregate byte for byte on the original machine.

```sh
OPENBLAS_NUM_THREADS=1 python3.11 -B scripts/replay_inputs/fixed_read_drift_budget/run.py "$OUTPUT"
```
