# Fixed-read retention outside an observed subspace

Protecting an old output means making the update orthogonal to its coefficient vector. With several fixed old reads, project the new gradient off their row span. Every linear combination of those old reads then stays fixed. For an unseen old read $c$ with the same address union, its drift is the inner product of the value update with the part of $c$ orthogonal to the protected span. Cauchy–Schwarz bounds its magnitude by the product of their norms. [Frozen design](protocol.json)

The generated study fixes 64 values, a 32-address old union, and one new uniform top-eight read, with seven addresses shared. It compares native updates, freezing the union, and projecting off old reads. All arms use the same plain-gradient step and new target shift of one. Six fresh seeds each have 256 additional uniform top-eight reads on the old union, plus 256 positive in-span mixtures per rank. The largest old-read deviation across all observed and in-span mixture controls was below $7\times10^{-15}$ with projection. Direct updates obeyed the finite residual formula.

| Protected rank | Projected updates to 1% of initial new residual | Median RMS drift on fresh same-union reads |
| ---: | ---: | ---: |
| 4 | 5 | 0.1671 |
| 8 | 6 | 0.1730 |
| 16 | 10.5 | 0.2099 |
| 24 | 17.5 | 0.2218 |
| 32 | 44 | <0.0001 |
| 32 from 48 observed rows | 44 | <0.0001 |

Freezing the union took **44** updates at every rank and gave zero old drift. Native updates took **3** with median RMS drift **0.2567**. Full-rank projection matched freezing to numerical tolerance. At partial rank the guaranteed mixture result held, while generated fresh nonspan reads on exactly the same address union drifted. The study isolates fixed linear reads in plain gradient descent. Learned routing and natural inputs require separate checks. [Aggregate](../../../results/general_benchmarks_evidence_loss/ld-generated-fixed-read-projection-generalization.json)

Run the replay from the repository root with NumPy 2.4.6 and a fresh output path. Separate Python hash seeds produced byte-identical aggregates on the original machine. Other numerical stacks can differ in their low-order SVD and reduction bits.

```sh
OPENBLAS_NUM_THREADS=1 python3.11 -B scripts/replay_inputs/fixed_read_projection_generalization/run.py "$OUTPUT"
```
