# Training order leaves a geometric trace

![Early and late order changes across all twelve starting conditions](plane.png)

Follow the green segments to see how the final model changes when only the first 128 batches are reordered. Orange changes only the next 896. The four schedules often look like two points because the later effect is small. Each training period uses the same examples across permutations, although batch membership changes. All schedules finish with a common second pass.

Subtract the average across three heads. The two coordinates (h₁−h₂)/√2 and (h₁+h₂−2h₃)/√6 retain every distance in that centered plane. We center each group of four schedules for display. Physical head labels remain fixed within a start. The figure checks all 96 early and late raw squared displacements against the archived analysis. The statistical tests remove the estimated contribution of report noise.

| Layer two | Early minus late mean squared attention change | Early minus late mean squared loss-cost change |
|---|---:|---:|
| Dot | .02073 [.00094, .05098] | .000802 [.000070, .002065] |
| Radial | .00945 [.00049, .02394] | .000780 [.000046, .002184] |

Both scorers passed. Attention measures mass outside the latest three positions on eight development windows. Loss cost is the NLL increase from restricting one head to those positions on 1,024 PNNL reports. The alignment of early attention changes with final costs passed for dot and remained unresolved for radial. This does not prove a difference between scorers or identify a better training order.

All 48 jobs, 96 final fits, 672 checkpoints and 48 shared-prefix pairs verified. Only 12 independent start and shuffle bundles were available. The intervals adjust over 24 comparisons on a previously used panel. [Rules](STATS.md) · [All tests](tests.csv) · [Head coordinates](heads.csv) · [Proof](proof/README.md)

[Explore checkpoints](https://www.raulv.dev/KAM/head-paths.html) · [Independent audit](audit.log). The largest single start contributed up to 41.5% of the summed primary gaps. Removing any one start left all four primary mean gaps positive.
