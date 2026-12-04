# Connected groups stabilize across both query maps

Across **138 HotpotQA** and **148 unlinked 2Wiki** families, the thresholds at which named families connect drift less in each successive checkpoint interval. The average labelled RMS drift falls from **0.00972–0.01100** to **0.00218–0.00278** AUC distance units across the four source-and-arm means. The last interval has smaller drift than the first in all **24** cells defined by source, fixed fit, query map and held fold. Labelled drift declines at both intermediate comparisons in all 24 cells. [Registered analysis](PROTOCOL.md) · [Exact aggregate](held-profile-h0.safe.json)

| Source | Query map | Normalized component-count area, first → middle → last | Labelled connection RMS drift, first → middle → last |
| --- | --- | --- | --- |
| HotpotQA | Linear | 2.84% → 1.47% → 0.98% | 0.01007 → 0.00476 → 0.00240 |
| HotpotQA | SiLU | 2.69% → 1.49% → 0.86% | 0.00972 → 0.00491 → 0.00218 |
| 2Wiki, unlinked | Linear | 2.59% → 1.61% → 0.83% | 0.01100 → 0.00468 → 0.00261 |
| 2Wiki, unlinked | SiLU | 2.48% → 1.59% → 0.84% | 0.01078 → 0.00477 → 0.00278 |

[Figure](../../../docs/demo/media/held-profile-h0.png) · [Vector PDF](../../../docs/demo/media/held-profile-h0.pdf) · [Plot source](plot_held_h0.py)

Each entry averages the six fixed fit-and-fold cells for that source and map. The intervals are updates 64–128, 128–192 and 192–256. Early distances in each held fold use the same scale fitted on its opposite fold as in the original geometry comparison. Component-count area measures change in the curve over all thresholds, divided by the sum of late merge radii. Labelled drift measures changes in when individual pairs become connected. The normalized component-count area is smaller at the last interval than at the first for every cell and declines at both steps in **22 of 24**.

The smaller late HotpotQA RMS drift with SiLU differs by **−0.000220** from linear, with the same sign in all six cells. The 2Wiki difference is **+0.000163**, with three cells favoring either arm. These are descriptive comparisons for the fixed fits. The common temporal effect transfers across sources, while the small relative order varies by corpus. Some individual held connection thresholds still shift by up to **0.00909** in the final interval. [Earlier profile and scale measurements](../twowiki_neighbor_replication/metric_strain/RESULT.md)

HPG CPU job **54156468** completed in **4 seconds** under UF-DSI. Both original strain analyses reproduce on their authenticated profile archives. On all **72** fold-by-transition comparisons, Kruskal and independent minimax paths agree, the sorted merge distances reproduce the exact integral of component-count difference, and both connection summaries stay within the corresponding measured uniform edge error. The result records finite connected components and their merger thresholds. It uses the existing trajectories and supports a shared geometric finding across these matched query maps. The aggregate SHA-256 is `69eb489e2d4afee9da33d52d8a21276fa3e08e12b3fcfaa923025d7ec7a6d005`. [Reproduction and formal bound](EXECUTION.md)

## What agreement across thresholds means

For any two checkpoints, the area under the fraction of labelled pairs that disagree on component membership equals the mean absolute change in their connection radii. Conservative bounds from the existing receipt certify smaller late area in **20 of 24** fit-and-fold cells and all four source-and-map averages. Reflecting every rank value through 0.5 preserves that entire pattern while reversing the sign of each centered rank. The geometric result leaves the direction of evidence preference open. [Lean proofs and public-only arithmetic](formal/partition_area/VERIFICATION.md)
