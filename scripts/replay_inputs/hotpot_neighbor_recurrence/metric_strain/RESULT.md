# Late evidence profiles move while their metric changes little

From update 192 to 256, the typical question's evidence-score profile moves **0.00881–0.00909 AUC units RMS** across the six fixed fit-and-model combinations. Yet a single distance scale fitted on one half of the questions predicts the other half's pair distances with **1.23–1.40% relative RMS error**. Every combination clears the registered movement threshold and stays below the per-fold 10% error threshold. The last checkpoint transition is compatible with continued movement in an approximately preserved metric. [Frozen secondary protocol](PROSPECT.md) · [Exact aggregate](metric-strain.safe.json)

![Profile motion declines at later checkpoints and relative held pair-distance residual remains small in both architectures](../../../../docs/demo/media/hotpot-metric-strain.png)

[Download the vector figure](../../../../docs/demo/media/hotpot-metric-strain.pdf) · [Reproduce the figure](plot_metric_strain.py)

## Changes across training

| Checkpoint transition | RMS motion on the original score axes | Relative held distance residual |
| --- | ---: | ---: |
| 64 → 128 | 0.04565 | 7.00% |
| 128 → 192 | 0.01809 | 2.75% |
| 192 → 256 | 0.00895 | 1.31% |

The numbers in the table average the six fixed fit-and-arm cells. For each transition and fit, estimate one scale from all unordered pairs in 69 questions and score only pairs entirely within the other 69. Then switch the folds. That separates a fitted magnification from geometry reproduced in the held questions. The same-article rank coordinates, folds and checkpoint ages are fixed. The last fitted scales range from **0.99730 to 1.00210**, close to no rescaling. A single common translation explains **1.25–4.73%** of squared last-interval movement in each full cell. The rest is movement around that mean. This permits many geometric patterns with distances nearly preserved. The fixed named axes still change.

Positive or negative architecture effects are secondary here. SiLU-minus-linear motion ranges from **−0.000194** to **+0.000228** across the three fits, and relative distance residual differences range from **−0.000405** to **+0.000602**. The signs vary. The measured decline in movement describes four checkpoints and leaves later training behavior open. [Prior neighborhood result](../RESULT.md)

## How much geometric change is still possible?

Centering the squared pair distances recovers the profile Gram matrix. Exact common scaling would reproduce that centered matrix up to the same squared scale. The held errors instead measure approximate agreement on the fixed families. Across the 12 final held folds, the largest absolute pair error is **0.01510** RMS-profile units. For the usual Rips convention that adds an edge once the filtration threshold reaches its distance, the maximum matched pair error bounds the diagram distance to the rescaled earlier cloud. This bounds a possible topology comparison on those folds. The experiment does not estimate loops or a learned manifold. [Lean algebra and derivation](formal/DERIVATION.md) · [Rips stability](https://arxiv.org/abs/1207.3885)

HiPerGator CPU job **54145947** finished in **3 seconds**, loading only the original authenticated derived profile capsule. The released aggregate SHA-256 is **88f10e4c1e1446f29d4e8ccd5dac081020cfc53de68d2537dc5d23f5eeba5232**. [Owner-side grade](grade_metric_strain.py) · [CPU batch](metric_strain.sbatch)
