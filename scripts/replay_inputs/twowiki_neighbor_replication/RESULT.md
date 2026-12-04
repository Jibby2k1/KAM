# Evidence-score neighborhoods stabilize on independent 2Wiki questions

On **148 independent unlinked 2Wiki families**, the adjusted number of retained neighbors rises **25.33 percentage points** for linear and **24.79 points** for SiLU between the earliest and latest checkpoint transitions. Both clear the registered ten-point target, both improve in every fixed fit, and both improve in **256 of 256** paired 80% subsets. The shared HotpotQA pattern transfers to a separately sourced dataset with the same frozen model pairs. [Frozen replication protocol](PROTOCOL.md) · [Exact aggregate](recurrence.safe.json)

![Both trained readers stabilize their evidence-score neighborhoods on independent 2Wiki questions](../../../docs/demo/media/twowiki-neighbor-recurrence.png)

[Download the vector figure](../../../docs/demo/media/twowiki-neighbor-recurrence.pdf) · [Reproduce the figure](plot_twowiki_recurrence.py)

## Matched changes

Each question is represented by the same 32 ranks of the original witness against ordinary text in the same article. It keeps eight other questions as neighbors according to RMS distance. The unlinked reference is about **5.44%** overlap when complete question identities are shuffled across checkpoints. The rows below average the three fixed fits.

| Adjacent updates | Linear observed | SiLU observed | Linear adjusted | SiLU adjusted |
| --- | ---: | ---: | ---: | ---: |
| 64 → 128 | 67.68% | 67.93% | 62.24% | 62.49% |
| 128 → 192 | 86.85% | 85.87% | 81.40% | 80.42% |
| 192 → 256 | 93.02% | 92.74% | 87.57% | 87.29% |
| Late minus early | +25.34 pp | +24.80 pp | **+25.33 pp** | **+24.79 pp** |

The linear changes across the fixed fits are **+24.73, +22.62 and +28.62 points**. The SiLU changes are **+23.72, +23.89 and +26.77 points**. The descriptive SiLU-minus-linear increase is **−0.53 points**, with mixed paired fit signs. The 19 linked families also show a positive increase in each arm, **+11.74** and **+12.60** adjusted points. Their reference is about **44.44%**, consistent with choosing eight neighbors out of 18 other families. Their smaller cohort provides a separate descriptive check.

This result measures how the model orders annotated evidence against a same-article comparison, and how that relative profile evolves in the saved states. Using the identified neighborhoods to predict an effect on answers requires an intervention. A score map that preserves order can still change attention weights and value writes. The paired stability trend is a cross-source result at the same checkpoints. Long-run behavior and architecture-wide advantages require separate evidence. [HotpotQA geometry and proof](../hotpot_neighbor_recurrence/RESULT.md) · [Same-bank ranking and writes](../../../docs/research/LEARNING_THE_GEOMETRY_OF_RETRIEVAL.md)

The HiPerGator CPU job **54146615** completed in **21 seconds**. The 24 exact archived tapes reproduce the 48 prior public mean-rank calibration cells with maximum difference **1.67 × 10⁻¹⁶**. The owner projection safe SHA-256 is **05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea** and the released aggregate SHA-256 is **d87b6495e8148a0f437cfd19e53ad02037be58f69717d077b8e28f38e870b606**. Article-level score profiles and model outcomes remain in the original owner environment. [Projection and custody](RUNBOOK.md) · [HPG batch](recurrence.sbatch)
