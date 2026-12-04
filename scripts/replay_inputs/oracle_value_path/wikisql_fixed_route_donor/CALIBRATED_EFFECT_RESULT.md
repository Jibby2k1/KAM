# Calibrated WikiSQL donor exchange misses both answer gates

Swapping the donor values moved the answer margin toward the donor by **+0.088 logits over the matched control**, with a simultaneous 95% interval of **[+0.056, +0.120]**. The estimate was positive in all three fixed fits, and the entire interval fell below the registered **+0.20-logit** minimum. Both directions produced **zero strict switches** in the stock-competent subset. The comparison stops at the registered answer gate. [Effect protocol](CALIBRATED_EFFECT_PROTOCOL.md) · [Safe aggregate](calibrated-donor-effect.safe.json)

![Calibrated WikiSQL donor margin and strict answer switches relative to the two registered thresholds](../../../../docs/demo/media/wikisql-calibrated-donor-effect.png)

[Vector figure](../../../../docs/demo/media/wikisql-calibrated-donor-effect.pdf) · [Figure source](plot_calibrated_effect.py)

## Margin and strict switches

The exchange substituted the donor’s values at the registered non-anchor evidence positions in blocks 9–16. Each edited read used the recipient’s stock query and key tensors. The directional control used the same recipient route and targeted the same local displacement and result norms as the donor exchange. The answer-margin estimate averages both recipient worlds, both answer orders and the three fits within each of the **48 eligible development families**. The joint donor and control shifts from the same-world reference were +0.131 and +0.042 logits. Their adjusted difference was +0.090, +0.101 and +0.074 logits in the three fits. [Original intervention](PROTOCOL.md) · [Safe aggregate](calibrated-donor-effect.safe.json)

| Adjusted donor margin | Estimate, logits | 95% interval |
| --- | ---: | ---: |
| Joint over both directions | **+0.088** | **[+0.056, +0.120] simultaneous** |
| Factual to changed | +0.140 | [+0.088, +0.194] pointwise |
| Changed to factual | +0.036 | [−0.011, +0.080] pointwise |

The strict-switch cohort contained **31 of the 48** eligible families. For these families, stock chose the correct answer in the factual and changed worlds, in both answer orders, in every fit. Each direction therefore had **93 family–fit pairs per arm**, with both mirrors required to choose the donor answer and ties failing. [Original decision rule](PROTOCOL.md) · [Safe aggregate](calibrated-donor-effect.safe.json)

| Strict switch direction | True donor | Directional control | Adjusted gain, percentage points | Simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Factual to changed | 0 / 93 | 0 / 93 | 0 | [0, 0] |
| Changed to factual | 0 / 93 | 0 / 93 | 0 | [0, 0] |

The strict gate required **+10 points** and a positive simultaneous lower endpoint in each direction. All sampled strict differences were zero, so resampling reproduced zero in every draw. The simultaneous intervals combine the joint margin and both strict contrasts over 20,000 whole-family draws, with the three fits fixed. [Bootstrap and gate](PROTOCOL.md) · [Safe aggregate](calibrated-donor-effect.safe.json)

A follow-up on the 31 stock-competent families found that the donor moved both orders toward the target on 64/93 and 57/93 comparisons in the two directions. The two margins stayed below threshold in those comparisons. Across both directions and both arms, no individual order strictly crossed. [Directional counts and output gaps](CROSSING_RESULT.md)

## Same-answer donors and BF16 fidelity

Across all 48 eligible families, the same-answer donor changed the factual recipient’s factual-oriented margin by **−0.0004 logits** versus self, with pointwise 95% interval **[−0.0078, +0.0071]**. On the changed recipient, the same-answer donor differed from the factual donor by **−0.0033 logits**, with pointwise interval **[−0.0145, +0.0076]**. Neither substitution changed the strict decision state in the 144 family–fit pairs per recipient comparison. These internal source checks are descriptive. [Safe aggregate](calibrated-donor-effect.safe.json)

The answer pass exactly reproduced the dose-only counts in each fit. Both norms matched on **191,549 of 192,864 nonzero receiver writes (99.32%)**. The same number satisfied the directional criterion. The 1,315 unresolved control writes used the represented base. The dose replay used 34,242 finer, 4,151 sparse and 6,088 coordinate fallbacks. On the coordinate fallback rows, the control moved a mean of **1.31 coordinates**, compared with **2,798.88** for the donor. Matching the two norms allows this difference in support. The resulting margin estimate concerns this specific control and development roster. [Calibrated control](CALIBRATED_CONTROL_PROTOCOL.md) · [Dose-only aggregate](calibrated-fidelity.safe.json) · [Safe aggregate](calibrated-donor-effect.safe.json)

## Execution receipt

HPG ran native canary `54101199` and GPU array `54101200`, with task jobs `54110261`, `54110566` and `54101200` in fit order. CPU grade `54111245` stopped on a missing import before producing estimates. CPU grade `54111696` corrected the staging path and used the same sealed worker files. The full worker-and-canary manifest hash was `adbed07c1165a1981b54c512f94dc757fb330a26d7eb1d2fd9946e9797ab46c0`. The three-worker manifest passed to the reducer was `6541f8df8b7e2737b6e1c815af2fea144ffdf157af6865d34c79715abbdfaa10`. The safe aggregate is `e0c79b7f103dc925e50a38bd1c73cb804453a50c840d7900056e7875c7d94d4a`. [Grading wrapper](grade_calibrated_effect.sbatch) · [Safe aggregate](calibrated-donor-effect.safe.json)
