# How much can a six-block revision study resolve?

The signed source qualification supports 43 registered or at most 128 balanced role pairs in each of six blocks. This sensitivity analysis treats the blocks as independent and varies within-block correlation, paired discordance and a common marginal gain. The panel consists entirely of simulated paired correctness differences. [Signed source gate](../debian_six_joint_source/README.md) · [Generated sampling protocol](protocol.json)

Under a true gain of **10 points** and **40%** discordant pairs, these are the chances that both the positive lower endpoint of a five-degree-of-freedom t interval and the two-sided 5% block sign-flip check confirm a gain.

| Within-block correlation | 43 pairs per block | 128 pairs per block |
| ---: | ---: | ---: |
| 0 | 30.80% | 77.82% |
| 0.01 | 22.38% | 44.55% |
| 0.03 | 15.20% | 23.10% |
| 0.05 | 11.73% | 15.90% |

With six blocks, two-sided exact sign flips can reject at 5% in the positive direction only if every block is strictly positive. Under correlation **0.01**, the chance of this directional decision tends to **71.25%** as the number of pairs per block tends to infinity. With ten independent blocks, a two-sided exact sign test needs at least nine positive blocks, and its model-based large-case limit is **89.87%**. This is an illustration of the value of independent blocks, which are a separate resource from extra records in the same block. The model omits shared archive effects and fit-seed variation. It gives no observed effectiveness or correlation estimate. [Full 120-cell sensitivity](../../../results/general_benchmarks_evidence_loss/ld-debian-six-block-design-sensitivity.json) · [Analytic limiting calculation](limits.json)

Run `python3.11 -B scripts/replay_inputs/debian_six_block_power/verify_public.py` to verify the aggregate and exact scope. The archived runners take a fresh output path. NumPy and SciPy versions are recorded in their receipts.

![Model-based probability versus dependence for two six-block allocation sizes](../../../docs/research/figures/debian-six-block-power.png)

To regenerate the figure, run `plot.py` with the published simulation receipt, `limits.json`, and an output PNG path.
