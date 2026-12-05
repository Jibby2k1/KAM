# Training labels can remove a wrong-record shortcut

**Uniform-label examples corrected the learned value direction and all nine fits learned the right address without address supervision.** We replaced labels on 12.5% of the training layouts, keeping the query, record keys, positions, complement pairing and number of labels unchanged. The same replacement budget with independent payloads corrected five of nine fits. Replacing every layout's payloads with independent labels corrected all nine. Both interventions that succeeded at all nine fits transfer to the held nine-record panels. This is a result for generated tables and a reader that is given typed record boundaries.

![Address and unbalanced-answer learning, value orientation by seed and final routing](../../../docs/demo/media/label-distribution-learning.png)

## Matched evidence

All 45 fits use the same original layout tape, query order and 262,144 next-answer targets per seed. Only the assignment of the binary values and their correct answers changes. Every arm uses answer loss alone. The score families are additive dot, SiLU-shaped dot, and an explicit product correction. Starting tensors, model widths and optimizer settings are paired. The original-label control exactly reproduces the earlier answer, address, and loss trajectories at all six checkpoint ages on the two unchanged primary holdouts.

The two 12.5% arms replace labels on the same 16,384 layout indices per seed. Each anchor replacement makes all four labels the same in a given world. The independently labeled replacements cover all 16 assignments equally, so only one-eighth of those replacements are uniform-label examples. The table holds the replacement fraction fixed and changes the type of evidence the replacements provide. Full independent support retains the smaller dose's assignments and replaces every remaining layout using the same assignment census.

| Training labels | Correct addresses in every case, fits out of 9 | Perfect paired answers on unbalanced tables, fits out of 9 |
| --- | ---: | ---: |
| Historical checkerboard-skewed labels | 3 | 3 |
| Uniform over balanced assignments | 6 | 6 |
| 12.5% uniform-label anchors | 9 | 9 |
| 12.5% independent labels | 5 | 5 |
| 100% independent labels | 9 | 9 |

In the additive-dot contrast, full independent labels raise final correct-address selection by **+66.67 percentage points**, with paired changes of **[0, +100, +100]**. They raise both-correct accuracy across the held unbalanced assignments by **+40.00 points**, with paired changes of **[0, +60, +60]**. The three-seed Student intervals are **[−76.76, +210.09]** and **[−46.05, +126.05]** points respectively. These unbounded intervals reflect the small number of independent fits, and the perfect scores describe the finite held panels. The 1,536 balanced, 2,560 unbalanced and 512 uniform complementary pairs use the same underlying layouts and form two disjoint label strata with the uniform subset nested under unbalanced. The distinct nine-record transfer has 4,608 pairs. [Fixed protocol](PROTOCOL.md) · [Per-seed and paired metrics](summary.safe.json)

## How the value reader changes

In the earlier answer-only experiment, inverted readers could use a wrong neighbor and reverse its payload. Uniform-label training examples cannot identify which record to use because every weighted mixture reads the same value. They can teach the reader to assign the correct sign to that value. All three additive-dot fits receiving uniform-label anchors have positive value orientation by update 16, when their mean correct-address rate is still only about **27%**. By update 256 all three attain exact address selection. In the historical replay, two of the same seeds develop negative value orientation and never recover correct first-row selection. The product and SiLU variants also recover under anchors. At the same 12.5% independent replacement dose, dot and SiLU recover in two of three seeds and the product recovers in one of three.

Removing checkerboard skew while keeping a hard two-of-four label constraint still leaves a failure. In the third seed the answer-only additive reader ends with strongly negative value orientation (**−27.62**) and about **0.10%** correct first-row selection. It answers most balanced assignments correctly and fails the uniform-label subset. More balanced patterns therefore reduced the frequency of the shortcut in this experiment without eliminating the alternative mechanism. On the runs that learned to retrieve, the tested nonlinear scores did not improve exact final retrieval or paired correctness over dot. The frozen checks retain routed target mass and gold-versus-sham forced value responses, rather than inferring a mechanism from answers alone.

The [independent-label construction](LABEL_MATH.md) gives the relevant constraint. With fixed value-independent addressing, independent labels remove signed correlations between off-target and target payloads. A reversed value reader has a logistic-loss floor of **log 2** when the target label varies fairly while other values are held fixed. The proof does not imply convergence to a correct router. It explains why full support changes the objective, whereas a small uniform-label anchor acts directly on value orientation while leaving many balanced examples intact. [Lean verification](LabelSupport.lean)

## Previously learned shortcuts can be reversed

On a separately locked new tape, both old shortcut fits retained the wrong address after 256 updates of independent labels, while fresh initialization already retrieved exactly. By 2,048 updates the same fitted weights recovered both exact address and answer on every panel without resetting the model. [Warm recovery and targeted reset controls](RECOVERY_RESULT.md)

## Reproduction

The [payload intervention](regime.py) checks exact layout hashes after erasing values. The [fit and held scorer](fit_labels.py) reuses the earlier parsed record reader. The [plot and receipt verifier](report.py) reproduces the figure and compares the historical replay directly with the archived prior results. [Original record study](../record_retrieval/RESULT.md)

L4 smoke **54307590**, fits **54307591_0–2** and held scoring **54307592_0–2** all exited 0:0 under UF DSI. The fit jobs read only training and development data. Held scoring waited for the final fit task. No additional Bala resources were reserved.
