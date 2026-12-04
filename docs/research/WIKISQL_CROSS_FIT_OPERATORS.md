# Independent fits share part of their learned write geometry

The five leading output directions of a WikiSQL adapter’s own continuation update capture **89–96%** of its squared map strength across the four measured blocks. Five directions from another fit capture only **13–30%**. The other fit's learned update plane captures more than its parent plane in all 24 ordered block-and-pair comparisons. Together, these results show a shared component of learning alongside much larger fit-specific variation. [Frozen prospect](../../scripts/replay_inputs/oracle_value_path/wikisql_circuit_geometry/CROSS_FIT_OPERATOR_PROSPECT.md) · [Aggregate](../../scripts/replay_inputs/oracle_value_path/wikisql_circuit_geometry/cross-fit-operator.safe.json)

![Across four decoder blocks, each adapter's own five leading output directions capture much more of its learned update than five directions borrowed from another fit.](../demo/media/wikisql-cross-fit-operator.png)

[Vector figure](../demo/media/wikisql-cross-fit-operator.pdf) · [Plot source](../../scripts/replay_inputs/oracle_value_path/wikisql_circuit_geometry/plot_cross_fit_operator.py)

| Decoder block | Own output plane | Other fit’s learned output plane | Same donor’s parent output plane | Donor advantage, points | Other fit’s learned input plane | Signed agreement of full updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 88.79% | 12.64% | 7.51% | +5.14 | 3.32% | 0.042 |
| 16 | 92.70% | 19.96% | 10.74% | +9.21 | 7.15% | 0.082 |
| 24 | 95.65% | 27.12% | 14.41% | +12.71 | 14.01% | 0.147 |
| 32 | 90.50% | 29.68% | 23.28% | +6.40 | 14.03% | 0.161 |

The whole-adapter value-to-residual map describes the linear transformation when all its heads read the same token with unit weight. We subtracted each fit's parent map from its endpoint map before comparing fits. The capture fraction for donor basis $U$ and recipient update $D$ is $\lVert U^\top D\rVert_F^2/\lVert D\rVert_F^2$ on output. The corresponding input calculation projects the columns of $D^\top$. The fixed outer residual coordinates remove the need to align internal adapter features or match heads. They leave the intervention behavior of the learned heads as a separate question.

By block 32, the trained output plane captures 29.68% in another fit and 23.28% is already captured by that donor's parent plane. The largest improvement over the parent baseline is earlier, at block 24. Input capture is lower in every block. Signed Frobenius agreement of the complete updates is positive for every compared pair and remains modest. A shared response direction can recur even as individual fits rely on other directions and write different linear functions. The three fixed fits provide six dependent ordered transfer measurements, so the results use descriptive means and ranges. [Within-fit operator movement](WIKISQL_CIRCUIT_GEOMETRY.md#how-the-learned-operators-moved)

HPG CPU job `54082686` authenticated all six checkpoint and parameter fingerprints. It worked with thin factors and emitted only scalar summaries. An invented 4,096-wide run checked that the computation never allocated a dense 4,096 × 4,096 tensor. The reported recurrence suggests testing whether an output plane learned independently contributes to held evidence use. Such an experiment needs a source-disjoint readout, a matched parent plane and a rotated control. [Reproduction and generated tests](../../scripts/replay_inputs/oracle_value_path/wikisql_circuit_geometry/fixture_cross_fit_operator_geometry.py)
