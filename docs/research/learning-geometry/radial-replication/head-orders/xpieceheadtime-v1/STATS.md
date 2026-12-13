# Does early attention predict which head will matter later?

The primary question concerns the second layer at update 32. Does the head with the least recent attention at that point incur more loss under suppression at update 2,048 than the average of the other two heads? Does this rule yield a larger gap than selecting a head before training? The PNNL panel has already been inspected. This is an exploratory test within training trajectories.

## Selection and costs

Match starts 50111–50116 and four orders. Keep dot and radial separate. At updates 0, 32, 128, 512, 1,024, 1,536 and 2,048, independently in each fit, scorer and layer, order the three physical heads by increasing recent attention mass on the fixed development probe. Use stable sorting, so a minimum tie selects the lowest physical index. Never select by evaluation cost. Track the chosen physical index unchanged when reading that fit's final costs. Do not match heads between different fits. The remaining two physical indices define its comparator, including when the final ranking changes.

For each document, checkpoint u and head h, let C(u,h) be suppression minus clean cost. The intervention restricts that head to recent keys. Positive values mean removing its remote access hurt predictions relative to the intact model. Compute both calibrated NLL in nats per target and mean natural log rank. Give all 1,024 reports equal weight. For h(t) selected at time t, define the gap

    G(t,u) = C(u,h(t)) − mean of C(u,h) over the other two heads.

Positive means greater suppression cost in the selected head than in its two controls. It does not by itself establish positive absolute cost. Suppression changes attention normalization. The experiment probes functional dependence under that edit and cannot identify distant semantic content or establish that attention mass caused specialization.

## Tests and uncertainty

For each scorer, layer and metric register six concurrent gaps G(t,t) before the final checkpoint, seven final gaps G(t,2048), and the paired difference G(32,2048) − G(0,2048). At 2,048 the concurrent and final tests coincide and count only once. Use the same final costs for both selections in the difference. A fit selecting the same head contributes exactly zero and stays in the sample. Labels are scorer-layer-now-t, scorer-layer-final-t and scorer-layer-final-32-minus-0.

Use 50,000 common paired Cartesian bootstrap draws with replacement. Draw int64 indices in row-major order from PCG64(51477) for all starts first, then all orders, then all 1,024 individual reports per draw. No exchange or donor pairing enters these interventions. Retain multiplicities and use every combination. Carry the frozen selection with its fit and pair all heads, checkpoints, scorers and metrics on the same resampled units. Use two-sided linear percentile limits at 0.025/112 and 1−0.025/112 across 14 contrasts × 2 scorers × 2 layers × 2 metrics. These nominal bounds condition on the development probe, opened report source and existing fits. Training starts and orders recur across cells.

A positive decision requires adjusted lower bounds strictly above zero on both metrics, mean NLL gap at least 0.001 nats per target, positive means on both metrics in all four orders and at least five common starts. Reverse signs and use upper bounds for a negative decision. Otherwise unresolved. Apply this unchanged to differences including zero-contributing cells.

The primary finding requires positive layer-two final-32 and final-32-minus-0 decisions in both scorers. A positive final-32 alone does not establish information beyond initialization. Report both criteria individually, concurrent and final gaps at all times, and layer one as a control. No choosing the best checkpoint, differential claim across layers or scorers, independent transfer conclusion or predictive promotion.

## Descriptive tables

* heads.csv records each physical head per fit and checkpoint, its zero-based development rank, recent mass, whether selected then and at the end, and both mean suppression costs.
* selection.csv records selection agreement with the final head, the fraction of the 24 cells selecting each physical head, and selected and other-head means at the concurrent and final evaluations. Selection agreement measures identity stability. The other two means are averaged within each fit first.
* tests.csv, contrasts.csv and margins.csv contain adjusted bounds and paired data by fit, start and order. All cost signs use suppression minus clean. Absolute means and agreement rates are descriptive only.
