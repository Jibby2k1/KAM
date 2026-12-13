# Fixed comparison and decision rules

O denotes ordinary training and A denotes anchored training. Both use the same counts where applicable. Each panel array has axes policy, work, metric. Metrics are NLL in nats per target, natural log rank, top-one accuracy fraction and reciprocal rank. Resolve equal scores by ascending token index. Average all 150 targets in each work. Report perplexity as the exponential of mean NLL.

| Row | Policy | Prediction |
|---|---|---|
| 0 | countCal | Count-only control at the archived development temperature |
| 1, 2 | rawO, rawA | Uncalibrated network softmax |
| 3, 4 | invO, invA | Fixed Bayes inverse on the raw network and raw count probabilities |
| 5, 6 | halfO, halfA | Equal probability blend of raw network and raw count |
| 7, 8 | blendO, blendA | Established equal probability blend with each component calibrated separately on development data |
| 9, 10 | calO, calA | Development-calibrated neural component |

**Primary success** requires invA to beat both invO and blendO jointly on NLL and log rank on both panels and both scorers. This compares against the identical transform and the established ordinary equal blend. The raw blend controls separately match the absence of calibration. No secondary win rescues a failed primary test. A win against ordinary controls alone cannot establish improvement over the previously strongest anchored deployment. Report invA versus blendA independently.

Positive favors the second named predictor. Evaluate these twelve ordered pairs in every scorer and panel.

- invO → invA, blendO → invA
- rawO → rawA, rawA → invA, rawO → invA, rawO → invO
- blendA → invA, halfO → invA, halfA → invA
- blendO → blendA, halfO → halfA, calO → calA

Take first minus second for losses and log rank. Take second minus first for accuracy using integer correct counts before normalization. The two raw gaps and the anchored correction quantify the standalone deficit and how much the count-dependent inverse changes it. A small remaining gap without a signed result cannot establish equivalence.

Use equal work and fit weights. For each panel restart PCG64(55477), generating all rows of six start indices, then four order indices, then document or master-call indices, row-major int64. Use 50,000 paired bootstrap draws with replacement. Each draw crosses selected starts, orders and reports with multiplicity. Sample 1,024 RFC works or 166 CORDIS calls, retaining all projects in sampled calls and dividing by the number of sampled works. Use the same draw across scorers, policies and metrics. The linear percentile endpoints are .025/144 and 1−.025/144 across a single family of 12 pairs × three metrics × two scorers × two panels. Interpret these approximate extreme quantiles cautiously given few starts and orders, shared organizations and related reports.

A joint win requires strictly positive adjusted lower bounds for both NLL and log rank, a mean NLL saving of at least .001 nat per target, and positive margins on both measures in every order and at least five common starts. Reverse directions and use upper bounds for a loss. Otherwise unresolved. Decide accuracy separately using its signed interval and consistency rule with no minimum effect. No selection of checkpoint, controls or scorer. No transfer or architecture claim from these opened panels.

After complete receipt collection run python -B infer.py then python -B decision.py. Both scripts accept --self-test without any new outcomes.
